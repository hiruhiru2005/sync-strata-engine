#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace strata::core {
// Native protocol: logit_bias=id:value,id:value. -100 is a hard exclusion, not a finite penalty.
inline bool parse_logit_bias(const std::string& text, int vocab, std::vector<float>& out, std::string& error) {
    out.clear();
    if (text.empty() || vocab <= 0) { error = "empty logit_bias or invalid vocabulary"; return false; }
    std::vector<float> bias((size_t) vocab, 0.0f);
    std::vector<bool> seen((size_t) vocab, false);
    const char* p = text.c_str();
    int banned = 0;
    for (;;) {
        if (*p < '0' || *p > '9') { error = "invalid logit_bias token ID"; return false; }
        char* end = nullptr;
        const unsigned long id = std::strtoul(p, &end, 10);
        if (*end != ':' || id >= (unsigned long) vocab || seen[id]) {
            error = "logit_bias ID outside vocabulary, duplicated, or missing ':'"; return false;
        }
        p = end + 1;
        const float value = std::strtof(p, &end);
        if (end == p || !std::isfinite(value) || value < -100 || value > 100 || (*end && *end != ',')) {
            error = "invalid logit_bias value (expected -100..100)"; return false;
        }
        seen[id] = true;
        bias[id] = value == -100 ? -std::numeric_limits<float>::infinity() : value;
        banned += value == -100;
        if (!*end) break;
        p = end + 1;
    }
    if (banned == vocab) { error = "logit_bias bans the entire vocabulary"; return false; }
    out = std::move(bias);
    return true;
}

// ---- QuantLab (12/06) THE SCRIPT GUARD: a second, soft bias the server asks for per request, from a table of token classes.
//
// The engine knows no language.  `--token-classes FILE` is one byte per token id, written by the server from its tokenizer
// (terminal/serve/script_guard.py): bit k set = every character of the token that says anything can be written in the
// server's class k; 0xFF = the token says nothing (Latin, digits, punctuation, a piece of a character).  A request's key
//
//     guard=NEED:SPARE:BIAS:WINDOW:RELEASE
//
// asks: subtract BIAS from the logit of every token that cannot be written in the class(es) NEED ((cls & NEED) == 0) unless
// it can be written in a class of SPARE ((cls & SPARE) != 0: the request's own text holds such characters).  It is a bias,
// not a ban: a token the model wants by more than BIAS is still written.  And it lets go by itself: a row whose last WINDOW
// reply tokens hold RELEASE or more of the lowered tokens reads the request's own bias instead (the reply is writing them on
// purpose - a translation, a quotation), and is guarded again once they are fewer.  The count is over what plain decode has
// written before that row (the reply's tail, the fed-back head, the drafts before the row: penalty_rows' row), so drafting
// cannot change it.
struct ScriptGuard {
    int need = 0;         ///< class bits the reply is kept in (0: no guard)
    int spare = 0;        ///< class bits never lowered
    float bias = 0.0f;    ///< subtracted from a lowered token's logit (> 0)
    int window = 0;       ///< reply tokens looked back over (0: a row is never released)
    int release = 0;      ///< lowered tokens in the window that release a row (0: never)
    bool on() const { return need != 0 && bias > 0.0f; }
    bool operator==(const ScriptGuard& o) const {
        return need == o.need && spare == o.spare && bias == o.bias && window == o.window && release == o.release;
    }
};

inline bool parse_script_guard(const std::string& text, ScriptGuard& out, std::string& error) {
    out = ScriptGuard{};
    const char* p = text.c_str();
    auto whole = [&p](long lo, long hi, int& v) {   // a whole number in [lo, hi], no sign, no blanks
        if (*p < '0' || *p > '9') return false;
        char* end = nullptr;
        const long x = std::strtol(p, &end, 10);
        if (x < lo || x > hi) return false;
        v = (int) x;
        p = end;
        return true;
    };
    auto colon = [&p]() { if (*p != ':') return false; ++p; return true; };
    ScriptGuard g;
    if (!whole(1, 255, g.need) || !colon() || !whole(0, 255, g.spare) || !colon()) {
        error = "expected guard=NEED:SPARE:BIAS:WINDOW:RELEASE with NEED 1..255 and SPARE 0..255";
        return false;
    }
    if ((*p < '0' || *p > '9') && *p != '.') { error = "invalid guard bias (expected a number above 0, at most 100)"; return false; }
    char* end = nullptr;
    g.bias = std::strtof(p, &end);
    if (end == p || !std::isfinite(g.bias) || !(g.bias > 0.0f) || g.bias > 100.0f) {
        error = "invalid guard bias (expected a number above 0, at most 100)";
        return false;
    }
    p = end;
    if (!colon() || !whole(0, 4096, g.window) || !colon() || !whole(0, 4096, g.release) || *p != '\0') {
        error = "expected guard=NEED:SPARE:BIAS:WINDOW:RELEASE with WINDOW and RELEASE 0..4096";
        return false;
    }
    out = g;
    return true;
}

/// Is token `id` one the guard lowers?  (An id outside the vocabulary is not: -1 pads a history row.)
inline bool guard_token(const uint8_t* cls, int32_t id, int vocab, const ScriptGuard& g) {
    return id >= 0 && id < vocab && (cls[id] & g.need) == 0 && (cls[id] & g.spare) == 0;
}

/// The guarded bias array: `own` (the request's logit_bias; empty = none) with `g.bias` subtracted at every lowered token.
/// Returns how many tokens it lowered (0: the guard does nothing with this table - the caller leaves the request as it was).
inline int64_t guard_bias(const uint8_t* cls, int vocab, const ScriptGuard& g, const std::vector<float>& own, std::vector<float>& out) {
    out.assign((size_t) vocab, 0.0f);
    if (own.size() == (size_t) vocab) std::copy(own.begin(), own.end(), out.begin());
    int64_t n = 0;
    for (int v = 0; v < vocab; ++v)
        if (guard_token(cls, v, vocab, g)) { out[(size_t) v] -= g.bias; ++n; }   // (a banned token stays banned: -inf - bias)
    return n;
}

/// A verify window's released rows: bit t set = row t reads the request's own bias.  Row t follows `tail[0..n_tail)` (what the
/// reply has written, the fed-back head not included) then `win[0..t]` (the fed-back head and the drafts before the row) -
/// penalty_rows' row t - and is released when the last `g.window` of those hold `g.release` or more lowered tokens.
inline uint32_t guard_release_rows(const uint8_t* cls, int vocab, const ScriptGuard& g, const int32_t* tail, int64_t n_tail,
                                   const int32_t* win, int T) {
    if (cls == nullptr || !g.on() || g.window <= 0 || g.release <= 0) return 0;
    uint32_t rows = 0;
    for (int t = 0; t < T && t < 32; ++t) {
        int hits = 0, left = g.window;
        for (int u = t; u >= 0 && left > 0; --u, --left) hits += guard_token(cls, win[u], vocab, g);
        for (int64_t i = n_tail - 1; i >= 0 && left > 0; --i, --left) hits += guard_token(cls, tail[i], vocab, g);
        if (hits >= g.release) rows |= 1u << t;
    }
    return rows;
}

/// The same test for row t of a BATCH window (row u feeds `tokens[u]` into slot `rows[u]`): the slot's reply tail, then this
/// window's tokens of the same slot up to and including row t (slot_penalty_rows' row t).  The slot's first `skip` rows of the
/// window feed prompt tokens before its reply (a slot reading its turn): they are not counted, and are never released.
inline bool guard_release_slot_row(const uint8_t* cls, int vocab, const ScriptGuard& g, const int* rows, const int32_t* tokens, int t,
                                   const int32_t* tail, int64_t n_tail, int skip = 0) {
    if (cls == nullptr || !g.on() || g.window <= 0 || g.release <= 0) return false;
    int mine = 0;                                    // this window's rows of the slot up to and including t
    for (int u = 0; u <= t; ++u) mine += rows[u] == rows[t];
    if (mine <= skip) return false;                  // row t itself feeds a prompt token before the reply
    int hits = 0, left = g.window, k = mine;         // k: row u's place among the slot's rows, from 1
    for (int u = t; u >= 0 && left > 0; --u) {
        if (rows[u] != rows[t]) continue;
        if (k-- <= skip) break;                      // the prompt rows before the reply
        hits += guard_token(cls, tokens[u], vocab, g);
        --left;
    }
    for (int64_t i = n_tail - 1; i >= 0 && left > 0; --i, --left) hits += guard_token(cls, tail[i], vocab, g);
    return hits >= g.release;
}

/// `--token-classes FILE`: exactly one byte per token id.  False with the reason when it cannot be read or is another size.
inline bool load_token_classes(const std::string& path, int vocab, std::vector<uint8_t>& out, std::string& error) {
    out.clear();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { error = "cannot open " + path; return false; }
    std::vector<uint8_t> buf((size_t) vocab + 1);
    const size_t got = vocab > 0 ? std::fread(buf.data(), 1, buf.size(), f) : 0;
    std::fclose(f);
    if (vocab <= 0 || got != (size_t) vocab) {
        error = path + " does not hold one byte per token (" + std::to_string(vocab) + " tokens)";
        return false;
    }
    buf.resize((size_t) vocab);
    out = std::move(buf);
    return true;
}

// ---- QuantLab (12/07, off by default) THE WORD GUARD: the script guard's second part, for the Latin words a reply
// in a CJK script mixes in (" various" or "confirming" in the middle of a Japanese sentence: Melc-L wrote about 4 such words
// in 1000 Japanese characters).
//
// The script guard cannot see them - a Latin token says nothing about a script - and a bias on every Latin word would reach
// the reply's reasoning, its code and its commands.  (Tried in the server's table alone, 12/07: the guard's window counts the
// reasoning's words, so the reply began released, and one reply of 48 turned English for good.)  So the engine looks at WHERE
// a row stands.  `--token-marks FILE` is a second table, one byte per token id, written by the server from its tokenizer
// (terminal/serve/script_guard.py, token_marks):
//
//     kMarkWord     the token is a lower-case Latin word, with or without a blank before it (" various", "confirm")
//     kMarkAfter    the token ends in a character of a CJK script or its punctuation, ASCII punctuation and blanks after it
//                   aside (kana, an ideograph, hangul, an ideographic comma, a full-width bracket; kana then " (")
//     kMarkNeutral  the token is ASCII punctuation and blanks alone (" ", "(", "**", ": ")
//                   - and no token with a line end or a backtick is kMarkAfter or kMarkNeutral
//     (the server's text_mark decides the details, and the engine only reads the bytes: since its v3 a word may have a
//     hyphen or an underscore before it ("-release"), and no token with a straight quote is kMarkAfter or kMarkNeutral)
//
// A request's key `wguard=BIAS`, read beside its guard= key alone, asks: subtract BIAS from the logit of every kMarkWord
// token - on top of the script guard's array - in the rows that FOLLOW CJK TEXT: the row's fed token is kMarkAfter, or it is
// kMarkNeutral and the token before it is kMarkAfter.  No other row is touched: a word after a Latin word (an English
// sentence, the reasoning), after a line end, a backtick or a digit (code, commands, a list's start) reads what it read.
// Nothing is counted and nothing is released - a row is lowered or not by the two tokens before it - and a row the script
// guard released reads the request's own bias as before (that reply writes another script on purpose).  A bias, not a ban.
// A request's key `wkeep=ID,...` (beside wguard=) names the word tokens it keeps: the server sends the first token of each
// Latin word the person wrote in the request, so a word asked about ("rebase") is not lowered in its answer (before wkeep it
// was, and the reply wrote "Rebase" instead).  Off by default: the server sends wguard= only when its config asks for it.
constexpr uint8_t kMarkWord = 1, kMarkAfter = 2, kMarkNeutral = 4;

struct WordGuard {
    float bias = 0.0f;   ///< subtracted from a kMarkWord token's logit in a lowered row (> 0; 0: no word guard)
    bool on() const { return bias > 0.0f; }
};

/// `wguard=BIAS`: a number above 0, at most 100.
inline bool parse_word_guard(const std::string& text, WordGuard& out, std::string& error) {
    out = WordGuard{};
    const char* p = text.c_str();
    char* end = nullptr;
    const float b = ((*p >= '0' && *p <= '9') || *p == '.') ? std::strtof(p, &end) : 0.0f;
    if (end == nullptr || end == p || *end != '\0' || !std::isfinite(b) || !(b > 0.0f) || b > 100.0f) {
        error = "invalid wguard bias (expected a number above 0, at most 100)";
        return false;
    }
    out.bias = b;
    return true;
}

/// Is token `id` marked `m`?  (An id outside the vocabulary is not: -1 pads a history row.)
inline bool mark_token(const uint8_t* marks, int32_t id, int vocab, uint8_t m) {
    return id >= 0 && id < vocab && (marks[id] & m) != 0;
}

/// The lowered rows' bias array: `guarded` (the script guard's array, `vocab` floats) with `g.bias` subtracted at every
/// kMarkWord token.  Returns how many tokens it lowered (0, and `out` empty: the table marks no word, or `guarded` is not
/// an array of this vocabulary - the caller leaves the request with the script guard alone).
inline int64_t word_guard_bias(const uint8_t* marks, int vocab, const WordGuard& g, const std::vector<float>& guarded, std::vector<float>& out) {
    out.clear();
    if (marks == nullptr || vocab <= 0 || guarded.size() != (size_t) vocab || !g.on()) return 0;
    out = guarded;
    int64_t n = 0;
    for (int v = 0; v < vocab; ++v)
        if ((marks[v] & kMarkWord) != 0) { out[(size_t) v] -= g.bias; ++n; }   // (a banned token stays banned: -inf - bias)
    if (n == 0) out.clear();
    return n;
}

/// The most token ids a request's wkeep= key may name.
constexpr size_t kWordKeepMax = 4096;

/// `wkeep=ID,ID,...` (beside wguard= alone): the word tokens this request keeps - the server sends the first token of each
/// Latin word the person wrote in the request ("rebase" asked about may be written in the answer).  Ids of this vocabulary,
/// separated by commas, at most kWordKeepMax; an empty value keeps none.
inline bool parse_word_keep(const std::string& text, int vocab, std::vector<int32_t>& out, std::string& error) {
    out.clear();
    if (text.empty()) return true;
    const char* p = text.c_str();
    for (;;) {
        char* end = nullptr;
        const long long v = (*p >= '0' && *p <= '9') ? std::strtoll(p, &end, 10) : -1;
        if (end == nullptr || end == p || v < 0 || v >= (long long) vocab || out.size() >= kWordKeepMax ||
            (*end != '\0' && *end != ',')) {
            error = "invalid wkeep (expected at most " + std::to_string(kWordKeepMax) + " token ids of this vocabulary, separated by commas)";
            out.clear();
            return false;
        }
        out.push_back((int32_t) v);
        if (*end == '\0') return true;
        p = end + 1;
    }
}

/// The kept tokens read the script guard's array in the lowered rows too: `out[id] = guarded[id]` for each kept id that is
/// a kMarkWord token (word_guard_bias lowered it).  Returns how many it put back.
inline int64_t word_guard_keep(const uint8_t* marks, int vocab, const std::vector<float>& guarded, const std::vector<int32_t>& keep,
                               std::vector<float>& out) {
    if (marks == nullptr || vocab <= 0 || guarded.size() != (size_t) vocab || out.size() != (size_t) vocab) return 0;
    int64_t n = 0;
    for (const int32_t id : keep)
        if (mark_token(marks, id, vocab, kMarkWord) && out[(size_t) id] != guarded[(size_t) id]) {
            out[(size_t) id] = guarded[(size_t) id];
            ++n;
        }
    return n;
}

/// A verify window's lowered rows: bit t set = row t reads the word guard's array.  Row t follows `tail[0..n_tail)` then
/// `win[0..t]` (guard_release_rows' row): it is lowered when win[t] is kMarkAfter, or is kMarkNeutral and the token before
/// it - win[t-1], the tail's last for row 0 - is kMarkAfter.  Drafting cannot change it: the two tokens are the ones plain
/// decode would have fed.
inline uint32_t word_guard_rows(const uint8_t* marks, int vocab, const int32_t* tail, int64_t n_tail, const int32_t* win, int T) {
    if (marks == nullptr) return 0;
    uint32_t rows = 0;
    for (int t = 0; t < T && t < 32; ++t) {
        bool low = mark_token(marks, win[t], vocab, kMarkAfter);
        if (!low && mark_token(marks, win[t], vocab, kMarkNeutral)) {
            const int32_t before = t > 0 ? win[t - 1] : (n_tail > 0 ? tail[n_tail - 1] : -1);
            low = mark_token(marks, before, vocab, kMarkAfter);
        }
        if (low) rows |= 1u << t;
    }
    return rows;
}

// ---- QuantLab (12/07) THE SCRIPT GUARD'S UTF-8 PIECES.
//
// A character the guard lowers can still be written in pieces.  "你" (E4 BD A0) is the token 你, which the class table lowers,
// and also the tokens [E4 BD] + [A0], which say nothing on their own (0xFF): a Sync-XS reply under the strongest guard wrote
// it so (12/07, run-g5).  A table alone cannot close that - E4 BD also begins 何 and 使, which a Japanese reply writes - so the
// rows do.  `--token-pieces FILE` (the server writes it beside the classes: terminal/serve/script_guard.py, token_pieces)
// gives the UTF-8 shape of every token that holds a piece of a character - the continuation bytes it starts with, and the
// unfinished character it ends with - and the class of every code point of U+0000..U+FFFF.  A row that follows an
// unfinished character (the tokens before it end in one) lowers, by the guard's bias, each token that would finish it as a
// character the guard lowers (guard_token's rule on that character's class), or would extend it into a start that no
// character the guard keeps can be finished from.  Every other token of that row, and every row that follows no unfinished
// character, reads what it read before.  The server's class table does the other half: a token that ENDS in such a dead
// start has the class of what it can still become, so the row before already lowers it (script_guard.py, token_classes).
//
// Only the 3-byte characters (U+0800..U+FFFF) have classes the guard lowers: a 2-byte one (U+0080..U+07FF) says nothing, and
// a 4-byte one says nothing or is kept by every class (script_guard.py, char_class).  Their pieces are left alone.
inline constexpr uint32_t kPieceCount = 7u;   ///< lead: the continuation bytes the token starts with (1..3; 4 = four or more)
inline constexpr uint32_t kPieceRest = 8u;    ///< lead: other bytes follow them
// lead bits 8..31: the first three of those bytes (the first in 8..15).  tail, and an unfinished character: bits 0..1 its
// length (1..3), bits 8..31 its bytes (the lead byte in 8..15).  0 = none.

struct GuardPieces {
    std::vector<uint32_t> lead;   ///< per token id (0: it starts with no continuation byte)
    std::vector<uint32_t> tail;   ///< per token id: the unfinished character it ends with (0: none)
    std::vector<int32_t> cont;    ///< the ids whose lead is not 0: the only tokens a row after an unfinished character lowers
    std::vector<uint8_t> cls;     ///< the class of every code point of U+0000..U+FFFF (0xFF: it says nothing)
    std::vector<uint8_t> or2;     ///< per first two bytes of a 3-byte character (16 * 64): OR of the classes it can become (0: none)
    bool on() const { return !lead.empty() && cls.size() == 65536 && or2.size() == 1024; }
};

inline int utf8_seq_len(uint32_t b) { return b >= 0xC2 && b <= 0xDF ? 2 : (b >= 0xE0 && b <= 0xEF ? 3 : (b >= 0xF0 && b <= 0xF4 ? 4 : 0)); }

/// The code point of the 3-byte character b0 b1 b2, or -1 when the bytes are not one (an overlong form, a surrogate).
inline int32_t utf8_cp3(uint32_t b0, uint32_t b1, uint32_t b2) {
    if (b0 < 0xE0 || b0 > 0xEF || (b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return -1;
    if ((b0 == 0xE0 && b1 < 0xA0) || (b0 == 0xED && b1 > 0x9F)) return -1;
    return (int32_t) (((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu));
}

/// A class byte the guard lowers: guard_token's rule (0xFF, a character that says nothing, is never lowered).
inline bool guard_class(uint8_t c, const ScriptGuard& g) { return (c & g.need) == 0 && (c & g.spare) == 0; }

/// The unfinished character after token `tok`, when `pend` was the one before it (0: none).
inline uint32_t piece_next(const GuardPieces& P, uint32_t pend, int32_t tok) {
    if (tok < 0 || (size_t) tok >= P.lead.size()) return 0;       // a pad, an id past the table: nothing is left unfinished
    const uint32_t ld = P.lead[(size_t) tok], tl = P.tail[(size_t) tok];
    if (ld == 0) return tl;                                         // it begins with a character of its own
    const bool rest = (ld & kPieceRest) != 0;
    if (pend == 0) return rest ? tl : 0;                            // stray continuation bytes: nothing to finish
    const int have = (int) (pend & 3u), need = utf8_seq_len((pend >> 8) & 0xFFu) - have;
    const int n = (int) (ld & kPieceCount);
    if (n >= need || rest) return rest ? tl : 0;                    // finished (bytes past it are stray), or broken by a new start
    uint32_t out = pend & ~3u;                                      // still unfinished: its bytes go on
    for (int k = 0; k < n; ++k) out |= ((ld >> (8 * (k + 1))) & 0xFFu) << (8 * (have + 1 + k));
    return out | (uint32_t) (have + n);
}

/// The unfinished character after toks[0..n), 0 when they end in none.  The last few tokens decide it: a token that begins with
/// a byte of its own starts afresh, and four tokens of continuation bytes alone finish (or break) any character.
inline uint32_t piece_pending(const GuardPieces& P, const int32_t* toks, int64_t n) {
    if (toks == nullptr || n <= 0 || P.lead.empty()) return 0;
    int64_t j = n - 1;
    for (; j >= 0 && n - j <= 4; --j) {
        const int32_t t = toks[j];
        const uint32_t ld = t >= 0 && (size_t) t < P.lead.size() ? P.lead[(size_t) t] : 0;
        if (ld == 0 || (ld & kPieceRest) != 0) break;
    }
    if (j < 0 || n - j > 4) return 0;
    uint32_t pend = 0;
    for (int64_t k = j; k < n; ++k) pend = piece_next(P, pend, toks[k]);
    return pend;
}

/// The tokens a row lowers after the unfinished character `pend`: each of P.cont that finishes it as a character the guard
/// lowers, or extends a 3-byte character's first byte into a start no kept character follows.  A token the class table lowers
/// already (`cls`, guard_token) is not lowered twice.  `out` is cleared first.
inline void piece_lowered(const GuardPieces& P, const uint8_t* cls, int vocab, const ScriptGuard& g, uint32_t pend,
                          std::vector<int32_t>& out) {
    out.clear();
    if (pend == 0 || !g.on() || !P.on()) return;
    const uint32_t b0 = (pend >> 8) & 0xFFu, b1 = (pend >> 16) & 0xFFu;
    const int have = (int) (pend & 3u);
    if (utf8_seq_len(b0) != 3 || have < 1 || have > 2) return;
    for (const int32_t id : P.cont) {
        if (cls != nullptr && guard_token(cls, id, vocab, g)) continue;
        const uint32_t ld = P.lead[(size_t) id];
        const uint32_t c1 = (ld >> 8) & 0xFFu, c2 = (ld >> 16) & 0xFFu;
        int32_t cp = -1;
        if (have == 2) cp = utf8_cp3(b0, b1, c1);                                  // b0 b1 + c1
        else if ((int) (ld & kPieceCount) >= 2) cp = utf8_cp3(b0, c1, c2);         // b0 + c1 c2
        else if ((ld & kPieceRest) == 0) {                                         // b0 + c1, still unfinished: a dead start?
            const uint8_t o = P.or2[(size_t) (((b0 & 0x0Fu) << 6) | (c1 & 0x3Fu))];
            if (o != 0 && guard_class(o, g)) out.push_back(id);
            continue;
        }
        if (cp >= 0 && guard_class(P.cls[(size_t) cp], g)) out.push_back(id);
    }
}

/// A solo verify window's rows that follow an unfinished character, with what each lowers: flat indices (row0 + t) * vocab + id
/// into the window's logits, appended to `out`.  Row t follows tail[0..n_tail) (the reply) then win[0..t] - guard_release_rows'
/// row - and is left alone when bit t of `released` is set (it reads the request's own bias).  Returns how many it appended.
inline size_t guard_piece_rows(const GuardPieces& P, const uint8_t* cls, int vocab, const ScriptGuard& g, const int32_t* tail,
                               int64_t n_tail, const int32_t* win, int T, uint32_t released, int row0, std::vector<int32_t>& out) {
    if (!P.on() || !g.on() || win == nullptr || T <= 0) return 0;
    const size_t before = out.size();
    uint32_t pend = piece_pending(P, tail, n_tail);
    std::vector<int32_t> ids;
    for (int t = 0; t < T && t < 32; ++t) {
        pend = piece_next(P, pend, win[t]);
        if (pend == 0 || ((released >> t) & 1u) != 0) continue;
        piece_lowered(P, cls, vocab, g, pend, ids);
        for (const int32_t id : ids) out.push_back((int32_t) ((int64_t) (row0 + t) * vocab + id));
    }
    return out.size() - before;
}

/// The same rule for row t of a BATCH window (row u feeds `tokens[u]` into slot `rows[u]`): the unfinished character after the
/// slot's reply tail and this window's tokens of the same slot up to and including row t, past the slot's first `skip` rows
/// (prompt tokens before its reply: such a row follows nothing unfinished).  0: none.  piece_lowered gives what the row lowers.
inline uint32_t guard_piece_slot_row(const GuardPieces& P, const int* rows, const int32_t* tokens, int t, const int32_t* tail,
                                     int64_t n_tail, int skip = 0) {
    if (!P.on() || rows == nullptr || tokens == nullptr || t < 0) return 0;
    int mine = 0;
    for (int u = 0; u <= t; ++u) mine += rows[u] == rows[t];
    if (mine <= skip) return 0;
    uint32_t pend = skip > 0 ? 0 : piece_pending(P, tail, n_tail);
    int k = 0;
    for (int u = 0; u <= t; ++u) {
        if (rows[u] != rows[t] || ++k <= skip) continue;
        pend = piece_next(P, pend, tokens[u]);
    }
    return pend;
}

/// QuantLab (12/07) the bias row t of a solo window was SAMPLED with, added on the host to `row` (its `vocab` logits as the head
/// left them): the array the sampler's row_bias (kernels/cuda/sampler.cu) gives the row - `alt` when bit t of `alt_rows` is set
/// (a released row: the request's own bias, empty = none), else `alt2` when bit t of `alt2_rows` is set and it is not empty (the
/// word guard's lowered row), else `base` (set_logit_bias's: the guarded array, or the request's own) - then the UTF-8 pieces the
/// row lowered: `piece_idx` (flat, row * vocab + id; set_piece_rows) by `piece_bias`, each token once, as logits_lower_at does.
/// A token picked on the host from that row (STRATA_QL_THINK_NO_EOS's replacement) then obeys what the draw obeyed: before,
/// the replacement read the raw row, so a guarded reply whose first draw was a stop token got the raw argmax - 你好 under
/// "strata_script_guard": 100 (12/07, the guard smoke's 16 seeds, 3 to 6 a run).  An array of another size adds nothing.
inline void add_sampled_row_bias(float* row, int64_t vocab, int t, const std::vector<float>& base, const std::vector<float>& alt,
                                 uint32_t alt_rows, const std::vector<float>& alt2, uint32_t alt2_rows, const int32_t* piece_idx,
                                 size_t n_piece, float piece_bias) {
    if (row == nullptr || vocab <= 0 || t < 0 || t >= 32) return;
    const uint32_t bit = 1u << t;
    const std::vector<float>& b = (alt_rows & bit) != 0                    ? alt
                                  : ((alt2_rows & bit) != 0 && !alt2.empty()) ? alt2
                                                                             : base;
    if (b.size() == (size_t) vocab)
        for (int64_t v = 0; v < vocab; ++v) row[v] += b[(size_t) v];
    if (piece_idx == nullptr || n_piece == 0) return;
    std::vector<int64_t> ids;
    const int64_t lo = (int64_t) t * vocab, hi = lo + vocab;
    for (size_t i = 0; i < n_piece; ++i)
        if (piece_idx[i] >= lo && piece_idx[i] < hi) ids.push_back(piece_idx[i] - lo);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    for (const int64_t id : ids) row[id] -= piece_bias;
}

/// `--token-pieces FILE` (script_guard.py, token_pieces): "SGP1", the vocabulary's size, the number of entries, then per entry
/// (id, lead, tail) - uint32, little-endian, each id once - then one class byte per code point of U+0000..U+FFFF.  False with
/// the reason when it cannot be read, is for another vocabulary, or does not hold that shape.
inline bool load_token_pieces(const std::string& path, int vocab, GuardPieces& out, std::string& error) {
    out = GuardPieces{};
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { error = "cannot open " + path; return false; }
    std::vector<uint8_t> buf;
    uint8_t chunk[1 << 16];
    for (size_t got = 0; (got = std::fread(chunk, 1, sizeof chunk, f)) > 0 && buf.size() < (64u << 20);) buf.insert(buf.end(), chunk, chunk + got);
    std::fclose(f);
    auto u32 = [&buf](size_t at) {
        return (uint32_t) buf[at] | ((uint32_t) buf[at + 1] << 8) | ((uint32_t) buf[at + 2] << 16) | ((uint32_t) buf[at + 3] << 24);
    };
    if (buf.size() < 12 || buf[0] != 'S' || buf[1] != 'G' || buf[2] != 'P' || buf[3] != '1') {
        error = path + " is not a token pieces table (SGP1)";
        return false;
    }
    const uint32_t nv = u32(4), ne = u32(8);
    if (vocab <= 0 || nv != (uint32_t) vocab) {
        error = path + " is for " + std::to_string(nv) + " tokens, not " + std::to_string(vocab);
        return false;
    }
    if (ne > nv || buf.size() != 12 + (size_t) ne * 12 + 65536) {
        error = path + " does not hold " + std::to_string(ne) + " entries and the 65536 classes";
        return false;
    }
    auto cont_byte = [](uint32_t b) { return b >= 0x80 && b <= 0xBF; };
    GuardPieces P;
    P.lead.assign((size_t) vocab, 0);
    P.tail.assign((size_t) vocab, 0);
    std::vector<uint8_t> seen((size_t) vocab, 0);
    for (uint32_t e = 0; e < ne; ++e) {
        const size_t at = 12 + (size_t) e * 12;
        const uint32_t id = u32(at), ld = u32(at + 4), tl = u32(at + 8);
        bool ok = id < (uint32_t) vocab && !seen[id] && (ld != 0 || tl != 0);
        if (ok && ld != 0) {
            const int n = (int) (ld & kPieceCount);
            ok = n >= 1 && n <= 4 && (ld & 0xF0u) == 0;
            for (int k = 0; ok && k < 3; ++k) {
                const uint32_t b = (ld >> (8 * (k + 1))) & 0xFFu;
                ok = k < n ? cont_byte(b) : b == 0;
            }
        }
        if (ok && tl != 0) {
            const int len = (int) (tl & 3u);
            ok = len >= 1 && (tl & 0xFCu) == 0 && utf8_seq_len((tl >> 8) & 0xFFu) > len;
            for (int k = 1; ok && k < 3; ++k) {
                const uint32_t b = (tl >> (8 * (k + 1))) & 0xFFu;
                ok = k < len ? cont_byte(b) : b == 0;
            }
        }
        if (!ok) {
            error = path + ": entry " + std::to_string(e) + " is not a token's pieces";
            return false;
        }
        seen[id] = 1;
        P.lead[id] = ld;
        P.tail[id] = tl;
        if (ld != 0) P.cont.push_back((int32_t) id);
    }
    P.cls.assign(buf.end() - 65536, buf.end());
    P.or2.assign(1024, 0);
    for (uint32_t b0 = 0xE0; b0 <= 0xEF; ++b0)
        for (uint32_t b1 = 0x80; b1 <= 0xBF; ++b1) {
            uint8_t o = 0;
            for (uint32_t b2 = 0x80; b2 <= 0xBF; ++b2)
                if (const int32_t cp = utf8_cp3(b0, b1, b2); cp >= 0) o |= P.cls[(size_t) cp];
            P.or2[(size_t) (((b0 & 0x0Fu) << 6) | (b1 & 0x3Fu))] = o;
        }
    out = std::move(P);
    return true;
}
} // namespace strata::core
