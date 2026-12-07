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
} // namespace strata::core
