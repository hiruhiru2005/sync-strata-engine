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
} // namespace strata::core
