// include/strata/spec/window_rule.hpp - which rule picks a round's verify window, by the round's ACTIVE draft source.
//
// `use_mtp` means "the MTP layer is loaded"; with DFlash2 it stays true because the MTP is the fallback.  The decisions below
// read what the MTP chain just produced (the cost-aware rule's `chain_rows`, the draft probabilities), so they apply only when
// the MTP chain is the source of this round's candidates.  With DFlash2 as the source, `chain_rows` is never written (the chain
// callback does not run) and would pin the window at one row.  Header only, no device types: the CLI loop and the serve loop of
// every backend call it.
#pragma once

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>

namespace strata::spec {

/// QuantLab (12/08, the window formula): the MTP chain's per-step floors and a product floor.  Draft k of a window (k = 0, 1, 2...
/// counted from the window's first draft) is kept only while its probability is at least min_p[min(k, n - 1)] (--spec-min-p a,b,c)
/// AND the product of the window's probabilities up to it is at least `conf` (--mtp-conf P / STRATA_MTP_CONF; 0: off).  The first
/// draft that fails ends the window, and the MTP chain stops there (MtpDrafter::set_chain_rule): the drafts after it are not computed.
/// One --spec-min-p value and no product floor is the old rule: active() is false and every caller keeps its old code for it.  A NaN
/// probability fails both tests.
struct MtpDraftRule {
    static constexpr int kMaxSteps = 8;
    float min_p[kMaxSteps] = {};
    int n = 0;            ///< floors given (0: none, 1: the old single --spec-min-p)
    double conf = 0.0;    ///< the product floor (0: off)

    bool active() const { return n > 1 || conf > 0.0; }
    float floor_at(int k) const { return n > 0 ? min_p[std::min(std::max(k, 0), n - 1)] : 0.0f; }
    /// Draft k with probability p: `chain` is the product of the window's drafts before k (1 at k = 0) and is updated.
    bool keep(int k, float p, double& chain) const {
        if (!(p >= floor_at(k))) return false;
        chain *= (double) p;
        return conf <= 0.0 || chain >= conf;
    }
    /// How many of the window's leading drafts p[0 .. avail - 1] are kept (0 .. avail).
    int kept(const float* p, int avail) const {
        double chain = 1.0;
        int k = 0;
        while (k < avail && keep(k, p[k], chain)) ++k;
        return k;
    }
    /// The loosest floor: for a drafter whose own stop is one --spec-min-p value, so that it never stops before this rule would.
    float loosest() const {
        float m = n > 0 ? min_p[0] : 0.0f;
        for (int i = 1; i < n; ++i) m = std::min(m, min_p[i]);
        return m;
    }
    static MtpDraftRule single(double p) {
        MtpDraftRule r;
        r.n = 1;
        r.min_p[0] = (float) p;
        return r;
    }
};

/// --spec-min-p with a comma: "0.50,0.65,0.75" (up to kMaxSteps values in [0, 1]; an empty or unreadable part is an error: false).
/// Without a comma the caller keeps std::atof (the old reading).  (strtod reads the decimal point of the process's locale, as std::atof
/// did; generate.cpp and core/ set no locale, so it is the C locale's ".".)
inline bool parse_min_p_list(const char* s, MtpDraftRule& r) {
    MtpDraftRule out;
    const char* c = s;
    while (true) {
        char* end = nullptr;
        const double v = std::strtod(c, &end);
        if (end == c || !std::isfinite(v) || v < 0.0 || v > 1.0 || out.n >= MtpDraftRule::kMaxSteps) return false;
        out.min_p[out.n++] = (float) v;
        if (*end == '\0') break;
        if (*end != ',') return false;
        c = end + 1;
    }
    out.conf = r.conf;
    r = out;
    return true;
}

/// gated_proposal_usable's "the window has its own rule" (STRATA_SPEC_PROB keeps the older acceptance rule then): the cost rule,
/// DFlash2, --spec-t-cycle, --spec-corrupt, and (12/08) the MTP's per-step / product floors.
inline bool window_has_own_rule(bool spec_cost, bool df2, bool t_cycle, bool corrupt, bool mtp_rule) {
    return spec_cost || df2 || t_cycle || corrupt || mtp_rule;
}

struct WindowRuleIn {
    bool use_mtp = false;        ///< the MTP layer is loaded (a fallback beside DFlash2 counts)
    bool draft_on = false;       ///< some drafter proposes (the MTP, or DFlash2 alone with no MTP loaded)
    bool df2_active = false;     ///< DFlash2 drew this round's candidates (CLI: use_df2; serve: this request's drafter)
    bool spec_cost = false;      ///< STRATA_SPEC_COST=1: the cost-aware MTP window
    bool first_window = false;   ///< the prompt's last token alone: the caller sets its own width afterwards
    int chain_rows = 1;          ///< the window the cost rule kept in the MTP chain just drafted (MTP only)
    int cap = 1;                 ///< S_mtp: the widest window of this source
    int start = 1;               ///< the width before any rule (CLI: cap; serve: cap with the MTP, 1 without)
    double spec_min_p = 0.0;     ///< --spec-min-p: stop at the first draft whose probability is below it (0: off)
    double draft_conf = 0.0;     ///< --draft-conf: DFlash2's window ends where the product of the probabilities falls below it (0: off)
    const float* dprob = nullptr;   ///< the drafts' probabilities, dprob[j] for draft j (the row j + 1 of the window)
    const MtpDraftRule* mtp_rule = nullptr;   ///< (12/08) the MTP's per-step / product floors; used when active() and the MTP drew
};

/// The cost-aware MTP window applies only to the MTP chain's own candidates.
inline bool cost_window_applies(bool use_mtp, bool spec_cost, bool df2_active, bool first_window) {
    return use_mtp && spec_cost && !df2_active && !first_window;
}

/// The MTP's q lists (STRATA_SPEC_PROB) are the proposal law only for candidates the MTP drew.
inline bool mtp_q_applies(bool use_mtp, bool df2_active, bool mtp_prob, bool from_lookup, bool first_window, int mtp_rows) {
    return use_mtp && !df2_active && mtp_prob && !from_lookup && !first_window && mtp_rows > 1;
}

/// DFlash2 with a LONG suffix match: the lookup window is taken without a DFlash2 draft round.  The choice "lookup or DFlash2" needs the draft only to
/// test that its first token agrees; when the match is long the lookup is the likelier winner and the draft (2.4 ms on Metal, 1.2 ms on the RTX PRO
/// 5000) would be thrown away.  The round's draft is then DEFERRED to the start of the next iteration, where the policy decides (lookup: the committed
/// rows only update the drafter's ring; otherwise the draft is made then, from the same taps).  min_match 0 = off.
inline bool skip_draft_for_lookup(bool df2_active, int min_match, int lookup_k, int match) {
    return df2_active && min_match > 0 && lookup_k > 0 && match >= min_match;
}

/// STRATA_DF2_LOOKUP_SKIP=N (match length in tokens; 0 = off).  `build_default`: what a build without the variable uses (Metal 8, others 0 until measured).
inline int df2_lookup_skip_min(int build_default) {
    static const int v = [build_default] {
        const char* e = std::getenv("STRATA_DF2_LOOKUP_SKIP");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : build_default;
    }();
    return v;
}

inline int choose_window(const WindowRuleIn& in) {
    int T = in.start;
    if (cost_window_applies(in.use_mtp, in.spec_cost, in.df2_active, in.first_window)) {
        T = std::clamp(in.chain_rows, 1, in.cap);
    } else if (in.draft_on && in.use_mtp && !in.df2_active && in.mtp_rule != nullptr && in.mtp_rule->active() && in.dprob != nullptr) {
        T = 1 + in.mtp_rule->kept(in.dprob, std::max(0, in.cap - 1));   // (12/08) the same test as the chain's stop
    } else if (in.draft_on && in.spec_min_p > 0.0 && in.dprob != nullptr) {
        T = 1;
        while (T < in.cap && in.dprob[T - 1] >= (float) in.spec_min_p) ++T;
    }
    if (in.df2_active && in.draft_conf > 0.0 && in.dprob != nullptr) {   // DFlash2's own confidence: every draft so far holds
        T = 1;
        double chain = 1.0;
        while (T < in.cap && (chain *= (double) in.dprob[T - 1]) >= in.draft_conf) ++T;
    }
    return T;
}

// (An opt-in calibrated DFlash2 window gate, STRATA_DF2_GATE / STRATA_DF2_ROW_MS, was removed in 0.2.13: it measured 2.7-4.9% slower.)

}  // namespace strata::spec
