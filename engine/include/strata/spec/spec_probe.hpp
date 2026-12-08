// include/strata/spec/spec_probe.hpp - QuantLab (12/08, the MTP window formula): a start-up measurement of this machine's window
// costs (STRATA_SPEC_AUTO_PROBE=1) and the drafts' calibration table (STRATA_SPEC_CALIB_LOG=1).  Header only, no device types.
//
// The formula (the manager's 18:10 paper, from mtpc1 + mtpc2): a window grows by draft k while the chance that drafts 1..k are all
// accepted pays for the rows it adds, prod_{j<=k} a_j(p_j) >= dC / m*, where dC is what a row adds to a window (verify + draft) and m*
// the time of a generated token.  With calibrated drafts (a ~ p) the product floor is theta ~ dC / m* = r * C(1) / m*, r = dC / C(1).
// The probe measures C(1) and C(S) on this machine once, in the first requests after the start, and fixes theta = clamp(k_cal * r, lo,
// hi) for the process: k_cal carries C(1) / m* and the drafts' calibration, and is to be fixed from the calibration table below.
// (Audit 10) dC = dV + d: dV = (C(S) - C(1)) / (S - 1) from the forced windows, whose times do not see d (the next chain's length does
// not depend on the forced T); d, what one more draft step costs, from the draft calls of the same span (add_draft).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace strata::spec {

struct SpecProbe {
    bool on = false;
    int warm = 10;        ///< unforced MTP windows first: the seats are cold right after the start (their times are not used)
    int per_size = 6;     ///< times of each size (the median of them)
    int S = 4;            ///< the wide size (the widest MTP window; fit() lowers it to a narrower request's before the first T = S time)
    double k_cal = 1.0, lo = 0.05, hi = 0.95;
    bool kcal_ignored = false;   ///< (audit 10) STRATA_SPEC_AUTO_KCAL was not a positive number: the default stays, and the start line says so
    int warm_seen = 0;
    int after_warm = 0;          ///< (audit 10) windows since the warm-up, forced or not: past max_after_warm() the probe gives up
    int dropped_run = 0;         ///< (audit 10) forced windows in a row it could not use: at max_dropped_run() it gives up
    bool S_locked = false;       ///< the first T = S time fixes S
    std::vector<double> t1, tS;
    std::vector<int> d_steps;    ///< (audit 10) the draft calls in the probe's span: the steps each drafted ...
    std::vector<double> d_ms;    ///< ... and its time
    bool done = false, ok = false;
    double C1 = 0.0, CS = 0.0, dV = 0.0, d_step = 0.0, dC = 0.0, r = 0.0, theta = 0.0;
    const char* d_method = "";
    const char* why = "";

    int max_after_warm() const { return 30 * per_size + 20; }
    int max_dropped_run() const { return 2 * per_size; }

    static double env_d(const char* k, double d) {
        const char* v = std::getenv(k);
        return v != nullptr && v[0] != '\0' ? std::atof(v) : d;
    }
    static int env_i(const char* k, int d) {
        const char* v = std::getenv(k);
        return v != nullptr && v[0] != '\0' ? std::atoi(v) : d;
    }
    /// A positive finite number from the variable, else `d` (`bad` set when the variable is there but is not one).
    static double env_pos(const char* k, double d, bool& bad) {
        const char* v = std::getenv(k);
        if (v == nullptr || v[0] == '\0') return d;
        char* end = nullptr;
        const double x = std::strtod(v, &end);
        if (end == v || *end != '\0' || !std::isfinite(x) || !(x > 0.0)) {
            bad = true;
            return d;
        }
        return x;
    }
    /// STRATA_SPEC_AUTO_PROBE=1 (off otherwise); STRATA_SPEC_AUTO_WARM, _N (times a size), _KCAL (a positive number), _LO, _HI.
    static SpecProbe from_env(int S) {
        SpecProbe p;
        const char* v = std::getenv("STRATA_SPEC_AUTO_PROBE");
        p.on = v != nullptr && v[0] == '1' && S >= 2;
        p.S = S;
        p.warm = std::max(0, env_i("STRATA_SPEC_AUTO_WARM", p.warm));
        p.per_size = std::clamp(env_i("STRATA_SPEC_AUTO_N", p.per_size), 1, 64);
        p.k_cal = env_pos("STRATA_SPEC_AUTO_KCAL", p.k_cal, p.kcal_ignored);
        p.lo = env_d("STRATA_SPEC_AUTO_LO", p.lo);
        p.hi = env_d("STRATA_SPEC_AUTO_HI", p.hi);
        return p;
    }
    /// After the warm windows and until done: every MTP window the caller can size is forced, T = 1 and T = S in turn.
    bool forcing() const { return on && !done && warm_seen >= warm; }
    /// The size to force the next window to (0: none).
    int force_T() const {
        if (!forcing()) return 0;
        return t1.size() <= tS.size() ? 1 : S;
    }
    /// (audit 10) The widest window the caller can run now: before the first T = S time, S comes down to it (a request whose MTP
    /// windows are narrower: --draft auto's --draft-mtp-spec), so the probe measures what it can run.
    void fit(int cap) {
        if (on && !done && !S_locked && cap >= 2 && cap < S) S = cap;
    }
    void give_up(const char* w) {
        done = true;
        ok = false;
        why = w;
    }
    void drop() {
        if (++dropped_run >= max_dropped_run()) give_up("its forced windows could not run at their sizes");
    }
    /// (audit 10) The caller could not run the size the probe asked for (it would have been cut): a dropped forced window.
    void skip() {
        if (forcing()) drop();
    }
    /// An MTP window ran: `forced` (by this probe) its size, `T`, and its time `ms`.  During the warm-up an unforced window counts
    /// toward it; afterwards every window counts toward max_after_warm(), and a forced one of another size (the caller had to clamp
    /// it) or with a time that is not a positive number is dropped.
    void add(bool forced, int T, double ms) {
        if (!on || done) return;
        if (warm_seen < warm) {
            if (!forced) ++warm_seen;
            return;
        }
        if (++after_warm > max_after_warm()) {
            give_up("it did not finish within its windows");
            return;
        }
        if (!forced) return;
        if (!(ms > 0.0) || !std::isfinite(ms) || (T != 1 && T != S)) {
            drop();
            return;
        }
        dropped_run = 0;
        if (T == 1) {
            t1.push_back(ms);
        } else {
            tS.push_back(ms);
            S_locked = true;
        }
        if ((int) t1.size() >= per_size && (int) tS.size() >= per_size) finish();
    }
    /// (audit 10) A draft call in the probe's span (after the warm-up): the steps it drafted and its time.  The forced window's time
    /// (round0 -> after the next draft) does not see d, what one more draft step costs: the next chain's length does not depend on
    /// the forced T.  So d is measured here and dC = dV + d.
    void add_draft(int steps, double ms) {
        if (!on || done || warm_seen < warm || steps < 1 || !(ms > 0.0) || !std::isfinite(ms)) return;
        if (d_steps.size() < 4096) {
            d_steps.push_back(steps);
            d_ms.push_back(ms);
        }
    }
    static double median(std::vector<double> v) {
        if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
        std::sort(v.begin(), v.end());
        const size_t m = v.size() / 2;
        return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
    }
    /// d from the draft calls: the least-squares slope of their time on their steps when the steps vary (two values or more, each
    /// with two calls or more), below 0 taken as 0; otherwise the median time of a step (an upper bound: it carries the round's
    /// catch-up too).  False when there is no call.
    static bool draft_step(const std::vector<int>& st, const std::vector<double>& ms, double& d, const char*& how) {
        const size_t n = std::min(st.size(), ms.size());
        if (n == 0) return false;
        int cnt[9] = {};
        for (size_t i = 0; i < n; ++i) ++cnt[std::clamp(st[i], 0, 8)];
        int values = 0;
        for (int c : cnt) values += c >= 2;
        if (values >= 2) {
            double mx = 0.0, my = 0.0;
            for (size_t i = 0; i < n; ++i) { mx += st[i]; my += ms[i]; }
            mx /= (double) n;
            my /= (double) n;
            double sxy = 0.0, sxx = 0.0;
            for (size_t i = 0; i < n; ++i) { sxy += (st[i] - mx) * (ms[i] - my); sxx += (st[i] - mx) * (st[i] - mx); }
            d = sxx > 0.0 ? sxy / sxx : 0.0;
            how = d >= 0.0 ? "slope" : "slope below 0, taken as 0";
            if (!(d >= 0.0)) d = 0.0;
            return true;
        }
        std::vector<double> per(n);
        for (size_t i = 0; i < n; ++i) per[i] = ms[i] / (double) std::max(1, st[i]);
        d = median(per);
        how = "median a step (the steps did not vary; an upper bound)";
        return std::isfinite(d);
    }
    /// theta = clamp(k_cal * r, lo, hi) (lo, hi kept inside [0, 1] and lo <= hi); NaN when r or k_cal is not a finite number.
    static double derive(double r, double k_cal, double lo, double hi) {
        if (!std::isfinite(r) || !std::isfinite(k_cal)) return std::numeric_limits<double>::quiet_NaN();
        lo = std::isfinite(lo) ? std::clamp(lo, 0.0, 1.0) : 0.0;
        hi = std::isfinite(hi) ? std::clamp(hi, lo, 1.0) : 1.0;
        return std::clamp(k_cal * r, lo, hi);
    }
    void finish() {
        done = true;
        ok = false;
        C1 = median(t1);
        CS = median(tS);
        dV = S > 1 ? (CS - C1) / (double) (S - 1) : 0.0;
        if (!draft_step(d_steps, d_ms, d_step, d_method)) {
            d_step = 0.0;
            d_method = "none (no draft call measured)";
        }
        dC = dV + d_step;   // (audit 10) the formula's dC: what a row adds in the verify and in the draft
        r = C1 > 0.0 ? dC / C1 : std::numeric_limits<double>::quiet_NaN();
        if (!(C1 > 0.0) || !std::isfinite(C1) || !std::isfinite(CS)) { why = "C(1) is not a positive time"; return; }
        if (!(dV > 0.0) || !std::isfinite(dV) || !std::isfinite(dC)) { why = "a wider window did not take longer"; return; }
        theta = derive(r, k_cal, lo, hi);
        ok = std::isfinite(theta) && theta > 0.0;
        if (!ok) why = "theta is not a positive number";
    }
};

/// STRATA_SPEC_CALIB_LOG=1: what the verifier really accepted against the MTP drafts' own probabilities - by step k of the window and
/// probability bin (a_k(p)), and by bin of the product of the window's probabilities so far (prod a) - to check the formula.  Draft k
/// is judged when every draft before it in the window was accepted; the product rows count every offered draft (its event is "drafts
/// 1..k all accepted").  Bins: [b / 10, (b + 1) / 10), a NaN in bin 0, 1.0 in bin 9.
struct SpecCalib {
    static constexpr int kSteps = 8, kBins = 10;
    int64_t windows = 0;
    int64_t step_n[kSteps][kBins] = {}, step_a[kSteps][kBins] = {};
    int64_t prod_n[kBins] = {}, prod_a[kBins] = {};

    static int bin(double p) {
        if (!(p >= 0.0)) return 0;
        if (!(p < 1.0)) return kBins - 1;   // (audit 10) 1, +inf, anything larger: no int conversion out of range
        return std::min(kBins - 1, (int) (p * kBins));
    }
    /// One verified MTP window: its drafts' probabilities p[0 .. offered - 1], and how many of them the verifier took (0 .. offered).
    void add(const float* p, int offered, int accepted) {
        offered = std::clamp(offered, 0, kSteps);
        accepted = std::clamp(accepted, 0, offered);
        if (offered <= 0 || p == nullptr) return;
        ++windows;
        double chain = 1.0;
        for (int k = 0; k < offered; ++k) {
            chain *= (double) p[k];
            const int pb = bin(chain);
            ++prod_n[pb];
            if (k < accepted) ++prod_a[pb];
            if (k <= accepted) {
                const int b = bin((double) p[k]);
                ++step_n[k][b];
                if (k < accepted) ++step_a[k][b];
            }
        }
    }
    /// "windows N; step1 5:120/85 6:33/30; step2 ...; prod 2:10/3 ..." (bin:judged/accepted, bins with nothing left out)
    std::string summary(int steps) const {
        std::string s = "windows " + std::to_string((long long) windows);
        char b[48];
        for (int k = 0; k < std::clamp(steps, 0, kSteps); ++k) {
            s += "; step" + std::to_string(k + 1);
            for (int i = 0; i < kBins; ++i)
                if (step_n[k][i] > 0) {
                    std::snprintf(b, sizeof(b), " %d:%lld/%lld", i, (long long) step_n[k][i], (long long) step_a[k][i]);
                    s += b;
                }
        }
        s += "; prod";
        for (int i = 0; i < kBins; ++i)
            if (prod_n[i] > 0) {
                std::snprintf(b, sizeof(b), " %d:%lld/%lld", i, (long long) prod_n[i], (long long) prod_a[i]);
                s += b;
            }
        return s;
    }
};

}  // namespace strata::spec
