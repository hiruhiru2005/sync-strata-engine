// include/strata/spec/spec_probe.hpp - QuantLab (12/08, the MTP window formula): a start-up measurement of this machine's window
// costs (STRATA_SPEC_AUTO_PROBE=1) and the drafts' calibration table (STRATA_SPEC_CALIB_LOG=1).  Header only, no device types.
//
// The formula (the manager's 18:10 paper, from mtpc1 + mtpc2): a window grows by draft k while the chance that drafts 1..k are all
// accepted pays for the rows it adds, prod_{j<=k} a_j(p_j) >= dC / m*, where dC is what a row adds to a window (verify + draft) and m*
// the time of a generated token.  With calibrated drafts (a ~ p) the product floor is theta ~ dC / m* = r * C(1) / m*, r = dC / C(1).
// The probe measures C(1) and C(S) on this machine once, in the first requests after the start, and fixes theta = clamp(k_cal * r, lo,
// hi) for the process: k_cal carries C(1) / m* and the drafts' calibration, and is to be fixed from the calibration table below.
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
    int S = 4;            ///< the wide size (the request's widest MTP window)
    double k_cal = 1.0, lo = 0.05, hi = 0.95;
    int warm_seen = 0;
    std::vector<double> t1, tS;
    bool done = false, ok = false;
    double C1 = 0.0, CS = 0.0, dC = 0.0, r = 0.0, theta = 0.0;
    const char* why = "";

    static double env_d(const char* k, double d) {
        const char* v = std::getenv(k);
        return v != nullptr && v[0] != '\0' ? std::atof(v) : d;
    }
    static int env_i(const char* k, int d) {
        const char* v = std::getenv(k);
        return v != nullptr && v[0] != '\0' ? std::atoi(v) : d;
    }
    /// STRATA_SPEC_AUTO_PROBE=1 (off otherwise); STRATA_SPEC_AUTO_WARM, _N (times a size), _KCAL, _LO, _HI.
    static SpecProbe from_env(int S) {
        SpecProbe p;
        const char* v = std::getenv("STRATA_SPEC_AUTO_PROBE");
        p.on = v != nullptr && v[0] == '1' && S >= 2;
        p.S = S;
        p.warm = std::max(0, env_i("STRATA_SPEC_AUTO_WARM", p.warm));
        p.per_size = std::clamp(env_i("STRATA_SPEC_AUTO_N", p.per_size), 1, 64);
        p.k_cal = env_d("STRATA_SPEC_AUTO_KCAL", p.k_cal);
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
    /// An MTP window ran: `forced` (by this probe) its size, `T`, and its time `ms`.  Unforced windows count toward the warm-up only; a
    /// forced window of another size (the caller had to clamp it) or a time that is not a positive number is dropped.
    void add(bool forced, int T, double ms) {
        if (!on || done) return;
        if (!forced) {
            if (warm_seen < warm) ++warm_seen;
            return;
        }
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        if (T == 1) t1.push_back(ms);
        else if (T == S) tS.push_back(ms);
        if ((int) t1.size() >= per_size && (int) tS.size() >= per_size) finish();
    }
    static double median(std::vector<double> v) {
        if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
        std::sort(v.begin(), v.end());
        const size_t m = v.size() / 2;
        return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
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
        dC = S > 1 ? (CS - C1) / (double) (S - 1) : 0.0;
        r = C1 > 0.0 ? dC / C1 : std::numeric_limits<double>::quiet_NaN();
        if (!(C1 > 0.0) || !std::isfinite(C1) || !std::isfinite(CS)) { why = "C(1) is not a positive time"; return; }
        if (!(dC > 0.0) || !std::isfinite(dC)) { why = "a wider window did not take longer"; return; }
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
