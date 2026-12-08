// src/spec/window_rule_test.cpp - which rule picks the verify window, and whose q lists judge the candidates (spec/window_rule.hpp).
//
// DFlash2 runs with the MTP layer loaded beside it as the fallback (use_mtp stays true).  Before this rule existed, the cost-aware
// window (STRATA_SPEC_COST=1, a GB10 default) read `chain_rows`, which only the MTP chain writes, so DFlash2 candidates were
// verified one row at a time; and the MTP's q lists (STRATA_SPEC_PROB=1) were attached to DFlash2's windows.  The tests:
//   1. the table of the fixed cases (DFlash2 + cost rule with and without --draft-conf / --spec-min-p);
//   2. the DEFAULT PATH IS UNCHANGED: for every input the old inline code handled correctly (MTP as the source, any flags;
//      DFlash2 with --draft-conf > 0 or with the cost rule off) a copy of the old code returns the same window;
//   3. the q rule.
//   4.-9. (QuantLab 12/08, the MTP window formula) the per-step / product floors, the old single rule kept, the chain's stop and the
//      window agreeing, the gated rule's guard, the start-up probe's formula and the calibration table (spec/spec_probe.hpp);
//   10. (engine 2's audit 10) the probe always ends (fit, 2 N dropped in a row, 30 N + 20 windows), dC = dV + d, the bins' upper
//      edge, STRATA_SPEC_AUTO_KCAL that is not a positive number.
#include "strata/spec/window_rule.hpp"
#include "strata/spec/spec_probe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

using namespace strata::spec;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// the inline code of f-0291-df2-mem 96f0307aa (the min-p rule on `draft_on`, the cost rule on use_mtp; CLI loop; the serve loop differs only in the start value and in first_window, which both callers
// overwrite afterwards)
int old_rule(const WindowRuleIn& in) {
    int T = in.start;
    if (in.use_mtp && in.spec_cost && !in.first_window) {
        T = std::clamp(in.chain_rows, 1, in.cap);
    } else if (in.draft_on && in.spec_min_p > 0.0) {
        T = 1;
        while (T < in.cap && in.dprob[T - 1] >= (float) in.spec_min_p) ++T;
    }
    if (in.df2_active && in.draft_conf > 0.0) {
        T = 1;
        double chain = 1.0;
        while (T < in.cap && (chain *= (double) in.dprob[T - 1]) >= in.draft_conf) ++T;
    }
    return T;
}

// mtp.cpp's chain (MtpDrafter::draft): step j is computed only while the rule keeps draft j - 1; the drafts it computed
int chain_drafts(const MtpDraftRule& r, const float* p, int max_steps) {
    double chain = 1.0;
    auto rule = [&](int idx, float pj) {
        if (idx == 0) chain = 1.0;
        return r.keep(idx, pj, chain);
    };
    int n = 1;
    for (int j = 1; j < max_steps && rule(j - 1, p[j - 1]); ++j) ++n;
    return n;
}

// (audit 10) an environment variable for from_env ("" removes it)
void set_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    if (v[0] != '\0') setenv(k, v, 1);
    else unsetenv(k);
#endif
}

int mtp_window(const MtpDraftRule& r, const float* p, int cap) {
    WindowRuleIn in;
    in.use_mtp = true; in.draft_on = true; in.cap = cap; in.start = cap; in.dprob = p; in.mtp_rule = &r;
    in.spec_min_p = r.n > 0 ? r.min_p[0] : 0.0;
    return choose_window(in);
}
}  // namespace

int main() {
    std::printf("window_rule_test\n");
    const float p[8] = {0.9f, 0.8f, 0.3f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
    {   // 1. the table
        WindowRuleIn in;
        in.use_mtp = true; in.draft_on = true; in.cap = 6; in.start = 6; in.dprob = p; in.chain_rows = 1;
        in.df2_active = true; in.spec_cost = true;
        check(choose_window(in) == 6, "DFlash2 + cost rule, no min-p, no conf: the full cap (was 1)");
        in.spec_min_p = 0.5;
        check(choose_window(in) == 3, "DFlash2 + cost rule + --spec-min-p 0.5: stops at the weak draft (was 1)");
        in.spec_min_p = 0.0; in.draft_conf = 0.35;
        check(choose_window(in) == 3, "DFlash2 + cost rule + --draft-conf 0.35: the chain product rule (0.9*0.8*0.3=0.216)");
        in.draft_conf = 0.0; in.first_window = true;
        check(choose_window(in) == 6, "first window: left to the caller (it sets 1 / merge_T after)");
        in = WindowRuleIn{};
        in.use_mtp = true; in.draft_on = true; in.cap = 4; in.start = 4; in.dprob = p; in.spec_cost = true; in.chain_rows = 2;
        check(choose_window(in) == 2, "MTP + cost rule: the chain's rows");
        in.chain_rows = 9;
        check(choose_window(in) == 4, "MTP + cost rule: clamped to the cap");
        in.spec_cost = false; in.spec_min_p = 0.5;
        check(choose_window(in) == 3, "MTP + min-p 0.5: the first weak draft ends the window");
        in.spec_min_p = 0.0;
        check(choose_window(in) == 4, "MTP, no rule: the full cap");
        in.use_mtp = false; in.draft_on = false; in.start = 1;
        check(choose_window(in) == 1, "no MTP (serve): one row unless a lookup fires");
    }
    {   // 2. exhaustive over the small input space; random probabilities
        std::srand(7);
        long n = 0, same = 0, differ_df2_cost = 0, differ_other = 0;
        for (int use_mtp = 0; use_mtp < 2; ++use_mtp)
            for (int df2 = 0; df2 < 2; ++df2)
                for (int cost = 0; cost < 2; ++cost)
                    for (int first = 0; first < 2; ++first)
                        for (int cap = 1; cap <= 8; ++cap)
                            for (int rows = 1; rows <= 8; ++rows)
                                for (double mp : {0.0, 0.25, 0.5})
                                    for (double dc : {0.0, 0.15, 0.35}) {
                                        float pr[8];
                                        for (float& x : pr) x = (float) (std::rand() % 101) / 100.0f;
                                        WindowRuleIn in;
                                        in.use_mtp = use_mtp; in.draft_on = use_mtp || df2; in.df2_active = df2; in.spec_cost = cost; in.first_window = first;
                                        in.chain_rows = rows; in.cap = cap; in.start = use_mtp ? cap : 1; in.spec_min_p = mp;
                                        in.draft_conf = dc; in.dprob = pr;
                                        ++n;
                                        const int a = old_rule(in), b = choose_window(in);
                                        if (a == b) { ++same; continue; }
                                        // a difference is allowed only where the old rule used the MTP chain's rows for DFlash2's candidates
                                        if (use_mtp && df2 && cost && !first && dc == 0.0) ++differ_df2_cost; else ++differ_other;
                                    }
        std::printf("  %ld inputs: %ld identical, %ld differ (DFlash2 + cost rule, no --draft-conf), %ld differ elsewhere\n", n, same, differ_df2_cost, differ_other);
        check(differ_other == 0, "default path unchanged: no input outside the buggy case changes its window");
        check(differ_df2_cost > 0, "the buggy case does change (the test sees it)");
    }
    {   // 3. the q rule
        check(mtp_q_applies(true, false, true, false, false, 4), "MTP drew the window, sampled, probabilistic: q attached");
        check(!mtp_q_applies(true, true, true, false, false, 4), "DFlash2 drew the window: no MTP q (exact-match path)");
        check(!mtp_q_applies(true, false, true, true, false, 4), "a lookup window: point masses, no q");
        check(!mtp_q_applies(true, false, true, false, true, 4), "first window: no q");
        check(!mtp_q_applies(true, false, true, false, false, 1), "one row: no q");
        check(!mtp_q_applies(true, false, false, false, false, 4), "greedy / mode off: no q");
        check(!mtp_q_applies(false, false, true, false, false, 4), "no MTP: no q");
    }
    const float nan = std::numeric_limits<float>::quiet_NaN();
    {   // 4. the old single rule is kept: an inactive rule changes no window (section 2's inputs again, with the rule pointer set)
        MtpDraftRule none;
        check(!none.active() && !MtpDraftRule::single(0.5).active(), "no floors, or one floor and no product floor: inactive");
        std::srand(11);
        long n = 0, same = 0;
        for (int use_mtp = 0; use_mtp < 2; ++use_mtp)
            for (int df2 = 0; df2 < 2; ++df2)
                for (int cost = 0; cost < 2; ++cost)
                    for (int cap = 1; cap <= 8; ++cap)
                        for (double mp : {0.0, 0.25, 0.5, 0.6})
                            for (int trial = 0; trial < 8; ++trial) {
                                float pr[8];
                                for (float& x : pr) x = (float) (std::rand() % 101) / 100.0f;
                                const MtpDraftRule single = MtpDraftRule::single(mp);
                                WindowRuleIn in;
                                in.use_mtp = use_mtp; in.draft_on = use_mtp || df2; in.df2_active = df2; in.spec_cost = cost;
                                in.chain_rows = 1 + trial % 4; in.cap = cap; in.start = use_mtp ? cap : 1; in.spec_min_p = mp; in.dprob = pr;
                                const int a = choose_window(in);
                                in.mtp_rule = &single;
                                ++n;
                                same += choose_window(in) == a;
                            }
        std::printf("  %ld inputs with an inactive rule: %ld windows as before\n", n, same);
        check(same == n, "an inactive rule (one floor, no product floor): every window as before");
    }
    {   // 5. per-step floors 0.50,0.65,0.75 (the last one for every later step)
        MtpDraftRule r;
        check(parse_min_p_list("0.50,0.65,0.75", r) && r.n == 3 && r.active(), "\"0.50,0.65,0.75\": three floors, active");
        const float a[4] = {0.9f, 0.7f, 0.7f, 0.9f};
        check(mtp_window(r, a, 4) == 3, "0.9 0.7 0.7: the third draft is below 0.75 -> T = 3");
        const float b[3] = {0.9f, 0.6f, 0.9f};
        check(mtp_window(r, b, 4) == 2, "0.9 0.6: the second draft is below 0.65 -> T = 2");
        const float c[5] = {0.9f, 0.9f, 0.9f, 0.74f, 0.9f};
        check(mtp_window(r, c, 6) == 4, "the fourth draft is held to the last floor 0.75 -> T = 4");
        const float d[3] = {0.49f, 0.9f, 0.9f};
        check(mtp_window(r, d, 4) == 1, "the first draft below 0.50 -> T = 1");
        check(std::fabs(r.loosest() - 0.50f) < 1e-6f, "the loosest floor 0.50 (a single-value drafter never stops before the rule)");
    }
    {   // 6. the product floor alone (--mtp-conf 0.30, no --spec-min-p) and with a floor
        MtpDraftRule r;
        r.conf = 0.30;
        const float a[4] = {0.9f, 0.6f, 0.6f, 0.9f};   // 0.9, 0.54, 0.324, 0.2916
        check(r.active() && mtp_window(r, a, 5) == 4, "product 0.30: 0.9 0.54 0.324 kept, 0.2916 not -> T = 4");
        r.conf = 0.35;
        check(mtp_window(r, a, 5) == 3, "product 0.35: 0.324 is below -> T = 3");
        MtpDraftRule both = MtpDraftRule::single(0.5);
        both.conf = 0.40;
        const float b[4] = {0.9f, 0.55f, 0.9f, 0.9f};   // 0.9, 0.495, 0.4455, 0.40095
        check(both.active() && mtp_window(both, b, 5) == 5, "floor 0.5 AND product 0.40: all four kept -> T = 5");
        const float e[2] = {0.9f, 0.45f};
        check(mtp_window(both, e, 5) == 2, "floor 0.5 AND product 0.40: the floor ends it first (0.45 < 0.5)");
        both.conf = 0.45;
        check(mtp_window(both, b, 5) == 3, "floor 0.5 AND product 0.45: the product ends it (0.4455 < 0.45)");
        both.conf = 0.0;
        check(!both.active(), "a floor with the product floor back at 0: the old rule again");
    }
    {   // 7. NaN, parsing, the chain's stop against the window
        MtpDraftRule r;
        parse_min_p_list("0.5,0.6", r);
        const float a[3] = {nan, 0.9f, 0.9f};
        check(mtp_window(r, a, 4) == 1, "a NaN probability fails the floor");
        MtpDraftRule p;
        p.conf = 0.2;
        const float b[3] = {0.9f, nan, 0.9f};
        check(mtp_window(p, b, 4) == 2, "a NaN probability ends the window under a product floor alone");
        MtpDraftRule q;
        q.conf = 0.25;
        check(parse_min_p_list("0.5", q) && q.n == 1 && std::fabs(q.conf - 0.25) < 1e-12, "one value parses; a product floor set before stays");
        MtpDraftRule bad = q;
        check(!parse_min_p_list("0.5,,0.6", bad) && !parse_min_p_list("0.5,abc", bad) && !parse_min_p_list("1.5,0.5", bad) &&
              !parse_min_p_list("0.5,", bad) && !parse_min_p_list("0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9", bad) && bad.n == q.n,
              "empty part, garbage, > 1, a trailing comma, 9 values: refused, the rule unchanged");
        std::srand(13);
        long n = 0, ok = 0;
        for (int trial = 0; trial < 4000; ++trial) {
            MtpDraftRule t;
            t.n = 1 + std::rand() % 4;
            for (int i = 0; i < t.n; ++i) t.min_p[i] = (float) (std::rand() % 80) / 100.0f;
            t.conf = (std::rand() % 3) ? (double) (std::rand() % 60) / 100.0 : 0.0;
            if (!t.active()) continue;
            float pr[8];
            for (float& x : pr) x = (float) (std::rand() % 101) / 100.0f;
            const int cap = 2 + std::rand() % 6, max_steps = cap - 1;
            const int computed = chain_drafts(t, pr, max_steps), T = mtp_window(t, pr, cap);
            ++n;
            // the window uses only computed drafts, and the chain stopped right after the first draft the window left out
            ok += T - 1 <= computed && (T - 1 == cap - 1 || computed == T);
        }
        std::printf("  %ld random rules and windows: the chain's stop and the window agree in %ld\n", n, ok);
        check(n > 0 && ok == n, "the chain computes exactly up to the first draft the window does not keep");
    }
    {   // 8. the gated rule's guard: STRATA_SPEC_PROB keeps the older acceptance rule while the formula sizes windows
        check(window_has_own_rule(false, false, false, false, true), "the MTP formula is a window rule of its own (gated proposals off)");
        check(!window_has_own_rule(false, false, false, false, false), "no rule of its own: gated proposals may run");
        check(window_has_own_rule(true, false, false, false, false) && window_has_own_rule(false, true, false, false, false) &&
              window_has_own_rule(false, false, true, false, false) && window_has_own_rule(false, false, false, true, false),
              "the cost rule, DFlash2, --spec-t-cycle, --spec-corrupt as before");
    }
    {   // 9. the start-up probe and the calibration table (spec/spec_probe.hpp)
        check(std::fabs(SpecProbe::derive(0.25, 1.2, 0.05, 0.95) - 0.30) < 1e-12, "theta = k_cal * r = 1.2 * 0.25 = 0.30");
        check(std::fabs(SpecProbe::derive(2.0, 1.0, 0.05, 0.95) - 0.95) < 1e-12 && std::fabs(SpecProbe::derive(0.001, 1.0, 0.05, 0.95) - 0.05) < 1e-12,
              "theta clamped to [lo, hi]");
        check(std::isnan(SpecProbe::derive(std::nan(""), 1.0, 0.05, 0.95)) && std::fabs(SpecProbe::derive(0.5, 1.0, 0.9, 0.1) - 0.9) < 1e-12,
              "a NaN r gives NaN; lo above hi: hi is raised to lo");
        SpecProbe pr;
        pr.on = true; pr.warm = 2; pr.per_size = 3; pr.S = 4;
        check(pr.force_T() == 0, "warming up: nothing forced");
        pr.add(false, 3, 10.0);
        pr.add(false, 2, 9.0);
        check(pr.forcing() && pr.force_T() == 1, "after the warm windows: T = 1 first");
        const double t1[3] = {8.0, 7.9, 8.2}, t4[3] = {14.0, 14.3, 13.8};
        for (int i = 0; i < 3; ++i) {
            pr.add(true, pr.force_T(), pr.force_T() == 1 ? t1[i] : t4[i]);
            pr.add(true, 3, 11.0);                          // a clamped size: dropped
            pr.add(true, pr.force_T(), std::nan(""));       // a bad time: dropped
            pr.add(true, pr.force_T(), pr.force_T() == 1 ? t1[i] : t4[i]);
        }
        check(pr.done && pr.ok && std::fabs(pr.C1 - 8.0) < 1e-9 && std::fabs(pr.CS - 14.0) < 1e-9, "medians C(1) 8.0, C(4) 14.0");
        check(std::fabs(pr.dC - 2.0) < 1e-9 && std::fabs(pr.r - 0.25) < 1e-9 && std::fabs(pr.theta - 0.25) < 1e-9 && pr.force_T() == 0,
              "dC 2.0 ms a row, r 0.25, theta 0.25 (k_cal 1); then nothing forced");
        SpecProbe flat;
        flat.on = true; flat.warm = 0; flat.per_size = 1; flat.S = 4;
        flat.add(true, 1, 8.0);
        flat.add(true, 4, 7.5);
        check(flat.done && !flat.ok && std::strlen(flat.why) > 0, "a wider window no slower: not used (the configured rule stays)");
        SpecCalib cal;
        const float w[3] = {0.95f, 0.55f, 0.35f};
        cal.add(w, 3, 1);
        check(cal.windows == 1 && cal.step_n[0][9] == 1 && cal.step_a[0][9] == 1 && cal.step_n[1][5] == 1 && cal.step_a[1][5] == 0,
              "draft 1 (0.95) judged and taken, draft 2 (0.55) judged and refused");
        long third = 0;
        for (int b = 0; b < SpecCalib::kBins; ++b) third += cal.step_n[2][b];
        check(third == 0, "draft 3 not judged (draft 2 was refused)");
        check(cal.prod_n[9] == 1 && cal.prod_a[9] == 1 && cal.prod_n[5] == 1 && cal.prod_a[5] == 0 && cal.prod_n[1] == 1 && cal.prod_a[1] == 0,
              "the product rows: 0.95 / 0.5225 / 0.1829 offered, only the first taken");
        const float all[2] = {0.8f, nan};
        cal.add(all, 2, 2);
        check(cal.step_n[1][0] == 1 && cal.step_a[1][0] == 1 && cal.summary(3).find("windows 2") == 0, "a NaN in bin 0; the summary line");
    }
    {   // 10. (audit 10) the probe always ends; dC = dV + d; the bins' upper edge; STRATA_SPEC_AUTO_KCAL that is not a positive number
        SpecProbe f;
        f.on = true; f.warm = 0; f.per_size = 2; f.S = 4;
        f.fit(3);
        check(f.S == 3, "fit: a narrower request lowers S before the first T = S time");
        f.add(true, 1, 8.0);
        f.add(true, 3, 11.0);
        f.fit(2);
        check(f.S == 3 && f.S_locked, "after the first T = S time S stays (fit does nothing)");
        f.add(true, 1, 8.0);
        f.add(true, 3, 11.0);
        check(f.done && f.ok && std::fabs(f.dV - 1.5) < 1e-9, "the probe at S = 3: dV = (11 - 8) / 2 = 1.5");
        SpecProbe s;
        s.on = true; s.warm = 0; s.per_size = 3; s.S = 4;
        for (int i = 0; i < 5; ++i) s.skip();
        check(!s.done, "5 sizes it could not run in a row: still measuring");
        s.skip();
        check(s.done && !s.ok && std::strlen(s.why) > 0, "6 (= 2 N) in a row: it gives up, the configured rule stays");
        SpecProbe c;
        c.on = true; c.warm = 0; c.per_size = 3; c.S = 4;
        for (int i = 0; i < 6; ++i) c.add(true, 3, 10.0);
        check(c.done && !c.ok, "forced windows clamped to another size 6 times in a row: it gives up");
        SpecProbe g;
        g.on = true; g.warm = 1; g.per_size = 1; g.S = 4;
        g.add(false, 2, 10.0);
        for (int i = 0; i < g.max_after_warm(); ++i) g.add(false, 2, 10.0);
        check(!g.done, "unforced windows up to the bound after the warm-up: still measuring");
        g.add(false, 2, 10.0);
        check(g.done && !g.ok, "past 30 N + 20 windows after the warm-up: it gives up");
        SpecProbe w;
        w.on = true; w.warm = 0; w.per_size = 3; w.S = 4;
        for (int i = 0; i < 6; ++i) w.add_draft(1 + i % 3, 0.5 + 0.34 * (1 + i % 3));
        for (int i = 0; i < 3; ++i) {
            w.add(true, 1, 8.0);
            w.add(true, 4, 14.0);
        }
        check(w.done && w.ok && std::fabs(w.dV - 2.0) < 1e-9 && std::fabs(w.d_step - 0.34) < 1e-9 && std::strcmp(w.d_method, "slope") == 0,
              "dV 2.0, d 0.34 ms a step (the slope of the draft calls' time on their steps)");
        check(std::fabs(w.dC - 2.34) < 1e-9 && std::fabs(w.r - 2.34 / 8.0) < 1e-9 && std::fabs(w.theta - 2.34 / 8.0) < 1e-9,
              "dC = dV + d = 2.34, r = 0.2925, theta (k_cal 1) = 0.2925");
        double d = 0.0;
        const char* how = "";
        check(SpecProbe::draft_step({2, 2, 2}, {1.2, 1.0, 1.4}, d, how) && std::fabs(d - 0.6) < 1e-9, "steps that do not vary: the median a step (0.6)");
        check(SpecProbe::draft_step({1, 1, 3, 3}, {1.0, 1.0, 0.8, 0.8}, d, how) && d == 0.0, "a slope below 0 is taken as 0");
        check(!SpecProbe::draft_step({}, {}, d, how), "no draft call: none (dC = dV, said in the line)");
        check(SpecCalib::bin(std::numeric_limits<double>::infinity()) == 9 && SpecCalib::bin(1e300) == 9 && SpecCalib::bin(1.0) == 9 &&
              SpecCalib::bin(-std::numeric_limits<double>::infinity()) == 0 && SpecCalib::bin(std::nan("")) == 0 && SpecCalib::bin(0.05) == 0,
              "bins: 1, +inf and larger in 9; -inf and NaN in 0");
        set_env("STRATA_SPEC_AUTO_PROBE", "1");
        set_env("STRATA_SPEC_AUTO_KCAL", "abc");
        const SpecProbe k1 = SpecProbe::from_env(4);
        set_env("STRATA_SPEC_AUTO_KCAL", "-2");
        const SpecProbe k2 = SpecProbe::from_env(4);
        set_env("STRATA_SPEC_AUTO_KCAL", "0");
        const SpecProbe k3 = SpecProbe::from_env(4);
        set_env("STRATA_SPEC_AUTO_KCAL", "1.3");
        const SpecProbe k4 = SpecProbe::from_env(4);
        set_env("STRATA_SPEC_AUTO_KCAL", "");
        set_env("STRATA_SPEC_AUTO_PROBE", "");
        check(k1.on && k1.kcal_ignored && k1.k_cal == 1.0 && k2.kcal_ignored && k2.k_cal == 1.0 && k3.kcal_ignored && k3.k_cal == 1.0,
              "STRATA_SPEC_AUTO_KCAL abc / -2 / 0: ignored, the default 1.0 stays (said in the start line)");
        check(!k4.kcal_ignored && std::fabs(k4.k_cal - 1.3) < 1e-12, "STRATA_SPEC_AUTO_KCAL 1.3: used");
    }
    std::printf("%s\n", g_fail == 0 ? "window_rule_test: ok" : "window_rule_test: FAILED");
    return g_fail == 0 ? 0 : 1;
}
