// include/strata/core/verify.hpp - plan v0.3 P6: the speculative VERIFY window.
//
// T tokens at consecutive positions p0 .. p0+T-1 - the last accepted token and T-1 drafts - go through all 48
// layers in ONE captured graph, and the head's argmax is produced for every one of them.  Token t's argmax is
// what plain greedy decode would produce after token t, BIT FOR BIT: every kernel here is either the single-token
// kernel applied per token, or a multi-token kernel whose per-token arithmetic is the single-token kernel's
// (multi-column MMVQ in exact mode, the T-token GDN kernels, the per-token hit activation, the multi-token CPU
// expert rows).  So a draft is accepted exactly when greedy decode would have produced it.
//
// What the window costs is the dense weights read ONCE for T tokens and the union of the T tokens' missed
// experts on the CPU (measured on decode traces: 1.75x one token's misses for T=2, 2.4x for 3, 3.05x for 4).
//
// STATE.  The window appends K/V and indexer keys for all T positions and leaves the GDN state untouched.
// `commit(n_keep)` then makes the first `n_keep` tokens permanent: the GDN conv history and recurrent state are
// advanced by replaying those tokens from inputs the window stored, the indexer's key tail is restored from a
// snapshot and the accepted keys re-appended (a rejected key can land in a slot the current block still needs),
// and the PLE history is set to its snapshot after token n_keep-1.  K/V cells past the accepted prefix are simply
// overwritten when those positions are processed again, before any query can read them.
//
// Requires the default native decode configuration (native projections, fused GR, fused GDN, fast attention and
// selection, native indexer) and a profile-filled VRAM expert tier with its residency table on the device.
#pragma once

#include <cstdio>

#include "strata/core/expert_source.hpp"
#include "strata/core/flag_order.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/logit_bias.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <thread>
#include <chrono>
#include <functional>
#include <map>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

/// 0.1.43 (STRATA_ADAPT_OVERLAP): the adaptive tier's copies still landing while a decode window runs.  The window's
/// residency tables are the baseline's (the swapped-in experts are resident from the window's first layer), but their
/// bytes arrive layer by layer: `run` holds a layer's plan (the first thing that lets the GPU read the layer's expert
/// slots) back until `landed >= layer` for a layer with a swap (`has[layer]`).  Set `active` only around one window.
struct AdaptGate {
    struct Tick { std::atomic<int32_t>* counter; int32_t layer; };
    std::atomic<int32_t> landed{-1};      ///< the highest layer whose swap copies have landed (n_layers: all of them)
    std::atomic<bool> active{false};
    std::vector<uint8_t> has;             ///< per layer: a swap copies into this layer's slots
    int32_t last = -1;                    ///< the highest layer with a swap this round (-1: none)
    std::vector<Tick> ticks;              ///< host-function contexts, one per layer and the final one (stable storage)
    const int32_t* dvals = nullptr;       ///< device [0..n_layers]: the source of those copies
    volatile int32_t* hland = nullptr;   ///< pinned host int the copy stream writes (a D2H copy of the layer number), instead of a host function; null: host functions
    int32_t reached() const {
        const int32_t a = landed.load(std::memory_order_acquire);
        if (hland == nullptr) return a;
        const int32_t b = *hland;
        return a > b ? a : b;
    }
    /// The peer tier's copies (--peer-device with STRATA_ADAPT_OVERLAP=1): its own counter, raised on its refill stream
    /// in layer order the same two ways (`peer_hland`: the pinned int its D2H copies write; null: host functions); a
    /// layer with a peer swap waits for it as well.
    std::atomic<int32_t> peer_landed{-1};
    std::vector<uint8_t> peer_has;
    int32_t peer_last = -1;
    volatile int32_t* peer_hland = nullptr;
    int32_t peer_reached() const {
        const int32_t a = peer_landed.load(std::memory_order_acquire);
        if (peer_hland == nullptr) return a;
        const int32_t b = *peer_hland;
        return a > b ? a : b;
    }
};

class NativeHead;
class RemoteExpertOpt;

/// The CPU pool for a window: x_f (n_tok, n_embd), ids (n_tok, k) -> out (n_tok * k, n_embd), hit rows zeroed.
using PoolMultiFn = void (*)(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                             int64_t layer);

struct VerifyHits {
    const int32_t* d_res = nullptr;      ///< device [n_layers * n_expert] slot or -1
    const int32_t* h_res = nullptr;      ///< host [n_layers * n_expert] slot or -1 (when all >= 0 in stage: zero-doorbell)
    const uint8_t* cache_base = nullptr; ///< slot 0 of the VRAM expert arena
    const uint64_t* slot_off = nullptr;   ///< E-6: host per-slot offsets when slots differ in size (null: slot * blob)
    int64_t n_slots = 0;                  ///< E-6: how many (for the device copy)
    int64_t blob = 0;
};

/// QuantLab (11/23 engine 2) the verify step's end: the step loop calls `fn(ctx)` right after it publishes a step's CPU rows
/// (the CPU-rows flag), on its own thread, before it waits for the next doorbell - the host is idle and the copy engine is past
/// this step's own copies while the GPU runs the combine and the next layer's dense part.  The asynchronous adaptive tier's
/// paced copies (STRATA_QL_SWAP_PACE) go out there.  Null (the default): nothing is called.  One hook for the process.
using QlStepHook = void (*)(void* ctx);
void ql_set_step_hook(QlStepHook fn, void* ctx);
/// QuantLab (11/24 engine 2) the step's own copies: the DMA thread (STRATA_QL_DMA_THREAD0, or the verify thread without it)
/// calls `fn(ctx, 0)` right before it queues a step's own copies on the copy stream and `fn(ctx, 1)` right after the copies and
/// the step's flag-B raise are queued.  The adaptive tier's paced copies count, at 0, whether one of theirs is still running
/// (the step's own copies queue behind it), and STRATA_QL_SWAP_PACE=2 issues its share at 1 (the copy engine is past the step's
/// own copies; the GPU has the PCIe groups, the CPU rows' wait, the combine and the next dense part ahead).  Null: nothing.
using QlCopyHook = void (*)(void* ctx, int phase);
void ql_set_copy_hook(QlCopyHook fn, void* ctx);
/// QuantLab (11/18) STRATA_QL_WINDOW_REDO (default on; 0: off): the serve watchdog releases a verify window stalled on a
/// full card (the WDDM stall) and the window is run again (Verifier::recover_after_release) instead of ending the engine
bool ql_window_redo_on();

class Verifier {
public:
    Verifier() = default;
    ~Verifier();
    Verifier(const Verifier&) = delete;
    Verifier& operator=(const Verifier&) = delete;
    void set_remote_expert_opt(RemoteExpertOpt* opt) { remote_opt_ = opt; } // before init/capture

    /// The watchdog's view of the window in flight (issue #31): the layer, the GPU's sequence, the flags.
    void diag(std::FILE* f) const;
    /// QuantLab (11/27, Sync-Strata 0.2.0, p-decode-fail-log D2): a failed window's handshake words (diag) in the log without
    /// STRATA_VERIFY_TRACE; host-mapped words only, no GPU work, at most 5 per process; nothing when the trace is on.
    void fail_note(const char* what, int64_t layer) const;
    /// #649 (STRATA_VERIFY_TRACE=1, opt-in): the last windows' host-side handshake events and the GPU's breadcrumbs
    /// (in mapped memory, so they read while the GPU hangs).  Nothing when the trace is off.
    void trace_dump(std::FILE* f) const;

    /// #267: raise every flag the window's spin kernels wait on past any ring (UINT32_MAX), so a window the GPU
    /// cannot finish drains instead of staying resident, then wait up to `timeout_ms` for its streams.  For the
    /// paths that give up on the engine (a timed-out window, the serve watchdog): the window then ran on whatever
    /// the flags guarded, so this verifier refuses every later window.  True when the streams finished.
    bool release_gpu_waits(int timeout_ms);

    /// `max_t` <= kVerifyLongT (past kVerifyMaxT: one-conversation windows only).  `head` may be null (the canonical head is then run per token).
    bool init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
              const NativeHead* head, int max_t, std::string& err);

    /// One window: `tokens[0..T)` at positions pos0.., the pool served per layer; `out[t]` = argmax after token t.
    /// The PLE rows are gathered here from `ss.ple_prev` and the tokens.  Captures the T-token graph on first use.
    bool run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    /// --lookup-max-t: capture the T-token window graph now instead of on first use.  false with `no_vram` set: the
    /// graph found no VRAM - nothing else changed, and a smaller window can run instead.  A layer split's stages
    /// keep the capture on first use (true, nothing done).
    bool prepare(int T, bool& no_vram, std::string& err);
    /// QuantLab (11/18) STRATA_QL_WINDOW_REDO: after release_gpu_waits (the stall watchdog's soft path), let this verifier
    /// (and the stages after it) run windows again: the DMA thread's uploads and both streams drained, the handshake
    /// words zeroed, what the released window wrote in place put back (each QSA indexer tail from tail_snap_, which the
    /// graph took before its append and which the released window ran through; the PLE history from the copy taken
    /// before the launch), released_ cleared.  The K/V cells it wrote are rewritten by the redo, the recurrent state is
    /// only written by the commit.  False with `err` when the device holds an error (then the engine must start again).
    bool recover_after_release(std::string& err);
    /// QuantLab (11/18): release_gpu_waits ran since the last recover_after_release
    bool was_released() const { return released_.load(); }
    /// QuantLab (11/18): a released T-token window can be run again - not a one-token window that commits itself (it
    /// advances the recurrent state in place)
    bool redo_safe(int T) const;
    /// QuantLab (11/27, engine 2): the caller runs a released window again (the serve decode loop's STRATA_QL_WINDOW_REDO).
    /// Off (the default: the prompt's tail, the pipelined loop, the CLI) or redo_safe false, a window waits for its flags
    /// up to the watchdog's limit less 15 s before its GPU waits are released (verify.cpp verify_wait_s); on, 20 s (#267).
    void set_redo_ok(bool on) {
        redo_ok_ = on;
        if (next_ != nullptr) next_->set_redo_ok(on);
    }
    /// Diagnostics: row `t` of the last window's head logits (n_vocab floats) to the host. Valid after run().
    bool copy_logits(int t, float* host) const;
    /// QuantLab (12/07) adds to `host` (copy_logits' row t) what run() sampled that row with: its bias array (set_logit_bias's;
    /// set_logit_bias_alt's for a released row; set_logit_bias_alt2's for a lowered one) and the UTF-8 pieces it lowered
    /// (set_piece_rows, for this window) - core/logit_bias.hpp add_sampled_row_bias.  A token picked on the host from that row
    /// (STRATA_QL_THINK_NO_EOS) then keeps the script guard and the request's own logit_bias as the draw did.  Nothing for a
    /// row without them; not the penalties or the temperature.  Valid after run(), on the stage copy_logits reads.
    void add_row_bias(int t, float* host) const;
    int64_t vocab() const { return next_ ? next_->vocab() : n_vocab_; }
    /// #879 GUARD: the first row of the last finished window (run, run_slot_rows, batch_poll, pl_finish) whose head
    /// logits held a NaN or an infinity, else -1; nonfinite_pos() is that row's position.  Every window graph
    /// checks its T rows on the device beside the greedy pick (logits_nonfinite_rows into mapped flags, read after
    /// the sync the window already does: no extra sync).  On the stage with the head (a layer split asks the last
    /// stage).  STRATA_NAN_GUARD=0: off (always -1).  STRATA_NAN_INJECT=<n>[,<n>...] (debug): the n-th window the
    /// guard checks in this process (counted from 1 over every stage-with-head verifier: prompt-tail windows, decode
    /// windows and batch windows alike) reports row 0 as non-finite, so the whole response can be tested.
    int nonfinite_row() const { return next_ != nullptr && !last_stage() ? next_->nonfinite_row() : nf_row_; }
    int64_t nonfinite_pos() const { return next_ != nullptr && !last_stage() ? next_->nonfinite_pos() : nf_pos_; }
    /// Row t of the last window (a batch window: each slot's own rows) held a non-finite logit.
    bool nonfinite_in(int t) const {
        if (next_ != nullptr && !last_stage()) return next_->nonfinite_in(t);
        return t >= 0 && t < 32 && ((nf_mask_ >> t) & 1u) != 0;
    }
    static bool nan_guard_on();
    /// The most tokens one window holds (`init`'s `max_t`; 0 before it).
    int max_t() const { return max_t_; }
    /// The sampling the verify window's head applies (temperature / top_p / top_k / seed).  Set per
    /// request; greedy by default.  The sampling itself runs OUTSIDE the captured graph - its
    /// parameters would otherwise be baked forever - so this can change between requests freely.
    void set_sampling(const strata::kernels::SamplerParams& sp) {
        sampling_ = sp;   // row t of a window at pos0 draws Philox(seed, pos0 + t): see run()
        sampling_.logit_bias = logit_bias_host_.empty() ? nullptr : logit_bias_device_;
        sampling_.logit_bias_alt = logit_bias_alt_host_.empty() ? nullptr : logit_bias_alt_device_;   // QuantLab (12/06): the script guard
        sampling_.bias_alt_rows = 0;   // (the rows are a window's: set_bias_alt_rows, read where run() samples)
        sampling_.logit_bias_alt2 = logit_bias_alt2_host_.empty() ? nullptr : logit_bias_alt2_device_;   // QuantLab (12/07): the word guard
        sampling_.bias_alt2_rows = 0;
        if (next_) next_->set_sampling(sp);
    }
    // One request's fixed vocabulary bias. Empty clears it; copied only when changed, on the final stage's device.
    bool set_logit_bias(const std::vector<float>& bias, std::string& err);
    /// QuantLab (12/06) THE SCRIPT GUARD (core/logit_bias.hpp).  A guarded request gives set_logit_bias the GUARDED array
    /// (its own bias with the guard's subtracted) and, here, the array its RELEASED rows read instead: the request's own
    /// logit_bias, or empty for none.  Empty clears it; copied only when changed, on the final stage's device.
    bool set_logit_bias_alt(const std::vector<float>& bias, std::string& err);
    /// QuantLab (12/07, engine 2's review of the guard, A1): the device arrays of set_logit_bias / set_logit_bias_alt - and
    /// with batch slots two a slot, the ones set_slot_logit_bias / set_slot_guard hand a slot - taken NOW, n_vocab floats
    /// each, so that a guarded request allocates nothing.  With --token-classes about every request of a day is guarded, and
    /// an array the device refused at a request ended the engine (the first request used to take it).  Nothing is SET: the
    /// sampler's pointers stay null and a plain greedy request keeps its fast path.  After init (and init_slots).  false:
    /// the device gave not all of them now - what is missing is asked for at a request, as before.  Reaches the last stage.
    bool reserve_logit_bias(std::string& err);
    /// The released rows of the windows run() samples from now on: bit t = row t reads set_logit_bias_alt's array (none
    /// set: that row has no bias).  0 - every request without the guard - = every row reads set_logit_bias's, the sampler
    /// as it was.  The engine sets it before every window of a guarded request and clears it when a request starts.
    /// Reaches the last stage.  (The pipelined windows, pl_finish, and the Metal window do not read it: no guard there.)
    void set_bias_alt_rows(uint32_t rows) {
        bias_alt_rows_ = rows;
        if (next_) next_->set_bias_alt_rows(rows);
    }
    /// QuantLab (12/07, off by default) THE WORD GUARD (core/logit_bias.hpp): the array the LOWERED rows of a guarded request read -
    /// the guarded array with the Latin words lowered too - or empty for none.  As set_logit_bias_alt: empty clears it, copied
    /// only when changed, on the final stage's device, with its own buffer (taken at the first request that asks, or by
    /// reserve_logit_bias_alt2).  Solo windows only: the batch slots have no word guard.
    bool set_logit_bias_alt2(const std::vector<float>& bias, std::string& err);
    /// The word guard's device array taken NOW (reserve_logit_bias's reason: a request allocates nothing).  false: the device
    /// gave none - it is asked for at a request, and a request that gets none goes without the word guard.
    bool reserve_logit_bias_alt2(std::string& err);
    /// The lowered rows of the windows run() samples from now on: bit t = row t reads set_logit_bias_alt2's array, unless
    /// set_bias_alt_rows released it.  0 = none.  Set before every window of such a request, cleared when a request starts.
    void set_bias_alt2_rows(uint32_t rows) {
        bias_alt2_rows_ = rows;
        if (next_) next_->set_bias_alt2_rows(rows);
    }
    /// QuantLab (12/08, the script guard on the DFlash2 drafter: Dflash2Drafter::set_round_bias) the head's three bias arrays as the window's rows
    /// read them - set_logit_bias's (the guarded one, or the request's own bias), set_logit_bias_alt's (a released row), set_logit_bias_alt2's (a
    /// lowered row) - on the device that samples them (the last stage: bias_device()), each null where none is set.  Read only.
    const float* logit_bias_dev() const { return next_ ? next_->logit_bias_dev() : (logit_bias_host_.empty() ? nullptr : logit_bias_device_); }
    const float* logit_bias_alt_dev() const {
        return next_ ? next_->logit_bias_alt_dev() : (logit_bias_alt_host_.empty() ? nullptr : logit_bias_alt_device_);
    }
    const float* logit_bias_alt2_dev() const {
        return next_ ? next_->logit_bias_alt2_dev() : (logit_bias_alt2_host_.empty() ? nullptr : logit_bias_alt2_device_);
    }
    int bias_device() const { return next_ ? next_->bias_device() : device_; }

    /// The penalty histories for `sampling_.penalty_last_n`: ONE ROW PER WINDOW ROW, T rows of `history_len`
    /// int32 slots at that stride (`strata::kernels::penalty_rows` builds them), most recent token LAST, unused
    /// front slots -1 (the kernel reads only the tail window).  Row t follows the window's drafts 1..t - staging
    /// row 0 alone (before 0.1.19) left the drafted rows with unwritten histories.  Null disables the penalties
    /// entirely - the neutral run's sampling call is byte-for-byte what it was.  The engine re-uploads the rows
    /// before every window; the buffer must hold kVerifyMaxT rows and stay alive across the request.
    void set_history(const int32_t* history, int history_len) {
        hist_d_ = history;
        hist_len_ = history_len;
        if (next_) next_->set_history(history, history_len);
    }
    /// PROBABILISTIC DRAFT ACCEPTANCE (core/spec_prob.hpp, STRATA_SPEC_PROB=1): for the NEXT run() only, judge the
    /// window's first `n_q` drafts against the drafter's distributions `q` (host memory, n_q rows of kSpecQStride
    /// int32: ids, -1 terminated, then probabilities as float bits) with rejection sampling instead of exact match; the
    /// drafts past `n_q` (a lookup chain's tail) are point masses.  Has no effect on a greedy request, a window of one
    /// token, or where the split sampler cannot run - those take the exact-match path.  Cleared by run().
    void set_spec_q(const int32_t* q, int n_q) {
        spec_q_ = q;
        spec_nq_ = n_q;
        spec_measure_ = false;
        if (next_) next_->set_spec_q(q, n_q);
    }
    /// Borrow immutable gated measure rows for the next run only. nq==T denotes
    /// a NULL tail, nq<T a plain bonus. Errors never fall back to ordinary p.
    /// nq == 0 accepts a null pointer: point-only rows and a plain bonus (T1: plain p).
    /// Keep the host rows alive and unchanged until run returns.
    void set_spec_proposal(const int32_t* q, int n_q) {
        spec_q_ = q;
        spec_nq_ = n_q;
        spec_measure_ = true;
        if (next_) next_->set_spec_proposal(q, n_q);
    }

    /// Counters of the rejection path (windows judged, drafts kept / offered over its rows with a q list).
    int64_t spec_windows = 0;

    /// Off: `run` skips the request's head sampling and `out` is the recorded greedy pick.  For windows whose
    /// picks are discarded - a prompt read through windows commits every token - so they cost no sampler launch
    /// or sync and never read a history staged for another position.
    void set_head_sampling(bool on) { head_sampling_ = on; if (next_) next_->set_head_sampling(on); }

    /// LAYER SPLIT (multi-GPU): this verifier runs layers [layer_begin, layer_end) of every window.  A stage that
    /// does not start at layer 0 takes its residual from `handoff_in` instead of embedding the tokens; a stage that
    /// does not end at the last layer writes its residual to `handoff_out` and has no head.  The hand-off holds,
    /// per token, the residual R (hc x n_embd), the last layer's pending write bo (n_embd) and inject (hc): the next
    /// stage folds that write into its first read exactly as the unsplit window does, so the split is bit-exact.
    /// Both pointers must be device-visible (mapped pinned memory, portable when the stages are on two devices).
    /// Set before `init`.  Default: the whole model, no hand-off.
    void set_stage(int64_t layer_begin, int64_t layer_end, const float* handoff_in, float* handoff_out) {
        lb_ = layer_begin; le_ = layer_end; hand_in_ = handoff_in; hand_out_ = handoff_out;
    }
    /// The rows the hand-off buffers of `set_stage` hold (0: kVerifyMaxT, the default).  More than --batch's 8 slots on a
    /// layer split: the pipelined slot groups write their rows at hbase = group * rows-per-group, one row per slot.
    void set_handoff_rows(int rows) { handoff_rows_ = rows; }
    /// Is the zero-doorbell graph the one a batch window would run now (every expert of the stage in VRAM by the host
    /// table)?  Looks at the table, as each window does.  (STRATA_ADMIT_MERGE_FIRST's gate.)
    bool ar_live() { refresh_ar(); return ar_on(); }
    /// STRATA_SPLIT_OVERLAP=1 (opt-in; stages on DIFFERENT devices only): the hand-off carries a ready flag (one
    /// mapped word per hand-off buffer: host and device addresses).  The writing stage raises it from the GPU when
    /// its hand-off is out (handoff_publish); the reading stage's window graph waits on it (wait_flag_ge) - so the
    /// next stage's graph is launched while this stage is still running, and the host no longer syncs between the
    /// stages.  Null (the default): the old order - sync, then launch the next stage.  Set before `init`.
    void set_handoff_flags(uint32_t* in_host, uint32_t* in_dev, uint32_t* out_host, uint32_t* out_dev) {
        hflag_in_h_ = in_host; hflag_in_d_ = in_dev; hflag_out_h_ = out_host; hflag_out_d_ = out_dev;
    }
    /// The next stage: `run` and `commit` continue into it (its pool calls get `next_user`); sampling settings
    /// and `final_R` are the last stage's.
    void set_next(Verifier* next, void* next_user) { next_ = next; next_user_ = next_user; }
    /// floats per token in a hand-off buffer
    static int64_t handoff_floats(const ModelGeometry& g) { return (int64_t) g.hc * g.n_embd + g.n_embd + g.hc; }

    /// Keep the first `n_keep` (1..T) tokens of the last window; advances `ss.ple_prev` by them.
    bool commit(int n_keep, std::string& err);

    /// Is the last window's state change still undone (only `commit` / `pl_commit_async` advances it)?  False for a one-token
    /// window that advanced the state itself (see commit), and on every stage of a chain.  serve_skip_stopped_window asks this
    /// before it drops a window nobody will read.
    bool commit_deferred() const;

    // ================================ SEVERAL SEQUENCES IN ONE WINDOW ================================
    //
    // A batch window holds S INDEPENDENT sequences, one token each: row s is slot s, at slot s's own position,
    // reading and writing slot s's own state (GDN recurrence and conv history, QSA K/V and indexer, PLE history),
    // which lives in `slots[s]` - a session carved like this verifier's own (same layer range, same max_cells).
    // Everything that is per row already (hyper-connections, dense projections, router, shared expert, the
    // routed experts on the GPU and the CPU, the head) runs once over the S rows, so the weights are read once
    // per window for all the sequences.  Row s's arithmetic is the single-token window's, so a slot's greedy
    // tokens are its solo greedy tokens (modulo the multi-token CPU kernel choice: STRATA_IQ_MT_MIN=1).
    //
    // Greedy only, no drafts (MTP) in a batch window.  `init_slots` once after `init` (S <= max_t); a layer
    // split's stages each get their own sessions, and run_slots/commit_slots continue into the next stage.
    bool init_slots(const std::vector<SessionState*>& slots, std::string& err);
    int n_slots() const { return (int) slots_.size(); }
    /// One batch window over slots [0, S): tokens[s] at positions pos[s]; out[s] = the greedy pick after it.
    bool run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err);
    /// The same over the S slots `rows` (row t is slot rows[t], any distinct slots in any order): the slots not
    /// listed are not touched, so an idle slot keeps its state (a finished conversation it may continue later).
    bool run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user,
                       int32_t* out, std::string& err);
    /// Keep every row of the last batch window.
    bool commit_slots(std::string& err);
    /// Commit an accepted prefix in each contiguous slot group of the last window. `keep` has
    /// one entry per slot (indexed by slot ID), each in 1..that slot's group length.
    bool commit_slot_prefixes(const int* keep, std::string& err);
    /// --batch-mtp: slot rotation makes many row layouts, so bound the captured batch graph pairs (LRU). 0 = unbounded.
    void set_batch_graph_limit(size_t n) { batch_graph_limit_ = n; }
    /// How many graphs every verifier of the process has instantiated so far (a window, a commit, a batch layout: each on
    /// its first use, and again after an eviction).  A round timed across a change of this number held a capture, tens
    /// of milliseconds that are not the round's cost: the pipelined slot groups' draft policy leaves such times out.
    static uint64_t graphs_made() { return graphs_made_counter().load(std::memory_order_relaxed); }

    // ---- The stages of a layer split as a PIPELINE.  A batch window over the slot GROUP
    // [base, base + S) is launched on ONE stage with its commit right behind it on the stage's stream (a batch window
    // keeps every row, so the commit needs no host decision), and the host serves the rings of every stage that has
    // a window in flight from one thread (batch_poll does not block).  Stage k can then run group g while stage k+1
    // runs group g-1.  Rows of group `base` use hand-off rows [base, base + S), so groups never share a hand-off row.
    bool batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err);
    /// 1 = this stage's window and commit are done (the last stage's picks are in batch_out), 0 = still running,
    /// -1 = an error (err).  Serves every layer that has rung so far.
    int batch_poll(PoolMultiFn pool, void* user, std::string& err);
    bool batch_busy() const { return b_running_.load(std::memory_order_acquire); }
    // ---- STRATA_PIPED_MTP: the pipelined groups with --batch-mtp's drafts.  A group's window holds its slot's token
    // and its drafts, so how many rows to keep is known only once the LAST stage has picked - and by then this stage
    // runs another group's window, which reuses the scratch the commit replays from.  So right behind the window a
    // save graph copies those rows (each GDN layer's conv and recurrence inputs, each QSA layer's raw indexer keys, the
    // PLE history snapshot) to the group's own rows [hbase, hbase + S) of the saved buffers, and the commit, queued
    // after the verdict, replays from there.  Everything else the commit reads is per slot already.
    /// The saved buffers for `rows` hand-off rows (after init_slots).
    bool init_deferred_commit(int rows, std::string& err);
    bool deferred_commit_on() const { return dc_rows_ > 0; }
    /// The window over the slots `rows` (a slot's rows contiguous) at hand-off rows [hbase, hbase + S), its save right
    /// behind it, and no commit (batch_commit_rows, after the verdict).  The PLE history advances at the commit.
    bool batch_launch_rows(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                           std::string& err);
    /// Queue the commit of that window's accepted prefixes on this stage's stream (no host wait): `keep` per slot ID,
    /// 1..the slot's rows.  `rows`, `S`, `hbase`, `tokens` and `pos` are the window's, as batch_launch_rows got them.
    bool batch_commit_rows(const int* rows, int S, int hbase, const int* keep, const int32_t* tokens,
                           const int64_t* pos, std::string& err);
    /// Serves the layers of this stage's window that have rung (the CPU pool and the flags), with no CUDA call: 1 once
    /// every layer is served (or the window raises no host doorbells), 0 while one is still to ring.  batch_poll
    /// calls it, unless set_external_serve(true) moved it to a thread of its own (STRATA_PIPED_CONCURRENT: a CUDA
    /// call can wait for the driver's lock while another thread holds it waiting for the GPU, whose window waits
    /// for its doorbell, #31); batch_poll then makes no CUDA call before every layer is served.
    int batch_serve(PoolMultiFn pool, void* user);
    void set_external_serve(bool on) { ext_serve_.store(on, std::memory_order_release); }
    /// A slot's sampling (temperature / top_p / top_k / min_p / seed, and its penalty settings: the history comes from set_slot_history):
    /// its row is drawn again on the last stage with Philox(seed, position), as a solo window draws it.  Greedy by
    /// default.  Set on the first stage, it reaches the last.
    void set_slot_sampling(int slot, const strata::kernels::SamplerParams& sp) {
        if (slot >= 0 && slot < (int) slot_sp_.size()) {
            slot_sp_[(size_t) slot] = sp;
            slot_sp_[(size_t) slot].logit_bias = slot < (int) slot_bias_dev_.size() ? slot_bias_dev_[(size_t) slot] : nullptr;   // the slot's own bias array (set_slot_logit_bias)
        }
        if (next_) next_->set_slot_sampling(slot, sp);
    }
    /// A slot's logit bias (n_vocab floats; empty = none), added before the penalties and filters of its row, as a solo request's.  Reaches the last stage.
    bool set_slot_logit_bias(int slot, const std::vector<float>& bias, std::string& err);
    /// The slot's reply tail for its penalty window: the `n` tokens its session consumed since the reply began (the last penalty_last_n are used), the
    /// fed-back head not included.  Set before every batch window that holds the slot while it has a penalty; reaches the last stage.
    void set_slot_history(int slot, const int32_t* tail, int64_t n) {
        if (slot >= 0 && slot < (int) slot_tail_.size()) slot_tail_[(size_t) slot].assign(tail, tail + (n > 0 ? n : 0));
        if (next_) next_->set_slot_history(slot, tail, n);
    }
    /// QuantLab (12/06) the script guard of a slot (core/logit_bias.hpp): `guard` over the table `cls` (one byte per token id, alive while the slot decodes; a
    /// guard that is off, or a null table, clears it) and the bias its RELEASED rows read (`alt`: the request's own logit_bias, empty = none).  The slot's
    /// set_slot_logit_bias array is then the guarded one.  Reaches the last stage.
    bool set_slot_guard(int slot, const uint8_t* cls, const strata::core::ScriptGuard& guard, const std::vector<float>& alt, std::string& err);
    /// The guarded slot's reply tail for the guard's window: the `n` tokens its session consumed since the reply began (the last `guard.window` are used), the
    /// fed-back head not included - set_slot_history's tail, but always of the reply alone.  `skip`: how many of the slot's FIRST rows in its next window feed
    /// prompt tokens before the reply (a slot reading its turn): they are not counted, and are never released.  Set before every batch window that holds the
    /// slot while it is guarded; reaches the last stage.
    void set_slot_guard_tail(int slot, const int32_t* tail, int64_t n, int skip) {
        if (slot >= 0 && slot < (int) slot_gtail_.size()) {
            slot_gtail_[(size_t) slot].assign(tail, tail + (n > 0 ? n : 0));
            slot_gskip_[(size_t) slot] = skip > 0 ? skip : 0;
        }
        if (next_) next_->set_slot_guard_tail(slot, tail, n, skip);
    }
    /// QuantLab (12/07) THE SCRIPT GUARD'S UTF-8 PIECES (core/logit_bias.hpp, GuardPieces): the table a guarded row reads when it
    /// follows an unfinished character - it lowers, by its guard's bias, the tokens that would finish it as a character the guard
    /// lowers - and the device room the lowered entries of one window take (the most rows a window holds times the table's
    /// piece tokens: an int32 and a float each, some 20 KiB), taken NOW, so that a request allocates nothing.  The batch slots' rows read the table here
    /// (slot_row_draw); a solo window's entries come from set_piece_rows.  Null clears it.  false: the device gave no room -
    /// the guard goes on without the pieces.  After init (and init_slots); the caller keeps `pieces` alive while it is set.
    /// Reaches the last stage.
    bool set_guard_pieces(const strata::core::GuardPieces* pieces, std::string& err);
    /// The solo window at `pos0` of `T` rows lowers, by `bias`, its head's logits at `idx` (flat: row * n_vocab + token id;
    /// guard_piece_rows) before it samples, and puts them back after: what the sampler reads is lowered, and what the logprobs
    /// and STRATA_LOGITS_DUMP read after it is what was there.  Another window (another pos0 or T) lowers nothing, the same
    /// window run again (STRATA_QL_WINDOW_REDO) the same.  Empty = none; the engine clears it when a request starts and sets
    /// it before every window of a guarded request.  Reaches the last stage.
    void set_piece_rows(int64_t pos0, int T, const std::vector<int32_t>& idx, float bias) {
        piece_idx_.assign(idx.begin(), idx.end());
        piece_pos0_ = pos0;
        piece_T_ = T;
        piece_bias_ = bias;
        if (next_) next_->set_piece_rows(pos0, T, idx, bias);
    }
    const int32_t* batch_out() const { return b_out_; }
    bool last_stage() const { return g_ != nullptr && le_ == g_->n_layers; }
    /// commit() returns without waiting for its graph (a single-GPU session sets it): the next window follows it on
    /// the same stream and the drafter reads nothing it writes, so it overlaps the draft. Whoever reads or writes
    /// the session from another stream or the host afterwards (a new request, a checkpoint, a snapshot, the prompt
    /// path, the end of a run) calls wait_commit() first.  STRATA_COMMIT_SYNC=1 keeps the wait.
    static void set_commit_async(bool on);
    /// Waits for the last commit graph when commit() did not (an event recorded after it, not the whole device);
    /// false with `err` when it failed.  Free when nothing is pending.
    bool wait_commit(std::string& err);
    /// #5188 (--prefill-head-alias): every captured window graph is destroyed, so the next window of each size captures
    /// again and reads the buffers where they are now (the output head came back at another address).  Refuses (false)
    /// while a prelaunched window is pending.  `dropped`: how many graphs were destroyed.
    bool drop_window_graphs(int& dropped, std::string& err);

    // ---- PIPELINED WINDOWS (--pipeline-windows, a layer split on two GPUs).  One conversation's windows with the
    // stages overlapped: stage 0 runs window K+1 while stage 1 still runs window K.  The same window as `run`, driven
    // without blocking the host, so one host thread keeps a window in flight on each stage (the batch pipeline's
    // pattern, batch_launch / batch_poll, for one sequence with drafts).  Two verifiers per stage (one per window
    // parity) share the stage's stream and each has its own hand-off.  `pl_launch` stages and launches (it never
    // captures: `capture_all` first, with nothing in flight), `service` serves the layers whose doorbells have rung
    // and returns at once, `done` polls the window's completion, `pl_finish` reads the picks, `pl_commit_async`
    // queues the commit.  Nothing chains to `next_`: the caller drives every stage.
    /// The compute stream to use instead of a private one (the two verifiers of one stage share it).  Before `init`.
    void set_stream(cudaStream_t s) { ext_stream_ = s; }
    /// Every layer copies the token rows to the host (doorbell_publish), not only the layers with a routed expert
    /// outside the VRAM tier by the device's residency table: with windows in flight the adaptive tier marks an
    /// expert evicted on the host (the pool then computes it on the CPU) before the device table follows.  Also turns
    /// the device-planned layers (E-6) off, which read the device table this mode lets lag.  Before the first window
    /// (its graphs are captured there).
    void set_always_publish(bool on) {
        always_publish_ = on;
        if (on) { device_plan_ = false; device_hits_ = false; }
    }
    /// 0.1.43: the adaptive tier's overlap gate (see AdaptGate).  Refused (false) with the device-planned layers (E-6),
    /// which never ask the host.  The pointer must outlive the verifier's windows.
    bool set_adapt_gate(AdaptGate* g) {
        if (g != nullptr && (device_plan_ || device_hits_)) return false;
        adapt_gate_ = g;
        return true;
    }
    double ms_gate = 0;   ///< host time spent holding a layer's plan for the adaptive copies (decode timing prints it)
    cudaStream_t stream() const { return cs_; }
    int device() const { return device_; }
    /// Capture every window size and the commit graph now (a capture syncs the stream: never with a window in flight).
    bool capture_all(std::string& err);
    bool pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err);
    /// Stage a window ahead of its launch (positions, and the PLE rows from `ple_prev` = the two tokens before the
    /// window as they WILL be, their pages prefetched).  A later `pl_launch` of the same window (T, pos0, tokens, and
    /// `ss.ple_prev` equal to `ple_prev` by then) skips the staging; anything else stages again.
    bool prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err);
    /// 1: every layer served; 0: the GPU has not reached the next layer yet; -1: an error (`err`).
    int service(PoolMultiFn pool, void* user, std::string& err);
    bool in_flight() const { return fl_active_; }
    /// The window's graph (and its profile copy) completed; false while it runs.  An error sets `err`.
    bool done(std::string& err);
    /// After `done`: the profile, the last stage's host sampling and picks (`out` may be null on an earlier stage).
    bool pl_finish(int32_t* out, std::string& err);
    /// The commit without a host sync; `ss.ple_prev` advances now (host side).  A second call for the same window
    /// (after its state was restored) replays it with another count.
    bool pl_commit_async(int n_keep, std::string& err);
    /// Fold another verifier's counters and GPU profile into this one's (the two verifiers of one stage report once).
    void absorb_stats(Verifier& o);
    /// The watchdog's line for a pipelined verifier: in flight, layers served, the GPU's ring and flags, its events.
    void diag_pipelined(std::FILE* f, const char* name) const;

    /// Measurement hook (STRATA_LOGPOS): after run(), write one line per row t of the last window's head -
    /// "pos target logprob top top_logprob hit extra_logprob target_logprob_without_extra" - where row t is the
    /// distribution at pos0 + t, targets[t] is the token at pos0 + t + 1, extra_logprob is the log-probability of
    /// `extra_id` in the same row, and the last column is the target's log-probability in that row renormalized
    /// over every token but `extra_id` (both nan when they do not apply).  A layer split's earlier stage forwards
    /// to the stage that holds the head.
    bool window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                         std::string& err);

    /// Token t's residual after the last layer, (hc, n_embd) on the device, valid until the next `run`.
    const float* final_R(int t) const;
    const float* final_R_all() const { return next_ ? next_->final_R_all() : R_; }
    /// DFlash2 (before init): keep the tensor of these target layers for every row of each window in a device buffer,
    /// tap_dev() = [max_t][n_taps][n_embd] floats, valid until the next window.  `block_input`: each id names the block input of the layer
    /// after it (after the hyper-connection mix and per-stream norm, before attention: the RadixArk/Qwen4 tap) instead of the layer's own
    /// completed output (the default, the mean of the hc streams: the incoai/Flash-Next tap).  Single-stage verifiers only;
    /// STRATA_TAP_FILE (research dump) turns the same buffer on without this call.  See core/tap_plan.hpp for the mapping.
    void set_taps(const std::vector<int>& layers, bool block_input = false) { tap_req_ = layers; tap_block_ = block_input; }
    const float* tap_dev() const { return tap_dev_; }
    bool tapping() const { return tap_on_; }
    bool tap_block_input() const { return tap_block_; }
    /// Batch windows tap too (default off: the graphs of --batch windows carry no tap kernels): the slot drafters of DFlash2 read rows of tap_dev().  Before init.
    void set_batch_taps(bool on) { tap_batch_ = on; }
    /// Layer split (DFlash2): every stage of this chain keeps the requested layers inside its own range (set_taps on each stage before init).
    /// The valid requested layers (zero-based, below the last layer) in the order the drafter reads them; a stage's own buffer holds its share.
    int tap_total() const;
    /// True when every stage of the chain from this one holds its share of the taps (each stage that owns a requested layer taps it).
    bool tapping_chain() const;
    /// After a window (every stage's run has returned, so the taps are final): copy rows [row0, row0 + rows) of every stage's taps into
    /// `landing` rows [dst_row0, ...) as [row][tap_total()][n_embd] floats, on `landing_device` (any card; cudaMemcpyPeerAsync, no P2P needed;
    /// a single-stage chain is one copy).  The copies run on each stage's own tap stream, not behind its commit; `wait_stream` (the drafter's,
    /// on landing_device) then waits on an event of each, so the host does not block.  Bytes are copied as they are (no conversion).
    /// The same into pinned HOST memory ([rows][tap_total()][n_embd] floats at `dst`): the rows are final when this returns (the stages' tap streams are synchronised).
    bool gather_taps_host(float* dst, int row0, int rows, std::string& err);
    bool gather_taps(float* landing, int landing_device, int row0, int rows, int dst_row0, cudaStream_t wait_stream, std::string& err);

    /// The GPU plan the pool writes each layer (VRAM hits + the PCIe share of the misses); give it to the
    /// dispatch (`ExpertDispatch::plan`) before the first `run`.
    GpuPlanSink* plan_sink() { return &sink_; }
    /// Plan v0.3 P6: split the window into two token groups and pipeline the CPU experts of one with the GPU work
    /// of the other (default on).  Set before the first `run`.
    void set_split(bool on) { split_ = on; }
    /// Plan v0.3 P6: how the PCIe share of the misses reaches the GPU: 0 = DMA into staging (the copy engine works
    /// beside the CPU; best when the CPU is compute-bound, the i-quants), 1 = the grouped kernel reads the mapped
    /// arena directly, 2 = a copy kernel stages it inside the graph (no API calls on the pool's thread; best when
    /// the CPU is RAM-bound, Q2_0).  Set before the first `run`.
    void set_pcie_mode(int mode) { sink_.pcie_mode = mode; }
    /// Called before every window this verifier launches (run, the batch and pipelined launches): the device's
    /// residency table catches up with the host's (the adaptive tier's evictions while its copies are in flight,
    /// STRATA_ADAPT_FETCH's admissions).
    /// It gets this verifier's stream; false (with the message in `err`) fails the launch.
    void set_pre_launch(std::function<bool(cudaStream_t cs, std::string& err)> f) { pre_launch_ = std::move(f); }
    /// the pool never plans a PCIe share (--pcie-frac 0): the window skips that path.  Before the first run.
    void set_no_pcie_share(bool on) { no_pcie_share_ = on; }
    bool device_hits_active() const {
        return device_hits_ && no_pcie_share_ && !ar_on() && !always_publish_ && remote_opt_ == nullptr &&
               adapt_gate_ == nullptr && m_bal_ == nullptr;
    }

    /// The PCIe count of each layer from measured costs (PcieModel) instead of a fixed share: the spin kernels stamp
    /// each step's GPU work (the plan's arrival, the PCIe part's start, the wait for the CPU's rows; GPU clock), the host
    /// times its pool, and after each window *model (the dispatch's) takes the costs. One GPU, no batch slots. Set
    /// before `init` (the stamps are captured). `paused`: a request's own --pcie-frac holds meanwhile.
    void set_pcie_balance(PcieModel* model) { bal_ = model; }
    void pause_pcie_balance(bool paused) {
        bal_paused_ = paused;
        if (bal_ != nullptr && m_bal_ != nullptr) bal_->on = !paused;
    }
    bool pcie_balance_on() const { return bal_ != nullptr && m_bal_ != nullptr; }

    double ms_wait = 0, ms_pool = 0, ms_host = 0, ms_commit = 0;
    int64_t windows = 0;
    /// STRATA_VERIFY_PROFILE=1 - GPU stage times of the windows since the last call (ms per
    /// window), as one line; empty when off.
    std::string profile_report();
    /// STRATA_VERIFY_PROFILE: the same stage split, one line per window size T (bench: with STRATA_SPEC_T_CYCLE). Resets.
    std::string profile_by_t_report();
    /// STRATA_ROUTE_STATS=1: per window size, the routed experts per layer: distinct, and new per row (not in the rows before it). Resets.
    std::string route_stats_report();

private:
    RemoteExpertOpt* remote_opt_ = nullptr;
    bool capture(int T, std::string& err);
    // batch windows (see init_slots)
    std::vector<SessionState*> slots_;
    bool batch_rec_ = false;               ///< record_window is capturing a batch window
    int row_base_ = 0;                     ///< ... its hand-off rows start here (a pipeline group's own rows)
    int brow_[strata::kernels::kWindowMaxT] = {};                     ///< ... and row t is slot brow_[t]
    bool last_batch_ = false;              ///< the last run was a batch window (set_plan_slot: one group)
    std::map<std::vector<int>, cudaGraphExec_t> exec_bm_, commit_bm_;   ///< full row layout avoids slot-ID collisions
    std::map<std::vector<int>, uint64_t> bm_used_;   ///< last use of each captured layout (LRU)
    uint64_t bm_tick_ = 0;
    size_t batch_graph_limit_ = 0;         ///< 0: keep every captured batch graph (0.1.39); N: LRU-evict beyond N layouts
    int last_rows_[strata::kernels::kWindowMaxT] = {};                ///< the slots of the last batch window's rows
    std::vector<int> bkey(const int* rows, int S, int hbase) const {   // #871: the doorbell variant has its own graphs
        std::vector<int> k = batch_key(rows, S, hbase);
        k.push_back(ar_off_ ? 1 : 0);
        return k;
    }
    static std::vector<int> batch_key(const int* rows, int S, int hbase) {
        std::vector<int> k;
        k.reserve((size_t) S + 1);
        k.push_back(hbase);
        for (int t = 0; t < S; ++t) k.push_back(rows[t]);
        return k;
    }
    // batch_launch / batch_poll (with external serving, batch_serve runs on another thread: running and the served
    // layer count are atomics, set by batch_launch before running)
    std::atomic<bool> b_running_{false};
    std::atomic<int64_t> b_k_{0};
    int64_t b_steps_ = 0;
    std::atomic<bool> ext_serve_{false};
    // when a layer was last served (steady clock ticks): the serving thread writes it, batch_poll's checks read it
    std::atomic<int64_t> b_last_{0};
    void ring_now() {
        b_last_.store((int64_t) std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_release);
    }
    std::chrono::steady_clock::time_point last_ring() const {
        return std::chrono::steady_clock::time_point(
            std::chrono::steady_clock::duration(b_last_.load(std::memory_order_acquire)));
    }
    std::chrono::steady_clock::time_point ext_checked_{};   ///< batch_poll's last check with external serving
    int32_t b_out_[strata::kernels::kWindowMaxT] = {};
    std::vector<strata::kernels::SamplerParams> slot_sp_;
    std::vector<float*> slot_bias_dev_;                  ///< per slot: its logit bias on the device (null = none)
    std::vector<std::vector<int32_t>> slot_tail_;        ///< per slot: its reply tail for the penalty window (set_slot_history)
    // QuantLab (12/06) the script guard of the batch slots (set_slot_guard / set_slot_guard_tail)
    const uint8_t* slot_gcls_ = nullptr;                 ///< the token-class table (the engine's, one byte per token id)
    std::vector<strata::core::ScriptGuard> slot_guard_;  ///< per slot: its guard (off = none)
    std::vector<float*> slot_alt_dev_;                   ///< per slot: the bias its released rows read, on the device (null = none)
    // QuantLab (12/07) reserve_logit_bias: the slots' arrays while no slot holds them.  A slot takes its array from here and
    // gives it back here (bias_take / bias_give), so slot_bias_dev_ / slot_alt_dev_ stay "null = none" as they were.
    std::vector<float*> bias_spare_;
    bool bias_keep_ = false;                             ///< reserve_logit_bias ran: a slot's array goes back to bias_spare_
    float* bias_take();                                  ///< a spare array, else a new one (null: the device refused it)
    void bias_give(float* p);                            ///< back to the spares when they are kept, else freed
    std::vector<std::vector<int32_t>> slot_gtail_;       ///< per slot: its reply tail for the guard's window
    std::vector<int> slot_gskip_;                        ///< per slot: its first rows of the next window that feed prompt tokens
    // QuantLab (12/07) the script guard's UTF-8 pieces (set_guard_pieces / set_piece_rows)
    const strata::core::GuardPieces* gpieces_ = nullptr; ///< the table (the engine's; null: none)
    std::vector<int32_t> piece_idx_;                     ///< set_piece_rows: the solo window's lowered entries (flat)
    int64_t piece_pos0_ = -1;                            ///< ... the window they are for
    int piece_T_ = 0;
    float piece_bias_ = 0.0f;
    std::vector<int32_t> piece_row_ids_;                 ///< slot_row_draw: the token ids its batch row lowers (empty: none)
    float piece_row_bias_ = 0.0f;
    int32_t* piece_idx_dev_ = nullptr;                   ///< the device room: the entries one lowering takes...
    float* piece_save_dev_ = nullptr;                    ///< ... and their logits before
    size_t piece_cap_ = 0;                               ///< entries the room holds
    /// Lowers `n` entries (`ids`, flat from `logits`) by `bias` on cs_, the logits before kept; returns n, or 0 when it
    /// lowered nothing (no room, or the copy failed).  piece_restore puts them back.  CUDA / HIP.
    int piece_lower(float* logits, const int32_t* ids, size_t n, float bias);
    void piece_restore(float* logits, int n);
    int32_t* slot_hist_d_ = nullptr;                     ///< the penalty-history rows of the current batch window (device)
    size_t slot_hist_cap_ = 0;
    bool sample_rows(int S, std::string& err);
    int slot_row_draw(int S, int t, strata::kernels::SamplerParams& sp, const int32_t*& hist, int& hlen, std::vector<int32_t>& hrows, std::string& err);   ///< the sampled slots' rows of the last batch window
    int32_t* h_commitb_ = nullptr; int32_t* m_commitb_ = nullptr;   // per slot [1, 0, pos, -1 ..], stride 2 + max_t
    int32_t* commitb_ = nullptr;
    float* tail_snap_b_ = nullptr;         ///< per (slot, QSA layer) indexer tail snapshot
    void* arena_b_ = nullptr;
    int64_t last_pos_b_[strata::kernels::kWindowMaxT] = {};
    bool capture_batch(const int* rows, int S, int hbase, std::string& err);
    // STRATA_PIPED_MTP (init_deferred_commit): the saved rows, laid out as the window scratch (global layer index) with
    // dc_rows_ rows per layer instead of max_t_; the slots' accepted prefixes (mapped and device, 2 + max_t_ per slot)
    int dc_rows_ = 0;
    bool staging_deferred_ = false;   ///< stage_batch for batch_launch_rows: no capture_commit_batch
    float *dc_qkv_ = nullptr, *dc_h_ = nullptr, *dc_gate_ = nullptr, *dc_beta_ = nullptr, *dc_idx_ = nullptr;
    float* dc_hist_ = nullptr;
    void* dc_arena_ = nullptr;
    int32_t *h_commitd_ = nullptr, *m_commitd_ = nullptr, *commitd_ = nullptr;
    std::map<std::vector<int>, cudaGraphExec_t> save_bm_, dcommit_bm_;
    bool capture_deferred(const int* rows, int S, int hbase, std::string& err);
    /// Free the graph pair of the least recently used batch layout other than `keep` (`evicted`: there was one).
    bool evict_batch_graph(const std::vector<int>& keep, bool& evicted, std::string& err);
    /// cudaGraphInstantiate; out of VRAM, batch layouts other than `key` are evicted (LRU) until it fits, and then (a
    /// single-request window, `keep_t` > 0) the graphs of the other window sizes, largest first (#3702): a window size
    /// whose graph does not fit used to end the engine ("verify: instantiate: out of memory"); a freed size is captured
    /// again when it is next used.
    bool instantiate_evicting(cudaGraphExec_t& ex, cudaGraph_t graph, const std::vector<int>& key, const char* what,
                              std::string& err, int keep_t = -1, unsigned long long flags = 0);
    static std::atomic<uint64_t>& graphs_made_counter() {   // graphs_made(): one count for the process
        static std::atomic<uint64_t> n{0};
        return n;
    }
    /// Free the graph of the largest window size other than `keep_t` (and the prelaunched one); `evicted`: there was one.
    bool evict_window_graph(int keep_t, bool& evicted, std::string& err);
    bool no_window_eviction_ = false;   ///< capture_all wants every size at once: it must not free one to capture another
    // STRATA_GRAPH_PRIO (record_window / capture): the captured tails of the priority streams at their joins and the
    // main stream's tails at their forks, so that a capture that dropped the stream priorities can be repaired per
    // node (apply_node_priorities walks each tail back to its fork)
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)   // (the three methods are no-ops there)
    std::vector<cudaGraphNode_t> prio_forks_;
    std::vector<std::pair<cudaGraphNode_t, int>> prio_tails_;
#endif
    void note_prio_fork(cudaStream_t from, bool force = false);
    void note_prio_tail(cudaStream_t on, int prio, bool force = false);
    void apply_node_priorities(cudaGraph_t graph, int T);
    void collect_profile();   ///< STRATA_VERIFY_PROFILE: add the last window's stamps to prof_sum_
    void accumulate_profile(const unsigned long long* stamps);
    void accumulate_profile_inner(const unsigned long long* stamps);   ///< one window's stamps (host copy) into prof_sum_
    // pipelined windows (pl_launch ...)
    cudaStream_t ext_stream_ = nullptr;   ///< set_stream: the stage's shared stream (not destroyed here)
    bool always_publish_ = false;
    bool redo_ok_ = false;   ///< QuantLab (11/27): set_redo_ok
    bool adapt_gate_wait(int32_t layer, std::string& err);
    AdaptGate* adapt_gate_ = nullptr;     ///< 0.1.43: STRATA_ADAPT_OVERLAP's gate (null: off)
    void pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2]);
    cudaEvent_t ev_done_ = nullptr, ev_commit_ = nullptr;
    unsigned long long* prof_pin_ = nullptr;   ///< pinned host copy of the stamps (pipelined windows)
    bool fl_active_ = false, fl_prof_ = false, fl_ple_ = false, commit_live_ = false, pl_prestaged_ = false;
    int fl_T_ = 0;
    int64_t fl_k_ = 0, fl_total_ = 0;
    double fl_since_ms_ = 0, fl_flush_ms_ = 0, fl_launch_ms_ = 0;
    int32_t pl_prev_[2] = {-1, -1};
    std::vector<uint32_t> pl_ple_rows_;   ///< the window's PLE rows (T x PLE_N_HEADS), gathered when layer 0 is served
    bool capture_commit_batch(const int* rows, int S, int hbase, std::string& err);
    bool stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos, std::string& err);
    strata::kernels::SamplerParams sampling_ = [] {
        strata::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();   ///< greedy by default; per-request via set_sampling
    const int32_t* hist_d_ = nullptr;   ///< penalty-history row (set_history); null = no penalties apply
    const int32_t* spec_q_ = nullptr;   ///< set_spec_q: the drafter's q rows for the next window (host)
    int spec_nq_ = 0;
    bool spec_measure_ = false;   ///< explicit per-call measure borrow
    int32_t* d_spec_ = nullptr;          ///< device: kVerifyMaxT draft ids, then kVerifyMaxT q rows
    int hist_len_ = 0;
    bool head_sampling_ = true;          ///< set_head_sampling
#if defined(STRATA_GPU_METAL)
    void* metal_ = nullptr;              ///< the Metal decode window (metal/src/engine/window.cpp): init/run/commit go there
#endif
    std::vector<float> logit_bias_host_;
    float* logit_bias_device_ = nullptr;
    std::vector<float> logit_bias_alt_host_;   ///< QuantLab (12/06) the script guard: set_logit_bias_alt's array
    float* logit_bias_alt_device_ = nullptr;
    uint32_t bias_alt_rows_ = 0;               ///< set_bias_alt_rows: the released rows of the windows run() samples
    std::vector<float> logit_bias_alt2_host_;  ///< QuantLab (12/07) the word guard: set_logit_bias_alt2's array
    float* logit_bias_alt2_device_ = nullptr;
    uint32_t bias_alt2_rows_ = 0;              ///< set_bias_alt2_rows: the lowered rows of the windows run() samples
    int device_ = -1;                    ///< the device `init` ran on: run/commit switch to it (layer split)
    unsigned long long* rr_stats_ = nullptr;   ///< STRATA_ROUTE_RESIDENT's counters on device_ (#1578); null: none
    std::atomic<bool> released_{false};  ///< #267: release_gpu_waits ran (maybe on the watchdog thread): no more windows
    bool all_resident_ = false;           ///< 100% of experts in [lb_, le_) resident in VRAM: zero-doorbell graph
    /// #871: the zero-doorbell graph plans from the device residency table alone, so it is only right while every
    /// expert of the stage is in VRAM.  A prompt loan, a VRAM shrink or an adaptive swap marks some -1 for a while:
    /// every window then runs the doorbell graph (exec_nr_ / the batch key's top bit), the same as a stage that never
    /// was all-resident.  refresh_ar() looks at the host table before each window.
    bool ar_off_ = false;
    bool ar_on() const { return all_resident_ && !ar_off_; }
    void refresh_ar();
    uint32_t* h_plan_err_ = nullptr; uint32_t* m_plan_err_ = nullptr;   // set by resident_plan on a -1 (all-resident graph)
    const int32_t* h_res_ = nullptr;      ///< the host residency table (VerifyHits::h_res)
    bool device_plan_ = false;            ///< E-6: resident-only layers planned on the device (STRATA_VERIFY_DEVICE_PLAN)
    bool device_hits_ = false;            ///< STRATA_VERIFY_DEVICE_HITS: partial-VRAM hit groups planned on the device
    bool no_pcie_share_ = false;          ///< set_no_pcie_share: --pcie-frac 0 without dynamic PCIe staging
    bool head_bitplane_used_ = false;     ///< captured graph ran vhead_bitplane_argmax directly into m_out_ (head_logits_ lazy)
    void ensure_head_logits(int T);       ///< materialize full head_logits_ from head_mixed_ on demand when head_bitplane_used_
    uint32_t* skip_ = nullptr;            ///< E-6: per group, the ring whose plan the device built (0: the host's)
    unsigned* qcnt_ = nullptr;             ///< S26 STRATA_QFUSE: the HC read's q8_1 group counters (n_embd / 32)
    unsigned long long* slot_off_d_ = nullptr;   ///< E-6: the slot offsets on the device
    /// QuantLab (11/29): a per-expert K pack's (K gate/up, K down) tag byte per (layer, expert) on the device (tq_mix_tag >> 56; 0 for a
    /// layer that is not mixed), so the device planners tag their group pointers as the host plan does (expert_source.cpp's `mixed`).
    /// Made once at init beside slot_off_d_; null for a pack without per-expert K layers (upstream's packs: the planners unchanged)
    uint8_t* tq_tag_d_ = nullptr;
    int64_t lb_ = 0, le_ = -1;           ///< set_stage: the layers this verifier runs (-1: to the last)
    int handoff_rows_ = 0;               ///< set_handoff_rows (0: kVerifyNarrowT)
    const float* hand_in_ = nullptr;
    float* hand_out_ = nullptr;
    uint32_t* hflag_in_h_ = nullptr;     ///< set_handoff_flags: the incoming hand-off's ready word (host / device)
    uint32_t* hflag_in_d_ = nullptr;
    uint32_t* hflag_out_h_ = nullptr;    ///< ... and the outgoing one's
    uint32_t* hflag_out_d_ = nullptr;
    uint32_t* hcount_d_ = nullptr;       ///< handoff_publish's block counter (device memory)
    uint32_t* herr_h_ = nullptr;         ///< the bounded hand-off wait gave up (mapped; the reading stage's)
    uint32_t* herr_d_ = nullptr;
    uint32_t* hdrop_h_ = nullptr;        ///< STRATA_TEST_HANDOFF_DROP: the writing stage withholds its flag (mapped)
    uint32_t* hdrop_d_ = nullptr;
    bool handoff_failed(std::string& err) const;   ///< the bounded hand-off wait timed out in the last window
    int prelaunched_ = 0;                ///< prelaunch ran for a window of this size: run skips staging + launch
    /// The overlapped split: stage this window's inputs and launch its graph now (the graph waits on the hand-off
    /// flag); `run` then only serves the host side.  Called on a helper thread while the previous stage runs.
    bool prelaunch(int T, const int32_t* tokens, int64_t pos0, std::string& err);
    bool chain_overlap() const;          ///< this stage hands off through a flag to a next stage that waits on it
    Verifier* next_ = nullptr;
    void* next_user_ = nullptr;
    bool ple_stage() const { return lb_ <= 1 && 1 < le_; }   ///< holds layer 1, where the PLE block runs
    void stage_inputs(int T, const int32_t* tokens, int64_t pos0);
    bool staged_ = false;
    bool copy_used_ = false;
    bool capture_commit(std::string& err);
    bool record_window(int T, cudaStream_t cs, std::string& err);
    // #649: STRATA_VERIFY_TRACE=1 - a host event ring (trace_ev) and GPU breadcrumbs: the profiler's stamp points,
    // per layer and token group, written to mapped memory (null when the trace is off)
    void trace_ev(const char* what, int64_t step, int64_t layer, int64_t aux) const;
    unsigned long long* trace_h_ = nullptr;
    unsigned long long* trace_m_ = nullptr;
    size_t trace_n_ = 0;
    static constexpr int kProfPer = 34;              // stamps per layer (32 left the hc-read second
                                      // half's up-stamp at slot 32 = the next layer's slot 0: D8)
    bool prof_on_ = false;
    unsigned long long* prof_ = nullptr;              // device: n_layers * kProfPer + 4 stamps
    std::vector<unsigned long long> prof_h_;
    double prof_sum_[2][kProfPer] = {};   // [GDN / QSA layers][stage]
    int64_t prof_windows_ = 0;
    double prof_t_sum_[strata::kernels::kVerifyLongT + 1][2][kProfPer] = {};   // the same per window size T (1..16), for profile_by_t_report
    int64_t prof_t_win_[strata::kernels::kVerifyLongT + 1] = {};
    bool rs_on_ = false;                      // STRATA_ROUTE_STATS
    unsigned long long* rs_dev_ = nullptr;    // [9 T][n_layers][8 rows]: experts of row r that no earlier row of the window routed to
    int64_t rs_win_[strata::kernels::kVerifyLongT + 1] = {};

    const WeightTable* wt_ = nullptr;
    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    VerifyHits hits_;
    const NativeHead* head_ = nullptr;
    mutable bool split_logits_materialized_ = false;
    void ensure_full_logits(int T, bool sync) const;
    int max_t_ = 0;
    float* ple_key_ = nullptr;   ///< STRATA_PLE_BATCH: the window rows' PLE key / value projections
    float* ple_val_ = nullptr;
    int last_t_ = 0;
    int64_t last_pos0_ = 0;
    int32_t last_tokens_[strata::kernels::kVerifyLongT] = {};
    int64_t n_vocab_ = 0;
    cudaStream_t cs_ = nullptr;
    cudaStream_t sh_cs_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
    // STRATA_DF_BRANCH: a layer's mixer work that reads only the layer's input, captured as parallel graph branches
    // on these side streams (record_window); the same kernels on the same inputs, only their order is freer
    bool df_branch_ = false;
    cudaStream_t df_side_[2] = {};
    cudaEvent_t df_fork_ = nullptr;
    cudaEvent_t df_join_[2] = {};
    // [sel_long_][T]: bit 0 is the long-context QSA select (STRATA_SELECT_LONG=1: multi-CTA top-k, shuffle-free decode
    // scores; see run()), bit 1 (QuantLab 12/02) the tail skip's renormalisation past STRATA_ROUTE_TAIL_RENORM_MIN_KV
    // cells (window_variant); without them only [0] is ever captured
    // (per window size T = 1..kVerifyLongT: a solo window is at most 8 rows (16 with --lookup-max-t), but a merge window of a wide batch is not)
    cudaGraphExec_t exec_[4][strata::kernels::kVerifyLongT + 1] = {};
    cudaGraphExec_t exec_nr_[4][strata::kernels::kVerifyLongT + 1] = {};   // #871: the doorbell variant of a stage that is all-resident otherwise
    bool launched_[4][strata::kernels::kVerifyLongT + 1] = {}, launched_nr_[4][strata::kernels::kVerifyLongT + 1] = {};   ///< this graph has been launched once (early_ple_flag: a cold first launch raises the PLE flag first)
    int sel_long_ = 0;
    int rn_rank_ = -1;   // QuantLab 12/02: the tail skip rank the bit-1 window graphs are captured with (-1: none yet)
    int window_variant(int64_t end);   // QuantLab 12/02: sel_long_ for a window whose context ends at `end` cells (verify.cpp)
    // fork 34a35db (STRATA_SIDE_MIXER=1): the GDN gates and the QSA indexer on a branch of the window's graph beside the
    // mixer's projections, joined before the recurrence / the attention
    cudaStream_t side_ = nullptr;
    cudaEvent_t mfork_ = nullptr, mjoin_ = nullptr;
    // fork b063c13 (STRATA_SIDE_MIXER=2): a second branch for the GDN gate projection and the QSA queries' chain
    cudaStream_t side2_ = nullptr;
    cudaEvent_t pfork_ = nullptr, pjoin_ = nullptr;
    bool capture_oom_ = false;          // the last capture's instantiate found no VRAM (prepare)
    cudaGraphExec_t commit_exec_ = nullptr;

    // mapped staging (host pointer, device alias)
    int32_t* h_tok_ = nullptr;   int32_t* m_tok_ = nullptr;     // T
    int32_t* h_step_ = nullptr;  int32_t* m_step_ = nullptr;    // T * kStepCount
    int32_t* h_pos_ = nullptr;   int32_t* m_pos_ = nullptr;     // T * n_head
    int32_t* h_commit_ = nullptr; int32_t* m_commit_ = nullptr; // [n_keep, n_keep-1, pos_0 .. pos_{T-1}]
    float* h_ple_ = nullptr;     float* m_ple_ = nullptr;       // T * n_embd
    int32_t* h_out_ = nullptr;   int32_t* m_out_ = nullptr;     // T argmax ids
    // STRATA_TAP_FILE (off by default; nothing is allocated or captured without it): the DFlash2 experiment's hook.
    // After each layer in STRATA_TAP_LAYERS (default 5,15,25,35,45) the window copies the layer's completed output
    // (the residual with its pending FFN write applied, the mean of the hc streams) per row; run() appends
    // (pos, token, taps) records to the file.
    bool tap_on_ = false;
    bool tap_batch_ = false;                      ///< set_batch_taps
    bool tap_block_ = false;                      ///< set_taps(..., block_input): the next layer's input (core/tap_plan.hpp), not the layer output
    std::vector<int> tap_req_;                    ///< set_taps
    std::vector<int> tap_layers_;                 ///< the tapped layer ids (zero-based; completed outputs, or block inputs of that layer)
    std::vector<int> tap_slot_;                   ///< layer -> slot in tap_layers_, or -1
    float* tap_dev_ = nullptr;                    ///< [max_t][n_taps][n_embd]
    float* tap_scratch_ = nullptr;                ///< one row's streams, [hc][n_embd]
    cudaStream_t tap_cs_ = nullptr;               ///< gather_taps: this stage's copies of its taps (lazily created on device_)
    cudaEvent_t tap_ev_ = nullptr;
    float* h_tap_ = nullptr;     float* m_tap_ = nullptr;       ///< the mapped copy of tap_dev_
    std::FILE* tap_file_ = nullptr;
    bool tap_split_ = false;                      ///< STRATA_TAP_FILE on a layer split - this (first) stage gathers the chain's taps to the host
    std::vector<float> tap_split_host_;           ///< [max_t][all taps][n_embd]
    void tap_write(int T, const int32_t* tokens, int64_t pos0);
    uint32_t* h_nf_ = nullptr;   uint32_t* m_nf_ = nullptr;     // #879: kVerifyMaxT * kNonfiniteBlocks flags
    int nf_row_ = -1;                     ///< nonfinite_row()
    int64_t nf_pos_ = -1;                 ///< nonfinite_pos()
    uint32_t nf_mask_ = 0;                ///< nonfinite_in(): bit t = row t
    void note_nonfinite(int T, const int64_t* pos_b);   ///< the window's flags (+ STRATA_NAN_INJECT) -> nf_row_
    float* h_x_ = nullptr;       float* m_x_ = nullptr;         // doorbell payload: T * n_embd
    int32_t* h_ids_ = nullptr;   int32_t* m_ids_ = nullptr;     // T * k
    // QuantLab (11/13) STRATA_QL_PREDICT_STATS=2: the early routing's router logits (E0: the FFN-side read of the layer's
    // entrance residual; E1: the mixer's input), device scratch and the mapped copy [layer][E0, E1][max_t][n_expert]
    float* qe_logits_ = nullptr; float* qe_mixed_ = nullptr; float* qe_xn_ = nullptr;
    float* qe_lo_ = nullptr;     float* qe_rs_ = nullptr;     float* qe_inj_ = nullptr;
    float* h_qe_ = nullptr;      float* m_qe_ = nullptr;
    uint32_t* h_qe_flag_ = nullptr; uint32_t* m_qe_flag_ = nullptr;   ///< the last step whose early logits landed
    // QuantLab (11/13) STRATA_QL_PREFETCH=m: the light early routing E0 on a side stream (the FFN-side read of the layer's
    // entrance residual, the router, the device top-10), its ids in mapped memory with a landed flag (the step number),
    // and m staging slots per token group the host copies the predicted PCIe experts into before the layer's plan
    int pf_m_ = 0;
    float* pf_mixed_ = nullptr; float* pf_xn_ = nullptr; float* pf_lo_ = nullptr; float* pf_rs_ = nullptr;
    float* pf_inj_ = nullptr;   float* pf_logits_ = nullptr; float* pf_w_ = nullptr; int32_t* pf_ids_ = nullptr;
    uint8_t* pf_slots_ = nullptr;                                     ///< 2 x m slots of max_blob bytes (group 0, group 1)
    int32_t* h_pf_ids_ = nullptr; int32_t* m_pf_ids_ = nullptr;      ///< T * k
    bool pf_pending_ = false;   ///< QuantLab (11/23) STRATA_QL_PF_HOSTFLAG: this step's prefetch copies were issued
    uint8_t* h_pfb_ = nullptr;   ///< QuantLab (11/23) STRATA_QL_PF_BOUNCE: page-locked ring [2 banks][2 groups][m][max_blob]
    uint32_t* h_pf_flag_ = nullptr; uint32_t* m_pf_flag_ = nullptr;
    uint32_t* h_pfland_ = nullptr; uint32_t* m_pfland_ = nullptr;   ///< QuantLab (11/23) STRATA_QL_PF_LAND: the prefetch landed
    cudaStream_t pf_cs_ = nullptr;
    cudaEvent_t pf_fork_ = nullptr, pf_join_ = nullptr;
    float* h_w_ = nullptr;       float* m_w_ = nullptr;         // T * k
    uint32_t* h_seq_ = nullptr;  uint32_t* m_seq_ = nullptr;
    uint32_t* h_flag_ = nullptr; uint32_t* m_flag_ = nullptr;
    uint32_t* h_flagA_ = nullptr; uint32_t* m_flagA_ = nullptr;  // the GPU plan is in place
    uint32_t* h_flagB_ = nullptr; uint32_t* m_flagB_ = nullptr;  // the PCIe share's DMA copies have landed
    // STRATA_MEGAKERNEL=1 (RDNA3/4 persistent GDN dense chain): device counter scratch + mapped stall word
    unsigned* mk_counters_ = nullptr;
    unsigned* h_mk_stall_ = nullptr;
    unsigned* m_mk_stall_ = nullptr;
    bool mk_in_graph_ = false;
    bool megakernel_stall_take();
    void megakernel_off();
    // set_pcie_balance: per step (layer x group, stride 2 groups) the GPU's clock as the plan arrives, as the PCIe
    // part starts and as it waits for the CPU rows (4 words a step); the pool's ms, its experts, the PCIe ones, and
    // whether the step had a plan
    unsigned long long* h_bal_ = nullptr; unsigned long long* m_bal_ = nullptr;
    std::vector<double> bal_p_;
    std::vector<int32_t> bal_nc_, bal_np_;
    std::vector<char> bal_ok_;
    PcieModel* bal_ = nullptr;
    bool bal_paused_ = false;
    void pcie_balance_window(int64_t steps, int G);
    cudaEvent_t commit_done_ = nullptr;   // recorded after an async commit (set_commit_async); see wait_commit
    bool commit_pending_ = false;
    cudaStream_t copy_ = nullptr;                                 // the copy engine's stream (DMA of missed experts)
    using FlagSet = strata::core::FlagRaise;
    FlagSet flag_sets_[2 * 64 * 2] = {};                          // host-function arguments, one per (layer, group)
    // QuantLab (11/29): Sync's flag sets and job rings live on the heap, not in the Verifier - main holds two Verifiers as locals, and
    // these arrays (about 90 KB a Verifier, the DMA ring alone 74 KB) took main's 1 MiB stack that much closer to its end than
    // upstream's (the engine overflowed it at start-up under compute-sanitizer).  Sized once here and never resized: an element's
    // address, handed to a host function, stays valid for the Verifier's life.
    std::vector<FlagSet> dma_flag_sets_ = std::vector<FlagSet>(2 * 64 * 2);   // QuantLab (11/26, review #1): ql_dma_submit's (THREAD0), per Verifier
    std::vector<FlagSet> pf_land_sets_ = std::vector<FlagSet>(2 * 64 * 2);    // QuantLab (11/23) STRATA_QL_PF_LAND: the prefetch flag's
    static void fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes);
    static void raise_flag(uint32_t* flag, uint32_t value);
    /// QuantLab (11/23) STRATA_QL_PF_LAND: the prefetch flag to 0, once the window and the copy stream are synced
    void pf_land_reset();
    /// Flag B for `want`, behind every copy queued on copy_ (an empty plan must not overtake an earlier layer's DMA).
    void raise_flag_b_ordered(uint32_t want);
    /// QuantLab (11/9): flag B's raise - with STRATA_QL_DMA_GPUFLAG=1 and --pcie-mode dma a kernel on the copy stream
    /// (after the layer's copies, or alone for a layer with none: every raise in order there), else upstream's ordered raise
    void raise_flagB(uint32_t want);
    // QuantLab (11/9) STRATA_QL_DMA_THREAD=1 (with STRATA_QL_DMA_GPUFLAG): the PCIe share's DMA submissions and flag B's
    // kernels go to a thread of their own, in order, so the pool's thread does not spend the API calls (~22 us a layer on
    // the RTX 3080 under WDDM) before its own experts.  The window's end waits for the queue (ql_dma_drain) before it syncs
    // the copy stream.
    struct QlDmaJob {
        uint8_t* stage = nullptr;
        const uint8_t* src[16] = {};
        size_t sizes[16] = {};
        uint8_t* dst[16] = {};   // QuantLab (11/30) STRATA_QL_DMA_ADMIT: a copy's own target, a VRAM seat (null: stage + i * bytes)
        int n = 0;
        size_t bytes = 0;
        uint32_t want = 0;
    };
    static constexpr uint32_t kQlDmaRing = 256;
    std::vector<QlDmaJob> ql_dma_jobs_ = std::vector<QlDmaJob>(kQlDmaRing);   // (11/29: on the heap, see dma_flag_sets_)
    std::atomic<uint32_t> ql_dma_head_{0};   ///< jobs pushed (the pool's thread)
    std::atomic<uint32_t> ql_dma_done_{0};   ///< jobs submitted (the DMA thread)
    std::atomic<bool> ql_dma_quit_{false};
    std::thread ql_dma_thr_;
    void ql_dma_push(const QlDmaJob& j);
    void ql_dma_drain();
    bool ql_dma_pending() const {   // QuantLab (11/24): + the prefetch queue (STRATA_QL_PF_QUEUE; empty otherwise)
        return ql_dma_done_.load(std::memory_order_acquire) != ql_dma_head_.load(std::memory_order_acquire) ||
               ql_pfq_done_.load(std::memory_order_acquire) != ql_pfq_head_.load(std::memory_order_acquire);
    }
    void ql_dma_loop();
    void ql_dma_stop();
    void ql_dma_submit(const QlDmaJob& j);
    // QuantLab (11/23) STRATA_QL_PF_THREAD=1: the prefetch copies on their own thread and stream
    struct QlPfJob {
        void* dst[8] = {};
        const void* src[8] = {};
        uint8_t* ring[8] = {};   ///< non-null: the bounce - the host copies src there first, the DMA reads it
        size_t bytes[8] = {};
        int n = 0;
        uint32_t slot = 0;       ///< its event
    };
    static constexpr uint32_t kQlPfRing = 8;
    std::vector<QlPfJob> ql_pf_jobs_ = std::vector<QlPfJob>(kQlPfRing);   // (11/29: on the heap, see dma_flag_sets_)
    std::atomic<uint32_t> ql_pf_head_{0};
    std::atomic<uint32_t> ql_pf_done_{0};
    std::atomic<bool> ql_pf_quit_{false};
    std::thread ql_pf_thr_;
    cudaStream_t pf_copy_ = nullptr;
    cudaEvent_t pf_ev_[kQlPfRing] = {};
    bool pf_job_live_ = false;   ///< this step's prefetch went to the thread (fetch_dma waits for its event)
    uint32_t pf_job_ = 0;        ///< that job's number (it is done when ql_pf_done_ > pf_job_)
    std::atomic<long long> ql_pf_bounced_n_{0};
    std::atomic<long long> ql_pf_bounce_ns_{0};
    void ql_pf_push(const QlPfJob& j);
    void ql_pf_loop();
    void ql_pf_stop();
    // QuantLab (11/24) STRATA_QL_PF_QUEUE=1 (with STRATA_QL_PF_LAND=1 and STRATA_QL_DMA_THREAD0=1): the prefetch copies are the
    // DMA thread's second queue (P1).  The thread issues every queued job of the layer's own copies (P0) first, then a P1
    // job (its copies and PF_LAND's raise behind them on copy_), so the verifier's thread spends no API call on them.  A
    // step whose plan reads no prefetch slot has PF_LAND raised at once (the GPU does not wait for copies it will not read);
    // a window of two token groups copies nothing ahead (no raise of group 1 can pass group 0's copies), and its direct
    // flag-B raises go behind the DMA queue.  sync-transfer-design-1123.md 10.7.
    struct QlPfqJob {
        void* dst[8] = {};
        const void* src[8] = {};
        size_t bytes[8] = {};
        int n = 0;
        uint32_t want = 0;       ///< PF_LAND's value once they have landed
    };
    static constexpr uint32_t kQlPfqRing = 16;
    std::vector<QlPfqJob> ql_pfq_jobs_ = std::vector<QlPfqJob>(kQlPfqRing);   // (11/29: on the heap, see dma_flag_sets_)
    std::atomic<uint32_t> ql_pfq_head_{0};   ///< P1 jobs pushed (the verifier's thread)
    std::atomic<uint32_t> ql_pfq_done_{0};   ///< P1 jobs issued (the DMA thread)
    std::atomic<uint32_t> ql_dma_kick_{0};   ///< bumped by both pushes and the stop: the queue loop's wake
    std::vector<FlagSet> pfq_land_sets_ = std::vector<FlagSet>(2 * 64 * 2);   // QuantLab (11/26, review #11): one per step, as flag_sets_ (was 64); (11/29: on the heap)
    bool pfq_step_live_ = false;             ///< this step queued prefetch copies (fetch_dma decides PF_LAND's raise)
    int ql_cur_G_ = 1;                       ///< this window's token groups
    void ql_pfq_push(const QlPfqJob& j);
    void ql_pfq_submit(const QlPfqJob& j);
    void ql_dma_loop_q();
    void raise_flagB_ordered(uint32_t want);   ///< raise_flagB, behind the DMA queue in a two-group window (PF_QUEUE)
    int32_t* h_plan_ = nullptr;  int32_t* m_plan_ = nullptr;     // counts | start | dst | tok | ptr (as int32 pairs)
    int64_t plan_i32_ = 0;                                        // int32 words in the plan block
    int64_t dst2_off_ = 0;                                        // its PCIe groups' slot targets (GpuPlanSink::dst2)
    GpuPlanSink sink_;
    uint32_t cur_layer_ = 0;
    static void publish_plan(void* ctx);
    void set_plan_slot(int grp);
    bool split_ = false;   // opt-in (--spec-split): exact but slower, see the overlap study
    std::function<bool(cudaStream_t, std::string&)> pre_launch_;   // set_pre_launch
    int groups_[strata::kernels::kVerifyLongT + 1] = {};
    float* h_ymiss_ = nullptr;   float* m_ymiss_ = nullptr;     // T * k * n_embd

    // device
    void* arena_ = nullptr;
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *commit_ = nullptr;
    float *ple_ = nullptr, *emb_ = nullptr, *R_ = nullptr, *mixed_ = nullptr, *bo_ = nullptr;
    float *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *xn_ = nullptr;
    uint8_t* xq_ = nullptr;                                   // T columns of q8_1
    uint8_t* xil_ = nullptr;                                  // fork F4: the interleaved copy of xq_'s 2-4 columns
    uint8_t* sh_xq_ = nullptr;                                // T columns of q8_1 for shared expert branch
    float *qkv_L_ = nullptr, *h_L_ = nullptr, *gate_L_ = nullptr, *beta_L_ = nullptr;   // per GDN layer
    float *z_ = nullptr, *y_ = nullptr, *y_dummy_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *idx_raw_L_ = nullptr;
    float *qidx_ = nullptr, *scores_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr, *attn_scratch_ = nullptr;
    float* tail_snap_ = nullptr;                              // per QSA layer
    int32_t* sel_ = nullptr;
    int32_t* topk_scratch_ = nullptr;   // qsa_block_topk_long's multi-CTA exchange (STRATA_SELECT_LONG=1 only)
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *hit_out_ = nullptr;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr;
    int32_t* plan_ = nullptr;                                     // device copy of the plan block
    uint8_t* staging_ = nullptr;                                  // VRAM slots for the PCIe share of the misses
    unsigned long long* kptr_ = nullptr;                          // QuantLab (11/26) STRATA_QL_KMODE_LEAN: staged pointers, 2 groups
    static constexpr int64_t kStagingBlobs = 16;
    static constexpr int64_t kPcieGroupRows = 4;                  // the PCIe call's groups side by side (of <= 16)
    uint8_t* hit_xq_ = nullptr;
    uint8_t* nat_xq_ = nullptr;   // plan v0.3 P6: q8_1 activations for a native pack's grouped experts
    float* nat_xr_ = nullptr;     // APR: the Hadamard-rotated expert input (the shared expert and the CPU keep xm); nullptr
                                  // unless some layer's gate/up is folded
    const float* had_sx_ = nullptr;   // APR: device sign vectors for x (n_embd) and h (n_ff); nullptr = identity
    const float* had_sh_ = nullptr;
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float *head_mixed_ = nullptr, *head_inj_ = nullptr, *head_logits_ = nullptr;
    uint16_t* sh_bf16_ = nullptr;
    uint8_t* arg_scratch_ = nullptr;   ///< argmax_rows' partials and counters
    int32_t* one_ = nullptr;           ///< device {1}: the n_keep of a one-token window, which commits itself
    float *sh_gate_ = nullptr, *sh_up_ = nullptr, *sh_g_ = nullptr;
    float* hist_snap_ = nullptr;                              // T * NG_HIST * NG_HC_DIM
    float* redo_hist_ = nullptr;                              // QuantLab (11/18): the PLE history before the window (NG_HIST * NG_HC_DIM)
    int64_t cap_ = 0, max_blocks_ = 0, attn_scratch_floats_ = 0;
};

}  // namespace strata::core
