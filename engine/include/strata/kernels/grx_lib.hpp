// include/strata/kernels/grx_lib.hpp - QuantLab (11/27 grx, engine 1; 11/30 on 0.2.23, plan 2, engine 2): strata_grx, the
// hyper-connection read's forms a Sync pack's default configuration never takes, as a library of their own next to the CUDA
// engine (STRATA_KERNEL_SPLIT; fused_gr.cu built a second time with STRATA_GRX_LIB, src/kernels/cuda/grx_lib.cu its entry points).
//
// The engine's copy (STRATA_GRX_FWD) keeps what a Sync pack runs by default: the bf16 multi read (plain / split / staged) with its
// start-up check, the single-token read, the int8 read's default forms (STRATA_QL_HC_BW=4: the old down and up kernels and the
// prefetching down kernel at STRATA_QL_HC_BW_PF=4) and upstream's sm_80+ default Q8_0 read (STRATA_HC_Q8_TC=1: the exact
// gr_down_q8_fast<T, 4, true> and the INT8 TC gr_up_q8_tc) - the two reads fused_gr_hc_i8_tune times against each other at every
// start - and the small kernels.  The library has the int8 read's other forms (STRATA_QL_HC_BW=1 / 2 / 3 / 5 / 6, the other
// prefetch depths, the probe, the INFO lines), upstream's other Q8_0 forms (STRATA_HC_Q8_TC=0 / 2, BF16TC, TSUM, and its reads on
// a card below sm_80), the stream-split v3 read (STRATA_GR_V3: only a bf16 read takes it) and the persistent kernel
// (STRATA_HC_PERSIST), and none of the engine's kernels: the kept int8 / Q8_0 kernels, the default read and the timing stamps it
// needs are the engine's, handed over at open.
//
// The engine opens it at start (generate.cpp, beside strata_iqx / strata_mmvqx: after the dense load - where the int8 read's
// start-up timing ran - and before the expert cache takes the free VRAM) when the model has hyper-connections and its read takes
// one of those forms on a card here (fused_gr_open_for_start); the start-up timing on a card below sm_80 opened it already (for
// upstream's read it compares), and such a card says so in the start-up line.  A call after the decision opens it then and says
// so ("the R5 decision missed"; with STRATA_KSPLIT_STRICT=1 the engine ends).  The library's settings follow the engine's: the
// environment is the same, the int8 read's STRATA_QL_HC_BW / _UPW (or the bench's setters) go with every call, and the bench's v3
// setter is replayed into it (set_int).
#pragma once

#include "strata/kernels/fused_gr.hpp"

#include <cstdint>
#include <string>

#define STRATA_GRX_ABI_VERSION 3

#if defined(_WIN32)
#define STRATA_GRX_LIB_NAME "strata_grx.dll"
#else
#define STRATA_GRX_LIB_NAME "libstrata_grx.so"
#endif

// the engine's side (src/kernels/grx_loader.cpp)
namespace strata::kernels::grx_lib {
enum Fn : int { kI8 = 1, kQ8 = 2, kV3 = 3 };
enum Set : int { kSetV3Pf = 1 };
/// at start: opened when `needed` (`what`: the forms that asked, for the start-up line), and no open after this call without
/// the line that says so; an open before it (the start-up timing on a card below sm_80) is said here too
bool open_for_start(bool needed, const std::string& what, std::string& err);
bool is_open();
/// the multi read `fn` of the GrMulti at `m` (`m_bytes` its size, checked); kV3: 1 = run, 0 = not on this card (the default read
/// follows); bw / upw: the engine's STRATA_QL_HC_BW / _UPW now
int read(int fn, const void* m, int m_bytes, float* scratch, void* stream, unsigned long long* stamp_buf, int stamp_i0, int bw,
         int upw);
void persist_init();
bool read_persist(const FusedGrArgs* a, int n_tok, void* stream);
/// the bench's setters (kSetV3Pf: fused_gr_v3_pf), kept and replayed into the library when it opens
void set_int(int key, int value);
/// the bench's resource lines of the v3 kernels (fused_gr_v3_print_resources), from the library (opened for it)
void v3_print_resources();
/// fused_gr.cu's engine copy: the int8 read's kernels the engine keeps, launched for the library's copy (handed over at open):
/// which 0 = the old down, 1 = STRATA_QL_HC_BW=4's prefetching down at depth 4, 2 = the old up
void i8_kept(int which, int T, const void* m, float* part, float* ssg, uint32_t* qlo, float* dlo, int inj, void* stream);
/// fused_gr.cu's engine copy: upstream's sm_80+ default Q8_0 kernels, launched for the library's copy (handed over at open):
/// which 0 = gr_down_q8_fast<T, 4, true>, 1 = gr_up_q8_tc<T>
void q8_kept(int which, int T, const void* m, float* part, float* ssg, void* stream);
}  // namespace strata::kernels::grx_lib

// the library's side: fused_gr.cu's STRATA_GRX_LIB copy (grx_lib.cu calls these)
namespace strata::kernels::grx_impl {
/// the engine's fused_gr_read_multi (the default read, for the persistent kernel's start-up check), handed over at open
using ReadMultiFn = bool (*)(const FusedGrArgs*, int, float*, void*, unsigned long long*, int);
void set_read_multi(ReadMultiFn f);
/// the engine's gpu_stamp (verify_kernels.cu: the timing stamps, inside the verify window's PDL scope), handed over at open
using StampFn = void (*)(unsigned long long*, int, void*);
void set_stamp(StampFn f);
/// the engine's grx_lib::i8_kept / q8_kept (the int8 and Q8_0 kernels the engine keeps: strata_grx holds none of them)
using I8KeptFn = void (*)(int, int, const void*, float*, float*, uint32_t*, float*, int, void*);
void set_i8_kept(I8KeptFn f);
using Q8KeptFn = void (*)(int, int, const void*, float*, float*, void*);
void set_q8_kept(Q8KeptFn f);
/// the current device just started in the library (strata_grx_init): the start-up check's settings of its own kernels (the
/// carveout of upstream's sm_70 / split Q8_0 kernels, which the engine's fused_gr_check set before the split)
void init_device();
int read(int fn, const void* m, int m_bytes, float* scratch, void* stream, unsigned long long* stamp_buf, int stamp_i0, int bw,
         int upw);
}  // namespace strata::kernels::grx_impl

extern "C" {
typedef int (*strata_grx_abi_fn)();
typedef const char* (*strata_grx_build_fn)();
typedef const char* (*strata_grx_error_fn)();
typedef int (*strata_grx_init_fn)(int device);
/// 0 / 1 as grx_lib::read, or < 0: an error (strata_grx_error has its text)
typedef int (*strata_grx_read_fn)(int device, int fn, const void* m, int m_bytes, float* scratch, void* stream,
                                  unsigned long long* stamp_buf, int stamp_i0, int bw, int upw);
typedef void (*strata_grx_persist_init_fn)(int device);
typedef int (*strata_grx_read_persist_fn)(int device, const void* a, int n_tok, void* stream);
typedef void (*strata_grx_set_fn)(int key, int value);
typedef void (*strata_grx_v3_resources_fn)(int device);
typedef void (*strata_grx_hook_fn)(strata::kernels::grx_impl::ReadMultiFn read_multi, strata::kernels::grx_impl::StampFn stamp,
                                   strata::kernels::grx_impl::I8KeptFn i8_kept, strata::kernels::grx_impl::Q8KeptFn q8_kept);
}
