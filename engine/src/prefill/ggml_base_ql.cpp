// src/prefill/ggml_base_ql.cpp - QuantLab (11/30): the few ggml-base symbols that llama.cpp's MMQ, its quantizer and moe_mmq.cu call, for
// strata_mmq_ql (STRATA_QL_MMQ_SHORT), in ggml_cuda_host.cu's manner (that file holds ggml-cuda.cu's): a release engine configures no ggml
// (CMakeLists.txt), and with a ggml-base target cmake/backends/cpu.cmake would link ggml-cpu and ggml-base into strata_kernels_cpu.  The
// type geometry comes from Strata's own type table (strata/quant/types.hpp: the GGUF ids with ggml's block sizes, bytes and names); the
// trellis types and the Sync-S rates (ids above GGML_TYPE_COUNT) are moe_mmq.cu's own (type_blck / type_bytes) and never asked here.
// ggml_abort and ggml_log_internal write to stderr, ggml_nbytes is ggml.c's.
#include "ggml.h"

#include "strata/quant/types.hpp"

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>

extern "C" {

void ggml_log_internal(enum ggml_log_level level, const char * format, ...);   // (ggml-impl.h)

void ggml_abort(const char * file, int line, const char * fmt, ...) {
    std::fflush(stdout);
    std::fprintf(stderr, "%s:%d: ", file, line);
    va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::fprintf(stderr, " (ggml-cuda in strata_mmq_ql)\n");
    std::fflush(stderr);
    std::abort();
}

void ggml_log_internal(enum ggml_log_level level, const char * format, ...) {
    (void) level;
    va_list args;
    va_start(args, format);
    std::vfprintf(stderr, format, args);
    va_end(args);
}

int64_t ggml_time_us(void) {
    return (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int64_t ggml_blck_size(enum ggml_type type) {
    const ::strata::quant::TypeInfo * ti = ::strata::quant::type_info((int) type);
    return ti != nullptr ? (int64_t) ti->blck : 0;
}

size_t ggml_type_size(enum ggml_type type) {
    const ::strata::quant::TypeInfo * ti = ::strata::quant::type_info((int) type);
    return ti != nullptr ? ti->bytes : 0;
}

const char * ggml_type_name(enum ggml_type type) {
    const ::strata::quant::TypeInfo * ti = ::strata::quant::type_info((int) type);
    return ti != nullptr ? ti->name : "NONE";
}

size_t ggml_nbytes(const struct ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] <= 0) {
            return 0;
        }
    }
    size_t nbytes;
    const size_t blck_size = ggml_blck_size(tensor->type);
    if (blck_size == 1) {
        nbytes = ggml_type_size(tensor->type);
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            nbytes += (tensor->ne[i] - 1)*tensor->nb[i];
        }
    } else {
        nbytes = tensor->ne[0]*tensor->nb[0]/blck_size;
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            nbytes += (tensor->ne[i] - 1)*tensor->nb[i];
        }
    }
    return nbytes;
}

}  // extern "C"
