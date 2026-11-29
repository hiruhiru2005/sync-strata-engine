// include/strata/core/lib_open.hpp - QuantLab (11/27, R5): the few lines every library next to the engine is opened with (the
// engine's own folder, open, a symbol), header-only so each loader stays one file.  strata_kq / strata_kvc / the per-type MMQ
// libraries keep their own copies of the same lines.
#pragma once

#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace strata::core::lib_open {

/// the folder of the running executable, ending in a separator ("" when unknown)
inline std::string own_folder() {
#if defined(_WIN32)
    char p[MAX_PATH] = {};
    const DWORD n = GetModuleFileNameA(nullptr, p, MAX_PATH);
    std::string s(p, n);
    const size_t k = s.find_last_of("\\/");
#else
    char p[4096] = {};
    const ssize_t n = readlink("/proc/self/exe", p, sizeof(p) - 1);
    std::string s(p, n > 0 ? (size_t) n : 0);
    const size_t k = s.find_last_of('/');
#endif
    return k == std::string::npos ? std::string() : s.substr(0, k + 1);
}

/// the library `name` beside the executable, or null
inline void* open(const std::string& path) {
#if defined(_WIN32)
    return (void*) LoadLibraryA(path.c_str());
#else
    return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

inline void* sym(void* h, const char* name) {
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress((HMODULE) h, name));
#else
    return dlsym(h, name);
#endif
}

}  // namespace strata::core::lib_open
