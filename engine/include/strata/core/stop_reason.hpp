// include/strata/core/stop_reason.hpp - QuantLab (11/27, engine 2, P5 of m1127-radeon-pin): one line, just before the engine
// stops itself on purpose (the watchdog, a copy that cannot be issued), for the launcher to show the reason in
// strata-auto.log and on the screen.  Until now a Windows user saw only the process's code (0xC0000409: std::abort).
//
// The line (stderr, flushed at once, always the last engine line before the stop):
//     strata stop: <code> | <detail>
//   <code>   one fixed word the launcher maps to its own message (the screen's text is the launcher's, not the engine's):
//              no-progress       the watchdog: no step finished for the limit during a request (issue #29)
//              vram-full-stall   the same, with the card's VRAM full (the WDDM stall, STRATA_QL_STALL_FULL_S)
//              gpu-copy-failed   a host-to-device copy of the PCIe share / a prefetch could not be issued
//              pack-unsupported  the pack's format is one this engine does not read (at start; the detail names it)
//   <detail> the engine's English detail on one line (no '|' in it), for the log and a bug report.
// The words are a contract with the launcher (sync_launch.py): add new ones, never rename one.
#pragma once

#include <cstdio>
#include <string>

namespace strata::core {

inline void stop_reason(const char* code, const std::string& detail) {
    std::string d = detail;
    for (char& c : d)
        if (c == '\n' || c == '\r' || c == '|') c = ' ';
    std::fprintf(stderr, "strata stop: %s | %s\n", code, d.c_str());
    std::fflush(stderr);
}

}  // namespace strata::core
