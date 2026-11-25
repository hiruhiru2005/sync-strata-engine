// metal/src/engine/stubs_cvec2.cpp - QuantLab (11/25): the kernel-library entry points of STRATA_QL_CVEC2 (the second
// controlvector projection, include/strata/kernels/cvec.hpp), which Metal does not implement yet.  Same job and shape as
// stubs.cpp (each stops the engine with its name, metal/src/engine/missing.cpp).  Written by hand from the header because
// tools/gen_stubs.py needs a macOS link report; not built here (no Mac at hand).  cvec2_loaded / cvec2_one_sided / cvec2_fused
// answer "none" instead of stopping the engine: nothing is uploaded on Metal, so the second direction is simply absent.

#include "strata/kernels/cvec.hpp"

#include <string>
#include <vector>

namespace strata::metal_engine { void missing(const char* name); }

namespace strata::kernels { bool cvec2_upload(const std::vector<float> & p0, const std::vector<float> & p1, const std::vector<float> & p2, std::string & p3) { strata::metal_engine::missing("strata::kernels::cvec2_upload"); return {}; } }
namespace strata::kernels { bool cvec2_loaded() { return false; } }
namespace strata::kernels { bool cvec2_one_sided() { return false; } }
namespace strata::kernels { bool cvec2_fused() { return false; } }
