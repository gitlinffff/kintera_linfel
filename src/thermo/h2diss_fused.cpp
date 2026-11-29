// kintera
#include "h2diss_fused.hpp"

#include <c10/util/Exception.h>

namespace kintera {

// The fused H2 <=> 2H path on the CPU is the at::parallel_for code in
// thermo_y.cpp and eval_uhs.cpp; this stub exists on CUDA only.
void call_h2diss_fused_cpu(H2dissFusedArgs const&) {
  TORCH_CHECK(false, "call_h2diss_fused: CUDA only");
}

}  // namespace kintera

namespace at::native {

DEFINE_DISPATCH(call_h2diss_fused);
REGISTER_ALL_CPU_DISPATCH(call_h2diss_fused, &kintera::call_h2diss_fused_cpu);

}  // namespace at::native
