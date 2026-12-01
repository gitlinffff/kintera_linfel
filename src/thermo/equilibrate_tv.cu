// torch
#include <ATen/Dispatch.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <c10/cuda/CUDAGuard.h>

// kintera
#include <kintera/loops.cuh>
#include <kintera/utils/user_funcs.hpp>

#include "equilibrate_tv.h"
#include "equilibrate_tv.hpp"

namespace kintera {

void call_equilibrate_tv_cuda(at::TensorIterator& iter, int ngas,
                              at::Tensor const& stoich, ThermoTables const& t,
                              double logsvp_eps, int max_iter) {
  at::cuda::CUDAGuard device_guard(iter.device());

  // device function pointers resolved when the table was built
  auto logsvp_ptrs = static_cast<user_func1*>(t.logsvp.data_ptr());

  AT_DISPATCH_FLOATING_TYPES(iter.dtype(), "call_equilibrate_tv_cuda", [&] {
    int nspecies = at::native::ensure_nonempty_size(stoich, 0);
    int nreaction = at::native::ensure_nonempty_size(stoich, 1);
    auto stoich_ptr = stoich.data_ptr<scalar_t>();
    auto svp_kind_ptr = t.svp_kind.data_ptr<int>();
    auto svp_params_ptr = t.svp_params.data_ptr<double>();
    float eps = logsvp_eps;

    size_t mem_size = equilibrate_tv_space<scalar_t>(nspecies, nreaction);
    native::gpu_mem_kernel<128, 3>(
        iter, mem_size,
        [=] GPU_LAMBDA(char* const data[3], unsigned int strides[3],
                       char* work) {
          auto diag = reinterpret_cast<scalar_t*>(data[0] + strides[0]);
          auto conc = reinterpret_cast<scalar_t*>(data[1] + strides[1]);
          auto temp = reinterpret_cast<scalar_t*>(data[2] + strides[2]);
          int max_iter_i = max_iter;
          equilibrate_tv(diag, conc, *temp, stoich_ptr, nspecies, nreaction,
                         ngas, logsvp_ptrs, svp_kind_ptr, svp_params_ptr, eps,
                         &max_iter_i, work);
        });
  });
}

}  // namespace kintera

namespace at::native {

REGISTER_CUDA_DISPATCH(call_equilibrate_tv, &kintera::call_equilibrate_tv_cuda);

}  // namespace at::native
