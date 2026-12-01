// torch
#include <ATen/Dispatch.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <c10/cuda/CUDAGuard.h>

// kintera
#include <kintera/loops.cuh>
#include <kintera/utils/user_funcs.hpp>

#include "uv_single.h"
#include "uv_single.hpp"

namespace kintera {

//! the kernel's arguments, captured as one value
template <typename T>
struct UVSingleArgs {
  int64_t ystride;
  bool cold;
  int nspecies, ngas, max_iter;
  float eps;
  T const *inv_mu, *stoich, *intEng_offset, *cv_const, *lin;
  double const *n9, *svp_params;
  user_func1 const *logsvp, *logsvp_ddT;
  user_func2 const *intEng_extra, *cv_extra;
  int const* svp_kind;
  unsigned long long* fail;
};

void call_uv_single_cuda(at::TensorIterator& iter, int64_t ystride, bool cold,
                         int ngas, at::Tensor const& inv_mu,
                         at::Tensor const& stoich,
                         at::Tensor const& intEng_offset,
                         at::Tensor const& cv_const, ThermoTables const& t,
                         double logsvp_eps, int max_iter,
                         at::Tensor const& failures) {
  at::cuda::CUDAGuard device_guard(iter.device());

  // device function pointers resolved when the table was built
  auto logsvp_ptrs = static_cast<user_func1*>(t.logsvp.data_ptr());
  auto logsvp_ddT_ptrs = static_cast<user_func1*>(t.logsvp_ddT.data_ptr());
  auto intEng_extra_ptrs = static_cast<user_func2*>(t.intEng_extra.data_ptr());
  auto intEng_extra_ddT_ptrs =
      static_cast<user_func2*>(t.intEng_extra_ddT.data_ptr());
  auto fail = reinterpret_cast<unsigned long long*>(
      failures.data_ptr<int64_t>());

  AT_DISPATCH_FLOATING_TYPES(iter.dtype(), "call_uv_single_cuda", [&] {
    int nspecies = at::native::ensure_nonempty_size(stoich, 0);
    auto stoich_ptr = stoich.data_ptr<scalar_t>();
    auto inv_mu_ptr = inv_mu.data_ptr<scalar_t>();
    auto intEng_offset_ptr = intEng_offset.data_ptr<scalar_t>();
    auto cv_const_ptr = cv_const.data_ptr<scalar_t>();
    auto lin = t.nasa9_lin.data_ptr<scalar_t>();
    auto n9 = t.nasa9_row.data_ptr<double>();
    auto svp_kind_ptr = t.svp_kind.data_ptr<int>();
    auto svp_params_ptr = t.svp_params.data_ptr<double>();
    UVSingleArgs<scalar_t> a{ystride,         cold,        nspecies,          ngas,
        max_iter,        (float)logsvp_eps, inv_mu_ptr,   stoich_ptr,
        intEng_offset_ptr, cv_const_ptr, lin,             n9,
        svp_params_ptr,  logsvp_ptrs, logsvp_ddT_ptrs,   intEng_extra_ptrs,
        intEng_extra_ddT_ptrs, svp_kind_ptr, fail};

    // one thread per cell (no shared memory); the KKT fallback's workspace is
    // the cell's row of the work operand
    native::gpu_kernel<8>(
        iter, [=] GPU_LAMBDA(char* const data[8], unsigned int strides[8]) {
          auto gain = reinterpret_cast<scalar_t*>(data[0] + strides[0]);
          auto diag = reinterpret_cast<scalar_t*>(data[1] + strides[1]);
          auto y = reinterpret_cast<scalar_t*>(data[2] + strides[2]);
          auto work = data[3] + strides[3];
          auto rho = reinterpret_cast<scalar_t*>(data[4] + strides[4]);
          auto intEng = reinterpret_cast<scalar_t*>(data[5] + strides[5]);
          auto reaction_set = reinterpret_cast<int*>(data[6] + strides[6]);
          auto nactive = reinterpret_cast<int*>(data[7] + strides[7]);
          int guess_failed = 0;
          int failed = uv_single_cell<scalar_t, PoolBackend::HostBump>(
              gain, diag, y, a.ystride, *rho, *intEng, reaction_set, nactive,
              a.cold, a.inv_mu, a.stoich, a.nspecies, a.ngas, a.intEng_offset,
              a.cv_const, a.lin, a.n9, a.logsvp, a.logsvp_ddT, a.svp_kind,
              a.svp_params, a.intEng_extra, a.cv_extra, a.eps, a.max_iter,
              work, &guess_failed);
#ifdef __CUDA_ARCH__
          if (failed) atomicAdd(a.fail, 1ULL);
          if (guess_failed) atomicAdd(a.fail + 1, 1ULL);
#endif
        });
  });
}

}  // namespace kintera

namespace at::native {

REGISTER_CUDA_DISPATCH(call_uv_single, &kintera::call_uv_single_cuda);

}  // namespace at::native
