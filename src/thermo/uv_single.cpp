// torch
#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include <ATen/native/ReduceOpsUtils.h>

// kintera
#include "uv_single.h"
#include "uv_single.hpp"

namespace kintera {

void call_uv_single_cpu(at::TensorIterator& iter, int64_t ystride, bool cold,
                        int ngas, at::Tensor const& inv_mu,
                        at::Tensor const& stoich,
                        at::Tensor const& intEng_offset,
                        at::Tensor const& cv_const, ThermoTables const& t,
                        double logsvp_eps, int max_iter,
                        at::Tensor const& failures) {
  int grain_size = iter.numel() / at::get_num_threads();
  auto logsvp_ptrs = static_cast<user_func1*>(t.logsvp.data_ptr());
  auto logsvp_ddT_ptrs = static_cast<user_func1*>(t.logsvp_ddT.data_ptr());
  auto intEng_extra_ptrs = static_cast<user_func2*>(t.intEng_extra.data_ptr());
  auto intEng_extra_ddT_ptrs =
      static_cast<user_func2*>(t.intEng_extra_ddT.data_ptr());
  auto fail = failures.data_ptr<int64_t>();

  AT_DISPATCH_FLOATING_TYPES(iter.dtype(), "call_uv_single_cpu", [&] {
    int nspecies = at::native::ensure_nonempty_size(stoich, 0);
    auto stoich_ptr = stoich.data_ptr<scalar_t>();
    auto inv_mu_ptr = inv_mu.data_ptr<scalar_t>();
    auto intEng_offset_ptr = intEng_offset.data_ptr<scalar_t>();
    auto cv_const_ptr = cv_const.data_ptr<scalar_t>();
    auto lin = t.nasa9_lin.data_ptr<scalar_t>();
    auto n9 = t.nasa9_row.data_ptr<double>();
    auto svp_kind_ptr = t.svp_kind.data_ptr<int>();
    auto svp_params_ptr = t.svp_params.data_ptr<double>();

    iter.for_each(
        [&](char** data, const int64_t* strides, int64_t n) {
          int64_t failed = 0, guesses = 0;
          for (int i = 0; i < n; i++) {
            auto gain = reinterpret_cast<scalar_t*>(data[0] + i * strides[0]);
            auto diag = reinterpret_cast<scalar_t*>(data[1] + i * strides[1]);
            auto y = reinterpret_cast<scalar_t*>(data[2] + i * strides[2]);
            auto work = data[3] + i * strides[3];
            auto rho = reinterpret_cast<scalar_t*>(data[4] + i * strides[4]);
            auto intEng = reinterpret_cast<scalar_t*>(data[5] + i * strides[5]);
            auto reaction_set =
                reinterpret_cast<int*>(data[6] + i * strides[6]);
            auto nactive = reinterpret_cast<int*>(data[7] + i * strides[7]);
            int guess_failed = 0;
            failed += uv_single_cell<scalar_t, PoolBackend::HostBump>(
                gain, diag, y, ystride, *rho, *intEng, reaction_set, nactive,
                cold, inv_mu_ptr, stoich_ptr, nspecies, ngas, intEng_offset_ptr,
                cv_const_ptr, lin, n9, logsvp_ptrs, logsvp_ddT_ptrs,
                svp_kind_ptr, svp_params_ptr, intEng_extra_ptrs,
                intEng_extra_ddT_ptrs, logsvp_eps, max_iter, work,
                &guess_failed);
            guesses += guess_failed;
          }
          if (failed) __atomic_fetch_add(fail, failed, __ATOMIC_RELAXED);
          if (guesses) __atomic_fetch_add(fail + 1, guesses, __ATOMIC_RELAXED);
        },
        grain_size);
  });
}

}  // namespace kintera

namespace at::native {

DEFINE_DISPATCH(call_uv_single);
REGISTER_ALL_CPU_DISPATCH(call_uv_single, &kintera::call_uv_single_cpu);

}  // namespace at::native
