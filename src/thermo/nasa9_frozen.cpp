// torch
#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>

// kintera
#include "nasa9_frozen.hpp"

namespace kintera {

void call_nasa9_frozen_cpu(Nasa9FrozenArgs const& a) {
  int64_t n = a.out.numel();
  int nsp = a.ivol.size(-1);
  auto rows = a.rows.data_ptr<double>();
  auto fz = a.fz.data_ptr<double>();
  AT_DISPATCH_FLOATING_TYPES(a.out.scalar_type(), "nasa9_frozen_cpu", [&] {
    auto out = a.out.data_ptr<scalar_t>();
    auto ivol = a.ivol.data_ptr<scalar_t>();
    auto temp = a.temp.data_ptr<scalar_t>();
    auto pres = a.pres.defined() ? a.pres.data_ptr<scalar_t>() : temp;
    auto inv_mu = a.inv_mu.data_ptr<scalar_t>();
    at::parallel_for(0, n, /*grain_size=*/512, [&](int64_t lo, int64_t hi) {
      for (int64_t i = lo; i < hi; ++i)
        out[i] = nasa9_frozen_cell(a.kind, ivol + i * nsp, temp[i], pres[i],
                                   nsp, inv_mu, rows, fz);
    });
  });
}

}  // namespace kintera

namespace at::native {

DEFINE_DISPATCH(call_nasa9_frozen);
REGISTER_ALL_CPU_DISPATCH(call_nasa9_frozen, &kintera::call_nasa9_frozen_cpu);

}  // namespace at::native
