// torch
#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include <ATen/native/ReduceOpsUtils.h>

// kintera
#include "equilibrate_tv.h"
#include "equilibrate_tv.hpp"

namespace kintera {

void call_equilibrate_tv_cpu(at::TensorIterator& iter, int ngas,
                             at::Tensor const& stoich, ThermoTables const& t,
                             double logsvp_eps, int max_iter) {
  int grain_size = iter.numel() / at::get_num_threads();
  auto logsvp_ptrs = static_cast<user_func1*>(t.logsvp.data_ptr());

  AT_DISPATCH_FLOATING_TYPES(iter.dtype(), "call_equilibrate_tv_cpu", [&] {
    int nspecies = at::native::ensure_nonempty_size(stoich, 0);
    int nreaction = at::native::ensure_nonempty_size(stoich, 1);
    auto stoich_ptr = stoich.data_ptr<scalar_t>();
    auto svp_kind_ptr = t.svp_kind.data_ptr<int>();
    auto svp_params_ptr = t.svp_params.data_ptr<double>();

    iter.for_each(
        [&](char** data, const int64_t* strides, int64_t n) {
          for (int i = 0; i < n; i++) {
            auto diag = reinterpret_cast<scalar_t*>(data[0] + i * strides[0]);
            auto conc = reinterpret_cast<scalar_t*>(data[1] + i * strides[1]);
            auto temp = reinterpret_cast<scalar_t*>(data[2] + i * strides[2]);
            int max_iter_i = max_iter;
            equilibrate_tv(diag, conc, *temp, stoich_ptr, nspecies, nreaction,
                           ngas, logsvp_ptrs, svp_kind_ptr, svp_params_ptr,
                           logsvp_eps, &max_iter_i);
          }
        },
        grain_size);
  });
}

torch::Tensor equilibrate_tv(torch::Tensor temp, torch::Tensor conc,
                             torch::Tensor stoich, ThermoOptions const& op,
                             double logsvp_eps, int max_iter) {
  TORCH_CHECK(op, "equilibrate_tv: null ThermoOptions");
  TORCH_CHECK(conc.dim() >= 1, "equilibrate_tv: conc must have a species axis");
  TORCH_CHECK(stoich.dim() == 2, "equilibrate_tv: stoich must be 2-D");
  int nspecies = conc.size(-1);
  TORCH_CHECK(stoich.size(0) == nspecies, "equilibrate_tv: stoich has ",
              stoich.size(0), " species rows, conc has ", nspecies);
  TORCH_CHECK(
      stoich.size(1) == (int)op->reactions().size() && stoich.size(1) > 0,
      "equilibrate_tv: stoich columns must match op's reactions");
  auto shape = conc.sizes().vec();
  shape.pop_back();
  TORCH_CHECK(temp.sizes().vec() == shape,
              "equilibrate_tv: temp must have conc's shape without the "
              "species axis");
  TORCH_CHECK(
      temp.device() == conc.device() && stoich.device() == conc.device(),
      "equilibrate_tv: temp, conc and stoich must be on one device");
  TORCH_CHECK(temp.scalar_type() == conc.scalar_type() &&
                  stoich.scalar_type() == conc.scalar_type(),
              "equilibrate_tv: temp, conc and stoich must have one dtype");

  int ngas = op->vapor_ids().size();
  // only a card with condensed species can have a reaction that is not
  // gas-only; checked on the host from the options (no device read)
  if (!op->cloud_ids().empty()) {
    auto s = thermo_stoich(op);
    for (int i = ngas; i < s.size(0); ++i)
      for (int j = 0; j < s.size(1); ++j)
        TORCH_CHECK(s[i][j].item<double>() == 0., "equilibrate_tv: reaction ",
                    j,
                    " involves a condensed species; TV equilibrium is for "
                    "gas-only reactions");
  }

  auto diag = torch::empty_like(temp).unsqueeze(-1);
  auto iter = at::TensorIteratorConfig()
                  .resize_outputs(false)
                  .check_all_same_dtype(false)
                  .declare_static_shape(conc.sizes(),
                                        /*squash_dims=*/{conc.dim() - 1})
                  .add_output(diag)
                  .add_output(conc)
                  .add_owned_input(temp.unsqueeze(-1))
                  .build();

  at::native::call_equilibrate_tv(conc.device().type(), iter, ngas,
                                  stoich.contiguous(), *tables_for(op, conc),
                                  logsvp_eps, max_iter);
  return diag.squeeze(-1);
}

}  // namespace kintera

namespace at::native {

DEFINE_DISPATCH(call_equilibrate_tv);
REGISTER_ALL_CPU_DISPATCH(call_equilibrate_tv,
                          &kintera::call_equilibrate_tv_cpu);

}  // namespace at::native
