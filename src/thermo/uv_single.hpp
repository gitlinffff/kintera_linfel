#pragma once

// torch
#include <ATen/TensorIterator.h>
#include <ATen/native/DispatchStub.h>

// kintera
#include <kintera/utils/user_funcs.hpp>

namespace at::native {

//! ThermoY.forward per cell for one gas-only reaction (uv_single.h):
//! iter {gain, diag, y (squashed, species stride ystride), work (squashed,
//! uv_single_work_bytes per cell: the KKT fallback's pool), rho, intEng,
//! reaction_set (squashed), nactive}; failures (int64 [3]) gets +1 in row 0
//! per failed cell and in row 1 per cell whose frozen start failed, on the
//! device, with no host read
using uv_single_fn = void (*)(at::TensorIterator& iter, int64_t ystride,
                              bool cold, int ngas, at::Tensor const& inv_mu,
                              at::Tensor const& stoich,
                              at::Tensor const& intEng_offset,
                              at::Tensor const& cv_const,
                              kintera::ThermoTables const& tables,
                              double logsvp_eps, int max_iter,
                              at::Tensor const& failures);

DECLARE_DISPATCH(uv_single_fn, call_uv_single);

}  // namespace at::native
