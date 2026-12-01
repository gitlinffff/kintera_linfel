#pragma once

// torch
#include <ATen/TensorIterator.h>
#include <ATen/native/DispatchStub.h>
#include <torch/torch.h>

// kintera
#include <kintera/utils/user_funcs.hpp>

#include "thermo.hpp"

namespace kintera {

//! TV equilibrium of gas-only reactions, in place on conc (..., nspecies)
//! [mol/m^3] at temp (...) [K], with the stoichiometry stoich [nspecies x
//! nreaction] (on conc's device and dtype) and lnK from op's reaction
//! rate-constants. One kernel per call; no host read. Returns the per-cell
//! diag (...): iterations, or -(100 status + iterations) where the cell failed
//! and conc was left untouched (see equilibrate_tv.h).
torch::Tensor equilibrate_tv(torch::Tensor temp, torch::Tensor conc,
                             torch::Tensor stoich, ThermoOptions const& op,
                             double logsvp_eps = 1.e-14, int max_iter = 100);

}  // namespace kintera

namespace at::native {

using equilibrate_tv_fn = void (*)(at::TensorIterator& iter, int ngas,
                                   at::Tensor const& stoich,
                                   kintera::ThermoTables const& tables,
                                   double logsvp_eps, int max_iter);

DECLARE_DISPATCH(equilibrate_tv_fn, call_equilibrate_tv);

}  // namespace at::native
