#pragma once

// torch
#include <torch/torch.h>

namespace kintera {

// Forward declaration
struct SpeciesThermoImpl;
struct ThermoOptionsImpl;

using SpeciesThermo = std::shared_ptr<SpeciesThermoImpl>;
using ThermoOptions = std::shared_ptr<ThermoOptionsImpl>;

torch::Tensor eval_cv_R(torch::Tensor temp, torch::Tensor conc,
                        SpeciesThermo const& op);

torch::Tensor eval_cp_R(torch::Tensor temp, torch::Tensor conc,
                        SpeciesThermo const& op);

torch::Tensor eval_czh(torch::Tensor temp, torch::Tensor conc,
                       SpeciesThermo const& op);

torch::Tensor eval_czh_ddC(torch::Tensor temp, torch::Tensor conc,
                           SpeciesThermo const& op);

torch::Tensor eval_intEng_R(torch::Tensor temp, torch::Tensor conc,
                            SpeciesThermo const& op);

torch::Tensor eval_enthalpy_R(torch::Tensor temp, torch::Tensor conc,
                              SpeciesThermo const& op);

//! Per-device+dtype cached CONTIGUOUS (2,3,9) H2/H/He NASA-9 coefficient block
//! (universal constants). Shared by the h2diss torch path and the fused scalar
//! kernels (thermo_y.cpp), which would otherwise rebuild it per solve.
torch::Tensor h2diss_coeffs_cached(torch::Tensor const& like);

//! True when the fused per-cell h2diss path may replace the torch chains: flag
//! on, h2diss on species 0 as the only gas, no clouds, czh() unregistered, CPU,
//! float64.  One predicate for the eval_* hooks and ThermoY's Newton kernels.
bool h2diss_fused_ok(SpeciesThermo const& op, torch::Tensor const& temp,
                     torch::Tensor const& conc);
//! The same preconditions on a CUDA fp64 card: the fused path runs as one
//! kernel launch per call (h2diss_fused.cu) instead of the torch chains.
bool h2diss_fused_cuda_ok(SpeciesThermo const& op, torch::Tensor const& temp,
                          torch::Tensor const& conc);
//! h2diss_scalar::e0_ref from the host coefficient block (as the CPU path).
double h2diss_e0_host(double nH, double nHe);
//! CUDA: (..., 5) = [e_R, cv_R, cp_R, cz, cz_ddC] per cell, one launch.
torch::Tensor h2diss_pack_cuda(torch::Tensor const& temp,
                               torch::Tensor const& conc,
                               SpeciesThermo const& op);

torch::Tensor eval_entropy_R(torch::Tensor temp, torch::Tensor pres,
                             torch::Tensor conc, torch::Tensor stoich,
                             ThermoOptions const& op);

//! Pressure change of a constant-cv ideal mixture without subtracting totals.
//! thermal0 excludes species energy offsets; gas0 = sum(rho_i R_i) over
//! gas species, cv0 = sum(rho_i cv_i) over all species. Deltas include changes
//! in composition and thermal energy. Inputs broadcast; dtype/device follow
//! ordinary tensor arithmetic. The caller ensures cv0 and cv0 + dcv > 0.
//! This does not implement temperature-dependent heat capacities or nonideal
//! gas corrections; those require their own thermodynamic inversion.
inline torch::Tensor eval_const_cv_pressure_delta(torch::Tensor const& thermal0,
                                                  torch::Tensor const& gas0,
                                                  torch::Tensor const& cv0,
                                                  torch::Tensor const& dthermal,
                                                  torch::Tensor const& dgas,
                                                  torch::Tensor const& dcv) {
  auto p0 = thermal0 * gas0 / cv0;
  return (dthermal * (gas0 + dgas) + thermal0 * dgas - p0 * dcv) / (cv0 + dcv);
}

}  // namespace kintera
