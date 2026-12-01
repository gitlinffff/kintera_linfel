#pragma once

// C/C++
#include <cstdint>

// base
#include <configure.h>

// kintera
#include <kintera/utils/user_funcs.hpp>

#include "equilibrate_uv.h"
#include "nasa9_table.h"

namespace kintera {

//! species of one gas-only reaction that ThermoY.forward solves per cell
constexpr int kUVSingleMaxSpecies = 16;

//! per-cell workspace of uv_single_cell (PoolBackend::HostBump): the KKT
//! fallback's (equilibrate_uv_space, one reaction)
template <typename T>
size_t uv_single_work_bytes(int nspecies) {
  return pool_workspace_bytes(equilibrate_uv_space<T>(nspecies, 1));
}

/*!
 * \brief ThermoY.forward of one cell, for one gas-only reaction on the NASA-9
 * table (use-nasa9-cp, no other u terms)
 *
 * The whole forward per cell, as the torch route composes it: DY->V of the
 * cell (ivol_0 = rho (1 - sum y), ivol_k = rho y_k, conc = ivol inv_mu), the
 * frozen VU->T start (nasa9_intEng_to_temp, VU->T's own Newton), then
 * equilibrate_uv with code 3 (equilibrate_uv_single, KKT when it fails), and
 * V->Y back into y (y_k = ivol_k / sum ivol). `cold` resets the cell's active
 * set first, as forward's cold start does.
 *
 * \param[in,out] y         mass fractions of species 1.., stride ystride
 * \param[in] work          the cell's uv_single_work_bytes (HostBump pool)
 * \param[out] guess_failed the frozen start did not converge (VU->T's status)
 * \return 1 when the cell failed (diag < 0), else 0
 */
template <typename T, PoolBackend Backend = PoolBackend::Shared>
DISPATCH_MACRO int uv_single_cell(
    T* gain, T* diag, T* y, int64_t ystride, T rho, T intEng, int* reaction_set,
    int* nactive, bool cold, T const* inv_mu, T const* stoich, int nspecies,
    int ngas, T const* intEng_offset, T const* cv_const, T const* lin,
    double const* nasa9, user_func1 const* logsvp_func,
    user_func1 const* logsvp_func_ddT, int const* svp_kind,
    double const* svp_params, user_func2 const* intEng_R_extra,
    user_func2 const* cv_R_extra, float logsvp_eps, int max_iter, char* work,
    int* guess_failed) {
  T conc[kUVSingleMaxSpecies];
  T ysum = 0.;
  for (int k = 1; k < nspecies; ++k) ysum += y[(k - 1) * ystride];
  conc[0] = rho * (1. - ysum) * inv_mu[0];
  for (int k = 1; k < nspecies; ++k)
    conc[k] = rho * y[(k - 1) * ystride] * inv_mu[k];

  T temp = 0.;
  *guess_failed = nasa9_intEng_to_temp(&temp, conc, intEng, nspecies, lin,
                                       nasa9, max_iter) < 0;

  if (cold) {
    reaction_set[0] = 0;
    *nactive = 0;
  }
  int max_iter_i = max_iter;
  equilibrate_uv<T, Backend>(gain, diag, &temp, conc, intEng, stoich, nspecies,
                             1, ngas, intEng_offset, cv_const, logsvp_func,
                             logsvp_func_ddT, svp_kind, svp_params,
                             intEng_R_extra, cv_R_extra, logsvp_eps,
                             &max_iter_i, reaction_set, nactive,
                             /*uv_solver=*/3, work, nasa9);

  T total = 0.;
  for (int k = 0; k < nspecies; ++k) total += conc[k] / inv_mu[k];
  for (int k = 1; k < nspecies; ++k)
    y[(k - 1) * ystride] = conc[k] / inv_mu[k] / total;
  return diag[0] < 0. ? 1 : 0;
}

}  // namespace kintera
