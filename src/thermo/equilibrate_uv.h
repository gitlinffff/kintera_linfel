#pragma once

// C/C++
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

// base
#include <configure.h>

// kintera
#include <kintera/constants.h>
#include <kintera/math/core.h>
#include <kintera/math/leastsq_kkt.h>

#include <kintera/utils/user_funcs.hpp>

#include "equilibrate_tv.h"
#include "nasa9_table.h"
#include "svp_eval.h"

namespace kintera {

//! The vapour (the reactant, coefficient < 0) and the cloud (the product,
//! coefficient > 0) of reaction `reaction_index` in the (nspecies x nreaction)
//! stoichiometry matrix, with their coefficients; -1 when a side is absent.
template <typename T>
DISPATCH_MACRO void reaction_pair(T const* stoich, int nspecies, int nreaction,
                                  int reaction_index, int& vapor_index,
                                  int& cloud_index, T& reactant_coefficient,
                                  T& product_coefficient) {
  vapor_index = -1;
  cloud_index = -1;
  reactant_coefficient = 0.;
  product_coefficient = 0.;
  for (int species_index = 0; species_index < nspecies; ++species_index) {
    T coefficient = stoich[species_index * nreaction + reaction_index];
    if (coefficient < 0.) {
      vapor_index = species_index;
      reactant_coefficient = -coefficient;
    } else if (coefficient > 0.) {
      cloud_index = species_index;
      product_coefficient = coefficient;
    }
  }
}

template <typename T>
DISPATCH_MACRO bool is_depleted_cloud(T amount, T reference) {
  return reference > 0. && amount >= 0. &&
         amount <= 8. * std::numeric_limits<T>::epsilon() * reference;
}

// use-nasa9-cp: the buffer of nasa9_table.h (rows, then the 1 K Hermite
// table). Adds R (h/R - T) to u and R (cp/R - 1) to cv of species i;
// intEng_offset holds the constant.
template <typename T>
DISPATCH_MACRO void add_nasa9(double const* nasa9, int nspecies, int i, T t,
                              T* u, T* cv) {
  double g, dg;
  if (nasa9 == nullptr || !nasa9_eval(nasa9, nspecies, i, t, &g, &dg)) return;
  *u += constants::Rgas * g;
  *cv += constants::Rgas * dg;
}

// add_nasa9 on the NASA-9 polynomial itself instead of the 1 K Hermite table:
// the u of VT->U (eval_uhs.cpp) to round-off. lt = log(t) and rt = 1/t,
// shared by the species. Outside [kN9TabLo, kN9TabHi] cp is held at the nearer
// end, as nasa9_eval and VT->U do.
template <typename T>
DISPATCH_MACRO void add_nasa9_poly(double const* nasa9, int i, T t, T lt, T rt,
                                   T* u, T* cv) {
  if (nasa9 == nullptr) return;
  double const* row = nasa9 + kN9Row * i;
  if (row[18] <= 0.) return;
  double g, dg;
  if (t >= kN9TabLo && t <= kN9TabHi) {
    double const* a = t < row[18] ? row : row + 9;
    g = -a[0] * rt + a[1] * lt + a[7] - t +
        t * (a[2] +
             t * (a[3] * 0.5 +
                  t * (a[4] * (1. / 3) + t * (a[5] * 0.25 + t * a[6] * 0.2))));
    dg = (a[0] * rt + a[1]) * rt + a[2] - 1 +
         t * (a[3] + t * (a[4] + t * (a[5] + t * a[6])));
  } else {
    double tc = t < kN9TabLo ? kN9TabLo : kN9TabHi;
    nasa9_poly(row, tc, &g, &dg);
    g += dg * (t - tc);
  }
  *u += constants::Rgas * g;
  *cv += constants::Rgas * dg;
}

template <typename T>
DISPATCH_MACRO bool partition_uv_state(
    T temperature, T* conc, T const* baseline, T const* totals, T* molar_energy,
    T const* stoich, int nspecies, int nreaction, T const* intEng_offset,
    T const* cv_const, user_func1 const* logsvp_func,
    user_func1 const* logsvp_func_ddT, int const* svp_kind,
    double const* svp_params, user_func2 const* intEng_R_extra,
    user_func2 const* cv_R_extra, T* energy, T* derivative,
    double const* nasa9) {
  memcpy(conc, baseline, nspecies * sizeof(T));
  for (int reaction_index = 0; reaction_index < nreaction; ++reaction_index) {
    int vapor_index, cloud_index;
    T reactant_coefficient, product_coefficient;
    reaction_pair(stoich, nspecies, nreaction, reaction_index, vapor_index,
                  cloud_index, reactant_coefficient, product_coefficient);
    T total = totals[reaction_index];
    if (total == 0.) {
      conc[vapor_index] = 0.;
      conc[cloud_index] = 0.;
      continue;
    }
    T log_saturation = eval_logsvp(svp_kind[reaction_index],
                                   svp_params + reaction_index * KSVP_NPARAM,
                                   logsvp_func[reaction_index], temperature) /
                           reactant_coefficient -
                       log(constants::Rgas * temperature);
    if (!std::isfinite(log_saturation)) return false;
    T vapor = log_saturation >= log(total) ? total : exp(log_saturation);
    if (vapor > total) vapor = total;
    conc[vapor_index] = vapor;
    conc[cloud_index] =
        (total - vapor) * product_coefficient / reactant_coefficient;
  }

  *energy = 0.;
  *derivative = 0.;
  for (int species_index = 0; species_index < nspecies; ++species_index) {
    molar_energy[species_index] =
        intEng_offset[species_index] + cv_const[species_index] * temperature;
    T molar_cv = cv_const[species_index];
    if (intEng_R_extra[species_index]) {
      molar_energy[species_index] +=
          intEng_R_extra[species_index](temperature, conc[species_index]) *
          constants::Rgas;
    }
    if (cv_R_extra[species_index]) {
      molar_cv += cv_R_extra[species_index](temperature, conc[species_index]) *
                  constants::Rgas;
    }
    add_nasa9(nasa9, nspecies, species_index, temperature,
              &molar_energy[species_index], &molar_cv);
    *energy += molar_energy[species_index] * conc[species_index];
    *derivative += molar_cv * conc[species_index];
  }

  for (int reaction_index = 0; reaction_index < nreaction; ++reaction_index) {
    int vapor_index, cloud_index;
    T reactant_coefficient, product_coefficient;
    reaction_pair(stoich, nspecies, nreaction, reaction_index, vapor_index,
                  cloud_index, reactant_coefficient, product_coefficient);
    if (conc[vapor_index] >= totals[reaction_index]) continue;
    T vapor_derivative =
        conc[vapor_index] *
        (eval_logsvp_ddT(svp_kind[reaction_index],
                         svp_params + reaction_index * KSVP_NPARAM,
                         logsvp_func_ddT[reaction_index], temperature) /
             reactant_coefficient -
         1. / temperature);
    *derivative += vapor_derivative *
                   (molar_energy[vapor_index] - product_coefficient /
                                                    reactant_coefficient *
                                                    molar_energy[cloud_index]);
  }
  return std::isfinite(*energy) && std::isfinite(*derivative);
}

template <typename T, PoolBackend Backend = PoolBackend::Shared>
DISPATCH_MACRO int equilibrate_uv_partition(
    T* gain, T* diag, T* temp, T* conc, T h0, T const* stoich, int nspecies,
    int nreaction, T const* intEng_offset, T const* cv_const,
    user_func1 const* logsvp_func, user_func1 const* logsvp_func_ddT,
    int const* svp_kind, double const* svp_params,
    user_func2 const* intEng_R_extra, user_func2 const* cv_R_extra,
    int* max_iter, int* nactive, char* work, double const* nasa9) {
  size_t mark = pool_mark<Backend>(work);
  T* baseline = (T*)pmalloc<Backend>(work, nspecies * sizeof(T));
  T* molar_energy = (T*)pmalloc<Backend>(work, nspecies * sizeof(T));
  T* totals = (T*)pmalloc<Backend>(work, nreaction * sizeof(T));
  memcpy(baseline, conc, nspecies * sizeof(T));
  T original_temperature = *temp;
  bool valid = true;

  for (int reaction_index = 0; reaction_index < nreaction; ++reaction_index) {
    int vapor_index, cloud_index;
    T reactant_coefficient, product_coefficient;
    reaction_pair(stoich, nspecies, nreaction, reaction_index, vapor_index,
                  cloud_index, reactant_coefficient, product_coefficient);
    totals[reaction_index] = baseline[vapor_index] + reactant_coefficient /
                                                         product_coefficient *
                                                         baseline[cloud_index];
    if (!std::isfinite(totals[reaction_index]) || totals[reaction_index] < 0.)
      valid = false;
  }

  T energy = 0.;
  T derivative = 0.;
  T residual = 0.;
  T energy_scale = fabs(h0) > 1. ? fabs(h0) : 1.;
  T tolerance = 64. * std::numeric_limits<T>::epsilon() * energy_scale;
  int iterations = 1;
  if (valid) {
    valid = partition_uv_state(*temp, conc, baseline, totals, molar_energy,
                               stoich, nspecies, nreaction, intEng_offset,
                               cv_const, logsvp_func, logsvp_func_ddT, svp_kind,
                               svp_params, intEng_R_extra, cv_R_extra, &energy,
                               &derivative, nasa9);
    residual = energy - h0;
    T terms = 0.;  // U ~ 0 near Tref: scale by the terms summed into it
    for (int i = 0; i < nspecies; ++i)
      terms +=
          (fabs(intEng_offset[i]) + fabs(molar_energy[i] - intEng_offset[i])) *
          conc[i];
    tolerance =
        64. * std::numeric_limits<T>::epsilon() * fmax(energy_scale, terms);
  }

  if (valid && fabs(residual) > tolerance) {
    T lower = *temp;
    T upper = *temp;
    T bracket_energy = energy;
    T bracket_derivative = derivative;
    bool bracketed = false;
    for (int bracket_step = 0; bracket_step < 64; ++bracket_step) {
      T candidate = residual > 0. ? lower * 0.5 : upper * 2.;
      if (!(candidate > 0.) || !std::isfinite(candidate)) break;
      if (!partition_uv_state(candidate, conc, baseline, totals, molar_energy,
                              stoich, nspecies, nreaction, intEng_offset,
                              cv_const, logsvp_func, logsvp_func_ddT, svp_kind,
                              svp_params, intEng_R_extra, cv_R_extra,
                              &bracket_energy, &bracket_derivative, nasa9))
        break;
      if (residual > 0.) {
        lower = candidate;
        bracketed = bracket_energy <= h0;
      } else {
        upper = candidate;
        bracketed = bracket_energy >= h0;
      }
      if (bracketed) break;
    }
    valid = bracketed;

    int search_iter = *max_iter > 64 ? *max_iter : 64;  // not the KKT budget
    T current = original_temperature;
    while (valid && fabs(residual) > tolerance && iterations < search_iter) {
      T candidate = current - residual / derivative;
      if (!std::isfinite(candidate) || candidate <= lower ||
          candidate >= upper) {
        candidate = lower + 0.5 * (upper - lower);
      }
      if (candidate == current) candidate = lower + 0.5 * (upper - lower);
      if (candidate == current) break;
      valid = partition_uv_state(
          candidate, conc, baseline, totals, molar_energy, stoich, nspecies,
          nreaction, intEng_offset, cv_const, logsvp_func, logsvp_func_ddT,
          svp_kind, svp_params, intEng_R_extra, cv_R_extra, &energy,
          &derivative, nasa9);
      if (!valid) break;
      current = candidate;
      residual = energy - h0;
      if (residual < 0.)
        lower = current;
      else
        upper = current;
      ++iterations;
    }
    *temp = current;
  }

  int status = valid && fabs(residual) <= tolerance ? 0 : -1;
  if (status == 0) {
    memset(gain, 0, nreaction * nreaction * sizeof(T));
    diag[0] = iterations;
    *nactive = 0;
    *max_iter = iterations;
  } else {
    memcpy(conc, baseline, nspecies * sizeof(T));
    *temp = original_temperature;
    memset(gain, 0, nreaction * nreaction * sizeof(T));
    diag[0] = -1.;
    *nactive = 0;
  }
  pfree<Backend>(baseline);
  pfree<Backend>(molar_energy);
  pfree<Backend>(totals);
  pool_rewind<Backend>(work, mark);
  return status;
}

//! One evaluation of equilibrate_uv_single at a trial temperature
template <typename T>
struct SingleUVState {
  T energy;      //!< E = sum u_i c_i [J/m^3]
  T derivative;  //!< dE/dT along the equilibrium
  T scale;       //!< sum |u_i| c_i, the size of E's terms
  T dxi;         //!< dxi/dT along the equilibrium
};

//! The state of one gas-only reaction at temperature t: conc = the TV
//! equilibrium from `base` (equilibrate_tv, step 2), the energy E = sum u_i c_i
//! and its derivative along the equilibrium, dE/dT = sum cv_i c_i +
//! (sum u_i s_i) dxi/dT. dxi/dT is implicit differentiation of the one mass
//! action F(xi, T) = sum nu_i ln c_i - lnKc(T) = 0 (nu = -s): F_xi = -sum
//! s_i^2 / c_i, F_T = -dlnKc/dT, so dxi/dT = -(dlnKc/dT) / sum s_i^2 / c_i
//! (zero when a reacting species is absent). False when equilibrate_tv fails
//! or a value is not finite.
template <typename T>
DISPATCH_MACRO bool single_uv_state(
    T t, T* conc, T const* base, T const* stoich, int nspecies, int ngas,
    T const* intEng_offset, T const* cv_const, user_func1 const* logsvp_func,
    user_func1 const* logsvp_func_ddT, int const* svp_kind,
    double const* svp_params, user_func2 const* intEng_R_extra,
    user_func2 const* cv_R_extra, double const* nasa9, char* work,
    SingleUVState<T>* state, int* tv_iter) {
  for (int i = 0; i < nspecies; ++i) conc[i] = base[i];
  T tv_diag[1];
  int it = 64;
  // round-off tolerance: the closed form (A <=> 2 B) is exact anyway; the
  // generic one-reaction Newton must also converge to round-off here
  float tv_eps = 64. * std::numeric_limits<T>::epsilon();
  if (equilibrate_tv(tv_diag, conc, t, stoich, nspecies, 1, ngas, logsvp_func,
                     svp_kind, svp_params, tv_eps, &it, work) != 0)
    return false;
  *tv_iter += it;

  T lt = log(t), rt = 1. / t;
  T e = 0., cv = 0., eu = 0., inv = 0., terms = 0., dnu = 0.;
  for (int i = 0; i < nspecies; ++i) {
    T u = intEng_offset[i] + cv_const[i] * t;
    T c = cv_const[i];
    if (intEng_R_extra[i]) u += intEng_R_extra[i](t, conc[i]) * constants::Rgas;
    if (cv_R_extra[i]) c += cv_R_extra[i](t, conc[i]) * constants::Rgas;
    add_nasa9_poly(nasa9, i, t, lt, rt, &u, &c);
    e += u * conc[i];
    terms += fabs(u) * conc[i];
    cv += c * conc[i];
    T s = stoich[i];  // nreaction = 1: column 0
    dnu -= s;
    if (s != 0.) {
      eu += u * s;
      inv += s * s / conc[i];  // +inf for an absent species: dxi/dT = 0
    }
  }
  T dlnkc = eval_logsvp_ddT(svp_kind[0], svp_params, logsvp_func_ddT[0], t) -
            dnu * rt;
  T dxi = inv > 0. && std::isfinite(inv) ? -dlnkc / inv : T(0.);
  state->energy = e;
  state->derivative = cv + eu * dxi;
  state->scale = terms;
  state->dxi = dxi;
  return std::isfinite(e) && std::isfinite(state->derivative) &&
         state->derivative > 0.;
}

//! species of equilibrate_uv_single's start copy on the stack (more: pool)
constexpr int kUVSingleStack = 16;
//! added to diag of a code-3 cell that converged by the KKT fallback
constexpr int kUVSingleFallback = 1000;

/*!
 * \brief UV equilibrium of one gas-only reaction (H2 part 2, step 4)
 *
 * Replaces the KKT route for a deck with exactly one reaction, all of whose
 * species are gases. Unknown: T. For a trial T the extent comes from the TV
 * equilibrium (equilibrate_tv, unchanged), and the energy E(T) along that
 * equilibrium increases with T. E(T) = h0 is solved by Newton with the
 * analytic dE/dT of single_uv_state: unbracketed Newton steps (kept within
 * [T/2, 2T]) until the residual changes sign, then rtsafe inside the bracket
 * (bisect when a step leaves it or does not halve the step before last).
 * Converged when |E - h0| <= 64 eps max(1, |h0| + sum |u_i| c_i). The last
 * Newton step is then taken to first order, T += dT and c += s dxi/dT dT, when
 * it is below 1e-10 T (its second-order error is below round-off), else by up
 * to two more evaluations: ln Kc turns a T off by dT into T dlnKc/dT dT/T.
 * u is the NASA-9 polynomial (add_nasa9_poly), the u of VT->U, not the 1 K
 * table, which is about 1e-13 off in T. On success conc and temp hold the
 * equilibrium, gain is zero (no active reaction), diag[0] = outer iterations,
 * *max_iter = outer iterations and 0 is returned; otherwise conc and temp are
 * restored and the caller falls back to KKT.
 */
template <typename T, PoolBackend Backend = PoolBackend::Shared>
DISPATCH_MACRO int equilibrate_uv_single(
    T* gain, T* diag, T* temp, T* conc, T h0, T const* stoich, int nspecies,
    int ngas, T const* intEng_offset, T const* cv_const,
    user_func1 const* logsvp_func, user_func1 const* logsvp_func_ddT,
    int const* svp_kind, double const* svp_params,
    user_func2 const* intEng_R_extra, user_func2 const* cv_R_extra,
    int* max_iter, int* nactive, char* work, double const* nasa9) {
  T stack_base[kUVSingleStack];
  T* base = stack_base;
  bool pooled = nspecies > kUVSingleStack;
  size_t mark = 0;
  if (pooled) {
    mark = pool_mark<Backend>(work);
    base = (T*)pmalloc<Backend>(work, nspecies * sizeof(T));
  }
  for (int i = 0; i < nspecies; ++i) base[i] = conc[i];
  T t0 = *temp;
  int tv_iter = 0;
  T const eps = std::numeric_limits<T>::epsilon();

  auto evaluate = [&](T t, SingleUVState<T>* state) {
    return single_uv_state(t, conc, base, stoich, nspecies, ngas, intEng_offset,
                           cv_const, logsvp_func, logsvp_func_ddT, svp_kind,
                           svp_params, intEng_R_extra, cv_R_extra, nasa9, work,
                           state, &tv_iter);
  };
  // |E - h0| at round-off: 64 eps (|h0| + sum |u_i| c_i)
  auto tolerance_of = [&](T terms) {
    terms += fabs(h0);
    return T(64.) * eps * (terms > 1. ? terms : T(1.));
  };

  SingleUVState<T> state;
  bool valid = evaluate(t0, &state);
  T current = t0, residual = state.energy - h0;
  T tolerance = valid ? tolerance_of(state.scale) : T(0.);
  int iterations = 1;
  int search_iter = *max_iter > 64 ? *max_iter : 64;
  T lower = 0., upper = 0., dx = 0., dx_old = 0.;
  bool bracketed = false;
  while (valid && fabs(residual) > tolerance && iterations < search_iter) {
    T step = residual / state.derivative;
    T candidate = current - step;
    if (bracketed) {
      if (upper - lower <= 2. * eps * upper) break;  // no T in between
      if (!std::isfinite(candidate) || candidate <= lower ||
          candidate >= upper || fabs(2. * step) > fabs(dx_old))
        candidate = lower + 0.5 * (upper - lower);
    } else {
      T lo = 0.5 * current, hi = 2. * current;
      if (!std::isfinite(candidate))
        candidate = residual > 0. ? lo : hi;
      else
        candidate = candidate < lo ? lo : (candidate > hi ? hi : candidate);
    }
    if (candidate == current) break;
    SingleUVState<T> next;
    if (!evaluate(candidate, &next)) {
      valid = false;
      break;
    }
    T next_residual = next.energy - h0;
    if (!bracketed) {
      if ((next_residual > 0.) != (residual > 0.)) {
        lower = candidate < current ? candidate : current;
        upper = candidate < current ? current : candidate;
        bracketed = true;
        dx = dx_old = upper - lower;
      }
    } else {
      dx_old = dx;
      dx = candidate - current;
      if (next_residual < 0.)
        lower = candidate;
      else
        upper = candidate;
    }
    current = candidate;
    residual = next_residual;
    state = next;
    tolerance = tolerance_of(state.scale);
    ++iterations;
  }

  int status = valid && fabs(residual) <= tolerance ? 0 : -1;
  if (status == 0) {
    T step = residual / state.derivative;
    if (fabs(step) <= T(1.e-10) * current) {
      // the last Newton step to first order: no further evaluation
      T dT = -step, dxi = state.dxi * dT;
      current += dT;
      for (int i = 0; i < nspecies; ++i) conc[i] += stoich[i] * dxi;
    } else {
      for (int polish = 0; polish < 2; ++polish) {
        step = residual / state.derivative;
        if (fabs(step) <= 2. * eps * current) break;
        SingleUVState<T> next;
        if (!evaluate(current - step, &next)) {
          evaluate(current, &state);  // conc follows current again
          break;
        }
        current -= step;
        residual = next.energy - h0;
        state = next;
        ++iterations;
      }
    }
  }

  gain[0] = 0.;
  *nactive = 0;
  if (status == 0) {
    *temp = current;
    diag[0] = iterations;
    *max_iter = iterations;
  } else {
    for (int i = 0; i < nspecies; ++i) conc[i] = base[i];
    *temp = t0;
  }
  if (pooled) {
    pfree<Backend>(base);
    pool_rewind<Backend>(work, mark);
  }
  return status;
}

/*!
 * \brief Calculate thermodynamic equilibrium at fixed volume and internal
 * energy
 *
 * Given an initial guess of temperature and concentrations, this function
 * adjusts the temperature and concentrations to satisfy the saturation
 * condition.
 *
 * \param[out] gain             WS gain matrix
 * \param[out] diag             iterations, or -(100 * status + iterations)
 *                              when the return status is nonzero; under
 *                              code 3, a cell that fell back to KKT and
 *                              converged reports kUVSingleFallback + its
 *                              KKT iterations
 * \param[in,out] temp          in:initial temperature
 *                              out: adjusted temperature.
 * \param[in,out] conc          in:initial concentrations for each species
 *                              out: adjusted concentrations.
 * \param[in] h0                initial internal energy.
 * \param[in] stoich            reaction stoichiometric matrix, nspecies x
 *                              nreaction.
 * \param[in] nspecies          number of species in the system.
 * \param[in] nreaction         number of reactions in the system.
 * \param[in] ngas              number of gas species in the system.
 * \param[in] intEng_offset     offset for internal energy calculations.
 * \param[in] cv_const          const component of heat capacity.
 * \param[in] logsvp_func       user-defined functions for logarithm of
 *                              saturation vapor pressure.
 * \param[in] logsvp_func_ddT   user-defined functions for derivative of logsvp
 *                              with respect to temperature.
 * \param[in] intEng_R_extra    user-defined functions for internal energy
 *                              calculation in addition to the linear term.
 * \param[in] cv_R_extra        user-defined functions for heat capacity
 *                              calculation in addition to the constant term.
 * \param[in] lnsvp_eps         tolerance for convergence in logarithm of
 *                              saturation vapor pressure.
 * \param[in] reaction_set      active set of reactions, modified in place.
 * \param[in] nactive           number of active reactions, modified in place.
 * \param[in,out] max_iter      maximum number of iterations allowed for
 *                              convergence.
 */
template <typename T, PoolBackend Backend = PoolBackend::Shared>
DISPATCH_MACRO int equilibrate_uv(
    T* gain, T* diag, T* temp, T* conc, T h0, T const* stoich, int nspecies,
    int nreaction, int ngas, T const* intEng_offset, T const* cv_const,
    user_func1 const* logsvp_func, user_func1 const* logsvp_func_ddT,
    int const* svp_kind, double const* svp_params,
    user_func2 const* intEng_R_extra, user_func2 const* cv_R_extra,
    float logsvp_eps, int* max_iter, int* reaction_set, int* nactive,
    int uv_solver = 0, char* work = nullptr, double const* nasa9 = nullptr) {
  // check positive temperature
  if (*temp <= 0) {
    printf("Error: Non-positive temperature = %g.\n", *temp);
    diag[0] = -100.;
    return 1;  // error: non-positive temperature
  }

  // check non-negative concentration
  for (int i = 0; i < nspecies; i++) {
    if (conc[i] < 0) {
      printf("Warning: Negative concentration for species %d = %g.\n", i,
             conc[i]);
      printf("Setting it to zero.\n");
      conc[i] = 0.;
      // return 1;  // error: negative concentration
    }
  }

  // check dimensions
  if (nspecies <= 0 || nreaction <= 0) {
    printf("Error: nspecies and nreaction must be positive integers.\n");
    diag[0] = -100.;
    return 1;  // error: invalid dimensions
  }

  // check non-negative cp
  for (int i = 0; i < nspecies; i++) {
    if (cv_const[i] < 0) {
      printf("Error: Negative heat capacity for species %d.\n", i);
      diag[0] = -100.;
      return 1;  // error: negative heat capacity
    }
  }

  // one gas-only reaction (ThermoY picks code 3): a Newton in T over the TV
  // equilibrium; on failure the KKT route below, from the same state
  bool fallback = false;
  if (uv_solver == 3) {
    if (equilibrate_uv_single<T, Backend>(
            gain, diag, temp, conc, h0, stoich, nspecies, ngas, intEng_offset,
            cv_const, logsvp_func, logsvp_func_ddT, svp_kind, svp_params,
            intEng_R_extra, cv_R_extra, max_iter, nactive, work, nasa9) == 0)
      return 0;
    uv_solver = 0;
    fallback = true;
  }

  if (uv_solver != 0) {
    int partition_status = equilibrate_uv_partition<T, Backend>(
        gain, diag, temp, conc, h0, stoich, nspecies, nreaction, intEng_offset,
        cv_const, logsvp_func, logsvp_func_ddT, svp_kind, svp_params,
        intEng_R_extra, cv_R_extra, max_iter, nactive, work, nasa9);
    if (partition_status == 0) return 0;
    if (uv_solver == 2) {
      printf("[Warning] equilibrate_uv partition did not converge.\n");
      return 2;
    }
  }

  T *intEng, *intEng_ddT, *logsvp, *logsvp_ddT, *weight, *rhs;
  T *stoich_active, *conc0;
  T* gain_cpy;
  T* theta;

  size_t mark = pool_mark<Backend>(work);
  intEng = (T*)pmalloc<Backend>(work, nspecies * sizeof(T));
  intEng_ddT = (T*)pmalloc<Backend>(work, nspecies * sizeof(T));
  logsvp = (T*)pmalloc<Backend>(work, nreaction * sizeof(T));
  logsvp_ddT = (T*)pmalloc<Backend>(work, nreaction * sizeof(T));
  weight = (T*)pmalloc<Backend>(work, nreaction * nspecies * sizeof(T));
  rhs = (T*)pmalloc<Backend>(work, nreaction * sizeof(T));
  stoich_active = (T*)pmalloc<Backend>(work, nspecies * nreaction * sizeof(T));
  conc0 = (T*)pmalloc<Backend>(work, nspecies * sizeof(T));
  gain_cpy = (T*)pmalloc<Backend>(work, nreaction * nreaction * sizeof(T));
  theta = (T*)pmalloc<Backend>(work, nspecies * sizeof(T));

  memset(weight, 0, nreaction * nspecies * sizeof(T));
  memset(rhs, 0, nreaction * sizeof(T));

  // evaluate internal energy and its derivative (cv)
  for (int i = 0; i < nspecies; i++) {
    intEng[i] = intEng_offset[i] + cv_const[i] * (*temp);
    if (intEng_R_extra[i]) {
      intEng[i] += intEng_R_extra[i](*temp, conc[i]) * constants::Rgas;
    }
    intEng_ddT[i] = cv_const[i];
    if (cv_R_extra[i]) {
      intEng_ddT[i] += cv_R_extra[i](*temp, conc[i]) * constants::Rgas;
    }
    add_nasa9(nasa9, nspecies, i, *temp, &intEng[i], &intEng_ddT[i]);
  }

  int iter = 0;
  int err_code = 0;
  bool converged = false;
  while (iter++ < *max_iter) {
    /*printf("iteration %d: T = %g\n", iter, *temp);
    // print conc
    printf("concentrations: ");
    for (int i = 0; i < nspecies; i++) {
      printf("%g ", conc[i]);
    }
    printf("\n");*/

    // evaluate log vapor saturation pressure and its derivative
    for (int j = 0; j < nreaction; j++) {
      T stoich_sum = 0.0;
      for (int i = 0; i < ngas; i++) stoich_sum -= stoich[i * nreaction + j];
      double const* p = svp_params + j * KSVP_NPARAM;
      logsvp[j] = eval_logsvp(svp_kind[j], p, logsvp_func[j], *temp) -
                  stoich_sum * log(constants::Rgas * (*temp));
      logsvp_ddT[j] =
          eval_logsvp_ddT(svp_kind[j], p, logsvp_func_ddT[j], *temp) -
          stoich_sum / (*temp);
    }

    // calculate heat capacity
    T heat_capacity = 0.0;
    for (int i = 0; i < nspecies; i++) {
      heat_capacity += intEng_ddT[i] * conc[i];
    }

    // populate weight matrix, rhs vector and active set
    int first = 0;
    int last = nreaction;
    while (first < last) {
      int j = reaction_set[first];
      T log_conc_sum = 0.0;
      T prod = 1.0;
      bool absent_reactant = false, absent_product = false;
      T nu_absent = 0.;  // stoichiometry of the reactants that are absent
      T log_nu = 0.;

      // active set condition variables
      for (int i = 0; i < nspecies; i++) {
        T nu = -stoich[i * nreaction + j];
        if (i < ngas && nu != 0.) {
          if (conc[i] == 0.) {
            absent_reactant |= nu > 0.;
            absent_product |= nu < 0.;
            nu_absent += nu;
            log_nu += nu * log(fabs(nu));
          } else {
            log_conc_sum += nu * log(conc[i]);
          }
        } else if (i >= ngas && nu < 0) {  // condensed product
          prod *= conc[i];
        }
      }

      // Absent reactants are linearized at their saturation value nu*r*,
      // restored from the product; rhs = nu_absent lands the step there.
      T log_r = 0.;
      if (nu_absent != 0.) {
        log_r = (logsvp[j] - log_conc_sum - log_nu) / nu_absent;
        // keep the weight 1/r* finite: it overflows float for a cold enough svp
        T log_r_min = -0.5 * log(std::numeric_limits<T>::max());
        log_r = fmax(log_r_min, fmin(-log_r_min, log_r));
        log_conc_sum = logsvp[j] - nu_absent;
      }

      // Neither direction is feasible when both sides lack a required gas.
      // Other reactions may supply it on a later outer iteration.
      if (absent_reactant && absent_product) {
        int tmp = reaction_set[first];
        reaction_set[first] = reaction_set[last - 1];
        reaction_set[last - 1] = tmp;
        --last;
        continue;
      }

      // active set, weight matrix and rhs vector
      if ((log_conc_sum < (logsvp[j] - logsvp_eps) && prod > 0.) ||
          (log_conc_sum > (logsvp[j] + logsvp_eps))) {
        for (int i = 0; i < nspecies; i++) {
          weight[first * nspecies + i] =
              logsvp_ddT[j] * intEng[i] / heat_capacity;
          T nu = -stoich[i * nreaction + j];
          if (i < ngas && nu != 0.) {
            weight[first * nspecies + i] +=
                conc[i] == 0. ? (nu > 0. ? 1. : -1.) * exp(-log_r)
                              : nu / conc[i];
          }
        }
        rhs[first] = logsvp[j] - log_conc_sum;
        first++;
      } else {
        int tmp = reaction_set[first];
        reaction_set[first] = reaction_set[last - 1];
        reaction_set[last - 1] = tmp;
        last--;
      }
    }

    // (*nactive) sizes the gain scatter at exit; a converged solve has none
    (*nactive) = first;

    if (first == 0) {
      // all reactions are in equilibrium, no need to adjust saturation
      converged = true;
      break;
    }

    // form active stoichiometric and constraint matrix
    for (int i = 0; i < nspecies; i++)
      for (int k = 0; k < (*nactive); k++) {
        int j = reaction_set[k];
        stoich_active[i * (*nactive) + k] = stoich[i * nreaction + j];
      }

    mmdot(gain, weight, stoich_active, *nactive, nspecies, *nactive);

    for (int i = 0; i < nspecies; i++)
      for (int k = 0; k < (*nactive); k++) {
        stoich_active[i * (*nactive) + k] *= -1;
      }
    // note that stoich_active is negated

    // solve constrained optimization problem (KKT)
    // The inner active-set solve needs its own bound: sharing max_iter with
    // the outer Newton lets a small budget abort it and return state unchanged.
    int max_kkt_iter = nspecies + 1 > *max_iter ? nspecies + 1 : *max_iter;
    // x = 0 (no extent) is feasible: the bounds are the current concentrations
    err_code = leastsq_kkt_feasible_origin<T, Backend>(
        rhs, gain, stoich_active, conc, *nactive, *nactive, nspecies, 0,
        &max_kkt_iter, 0., work);
    if (err_code != 0) break;

    // rate -> conc
    memcpy(conc0, conc, nspecies * sizeof(T));
    T lambda = 1.;  // scale
    // Per-reaction extent limit: clip each reaction to the stock
    // of what it consumes. No production credit, no boundary factor.
    for (int i = 0; i < nspecies; i++) {
      T demand = 0.;
      for (int k = 0; k < (*nactive); k++) {
        // stoich_active is negated: species i changes by -sa[i][k]*rhs[k]
        T ck = -stoich_active[i * (*nactive) + k] * rhs[k];
        if (ck < 0.) demand -= ck;
      }
      // conc0 is re-copied each iteration, so it is not clamped non-negative;
      // a negative must give 0, not a scale that flips the step.
      if (demand > conc0[i]) {
        theta[i] = conc0[i] > 0. ? conc0[i] / demand : 0.;
      } else {
        theta[i] = 1.;
      }
    }
    for (int k = 0; k < (*nactive); k++) {
      T lam = 1.;
      for (int i = 0; i < nspecies; i++) {
        T ck = -stoich_active[i * (*nactive) + k] * rhs[k];
        if (ck < 0. && theta[i] < lam) lam = theta[i];
      }
      rhs[k] *= lam;
    }
    // A step that dissociates more than h0 can pay for leaves no positive T
    // (a cold start far from equilibrium). Then restore the state and halve
    // the extent until the caloric solve succeeds; a step that already
    // succeeds is taken unchanged.
    T temp_start = *temp;
    bool composition_failed = false;
    for (int halving = 0;; ++halving) {
      while (true) {
        bool good = true;
        for (int i = 0; i < nspecies; i++) {
          for (int k = 0; k < (*nactive); k++) {
            conc[i] -= stoich_active[i * (*nactive) + k] * rhs[k] * lambda;
          }
          if ((i < ngas) && (conc0[i] > 0.) &&
              ((conc[i] / conc0[i] > 100.) || (conc[i] / conc0[i] < 0.01)))
            good = false;
        }
        if (good) break;
        lambda *= 0.99;
        memcpy(conc, conc0, nspecies * sizeof(T));
        if (lambda < std::numeric_limits<T>::min()) {
          err_code = 4;
          break;
        }
      }

      if (err_code) {
        composition_failed = true;
        break;
      }

      // Float32 summation can oscillate above a fixed absolute tolerance.
      // Respect its precision and bound the caloric inversion independently.
      T temp0 = 0.;
      int temperature_iter = 0;
      while (fabs(*temp - temp0) >
             fmax(T(1.e-4),
                  T(8.) * std::numeric_limits<T>::epsilon() * fabs(*temp))) {
        if (++temperature_iter > 100) {
          err_code = 4;
          break;
        }
        T zh = 0.;
        T zc = 0.;

        // re-evaluate internal energy and its derivative
        for (int i = 0; i < nspecies; i++) {
          intEng[i] = intEng_offset[i] + cv_const[i] * (*temp);
          if (intEng_R_extra[i]) {
            intEng[i] += intEng_R_extra[i](*temp, conc[i]) * constants::Rgas;
          }
          intEng_ddT[i] = cv_const[i];
          if (cv_R_extra[i]) {
            intEng_ddT[i] += cv_R_extra[i](*temp, conc[i]) * constants::Rgas;
          }
          add_nasa9(nasa9, nspecies, i, *temp, &intEng[i], &intEng_ddT[i]);
          zh += intEng[i] * conc[i];
          zc += intEng_ddT[i] * conc[i];
        }

        temp0 = *temp;
        (*temp) += (h0 - zh) / zc;
      }

      if (err_code == 0 && *temp > 0. && std::isfinite(*temp)) break;
      if (composition_failed || halving == 60) break;
      memcpy(conc, conc0, nspecies * sizeof(T));
      *temp = temp_start;
      err_code = 0;
      lambda = 1.;
      for (int q = 0; q < (*nactive); ++q) rhs[q] *= 0.5;
    }

    if (err_code || !(*temp > 0.) || !std::isfinite(*temp)) {
      printf("Error: Non-positive temperature after adjustment.\n");
      err_code = 4;  // error: non-positive temperature after adjustment
      break;
    }
  }

  // restore the reaction order of gain
  memcpy(gain_cpy, gain, nreaction * nreaction * sizeof(T));
  memset(gain, 0, nreaction * nreaction * sizeof(T));

  // mmdot wrote gain as (*nactive) x (*nactive), so the copy's leading
  // dimension is (*nactive), not nreaction (cf. equilibrate_tp, #105)
  for (int i = 0; i < (*nactive); i++) {
    for (int j = 0; j < (*nactive); j++) {
      int k = reaction_set[i];
      int l = reaction_set[j];
      gain[k * nreaction + l] = gain_cpy[i * (*nactive) + j];
    }
  }

  int n_iter = iter > *max_iter ? *max_iter : iter;
  int status = err_code ? err_code : (converged ? 0 : 2 * 10);
  // diag = iterations, or -(100 * status + iterations) on failure
  diag[0] = status ? -(100. * status + n_iter) : n_iter;
  if (fallback && !status) diag[0] += kUVSingleFallback;

  pfree<Backend>(intEng);
  pfree<Backend>(intEng_ddT);
  pfree<Backend>(logsvp);
  pfree<Backend>(logsvp_ddT);
  pfree<Backend>(weight);
  pfree<Backend>(rhs);
  pfree<Backend>(stoich_active);
  pfree<Backend>(conc0);
  pfree<Backend>(gain_cpy);
  pfree<Backend>(theta);
  pool_rewind<Backend>(work, mark);

  if (status == 2 * 10) {
    printf("[Warning] equilibrate_uv did not converge after %d iterations.\n",
           *max_iter);
  } else {
    *max_iter = n_iter;
  }
  return status;
}

}  // namespace kintera
