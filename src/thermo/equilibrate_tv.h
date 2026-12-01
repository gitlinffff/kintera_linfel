#pragma once

// C/C++
#include <cmath>
#include <limits>

// base
#include <configure.h>

// kintera
#include <kintera/constants.h>
#include <kintera/utils/alloc.h>

#include <kintera/utils/user_funcs.hpp>

#include "svp_eval.h"

namespace kintera {

//! Internal solver math of the TV equilibrium of gas-only reactions (H2 part 2,
//! step 2). Nothing here is a public entry point: the per-cell function, its
//! dispatch and the Python binding wait for the per-cell signature agreed with
//! step 3 (PV->T).
//!
//! At fixed (T, V) the reaction extents xi solve, for every reaction j,
//!
//!   F_j = sum_i nu_ij ln c_i - lnKc_j = 0,   c = c0 + S xi,   nu = -S,
//!   lnKc_j = lnK_j(T) - (sum_i nu_ij) ln(R T),
//!
//! which is the TP condition sum_i nu_ij ln p_i = lnK_j with p_i = c_i R T
//! (equilibrate_tp.h, nu = -stoich). S is [nspecies x nreaction] row-major as
//! the stoich buffer; every reacting species must be a gas.
//!
//! Status codes (returned; >= 0 is the iteration count):
//!   -1 empty positivity bracket (a needed species is absent on both sides)
//!   -2 non-finite input or lnKc
//!   -3 no convergence within max_iter
//!   -4 singular Newton matrix (dependent reactions)
//! On a negative status the output concentrations are not written.
namespace tv_detail {

constexpr int kEmptyBracket = -1;
constexpr int kBadInput = -2;
constexpr int kNoConvergence = -3;
constexpr int kSingular = -4;

//! true when no condensed species (index >= ngas) takes part in a reaction
template <typename T>
DISPATCH_MACRO inline bool gas_only(T const* stoich, int nspecies,
                                    int nreaction, int ngas) {
  for (int i = ngas; i < nspecies; ++i)
    for (int j = 0; j < nreaction; ++j)
      if (stoich[i * nreaction + j] != 0.) return false;
  return true;
}

//! lnKc_j from lnK_j(T) [the TP path's eval_logsvp] and T
template <typename T>
DISPATCH_MACRO inline T log_kc(T lnK, T const* stoich, int nspecies,
                               int nreaction, int j, T log_RT) {
  T dnu = 0.;
  for (int i = 0; i < nspecies; ++i) dnu -= stoich[i * nreaction + j];
  return lnK - dnu * log_RT;
}

//! F_j at c (species with nu = 0 do not enter, so a spectator may be 0)
template <typename T>
DISPATCH_MACRO inline T residual(T const* c, T const* stoich, int nspecies,
                                 int nreaction, int j, T lnKc) {
  T f = -lnKc;
  for (int i = 0; i < nspecies; ++i) {
    T s = stoich[i * nreaction + j];
    if (s != 0.) f -= s * log(c[i]);
  }
  return f;
}

//! The size of F_j's terms, max(1, |lnKc| + sum |s_i ln c_i|): F is converged
//! when |F| <= tol * scale (the rounding of F itself is about eps * scale)
template <typename T>
DISPATCH_MACRO inline T residual_scale(T const* c, T const* stoich,
                                       int nspecies, int nreaction, int j,
                                       T lnKc) {
  T a = fabs(lnKc);
  for (int i = 0; i < nspecies; ++i) {
    T s = stoich[i * nreaction + j];
    if (s != 0.) a += fabs(s * log(c[i]));
  }
  return a > 1. ? a : 1.;
}

//! Positivity bracket of reaction j's extent from c0: xi in (lo, hi), with
//! the species that vanishes at each end. False when it is empty.
template <typename T>
DISPATCH_MACRO inline bool bracket(T const* c0, T const* stoich, int nspecies,
                                   int nreaction, int j, T* lo, int* ilo, T* hi,
                                   int* ihi) {
  T const inf = std::numeric_limits<T>::infinity();
  *lo = -inf;
  *hi = inf;
  *ilo = *ihi = -1;
  for (int i = 0; i < nspecies; ++i) {
    T s = stoich[i * nreaction + j];
    if (s > 0. && -c0[i] / s > *lo) *lo = -c0[i] / s, *ilo = i;
    if (s < 0. && c0[i] / -s < *hi) *hi = c0[i] / -s, *ihi = i;
  }
  return *ilo >= 0 && *ihi >= 0 && *hi > *lo;
}

//! c at xi = end + sign * d: every species from c0 + s xi, except the one that
//! vanishes at `end`, which is |s| d exactly (no cancellation near that end)
template <typename T>
DISPATCH_MACRO inline void conc_from_end(T const* c0, T const* stoich,
                                         int nspecies, int nreaction, int j,
                                         T end, T sign, int lim, T d, T* c) {
  T xi = end + sign * d;
  for (int i = 0; i < nspecies; ++i)
    c[i] = c0[i] + stoich[i * nreaction + j] * xi;
  c[lim] = fabs(stoich[lim * nreaction + j]) * d;
}

//! The reaction is A <=> 2 B or 2 B <=> A (two reacting species, |s| 1 and 2,
//! opposite signs) plus spectators: its mass action is a quadratic.
template <typename T>
DISPATCH_MACRO inline bool is_dimer(T const* stoich, int nspecies,
                                    int nreaction, int j, int* ia, int* ib) {
  int n = 0, a = -1, b = -1;
  for (int i = 0; i < nspecies; ++i) {
    T s = stoich[i * nreaction + j];
    if (s == 0.) continue;
    ++n;
    if (fabs(s) == 1.) a = i;
    if (fabs(s) == 2.) b = i;
  }
  if (n != 2 || a < 0 || b < 0) return false;
  if (stoich[a * nreaction + j] * stoich[b * nreaction + j] >= 0.) return false;
  *ia = a;
  *ib = b;
  return true;
}

//! Closed form of A <=> 2 B / 2 B <=> A at fixed V, without cancellation and
//! without overflow of Kc: with m = 2 c0_A + c0_B and L = sigma lnKc
//! (sigma = nu_A), ln c_A - 2 ln c_B = L, so
//!   c_B = 2 m / (1 + sqrt(1 + q)),  q = 8 m e^L,  c_A = e^L c_B^2.
//! c_B is the direct form while q is representable, else from logs. The
//! majority species comes from the total (2 c_A + c_B = m to rounding), the
//! minority one from the mass action (its relative precision kept). Writes c
//! (spectators copied) and returns 0, or a negative status.
template <typename T>
DISPATCH_MACRO inline int dimer_closed_form(T const* c0, T const* stoich,
                                            int nspecies, int nreaction, int j,
                                            int ia, int ib, T lnKc, T* c) {
  T m = 2. * c0[ia] + c0[ib];
  if (!(m > 0.) || !std::isfinite(m)) return kEmptyBracket;
  if (!std::isfinite(lnKc)) return kBadInput;
  T sigma = -stoich[ia * nreaction + j];  // nu_A = +-1
  T L = sigma * lnKc;
  T lnq = log(8. * m) + L;
  T cb, lncb;
  if (lnq < 600.) {
    cb = 2. * m / (1. + sqrt(1. + exp(lnq)));
    lncb = log(cb);
  } else {  // sqrt(1 + q) = sqrt(q) (1 + O(1/q)), 1/q < 1e-260
    lncb = log(2. * m) - (0.5 * lnq + log1p(exp(-0.5 * lnq)));
    cb = exp(lncb);
  }
  for (int i = 0; i < nspecies; ++i) c[i] = c0[i];
  c[ib] = cb;
  if (cb >= 0.5 * m) {  // B holds most of the total: A from mass action
    c[ia] = exp(L + 2. * lncb);
  } else {  // A holds most: A from the total
    c[ia] = 0.5 * (m - cb);
  }
  return 0;
}

//! One reaction, generic: Newton safeguarded by bisection on t = ln d, the log
//! of the distance from the nearer end of the positivity bracket. F decreases
//! in xi, so G(t) = F(c(end + sign e^t)) is monotone in t. `work` holds
//! nspecies values. Writes c and returns the iteration count, or a negative
//! status.
template <typename T>
DISPATCH_MACRO inline int one_reaction_newton(T const* c0, T const* stoich,
                                              int nspecies, int nreaction,
                                              int j, T lnKc, T* c, T* work,
                                              int max_iter, T tol) {
  if (!std::isfinite(lnKc)) return kBadInput;
  T lo, hi;
  int ilo, ihi;
  if (!bracket(c0, stoich, nspecies, nreaction, j, &lo, &ilo, &hi, &ihi))
    return kEmptyBracket;
  if (!std::isfinite(lo) || !std::isfinite(hi)) return kBadInput;
  T half = 0.5 * (hi - lo);
  // which end: F at the middle (decreasing in xi)
  for (int i = 0; i < nspecies; ++i)
    work[i] = c0[i] + stoich[i * nreaction + j] * (lo + half);
  bool from_hi = residual(work, stoich, nspecies, nreaction, j, lnKc) > 0.;
  T end = from_hi ? hi : lo, sign = from_hi ? -1. : 1.;
  int lim = from_hi ? ihi : ilo;
  // G increases with t from hi, decreases from lo; bracket t in [a, b]
  T a = log(half) - 700., b = log(half);
  T t = 0.5 * (a + b);
  for (int it = 1; it <= max_iter; ++it) {
    T d = exp(t);
    conc_from_end(c0, stoich, nspecies, nreaction, j, end, sign, lim, d, work);
    T g = residual(work, stoich, nspecies, nreaction, j, lnKc);
    if (fabs(g) <= tol) {
      for (int i = 0; i < nspecies; ++i) c[i] = work[i];
      return it;
    }
    bool above = from_hi ? g < 0. : g > 0.;  // root at larger t
    if (above)
      a = t;
    else
      b = t;
    T dfdxi = 0.;  // F'(xi) = -sum s_i^2 / c_i
    for (int i = 0; i < nspecies; ++i) {
      T s = stoich[i * nreaction + j];
      if (s != 0.) dfdxi -= s * s / work[i];
    }
    T dg = sign * dfdxi * d;
    T tn = dg != 0. ? t - g / dg : 0.5 * (a + b);
    bool newton = tn > a && tn < b && std::isfinite(tn);
    T eps =
        4. * std::numeric_limits<T>::epsilon() * (fabs(t) > 1. ? fabs(t) : 1.);
    // F is at its rounding floor (above tol when |lnKc| is large): the Newton
    // step has stalled, or the t bracket is down to rounding
    if ((newton && fabs(tn - t) <= eps) || b - a <= 2. * eps) {
      for (int i = 0; i < nspecies; ++i) c[i] = work[i];
      return it;
    }
    t = newton ? tn : 0.5 * (a + b);
  }
  return kNoConvergence;
}

//! One reaction: the closed form when the mass action is a quadratic (one
//! polishing check of F), otherwise the safeguarded Newton.
template <typename T>
DISPATCH_MACRO inline int one_reaction(T const* c0, T const* stoich,
                                       int nspecies, int nreaction, int j,
                                       T lnKc, T* c, T* work, int max_iter,
                                       T tol) {
  int ia, ib;
  if (is_dimer(stoich, nspecies, nreaction, j, &ia, &ib)) {
    int st = dimer_closed_form(c0, stoich, nspecies, nreaction, j, ia, ib, lnKc,
                               work);
    if (st < 0) return st;
    if (fabs(residual(work, stoich, nspecies, nreaction, j, lnKc)) <=
            tol * residual_scale(work, stoich, nspecies, nreaction, j, lnKc) &&
        work[ia] > 0. && work[ib] > 0.) {
      for (int i = 0; i < nspecies; ++i) c[i] = work[i];
      return 1;
    }
    // under/overflow of a species: fall through to the bracketed Newton
  }
  return one_reaction_newton(c0, stoich, nspecies, nreaction, j, lnKc, c, work,
                             max_iter, tol);
}

//! In-place Cholesky of the SPD a [n x n] and solve a x = b (x over b).
//! False when a is not positive definite.
template <typename T>
DISPATCH_MACRO inline bool cholesky_solve(T* a, T* b, int n) {
  for (int k = 0; k < n; ++k) {
    T d = a[k * n + k];
    for (int p = 0; p < k; ++p) d -= a[k * n + p] * a[k * n + p];
    if (!(d > 0.)) return false;
    d = sqrt(d);
    a[k * n + k] = d;
    for (int i = k + 1; i < n; ++i) {
      T v = a[i * n + k];
      for (int p = 0; p < k; ++p) v -= a[i * n + p] * a[k * n + p];
      a[i * n + k] = v / d;
    }
  }
  for (int i = 0; i < n; ++i) {  // L y = b
    T v = b[i];
    for (int p = 0; p < i; ++p) v -= a[i * n + p] * b[p];
    b[i] = v / a[i * n + i];
  }
  for (int i = n - 1; i >= 0; --i) {  // L^T x = y
    T v = b[i];
    for (int p = i + 1; p < n; ++p) v -= a[p * n + i] * b[p];
    b[i] = v / a[i * n + i];
  }
  return true;
}

//! Scratch values many_reactions needs (doubles)
DISPATCH_MACRO inline int many_work_size(int nspecies, int nreaction) {
  return 3 * nspecies + nreaction * nreaction + 2 * nreaction;
}

//! Several reactions: sweeps of the one-reaction solve (each reaction to its
//! equilibrium with the others held: block-coordinate descent of the convex
//! Gibbs function, so it converges from any c0 in the feasible set), then a
//! Newton polish on all extents, (S^T diag(1/c) S) dxi = F (Cholesky), with a
//! fraction-to-boundary step 0.99. Writes c and returns the total iteration
//! count, or a negative status. lnKc holds nreaction values.
template <typename T>
DISPATCH_MACRO inline int many_reactions(T const* c0, T const* stoich,
                                         int nspecies, int nreaction,
                                         T const* lnKc, T* c, T* work,
                                         int max_sweeps, int max_iter, T tol,
                                         int npolish = 3) {
  T* cur = work;                       // nspecies
  T* nxt = cur + nspecies;             // nspecies
  T* scr = nxt + nspecies;             // nspecies
  T* jac = scr + nspecies;             // nreaction^2
  T* f = jac + nreaction * nreaction;  // nreaction
  T* dc = f + nreaction;               // reuse: nreaction (dxi)
  for (int i = 0; i < nspecies; ++i) cur[i] = c0[i];
  int iters = 0;
  bool done = false;
  for (int sw = 0; sw < max_sweeps && !done; ++sw) {
    for (int j = 0; j < nreaction; ++j) {
      int st = one_reaction(cur, stoich, nspecies, nreaction, j, lnKc[j], nxt,
                            scr, max_iter, tol);
      if (st < 0) return st;
      iters += st;
      for (int i = 0; i < nspecies; ++i) cur[i] = nxt[i];
    }
    done = true;
    for (int j = 0; j < nreaction; ++j)
      if (fabs(residual(cur, stoich, nspecies, nreaction, j, lnKc[j])) >
          10. * tol *
              residual_scale(cur, stoich, nspecies, nreaction, j, lnKc[j]))
        done = false;
  }
  if (!done) return kNoConvergence;
  for (int p = 0; p < npolish; ++p) {
    bool converged = true;
    for (int j = 0; j < nreaction; ++j) {
      f[j] = residual(cur, stoich, nspecies, nreaction, j, lnKc[j]);
      if (fabs(f[j]) > tol) converged = false;
    }
    if (converged) break;
    // -J = S^T diag(1/c) S (SPD); -J dxi = F
    for (int k = 0; k < nreaction; ++k)
      for (int l = 0; l < nreaction; ++l) {
        T v = 0.;
        for (int i = 0; i < nspecies; ++i)
          v += stoich[i * nreaction + k] * stoich[i * nreaction + l] / cur[i];
        jac[k * nreaction + l] = v;
      }
    for (int j = 0; j < nreaction; ++j) dc[j] = f[j];
    if (!cholesky_solve(jac, dc, nreaction)) return kSingular;
    T step = 1.;
    for (int i = 0; i < nspecies; ++i) {
      T dci = 0.;
      for (int j = 0; j < nreaction; ++j)
        dci += stoich[i * nreaction + j] * dc[j];
      if (dci < 0. && 0.99 * cur[i] / -dci < step) step = 0.99 * cur[i] / -dci;
    }
    for (int i = 0; i < nspecies; ++i) {
      T dci = 0.;
      for (int j = 0; j < nreaction; ++j)
        dci += stoich[i * nreaction + j] * dc[j];
      cur[i] += step * dci;
    }
    ++iters;
  }
  for (int i = 0; i < nspecies; ++i) c[i] = cur[i];
  return iters;
}

}  // namespace tv_detail

//! Scratch values (of T) one cell needs; up to kTVStack they live on the stack
constexpr int kTVStack = 96;

DISPATCH_MACRO inline int equilibrate_tv_scratch(int nspecies, int nreaction) {
  return nspecies + nreaction +
         (nreaction == 1 ? nspecies
                         : tv_detail::many_work_size(nspecies, nreaction));
}

//! Pool bytes per cell for the CUDA launch: 0 when the scratch fits the stack
template <typename T>
size_t equilibrate_tv_space(int nspecies, int nreaction) {
  int n = equilibrate_tv_scratch(nspecies, nreaction);
  return n <= kTVStack ? 0 : pool_allocation_bytes(n * sizeof(T));
}

/*!
 * \brief Equilibrium of gas-only reactions at given temperature and volume
 *
 * Solves sum_i nu_ij ln(c_i R T) = lnK_j(T) for every reaction j, with
 * c = c0 + S xi (nu = -stoich), lnK_j from the reaction's rate-constant through
 * the same eval_logsvp as equilibrate_tp. One reaction: the quadratic closed
 * form when it applies, else Newton safeguarded by bisection inside the
 * positivity bracket; several: one-reaction sweeps, then a Newton polish
 * (Cholesky). Per-cell conventions as in equilibrate_tp.
 *
 * \param[out] diag            diag[0] = iterations, or -(100 status + iter)
 * \param[in,out] conc         molar concentrations [mol/m^3], nspecies values,
 *                              updated in place; left untouched on failure
 * \param[in] temp             temperature [K]
 * \param[in] stoich           [nspecies x nreaction] stoichiometry, row-major
 * \param[in] nspecies         number of species
 * \param[in] nreaction        number of reactions
 * \param[in] ngas             number of gas species (the first ngas)
 * \param[in] logsvp_func      per-reaction named lnK functions (kind 0)
 * \param[in] svp_kind         per-reaction lnK kind (0 named, 1 ideal,
 *                              2 antoine)
 * \param[in] svp_params       per-reaction lnK parameters, KSVP_NPARAM each
 * \param[in] logsvp_eps       tolerance on |F_j| (ln units)
 * \param[in,out] max_iter     iteration cap in; iterations used out
 * \param[in] work             CUDA pool scratch (equilibrate_tv_space bytes)
 * \return 0 converged; 1 invalid input (non-positive or non-finite T,
 *         negative concentration, bad dimensions, a reacting condensed
 *         species); 2 empty positivity bracket (a needed species absent);
 *         3 singular Newton matrix; 20 no convergence
 */
template <typename T>
DISPATCH_MACRO int equilibrate_tv(T* diag, T* conc, T temp, T const* stoich,
                                  int nspecies, int nreaction, int ngas,
                                  user_func1 const* logsvp_func,
                                  int const* svp_kind, double const* svp_params,
                                  float logsvp_eps, int* max_iter,
                                  char* work = nullptr) {
  diag[0] = -100.;  // invalid input unless overwritten below
  if (!(temp > 0.) || !std::isfinite(temp)) return 1;
  if (nspecies <= 0 || nreaction <= 0 || ngas < 1 || ngas > nspecies) return 1;
  for (int i = 0; i < nspecies; ++i)
    if (!(conc[i] >= 0.) || !std::isfinite(conc[i])) return 1;
  if (!tv_detail::gas_only(stoich, nspecies, nreaction, ngas)) return 1;

  int need = equilibrate_tv_scratch(nspecies, nreaction);
  T stack_buf[kTVStack];
  T* buf = stack_buf;
  bool pooled = need > kTVStack;
  size_t mark = 0;
  if (pooled) {
    mark = pool_mark(work);
    buf = (T*)pmalloc(work, need * sizeof(T));
  }
  T* cout = buf;
  T* lnkc = cout + nspecies;
  T* scr = lnkc + nreaction;

  T log_RT = log(constants::Rgas * temp);
  for (int j = 0; j < nreaction; ++j) {
    T lnK = eval_logsvp(svp_kind[j], svp_params + j * KSVP_NPARAM,
                        logsvp_func[j], temp);
    lnkc[j] = tv_detail::log_kc<T>(lnK, stoich, nspecies, nreaction, j, log_RT);
  }

  T tol = logsvp_eps;
  int st =
      nreaction == 1
          ? tv_detail::one_reaction(conc, stoich, nspecies, nreaction, 0,
                                    lnkc[0], cout, scr, *max_iter, tol)
          : tv_detail::many_reactions(conc, stoich, nspecies, nreaction, lnkc,
                                      cout, scr, *max_iter, *max_iter, tol);
  int status = 0, n_iter = 0;
  if (st >= 0) {
    n_iter = st;
    for (int i = 0; i < nspecies; ++i) conc[i] = cout[i];
  } else if (st == tv_detail::kBadInput) {
    status = 1;
  } else if (st == tv_detail::kEmptyBracket) {
    status = 2;
  } else if (st == tv_detail::kSingular) {
    status = 3;
  } else {
    status = 20;
    n_iter = *max_iter;
  }
  diag[0] = status ? -(100. * status + n_iter) : n_iter;
  if (status == 0) *max_iter = n_iter;

  if (pooled) {
    pfree(buf);
    pool_rewind(work, mark);
  }
  return status;
}

}  // namespace kintera
