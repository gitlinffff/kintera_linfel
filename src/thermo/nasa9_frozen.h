#pragma once

// C/C++
#include <cmath>

// base
#include <configure.h>

// kintera
#include <kintera/constants.h>

#include "nasa9_table.h"

namespace kintera {

// Frozen-composition VT->U, VT->cv and PVT->S of a use-nasa9-cp card, one cell
// at a time (CPU loop or one CUDA thread per cell). The same definitions as
// the eval_nasa9 torch chains of eval_uhs.cpp, with cp held at its end value
// outside [kN9TabLo, kN9TabHi]. Per species, the thermo table holds the NASA-9
// row (nasa9_row, nasa9_table.h) and kN9Fz host-computed constants
// (nasa9_fz): {uref + T0 cref, h(T0)/R, sref + (cref + 1) ln T0 - s(T0)/R,
// uref, cref, sref}; a species without NASA-9 data has Tmid 0 in its row.
constexpr int kN9Fz = 6;
constexpr double kN9T0 = 300.;  // == kNasa9Tref
enum class Nasa9Frozen : int { intEng = 0, cv = 1, entropy = 2 };

//! h/R, cp/R and s/R of one NASA-9 row at T; outside the fit range h grows as
//! cp (T - Tc) and s as cp ln(T / Tc) from the nearer end Tc
DISPATCH_MACRO inline void nasa9_h_cp_s(double const* row, double T, double* h,
                                        double* cp, double* s) {
  double Tc = T < kN9TabLo ? kN9TabLo : (T > kN9TabHi ? kN9TabHi : T);
  double const* a = Tc < row[18] ? row : row + 9;
  double lnT = log(Tc), T2 = Tc * Tc, T3 = T2 * Tc, T4 = T3 * Tc;
  *cp = a[0] / T2 + a[1] / Tc + a[2] + a[3] * Tc + a[4] * T2 + a[5] * T3 +
        a[6] * T4;
  *h = -a[0] / Tc + a[1] * lnT + a[2] * Tc + a[3] * T2 / 2 + a[4] * T3 / 3 +
       a[5] * T4 / 4 + a[6] * (T4 * Tc) / 5 + a[7] + *cp * (T - Tc);
  if (s != nullptr)
    *s = -a[0] / (2 * T2) - a[1] / Tc + a[2] * lnT + a[3] * Tc + a[4] * T2 / 2 +
         a[5] * T3 / 3 + a[6] * T4 / 4 + a[8] + *cp * log(T / Tc);
}

//! one cell: U [J/m^3], cv [J/(m^3 K)] or S [J/(m^3 K)] from the species
//! densities ivol [kg/m^3] (nsp, contiguous), T [K] and, for S, P [Pa]
template <typename T>
DISPATCH_MACRO T nasa9_frozen_cell(Nasa9Frozen kind, T const* ivol, T temp,
                                   T pres, int nsp, T const* inv_mu,
                                   double const* rows, double const* fz) {
  const double R = constants::Rgas, t = temp;
  double ctot = 0.;
  if (kind == Nasa9Frozen::entropy)
    for (int i = 0; i < nsp; ++i) ctot += ivol[i] * inv_mu[i];
  double sum = 0.;
  for (int i = 0; i < nsp; ++i) {
    const double c = ivol[i] * inv_mu[i];
    double const* row = rows + kN9Row * i;
    double const* k = fz + kN9Fz * i;
    const bool on = row[18] > 0.;
    double h = 0., cp = 0., s = 0.;
    if (on)
      nasa9_h_cp_s(row, t, &h, &cp,
                   kind == Nasa9Frozen::entropy ? &s : nullptr);
    if (kind == Nasa9Frozen::intEng) {
      double u = on ? k[0] + ((h - k[1]) - (t - kN9T0)) : k[3] + t * k[4];
      sum += u * R * c;
    } else if (kind == Nasa9Frozen::cv) {
      sum += (on ? cp - 1. : k[4]) * R * c;
    } else {
      double x = c / ctot;
      double si = (on ? k[2] + s : k[5] + (k[4] + 1.) * log(t)) - log(pres) -
                  log(x > 1e-300 ? x : 1e-300);
      sum += si * R * c;
    }
  }
  return sum;
}

}  // namespace kintera
