#pragma once

// torch
#include <ATen/ATen.h>
#include <ATen/native/DispatchStub.h>

namespace kintera {

//! The CUDA fp64 fused path of the lumped H2 <=> 2H species (fused-h2diss on a
//! CUDA card): one kernel launch per call over the cells, no host read, the
//! warm-start seeds on the device. Same per-cell math as the CPU fused path
//! (h2_dissociation_scalar.hpp, thermo_y.cpp _*_fused, eval_uhs.cpp
//! h2diss_pack_fused), so CUDA agrees with it to round-off.
enum class H2dissFused : int {
  pres = 0,     //!< VT->P  [Pa]           x = T
  intEng = 1,   //!< VT->U  [J/m^3]        x = T
  cv = 2,       //!< VT->cv [J/(m^3 K)]    x = T
  entropy = 3,  //!< PVT->S [J/(m^3 K)]    x = T
  vu_to_T = 4,  //!< VU->T  [K]            x = intEng [J/m^3]
  pv_to_T = 5,  //!< PV->T  [K]            x = P [Pa]
  pack = 6      //!< (..., 5) {e_R, cv_R, cp_R, cz, cz_ddC}, x = T, rho = c
};

struct H2dissFusedArgs {
  H2dissFused kind;
  at::Tensor out;  //!< (n) contiguous fp64, (n, 5) for pack
  at::Tensor rho;  //!< (n) lumped-species density [kg/m^3]; conc for pack
  at::Tensor x;    //!< (n) see H2dissFused
  at::Tensor ab;   //!< (2, 3, 9) NASA-9 block (h2diss_coeffs_cached)
  //! module buffers (device): inv_mu [mol/kg], u0 [J/kg], cv0 [J/(kg K)]
  at::Tensor inv_mu, u0, cv0;
  at::Tensor seed;      //!< (n) warm_vu / warm_pv, read if `warm`, written
  at::Tensor flag;      //!< int32 scratch: one failure count per call
  at::Tensor failures;  //!< int64 (3) ThermoY::failures(), row `row`
  //! e0: h2diss_scalar::e0_ref, computed once on the host as the CPU path does
  double nH = 0., nHe = 0., e0 = 0., u0c = 0., ftol = 0., gas_floor = 0.;
  int max_iter = 0, row = 0;
  bool warm = false;
};

}  // namespace kintera

namespace at::native {

using h2diss_fused_fn = void (*)(kintera::H2dissFusedArgs const& a);
DECLARE_DISPATCH(h2diss_fused_fn, call_h2diss_fused);

}  // namespace at::native
