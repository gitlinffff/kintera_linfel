#pragma once

// torch
#include <ATen/ATen.h>
#include <ATen/native/DispatchStub.h>

// kintera
#include "nasa9_frozen.h"

namespace kintera {

//! one call of the frozen NASA-9 VT->U, VT->cv or PVT->S (nasa9_frozen.h)
struct Nasa9FrozenArgs {
  Nasa9Frozen kind;
  at::Tensor out;     //!< (n) contiguous
  at::Tensor ivol;    //!< (n, nsp) contiguous, kg/m^3
  at::Tensor temp;    //!< (n) contiguous, K
  at::Tensor pres;    //!< (n) contiguous, Pa (entropy only)
  at::Tensor inv_mu;  //!< (nsp) mol/kg, the cells' dtype and device
  at::Tensor rows;    //!< FP64 nasa9_row (rows first)
  at::Tensor fz;      //!< FP64 (nsp, kN9Fz) nasa9_fz
};

}  // namespace kintera

namespace at::native {

using nasa9_frozen_fn = void (*)(kintera::Nasa9FrozenArgs const& a);
DECLARE_DISPATCH(nasa9_frozen_fn, call_nasa9_frozen);

}  // namespace at::native
