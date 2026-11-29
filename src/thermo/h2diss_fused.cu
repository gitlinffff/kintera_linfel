// torch
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

// kintera
#include "h2_dissociation_scalar.hpp"
#include "h2diss_fused.hpp"

namespace kintera {

namespace hs = h2diss_scalar;

// One thread per cell; every mode is one launch. The per-cell code is the CPU
// fused path's, line for line (thermo_y.cpp _intEng_to_temp_fused,
// _pres_to_temp_fused; eval_uhs.cpp h2diss_pack_fused and the quantities that
// wrap the hooks), with the module buffers read on the device.
__global__ void h2diss_fused_kernel(H2dissFused kind, int64_t n, double* out,
                                    double const* rho, double const* x,
                                    double const* ab, double const* inv_mu,
                                    double const* u0, double const* cv0,
                                    double* seed, int* flag,
                                    int64_t* failures, double nH, double nHe,
                                    double u0c, double ftol, double gas_floor,
                                    int max_iter, int row, bool warm) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double Rgas = constants::Rgas;
  const double e0 = hs::e0_ref(nH, nHe, ab);
  const double Tmax = hs::kTmax;  // a value: std::min takes references
  if (kind == H2dissFused::pack) {  // h2diss_pack_fused: rho is the conc
    auto r = hs::eval(x[i], rho[i], nH, nHe, ab, e0);
    out[5 * i + 0] = r.e_R;
    out[5 * i + 1] = r.cv_R;
    out[5 * i + 2] = r.cp_R;
    out[5 * i + 3] = r.cz;
    out[5 * i + 4] = r.cz_ddC;
    return;
  }
  if (kind == H2dissFused::entropy) {  // eval_entropy_R, one lumped species
    const double c = rho[i] * inv_mu[0];
    out[i] = hs::entropy_R(x[i], c, nH, nHe, ab) * Rgas * c;
    return;
  }
  if (kind == H2dissFused::pres || kind == H2dissFused::intEng ||
      kind == H2dissFused::cv) {
    const double c = rho[i] * inv_mu[0];
    auto r = hs::eval(x[i], c, nH, nHe, ab, e0);
    if (kind == H2dissFused::pres)  // _temp_to_pres: R T (cz c)
      out[i] = Rgas * x[i] * (r.cz * c);
    else if (kind == H2dissFused::intEng)  // _intEng_vol: (e_R + u0c) R c
      out[i] = ((r.e_R + u0c) * Rgas) * c;
    else  // _cv_vol: cv_R R c
      out[i] = (r.cv_R * Rgas) * c;
    return;
  }
  bool ok = false;
  double Ti;
  if (kind == H2dissFused::vu_to_T) {  // _intEng_to_temp_fused
    constexpr double kTref = 300.0;
    const double rho_i = rho[i];
    const double c = rho_i * inv_mu[0];
    const double e_tgt = x[i];
    Ti = (e_tgt - rho_i * u0[0]) / (rho_i * cv0[0]);
    if (Ti <= 0.) Ti = kTref;
    Ti = std::min(Ti, Tmax);
    if (warm && hs::seed_ok(seed[i])) Ti = seed[i];
    hs::Bracket br;
    for (int it = 0; it < max_iter; ++it) {
      auto R = hs::eval(Ti, c, nH, nHe, ab, e0);
      const double u = (u0c + R.e_R) * Rgas;
      const double cv = R.cv_R * Rgas;
      const double Tnew = hs::bracketed_step(Ti, e_tgt - u * c, cv * c, br);
      const double conv = std::fabs(1.0 - Ti / Tnew);
      Ti = Tnew;
      if (conv < ftol) {
        ok = true;
        break;
      }
    }
  } else {  // _pres_to_temp_fused
    const double c = std::max(rho[i] * inv_mu[0], gas_floor);
    const double P = x[i];
    Ti = std::min(P / (c * Rgas), Tmax);
    if (warm && hs::seed_ok(seed[i])) Ti = seed[i];
    hs::Bracket br;
    for (int it = 0; it < max_iter; ++it) {
      auto R = hs::eval(Ti, c, nH, nHe, ab, e0);
      const double func = Ti * R.cz * c - P / Rgas;
      const double dfdT = std::sqrt((R.cp_R - R.cv_R) * (R.cz + c * R.cz_ddC)) * c;
      const double Tnew = hs::bracketed_step(Ti, -func, dfdT, br);
      const double conv = std::fabs(1.0 - Ti / Tnew);
      Ti = Tnew;
      if (conv < ftol) {
        ok = true;
        break;
      }
    }
  }
  out[i] = Ti;
  seed[i] = hs::seed_ok(Ti) ? Ti : NAN;
  // as the CPU path: one count per call in which some cell hit max_iter
  if (!ok && atomicCAS(flag, 0, 1) == 0)
    atomicAdd(reinterpret_cast<unsigned long long*>(failures + row), 1ull);
}

void call_h2diss_fused_cuda(H2dissFusedArgs const& a) {
  c10::cuda::CUDAGuard guard(a.out.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  int64_t n = a.x.numel();
  if (n == 0) return;
  bool solve = a.kind == H2dissFused::vu_to_T || a.kind == H2dissFused::pv_to_T;
  if (solve)  // a memset, not a kernel launch
    C10_CUDA_CHECK(cudaMemsetAsync(a.flag.data_ptr<int>(), 0, sizeof(int), stream));
  auto ptr = [](at::Tensor const& t) {
    return t.defined() ? t.data_ptr<double>() : nullptr;
  };
  constexpr int threads = 128;
  int64_t blocks = (n + threads - 1) / threads;
  h2diss_fused_kernel<<<blocks, threads, 0, stream>>>(
      a.kind, n, a.out.data_ptr<double>(), a.rho.data_ptr<double>(),
      a.x.data_ptr<double>(), a.ab.data_ptr<double>(), ptr(a.inv_mu),
      ptr(a.u0), ptr(a.cv0), solve ? a.seed.data_ptr<double>() : nullptr,
      solve ? a.flag.data_ptr<int>() : nullptr,
      solve ? a.failures.data_ptr<int64_t>() : nullptr, a.nH, a.nHe, a.u0c,
      a.ftol, a.gas_floor, a.max_iter, a.row, a.warm);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace kintera

namespace at::native {

REGISTER_CUDA_DISPATCH(call_h2diss_fused, &kintera::call_h2diss_fused_cuda);

}  // namespace at::native
