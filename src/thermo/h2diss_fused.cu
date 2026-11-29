// torch
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

// kintera
#include "h2_dissociation_scalar.hpp"
#include "h2diss_fused.hpp"

namespace kintera {

namespace hs = h2diss_scalar;

// h2diss_scalar::speciate's cz = ntot / cc and U for VT->P and VT->U, with the
// divisions by T and by 3 and 5 turned into products with 1/T and 1/3, 1/5:
// fp64 division is slow on the GPU, and the result differs from the CPU path
// by round-off only (test_h2diss_fused_cuda.py: 1e-12).
template <bool needU>
__device__ inline void speciate_cz_U(double T, double cc, double nH, double nHe,
                                     double const* ab, double* cz, double* U) {
  int r = (T >= 1000.) ? 1 : 0;
  double const* aH2 = ab + r * 27 + 0 * 9;
  double const* aH = ab + r * 27 + 1 * 9;
  double const* aHe = ab + r * 27 + 2 * 9;
  const double lnT = log(T), iT = 1. / T, T2 = T * T, T3 = T2 * T, T4 = T3 * T;
  const double third = 1. / 3., fifth = 0.2;
  auto h = [&](double const* a) {
    return -a[0] * iT + a[1] * lnT + a[2] * T + a[3] * T2 * 0.5 +
           a[4] * T3 * third + a[5] * T4 * 0.25 + a[6] * (T4 * T) * fifth + a[7];
  };
  auto s = [&](double const* a) {
    return -a[0] * 0.5 * iT * iT - a[1] * iT + a[2] * lnT + a[3] * T +
           a[4] * T2 * 0.5 + a[5] * T3 * third + a[6] * T4 * 0.25 + a[8];
  };
  const double hH = h(aH), hH2 = h(aH2);
  const double lnKp = -(2.0 * (hH * iT - s(aH)) - (hH2 * iT - s(aH2)));
  const double Kp = exp(fmax(-700., fmin(700., lnKp)));
  const double Kc = Kp * h2diss_scalar::kP0 * iT * (1. / constants::Rgas);
  const double nHc = nH * cc;
  double H = 2.0 * nHc / (1.0 + sqrt(1.0 + 8.0 * nHc / Kc));
  H = fmin(nHc, fmax(0., H));
  const double H2 = (nHc - H) * 0.5, He = nHe * cc, icc = 1. / cc;
  *cz = (H + H2 + He) * icc;
  if (needU)
    *U = (H * (hH - T) + H2 * (hH2 - T) + He * (h(aHe) - T)) * icc;
}

// One thread per cell; every mode is one launch. The per-cell code is the CPU
// fused path's, line for line (thermo_y.cpp _intEng_to_temp_fused,
// _pres_to_temp_fused; eval_uhs.cpp h2diss_pack_fused and the quantities that
// wrap the hooks), with the module buffers read on the device.
template <H2dissFused kind>
__global__ void h2diss_fused_kernel(int64_t n, double* out,
                                    double const* rho, double const* x,
                                    double const* ab, double const* inv_mu,
                                    double const* u0, double const* cv0,
                                    double* seed, int* flag,
                                    int64_t* failures, double nH, double nHe,
                                    double e0, double u0c, double ftol, double gas_floor,
                                    int max_iter, int row, bool warm) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double Rgas = constants::Rgas;
  const double Tmax = hs::kTmax;  // a value: std::min takes references
  if constexpr (kind == H2dissFused::pack) {  // h2diss_pack_fused: rho is the conc
    auto r = hs::eval(x[i], rho[i], nH, nHe, ab, e0);
    out[5 * i + 0] = r.e_R;
    out[5 * i + 1] = r.cv_R;
    out[5 * i + 2] = r.cp_R;
    out[5 * i + 3] = r.cz;
    out[5 * i + 4] = r.cz_ddC;
    return;
  }
  if constexpr (kind == H2dissFused::entropy) {  // eval_entropy_R, one lumped species
    const double c = rho[i] * inv_mu[0];
    out[i] = hs::entropy_R(x[i], c, nH, nHe, ab) * Rgas * c;
    return;
  }
  if constexpr (kind == H2dissFused::pres || kind == H2dissFused::intEng) {
    // eval()'s cz = ntot / cc and e_R = U - e0 need only the speciation
    const double c = rho[i] * inv_mu[0];
    const double cc = std::max(c, 1e-30);
    double cz, U = 0.;
    speciate_cz_U<kind == H2dissFused::intEng>(x[i], cc, nH, nHe, ab, &cz, &U);
    if constexpr (kind == H2dissFused::pres)  // _temp_to_pres: R T (cz c)
      out[i] = Rgas * x[i] * (cz * c);
    else  // _intEng_vol: (e_R + u0c) R c
      out[i] = (((U - e0) + u0c) * Rgas) * c;
    return;
  }
  if constexpr (kind == H2dissFused::cv) {
    const double c = rho[i] * inv_mu[0];
    auto r = hs::eval(x[i], c, nH, nHe, ab, e0);
    if constexpr (kind == H2dissFused::pres)  // _temp_to_pres: R T (cz c)
      out[i] = Rgas * x[i] * (r.cz * c);
    else if constexpr (kind == H2dissFused::intEng)  // _intEng_vol: (e_R + u0c) R c
      out[i] = ((r.e_R + u0c) * Rgas) * c;
    else  // _cv_vol: cv_R R c
      out[i] = (r.cv_R * Rgas) * c;
    return;
  }
  bool ok = false;
  double Ti;
  if constexpr (kind == H2dissFused::vu_to_T) {  // _intEng_to_temp_fused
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
  // one instantiation per mode: each kernel carries only its own work
  auto launch = [&](auto kernel) {
    kernel<<<blocks, threads, 0, stream>>>(
        n, a.out.data_ptr<double>(), a.rho.data_ptr<double>(),
        a.x.data_ptr<double>(), a.ab.data_ptr<double>(), ptr(a.inv_mu),
        ptr(a.u0), ptr(a.cv0), solve ? a.seed.data_ptr<double>() : nullptr,
        solve ? a.flag.data_ptr<int>() : nullptr,
        solve ? a.failures.data_ptr<int64_t>() : nullptr, a.nH, a.nHe, a.e0,
        a.u0c, a.ftol, a.gas_floor, a.max_iter, a.row, a.warm);
  };
  switch (a.kind) {
    case H2dissFused::pres: launch(h2diss_fused_kernel<H2dissFused::pres>); break;
    case H2dissFused::intEng: launch(h2diss_fused_kernel<H2dissFused::intEng>); break;
    case H2dissFused::cv: launch(h2diss_fused_kernel<H2dissFused::cv>); break;
    case H2dissFused::entropy: launch(h2diss_fused_kernel<H2dissFused::entropy>); break;
    case H2dissFused::vu_to_T: launch(h2diss_fused_kernel<H2dissFused::vu_to_T>); break;
    case H2dissFused::pv_to_T: launch(h2diss_fused_kernel<H2dissFused::pv_to_T>); break;
    case H2dissFused::pack: launch(h2diss_fused_kernel<H2dissFused::pack>); break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace kintera

namespace at::native {

REGISTER_CUDA_DISPATCH(call_h2diss_fused, &kintera::call_h2diss_fused_cuda);

}  // namespace at::native
