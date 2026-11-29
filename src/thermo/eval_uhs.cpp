// kintera
#include "eval_uhs.hpp"

#include <ATen/Parallel.h>  // at::parallel_for (fused h2diss fast path)

#include <kintera/utils/utils_dispatch.hpp>
#include <map>
#include <mutex>

#include "h2_dissociation.hpp"
#include "h2_dissociation_scalar.hpp"  // fused per-cell fast path
#include "h2_rotation.h"
#include "h2diss_fused.hpp"  // CUDA fused path
#include "log_svp.hpp"
#include "thermo.hpp"

namespace kintera {

namespace {
// ---- NASA-9 thermo (opt-in: SpeciesThermo.use_nasa9_cp) ----
// T-dependent cp/cv/internal-energy for species that carry NASA-9 data (e.g. H2
// rotational/vibrational), leaving species without NASA-9 data (lumped "dry",
// condensates) exactly on the constant-cref_R baseline.
//   cp/R = a0/T^2 + a1/T + a2 + a3 T + a4 T^2 + a5 T^3 + a6 T^4
//   h/R  = -a0/T + a1 lnT + a2 T + a3 T^2/2 + a4 T^3/3 + a5 T^4/4 + a6 T^5/5 +
//   a7  (a7=b1; H continuous at Tmid)
// Internal energy e/R = h/R - T (ideal gas); the deviation (h(T)-h(T0)) -
// (T-T0) is referenced to T0 so the NASA-9 and constant-cv thermo coincide at
// T0 (continuity; preserves uref_R/sref_R latent-heat references).

inline torch::Tensor nasa9_cp_R(torch::Tensor const& a,
                                torch::Tensor const& T) {
  return a.select(-1, 0) * T.pow(-2) + a.select(-1, 1) / T + a.select(-1, 2) +
         a.select(-1, 3) * T + a.select(-1, 4) * T.pow(2) +
         a.select(-1, 5) * T.pow(3) + a.select(-1, 6) * T.pow(4);
}
inline torch::Tensor nasa9_h_R(torch::Tensor const& a, torch::Tensor const& T) {
  return -a.select(-1, 0) / T + a.select(-1, 1) * T.log() +
         a.select(-1, 2) * T + a.select(-1, 3) * T.pow(2) / 2 +
         a.select(-1, 4) * T.pow(3) / 3 + a.select(-1, 5) * T.pow(4) / 4 +
         a.select(-1, 6) * T.pow(5) / 5 + a.select(-1, 7);
}
// NASA-9 s/R; a8 is the entropy constant
inline torch::Tensor nasa9_s_R(torch::Tensor const& a, torch::Tensor const& T) {
  return -a.select(-1, 0) * T.pow(-2) / 2 - a.select(-1, 1) / T +
         a.select(-1, 2) * T.log() + a.select(-1, 3) * T +
         a.select(-1, 4) * T.pow(2) / 2 + a.select(-1, 5) * T.pow(3) / 3 +
         a.select(-1, 6) * T.pow(4) / 4 + a.select(-1, 8);
}

struct Nasa9Thermo {
  torch::Tensor cp_R;  // (..., nsp) NASA-9 cp/R
  torch::Tensor e_R;   // (..., nsp) internal-energy/R deviation: (h(T)-h(T0)) -
                       // (T-T0)   [0 at T0]
  torch::Tensor s_R;   // (..., nsp) entropy/R deviation: s(T)-s(T0) [0 at T0]
  torch::Tensor mask;  // (nsp,) bool: species carries NASA-9 data
};

inline Nasa9Thermo eval_nasa9(torch::Tensor temp, SpeciesThermo const& op,
                              int nsp) {
  auto o = temp.options();
  auto t = tables_for(op, temp);
  auto alow = t->nasa9_low.narrow(0, 0, nsp);                     // (nsp,9)
  auto ahigh = t->nasa9_high.narrow(0, 0, nsp);                   // (nsp,9)
  auto Tmid = t->nasa9_Tmid.narrow(0, 0, nsp);                    // (nsp,)
  auto mask = (alow.abs().sum(-1) + ahigh.abs().sum(-1)) > 0;     // (nsp,)
  auto Tb = temp.unsqueeze(-1);                                   // (...,1)
  auto a = torch::where((Tb < Tmid).unsqueeze(-1), alow, ahigh);  // (...,nsp,9)
  auto a0 =
      torch::where((kNasa9Tref < Tmid).unsqueeze(-1), alow, ahigh);  // (nsp,9)
  auto T0 = torch::full({1}, kNasa9Tref, o);
  auto cp = nasa9_cp_R(a, Tb);
  auto e = (nasa9_h_R(a, Tb) - nasa9_h_R(a0, T0)) - (Tb - kNasa9Tref);
  auto s = nasa9_s_R(a, Tb) - nasa9_s_R(a0, T0);
  return {cp, e, s, mask};
}

inline bool nasa9_on(SpeciesThermo const& op) {
  return op->use_nasa9_cp() && op->has_nasa9();
}

// use_h2_cp: the h2_rotation.h rigid-rotor kernels on the H2 column only
struct H2Thermo {
  torch::Tensor cp_R;  // (..., nsp), H2 column = cp/R
  torch::Tensor e_R;   // (..., nsp), H2 column = (e(T)-e(T0))/R   [0 at T0]
  torch::Tensor s_R;   // (..., nsp), H2 column = (s(T)-s(T0))/R   [0 at T0]
  torch::Tensor mask;  // (nsp,) bool, true only at the H2 species
};

inline H2Thermo eval_h2cp(torch::Tensor temp, SpeciesThermo const& op,
                          int nsp) {
  auto t = tables_for(op, temp);  // only the H2 column is used: the mask
  auto shp = temp.sizes().vec();
  shp.push_back(nsp);
  auto conc = torch::zeros(shp, temp.options());
  auto eval = [&](FuncTable const& funcs) {
    auto out = torch::zeros_like(conc);
    auto iter = at::TensorIteratorConfig()
                    .resize_outputs(false)
                    .check_all_same_dtype(true)
                    .declare_static_shape(shp, /*squash_dim=*/{temp.dim()})
                    .add_output(out)
                    .add_owned_input(temp.unsqueeze(-1))
                    .add_input(conc)
                    .build();
    at::native::call_func2(out.device().type(), iter, funcs.narrow(0, 0, nsp));
    return out;
  };
  return {eval(t->intEng_extra_ddT) + 1., eval(t->intEng_extra),
          eval(t->h2_entropy), t->h2_mask.narrow(0, 0, nsp)};
}

inline bool h2_on(SpeciesThermo const& op) { return op->use_h2_cp(); }

// gas entropy T part: cp ln T, or cp ln T0 + s(T) - s(T0) under the flags
inline torch::Tensor gas_entropy_T_R(torch::Tensor temp,
                                     torch::Tensor const& cp_gas_R,
                                     SpeciesThermo const& op) {
  int ngas = cp_gas_R.size(0);
  auto result = temp.log().unsqueeze(-1) * cp_gas_R;
  if (nasa9_on(op)) {
    auto n9 = eval_nasa9(temp, op, ngas);
    result =
        torch::where(n9.mask, cp_gas_R * std::log(kNasa9Tref) + n9.s_R, result);
  }
  if (h2_on(op)) {
    auto h2 = eval_h2cp(temp, op, ngas);
    result =
        torch::where(h2.mask, cp_gas_R * std::log(kNasa9Tref) + h2.s_R, result);
  }
  return result;
}

// ---- H2 <-> 2H equilibrium on ONE lumped H/He species (opt-in:
// use_h2_dissociation) ---- Resolves the equilibrium internally at (T, c): no
// advected H, no chemistry operator, no stiff solve. Supplies cz / e / cv / cp
// all from the SAME speciation (see thermo/h2_dissociation.hpp).
inline bool h2diss_on(SpeciesThermo const& op) {
  return op->use_h2_dissociation() && op->h2_diss_nH() > 0.;
}

inline torch::Tensor h2diss_coeffs_for(torch::Tensor const& temp) {
  return h2diss_coeffs_cached(temp);
}

}  // namespace

// The H2/H/He NASA-9 coefficients are universal constants; fetching them
// rebuilds tensors and (on CUDA) copies host->device. This sits inside the
// P->T / U->T Newton loops, so cache one CONTIGUOUS tensor per device+dtype.
// Shared by the torch path (eval_h2diss), the fused hook fast paths, and the
// fused Newton kernels in thermo_y.cpp (hence public).
torch::Tensor h2diss_coeffs_cached(torch::Tensor const& temp) {
  static std::mutex h2diss_mtx;
  static std::map<std::string, torch::Tensor> h2diss_coeffs;
  std::lock_guard<std::mutex> lock(h2diss_mtx);
  auto key = temp.device().str() + "/" +
             std::string(c10::toString(temp.scalar_type()));
  auto it = h2diss_coeffs.find(key);
  if (it == h2diss_coeffs.end()) {
    it = h2diss_coeffs
             .emplace(key,
                      nasa9_coeffs_by_name({"H2", "H", "He"}, temp.options())
                          .contiguous())
             .first;
  }
  return it->second;
}

namespace {  // re-enter file-local scope for the remaining helpers

//! (...) -> the lumped species' concentration column, and a (nsp,) bool mask
//! selecting it.
inline std::pair<h2diss::Result, torch::Tensor> eval_h2diss(
    torch::Tensor temp, torch::Tensor conc, SpeciesThermo const& op, int nsp) {
  int id = op->h2_diss_id();
  TORCH_CHECK(id >= 0 && id < nsp, "h2_diss_id out of range: ", id);
  auto ab = h2diss_coeffs_for(temp);
  auto c = conc.select(-1, id);
  auto r = h2diss::eval(temp, c, op->h2_diss_nH(), op->h2_diss_nHe(), ab);
  auto mask = torch::zeros({nsp}, temp.options().dtype(torch::kBool));
  mask[id] = true;
  return {r, mask};
}

// ---- Fused scalar fast path for the five h2diss eval_* hooks ----
// Each torch branch below is a ~100-op chain that re-evaluates the FULL
// dissociation state to keep one field, and a host code calls these hooks
// on every face of every step. The fast path runs the whole evaluation as ONE
// at::parallel_for launch over cells via the oracle-gated scalar transcription
// (h2_dissociation_scalar.hpp) and returns the requested field. Preconditions
// are shared with ThermoYImpl's fused Newton kernels through this predicate:
// single lumped gas species at id 0, no clouds, CPU, fp64, flag ON (default OFF
// -> torch chains stay the oracle).
}  // namespace

bool h2diss_fused_ok(SpeciesThermo const& op, torch::Tensor const& temp,
                     torch::Tensor const& conc) {
  // A registered czh() user function would compose a non-ideal Z with the
  // chemical Z (see eval_czh); the fast path assumes Z_nonideal == 1, so
  // REQUIRE czh unregistered rather than assume it.
  for (auto const& f : op->czh()) {
    if (!f.empty()) return false;
  }
  return h2diss_on(op) && op->fused_h2diss() && op->h2_diss_id() == 0 &&
         op->vapor_ids().size() == 1 && op->cloud_ids().size() == 0 &&
         conc.size(-1) == 1 && temp.is_cpu() &&
         temp.scalar_type() == torch::kFloat64;
}

double h2diss_e0_host(double nH, double nHe) {
  // the host copy of the same coefficient block: no device read
  auto ab = h2diss_coeffs_cached(torch::empty({0}, torch::kFloat64));
  return h2diss_scalar::e0_ref(nH, nHe, ab.data_ptr<double>());
}

bool h2diss_fused_cuda_ok(SpeciesThermo const& op, torch::Tensor const& temp,
                          torch::Tensor const& conc) {
  for (auto const& f : op->czh()) {
    if (!f.empty()) return false;
  }
  return h2diss_on(op) && op->fused_h2diss() && op->h2_diss_id() == 0 &&
         op->vapor_ids().size() == 1 && op->cloud_ids().size() == 0 &&
         conc.size(-1) == 1 && temp.is_cuda() &&
         temp.scalar_type() == torch::kFloat64;
}

torch::Tensor h2diss_pack_cuda(torch::Tensor const& temp,
                               torch::Tensor const& conc,
                               SpeciesThermo const& op) {
  auto vec = temp.sizes().vec();
  vec.push_back(5);
  H2dissFusedArgs a;
  a.kind = H2dissFused::pack;
  a.out = torch::empty(vec, temp.options());
  a.rho = conc.select(-1, 0).contiguous();
  a.x = temp.contiguous();
  a.ab = h2diss_coeffs_cached(temp);
  a.nH = op->h2_diss_nH(), a.nHe = op->h2_diss_nHe();
  a.e0 = h2diss_e0_host(a.nH, a.nHe);
  at::native::call_h2diss_fused(temp.device().type(), a);
  return a.out;
}

namespace {

//! One launch -> (..., 5) = [e_R, cv_R, cp_R, cz, cz_ddC] per cell.
torch::Tensor h2diss_pack_fused(torch::Tensor const& temp,
                                torch::Tensor const& conc,
                                SpeciesThermo const& op) {
  auto ab_t = h2diss_coeffs_for(temp);
  const double* ab = ab_t.data_ptr<double>();
  const double nH = op->h2_diss_nH();
  const double nHe = op->h2_diss_nHe();

  auto T = temp.contiguous();
  auto c = conc.select(-1, 0).contiguous();
  auto vec = temp.sizes().vec();
  vec.push_back(5);
  auto out = torch::empty(vec, temp.options());

  const double* Tp = T.data_ptr<double>();
  const double* cp = c.data_ptr<double>();
  double* o = out.data_ptr<double>();
  const int64_t n = T.numel();
  // T0-reference hoist (model constant; see h2_dissociation_scalar.hpp)
  const double e0 = h2diss_scalar::e0_ref(nH, nHe, ab);

  at::parallel_for(0, n, /*grain_size=*/512, [&](int64_t lo, int64_t hi) {
    for (int64_t i = lo; i < hi; ++i) {
      auto r = h2diss_scalar::eval(Tp[i], cp[i], nH, nHe, ab, e0);
      o[5 * i + 0] = r.e_R;
      o[5 * i + 1] = r.cv_R;
      o[5 * i + 2] = r.cp_R;
      o[5 * i + 3] = r.cz;
      o[5 * i + 4] = r.cz_ddC;
    }
  });
  return out;
}

//! One launch -> (...) cz (field 3) or e_R (field 0) per cell: eval()'s
//! cz = ntot / cc and e_R = U - e0 from the speciation alone, without the
//! derivatives the other fields need (same expressions, same bits).
torch::Tensor h2diss_field_fused(torch::Tensor const& temp,
                                 torch::Tensor const& conc,
                                 SpeciesThermo const& op, int field) {
  auto ab_t = h2diss_coeffs_for(temp);
  const double* ab = ab_t.data_ptr<double>();
  const double nH = op->h2_diss_nH();
  const double nHe = op->h2_diss_nHe();

  auto T = temp.contiguous();
  auto c = conc.select(-1, 0).contiguous();
  auto out = torch::empty(temp.sizes(), temp.options());

  const double* Tp = T.data_ptr<double>();
  const double* cp = c.data_ptr<double>();
  double* o = out.data_ptr<double>();
  const int64_t n = T.numel();
  const double e0 = h2diss_scalar::e0_ref(nH, nHe, ab);

  at::parallel_for(0, n, /*grain_size=*/512, [&](int64_t lo, int64_t hi) {
    for (int64_t i = lo; i < hi; ++i) {
      double cc = std::max(cp[i], 1e-30);
      auto s = h2diss_scalar::speciate(Tp[i], cc, nH, nHe, ab);
      o[i] = field == 3 ? s.ntot / cc : s.U - e0;
    }
  });
  return out;
}

// With H2 dissociation a gas partial pressure is c_j R T, not P x_j, and the
// lumped species carries the entropy of its H2/H/He mixture.
void h2diss_entropy(torch::Tensor& entropy_R, torch::Tensor const& temp,
                    torch::Tensor const& pres, torch::Tensor const& conc_gas,
                    SpeciesThermo const& op) {
  if (!h2diss_on(op)) return;
  auto x = (conc_gas / conc_gas.sum(-1, /*keepdim=*/true)).clamp_min(1e-300);
  auto p = (conc_gas * constants::Rgas * temp.unsqueeze(-1)).clamp_min(1e-300);
  entropy_R.narrow(-1, 0, conc_gas.size(-1)) +=
      (pres.unsqueeze(-1) * x).log() - p.log();
  int id = op->h2_diss_id();
  entropy_R.select(-1, id) =
      h2diss::entropy_R(temp, conc_gas.select(-1, id), op->h2_diss_nH(),
                        op->h2_diss_nHe(), h2diss_coeffs_for(temp));
}

}  // namespace

torch::Tensor eval_cv_R(torch::Tensor temp, torch::Tensor conc,
                        SpeciesThermo const& op) {
  if (h2diss_fused_ok(op, temp, conc)) {  // reacting cv, one launch
    return h2diss_pack_fused(temp, conc, op).select(-1, 1).unsqueeze(-1);
  }
  if (h2diss_fused_cuda_ok(op, temp, conc)) {
    return h2diss_pack_cuda(temp, conc, op).select(-1, 1).unsqueeze(-1);
  }
  auto cv_R_extra = torch::zeros_like(conc);

  // bundle iterator
  auto iter = at::TensorIteratorConfig()
                  .resize_outputs(false)
                  .check_all_same_dtype(true)
                  .declare_static_shape(cv_R_extra.sizes(),
                                        /*squash_dim=*/{conc.dim() - 1})
                  .add_output(cv_R_extra)
                  .add_owned_input(temp.unsqueeze(-1))
                  .add_input(conc)
                  .build();

  // call the evaluation function
  auto t = tables_for(op, temp);
  at::native::call_func2(cv_R_extra.device().type(), iter, t->intEng_extra_ddT);

  auto cref_R = t->cref_R.narrow(0, 0, conc.size(-1));
  auto cv_R = cv_R_extra + cref_R;
  if (nasa9_on(op)) {
    auto n9 = eval_nasa9(temp, op, conc.size(-1));
    cv_R = torch::where(n9.mask, n9.cp_R - 1.0, cv_R);  // ideal gas cv = cp - R
  }
  if (h2_on(op)) {
    auto h2 = eval_h2cp(temp, op, conc.size(-1));
    cv_R = torch::where(h2.mask, h2.cp_R - 1.0, cv_R);
  }
  if (h2diss_on(
          op)) {  // reacting cv: NOT cp - R (the composition shifts with T)
    auto [r, mask] = eval_h2diss(temp, conc, op, conc.size(-1));
    cv_R = torch::where(mask, r.cv_R.unsqueeze(-1).expand_as(cv_R), cv_R);
  }
  return cv_R;
}

torch::Tensor eval_cp_R(torch::Tensor temp, torch::Tensor conc,
                        SpeciesThermo const& op) {
  if (h2diss_fused_ok(op, temp, conc)) {  // reacting-gas Mayer cp, one launch
    return h2diss_pack_fused(temp, conc, op).select(-1, 2).unsqueeze(-1);
  }
  if (h2diss_fused_cuda_ok(op, temp, conc)) {
    return h2diss_pack_cuda(temp, conc, op).select(-1, 2).unsqueeze(-1);
  }
  auto cp_R_extra = torch::zeros_like(conc);

  // bundle iterator
  auto iter = at::TensorIteratorConfig()
                  .resize_outputs(false)
                  .check_all_same_dtype(true)
                  .declare_static_shape(cp_R_extra.sizes(),
                                        /*squash_dim=*/{conc.dim() - 1})
                  .add_output(cp_R_extra)
                  .add_owned_input(temp.unsqueeze(-1))
                  .add_input(conc)
                  .build();

  // call the evaluation function
  auto t = tables_for(op, temp);
  at::native::call_func2(cp_R_extra.device().type(), iter, t->cp_R_extra);

  auto cref_R = t->cref_R.narrow(0, 0, conc.size(-1)).clone();  // += below
  cref_R.narrow(-1, 0, op->vapor_ids().size()) += 1;
  auto cp_R = cp_R_extra + cref_R;
  if (nasa9_on(op)) {
    auto n9 = eval_nasa9(temp, op, conc.size(-1));
    cp_R = torch::where(n9.mask, n9.cp_R, cp_R);
  }
  if (h2_on(op)) {
    auto h2 = eval_h2cp(temp, op, conc.size(-1));
    cp_R = torch::where(h2.mask, h2.cp_R, cp_R);
  }
  if (h2diss_on(op)) {  // exact reacting-gas Mayer relation, not cv + R
    auto [r, mask] = eval_h2diss(temp, conc, op, conc.size(-1));
    cp_R = torch::where(mask, r.cp_R.unsqueeze(-1).expand_as(cp_R), cp_R);
  }
  return cp_R;
}

torch::Tensor eval_czh(torch::Tensor temp, torch::Tensor conc,
                       SpeciesThermo const& op) {
  if (h2diss_fused_ok(op, temp, conc)) {
    // Z_total = Z_chem * Z_nonideal; czh() is unregistered on this fast path
    // (h2diss_fused_ok requires it unregistered) => Z_nonideal == 1.
    return h2diss_field_fused(temp, conc, op, 3).unsqueeze(-1);
  }
  if (h2diss_fused_cuda_ok(op, temp, conc)) {
    return h2diss_pack_cuda(temp, conc, op).select(-1, 3).unsqueeze(-1);
  }
  auto cz = torch::zeros_like(conc);
  cz.narrow(-1, 0, op->vapor_ids().size()) = 1.;

  // bundle iterator
  auto iter = at::TensorIteratorConfig()
                  .resize_outputs(false)
                  .check_all_same_dtype(true)
                  .declare_static_shape(cz.sizes(),
                                        /*squash_dim=*/{conc.dim() - 1})
                  .add_output(cz)
                  .add_owned_input(temp.unsqueeze(-1))
                  .add_input(conc)
                  .build();

  // call the evaluation function
  at::native::call_func2(cz.device().type(), iter, tables_for(op, temp)->czh);

  if (h2diss_on(op)) {
    // Dissociation MAKES particles, so its contribution to the compressibility
    // factor is Z_chem = n_tot/c > 1 (this is the delta term that carries ~12%
    // of grad_ad). COMPOSE with whatever czh() returned (a real-gas / non-ideal
    // Z) rather than overwrite it:
    //     Z_total = Z_chem * Z_nonideal
    // Today czh() is unregistered => Z_nonideal == 1 and this is a no-op, but
    // it means a future non-ideal Z and this chemical Z stack correctly instead
    // of one silently clobbering the other.
    auto [r, mask] = eval_h2diss(temp, conc, op, conc.size(-1));
    cz = torch::where(mask, r.cz.unsqueeze(-1) * cz, cz);
  }
  return cz;
}

torch::Tensor eval_czh_ddC(torch::Tensor temp, torch::Tensor conc,
                           SpeciesThermo const& op) {
  if (h2diss_fused_ok(op, temp, conc)) {
    // product rule collapses: Z_nonideal == 1 (czh unregistered, checked) and
    // its ddC == 0, so d(Z_total)/dc = dcz_dc.
    return h2diss_pack_fused(temp, conc, op).select(-1, 4).unsqueeze(-1);
  }
  if (h2diss_fused_cuda_ok(op, temp, conc)) {
    return h2diss_pack_cuda(temp, conc, op).select(-1, 4).unsqueeze(-1);
  }
  auto cz_ddC = torch::zeros_like(conc);

  // bundle iterator
  auto iter = at::TensorIteratorConfig()
                  .resize_outputs(false)
                  .check_all_same_dtype(true)
                  .declare_static_shape(cz_ddC.sizes(),
                                        /*squash_dim=*/{conc.dim() - 1})
                  .add_output(cz_ddC)
                  .add_owned_input(temp.unsqueeze(-1))
                  .add_input(conc)
                  .build();

  // call the evaluation function
  at::native::call_func2(cz_ddC.device().type(), iter,
                         tables_for(op, temp)->czh_ddC);

  if (h2diss_on(op)) {
    // product rule for Z_total = Z_chem * Z_nonideal (see eval_czh)
    auto [r, mask] = eval_h2diss(temp, conc, op, conc.size(-1));
    // Z_nonideal ALONE (not eval_czh, which now already carries Z_chem -> would
    // double-count). It is exactly what eval_czh initialises before the h2diss
    // factor: 1 for gas, 0 for clouds, as modified by any registered czh()
    // function.
    auto zni = torch::zeros_like(conc);
    zni.narrow(-1, 0, op->vapor_ids().size()) = 1.;
    auto it2 =
        at::TensorIteratorConfig()
            .resize_outputs(false)
            .check_all_same_dtype(true)
            .declare_static_shape(zni.sizes(), /*squash_dim=*/{conc.dim() - 1})
            .add_output(zni)
            .add_owned_input(temp.unsqueeze(-1))
            .add_input(conc)
            .build();
    at::native::call_func2(zni.device().type(), it2, tables_for(op, temp)->czh);
    auto d = r.cz_ddC.unsqueeze(-1) * zni + r.cz.unsqueeze(-1) * cz_ddC;
    cz_ddC = torch::where(mask, d, cz_ddC);
  }
  return cz_ddC;
}

torch::Tensor eval_intEng_R(torch::Tensor temp, torch::Tensor conc,
                            SpeciesThermo const& op) {
  if (h2diss_fused_ok(op, temp, conc)) {
    // matches the torch h2diss branch below: uref + T0*cref + e_R (e_R == 0 at
    // T0 = kNasa9Tref; uref_R already offset to T=0 by ThermoY::reset).
    const double u0c = op->uref_R()[0] + kNasa9Tref * op->cref_R()[0];
    return (h2diss_field_fused(temp, conc, op, 0) + u0c).unsqueeze(-1);
  }
  if (h2diss_fused_cuda_ok(op, temp, conc)) {
    const double u0c = op->uref_R()[0] + kNasa9Tref * op->cref_R()[0];
    return (h2diss_pack_cuda(temp, conc, op).select(-1, 0) + u0c).unsqueeze(-1);
  }
  auto intEng_R_extra = torch::zeros_like(conc);

  // bundle iterator
  auto iter = at::TensorIteratorConfig()
                  .resize_outputs(false)
                  .check_all_same_dtype(true)
                  .declare_static_shape(intEng_R_extra.sizes(),
                                        /*squash_dim=*/{conc.dim() - 1})
                  .add_output(intEng_R_extra)
                  .add_owned_input(temp.unsqueeze(-1))
                  .add_input(conc)
                  .build();

  // call the evaluation function
  auto t = tables_for(op, temp);
  at::native::call_func2(intEng_R_extra.device().type(), iter, t->intEng_extra);

  auto const &cref_R = t->cref_R, &uref_R = t->uref_R;

  auto result = uref_R + temp.unsqueeze(-1) * cref_R + intEng_R_extra;
  if (nasa9_on(op)) {
    auto n9 = eval_nasa9(temp, op, conc.size(-1));
    // NASA-9 internal energy referenced to T0: uref + T0*cref + (h(T)-h(T0)) -
    // (T-T0)
    auto intEng_nasa = uref_R + kNasa9Tref * cref_R + n9.e_R;
    result = torch::where(n9.mask, intEng_nasa, result);
  }
  if (h2_on(op)) {
    auto h2 = eval_h2cp(temp, op, conc.size(-1));
    auto intEng_h2 = uref_R + kNasa9Tref * cref_R + h2.e_R;
    result = torch::where(h2.mask, intEng_h2, result);
  }
  if (h2diss_on(op)) {  // e_R carries the 436 kJ/mol dissociation energy
                        // (NASA-9 h is absolute)
    auto [r, mask] = eval_h2diss(temp, conc, op, conc.size(-1));
    auto intEng_d = uref_R + kNasa9Tref * cref_R + r.e_R.unsqueeze(-1);
    result = torch::where(mask, intEng_d.expand_as(result), result);
  }
  return result;
}

torch::Tensor eval_entropy_R(torch::Tensor temp, torch::Tensor pres,
                             torch::Tensor conc, torch::Tensor stoich,
                             ThermoOptions const& op) {
  int ngas = op->vapor_ids().size();
  int ncloud = op->cloud_ids().size();

  // check dimension consistency
  TORCH_CHECK(conc.size(-1) == ngas + ncloud,
              "The last dimension of `conc` must match the number of species "
              "in the thermodynamic model (ngas + ncloud). "
              "Expected: ",
              ngas + ncloud, ", got: ", conc.size(-1));

  TORCH_CHECK(
      stoich.size(0) == ngas + ncloud,
      "The first dimension of `stoich` must match the number of species "
      "in the thermodynamic model (ngas + ncloud). "
      "Expected: ",
      ngas + ncloud, ", got: ", stoich.size(0));

  // fused-h2diss (CPU): the lumped species is the only species and its
  // entropy is the H2/H/He mixture's, h2diss_scalar::entropy_R per cell, one
  // launch, instead of the torch chain (not bitwise to it: other op order)
  if (h2diss_fused_ok(op, temp, conc)) {
    auto ab_t = h2diss_coeffs_for(temp);
    const double* ab = ab_t.data_ptr<double>();
    const double nH = op->h2_diss_nH(), nHe = op->h2_diss_nHe();
    auto T = temp.contiguous();
    auto c = conc.select(-1, 0).contiguous();
    auto out = torch::empty(temp.sizes(), temp.options());
    const double* Tp = T.data_ptr<double>();
    const double* cp = c.data_ptr<double>();
    double* o = out.data_ptr<double>();
    at::parallel_for(
        0, T.numel(), /*grain_size=*/512, [&](int64_t lo, int64_t hi) {
          for (int64_t i = lo; i < hi; ++i)
            o[i] = h2diss_scalar::entropy_R(Tp[i], cp[i], nH, nHe, ab);
        });
    return out.unsqueeze(-1);
  }

  //////////// Evaluate gas entropy ////////////
  auto conc_gas = conc.narrow(-1, 0, ngas);

  // only evaluate vapors
  auto entropy_R_extra = torch::zeros_like(conc_gas);

  // bundle iterator
  auto iter = at::TensorIteratorConfig()
                  .resize_outputs(false)
                  .check_all_same_dtype(true)
                  .declare_static_shape(entropy_R_extra.sizes(),
                                        /*squash_dim=*/{conc.dim() - 1})
                  .add_output(entropy_R_extra)
                  .add_owned_input(temp.unsqueeze(-1))
                  .add_owned_input(pres.unsqueeze(-1))
                  .add_input(conc_gas)
                  .build();

  // call the evaluation function
  auto t = tables_for(op, temp);
  at::native::call_func3(entropy_R_extra.device().type(), iter,
                         t->entropy_extra);

  auto const& sref_R = t->sref_R;
  auto cp_gas_R = t->cref_R.narrow(0, 0, ngas) + 1;

  auto entropy_R = torch::zeros_like(conc);

  // gas entropy
  auto entropy_T_R = gas_entropy_T_R(temp, cp_gas_R, op);
  entropy_R.narrow(-1, 0, ngas) =
      sref_R.narrow(0, 0, ngas) + entropy_R_extra + entropy_T_R -
      pres.log().unsqueeze(-1) -
      (conc_gas / conc_gas.sum(-1, /*keepdim=*/true)).clamp_min(1e-300).log();
  h2diss_entropy(entropy_R, temp, pres, conc_gas, op);

  //////////// Evaluate condensate entropy ////////////

  // (1) Evaluate log-svp
  auto logsvp = LogSVPFunc::call(temp, op->nucleation());
  // std::cout << "logsvp = " << logsvp << std::endl;

  // (2) Evaluate enthalpies (..., R)
  auto enthalpy_R = eval_enthalpy_R(temp, conc, op).matmul(stoich);
  // std::cout << "enthalpy_R = " << enthalpy_R << std::endl;

  // (3) Evaluate equilibrium vapor entropies (..., V)
  auto entropy_vapor_R =
      sref_R.narrow(0, 0, ngas) + entropy_R_extra + entropy_T_R;
  // std::cout << "entropy_vaor_R = " << entropy_vapor_R << std::endl;

  // (4) Assemble b vector (..., R)
  auto b = enthalpy_R / temp.unsqueeze(-1) -
           entropy_vapor_R.matmul(stoich.narrow(0, 0, ngas)) - logsvp;
  // std::cout << "b = " << b << std::endl;

  // (5) Assemble S+ matrix and its inverse
  auto sp = stoich.narrow(0, ngas, ncloud);
  auto sp_inv = torch::linalg_pinv(sp.t());
  // std::cout << "sp_inv = " << sp_inv << std::endl;

  // broadcast the shape of sp.t()
  std::vector<int64_t> vec2(1 + b.dim(), 1);
  vec2[b.dim() - 1] = sp.size(0);
  vec2[b.dim()] = sp.size(1);
  // std::cout << "sp_inv view = " << sp_inv.view(vec2) << std::endl;

  // (6) Solve for condensate entropy
  entropy_R.narrow(-1, ngas, ncloud) =
      sp_inv.view(vec2).matmul(b.unsqueeze(-1)).squeeze(-1);

  // (7) a coagulation copy takes the entropy of its source
  for (size_t k = 0; k < op->copy_cols().size(); ++k)
    entropy_R.select(-1, op->copy_cols()[k]) =
        entropy_R.select(-1, op->copy_src_cols()[k]);

  // std::cout << "entropy_R = " << entropy_R << std::endl;

  return entropy_R;
}

torch::Tensor eval_enthalpy_R(torch::Tensor temp, torch::Tensor conc,
                              SpeciesThermo const& op) {
  int ngas = op->vapor_ids().size();
  int ncloud = op->cloud_ids().size();

  // check dimension consistency
  TORCH_CHECK(conc.size(-1) == ngas + ncloud,
              "The last dimension of `conc` must match the number of species "
              "in the thermodynamic model (ngas + ncloud). "
              "Expected: ",
              ngas + ncloud, ", got: ", conc.size(-1));

  auto enthalpy_R = torch::zeros_like(conc);
  auto czh = eval_czh(temp, conc, op);

  enthalpy_R.narrow(-1, 0, ngas) =
      eval_intEng_R(temp, conc, op).narrow(-1, 0, ngas) +
      czh.narrow(-1, 0, ngas) * temp.unsqueeze(-1);

  auto t = tables_for(op, temp);
  auto const &cref_R = t->cref_R, &uref_R = t->uref_R;
  enthalpy_R.narrow(-1, ngas, ncloud) =
      uref_R.narrow(-1, ngas, ncloud) +
      cref_R.narrow(-1, ngas, ncloud) * temp.unsqueeze(-1) +
      czh.narrow(-1, ngas, ncloud);

  return enthalpy_R;
}

}  // namespace kintera
