// C/C++
#include <algorithm>
#include <atomic>
#include <cmath>

// torch
#include <ATen/Parallel.h>  // at::parallel_for (fused kernels)

// kintera
#include <kintera/constants.h>

#include <kintera/utils/check_resize.hpp>

#include "../species.hpp"  // nasa9_coeffs_by_name (fused kernels)
#include "eval_uhs.hpp"
#include "h2_dissociation_scalar.hpp"  // fused per-cell scalar EOS
#include "h2_rotation.h"
#include "log_svp.hpp"
#include "nasa9_frozen.hpp"
#include "thermo.hpp"
#include "thermo_dispatch.hpp"
#include "thermo_formatter.hpp"
#include "uv_single.h"
#include "uv_single.hpp"

namespace kintera {

std::shared_ptr<ThermoYImpl> ThermoYImpl::create(ThermoOptions const& opts,
                                                 torch::nn::Module* p,
                                                 std::string const& name) {
  TORCH_CHECK(p, "[ThermoY] Parent module is null");
  TORCH_CHECK(opts, "[ThermoY] Options pointer is null");
  return p->register_module(name, ThermoY(opts));
}

ThermoYImpl::ThermoYImpl(const ThermoOptions& options_) : options(options_) {
  populate_thermo(options);
  reset();
}

ThermoYImpl::ThermoYImpl(const ThermoOptions& options1,
                         const SpeciesThermo& options2)
    : options(options1) {
  populate_thermo(options1);
  populate_thermo(options2);
  auto merged = merge_thermo(options1, options2);
  static_cast<SpeciesThermoImpl&>(*options) = (*merged);
  reset();
}

void ThermoYImpl::reset() {
  thermo_check_options(options, "ThermoY");

  auto const& mu_vec = options->mu();
  inv_mu =
      register_buffer("inv_mu", 1. / torch::tensor(mu_vec, torch::kFloat64));

  // fused-kernel warm-start seeds (empty until the first fused solve)
  register_buffer("warm_vu", torch::empty({0}, torch::kFloat64));
  register_buffer("warm_pv", torch::empty({0}, torch::kFloat64));

  if (options->verbose()) {
    std::cout << "[ThermoY] species molecular weights (kg/mol): "
              << fmt::format("{}", mu_vec) << std::endl;
  }

  thermo_zero_offsets(options, "ThermoY");

  auto cv_R = torch::tensor(options->cref_R(), torch::kFloat64);
  auto uref_R = torch::tensor(options->uref_R(), torch::kFloat64);

  // J/kg/K
  cv0 = register_buffer("cv0", cv_R * constants::Rgas * inv_mu);

  // J/kg
  u0 = register_buffer("u0", uref_R * constants::Rgas * inv_mu);

  auto nspecies = options->species().size();
  auto reactions = options->reactions();
  stoich = register_buffer("stoich", thermo_stoich(options));

  uv_partitionable = !reactions.empty();
  std::vector<bool> used_species(nspecies, false);
  auto stoich_values = stoich.accessor<double, 2>();
  for (int reaction_index = 0; reaction_index < reactions.size();
       ++reaction_index) {
    int vapor_count = 0;
    int cloud_count = 0;
    for (int species_index = 0; species_index < nspecies; ++species_index) {
      double coefficient = stoich_values[species_index][reaction_index];
      if (coefficient == 0.) continue;
      if (!std::isfinite(coefficient) || used_species[species_index]) {
        uv_partitionable = false;
      }
      used_species[species_index] = true;
      if (species_index < options->vapor_ids().size() && coefficient < 0.) {
        ++vapor_count;
      } else if (species_index >= options->vapor_ids().size() &&
                 coefficient > 0.) {
        ++cloud_count;
      } else {
        uv_partitionable = false;
      }
    }
    if (vapor_count != 1 || cloud_count != 1) uv_partitionable = false;
  }
  // one gas-only reaction (H2 part 2, step 4): a Newton in T over the TV
  // equilibrium replaces the KKT route under uv_solver auto
  uv_single = reactions.size() == 1;
  for (int i = options->vapor_ids().size(); i < (int)nspecies && uv_single; ++i)
    if (stoich_values[i][0] != 0.) uv_single = false;

  if (options->verbose()) {
    std::cout << "[ThermoY] stoichiometry matrix: " << std::endl;
    std::cout << stoich << std::endl;
  }

  auto none = [](std::vector<std::string> const& v) {
    return std::all_of(v.begin(), v.end(),
                       [](auto const& s) { return s.empty() || s == "null"; });
  };
  // use_h2_dissociation: cv and cz of species 0 depend on (T, c), so both
  // solves need Newton
  bool h2diss = options->use_h2_dissociation();
  bool cv_const = !options->use_nasa9_cp() && !options->use_h2_cp() && !h2diss;
  temp_plan = cv_const && none(options->intEng_R_extra()) ? SolvePlan::exact
                                                          : SolvePlan::newton;
  pres_plan =
      none(options->czh()) && !h2diss ? SolvePlan::exact : SolvePlan::newton;

  // clone() calls reset(); drop any count copied from the original.
  failures_ = torch::Tensor();
  uv_terms_key_[0] = uv_terms_key_[1] = nullptr;
  tables_ = nullptr;
}

torch::Tensor const& ThermoYImpl::_counter(torch::Device device) {
  if (failures_.defined() && failures_.device() == device) return failures_;
  TORCH_CHECK(!capture_active(device), "[ThermoY] prepare() before capture");
  c10::InferenceMode off(false);  // a normal tensor: add_ legal in both modes
  return failures_ = torch::zeros({3}, at::device(device).dtype(at::kLong));
}

std::pair<torch::Tensor, torch::Tensor> ThermoYImpl::_uv_terms(
    ThermoTablesPtr const& t) {
  if (uv_terms_key_[0] == t.get() && uv_terms_key_[1] == u0.data_ptr() &&
      uv_terms_epoch_ == t->epoch)
    return {uv_offset_, uv_cv_};
  TORCH_CHECK(!capture_active(u0.device()),
              "[ThermoY] prepare() before capture");
  c10::InferenceMode off(false);
  auto intEng_offset = u0 / inv_mu;  // J/kg -> J/mol
  auto cv_const = cv0 / inv_mu;      // J/(kg K) -> J/(mol K)

  // use-nasa9-cp: the solver's u and cv follow eval_intEng_R (add_nasa9 reads
  // the table's rows; offsets and mask were built with it, no host read here)
  if (t->nasa9_row.defined()) {
    intEng_offset = torch::where(t->nasa9_uv, t->nasa9_offset, intEng_offset);
    cv_const = torch::where(t->nasa9_uv, 0., cv_const);
  }

  // use_h2_cp: hand the solver the H2 energy of eval_intEng_R (the table's
  // intEng_extra holds it in the H2 column)
  auto names = options->species();
  int h2 = std::find(names.begin(), names.end(), "H2") - names.begin();
  if (options->use_h2_cp() && h2 < (int)options->intEng_R_extra().size()) {
    intEng_offset[h2] =
        (options->uref_R()[h2] + kNasa9Tref * options->cref_R()[h2]) *
        constants::Rgas;
    cv_const[h2] = 0.;
  }

  uv_offset_ = intEng_offset.contiguous(), uv_cv_ = cv_const.contiguous();
  uv_terms_key_[0] = t.get(), uv_terms_key_[1] = u0.data_ptr();
  uv_terms_epoch_ = t->epoch;
  return {uv_offset_, uv_cv_};
}

void ThermoYImpl::reset_failures() {
  _counter(failures_.defined() ? failures_.device() : inv_mu.device()).zero_();
}

void ThermoYImpl::consume_failures(torch::Tensor out) {
  auto f = _counter(failures_.defined() ? failures_.device() : out.device());
  out.copy_(f[0] > 0), f[0].zero_();
}

ThermoTablesPtr ThermoYImpl::prepare(torch::Device device, torch::Dtype dtype,
                                     torch::IntArrayRef shape) {
  _counter(device), _active_set(device, shape, /*cold=*/false);
  if (tables_ && tables_->cref_R.device() == device &&
      tables_->cref_R.scalar_type() == dtype)
    return NoTableBuild::record(tables_), tables_;  // used in the scope
  TORCH_CHECK(!capture_active(device), "[ThermoY] prepare() before capture");
  auto like = torch::empty({0}, torch::dtype(dtype).device(device));
  return tables_ = tables_for(options, like);
}

void ThermoYImpl::_active_set(torch::Device device, torch::IntArrayRef shape,
                              bool cold) {
  auto vec = shape.vec();
  vec.push_back(options->reactions().size());
  bool fits = reaction_set.defined() && reaction_set.device() == device &&
              reaction_set.sizes().equals(vec) && nactive.sizes().equals(shape);
  if (fits && !cold) return;
  TORCH_CHECK(fits || !capture_active(device), "[ThermoY] prepare() first");
  c10::InferenceMode off(false);  // normal tensors: written in place later
  auto opts = torch::dtype(torch::kInt).device(device);
  auto cold_set = torch::arange(0, (int)vec.back(), opts).expand(vec);
  reaction_set = fits ? reaction_set.copy_(cold_set) : cold_set.contiguous();
  nactive = fits ? nactive.zero_() : torch::zeros(shape, opts);
}

ActiveSet ThermoYImpl::snapshot_active_set(ActiveSet out) {
  _active_set(out.second.device(), out.second.sizes(), /*cold=*/false);
  return out.first.copy_(reaction_set), out.second.copy_(nactive), out;
}

void ThermoYImpl::restore_active_set(ActiveSet const& in) {
  reaction_set.copy_(in.first), nactive.copy_(in.second);
}

ActiveSet ThermoYImpl::make_active_set_storage() const {
  TORCH_CHECK(nactive.defined(), "[ThermoY] prepare() first");
  return {torch::empty_like(reaction_set), torch::empty_like(nactive)};
}

void ThermoYImpl::pretty_print(std::ostream& os) const {
  os << fmt::format("ThermoY({})", options) << std::endl;
}

torch::Tensor ThermoYImpl::compute(std::string ab,
                                   std::vector<torch::Tensor> const& args) {
  if (ab == "TUS->F") return args[1] - args[0] * args[2];  // T, U, S
  auto const& a = args.back();
  auto vec = a.sizes().vec();
  if (ab == "V->Y") {  // (..., 1 + ny) -> (ny, ...)
    vec.pop_back(), vec.insert(vec.begin(), a.size(-1) - 1);
  } else if (ab == "Y->X" || ab == "DY->V") {  // (ny, ...) -> (..., 1 + ny)
    vec.erase(vec.begin()), vec.push_back(a.size(0) + 1);
  } else {  // main's set_: the broadcast cell shape (V's last dim: species)
    vec.clear();
    for (size_t i = 0; i < args.size(); ++i)
      vec = at::infer_size(
          vec, args[i].sizes().slice(0, args[i].dim() - (ab[i] == 'V')));
  }
  auto out = torch::empty(vec, a.options());
  return compute_into(ab, args, out), out;
}

void ThermoYImpl::compute_into(std::string ab,
                               std::vector<torch::Tensor> const& args,
                               torch::Tensor out) {
  if (ab == "V->Y" || ab == "Y->X" || ab == "DY->V") {
    auto ny = ab == "V->Y" ? args[0].size(-1) - 1 : args.back().size(0);
    TORCH_CHECK(
        ny + 1 == options->vapor_ids().size() + options->cloud_ids().size(),
        "mass fraction size mismatch");
  }
  if (ab == "VU->T" || ab == "PV->T") _counter(args[0].device());
  if (_nasa9_frozen(ab, args, out)) return;

  if (ab == "V->Y") {
    _ivol_to_yfrac(args[0], out);
  } else if (ab == "Y->X") {
    _yfrac_to_xfrac(args[0], out);
  } else if (ab == "DY->V") {
    _yfrac_to_ivol(args[0], args[1], out);
  } else if (ab == "PV->T") {
    _pres_to_temp(args[0], args[1], out);
  } else if (ab == "VT->cv") {
    _cv_vol(args[0], args[1], out);
  } else if (ab == "VT->U") {
    _intEng_vol(args[0], args[1], out);
  } else if (ab == "VU->T") {
    _intEng_to_temp(args[0], args[1], out);
  } else if (ab == "VT->P") {
    _temp_to_pres(args[0], args[1], out);
  } else if (ab == "PVT->S") {
    _entropy_vol(args[0], args[1], args[2], out);
  } else if (ab == "TUS->F") {
    out.copy_(args[1] - args[0] * args[2]);
  } else {
    TORCH_CHECK(false, "Unknown abbreviation: ", ab);
  }
}

torch::Tensor ThermoYImpl::forward(torch::Tensor rho, torch::Tensor intEng,
                                   torch::Tensor const& yfrac, bool warm_start,
                                   torch::optional<torch::Tensor> diag) {
  if (options->reactions().size() == 0) {  // no-op
    return torch::Tensor();
  }

  // the module's table (eager code prepares it); a stale one throws (debug)
  auto t = prepare(rho.device(), rho.scalar_type(), rho.sizes());
#ifndef NDEBUG
  TORCH_CHECK(
      capture_active(rho.device()) || t->digest == options_digest(options),
      "[ThermoY] options changed after prepare(): call reset() first");
#endif

  // one gas-only reaction on the NASA-9 table (no other u terms): the whole
  // forward is one per-cell call (uv_single.h), with no torch op around it
  if (uv_single && options->uv_solver() == "auto" && t->nasa9_vu &&
      (int)options->species().size() <= kUVSingleMaxSpecies &&
      !h2diss_fused_ok(options, rho, rho) &&
      yfrac.size(0) + 1 == (int64_t)options->species().size() &&
      yfrac.dim() == rho.dim() + 1) {
    return _forward_single(rho, intEng, yfrac, warm_start, diag, t);
  }

  auto yfrac0 = yfrac.clone();
  auto ivol = compute("DY->V", {rho, yfrac});
  auto vec = ivol.sizes().vec();
  auto reactions = options->reactions();

  // |reactions| x |reactions| weight matrix
  vec[ivol.dim() - 1] = reactions.size() * reactions.size();
  auto gain = torch::empty(vec, ivol.options());

  // A warm start is the active set of the last call or of prepare(). It is
  // only valid for that shape and device. Another shape (one cell, a column)
  // must get a cold start, not those buffers.
  _active_set(rho.device(), rho.sizes(), /*cold=*/!warm_start);

  // diagnostic array
  vec[ivol.dim() - 1] = 1;
  if (!diag.has_value()) {
    diag = torch::zeros(vec, ivol.options());
  }

  // initial guess
  auto temp = compute("VU->T", {ivol, intEng});
  auto pres = compute("VT->P", {ivol, temp});
  auto conc = ivol * inv_mu;

  // prepare data
  auto iter =
      at::TensorIteratorConfig()
          .resize_outputs(false)
          .check_all_same_dtype(false)
          .declare_static_shape(conc.sizes(), /*squash_dims=*/{conc.dim() - 1})
          .add_output(gain)
          .add_output(diag.value())
          .add_output(conc)
          .add_owned_output(temp.unsqueeze(-1))
          .add_owned_input(intEng.unsqueeze(-1))
          .add_input(reaction_set)
          .add_owned_input(nactive.unsqueeze(-1))
          .build();

  int uv_solver = -1;
  if (options->uv_solver() == "kkt") uv_solver = 0;
  if (options->uv_solver() == "auto") uv_solver = 1;
  if (options->uv_solver() == "partition") uv_solver = 2;
  TORCH_CHECK(uv_solver >= 0, "Invalid UV solver: ", options->uv_solver());
  TORCH_CHECK(uv_solver != 2 || uv_partitionable,
              "UV partition solver requires disjoint vapor-cloud reactions");
  if (!uv_partitionable) uv_solver = 0;
  if (options->uv_solver() == "auto" && uv_single) uv_solver = 3;

  auto [intEng_offset, cv_const] = _uv_terms(t);

  // call the equilibrium solver
  at::native::call_equilibrate_uv(conc.device().type(), iter,
                                  options->vapor_ids().size(), stoich,
                                  intEng_offset, cv_const, *t, options->ftol(),
                                  options->max_iter(), uv_solver);

  // Counts stay on the cells' device, no sync (on CPU, warn here). Row 0 of
  // failures() counts in place (made outside inference mode).
  auto unadjusted = (diag.value() < 0).sum().to(torch::kLong);
  failures_[0].add_(unadjusted);
  if (unadjusted.is_cpu()) {
    auto n = unadjusted.item<int64_t>();
    if (n > 0) {
      TORCH_WARN("ThermoYImpl::forward: saturation adjustment failed in ", n,
                 " cell(s); diag = -(100 * status + iterations)");
    }
  }

  ivol = conc / inv_mu;
  yfrac.copy_(compute("V->Y", {ivol}));

  vec[ivol.dim() - 1] = reactions.size();
  vec.push_back(reactions.size());
  return gain.view(vec);
}

torch::Tensor ThermoYImpl::_forward_single(torch::Tensor rho,
                                           torch::Tensor intEng,
                                           torch::Tensor const& yfrac,
                                           bool warm_start,
                                           torch::optional<torch::Tensor> diag,
                                           ThermoTablesPtr const& t) {
  auto [intEng_offset, cv_const] = _uv_terms(t);
  auto fail = _counter(rho.device());
  // allocates only when the buffers do not fit; a cold start is reset per
  // cell inside the kernel
  _active_set(rho.device(), rho.sizes(), /*cold=*/false);

  auto vec = rho.sizes().vec();
  vec.push_back(1);  // nreaction^2 = 1
  auto gain = torch::empty(vec, rho.options());
  if (!diag.has_value()) diag = torch::zeros(vec, rho.options());

  // yfrac (ny, ...) seen as (..., ny); the species stride is yfrac's first
  std::vector<int64_t> perm;
  for (int i = 1; i < yfrac.dim(); ++i) perm.push_back(i);
  perm.push_back(0);
  auto y = yfrac.permute(perm);

  // the KKT fallback's pool, one row per cell (float64 rows keep it aligned)
  int nspecies = options->species().size();
  size_t bytes = rho.scalar_type() == torch::kFloat64
                     ? uv_single_work_bytes<double>(nspecies)
                     : uv_single_work_bytes<float>(nspecies);
  auto wvec = rho.sizes().vec();
  wvec.push_back((bytes + 7) / 8);
  auto work = torch::empty(wvec, rho.options().dtype(torch::kFloat64));

  auto iter =
      at::TensorIteratorConfig()
          .resize_outputs(false)
          .check_all_same_dtype(false)
          .declare_static_shape(y.sizes(), /*squash_dims=*/{y.dim() - 1})
          .add_output(gain)
          .add_output(diag.value())
          .add_output(y)
          .add_output(work)
          .add_owned_input(rho.unsqueeze(-1))
          .add_owned_input(intEng.unsqueeze(-1))
          .add_input(reaction_set)
          .add_owned_input(nactive.unsqueeze(-1))
          .build();

  int64_t before = fail.is_cpu() ? fail.data_ptr<int64_t>()[0] : 0;
  at::native::call_uv_single(rho.device().type(), iter, yfrac.stride(0),
                             /*cold=*/!warm_start, options->vapor_ids().size(),
                             t->inv_mu, stoich, intEng_offset, cv_const, *t,
                             options->ftol(), options->max_iter(), fail);
  if (fail.is_cpu()) {  // host memory: no device read
    auto n = fail.data_ptr<int64_t>()[0] - before;
    if (n > 0) {
      TORCH_WARN("ThermoYImpl::forward: saturation adjustment failed in ", n,
                 " cell(s); diag = -(100 * status + iterations)");
    }
  }
  vec.back() = 1;
  vec.push_back(1);
  return gain.view(vec);
}

int64_t ThermoYImpl::take_saturation_adjustment_failures() {
  if (!failures_.defined()) return 0;
  auto n = failures_[0].item<int64_t>();
  failures_[0].zero_();
  return n;
}

void ThermoYImpl::_ivol_to_yfrac(torch::Tensor ivol, torch::Tensor& out) const {
  int ny = ivol.size(-1) - 1;
  auto vec = ivol.sizes().vec();
  // (..., ny + 1) -> (ny, ...)
  int ndim = ivol.dim();
  for (int i = 0; i < ndim - 1; ++i) {
    vec[i] = i + 1;
  }
  vec[ndim - 1] = 0;

  out.permute(vec) = ivol.narrow(-1, 1, ny) / ivol.sum(-1, /*keepdim=*/true);
}

void ThermoYImpl::_yfrac_to_xfrac(torch::Tensor yfrac,
                                  torch::Tensor& out) const {
  int ny = yfrac.size(0);
  auto vec = yfrac.sizes().vec();
  // (ny, ...) -> (..., ny + 1)
  int ndim = yfrac.dim();
  for (int i = 0; i < ndim - 1; ++i) {
    vec[i] = i + 1;
  }
  vec[ndim - 1] = 0;

  auto mud = options->mu()[0];
  out.narrow(-1, 1, ny) = yfrac.permute(vec) * inv_mu.narrow(0, 1, ny) * mud;

  auto sum = 1. + yfrac.permute(vec).matmul(mud * inv_mu.narrow(0, 1, ny) - 1.);
  out.narrow(-1, 1, ny) /= sum.unsqueeze(-1);
  out.select(-1, 0) = 1. - out.narrow(-1, 1, ny).sum(-1);
}

void ThermoYImpl::_yfrac_to_ivol(torch::Tensor rho, torch::Tensor yfrac,
                                 torch::Tensor& out) const {
  int ny = yfrac.size(0);
  auto vec = yfrac.sizes().vec();
  // (ny, ...) -> (..., ny + 1)
  int ndim = yfrac.dim();
  for (int i = 0; i < ndim - 1; ++i) {
    vec[i] = i + 1;
  }
  vec[ndim - 1] = 0;

  out.select(-1, 0) = rho * (1. - yfrac.sum(0));
  out.narrow(-1, 1, ny) = (rho.unsqueeze(-1) * yfrac.permute(vec));
}

namespace {
//! Tensor form of h2diss_scalar::Bracket / bracketed_step (same rules, per
//! cell).
struct Bracket {
  explicit Bracket(torch::Tensor const& T)
      : lo(torch::zeros_like(T)),
        hi(torch::full_like(T, INFINITY)),
        dx(torch::full_like(T, INFINITY)),
        dxold(torch::full_like(T, INFINITY)),
        done(torch::zeros_like(T, T.options().dtype(torch::kBool))) {}
  //! the next T: Tn except in cells already converged to ftol, which are
  //! frozen (the per-cell exit of the fused kernels; iterating a converged
  //! cell would bisect on roundoff-level steps)
  torch::Tensor step(torch::Tensor const& T, torch::Tensor const& Tn,
                     double ftol) {
    auto Tnew = torch::where(done, T, Tn);
    done = done | ((1. - T / Tnew).abs() < ftol);
    return Tnew;
  }
  torch::Tensor lo, hi, dx, dxold, done;
};

torch::Tensor bracketed_step(torch::Tensor const& T, torch::Tensor const& g,
                             torch::Tensor const& dgdT, Bracket& b) {
  auto Tn = T + g / dgdT;
  auto live = torch::isfinite(g) & (g != 0.);
  b.lo = torch::where(live & (g > 0.), T, b.lo);
  b.hi = torch::where(live & (g < 0.), T, b.hi);
  auto closed = torch::isfinite(b.hi);
  auto bad = ~((Tn >= b.lo) & (Tn <= b.hi)) |
             (closed & (2. * (Tn - T).abs() > b.dxold));
  auto bisect = torch::where(closed, 0.5 * (b.lo + b.hi), 2. * T);
  auto Tout = torch::where(live & bad, bisect, Tn);
  b.dxold = b.dx;
  b.dx = torch::where(live, (Tout - T).abs(), b.dx);
  return Tout;
}
}  // namespace

// T <- next(T) into `out` as m's plan and mode say; a failed solve adds one
// to that row (PV->T: row 2, VU->T: row 1)
static void solve_next(ThermoYImpl const& m, torch::Tensor T,
                       torch::Tensor& out, int row,
                       std::function<at::Tensor(at::Tensor const&)> next_T) {
  auto next = [&] { return next_T(T); };
  auto run = torch::ones({}, T.options().dtype(torch::kBool));
  bool exact = (row == 2 ? m.pres_plan : m.temp_plan) == SolvePlan::exact;
  bool cap = !exact && capture_active(T.device());
  bool fixed = cap || m.solve_mode == SolveMode::fixed;
  TORCH_CHECK(!cap || m.solve_mode != SolveMode::eager_exit,
              "[ThermoY] solve mode eager_exit is not capturable");
  int iter = 0, max_iter = m.options->max_iter();
  for (; iter < (exact ? 1 : max_iter); ++iter) {  // exact: no read
    auto T_prev = T;
    T = fixed ? torch::where(run, next(), T) : next();
    auto err = (1. - T_prev / T).abs().max();
    if (exact) {
      run = T.isfinite().all().logical_not();
    } else if (fixed) {  // the negated test: a NaN keeps running, as on main
      run.logical_and_(
          (err.to(torch::kFloat64) < m.options->ftol()).logical_not());
    } else if (err.item<double>() < m.options->ftol()) {
      run.fill_(false);
      break;
    }
  }
  if (!exact && !fixed && iter == max_iter)
    TORCH_WARN("ThermoYImpl::", row == 2 ? "_pres_to_temp" : "_intEng_to_temp",
               ": max iterations reached");
  m.failures()[row].add_(run);
  out.copy_(T);
}

// T +/- step(T) into `out` as m's plan and mode say: PV->T (row 2) subtracts
// its step, VU->T (row 1) adds it; a failed solve adds one to that row
static void solve(ThermoYImpl const& m, torch::Tensor T, torch::Tensor& out,
                  int row, std::function<at::Tensor(at::Tensor const&)> step) {
  solve_next(m, T, out, row, [&](at::Tensor const& T) {
    return row == 2 ? T - step(T) : T + step(T);
  });
}

void ThermoYImpl::_pres_to_temp(torch::Tensor pres, torch::Tensor ivol,
                                torch::Tensor& out) const {
  if (h2diss_fused_ok(options, ivol, ivol)) {
    _pres_to_temp_fused(pres, ivol, out);
    return;
  }

  int ngas = options->vapor_ids().size();

  // kg/m^3 -> mol/m^3, in the compute dtype
  auto conc_gas = (ivol * tables_for(options, ivol)->inv_mu)
                      .narrow(-1, 0, ngas)
                      .clamp_min(options->gas_floor());
  auto T0 = pres / (conc_gas.sum(-1) * constants::Rgas);
  // h2diss only, so that every other card keeps its iterates bit for bit
  if (options->use_h2_dissociation()) {
    Bracket br(T0);
    solve_next(*this, T0, out, /*row=*/2, [&](torch::Tensor const& T) {
      auto cz = eval_czh(T, conc_gas, options);
      auto func = T * (cz * conc_gas).sum(-1) - pres / constants::Rgas;
      auto cv_R = eval_cv_R(T, conc_gas, options);
      auto cp_R = eval_cp_R(T, conc_gas, options);
      // exact f' per species from the Mayer relation, inside a bracket (see
      // the Newton note below)
      auto czc = eval_czh_ddC(T, conc_gas, options);
      auto dfdT =
          (((cp_R - cv_R) * (cz + conc_gas * czc)).sqrt() * conc_gas).sum(-1);
      return br.step(T, bracketed_step(T, -func, dfdT, br), options->ftol());
    });
    return;
  }
  solve(*this, T0, out, /*row=*/2, [&](torch::Tensor const& T) {
    auto cz = eval_czh(T, conc_gas, options);
    auto func = T * (cz * conc_gas).sum(-1) - pres / constants::Rgas;
    auto cv_R = eval_cv_R(T, conc_gas, options);
    auto cp_R = eval_cp_R(T, conc_gas, options);
    // Newton: T <- T - f/f'.  f = T*sum(cz*c) - P/R increases with T, so the
    // step must be SUBTRACTED. (cp_R-cv_R)*c >= f' = sum(cz + T dcz/dT)*c for a
    // dissociating gas (Mayer: cp-cv = (z+T z_T)^2/(z+c z_c) with z_T>0,
    // z_c<0), so this is a safely damped Newton. The old '+=' doubled the error
    // each iteration; it was invisible because for cz == 1 the initial guess T0
    // = P/(R*sum c) is already exact (func == 0) and the loop exits at once.
    // use_h2_dissociation is the first cz != 1 consumer and made PV->T diverge
    // (3900 -> 17000 K).
    return func / ((cp_R - cv_R) * conc_gas).sum(-1);
  });
}

void ThermoYImpl::_cv_vol(torch::Tensor ivol, torch::Tensor temp,
                          torch::Tensor& out) const {
  // kg/m^3 -> mol/m^3, in the compute dtype
  auto conc = ivol * tables_for(options, ivol)->inv_mu;
  auto cv = eval_cv_R(temp, conc, options) * constants::Rgas;
  out.copy_((cv * conc).sum(-1));
}

void ThermoYImpl::_intEng_to_temp(torch::Tensor ivol, torch::Tensor intEng,
                                  torch::Tensor& out) const {
  if (h2diss_fused_ok(options, ivol, ivol)) {
    _intEng_to_temp_fused(ivol, intEng, out);
    return;
  }

  // kg/m^3 -> mol/m^3, in the compute dtype
  auto t = tables_for(options, ivol);
  if (t->nasa9_vu) {  // use-nasa9-cp: one per-cell Newton on the table, no read
    auto conc = ivol * t->inv_mu;
    auto temp = torch::empty_like(intEng);
    auto status =
        torch::empty(intEng.sizes(), intEng.options().dtype(torch::kInt));
    auto iter = at::TensorIteratorConfig()
                    .resize_outputs(false)
                    .check_all_same_dtype(false)
                    .declare_static_shape(conc.sizes(),
                                          /*squash_dims=*/{conc.dim() - 1})
                    .add_owned_output(temp.unsqueeze(-1))
                    .add_owned_output(status.unsqueeze(-1))
                    .add_input(conc)
                    .add_owned_input(intEng.unsqueeze(-1))
                    .build();
    at::native::call_nasa9_intEng_to_temp(conc.device().type(), iter, *t,
                                          options->max_iter());
    failures()[1].add_((status < 0).any());
    out.copy_(temp);
    return;
  }
  auto u0_sum = (ivol * t->u0).sum(-1);
  auto cv0_sum = (ivol * t->cv0).sum(-1);
  auto conc = ivol * t->inv_mu;
  // h2diss only, so that every other card keeps its iterates bit for bit
  if (options->use_h2_dissociation()) {
    // start inside the NASA-9 range (see _intEng_to_temp_fused)
    auto T0 = (intEng - u0_sum) / cv0_sum;
    T0 = torch::where(T0 <= 0., 300., T0).clamp_max(h2diss_scalar::kTmax);
    Bracket br(T0);
    solve_next(*this, T0, out, /*row=*/1, [&](torch::Tensor const& T) {
      auto u = eval_intEng_R(T, conc, options) * constants::Rgas;
      auto cv = eval_cv_R(T, conc, options) * constants::Rgas;
      return br.step(T,
                     bracketed_step(T, intEng - (u * conc).sum(-1),
                                    (cv * conc).sum(-1), br),
                     options->ftol());
    });
    return;
  }
  solve(*this, (intEng - u0_sum) / cv0_sum, out, /*row=*/1,
        [&](torch::Tensor const& T) {
          auto u = eval_intEng_R(T, conc, options) * constants::Rgas;
          auto cv = eval_cv_R(T, conc, options) * constants::Rgas;
          return (intEng - (u * conc).sum(-1)) / (cv * conc).sum(-1);
        });
}

void ThermoYImpl::_intEng_to_temp_fused(torch::Tensor ivol,
                                        torch::Tensor intEng,
                                        torch::Tensor& out) const {
  // Fast path (guaranteed by h2diss_fused_ok): the ONLY gas species is the
  // lumped h2diss "dry" at index 0, no clouds -> the torch Newton's per-species
  // sums (u*conc).sum(-1) / (cv*conc).sum(-1) each collapse to that one column.
  // This is the SAME math as the torch _intEng_to_temp loop, re-expressed as
  // one scalar solve per cell: u_dry(T) = (uref0 + Tref*cref0 +
  // e_R)*Rgas [J/mol], cv_dry(T) = cv_R*Rgas, solved for u_dry(T)*c == intEng.
  const double nH = options->h2_diss_nH();
  const double nHe = options->h2_diss_nHe();
  const double uref0 = options->uref_R()[0];  // /R, T=0 ref (post offset_zero)
  const double cref0 = options->cref_R()[0];  // /R
  const double ftol = options->ftol();
  const int max_iter = options->max_iter();
  const double Rgas = constants::Rgas;
  constexpr double kTref =
      300.0;  // == h2diss kTref (energy-reference continuity)

  // The SAME (2,3,9) coefficient block the torch path consumes, from the shared
  // per-device cache. CPU tensor -> host data_ptr.
  auto ab_t = h2diss_coeffs_cached(intEng);
  const double* ab = ab_t.data_ptr<double>();

  const double invmu0 = inv_mu[0].item<double>();  // mol/kg
  const double u0_0 = u0[0].item<double>();        // J/kg  (const-cv baseline)
  const double cv0_0 = cv0[0].item<double>();      // J/(kg K)

  auto rho_t = ivol.select(-1, 0).contiguous();  // (...) kg/m^3
  auto ie_t = intEng.contiguous();               // (...) J/m^3
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == torch::kFloat64,
              "_intEng_to_temp_fused: out must be contiguous float64");
  const double* rho = rho_t.data_ptr<double>();
  const double* eint = ie_t.data_ptr<double>();
  double* T = out.data_ptr<double>();
  const int64_t n = rho_t.numel();

  // T0-reference hoist: s0.U/c is a model constant (all-H2 at 300 K; gated
  // c-independent to ~1e-13 by the transcription test) -- compute ONCE per
  // solve instead of re-speciating at kTref every Newton iteration of every
  // cell (halves the per-iteration transcendental cost).
  const double e0 = h2diss_scalar::e0_ref(nH, nHe, ab);

  // warm start from the previous solve's T where it lay in the NASA-9 range
  // (h2diss_scalar::seed_ok); other cells fall back to the const-cv guess.
  auto warm_vu = named_buffers(
      /*recurse=*/false)["warm_vu"];  // ABI: buffer dict, not a member
  const double* warm =
      (warm_vu.numel() == n) ? warm_vu.data_ptr<double>() : nullptr;

  auto seed_t = torch::empty({n}, torch::kFloat64);
  double* seed = seed_t.data_ptr<double>();
  std::atomic<int64_t> nbad{0};
  at::parallel_for(0, n, /*grain_size=*/512, [&](int64_t lo, int64_t hi) {
    for (int64_t i = lo; i < hi; ++i) {
      const double rho_i = rho[i];
      const double c = rho_i * invmu0;  // mol/m^3 (dry conc)
      const double e_tgt = eint[i];     // J/m^3
      // const-cv cold guess, identical to the torch path
      double Ti = (e_tgt - rho_i * u0_0) / (rho_i * cv0_0);
      // start inside the NASA-9 range: log(T) needs T > 0, and the extrapolated
      // U(T) is not monotone far above it
      if (Ti <= 0.) Ti = kTref;
      Ti = std::min(Ti, h2diss_scalar::kTmax);
      if (warm && h2diss_scalar::seed_ok(warm[i])) Ti = warm[i];
      h2diss_scalar::Bracket br;
      bool ok = false;
      for (int it = 0; it < max_iter; ++it) {
        auto R = h2diss_scalar::eval(Ti, c, nH, nHe, ab, e0);
        const double u = (uref0 + kTref * cref0 + R.e_R) * Rgas;  // J/mol
        const double cv = R.cv_R * Rgas;                          // J/(mol K)
        const double Tnew =
            h2diss_scalar::bracketed_step(Ti, e_tgt - u * c, cv * c, br);
        const double conv = std::fabs(1.0 - Ti / Tnew);
        Ti = Tnew;
        if (conv < ftol) {
          ok = true;
          break;
        }
      }
      T[i] = Ti;
      seed[i] = h2diss_scalar::seed_ok(Ti) ? Ti : NAN;
      if (!ok) nbad.fetch_add(1, std::memory_order_relaxed);
    }
  });
  if (nbad.load() > 0) {
    TORCH_WARN("ThermoYImpl::_intEng_to_temp_fused: ", nbad.load(),
               " cell(s) hit max_iter");
  }
  failures()[1].add_(nbad.load() > 0 ? 1 : 0);  // as solve(): one per call
  warm_vu.resize_({n});
  warm_vu.copy_(seed_t);
}

void ThermoYImpl::_pres_to_temp_fused(torch::Tensor pres, torch::Tensor ivol,
                                      torch::Tensor& out) const {
  // Fast path (per h2diss_fused_ok): one gas species (the lumped h2diss
  // "dry"), no clouds -> the torch sums collapse to one column. Same math as
  // the torch _pres_to_temp loop, per cell: f(T) = T*cz*c - P/R, with the
  // exact Newton step T -= f / f', f' = (cz + T dcz/dT)*c recovered from the
  // Mayer relation cp-cv = (z+T z_T)^2/(z+c z_c), inside a bracket (see
  // h2diss_scalar::bracketed_step). PV->T needs no energy reference.
  const double nH = options->h2_diss_nH();
  const double nHe = options->h2_diss_nHe();
  const double gas_floor = options->gas_floor();
  const double ftol = options->ftol();
  const int max_iter = options->max_iter();
  const double Rgas = constants::Rgas;

  auto ab_t = h2diss_coeffs_cached(pres);
  const double* ab = ab_t.data_ptr<double>();
  const double invmu0 = inv_mu[0].item<double>();  // mol/kg

  auto rho_t = ivol.select(-1, 0).contiguous();  // (...) kg/m^3
  auto p_t = pres.contiguous();                  // (...) Pa
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == torch::kFloat64,
              "_pres_to_temp_fused: out must be contiguous float64");
  const double* rho = rho_t.data_ptr<double>();
  const double* pp = p_t.data_ptr<double>();
  double* T = out.data_ptr<double>();
  const int64_t n = rho_t.numel();

  const double e0 = h2diss_scalar::e0_ref(nH, nHe, ab);  // T0 hoist (see VU->T)

  // warm start (see _intEng_to_temp_fused): consecutive PV->T solves are the
  // L/R face states of the same faces -- the previous answer is 1-2 Newton
  // iterations away. Seeds outside h2diss_scalar::seed_ok are not used.
  auto warm_pv = named_buffers(
      /*recurse=*/false)["warm_pv"];  // ABI: buffer dict, not a member
  const double* warm =
      (warm_pv.numel() == n) ? warm_pv.data_ptr<double>() : nullptr;

  auto seed_t = torch::empty({n}, torch::kFloat64);
  double* seed = seed_t.data_ptr<double>();
  std::atomic<int64_t> nbad{0};
  at::parallel_for(0, n, /*grain_size=*/512, [&](int64_t lo, int64_t hi) {
    for (int64_t i = lo; i < hi; ++i) {
      const double c =
          std::max(rho[i] * invmu0, gas_floor);  // mol/m^3 (dry gas conc)
      const double P = pp[i];
      // ideal-gas guess (exact when cz==1), capped like the VU->T cold guess
      double Ti = std::min(P / (c * Rgas), h2diss_scalar::kTmax);
      if (warm && h2diss_scalar::seed_ok(warm[i])) Ti = warm[i];
      h2diss_scalar::Bracket br;
      bool ok = false;
      for (int it = 0; it < max_iter; ++it) {
        auto R = h2diss_scalar::eval(Ti, c, nH, nHe, ab, e0);
        const double func = Ti * R.cz * c - P / Rgas;
        // exact f'/c = cz + T dcz/dT = sqrt((cp_R - cv_R)(cz + c dcz/dc)) by
        // the Mayer relation; (cp_R - cv_R) alone over-damps the step and
        // converges only linearly in the dissociating band
        const double dfdT =
            std::sqrt((R.cp_R - R.cv_R) * (R.cz + c * R.cz_ddC)) * c;
        const double Tnew = h2diss_scalar::bracketed_step(Ti, -func, dfdT, br);
        const double conv = std::fabs(1.0 - Ti / Tnew);
        Ti = Tnew;
        if (conv < ftol) {
          ok = true;
          break;
        }
      }
      T[i] = Ti;
      seed[i] = h2diss_scalar::seed_ok(Ti) ? Ti : NAN;
      if (!ok) nbad.fetch_add(1, std::memory_order_relaxed);
    }
  });
  if (nbad.load() > 0) {
    TORCH_WARN("ThermoYImpl::_pres_to_temp_fused: ", nbad.load(),
               " cell(s) hit max_iter");
  }
  failures()[2].add_(nbad.load() > 0 ? 1 : 0);  // as solve(): one per call
  warm_pv.resize_({n});
  warm_pv.copy_(seed_t);
}

bool ThermoYImpl::_nasa9_frozen(std::string const& ab,
                                std::vector<torch::Tensor> const& args,
                                torch::Tensor& out) const {
  Nasa9FrozenArgs a;
  if (ab == "VT->U") {
    a.kind = Nasa9Frozen::intEng, a.ivol = args[0], a.temp = args[1];
  } else if (ab == "VT->cv") {
    a.kind = Nasa9Frozen::cv, a.ivol = args[0], a.temp = args[1];
  } else if (ab == "PVT->S") {
    a.kind = Nasa9Frozen::entropy, a.pres = args[0], a.ivol = args[1];
    a.temp = args[2];
  } else {
    return false;
  }
  if (!options->cloud_ids().empty() || !options->copy_cols().empty())
    return false;
  auto t = tables_for(options, a.ivol);
  if (!t->nasa9_fz_ok || !t->inv_mu.defined()) return false;
  // the kernel's cell layout; anything else takes the general path
  auto same = [&](torch::Tensor const& x) {
    return x.is_contiguous() && x.sizes() == out.sizes() &&
           x.scalar_type() == out.scalar_type() && x.device() == out.device();
  };
  if (!out.is_contiguous() || !same(a.temp) ||
      (a.pres.defined() && !same(a.pres)))
    return false;
  if (!a.ivol.is_contiguous() || a.ivol.dim() != out.dim() + 1 ||
      a.ivol.sizes().slice(0, out.dim()) != out.sizes() ||
      a.ivol.size(-1) != t->inv_mu.size(0) ||
      a.ivol.scalar_type() != out.scalar_type() ||
      a.ivol.device() != out.device())
    return false;
  a.out = out, a.inv_mu = t->inv_mu, a.rows = t->nasa9_row, a.fz = t->nasa9_fz;
  at::native::call_nasa9_frozen(out.device().type(), a);
  return true;
}

void ThermoYImpl::_temp_to_pres(torch::Tensor ivol, torch::Tensor temp,
                                torch::Tensor& out) const {
  int ngas = options->vapor_ids().size();

  // kg/m^3 -> mol/m^3, in the compute dtype
  auto conc_gas =
      (ivol * tables_for(options, ivol)->inv_mu).narrow(-1, 0, ngas);
  auto cz = eval_czh(temp, conc_gas, options);
  out.copy_(constants::Rgas * temp * (cz * conc_gas).sum(-1));
}

}  // namespace kintera
