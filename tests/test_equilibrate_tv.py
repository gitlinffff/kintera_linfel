"""TV equilibrium of gas-only reactions (H2 part 2, step 2): reference, route and accuracy.

At fixed (T, V) the reaction extents xi solve, for every reaction j,

    F_j(xi) = sum_i nu_ij ln(c_i R T) - ln K_j(T) = 0,   c = c0 + S xi,   nu = -S,

with S the YAML stoichiometry (ThermoX buffer "stoich") and ln K_j the reaction's rate-constant through
the same evaluator the TP solver uses (eval_logsvp, read here via relative_humidity). This is the TP
condition with p_i = c_i R T, so it is the equilibrium that bench/h2diss/driver.py Generic.equil_TV
reaches with its secant on ln P over ThermoX.

`reference_tv` is an fp64 torch solver of those equations: for one reaction a bisection plus Newton
polish in the log of the distance from the nearer end of the positivity bracket (so the species that
vanishes there keeps its relative precision); for several reactions a damped Newton on xi.

The kernel tests go through `_kernel`, the one place that names the kernel's API. Until the per-cell
signature is agreed and the kernel exists they fail (RED); the reference tests pass on their own.
"""
import importlib.util
import math
import os

import pytest
import torch
import kintera
from kintera import ThermoOptions, ThermoX

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DECK = os.path.join(ROOT, "bench", "h2diss", "h2h_he.yaml")
R = kintera.constants.Rgas
NH, NHE = 1.6667, 0.16667  # bench/h2diss/driver.py
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
HOST_READS = ("aten::_local_scalar_dense", "cudaStreamSynchronize")

CUBIC = """reference-state: {Tref: 0., Pref: 1.e5}
species:
  - {name: He, phase: gas, composition: {He: 1}, cv_R: 1.5}
  - {name: H3, phase: gas, composition: {H: 3}, cv_R: 3.5}
  - {name: H, phase: gas, composition: {H: 1}, cv_R: 1.5, u0_R: 28324.3}
reactions:
  - {equation: H3 <=> 3 H, type: nucleation,
     rate-constant: {formula: antoine, A: -30.0, B: -40000.0, C: 0.0}}
"""
TWO = """reference-state: {Tref: 0., Pref: 1.e5}
species:
  - {name: He, phase: gas, composition: {He: 1}, cv_R: 1.5}
  - {name: H2, phase: gas, composition: {H: 2}, cv_R: 2.5}
  - {name: H, phase: gas, composition: {H: 1}, cv_R: 1.5, u0_R: 28324.3}
  - {name: N2, phase: gas, composition: {N: 2}, cv_R: 2.5}
  - {name: N, phase: gas, composition: {N: 1}, cv_R: 1.5, u0_R: 56000.}
reactions:
  - {equation: H2 <=> 2 H, type: nucleation,
     rate-constant: {formula: antoine, A: -16.5081225212, B: -24645.6495176250, C: 39.2167379510}}
  - {equation: N2 <=> 2 N, type: nucleation,
     rate-constant: {formula: antoine, A: -16.5, B: -50000.0, C: 0.0}}
"""


# --------------------------------------------------------------------------------------------------
# the system: stoichiometry, ln K, states
# --------------------------------------------------------------------------------------------------
def load(card):
    op = ThermoOptions.from_yaml(card)
    return op, ThermoX(op).buffer("stoich")


def card_file(tmp_path, text, name):
    (p := tmp_path / name).write_text(text)
    return str(p)


def log_k(op, S, T):
    """ln K_j(T) [as in the TP path] for every reaction, through relative_humidity at c = 1:
    rh_j = prod c^nu / exp(ln K_j - sum nu ln RT)."""
    S = S.to(T.device)
    ones = torch.ones(T.numel(), S.shape[0], device=T.device)
    rh = kintera.relative_humidity(T, ones, S, op.nucleation(), S.shape[0])
    nu = -S
    return nu.sum(0) * torch.log(R * T).unsqueeze(-1) - torch.log(rh)


def driver_states(dev="cpu"):
    """The harness's 20000 cells (bench/h2diss/driver.py states) and c0 = [nHe c, nH/2 c, 0]."""
    T, c = _driver().states()
    T, c = torch.tensor(T, device=dev), torch.tensor(c, device=dev)
    c0 = torch.stack([NHE * c, NH / 2 * c, torch.zeros_like(c)], -1)
    return T, c, c0


def _driver():
    spec = importlib.util.spec_from_file_location("h2diss_driver", os.path.join(ROOT, "bench", "h2diss", "driver.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------------------------------
# fp64 torch reference
# --------------------------------------------------------------------------------------------------
def residual(c, S, lnK, T):
    """F_j = sum_i nu_ij ln(c_i R T) - ln K_j over the species of each reaction (0 * ln 0 := 0)."""
    nu = -S.to(c.device)
    lc = torch.log(c * (R * T).unsqueeze(-1))
    term = torch.where(nu != 0, nu * lc.unsqueeze(-1), torch.zeros((), device=c.device))
    return term.sum(-2) - lnK


def element_defect(c, c0, S):
    """|c - c0 - S xi_fit| / |c0|: zero iff c - c0 lies in the range of S (the reaction invariants hold)."""
    d = (c - c0).unsqueeze(-1)
    xi = torch.linalg.lstsq(S.to(c.device).expand(c.shape[0], -1, -1), d).solution
    return ((d - S.to(c.device) @ xi).squeeze(-1).abs().sum(-1) / c0.abs().sum(-1))


def _one_reaction(T, c0, s, lnK, nbis=120, npolish=4):
    """One reaction: root of F(xi) = -sum s_i ln(c_i RT) - lnK, decreasing in xi, on (lo, hi)."""
    big = torch.tensor(float("inf"), device=c0.device)
    pos, neg = s > 0, s < 0
    lo_all = torch.where(pos, -c0 / s, -big)
    hi_all = torch.where(neg, c0 / -s, big)
    lo, ilo = lo_all.max(-1)
    hi, ihi = hi_all.min(-1)
    ok = torch.isfinite(lo) & torch.isfinite(hi) & (hi > lo)
    half = torch.where(ok, (hi - lo) / 2, torch.ones_like(lo))
    lo, hi = torch.where(ok, lo, torch.zeros_like(lo)), torch.where(ok, hi, torch.ones_like(hi))
    RT = R * T

    def conc(end, sign, lim, d):
        """c at xi = end + sign * d, with the species that vanishes at `end` set to |s| d exactly."""
        c = c0 + s * (end + sign * d).unsqueeze(-1)
        return c.scatter(-1, lim.unsqueeze(-1), (s.abs().expand_as(c).gather(-1, lim.unsqueeze(-1))) * d.unsqueeze(-1))

    def F(c):
        lc = torch.log(c * RT.unsqueeze(-1))
        return -(torch.where(s != 0, s * lc, torch.zeros((), device=c.device))).sum(-1) - lnK

    fmid = F(c0 + s * ((lo + hi) / 2).unsqueeze(-1))
    from_hi = fmid > 0  # the root is in the upper half: measure from hi
    end = torch.where(from_hi, hi, lo)
    sign = torch.where(from_hi, -torch.ones_like(lo), torch.ones_like(lo))
    lim = torch.where(from_hi, ihi, ilo)
    # G(t) = F(c(d = exp t)); G increases with t from hi, decreases from lo
    a = torch.log(half) - 700.
    b = torch.log(half)
    for _ in range(nbis):
        m = (a + b) / 2
        g = F(conc(end, sign, lim, torch.exp(m)))
        up = torch.where(from_hi, g < 0, g > 0)  # root above m
        a, b = torch.where(up, m, a), torch.where(up, b, m)
    t = (a + b) / 2
    for _ in range(npolish):  # Newton in t: dG/dt = sign * F'(xi) * d,  F'(xi) = -sum s^2 / c
        d = torch.exp(t)
        c = conc(end, sign, lim, d)
        g = F(c)
        dg = sign * -(s * s / c).sum(-1) * d
        t = torch.where(dg != 0, t - g / dg, t)
    c = conc(end, sign, lim, torch.exp(t))
    return torch.where(ok.unsqueeze(-1), c, torch.full_like(c, float("nan")))


def _many_reactions(T, c0, S, lnK, sweeps=200, npolish=3):
    """Several reactions: sweeps of the exact one-reaction solve (each reaction to equilibrium with the
    others held; a block-coordinate descent of the convex Gibbs problem, so it converges from any
    positive c0), then a Newton polish on all extents, J = -S^T diag(1/c) S, fraction to boundary 0.99."""
    c = c0.clone()
    for _ in range(sweeps):
        for j in range(S.shape[1]):
            c = _one_reaction(T, c, S[:, j], lnK[:, j])
        if residual(c, S, lnK, T).abs().max().item() < 1e-13:
            break
    for _ in range(npolish):
        Fv = residual(c, S, lnK, T)
        J = -(S.T.unsqueeze(0) / c.unsqueeze(1)) @ S
        dc = torch.linalg.solve(J, -Fv) @ S.T
        ratio = torch.where(dc < 0, -c / dc, torch.full_like(c, float("inf"))).min(-1).values
        c = c + torch.clamp(0.99 * ratio, max=1.).unsqueeze(-1) * dc
    return c


def reference_tv(T, c0, S, lnK):
    """fp64 equilibrium concentrations at (T, V) from c0 (gas-only S)."""
    S = S.to(c0.device)
    if S.shape[1] == 1:
        return _one_reaction(T, c0, S[:, 0], lnK[:, 0])
    return _many_reactions(T, c0, S, lnK)


def exact_deck(T, c):
    """Closed form for the deck (H2 <=> 2 H, Kp = p_H2 / p_H^2): c_H = 2 nHc / (1 + sqrt(1 + 8 K nHc))."""
    A, B, C = -16.5081225212, -24645.6495176250, 39.2167379510
    K = torch.exp(math.log(1e5) + (A - B / (T + C)) * math.log(10.)) * R * T  # c_H2 = K c_H^2
    nHc = NH * c
    cH = 2 * nHc / (1 + torch.sqrt(1 + 8 * K * nHc))
    return torch.stack([NHE * c, K * cH * cH, cH], -1)


def rel(a, b):
    return ((a - b).abs() / b.abs().clamp_min(1e-300)).max().item()


# --------------------------------------------------------------------------------------------------
# the kernel (the only place that names its API; the signature is agreed with step 3)
# --------------------------------------------------------------------------------------------------
def _kernel(op, S, T, c):
    """TV equilibrium in place on c (S, T, c on one device); returns (c, per-cell diag).
    Mirrors relative_humidity(temp, conc, stoich, op): the stoichiometry is passed in, so a call
    copies nothing to the device."""
    diag = kintera.equilibrate_tv(T, c, S, op)  # AttributeError until the kernel exists
    return c, diag


# --------------------------------------------------------------------------------------------------
# reference tests (pass without the kernel)
# --------------------------------------------------------------------------------------------------
def test_log_k_is_the_deck_antoine():
    op, S = load(DECK)
    T = torch.linspace(200., 6000., 50)
    A, B, C = -16.5081225212, -24645.6495176250, 39.2167379510
    expect = math.log(1e5) + (A - B / (T + C)) * math.log(10.)
    assert (log_k(op, S, T)[:, 0] - expect).abs().max().item() <= 1e-13


def test_reference_on_the_deck():
    op, S = load(DECK)
    T, c, c0 = driver_states()
    lnK = log_k(op, S, T)
    ce = reference_tv(T, c0, S, lnK)
    assert torch.isfinite(ce).all() and (ce[:, 1:] > 0).all()
    assert residual(ce, S, lnK, T).abs().max().item() <= 1e-12
    assert element_defect(ce, c0, S).max().item() <= 1e-14
    assert rel(ce, exact_deck(T, c)) <= 1e-12


@pytest.mark.parametrize("text,name", [(CUBIC, "cubic.yaml"), (TWO, "two.yaml")])
def test_reference_generic_cards(tmp_path, text, name):
    op, S = load(card_file(tmp_path, text, name))
    T, cc = torch.meshgrid(torch.linspace(1500., 6000., 30), torch.logspace(-2., 4., 40), indexing="ij")
    T, cc = T.reshape(-1), cc.reshape(-1)
    nsp = S.shape[0]
    c0 = torch.zeros(T.numel(), nsp)
    c0[:, 0] = 0.1 * cc
    if nsp == 3:   # cubic: H3 / H start mixed
        c0[:, 1], c0[:, 2] = 0.5 * cc, 0.1 * cc
    else:          # two reactions: every species present (the reference's Newton starts at xi = 0)
        c0[:, 1:] = 0.25 * cc.unsqueeze(-1)
    lnK = log_k(op, S, T)
    ce = reference_tv(T, c0, S, lnK)
    assert torch.isfinite(ce).all() and (ce[:, 1:] > 0).all()
    assert residual(ce, S, lnK, T).abs().max().item() <= 1e-12
    assert element_defect(ce, c0, S).max().item() <= 1e-14


@pytest.mark.parametrize("kftol,bound", [(None, 2e-6), ("1e-13", 5e-12)])
def test_reference_agrees_with_driver_secant(kftol, bound, monkeypatch):
    if kftol:
        monkeypatch.setenv("KFTOL", kftol)
    else:
        monkeypatch.delenv("KFTOL", raising=False)
    drv = _driver()
    g = drv.Generic(torch.device("cpu"))
    T, c, c0 = driver_states()
    x, _, bad = g.equil_TV(T, c)
    assert not bad.any()
    op, S = load(DECK)
    ce = reference_tv(T, c0, S, log_k(op, S, T))
    assert rel(x, ce / ce.sum(-1, keepdim=True)) <= bound


# --------------------------------------------------------------------------------------------------
# kernel tests (RED until the kernel exists)
# --------------------------------------------------------------------------------------------------
def test_route_api_exists():
    assert hasattr(kintera, "equilibrate_tv"), "TV-equilibrium kernel not bound (kintera.equilibrate_tv)"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_route_one_launch_no_host_read():
    op, S = load(DECK)
    T, c, c0 = driver_states("cuda")
    S = S.cuda()
    _kernel(op, S, T, c0.clone())  # warm-up: tables
    cc = c0.clone()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        _kernel(op, S, T, cc)
    ev = prof.key_averages()
    launches = sum(e.count for e in ev if e.key.startswith("cudaLaunchKernel"))
    reads = sum(e.count for e in ev if e.key in HOST_READS or e.key.startswith("cudaMemcpy"))
    assert launches <= 1, launches
    assert reads == 0, reads


@pytest.mark.parametrize("device", DEVICES)
def test_kernel_matches_reference(device):
    op, S = load(DECK)
    T, c, c0 = driver_states(device)
    lnK = log_k(op, S, T)
    ck, diag = _kernel(op, S.to(device), T, c0.clone())
    assert (diag >= 0).all()
    ce = reference_tv(T, c0, S, lnK)
    assert rel(ck, ce) <= 1e-12
    assert residual(ck, S, lnK, T).abs().max().item() <= 1e-12
    assert element_defect(ck, c0, S).max().item() <= 1e-14


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_kernel_cpu_matches_cuda():
    op, S = load(DECK)
    T, c, c0 = driver_states("cpu")
    ck, _ = _kernel(op, S, T, c0.clone())
    cg, _ = _kernel(op, S.cuda(), T.cuda(), c0.cuda())
    assert rel(cg.cpu(), ck) <= 1e-12


@pytest.mark.parametrize("kftol,bound", [(None, 2e-6), ("1e-13", 5e-12)])
def test_kernel_agrees_with_driver_secant(kftol, bound, monkeypatch):
    if kftol:
        monkeypatch.setenv("KFTOL", kftol)
    else:
        monkeypatch.delenv("KFTOL", raising=False)
    g = _driver().Generic(torch.device("cpu"))
    T, c, c0 = driver_states()
    x, _, bad = g.equil_TV(T, c)
    op, S = load(DECK)
    ck, diag = _kernel(op, S, T, c0.clone())
    assert not bad.any() and (diag >= 0).all()
    assert rel(x, ck / ck.sum(-1, keepdim=True)) <= bound


@pytest.mark.parametrize("text,name", [(CUBIC, "cubic.yaml"), (TWO, "two.yaml")])
def test_kernel_generic_cards(tmp_path, text, name):
    op, S = load(card_file(tmp_path, text, name))
    T = torch.linspace(1500., 6000., 64)
    nsp = S.shape[0]
    c0 = torch.full((T.numel(), nsp), 0.25)
    lnK = log_k(op, S, T)
    ck, diag = _kernel(op, S, T, c0.clone())
    assert (diag >= 0).all()
    assert rel(ck, reference_tv(T, c0, S, lnK)) <= 1e-12


def test_kernel_failed_cell_left_untouched():
    """A cell with an empty bracket (no H at all: neither direction is feasible) gets diag < 0 and keeps c0."""
    op, S = load(DECK)
    T = torch.tensor([3000., 3000.])
    c0 = torch.tensor([[1., 1., 0.], [1., 0., 0.]])
    ck, diag = _kernel(op, S, T, c0.clone())
    assert diag[0] >= 0 and diag[1] < 0
    assert torch.equal(ck[1], c0[1])


def test_kernel_refuses_condensed_species(tmp_path):
    card = card_file(tmp_path, """reference-state: {Tref: 0., Pref: 1.e5}
species:
  - {name: dry, phase: gas, composition: {N: 2}, cv_R: 2.5}
  - {name: H2O, phase: gas, composition: {H: 2, O: 1}, cv_R: 3.}
  - {name: H2O(l), phase: liquid, composition: {H: 2, O: 1}, cv_R: 9.}
reactions:
  - {equation: H2O <=> H2O(l), type: nucleation, rate-constant: {formula: h2o_ideal}}
""", "cond.yaml")
    op, S = load(card)
    with pytest.raises(RuntimeError, match="gas"):
        _kernel(op, S, torch.tensor([300.]), torch.tensor([[1., 0.1, 0.]]))
