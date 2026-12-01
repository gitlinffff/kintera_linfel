"""UV equilibrium of one gas-only reaction (H2 part 2, step 4): ThermoY.forward + VU->T vs fp64 torch.

The deck is bench/h2diss/h2h_he.yaml (He, H2, H; H2 <=> 2 H with an antoine Kp; NASA-9 u, cv). On the
harness's 20000 cells (bench/h2diss/driver.py states) the reference is built in fp64 torch: the TV
equilibrium c_ref at the cell's (T, V) from test_equilibrate_tv.reference_tv, and U = VT->U(c_ref, T).
The UV problem at (rho, U) then has the solution (T, c_ref), so ThermoY.forward (UV equilibrium) followed
by VU->T must return T and c_ref, from a cold start (all H as H2, the driver's VU_cold), from a warm
start (the equilibrium itself, VU_warm) and from a near start (the equilibrium at 1.02 T, VU_near).

Checked to 1e-12: T from VU->T (relative), every concentration of the reference (relative), and, at the
reference T, the mass action of the returned concentrations (|F| in ln units) and the energy balance
U(T, c_out) = U (relative to sum_i |U_i|); the H and He balance. The mass action and the energy are taken
at the reference T so that they measure the UV composition alone: the frozen VU->T inversion that the
driver applies afterwards carries its own rounding (about 6e-13 in T), which the T check covers.
The KKT route stops at the solver ftol (1e-6 in ln Kp), so it fails these bounds (RED); the
single-reaction route (equilibrate_uv_single) meets them (GREEN).

ThermoY.forward on this deck is one per-cell call (uv_single.h): on CUDA one kernel launch and no
memcpy (so no host read); on the CPU no torch compute op around the per-cell loop (allocations and
views only).
"""
import importlib.util
import os

import pytest
import torch
from kintera import ThermoOptions, ThermoY
from torch.profiler import ProfilerActivity, profile

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("tv_ref", os.path.join(HERE, "test_equilibrate_tv.py"))
tv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tv)

DECK = tv.DECK
NH, NHE = tv.NH, tv.NHE
DEVICES = tv.DEVICES
TOL = 1e-12


def problem(dev):
    """The cells, the reference equilibrium at (T, V), and U there."""
    T, c, c0 = tv.driver_states(dev)
    op, S = tv.load(DECK)
    S = S.to(dev)
    lnK = tv.log_k(op, S, T)
    c_ref = tv.reference_tv(T, c0, S, lnK)
    th = ThermoY(ThermoOptions.from_yaml(DECK))
    th.to(dev)
    mu = 1. / th.buffer("inv_mu")
    V = c_ref * mu
    U = th.compute("VT->U", (V, T))
    return dict(T=T, c=c, c0=c0, c_ref=c_ref, S=S, op=op, th=th, mu=mu, V=V, U=U, rho=V.sum(-1))


def solve(p, y0):
    th, rho, U = p["th"], p["rho"], p["U"]
    y = y0.clone()
    d = torch.zeros(rho.numel(), 1, device=rho.device)
    th.forward(rho, U, y, False, d)
    V = th.compute("DY->V", (rho, y))
    T = th.compute("VU->T", (V, U))
    return T, V / p["mu"], d.squeeze(-1)


def starts(p):
    rho, mu, c = p["rho"], p["mu"], p["c"]
    T, c0 = p["T"], p["c0"]
    lnK = tv.log_k(p["op"], p["S"], 1.02 * T)
    near = (tv.reference_tv(1.02 * T, c0, p["S"], lnK) * mu)[:, 1:] / rho.unsqueeze(-1)
    cold = torch.zeros(2, rho.numel(), device=rho.device)
    cold[0] = NH * c * mu[2] / rho  # all H as H2 (driver.py Generic.y_cold)
    warm = (p["V"][:, 1:] / rho.unsqueeze(-1)).T.contiguous()  # the equilibrium (VU_warm)
    return {"cold": cold, "warm": warm, "near": near.T.contiguous()}


def errors(p, T, c):
    S, op, Tr = p["S"], p["op"], p["T"]
    lnK = tv.log_k(op, S, Tr)
    F = tv.residual(c, S, lnK, Tr).abs().max().item()
    nH = 2 * c[:, 1] + c[:, 2]
    Vo = c * p["mu"]
    Uo = p["th"].compute("VT->U", (Vo, Tr))
    # the size of U's terms: sum_i |U_i|, each species alone at the returned state
    scale = torch.zeros_like(Uo)
    for i in range(Vo.shape[-1]):
        Vi = torch.zeros_like(Vo)
        Vi[:, i] = Vo[:, i]
        scale += p["th"].compute("VT->U", (Vi, Tr)).abs()
    scale = scale.clamp_min(1e-300)
    return {
        "T": tv.rel(T, p["T"]),
        "c_He": tv.rel(c[:, 0], p["c_ref"][:, 0]),
        "c_H2": tv.rel(c[:, 1], p["c_ref"][:, 1]),
        "c_H": tv.rel(c[:, 2], p["c_ref"][:, 2]),
        "mass_action": F,
        "H_balance": tv.rel(nH, NH * p["c"]),
        "He_balance": tv.rel(c[:, 0], NHE * p["c"]),
        "energy": ((Uo - p["U"]).abs() / scale).max().item(),
    }


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("start", ["cold", "warm", "near"])
def test_uv_single_reaction_matches_torch(dev, start):
    p = problem(torch.device(dev))
    T, c, d = solve(p, starts(p)[start])
    e = errors(p, T, c)
    print(dev, start, {k: f"{v:.2e}" for k, v in e.items()}, "failed cells", int((d < 0).sum()),
          "KKT fallback cells", int((d >= 1000).sum()))
    assert int((d < 0).sum()) == 0
    bad = {k: v for k, v in e.items() if not v <= TOL}
    assert not bad, f"{dev} {start}: above {TOL}: {bad}"


LAUNCH = ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernelEx")
# ops that allocate or view, but compute nothing
NO_COMPUTE = {"aten::empty", "aten::empty_strided", "aten::empty_like", "aten::permute",
              "aten::unsqueeze", "aten::as_strided", "aten::view", "aten::squeeze",
              "aten::select", "aten::narrow", "aten::expand", "aten::alias", "aten::detach",
              "aten::t", "aten::transpose", "aten::resize_"}


@pytest.mark.parametrize("dev", DEVICES)
def test_uv_single_reaction_forward_is_one_call(dev):
    p = problem(torch.device(dev))
    th, rho, U = p["th"], p["rho"], p["U"]
    y0 = starts(p)["warm"]
    d = torch.zeros(rho.numel(), 1, device=rho.device)
    for _ in range(2):  # tables, counters, active set and offsets made here
        th.forward(rho, U, y0.clone(), False, d)
    y = y0.clone()
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if dev == "cuda" else [])
    if dev == "cuda":
        torch.cuda.synchronize()
    with profile(activities=acts) as prof:
        th.forward(rho, U, y, False, d)
        if dev == "cuda":
            torch.cuda.synchronize()
    ev = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CPU]
    if dev == "cuda":
        launches = sum(1 for e in ev if e.name in LAUNCH)
        copies = [e.name for e in ev if "Memcpy" in e.name or "memcpy" in e.name]
        print(dev, "launches", launches, "copies", len(copies))
        assert launches == 1 and not copies, f"{launches} launches, copies {copies}"
    else:
        ops = sorted({e.name for e in ev if e.name.startswith("aten::")} - NO_COMPUTE)
        print(dev, "compute ops", ops)
        assert not ops, f"forward dispatches {ops}"
