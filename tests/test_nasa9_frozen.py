"""Frozen-composition U, cv and S on a use-nasa9-cp card: one fused per-cell call, NASA-9 to 1e-12.

examples/h2_dissociation_nasa9.yaml (He, H2, H; NASA-9 u, cv, s). VT->U, VT->cv and PVT->S used to run the
eval_nasa9 torch chains (~370 aten ops for VT->U on the CPU, ~150 kernel launches on CUDA). They are now one
per-cell call (nasa9_frozen.h): a handful of aten ops on the CPU, one kernel and no host read on CUDA. The
values follow kintera's NASA-9 definitions, checked here in numpy from data/nasa9.dat and the deck's
u0_R, s0_R, cv_R (cp held at its end value outside 200-6000 K): 1e-12 relative to the field's max.
"""
import pathlib
import re

import numpy as np
import pytest
import torch
import yaml
from kintera import ThermoOptions, ThermoY, constants

torch.set_default_dtype(torch.float64)
ROOT = pathlib.Path(__file__).resolve().parents[1]
CARD = ROOT / "examples" / "h2_dissociation_nasa9.yaml"
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
R, T0, TLO, THI = constants.Rgas, 300., 200., 6000.


def nasa9(name, T):
    """h/R, cp/R, s/R with cp held at its value at the nearer end outside 200-6000 K."""
    lines = (ROOT / "data" / "nasa9.dat").read_text().splitlines()
    i = [l.strip() for l in lines].index(name)
    v = np.array([float(x) for x in re.findall(r"-?\d\.\d+E[+-]\d+", " ".join(lines[i + 1:i + 5]))])
    Tc = np.clip(T, TLO, THI)
    a = np.where((Tc >= 1000.)[:, None], v[10:20], v[:10]).T  # a0..a6, 0, b1, b2
    cp = a[0] / Tc**2 + a[1] / Tc + a[2] + a[3] * Tc + a[4] * Tc**2 + a[5] * Tc**3 + a[6] * Tc**4
    h = (-a[0] / Tc + a[1] * np.log(Tc) + a[2] * Tc + a[3] * Tc**2 / 2 + a[4] * Tc**3 / 3
         + a[5] * Tc**4 / 4 + a[6] * Tc**5 / 5 + a[8]) + cp * (T - Tc)
    s = (-a[0] / (2 * Tc**2) - a[1] / Tc + a[2] * np.log(Tc) + a[3] * Tc + a[4] * Tc**2 / 2
         + a[5] * Tc**3 / 3 + a[6] * Tc**4 / 4 + a[9]) + cp * np.log(T / Tc)
    return h, cp, s


def reference(T, conc, P):
    """kintera's NASA-9 U, cv, S [per m^3] (Tref 0: uref = u0_R, sref = s0_R + ln Pref)."""
    card = yaml.safe_load(CARD.read_text())
    pref = float(card["reference-state"]["Pref"])  # PyYAML reads "1.e5" as a string
    U = np.zeros_like(T); cv = np.zeros_like(T); S = np.zeros_like(T)
    x = conc / conc.sum(-1, keepdims=True)
    for j, sp in enumerate(card["species"]):
        h, cp, s = nasa9(sp["name"], T)
        h0, _, s0 = nasa9(sp["name"], np.array([T0]))
        cpg = sp["cv_R"] + 1
        u = sp["u0_R"] + T0 * sp["cv_R"] + (h - h0) - (T - T0)
        sj = sp["s0_R"] + np.log(pref) + cpg * np.log(T0) + s - s0 - np.log(P) - np.log(np.maximum(x[:, j], 1e-300))
        U += conc[:, j] * u * R; cv += conc[:, j] * (cp - 1) * R; S += conc[:, j] * sj * R
    return U, cv, S


def counts(fn, cuda):
    acts = [torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if cuda else [])
    with torch.profiler.profile(activities=acts) as prof:
        fn()
    ev = prof.key_averages()
    ops = sum(e.count for e in ev if e.key.startswith("aten::"))
    launches = sum(e.count for e in ev if e.key.startswith("cudaLaunchKernel"))
    reads = sum(e.count for e in ev if e.key in ("aten::_local_scalar_dense", "cudaStreamSynchronize")
                or e.key.startswith("cudaMemcpy"))
    return ops, launches, reads


@pytest.mark.parametrize("device", DEVICES)
def test_frozen_u_cv_s(device):
    dev = torch.device(device)
    th = ThermoY(ThermoOptions.from_yaml(str(CARD)))
    th.to(dev)
    rng = np.random.default_rng(7)
    n = 4000
    T = np.concatenate([np.linspace(150., 7000., n - 4), [200., 999.9, 1000., 6000.]])
    x = rng.dirichlet([1., 1., 1.], n)
    x[:50, 2] = 0.  # an absent species
    x /= x.sum(-1, keepdims=True)
    conc = x * np.logspace(-2, 4, n)[:, None]  # mol/m^3
    inv_mu = th.buffer("inv_mu").cpu().numpy()
    Tt = torch.tensor(T, device=dev)
    V = torch.tensor(conc / inv_mu, device=dev)  # kg/m^3 per species
    P = th.compute("VT->P", (V, Tt))
    out = {k: th.compute(k, args) for k, args in [("VT->U", (V, Tt)), ("VT->cv", (V, Tt)),
                                                  ("PVT->S", (P, V, Tt))]}
    ref = dict(zip(("VT->U", "VT->cv", "PVT->S"), reference(T, conc, P.cpu().numpy())))
    for k in out:
        got = out[k].cpu().numpy()
        rel = np.abs(got - ref[k]).max() / np.abs(ref[k]).max()
        assert rel <= 1e-12, (k, rel)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    for k, args in [("VT->U", (V, Tt)), ("VT->cv", (V, Tt)), ("PVT->S", (P, V, Tt))]:
        ops, launches, reads = counts(lambda: th.compute(k, args), dev.type == "cuda")
        assert reads == 0, (k, reads)
        if dev.type == "cuda":
            assert launches <= 1, (k, launches)
        else:
            assert ops <= 8, (k, ops)
