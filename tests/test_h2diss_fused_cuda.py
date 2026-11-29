"""fused-h2diss on CUDA: one kernel launch per call, no host reads, and the CPU fused answers.

Under use-h2-dissociation + fused-h2diss, the CPU path runs the scalar EOS (h2_dissociation_scalar.hpp)
as one at::parallel_for per call. On CUDA the same card used to fall back to the torch chains: ~480
launches for VT->P, ~11000 and one host read per Newton iteration for VU->T. Now VT->P, VT->U, VT->cv,
PVT->S, VU->T and PV->T on a CUDA fp64 card are one launch each, with no host read or sync, and agree
with the CPU fused path to 1e-12 (relative). ThermoX on the same card (through the eval hooks) agrees too.
"""
import pytest
import torch
import kintera
from kintera import ThermoOptions, ThermoX, ThermoY

torch.set_default_dtype(torch.float64)
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
CARD = ("reference-state: {Tref: 300.0, Pref: 1.0e5, use-h2-dissociation: true, fused-h2diss: true}\n"
        "species:\n- {name: H2, composition: {H: 1.6667, He: 0.16667}, cv_R: 2.5}\n")
# a host read of a device value; the profiler itself ends with one cudaDeviceSynchronize, not counted
HOST_READS = ("aten::_local_scalar_dense", "cudaStreamSynchronize")


def states(dev):
    T, c = torch.meshgrid(torch.linspace(300., 6000., 40), torch.logspace(-2., 4., 50), indexing="ij")
    return T.reshape(-1).to(dev), c.reshape(-1).to(dev)


def quantities(th, T, c):
    rho = c * kintera.species_weights()[0]
    V = th.compute("DY->V", (rho, torch.zeros(0, T.numel(), device=T.device)))
    P = th.compute("VT->P", (V, T))
    U = th.compute("VT->U", (V, T))
    return {"P": P, "U": U, "cv": th.compute("VT->cv", (V, T)), "S": th.compute("PVT->S", (P, V, T)),
            "VU->T": th.compute("VU->T", (V, U)), "PV->T": th.compute("PV->T", (P, V))}, V


def counts(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
    ev = prof.key_averages()
    launches = sum(e.count for e in ev if e.key.startswith("cudaLaunchKernel"))
    reads = sum(e.count for e in ev if e.key in HOST_READS or e.key.startswith("cudaMemcpy"))
    return launches, reads


def test_one_launch_no_host_read(tmp_path):
    (card := tmp_path / "h2.yaml").write_text(CARD)
    th = ThermoY(ThermoOptions.from_yaml(str(card)))
    th.to(torch.device("cuda"))
    T, c = states("cuda")
    q, V = quantities(th, T, c)  # warm-up: tables, seeds
    torch.cuda.synchronize()
    calls = {"VT->P": ("VT->P", (V, T)), "VT->U": ("VT->U", (V, T)), "VT->cv": ("VT->cv", (V, T)),
             "PVT->S": ("PVT->S", (q["P"], V, T)), "VU->T": ("VU->T", (V, q["U"])),
             "PV->T": ("PV->T", (q["P"], V))}
    for name, (key, args) in calls.items():
        launches, reads = counts(lambda: th.compute(key, args))
        assert launches <= 1, (name, launches)
        assert reads == 0, (name, reads)


def test_cuda_matches_cpu_fused(tmp_path):
    (card := tmp_path / "h2.yaml").write_text(CARD)
    res = {}
    for dev in ("cpu", "cuda"):
        th = ThermoY(ThermoOptions.from_yaml(str(card)))
        th.to(torch.device(dev))
        res[dev] = quantities(th, *states(dev))[0]
    for k, v in res["cpu"].items():
        # U is referenced to 0 at 300 K: scale it by max|U|, the others cell by cell
        den = v.abs().max() if k == "U" else v.abs()
        rel = ((res["cuda"][k].cpu() - v).abs() / den).max().item()
        assert rel <= 1e-12, (k, rel)
    x = {}
    for dev in ("cpu", "cuda"):  # ThermoX reaches the cz/cv/cp hooks
        thx = ThermoX(ThermoOptions.from_yaml(str(card)))
        thx.to(torch.device(dev))
        Tt = torch.tensor([2500., 3500., 4500.], device=dev)
        Pt = torch.tensor([1e4, 1e5, 1e6], device=dev)
        X = torch.ones(3, 1, device=dev)
        thx.extrapolate_dlnp(Tt, Pt, X, -0.1)
        x[dev] = (Tt.cpu(), thx.compute("TPX->V", (Tt, Pt, X)).cpu())
    for a, b in zip(x["cpu"], x["cuda"]):
        assert ((b - a).abs() / a.abs()).max().item() <= 1e-12
