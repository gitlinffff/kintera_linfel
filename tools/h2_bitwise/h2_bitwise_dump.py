"""Dump H2 use-h2-cp thermo of one kintera build, or compare two dumps byte for byte.

  python h2_bitwise_dump.py dump OUT.pt [--device cpu|cuda] [--modes normal,equilibrium]
  python h2_bitwise_dump.py compare A.pt B.pt

Per mode (each in its own interpreter; kintera's species registry is global):
  pure H2 at 1 bar, 2000 T from 10 to 3000 K: TV->cp, VT->U (ThermoY), TPV->S (ThermoX);
  H2 + NH3 + NH3(c) card (as test_thermo.cpp D12): ThermoY.forward UV equilibrium on
  8 cells near 160 K, the returned T and the mass fractions.
"""
import hashlib, json, subprocess, sys

H2 = """
reference-state: {Tref: 300.0, Pref: 1.0e5, use-h2-cp: true, h2-cp-mode: %s}
species:
- {name: H2, composition: {H: 2}, cv_R: 2.5}
"""
UV = """
reference-state: {Tref: 300., Pref: 1.e5, use-h2-cp: true, h2-cp-mode: %s}
species:
- {name: H2, composition: {H: 2}, cv_R: 2.5}
- {name: NH3, composition: {N: 1, H: 3}, cv_R: 2.5, u0_R: 0.}
- {name: NH3(c), composition: {N: 1, H: 3}, cv_R: 9.0, u0_R: -5520.}
reactions:
- {equation: 'NH3 <=> NH3(c)', type: nucleation, rate-constant: {formula: nh3_ideal}}
dynamics: {equation-of-state: {max-iter: 50}}
"""

CHILD = r"""
import sys, tempfile, torch
torch.set_default_dtype(torch.float64)
from kintera import ThermoX, ThermoY, ThermoOptions
mode, dev, out = sys.argv[1], torch.device(sys.argv[2]), sys.argv[3]
def card(txt):
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False); f.write(txt % mode); f.close()
    return ThermoOptions.from_yaml(f.name)
op = card(sys.argv[4]); tx, ty = ThermoX(op), ThermoY(op); tx.to(dev); ty.to(dev)
T = torch.linspace(10.0, 3000.0, 2000, device=dev); n = torch.ones(2000, 1, device=dev)
res = {"T": T, "cp": tx.compute("TV->cp", (T, n)), "U": ty.compute("VT->U", (n, T)),
       "S": tx.compute("TPV->S", (T, 1e5 * torch.ones_like(T), n))}
op2 = card(sys.argv[5]); th = ThermoY(op2); th.to(dev)
mu = 1.0 / th.inv_mu
T0 = torch.linspace(150.0, 170.0, 8, device=dev)
y = torch.zeros(2, 8, device=dev); y[0] = 0.02; y[1] = 0.0      # NH3 vapor, NH3(c)
rho = torch.full((8,), 0.1, device=dev)
V = th.compute("DY->V", (rho, y))
U = th.compute("VT->U", (V, T0))
y2 = y.clone(); diag = torch.zeros(8, 1, device=dev)
th.forward(rho, U, y2, diag=diag)
V2 = th.compute("DY->V", (rho, y2))
res.update({"uv_U": U, "uv_y": y2, "uv_T": th.compute("VU->T", (V2, U)), "uv_diag": diag})
torch.save({k: v.cpu() for k, v in res.items()}, out)
"""

def dump(out, device, modes):
    import torch
    allres = {}
    for m in modes:
        tmp = out + "." + m
        r = subprocess.run([sys.executable, "-c", CHILD, m, device, tmp, H2, UV], capture_output=True, text=True)
        if r.returncode:
            sys.exit("mode %s failed:\n%s" % (m, r.stderr[-3000:]))
        allres.update({m + "/" + k: v for k, v in torch.load(tmp).items()})
    torch.save(allres, out)
    for k, v in allres.items():
        print(k, tuple(v.shape), hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest()[:16])

def compare(a, b):
    import torch
    A, B = torch.load(a), torch.load(b)
    common = sorted(set(A) & set(B))
    extra = sorted(set(A) ^ set(B))
    ok = bool(common)
    if extra:
        print("only in one dump (not compared):", " ".join(extra))
    for k in common:
        ba, bb = A[k].contiguous().numpy().tobytes(), B[k].contiguous().numpy().tobytes()
        same = ba == bb
        ok &= same
        diff = "" if same else " max|diff| %.3e" % (A[k] - B[k]).abs().max().item()
        print("%-22s %s %s%s" % (k, "IDENTICAL" if same else "DIFFERENT", hashlib.sha256(ba).hexdigest()[:16], diff))
    print("ALL BITWISE IDENTICAL" if ok else "NOT IDENTICAL"); sys.exit(0 if ok else 1)

if __name__ == "__main__":
    if sys.argv[1] == "dump":
        dev = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
        modes = sys.argv[sys.argv.index("--modes") + 1].split(",") if "--modes" in sys.argv else ["normal", "equilibrium"]
        dump(sys.argv[2], dev, modes)
    else:
        compare(sys.argv[2], sys.argv[3])
