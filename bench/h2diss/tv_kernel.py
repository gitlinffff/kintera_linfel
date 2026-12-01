#!/usr/bin/env python3
"""TV_equilibrium row through the step-2 kernel (kintera.equilibrate_tv) on the harness's 20000 cells.

usage: tv_kernel.py DEVICE [--reps 10]

Same states, timing helper and method as driver.py --time (median of `reps` calls after 2 warm-ups,
torch.cuda.synchronize() around each call on CUDA, one thread on the CPU). Rows:
  TV_equilibrium_kernel: the whole route that Generic.equil_TV performs, (T, c) -> x, P: build
                         c0 = [nHe c, nH/2 c, 0], equilibrate in place, x = c / sum c, P = sum c R T;
  TV_kernel_only:        the equilibrate_tv call alone on a prepared copy of c0.
Also prints the kernel's agreement with Generic.equil_TV (default ftol) on x.
"""
import argparse, json, os, sys, time
import torch
import kintera
from kintera import ThermoOptions, ThermoX

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import driver  # noqa: E402

torch.set_default_dtype(torch.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("device"); ap.add_argument("--reps", type=int, default=10)
    a = ap.parse_args()
    dev = torch.device(a.device)
    if dev.type == "cpu":
        torch.set_num_threads(1)
    card = os.path.join(HERE, os.environ.get("KCARD", "h2h_he.yaml"))
    op = ThermoOptions.from_yaml(card)
    S = ThermoX(op).buffer("stoich").to(dev)
    T_np, c_np = driver.states()
    T = torch.tensor(T_np, device=dev); c = torch.tensor(c_np, device=dev)
    R = kintera.constants.Rgas

    def route():
        conc = torch.stack([driver.NHE * c, driver.NH / 2 * c, torch.zeros_like(c)], -1)
        diag = kintera.equilibrate_tv(T, conc, S, op)
        tot = conc.sum(-1)
        return conc / tot.unsqueeze(-1), tot * R * T, diag

    c0 = torch.stack([driver.NHE * c, driver.NH / 2 * c, torch.zeros_like(c)], -1)
    work = c0.clone()

    def kernel_only():
        work.copy_(c0)  # restore the start state (not counted as solver work, but inside the timing)
        kintera.equilibrate_tv(T, work, S, op)

    x, P, diag = route()
    g = driver.Generic(dev)
    xd, Pd, bad = g.equil_TV(T, c)
    agree = ((x - xd).abs() / xd.abs().clamp_min(1e-300)).max().item()
    tm = {"threads": torch.get_num_threads(), "device": a.device, "N": T.numel(),
          "failed_cells": int((diag < 0).sum()), "max_rel_x_vs_equil_TV": agree,
          "max_rel_P_vs_equil_TV": ((P - Pd).abs() / Pd).max().item()}
    tm["TV_equilibrium_kernel"] = driver.timed(route, dev, a.reps)
    tm["TV_kernel_only"] = driver.timed(kernel_only, dev, a.reps)
    tm["TV_equilibrium_secant"] = driver.timed(lambda: g.equil_TV(T, c), dev, a.reps)
    print("TIMING " + json.dumps(tm))


if __name__ == "__main__":
    main()
