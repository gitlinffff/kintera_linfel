# H2 use-h2-cp bitwise check: main vs feat/h2-cp-frozen

A review aid for the `h2-cp-mode: frozen` PR. It is not part of that PR's diff.
It checks that `normal` and `equilibrium` are byte-for-byte unchanged between two kintera builds.

`h2_bitwise_dump.py` needs only torch and an importable kintera build.
For each mode it dumps:
- pure H2 at 1 bar, 2000 T from 10 to 3000 K: `TV->cp`, `VT->U`, `TPV->S`;
- an H2 + NH3 + NH3(c) UV equilibrium (`ThermoY.forward`) on 8 cells at 150-170 K: T, y, U and diag.

Each mode runs in its own interpreter, because kintera's species registry is global.

## Commands

```bash
# 1. main build (chengcli/kintera 944b5b24) on the Python path
python h2_bitwise_dump.py dump main.pt --device cuda      # or --device cpu

# 2. head build (feat/h2-cp-frozen 112b7837) on the Python path
python h2_bitwise_dump.py dump head.pt --device cuda --modes normal,equilibrium,frozen

# 3. compare: exit 0 and "ALL BITWISE IDENTICAL" when every common array matches
python h2_bitwise_dump.py compare main.pt head.pt
```

Arrays present in only one dump (the `frozen/*` keys) are listed and not compared.
Compare dumps made on the same device only: CPU against CUDA is not expected to be bitwise.

CPU result (GCC 11.5.0, torch 2.10.0+cu126): all 16 normal and equilibrium arrays are identical.
