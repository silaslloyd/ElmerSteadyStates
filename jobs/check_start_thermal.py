#!/usr/bin/env python3
"""Thermal consistency of an extrapolation check's start states: the number of cold grounded bed nodes (outside the temperate patch) whose bed
temperature is above melting, the largest excess and where the worst ones are (x, km). Same test as `ess sweep` (n_cold_above_Tm).
    cd <the repo> && python3 jobs/check_start_thermal.py work/gl_ssa_gl549/extrap_sweep_gl549s100r_c_h350
(reads start.npz, the extrapolated state, and heat.npz, after the steady heat solve; --d-km if a file has no sweep_d)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ess.spectrum import T0, _bed, basal_temperature, patch_mask      # noqa: E402
from ess.statefile import load_state                                 # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
dkm = None
if "--d-km" in sys.argv:
    dkm = float(sys.argv[sys.argv.index("--d-km") + 1])
    args = [a for a in args if a != str(dkm) and a != sys.argv[sys.argv.index("--d-km") + 1]]
folder = args[0]
TOL = 1e-6                                           # K: within it of melting counts as AT melting (rounding), above it as above
d_start = None
for name in ("start.npz", "heat.npz"):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        print(f"{name}: not there")
        continue
    s = load_state(path)
    d = dkm * 1e3 if dkm is not None else float(s.meta["sweep_d"]) if "sweep_d" in s.meta else d_start     # heat.npz: the d of start.npz
    d_start = d if d_start is None else d_start
    if d is None:
        print(f"{name}: no sweep_d in the file, give --d-km")
        continue
    g_ct, ct, xg = patch_mask(s.frozen, s.diag, d)
    Tb = basal_temperature(s.layout, s.x, g_ct)
    _, xpos, grounded = _bed(s.frozen, s.diag)
    cold = grounded & (ct < 0)
    ex = np.where(cold, Tb - T0, -np.inf)
    hot = ex > TOL
    at = (np.abs(ex) <= TOL) & cold
    print(f"{name}: patch d = {d / 1e3:.2f} km (head x = {(xg - d) / 1e3:.2f} km); cold bed nodes {int(cold.sum())}: "
          f"{int(hot.sum())} above melting (> {TOL:g} K), {int(at.sum())} at melting; largest bed temperature {Tb[cold].max() - T0:+.4f} K relative to melting")
    if at.any():
        print(f"    at-melting nodes span x = {xpos[at].min() / 1e3:.1f} .. {xpos[at].max() / 1e3:.1f} km")
    if hot.any():
        i = np.argsort(-ex)[:5]
        for j in i:
            print(f"    x = {xpos[j] / 1e3:8.2f} km  excess {ex[j]:+.4f} K")
        xs = xpos[hot] / 1e3
        print(f"    above-melting nodes span x = {xs.min():.1f} .. {xs.max():.1f} km")
