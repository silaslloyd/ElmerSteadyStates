#!/usr/bin/env python3
"""The states the Arnoldi runs (<work>/stability/state_NNNNN*/) were started from, at one surface temperature.

    python3 jobs/arnoldi_states.py [--tsurf 270.15] [--work work/gl_ssa_gl549]

Per folder: its Tsurf (stability.npz p; else the _T<K>p<frac> tag; else the matched state's p) and its state: every
<work>/**/points/state_NNNNN.npz (remesh points first) whose p matches and whose state vector is as long as the Arnoldi's
(stability.npz x, else arnoldi.npz V). Prints one line per folder at that Tsurf:
    PICK <folder name> <state path> d_km <d> nx <entries>
"""
import argparse
import glob
import os
import re

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--tsurf", type=float, default=270.15)
ap.add_argument("--work", default="work/gl_ssa_gl549")
ap.add_argument("--tol", type=float, default=0.02)
a = ap.parse_args()
for fo in sorted(glob.glob(f"{a.work}/stability/state_*")):
    if not os.path.isdir(fo):
        continue
    m = re.search(r"state_(\d+)(?:_T(\d+)p(\d+))?", os.path.basename(fo))
    if not m:
        continue
    T, n = (float(f"{m.group(2)}.{m.group(3)}") if m.group(2) else None), None
    try:
        if os.path.exists(f"{fo}/stability.npz"):
            with np.load(f"{fo}/stability.npz") as z:
                T, n = float(z["p"]), int(z["x"].size)
        elif os.path.exists(f"{fo}/arnoldi.npz"):
            with np.load(f"{fo}/arnoldi.npz") as z:
                n = int(z["V"].shape[1])           # as plots/find_stability_state.py
    except Exception as e:                       # noqa: BLE001
        print(f"# {fo}: {e}")
    if T is not None and abs(T - a.tsurf) > a.tol:
        continue
    rem = sorted(glob.glob(f"{a.work}/remesh_*/seg_*/points/state_{m.group(1)}.npz"))
    rest = sorted(set(glob.glob(f"{a.work}/**/points/state_{m.group(1)}.npz", recursive=True)) - set(rem), key=os.path.getmtime, reverse=True)
    hit = None
    for c in rem + rest:
        try:
            with np.load(c) as z:
                p, nx = float(z["p"]), int(z["x"].size)
                d = float(z["meta::sweep_d"]) / 1e3 if "meta::sweep_d" in z.files else float("nan")
        except Exception:                        # noqa: BLE001
            continue
        if abs(p - a.tsurf) > a.tol or (T is not None and abs(p - T) > a.tol):
            continue
        if n is not None and nx != n:
            continue
        hit = (c, d, nx)
        break
    if hit:
        print(f"PICK {os.path.basename(fo)} {hit[0]} d_km {hit[1]:.2f} nx {hit[2]}")
    elif T is not None:
        print(f"# {os.path.basename(fo)}: Tsurf {T:g}, no matching state found")
