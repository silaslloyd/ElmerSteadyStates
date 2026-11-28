#!/usr/bin/env python3
"""The consistency check of the fully temperate steady states (the patch = the whole grounded bed, head at x = 0): the sweep's own checks
(ess.spectrum: cold bed nodes above melting; patch_hydrology_cs, the steady water sheet on the patch) run on each
work/gl_ssa_gl549/branch_gl549s100<letter>/steady_temperate.npz. Writes check.csv beside each state, in the sweep.csv columns (x_head_km = 0),
for plots/consistency_map.py.

    python3 jobs/temperate_check.py [--work work/gl_ssa_gl549] [--config FILE.toml]

--config: where [hydrology] is read (default: the newest work/.../refined/*.toml). Physical constants are those of run_sweep_marine.
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ess.masks import _on  # noqa: E402
from ess.spectrum import _bed, cs_sheet_params, patch_hydrology_cs, patch_mask  # noqa: E402
from ess.statefile import find_name, load_state  # noqa: E402

COLS = ["d_km", "x_gl_km", "x_head_km", "converged", "newton_its", "rms_F", "n_cold_above_Tm", "hydro_ok", "hydro_status", "consistent", "h_min"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work/gl_ssa_gl549")
    ap.add_argument("--config")
    a = ap.parse_args()
    import tomllib
    cf = a.config or max(glob.glob(os.path.join(a.work, "refined", "*.toml")), key=os.path.getmtime)
    with open(cf, "rb") as f:
        hp = cs_sheet_params(tomllib.load(f))
    print(f"hydrology parameters from {cf}: {hp}")
    rhoi, Lw, rhow, gravity = 917.0, 3.34e5, 1028.0, 9.81 * 3.15576e7 ** 2
    for st in sorted(glob.glob(os.path.join(a.work, "branch_gl549s100*", "steady_temperate.npz"))):
        s = load_state(st)
        _, _, xg = patch_mask(s.frozen, s.diag, 1e12)           # every grounded node temperate; xg the grounding line (m)
        g_ct, xpos, grounded = _bed(s.frozen, s.diag)
        ct = _on(*s.frozen[find_name(s.frozen, "ColdTempMask")], g_ct, fill=0.0)
        ncold = int((grounded & (ct < 0)).sum())                 # cold nodes the state itself has (0 for a fully temperate bed)
        ok, status, hrow, _ = patch_hydrology_cs(s.diag, s.layout, s.x, s.frozen, xg, xg, hp, rhoi=rhoi, Lw=Lw, rhow=rhow, gravity=gravity)
        row = dict(d_km=xg / 1e3, x_gl_km=xg / 1e3, x_head_km=0.0, converged=1, newton_its=0, rms_F=0.0, n_cold_above_Tm=ncold,
                   hydro_ok=int(bool(ok)) if status != "no-diag" else "", hydro_status=status,
                   consistent=int(bool(ok) and ncold == 0) if status != "no-diag" else "", h_min=hrow.get("h_min", ""))
        out = os.path.join(os.path.dirname(st), "check.csv")
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader(); w.writerow(row)
        print(f"{st}: p = {s.p:g} K, {ncold} cold nodes, hydrology {status} (ok {ok}) -> {out}")
        if status == "no-diag":
            print("   diagnostics in the state: " + ", ".join(sorted(s.diag)))


if __name__ == "__main__":
    main()
