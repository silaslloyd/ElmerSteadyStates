#!/usr/bin/env python3
"""The consistency check of the fully temperate steady states (the patch = the whole grounded bed, head at x = 0), WITHOUT a model run:
the sweep's own checks (ess.spectrum: cold bed nodes; patch_hydrology_cs, the steady water sheet on the patch from its melt and Phi0) on each
work/gl_ssa_gl549/branch_gl549s100<letter>/steady_temperate.npz. These states carry the melt (Temperature Loads / Boundary Weights) but not
the Stokes pressure, so Phi0 = -sigma_zz + rho_w g z_b uses the HYDROSTATIC pressure rho_i g (Zs - Zb) for -sigma_zz (marked "hydrostatic
pressure" in hydro_status). Writes check.csv beside each state, in the sweep.csv columns (x_head_km = 0), for plots/consistency_map.py.

    python3 jobs/temperate_check.py [--work work/gl_ssa_gl549] [--config FILE.toml]

--config: where [hydrology] is read (default: the newest work/.../refined/*.toml). Physical constants: the config's parameters.lua (the model's units, MPa m a), as in the sweep.
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ess.masks import _get, _on  # noqa: E402
from ess.spectrum import _bed, cs_sheet_params, melt_rate, patch_hydrology_cs, patch_mask, phi0_bed  # noqa: E402
from ess.case import eval_lua_parameters  # noqa: E402
from ess.config import load_config  # noqa: E402
from ess.statefile import find_name, load_state  # noqa: E402

COLS = ["d_km", "x_gl_km", "x_head_km", "converged", "newton_its", "rms_F", "n_cold_above_Tm", "hydro_ok", "hydro_status", "consistent", "h_min"]


def hydrostatic_pressure(s, g_ct, xpos, rhoi, grav):
    """rho_i g (Zs - Zb) at the bed nodes g_ct (x xpos, m): Zs from the state's Zs field on the min-y side, interpolated at the bed node's x;
    Zb the mapped bed coordinate there"""
    fields = s.layout.split(s.x)
    nm = next(n for n in s.layout.names if n.lower() == "zs")
    gs = next(b.gids for b in s.layout.blocks if b.name == nm)
    cx, cy, cz = (_get(s.diag, f"coordinate {c}") for c in (1, 2, 3))
    ys = _on(*cy, gs)
    side = np.isclose(ys, np.nanmin(ys))
    xs, zs = _on(*cx, gs)[side], np.asarray(fields[nm])[side]
    o = np.argsort(xs)
    zs_b = np.interp(xpos, xs[o], zs[o])
    zb = _on(*cz, g_ct)
    return rhoi * grav * np.maximum(zs_b - zb, 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work/gl_ssa_gl549")
    ap.add_argument("--config")
    a = ap.parse_args()
    cf = a.config or max(glob.glob(os.path.join(a.work, "refined", "*.toml")), key=os.path.getmtime)
    cfg = load_config(cf)
    hp = cs_sheet_params(cfg)
    P = eval_lua_parameters(cfg["_path"](cfg.get("case", {}).get("parameters", "case/parameters.lua")))   # the model's own units (MPa m a)
    RHOI, LW, RHOW, GRAV = P["rhoi"], P["Lw"], P["rhow"], P["gravity"]
    print(f"hydrology parameters from {cf}: {hp}; rhoi {RHOI:.4g}, rhow {RHOW:.4g}, g {GRAV:.4g}, Lw {LW:.4g} (parameters.lua)")
    for st in sorted(glob.glob(os.path.join(a.work, "branch_gl549s100*", "steady_temperate.npz"))):
        s = load_state(st)
        _, _, xg = patch_mask(s.frozen, s.diag, 1e12)           # every grounded node temperate; xg the grounding line (m)
        g_ct, xpos, grounded = _bed(s.frozen, s.diag)
        ct = _on(*s.frozen[find_name(s.frozen, "ColdTempMask")], g_ct, fill=0.0)
        ncold = int((grounded & (ct < 0)).sum())                 # cold nodes the state itself has (0 for a fully temperate bed)
        diag = dict(s.diag)
        o = np.argsort(g_ct)
        diag["Pressure"] = (g_ct[o], hydrostatic_pressure(s, g_ct, xpos, RHOI, GRAV)[o])
        m = melt_rate(diag, g_ct, RHOI, LW)
        phi = phi0_bed(diag, g_ct, RHOW, GRAV, s.layout, s.x)
        gr = grounded
        print(f"   inputs on {int(gr.sum())} grounded bed nodes: melt {np.nanmin(m[gr]):.3g} .. {np.nanmax(m[gr]):.3g} m/a ({int(np.isnan(m[gr]).sum())} NaN); "
              f"Phi0 {np.nanmin(phi[gr]):.4g} .. {np.nanmax(phi[gr]):.4g} ({int(np.isnan(phi[gr]).sum())} NaN); "
              f"hydrostatic P {np.nanmin(diag['Pressure'][1]):.4g} .. {np.nanmax(diag['Pressure'][1]):.4g}")
        ok, status, hrow, _ = patch_hydrology_cs(diag, s.layout, s.x, s.frozen, xg, xg, dict(hp, verbose=True), rhoi=RHOI, Lw=LW, rhow=RHOW, gravity=GRAV)
        bad = status == "no-diag"
        row = dict(d_km=xg / 1e3, x_gl_km=xg / 1e3, x_head_km=0.0, converged=1, newton_its=0, rms_F=0.0, n_cold_above_Tm=ncold,
                   hydro_ok="" if bad else int(bool(ok)), hydro_status=f"{status} (hydrostatic pressure)",
                   consistent="" if bad else int(bool(ok) and ncold == 0), h_min=hrow.get("h_min", ""))
        out = os.path.join(os.path.dirname(st), "check.csv")
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader(); w.writerow(row)
        print(f"{st}: p = {s.p:g} K, {ncold} cold nodes, hydrology {status} (ok {ok}), h_min {hrow.get('h_min', '')} -> {out}")


if __name__ == "__main__":
    main()
