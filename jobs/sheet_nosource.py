#!/usr/bin/env python3
"""How close the steady CS water sheet of a flowline state's temperate patch is to the sheet with NO source (no melt).

    python3 jobs/sheet_nosource.py STATE.npz CONFIG [--every KM]

The steady sheet (ess/spectrum.py hydrology_cs, as jobs/steady_sheet_state.py / patch_hydrology_cs compute it: melt
and Phi0 binned every 250 m on the patch, h = hr at the grounding line, integrated upstream) solves
    q(x) = int_head^x m,   q = -K(N(h)) (Phi0' - dN/dx),   N = N0 hr / h.
Without a source, q = 0: dN/dx = Phi0', i.e. N(x) = N0 + Phi0(x) - Phi0(x_gl): the hydraulic potential flat, the sheet
set by the geometry alone. The melt only adds the gradient q / K(N) needed to carry its water.
Prints both sheets (h, N) every --every km (default 10) and the largest differences, and the ratio |q / K| / |Phi0'|:
how much of the potential gradient the flux takes (0: the sheet is the no-source one; ~1: the flux dominates).
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ess.case import eval_lua_parameters  # noqa: E402
from ess.config import load_config  # noqa: E402
from ess.masks import _on  # noqa: E402
from ess.spectrum import (_bed, cs_K, cs_N, cs_sheet_params, fill_columns, hydrology_cs, melt_rate,  # noqa: E402
                          phi0_bed)
from ess.statefile import find_name, load_state  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("state")
    ap.add_argument("config")
    ap.add_argument("--every", type=float, default=10.0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    hp = dict(cs_sheet_params(cfg))
    P = eval_lua_parameters(os.path.join(ROOT, cfg.get("case", {}).get("parameters") or "case/parameters_fine2x.lua"))
    s = load_state(a.state)
    g, xpos, grounded = _bed(s.frozen, s.diag)
    ct = _on(*s.frozen[find_name(s.frozen, "ColdTempMask")], g)
    temp = grounded & (ct > 0)
    xg = float(xpos[grounded].max())
    d = xg - float(xpos[temp].min()) if temp.any() else 0.0
    # the same inputs as patch_hydrology_cs
    m = melt_rate(s.diag, g, P["rhoi"], P["Lw"])
    phi0 = phi0_bed(s.diag, g, P["rhow"], P["gravity"], s.layout, s.x)
    if m is None or phi0 is None:
        raise SystemExit("the state has no Temperature Loads / Boundary Weights / Pressure in its diagnostics")
    dxb = 250.0
    inp = grounded & (xpos >= xg - d - 1.0)
    edges = np.arange(xg - d, xg + dxb, dxb)
    b = np.clip(np.digitize(xpos[inp], edges) - 1, 0, len(edges) - 2)
    xb = 0.5 * (edges[:-1] + edges[1:])
    mb = fill_columns(xb, [m[inp][b == i] for i in range(len(xb))])
    pb = fill_columns(xb, [phi0[inp][b == i] for i in range(len(xb))])

    h1, q1, ok1, st1 = hydrology_cs(xb, mb, pb, hp)                    # with the melt
    h0, q0, ok0, st0 = hydrology_cs(xb, np.zeros_like(mb), pb, hp)    # no source
    N1 = np.array([cs_N(v, hp) if np.isfinite(v) else np.nan for v in h1])
    N0 = np.array([cs_N(v, hp) if np.isfinite(v) else np.nan for v in h0])
    # the analytic no-source sheet, as a check: N = N0 + Phi0 - Phi0(gl)
    Na = hp["N0"] + pb - pb[-1]
    dphi = np.gradient(pb, xb)
    K1 = np.array([cs_K(n, hp) if np.isfinite(n) else np.nan for n in N1])
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.abs(q1 / K1) / np.abs(dphi)

    print(f"{a.state}: patch {xg / 1e3 - d / 1e3:.2f} .. {xg / 1e3:.2f} km ({d / 1e3:.1f} km), {len(xb)} bins; "
          f"sheet N0 {hp['N0']:g} MPa, hr {hp['hr']:g} m (N and Phi0 in MPa: Elmer/Ice units)")
    print(f"  with melt: status {st1};  no source: status {st0}")
    print(f"  melt on the patch: mean {np.nanmean(mb):.3g} m/yr (as the state stores it), flux at the GL q {q1[-1]:.4g}")
    print(f"{'x (km)':>8} {'h melt (m)':>11} {'h none (m)':>11} {'dh/h':>8} {'N melt (MPa)':>13} {'N none':>9} "
          f"{'N analytic':>10} {'|q/K| / |Phi0prime|':>20}")
    step = max(1, int(round(a.every * 1e3 / dxb)))
    for i in list(range(0, len(xb), step)) + [len(xb) - 1]:
        dh = (h1[i] - h0[i]) / h0[i] if np.isfinite(h0[i]) and h0[i] > 0 else np.nan
        print(f"{xb[i] / 1e3:8.2f} {h1[i]:11.4g} {h0[i]:11.4g} {dh:+8.3f} {N1[i]:13.4g} {N0[i]:9.4g} "
              f"{Na[i]:10.4g} {ratio[i]:20.3g}")
    both = np.isfinite(h1) & np.isfinite(h0) & (h0 > 0)
    if both.any():
        rel = np.abs(h1[both] - h0[both]) / h0[both]
        k = np.argmax(rel)
        relN = np.abs(N1[both] - N0[both]) / N0[both]
        print(f"largest |h - h_none| / h_none {rel.max():.3g} at x {xb[both][k] / 1e3:.2f} km; median {np.median(rel):.3g}; "
              f"largest |N - N_none| / N_none {relN.max():.3g}")
        r = ratio[both & np.isfinite(ratio)]
        if len(r):
            print(f"|q/K| / |Phi0'|: median {np.median(r):.3g}, 90th percentile {np.percentile(r, 90):.3g}, max {r.max():.3g}")
    else:
        print("no bins where both sheets exist")


if __name__ == "__main__":
    main()
