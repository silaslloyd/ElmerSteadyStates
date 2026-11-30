#!/usr/bin/env python3
"""Bed, ice base, surface and thickness along x for a converged marine state, and the flotation function f(x) = bed + (rho_i / rho_w) H whose zero
is the grounding line (f > 0: grounded). Prints f and its slope |f'| every STEP km, and the vertical bed offset that would move the grounding line to
each of the targets, to first order and at fixed ice geometry: offset = integral of |f'| ... in practice f(x_target) read off the profile = how far
the bed would have to rise for the GROUNDED condition to hold there (offset = -f(x_target) when f(x_target) < 0).
    python3 plots/bed_profile.py STATE.npz [--step 25] [--targets 800 900 1000]
STATE.npz: a state in a sweep's points/ folder (state_NNNNN.npz). The ice geometry beyond the grounding line is the shelf's.
"""
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
from ess.statefile import load_state  # noqa: E402

RHO = 917.0 / 1028.0


def main():
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    step, targets = 25.0, [800.0, 900.0, 1000.0]
    if "--step" in a:
        i = a.index("--step"); step = float(a[i + 1]); del a[i:i + 2]
    if "--targets" in a:
        i = a.index("--targets"); targets = [float(t) for t in a[i + 1:]]; del a[i:]
    st = load_state(a[0])
    lay, x = st.layout, st.x
    sl = lay.slices()
    blk = {b.name.lower(): b for b in lay.blocks}
    look = lambda d, name: next(v for k, v in d.items() if k.lower() == name)
    gx, X = look(st.diag, "coordinate 1")
    xo = dict(zip(gx.tolist(), X))
    bg, B = look(st.frozen, "bedrock")
    bo = dict(zip(bg.tolist(), B))

    def prof(name):
        b = blk[name]
        xs = np.array([xo.get(g, np.nan) for g in b.gids]) / 1e3
        v = x[sl[b.name]]                         # the saved state vector is in physical units (m): no division by the block scale
        bed = np.array([bo.get(g, np.nan) for g in b.gids])
        k = np.isfinite(xs)
        o = np.argsort(xs[k])
        xu, iu = np.unique(np.round(xs[k][o], 3), return_index=True)
        return xu, v[k][o][iu], bed[k][o][iu]

    xs_, zs, _ = prof("zs")
    xb_, zb, bed = prof("zb")
    xg = np.arange(max(xs_[0], xb_[0]), min(xs_[-1], xb_[-1]) + 1e-6, 1.0)
    Zs, Zb, Bed = (np.interp(xg, xs_, zs), np.interp(xg, xb_, zb), np.interp(xg, xb_, np.where(np.isfinite(bed), bed, np.nan)))
    H = Zs - Zb
    grounded = np.abs(Zb - Bed) < 1.0
    xgl = xg[grounded].max() if grounded.any() else float("nan")
    print(f"state {a[0]}: grounding line (last grounded node) at x = {xgl:.1f} km")
    print(f"{'x km':>7} {'bed m':>9} {'base m':>9} {'surf m':>9} {'H m':>8} {'f=bed+0.892H':>13} {'|f_prime| m/km':>15}")
    f = Bed + RHO * H
    ok = np.isfinite(f)
    for xq in np.arange(np.ceil(xg[0] / step) * step, xg[-1] + 1e-6, step):
        j = int(np.argmin(np.abs(xg - xq)))
        j0, j1 = max(j - 10, 0), min(j + 10, len(xg) - 1)
        fp = (f[j1] - f[j0]) / (xg[j1] - xg[j0]) if ok[j0] and ok[j1] else float("nan")
        print(f"{xg[j]:7.0f} {Bed[j]:9.1f} {Zb[j]:9.1f} {Zs[j]:9.1f} {H[j]:8.1f} {f[j]:13.1f} {abs(fp):15.2f}")
    print()
    print("fixed-geometry first-order estimate (ice thickness left as it is: the real answer needs a new Newton solve on the raised bed):")
    print(f"  (the profile ends at x = {xg[-1]:.0f} km: targets beyond that are off this mesh)")
    for t in targets:
        j = int(np.argmin(np.abs(xg - t)))
        if t > xg[-1]:
            print(f"  x = {t:g} km: beyond the end of the domain ({xg[-1]:.0f} km): no bed there")
        elif np.isfinite(f[j]):
            print(f"  grounding line at x = {t:g} km: bed up by {max(-f[j], 0.0):.0f} m (f there = {f[j]:+.0f} m)")
        else:
            print(f"  x = {t:g} km: no bed value there (beyond the grid or on the shelf)")


if __name__ == "__main__":
    main()
