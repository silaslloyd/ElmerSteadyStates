#!/usr/bin/env python3
"""Where did the flow change between two states ON THE SAME MESH (e.g. a run's start state and its checkpoint)?
Per column: surface speed and basal speed in A and B, the change, floating or grounded (GroundedMask), the ice
thickness, and the column-mean temperature change. Printed: totals for grounded and floating ice, along-flow bins
(across-strip means), and the columns with the largest surface-speed change.

    python3 plots/vel_change.py A.npz B.npz [--bin 5] [--top 20]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cross_section_3d import rec_of  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ess.statefile import load_state  # noqa: E402


def columns(path):
    s = load_state(path)
    gX, X = rec_of(s, "coordinate 1")
    _, Y = rec_of(s, "coordinate 2")
    _, Z = rec_of(s, "coordinate 3")
    o = np.argsort(gX)
    gs = gX[o]
    pos = lambda g: o[np.searchsorted(gs, np.asarray(g))]

    def on(name):
        g, v = rec_of(s, name)
        out = np.full(len(gX), np.nan)
        out[pos(g)] = v
        return out
    U = [on(f"velocity {c}") for c in (1, 2, 3)]
    sp = np.sqrt(U[0] ** 2 + U[1] ** 2 + U[2] ** 2)
    T = on("temperature")
    try:
        gm = on("groundedmask")
    except SystemExit:
        gm = np.full(len(gX), np.nan)
    ice = np.isfinite(U[0])
    key = np.round(X).astype(np.int64) * 10 ** 8 + np.round(Y).astype(np.int64)
    k = key[ice]
    uk, ci = np.unique(k, return_inverse=True)
    z, v, t, g = Z[ice], sp[ice], T[ice], gm[ice]
    n = len(uk)
    top = np.full(n, -1); bot = np.full(n, -1)
    zt = np.full(n, -np.inf); zb = np.full(n, np.inf)
    for i in range(len(z)):
        c = ci[i]
        if z[i] > zt[c]:
            zt[c] = z[i]; top[c] = i
        if z[i] < zb[c]:
            zb[c] = z[i]; bot[c] = i
    tm = np.bincount(ci, t) / np.bincount(ci)
    gmc = np.full(n, np.nan)
    for i in range(len(z)):              # the mask where defined in the column (base node)
        if np.isfinite(g[i]):
            gmc[ci[i]] = g[i]
    xs = X[ice][top]; ys = Y[ice][top]
    return dict(key=uk, x=xs / 1e3, y=ys / 1e3, us=v[top], ub=v[bot], H=zt - zb, Tm=tm, gm=gmc,
                t=float(s.meta.get("time", np.nan)))


def main(a):
    o = {a[i][2:]: a[i + 1] for i in range(len(a)) if a[i].startswith("--")}
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    A, B = columns(pos[0]), columns(pos[1])
    if not np.array_equal(A["key"], B["key"]):
        raise SystemExit("the two states are not on the same mesh (columns differ)")
    dus, dub, dT = B["us"] - A["us"], B["ub"] - A["ub"], B["Tm"] - A["Tm"]
    fl = A["gm"] < -0.5
    print(f"A t = {A['t']:g}, B t = {B['t']:g} ({B['t'] - A['t']:g} yr); {len(dus)} columns, {fl.sum()} floating")
    for lab, m in (("grounded", ~fl), ("floating", fl)):
        if m.any():
            print(f"  {lab:8s}: surface speed change rms {np.sqrt(np.mean(dus[m] ** 2)):8.3f} m/a, max |.| "
                  f"{np.max(np.abs(dus[m])):8.2f}; relative rms {np.sqrt(np.mean((dus[m] / np.maximum(A['us'][m], 1)) ** 2)):.2e}; "
                  f"basal rms {np.sqrt(np.mean(dub[m] ** 2)):8.3f}; column-mean T change {np.mean(dT[m]):+.3f} K")
    b = float(o.get("bin", 5))
    print(f"\n  along flow, {b:g} km bins (across-strip means): x km, columns, floating %, H m, surface speed m/a, "
          f"change m/a, |change| m/a, basal change m/a, column-mean dT K")
    edges = np.arange(np.floor(A["x"].min() / b) * b, A["x"].max() + b, b)
    for e in edges[:-1]:
        m = (A["x"] >= e) & (A["x"] < e + b)
        if m.sum() == 0:
            continue
        print(f"  {e + b / 2:7.1f} {m.sum():6d} {100 * fl[m].mean():6.0f} {np.mean(A['H'][m]):7.0f} {np.mean(A['us'][m]):9.2f} "
              f"{np.mean(dus[m]):+9.3f} {np.mean(np.abs(dus[m])):8.3f} {np.mean(dub[m]):+9.3f} {np.mean(dT[m]):+8.3f}")
    k = int(o.get("top", 20))
    print(f"\n  the {k} columns with the largest |surface speed change|: x km, y km, floating, H m, speed m/a, change m/a, dT K")
    for i in np.argsort(-np.abs(dus))[:k]:
        print(f"  {A['x'][i]:8.2f} {A['y'][i]:7.2f} {'F' if fl[i] else 'G'} {A['H'][i]:7.0f} {A['us'][i]:9.2f} "
              f"{dus[i]:+9.3f} {dT[i]:+7.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
