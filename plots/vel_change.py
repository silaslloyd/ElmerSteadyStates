#!/usr/bin/env python3
"""Where did the flow change between two states ON THE SAME MESH (e.g. a run's start state and its checkpoint)?
Per column: surface speed and basal speed in A and B, the change, floating or grounded (GroundedMask), the ice
thickness, and the column-mean temperature change. Printed: totals for grounded and floating ice, along-flow bins
(across-strip means), and the columns with the largest surface-speed change.

    python3 plots/vel_change.py A.npz B.npz [--bin 5] [--top 20] [--map OUT.png [--zoom 460:530]]
--map: x-y maps of the basal speed change (m/a, and % of the basal speed) with the grounding line: the whole strip,
and the --zoom x range (km) at true aspect.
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
    if "map" in o:
        draw_map(A, B, dub, o["map"], o.get("zoom", "460:530"))
    k = int(o.get("top", 20))
    print(f"\n  the {k} columns with the largest |surface speed change|: x km, y km, floating, H m, speed m/a, change m/a, dT K")
    for i in np.argsort(-np.abs(dus))[:k]:
        print(f"  {A['x'][i]:8.2f} {A['y'][i]:7.2f} {'F' if fl[i] else 'G'} {A['H'][i]:7.0f} {A['us'][i]:9.2f} "
              f"{dus[i]:+9.3f} {dT[i]:+7.3f}")


def draw_map(A, B, dub, out, zoom):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    x, y = A["x"], A["y"]
    tri = mtri.Triangulation(x, y)
    # drop the long triangles across gaps (jagged sides): edges over 3 km
    p = np.stack([x[tri.triangles], y[tri.triangles]], -1)
    e = np.max(np.linalg.norm(p - np.roll(p, 1, axis=1), axis=-1), axis=1)
    tri.set_mask(e > 3.0)
    rel = 100.0 * dub / np.maximum(A["ub"], 1.0)
    z0, z1 = (float(v) for v in zoom.split(":"))
    lim = float(np.percentile(np.abs(dub), 99.5)) or 1.0
    rlim = float(np.percentile(np.abs(rel[A["ub"] > 1.0]), 99.5)) or 1.0
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 2.2])
    ax = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    panels = [(ax[0], dub, lim, "basal speed change (m/a), whole strip", None),
              (ax[1], dub, lim, f"basal speed change (m/a), x {z0:g}-{z1:g} km", (z0, z1)),
              (ax[2], rel, rlim, f"basal speed change (% of the basal speed, where > 1 m/a), x {z0:g}-{z1:g} km", (z0, z1))]
    for a_, v, l, title, xr in panels:
        tc = a_.tripcolor(tri, v, cmap="RdBu_r", vmin=-l, vmax=l, shading="gouraud", rasterized=True)
        if np.isfinite(A["gm"]).any():
            a_.tricontour(tri, np.nan_to_num(A["gm"]), levels=[0.0], colors="k", linewidths=0.8)
        a_.set_title(title, fontsize=10)
        a_.set_ylabel("y (km)")
        if xr:
            a_.set_xlim(*xr)
            a_.set_aspect("equal")
        fig.colorbar(tc, ax=a_, shrink=0.9)
    for a_ in ax:
        a_.set_xlabel("x (km)")
    fig.suptitle(f"t = {A['t']:g} -> {B['t']:g} yr; black: grounding line")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"\n  map -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
