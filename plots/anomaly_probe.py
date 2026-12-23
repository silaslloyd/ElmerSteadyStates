#!/usr/bin/env python3
"""Everything about a local anomaly in packed frames (plots/job_frames.py) in one go: every base and top field near
a point, every frame.

    python3 plots/anomaly_probe.py FRAMES_seg*.npz --x 500 --y 32.5 [--r 6] [--top 12] [--png OUT.png]

For each frame (all segments, in time order):
  - per field (every base_* and top_* array): min / median / max within --r km of (x, y), and the node whose value
    departs most from the median of its mesh neighbours (Delaunay of the footprint nodes), as a robust z-score
    (departure / median absolute neighbour difference over the window);
  - the --top nodes with the largest such departure over all sheet fields (hw, N, phi0, K, melt), with every field's
    value at that node and its neighbours' median, the node's distance to its neighbours (local mesh size), and
    the cold/temperate and grounded masks there.
For the latest frame, --png: one map panel per base field over the window (node values as coloured dots, the probe
point a cross, the top nodes circled, the cold/temperate boundary in magenta), so the anomaly's shape, extent and
whether it sits on single nodes, a mesh feature or a mask edge is visible at once.
"""
import glob
import sys

import numpy as np
from scipy.spatial import Delaunay


def opt(args, name, default, conv=float):
    if name in args:
        k = args.index(name)
        v = conv(args[k + 1])
        del args[k:k + 2]
        return v, args
    return default, args


def main():
    args = sys.argv[1:]
    x0, args = opt(args, "--x", None)
    y0, args = opt(args, "--y", None)
    r, args = opt(args, "--r", 6.0)
    ntop, args = opt(args, "--top", 12, int)
    png, args = opt(args, "--png", None, str)
    side, args = opt(args, "--side", "base", str)     # top: the surface nodes (rank by the surface elevation)
    files = sorted(f for a in args for f in sorted(glob.glob(a)))
    if x0 is None or y0 is None or not files:
        raise SystemExit(__doc__)
    sheet = ("hw", "N", "phi0", "K", "melt") if side == "base" else ("z",)
    other = "top" if side == "base" else "base"
    last = None
    for f in files:
        d = np.load(f, allow_pickle=True)
        ts = np.atleast_1d(d["frame_times"])
        for side in ("base", "top"):
            if f"{side}_x" not in d.files:
                continue
        bx, by = d[f"{side}_x"].astype(float), d[f"{side}_y"].astype(float)
        if np.nanmax(bx) > 5000:        # metres
            bx, by = bx / 1e3, by / 1e3
        sel = np.hypot(bx - x0, by - y0) <= r
        big = np.hypot(bx - x0, by - y0) <= 2 * r      # triangulate a wider ring so window nodes have all neighbours
        idx = np.where(big)[0]
        tri = Delaunay(np.c_[bx[idx], by[idx]])
        ip, nb = tri.vertex_neighbor_vertices
        win = np.isin(idx, np.where(sel)[0])
        deg = np.diff(ip)
        P = np.full((len(idx), deg.max()), -1)          # padded neighbour table: vectorised neighbour medians
        for c in range(deg.max()):
            has = deg > c
            P[has, c] = nb[ip[:-1][has] + c]
        pad = P < 0
        Pc = np.where(pad, 0, P)

        def nbr_median(v):
            w = v[Pc]
            w[pad] = np.nan
            return np.nanmedian(w, axis=1)
        hx, hy = bx[idx], by[idx]
        hsize = np.nanmedian(np.where(pad, np.nan, np.hypot(hx[Pc] - hx[:, None], hy[Pc] - hy[:, None])), axis=1)
        fields = [k for k in d.files if k.startswith(side + "_") and k not in (side + "_x", side + "_y")]
        tfields = [k for k in d.files if k.startswith(other + "_") and k not in (other + "_x", other + "_y")]
        for it, t in enumerate(ts):
            print(f"\n=== {f}  t = {t:g} yr: {win.sum()} {side} nodes within {r:g} km of ({x0:g}, {y0:g}) km; "
                  f"local mesh size {np.median(hsize[win]) * 1e3:.0f} m (min {hsize[win].min() * 1e3:.0f})")
            print(f"{'field':>14} {'min':>11} {'median':>11} {'max':>11} {'worst z':>8}  worst node (x, y km)")
            dep = {}
            for k in fields:
                a = np.asarray(d[k])
                if a.ndim != 2 or a.shape[1] != len(bx):
                    continue
                v = a[it, idx].astype(float)
                med = nbr_median(v)
                dv = v - med
                scale = np.nanmedian(np.abs(dv[win])) + 1e-30
                z = dv / scale
                dep[k[len(side) + 1:]] = (v, med, z)
                w = np.where(win)[0]
                j = w[np.nanargmax(np.abs(z[w]))] if np.isfinite(z[w]).any() else w[0]
                print(f"{k[len(side) + 1:]:>14} {np.nanmin(v[w]):11.4g} {np.nanmedian(v[w]):11.4g} {np.nanmax(v[w]):11.4g} "
                      f"{z[j]:8.1f}  ({bx[idx[j]]:.3f}, {by[idx[j]]:.3f})")
            for k in tfields:
                a = np.asarray(d[k])
                if a.ndim != 2:
                    continue
                tx = d[f"{other}_x"].astype(float) / (1e3 if np.nanmax(d[f"{other}_x"]) > 5000 else 1)
                ty = d[f"{other}_y"].astype(float) / (1e3 if np.nanmax(d[f"{other}_y"]) > 5000 else 1)
                s = np.hypot(tx - x0, ty - y0) <= r
                if s.any():
                    print(f"{k:>14} {np.nanmin(a[it, s]):11.4g} {np.nanmedian(a[it, s]):11.4g} "
                          f"{np.nanmax(a[it, s]):11.4g}")
            sh = [k for k in sheet if k in dep]
            if not sh:
                print("  (no sheet fields in this file)")
                continue
            zall = np.nanmax(np.abs(np.vstack([dep[k][2] for k in sh])), axis=0)
            zall[~win] = -1
            order = np.argsort(-np.nan_to_num(zall, nan=-1))[:ntop]
            print(f"\n  top {ntop} nodes by {'/'.join(sh)} departure from their neighbours "
                  f"(value / neighbour median, z):")
            hdr = "".join(f"{k:>24}" for k in dep)
            print(f"  {'x km':>9} {'y km':>8} {'h m':>5} {'nbrs':>4}{hdr}")
            for j in order:
                row = "".join(f"{dep[k][0][j]:>11.4g}/{dep[k][1][j]:<9.4g}{dep[k][2][j]:>4.0f}" for k in dep)
                print(f"  {bx[idx[j]]:9.3f} {by[idx[j]]:8.3f} {hsize[j] * 1e3:5.0f} {deg[j]:4d}{row}")
            last = (f, t, bx[idx], by[idx], win, dep, order)
    if png and last:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        f, t, X, Y, win, dep, order = last
        ks = list(dep)
        nc = 3
        nr = int(np.ceil(len(ks) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(6 * nc, 4.2 * nr), squeeze=False)
        ct = dep.get("ct")
        for ax, k in zip(axs.ravel(), ks):
            v = dep[k][0]
            lo, hi = np.nanpercentile(v[win], [1, 99])
            sc = ax.scatter(X[win], Y[win], c=v[win], s=9, cmap="viridis", vmin=lo, vmax=hi)
            ax.scatter(X[order], Y[order], s=60, facecolors="none", edgecolors="r", lw=1)
            ax.plot(x0, y0, "k+", ms=14, mew=2)
            if ct is not None and np.isfinite(ct[0][win]).any():
                try:
                    ax.tricontour(X[win], Y[win], ct[0][win], levels=[0], colors="m", linewidths=1.2)
                except Exception:
                    pass
            ax.set_aspect("equal")
            ax.set_title(k)
            fig.colorbar(sc, ax=ax, shrink=0.8)
        for ax in axs.ravel()[len(ks):]:
            ax.axis("off")
        fig.suptitle(f"{f}, t = {t:g} yr: {side} fields within {r:g} km of ({x0:g}, {y0:g}) km; "
                     f"red circles: the top {len(order)} departures")
        fig.tight_layout()
        fig.savefig(png, dpi=110)
        print(f"\nwrote {png}")


if __name__ == "__main__":
    main()
