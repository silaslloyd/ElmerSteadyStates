#!/usr/bin/env python3
"""How the element size changed between two footprint meshes (e.g. before and after a remesh): at every point of a
--res km grid the size of the element there in each mesh (its mean edge length), and the factor new / old.

    python3 plots/mesh_change.py OLD_MESHDIR NEW_MESHDIR OUT.png [--res KM] [--x X0 X1]

OUT.png: two panels, true aspect: the factor new / old (log scale, blue: finer now, red: coarser now, white:
unchanged), and the new size. Printed: the area and the element counts by factor class (finer x4 or more, x2..4,
x1.25..2, unchanged within 1.25, coarser x1.25..2, x2..4, x4 or more), then per 25 km band of x the median factor
and the share of the band that became finer / coarser by more than 1.25.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ess.remesh import read_footprint  # noqa: E402


def opt(args, name, n=1, default=None):
    if name not in args:
        return args, default
    k = args.index(name)
    v = [float(a) for a in args[k + 1:k + 1 + n]]
    return args[:k] + args[k + 1 + n:], (v[0] if n == 1 else v)


def size_on(meshdir, GX, GY):
    import matplotlib.tri as mtri
    _, x, y, tri = read_footprint(meshdir)
    tri = np.asarray(tri)
    L = np.mean([np.hypot(x[tri[:, a]] - x[tri[:, b]], y[tri[:, a]] - y[tri[:, b]])
                 for a, b in ((0, 1), (1, 2), (2, 0))], 0)
    T = mtri.Triangulation(x, y, tri)
    k = T.get_trifinder()(GX, GY)
    return np.where(k >= 0, L[np.maximum(k, 0)], np.nan), len(tri)


def main():
    args = sys.argv[1:]
    args, res = opt(args, "--res", default=0.25)
    args, xw = opt(args, "--x", n=2)
    if len(args) != 3:
        raise SystemExit(__doc__)
    old, new, out = args
    _, xo, yo, _ = read_footprint(old)
    x0, x1 = (xw if xw else (xo.min() / 1e3, xo.max() / 1e3))
    gx = np.arange(x0, x1, res) + res / 2
    gy = np.arange(yo.min() / 1e3, yo.max() / 1e3, res) + res / 2
    GX, GY = np.meshgrid(gx * 1e3, gy * 1e3)
    ho, no = size_on(old, GX, GY)
    hn, nn = size_on(new, GX, GY)
    f = hn / ho
    ok = np.isfinite(f)
    cell = (res * 1e3) ** 2
    print(f"{os.path.basename(old.rstrip('/'))} ({no} triangles) -> {os.path.basename(new.rstrip('/'))} ({nn} "
          f"triangles), x {x0:g} .. {x1:g} km, {res:g} km grid")
    cls = [(0, 0.25, "finer x4 or more"), (0.25, 0.5, "finer x2 .. 4"), (0.5, 0.8, "finer x1.25 .. 2"),
           (0.8, 1.25, "unchanged (within x1.25)"), (1.25, 2, "coarser x1.25 .. 2"), (2, 4, "coarser x2 .. 4"),
           (4, 1e9, "coarser x4 or more")]
    print(f"\n  {'class':28s}{'area km2':>10s}{'area %':>8s}{'old elems':>11s}{'new elems':>11s}{'median old':>12s}"
          f"{'median new':>12s}")
    for a, b, lab in cls:
        s = ok & (f >= a) & (f < b)
        A = s.sum() * cell
        eo = np.sum(cell / (0.433 * ho[s] ** 2))       # elements there: area / an equilateral triangle's area
        en = np.sum(cell / (0.433 * hn[s] ** 2))
        print(f"  {lab:28s}{A / 1e6:10.0f}{100 * s.sum() / ok.sum():8.1f}{eo:11.0f}{en:11.0f}"
              f"{np.median(ho[s]) if s.any() else np.nan:10.0f} m{np.median(hn[s]) if s.any() else np.nan:10.0f} m")
    print(f"\n  {'x band (km)':14s}{'median new/old':>15s}{'finer %':>9s}{'coarser %':>10s}{'old h':>9s}{'new h':>9s}")
    for b0 in np.arange(np.floor(x0 / 25) * 25, x1, 25):
        s = ok & (GX >= b0 * 1e3) & (GX < (b0 + 25) * 1e3)
        if not s.any():
            continue
        print(f"  {b0:5.0f} .. {b0 + 25:<5.0f}{np.median(f[s]):15.2f}{100 * np.mean(f[s] < 0.8):9.1f}"
              f"{100 * np.mean(f[s] > 1.25):10.1f}{np.median(ho[s]):7.0f} m{np.median(hn[s]):7.0f} m")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, TwoSlopeNorm
    wy = gy.max() - gy.min()
    fig, ax = plt.subplots(2, 1, figsize=(16, max(2 * 16 * wy / (x1 - x0) + 2.5, 4)), constrained_layout=True)
    lf = np.log2(f)
    im = ax[0].imshow(lf, origin="lower", extent=[x0, x1, gy.min(), gy.max()], cmap="RdBu_r",
                      norm=TwoSlopeNorm(0, -3, 3), interpolation="nearest")
    cb = fig.colorbar(im, ax=ax[0], shrink=0.9, pad=0.01)
    cb.set_ticks([-3, -2, -1, 0, 1, 2, 3])
    cb.set_ticklabels(["1/8", "1/4", "1/2", "1", "2", "4", "8"])
    cb.set_label("new / old size")
    ax[0].set_title(f"element size new / old: {os.path.basename(new.rstrip('/'))} against "
                    f"{os.path.basename(old.rstrip('/'))} (blue finer, red coarser)")
    im2 = ax[1].imshow(hn, origin="lower", extent=[x0, x1, gy.min(), gy.max()], cmap="viridis",
                       norm=LogNorm(max(np.nanmin(hn), 1), np.nanmax(hn)), interpolation="nearest")
    fig.colorbar(im2, ax=ax[1], shrink=0.9, pad=0.01).set_label("new size (m)")
    ax[1].set_title("new element size")
    for a_ in ax:
        a_.set_aspect("equal")
        a_.set_ylabel("y (km)")
    ax[1].set_xlabel("x (km)")
    fig.savefig(out, dpi=150)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
