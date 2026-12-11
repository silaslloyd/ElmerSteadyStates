#!/usr/bin/env python3
"""The melt rate of ONE frame at full resolution, as a PNG: the model's own base nodes, linear on their Delaunay
triangles (no regridding), true aspect. The colours as the 3D and strip_maps pages: red freeze-on, white 0, blue melt,
over the 2nd .. 98th percentile on the grounded temperate bed (--melt-max M: -M .. M m/yr); floating ice grey (triangles with a node at GroundedMask -1). The
grounding line red, the cold/temperate transition of the grounded bed magenta (--no-ct-line: not drawn).

    python3 plots/melt_native.py FRAMES.npz OUT.png [--t YEARS | --frame K] [--x XMIN XMAX] [--px-per-km P]
                                 [--melt-max M] [--no-ct-line]

Default: the last frame of the file, the whole x range, 10 pixels per km (6,490 x 650 for the whole 649 x 65 km strip:
the 100 m elements one pixel each; zoom in the viewer, or --x and a larger --px-per-km for a closer look).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_state_3d as P3  # noqa: E402


def opt(args, name, n=1, conv=float, default=None):
    if name not in args:
        return args, default
    k = args.index(name)
    v = [conv(a) for a in args[k + 1:k + 1 + n]]
    return args[:k] + args[k + 1 + n:], (v[0] if n == 1 else v)


def main():
    args = sys.argv[1:]
    args, tsel = opt(args, "--t")
    args, frame = opt(args, "--frame", conv=int)
    args, xwin = opt(args, "--x", n=2)
    args, ppk = opt(args, "--px-per-km", default=10.0)
    args, mmax = opt(args, "--melt-max")
    no_ct = "--no-ct-line" in args
    args = [a for a in args if a != "--no-ct-line"]
    if len(args) != 2:
        sys.exit(__doc__)
    path, out = args
    F = P3._frames(path)
    times = np.asarray(F["frame_times"], float)
    k = (int(np.argmin(np.abs(times - tsel))) if tsel is not None else
         (frame if frame is not None else len(times) - 1))
    _, b, t = P3.frame_surfaces(f"{path}#{k}")
    if "melt" not in b:
        sys.exit(f"{path}: no melt rate in the frames")
    x, y, m = b["x"], b["y"], b["melt"]
    gm = b.get("mask")
    ct = b.get("ct")
    i, j, kk = P3.triangles(x, y)
    tri = np.c_[i, j, kk]
    grounded = gm > 0.5 if gm is not None else np.ones(len(x), bool)
    sel = grounded & (np.nan_to_num(ct, nan=-1.0) > 0) if ct is not None else grounded
    mt = m[sel] if sel.any() else m
    if mmax:
        lo, hi = -mmax, mmax
    else:
        lo, hi = min(float(np.nanpercentile(mt, 2)), 0.0), max(float(np.nanpercentile(mt, 98)), 0.0)
        if hi - lo <= 0:
            lo, hi = -1e-6, 1e-6
    q = np.nanpercentile(mt, [0, 2, 50, 98, 100])
    print(f"frame {k}, t {t:.0f} yr: melt on the grounded temperate bed ({sel.sum()} nodes): min {q[0]:.3g}, 2% "
          f"{q[1]:.3g}, median {q[2]:.3g}, 98% {q[3]:.3g}, max {q[4]:.3g} m/yr; colours {lo:.3g} .. {hi:.3g}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
    from matplotlib.tri import Triangulation

    xk, yk = x / 1e3, y / 1e3
    x0, x1 = xwin if xwin else (xk.min(), xk.max())
    y0, y1 = yk.min(), yk.max()
    # triangles in the window only (faster, and the colour limits stay those of the whole bed)
    cx = xk[tri].mean(1)
    tri = tri[(cx >= x0 - 1) & (cx <= x1 + 1)]
    # floating triangles (any node floating) grey: masked here, the axes' background grey
    fl = (gm[tri] < -0.5).any(1) if gm is not None else np.zeros(len(tri), bool)
    T = Triangulation(xk, yk, tri, mask=fl)
    if lo < 0 < hi:
        cmap = LinearSegmentedColormap.from_list("melt", ["#b2182b", "#ffffff", "#08306b"])
        norm = TwoSlopeNorm(0.0, lo, hi)
    elif hi <= 0:
        cmap = LinearSegmentedColormap.from_list("melt", ["#b2182b", "#ffffff"])
        norm = Normalize(lo, hi)
    else:
        cmap = LinearSegmentedColormap.from_list("melt", ["#ffffff", "#08306b"])
        norm = Normalize(lo, hi)

    dpi = 100
    wpx, hpx = (x1 - x0) * ppk, (y1 - y0) * ppk
    left, right, top, bottom = 70, 130, 40, 50          # pixels: labels, colour bar, title
    W, H = wpx + left + right, hpx + top + bottom
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
    ax = fig.add_axes([left / W, bottom / H, wpx / W, hpx / H])
    ax.set_facecolor("#bbbbbb")
    tc = ax.tripcolor(T, m, shading="gouraud", cmap=cmap, norm=norm, rasterized=True)
    zs = [np.zeros(len(x))]
    if gm is not None:
        seg = P3.contour(x, y, gm, 0.0, zs)          # GroundedMask 0: the grounding line
        ax.plot(np.array(seg[0], float), np.array(seg[1], float), color="red", lw=1.0)
    if ct is not None and not no_ct:
        c2 = np.where(gm > -0.5, np.nan_to_num(ct, nan=-1.0), np.nan) if gm is not None else ct
        seg = P3.contour(x, y, c2, 0.0, zs)
        ax.plot(np.array(seg[0], float), np.array(seg[1], float), color="magenta", lw=0.8)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_title(f"melt rate (m/yr), t {t:.0f} yr, {os.path.basename(path)} frame {k}: red freeze-on, white 0, "
                 f"blue melt; grey floating; red line grounding line" + ("" if no_ct else ", magenta cold/temperate"))
    cax = fig.add_axes([(left + wpx + 20) / W, bottom / H, 20 / W, hpx / H])
    fig.colorbar(tc, cax=cax, label="m/yr")
    fig.savefig(out, dpi=dpi)
    print(f"wrote {out}: {int(W)} x {int(H)} px")


if __name__ == "__main__":
    main()
