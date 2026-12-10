#!/usr/bin/env python3
"""Does a field carry an imprint of the partitions? For one frame: the small-scale part of each field (the field
minus its Gaussian-smoothed self, --sigma km, on a 250 m grid) against the distance to the nearest rank boundary,
for one or more partition sets (the base VTU pieces of run directories on any mesh: the boundaries are lines in
x, y, so an older mesh's partitions can be tested against a newer frame).

    python3 plots/partition_imprint.py FRAMES.npz [--t YEARS] [--x XMIN XMAX] [--sigma KM] RUNDIR [RUNDIR2 ..]

Per field and partition set: the rms of the small-scale part in distance bins (0-0.25, 0.25-0.5, 0.5-1, 1-2, 2-4,
> 4 km), and the ratio of the nearest bin to the far one. An imprint: the near bins clearly above the far ones (ratio
well above 1) for one partition set and not for another. Fields: the surface elevation, the surface speed, the
basal speed, the basal temperature (grounded only), and dw/dx, dw/dy of the surface velocity.
Grounded nodes only; --x: only that x range (km).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_strain import Joined, node_gradients, opt  # noqa: E402
from strain_native import partition_lines  # noqa: E402


def main():
    args = sys.argv[1:]
    args, tsel = opt(args, "--t")
    args, xwin = opt(args, "--x", n=2)
    args, sig = opt(args, "--sigma", default=2.0)
    if len(args) < 2:
        raise SystemExit(__doc__)
    path, rundirs = args[0], args[1:]
    from scipy.ndimage import gaussian_filter
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import Delaunay, cKDTree
    d = Joined([path])
    times = d["frame_times"]
    k = int(np.argmin(np.abs(times - tsel))) if tsel is not None else len(times) - 1
    x, y = d["base_x"].astype(float), d["base_y"].astype(float)
    tx, ty = d["top_x"].astype(float), d["top_y"].astype(float)
    tri = Delaunay(np.c_[x, y])
    same = len(tx) == len(x) and np.allclose(tx, x) and np.allclose(ty, y)
    top = (lambda a: a.astype(float)) if same else \
        (lambda a, tt=Delaunay(np.c_[tx, ty]): LinearNDInterpolator(tt, a.astype(float))(x, y))
    gm = d["base_mask"][k].astype(float)
    use = gm > 0.5
    if xwin:
        use &= (x >= xwin[0] * 1e3) & (x <= xwin[1] * 1e3)
    us, vs, ws = top(d["top_vx"][k]), top(d["top_vy"][k]), top(d["top_vz"][k])
    g = node_gradients(tri, x, y, {"w": ws}, gm > 0.5)
    fields = {"surface z (m)": top(d["top_z"][k]),
              "surface speed (m/yr)": np.hypot(us, vs),
              "basal speed (m/yr)": np.hypot(d["base_vx"][k].astype(float), d["base_vy"][k].astype(float)),
              "|grad w_s| (1/yr)": np.hypot(*g["w"])}
    try:
        fields["basal T (C)"] = d["base_T"][k].astype(float)
    except KeyError:
        print("no basal temperature in the frames")
    # the small-scale part: the field on a 250 m grid, smoothed (Gaussian sigma), back to the nodes, subtracted
    h = 250.0
    gx = np.arange(x.min(), x.max() + h, h)
    gy = np.arange(y.min(), y.max() + h, h)
    GX, GY = np.meshgrid(gx, gy)
    inside = tri.find_simplex(np.c_[GX.ravel(), GY.ravel()]) >= 0
    nn = cKDTree(np.c_[x, y])
    _, gi = nn.query(np.c_[GX.ravel(), GY.ravel()])
    ok_g = (inside & use[gi]).reshape(GX.shape).astype(float)
    ix = np.clip(np.round((x - gx[0]) / h).astype(int), 0, len(gx) - 1)
    iy = np.clip(np.round((y - gy[0]) / h).astype(int), 0, len(gy) - 1)
    small = {}
    for name, f in fields.items():
        fg = np.where(ok_g > 0, np.nan_to_num(f[gi].reshape(GX.shape)), 0.0)
        num = gaussian_filter(fg, sig * 1e3 / h, mode="wrap")
        den = gaussian_filter(ok_g, sig * 1e3 / h, mode="wrap")
        with np.errstate(invalid="ignore", divide="ignore"):
            smooth = num / den
        small[name] = f - smooth[iy, ix]
    print(f"{os.path.basename(path)}, t {times[k]:,.0f} yr: {int(use.sum())} grounded nodes"
          f"{f' in x {xwin[0]:g} .. {xwin[1]:g} km' if xwin else ''}; small scale: minus a {sig:g} km Gaussian")
    bins = [0, 250, 500, 1000, 2000, 4000, 1e9]
    lab = ["0-.25", ".25-.5", ".5-1", "1-2", "2-4", ">4 km"]
    ok_all = np.ones(len(tri.simplices), bool)
    for rd in rundirs:
        xs, ys = partition_lines(rd, x, y, tri, ok_all, -1e9, 1e9)
        X = np.array([v for v in xs if v is not None]).reshape(-1, 2) * 1e3
        Y = np.array([v for v in ys if v is not None]).reshape(-1, 2) * 1e3
        # points along each boundary edge every ~50 m: the distance to the boundary lines
        P = []
        for (x1, x2), (y1, y2) in zip(X, Y):
            m = max(2, int(np.hypot(x2 - x1, y2 - y1) / 50) + 1)
            s_ = np.linspace(0, 1, m)
            P.append(np.c_[x1 + s_ * (x2 - x1), y1 + s_ * (y2 - y1)])
        dist = cKDTree(np.concatenate(P)).query(np.c_[x, y])[0]
        print(f"\npartitions of {os.path.basename(rd.rstrip('/'))}: rms of the small-scale part by distance to the "
              f"nearest rank boundary")
        cnt = [int(np.sum(use & (dist >= a) & (dist < b))) for a, b in zip(bins[:-1], bins[1:])]
        print(f"  {'nodes':24s}" + "".join(f"{c:>10d}" for c in cnt))
        print(f"  {'field':24s}" + "".join(f"{l:>10s}" for l in lab) + f"{'near/far':>10s}")
        for name, s in small.items():
            r = []
            for a, b in zip(bins[:-1], bins[1:]):
                q = s[use & (dist >= a) & (dist < b) & np.isfinite(s)]
                r.append(np.sqrt(np.mean(q ** 2)) if len(q) > 20 else np.nan)
            far = np.nanmean(r[-2:])
            print(f"  {name:24s}" + "".join(f"{v:10.3g}" for v in r) + f"{r[0] / far:10.2f}")


if __name__ == "__main__":
    main()
