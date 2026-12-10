#!/usr/bin/env python3
"""Does a field carry an imprint of the partitions? For one frame: the small-scale part of each field (the field
minus its Gaussian-smoothed self, --sigma km, on a 250 m grid) against the distance to the nearest rank boundary,
for one or more partition sets (the base VTU pieces of run directories on any mesh: each node of the frame gets the
rank of the nearest piece point, so an older mesh's partitions can be tested against a newer frame).

    python3 plots/partition_imprint.py FRAMES.npz [--t YEARS] [--x XMIN XMAX] [--sigma KM] RUNDIR [RUNDIR2 ..]

Per field and partition set: the rms of the small-scale part in distance bins (0-0.25, 0.25-0.5, 0.5-1, 1-2, 2-4,
> 4 km), and near/far: the nearest bin over the two farthest bins that hold nodes; for all grounded nodes and for the
fine mesh only (h <= 150 m). The partitions are small where the mesh is fine, and the fine bands are where the
physics has small-scale structure (grounding line, cold/temperate transition), so the all-nodes ratio is confounded:
compare two partition sets on the same frame and the same nodes (the fine-only table), not a ratio against 1. Fields: the surface elevation, the surface speed, the
basal speed, the basal temperature (grounded only), and dw/dx, dw/dy of the surface velocity.
Grounded nodes only; --x: only that x range (km).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_strain import Joined, node_gradients, opt  # noqa: E402


def node_ranks(rundir, x, y):
    """each node of (x, y) labelled with the rank whose base VTU piece has the nearest point: works on any mesh (the
    pieces' points need not be these nodes)"""
    import glob
    import xml.etree.ElementTree as ET
    from scipy.spatial import cKDTree
    from plot_state_3d import read_vtu
    pv = sorted(glob.glob(os.path.join(rundir, "base_t*.pvtu"))) or sorted(glob.glob(os.path.join(rundir, "basestart_t*.pvtu")))
    if not pv:
        raise SystemExit(f"{rundir}: no base_t*.pvtu")
    srcs = [q.get("Source") for q in ET.parse(pv[-1]).getroot().iter("Piece")]
    P, R = [], []
    for r, q in enumerate(srcs):
        pts = read_vtu(os.path.join(os.path.dirname(pv[-1]), q))[0]
        P.append(pts[:, :2])
        R.append(np.full(len(pts), r))
    P, R = np.concatenate(P), np.concatenate(R)
    d, j = cKDTree(P).query(np.c_[x, y])
    print(f"partitions: {len(srcs)} pieces of {os.path.basename(rundir.rstrip('/'))}/{os.path.basename(pv[-1])}; "
          f"the frame's nodes {np.median(d):.0f} m (median) / {d.max():.0f} m (max) from the pieces' points")
    return R[j]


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
    # the mesh size at each node: the mean length of its triangles' edges (the frame's nodes, Delaunay)
    T = tri.simplices
    L = np.c_[[np.hypot(x[T[:, a]] - x[T[:, b]], y[T[:, a]] - y[T[:, b]]) for a, b in ((0, 1), (1, 2), (2, 0))]].T
    L = np.where(L < 3e3, L, np.nan)
    hs, hc = np.zeros(len(x)), np.zeros(len(x))
    for c in range(3):
        m = np.isfinite(L).all(1)
        np.add.at(hs, T[m, c], L[m].mean(1))
        np.add.at(hc, T[m, c], 1)
    hn = np.where(hc > 0, hs / np.maximum(hc, 1), np.inf)
    hfine = 150.0
    bins = [0, 250, 500, 1000, 2000, 4000, 1e9]
    lab = ["0-.25", ".25-.5", ".5-1", "1-2", "2-4", ">4 km"]
    for rd in rundirs:
        rk = node_ranks(rd, x, y)
        E = np.concatenate([tri.simplices[:, [0, 1]], tri.simplices[:, [1, 2]], tri.simplices[:, [2, 0]]])
        E = E[rk[E[:, 0]] != rk[E[:, 1]]]
        Lb = np.hypot(x[E[:, 0]] - x[E[:, 1]], y[E[:, 0]] - y[E[:, 1]])
        E = E[Lb < 3e3]                                # not the long Delaunay bridges across the jagged sides
        mid = np.c_[0.5 * (x[E[:, 0]] + x[E[:, 1]]), 0.5 * (y[E[:, 0]] + y[E[:, 1]])]
        dist = cKDTree(mid).query(np.c_[x, y])[0]
        for sub, sel in (("all grounded nodes", use), (f"only the fine mesh (h <= {hfine:g} m)", use & (hn <= hfine))):
            print(f"\npartitions of {os.path.basename(rd.rstrip('/'))}, {sub}: rms of the small-scale part by distance "
                  f"to the nearest rank boundary")
            cnt = [int(np.sum(sel & (dist >= a) & (dist < b))) for a, b in zip(bins[:-1], bins[1:])]
            print(f"  {'nodes':24s}" + "".join(f"{c:>10d}" for c in cnt))
            print(f"  {'field':24s}" + "".join(f"{l:>10s}" for l in lab) + f"{'near/far':>10s}")
            for name, s in small.items():
                r = []
                for a, b in zip(bins[:-1], bins[1:]):
                    q = s[sel & (dist >= a) & (dist < b) & np.isfinite(s)]
                    r.append(np.sqrt(np.mean(q ** 2)) if len(q) > 20 else np.nan)
                fin = [v for v in r[1:] if np.isfinite(v)]
                far = np.mean(fin[-2:]) if fin else np.nan     # the two farthest bins with nodes
                print(f"  {name:24s}" + "".join(f"{v:10.3g}" for v in r) + f"{r[0] / far:10.2f}")

if __name__ == "__main__":
    main()
