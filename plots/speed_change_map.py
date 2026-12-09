#!/usr/bin/env python3
"""Maps of how the SURFACE speed of a 3D strip changed from each output to the next (plotly HTML, a slider over the
pairs of successive outputs), from packed frames (plots/job_frames.py / vtu_frames.py).

    python3 plots/speed_change_map.py OUT.html FRAMES_seg*.npz [--x0 KM] [--x1 KM] [--dx KM] [--dy KM] [--relative]
                                      [--base]

Each map: |u|(t_k) - |u|(t_k-1) on a regular grid (--dx 1 km along x, --dy 0.5 km across; every cell its nearest
surface node, so frames on different meshes, after a remesh or restart, compare too), m/yr; --relative: divided by
|u|(t_k-1), in %. Colours red-blue, symmetric about 0, each map's own range (the 99.5th percentile of |change|) printed
in its title. --base: the basal speed instead of the surface's.
"""
import argparse
import glob

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("frames", nargs="+")
    ap.add_argument("--x0", type=float)
    ap.add_argument("--x1", type=float)
    ap.add_argument("--dx", type=float, default=1.0)
    ap.add_argument("--dy", type=float, default=0.5)
    ap.add_argument("--relative", action="store_true")
    ap.add_argument("--base", action="store_true")
    a = ap.parse_args()
    import plotly.graph_objects as go
    from scipy.spatial import cKDTree

    side = "base" if a.base else "top"
    files = sorted(f for p in a.frames for f in glob.glob(p))
    if not files:
        raise SystemExit("no frames")
    grid = None
    frames = {}                                 # t -> speed on the grid
    for f in files:
        d = np.load(f, allow_pickle=True)
        x, y = d[f"{side}_x"] / 1e3, d[f"{side}_y"] / 1e3
        if grid is None:
            x0 = a.x0 if a.x0 is not None else float(np.floor(x.min()))
            x1 = a.x1 if a.x1 is not None else float(np.ceil(x.max()))
            gx = np.arange(x0, x1, a.dx) + a.dx / 2
            gy = np.arange(np.floor(y.min()), np.ceil(y.max()), a.dy) + a.dy / 2
            G = np.c_[np.repeat(gx, len(gy)), np.tile(gy, len(gx))]
            grid = (gx, gy, G)
        gx, gy, G = grid
        dist, near = cKDTree(np.c_[x, y]).query(G)
        outside = dist > 3.0                    # beyond the jagged sides
        for n, t in enumerate(d["frame_times"]):
            sp = np.hypot(d[f"{side}_vx"][n], d[f"{side}_vy"][n])[near]
            sp[outside] = np.nan
            frames[round(float(t), 1)] = sp.reshape(len(gx), len(gy)).T     # rows y, columns x
    times = sorted(frames)
    if len(times) < 2:
        raise SystemExit("need at least two outputs")
    unit = "%" if a.relative else "m/yr"
    fig = go.Figure()
    steps = []
    for k, (t0, t1) in enumerate(zip(times[:-1], times[1:])):
        dz = frames[t1] - frames[t0]
        if a.relative:
            with np.errstate(invalid="ignore", divide="ignore"):
                dz = 100 * dz / np.maximum(frames[t0], 1e-3)
        r = float(np.nanpercentile(np.abs(dz), 99.5)) or 1e-9
        fig.add_trace(go.Heatmap(x=gx, y=gy, z=np.round(dz, 4).astype(np.float32), colorscale="RdBu_r", zmin=-r,
                                 zmax=r, zmid=0, visible=k == len(times) - 2,
                                 colorbar=dict(title=f"d|u| ({unit})"),
                                 hovertemplate="x %{x:.1f} km, y %{y:.2f} km<br>%{z:.3g} " + unit + "<extra></extra>"))
        title = f"{'basal' if a.base else 'surface'} speed change, t {t0:g} -> {t1:g} yr (colour range +-{r:.3g} {unit})"
        print(title)
        steps.append(dict(method="update", label=f"{t1:g}",
                          args=[{"visible": [j == k for j in range(len(times) - 1)]}, {"title.text": title}]))
    fig.update_layout(title=steps[-1]["args"][1]["title.text"], height=520,
                      sliders=[dict(active=len(steps) - 1, steps=steps, currentvalue=dict(prefix="to t (yr): "))],
                      xaxis_title="x (km)", yaxis_title="y (km)")
    fig.write_html(a.out, include_plotlyjs="cdn")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
