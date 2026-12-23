#!/usr/bin/env python3
"""The ice surface alone over a small box, at the model's own nodes (no interpolation), plain grey and lit: the relief
of a local feature (a pit, a trench) without anything else drawn.

    python3 plots/surface_zoom.py FRAMES_seg*.npz --x 497 502 --y 30 35 [--vexag 100] [--last N] [--out PAGE.html]

FRAMES: packed frames (plots/job_frames.py). Every frame in the files (--last N: only the last N) on a slider.
The surface nodes inside the box, triangulated in x, y (Delaunay: the box is small, so this is the mesh's own
triangulation up to the box edge); z drawn --vexag times the x / y scale (default 100). Hover: x, y, Zs, the
surface speed and the node's departure from its neighbours' median Zs.
"""
import glob
import os
import sys

import numpy as np
from scipy.spatial import Delaunay


def opt(args, name, n=1, conv=float, default=None):
    if name in args:
        k = args.index(name)
        v = [conv(a) for a in args[k + 1:k + 1 + n]]
        del args[k:k + 1 + n]
        return (v if n > 1 else v[0]), args
    return default, args


def main():
    args = sys.argv[1:]
    xr, args = opt(args, "--x", 2)
    yr, args = opt(args, "--y", 2)
    vex, args = opt(args, "--vexag", default=100.0)
    last, args = opt(args, "--last", conv=int)
    out, args = opt(args, "--out", conv=str)
    files = sorted(f for a in args for f in sorted(glob.glob(a)))
    if not files or xr is None or yr is None:
        raise SystemExit(__doc__)
    frames = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        x, y = d["top_x"].astype(float), d["top_y"].astype(float)
        if np.nanmax(x) > 5000:
            x, y = x / 1e3, y / 1e3
        sel = (x >= xr[0]) & (x <= xr[1]) & (y >= yr[0]) & (y <= yr[1])
        if sel.sum() < 3:
            continue
        X, Y = x[sel], y[sel]
        tri = Delaunay(np.c_[X, Y])
        ip, nb = tri.vertex_neighbor_vertices
        for it, t in enumerate(np.atleast_1d(d["frame_times"])):
            Z = d["top_z"][it, sel].astype(float)
            sp = np.hypot(d["top_vx"][it, sel], d["top_vy"][it, sel]).astype(float) if "top_vx" in d.files \
                else np.zeros_like(Z)
            med = np.array([np.median(Z[nb[ip[i]:ip[i + 1]]]) for i in range(len(Z))])
            frames.append((float(t), X, Y, Z, tri.simplices, sp, Z - med))
    frames.sort(key=lambda r: r[0])
    if last:
        frames = frames[-last:]
    if not frames:
        raise SystemExit("no surface nodes in the box")
    import plotly.graph_objects as go
    zlo = min(fr[3].min() for fr in frames)
    zhi = max(fr[3].max() for fr in frames)

    def trace(fr):
        t, X, Y, Z, S, sp, dep = fr
        return go.Mesh3d(x=X, y=Y, z=Z, i=S[:, 0], j=S[:, 1], k=S[:, 2], color="#dcdcdc", flatshading=False,
                         lighting=dict(ambient=0.3, diffuse=0.9, specular=0.1, roughness=0.7, fresnel=0.05),
                         lightposition=dict(x=-5e4, y=2.5e4, z=1e5), customdata=np.c_[sp, dep],
                         hovertemplate="x %{x:.3f} km, y %{y:.3f} km<br>Zs %{z:.1f} m<br>speed %{customdata[0]:.1f} "
                                       "m/yr<br>Zs - neighbours' median %{customdata[1]:.1f} m<extra></extra>")
    wx, wy = xr[1] - xr[0], yr[1] - yr[0]
    zr = (zhi - zlo) * vex / 1e3                      # km, exaggerated
    m = max(wx, wy, zr)
    scene = dict(xaxis=dict(title="x (km)", range=xr), yaxis=dict(title="y (km)", range=yr),
                 zaxis=dict(title="Zs (m)", range=[zlo, zhi]), aspectmode="manual",
                 aspectratio=dict(x=wx / m, y=wy / m, z=max(zr / m, 0.05)))
    fig = go.Figure(data=[trace(frames[-1])],
                    frames=[go.Frame(data=[trace(fr)], name=f"{fr[0]:g}") for fr in frames])
    steps = [dict(method="animate", label=f"{fr[0]:g}",
                  args=[[f"{fr[0]:g}"], dict(mode="immediate", frame=dict(duration=0, redraw=True))]) for fr in frames]
    fig.update_layout(scene=scene, template="plotly_white", margin=dict(l=0, r=0, t=40, b=0),
                      title=f"surface, x {xr[0]:g}-{xr[1]:g} km, y {yr[0]:g}-{yr[1]:g} km, z x{vex:g}",
                      sliders=[dict(steps=steps, active=len(frames) - 1, currentvalue=dict(prefix="t (yr): "))]
                      if len(frames) > 1 else [])
    out = out or os.path.splitext(files[0])[0] + "_surfzoom.html"
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"{len(frames)} frames, {len(frames[-1][3])} surface nodes in the box; wrote {out}")


if __name__ == "__main__":
    main()
