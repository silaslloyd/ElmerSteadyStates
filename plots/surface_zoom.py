#!/usr/bin/env python3
"""The ice surface alone over a small box, at the model's own nodes (no interpolation), plain grey and lit: the relief
of a local feature (a pit, a trench) without anything else drawn.

    python3 plots/surface_zoom.py FRAMES_seg*.npz [--x 497 502] [--y 30 35] [--vexag 100] [--last N] [--out PAGE.html]

Without --x / --y: the whole surface.

FRAMES: packed frames (plots/job_frames.py). Every frame in the files (--last N: only the last N) on a slider.
The surface nodes inside the box, triangulated in x, y (Delaunay: the box is small, so this is the mesh's own
triangulation up to the box edge); z drawn --vexag times the x / y scale (default 100). Hover: x, y, Zs, the
Zs only (no other field). One trace per mesh: a frame switches which mesh shows and sets its z.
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
    if not files:
        raise SystemExit(__doc__)
    meshes, frames = [], []                      # meshes: (X, Y, triangles) once per segment; frames: (t, mesh, Z)
    for f in files:
        d = np.load(f, allow_pickle=True)
        x, y = d["top_x"].astype(float), d["top_y"].astype(float)
        if np.nanmax(x) > 5000:
            x, y = x / 1e3, y / 1e3
        sel = np.ones(len(x), bool)
        if xr:
            sel &= (x >= xr[0]) & (x <= xr[1])
        if yr:
            sel &= (y >= yr[0]) & (y <= yr[1])
        if sel.sum() < 3:
            continue
        X, Y = x[sel], y[sel]
        meshes.append((X, Y, Delaunay(np.c_[X, Y]).simplices.astype(np.int32)))
        for it, t in enumerate(np.atleast_1d(d["frame_times"])):
            frames.append((float(t), len(meshes) - 1, d["top_z"][it, sel].astype(np.float32)))
    frames.sort(key=lambda r: r[0])
    if last:
        frames = frames[-last:]
    if not frames:
        raise SystemExit("no surface nodes in the box")
    used = sorted({m for _, m, _ in frames})
    import plotly.graph_objects as go
    zlo = float(min(fr[2].min() for fr in frames))
    zhi = float(max(fr[2].max() for fr in frames))
    X0 = np.concatenate([meshes[m][0] for m in used])
    Y0 = np.concatenate([meshes[m][1] for m in used])
    xr = xr or [float(X0.min()), float(X0.max())]
    yr = yr or [float(Y0.min()), float(Y0.max())]
    # one trace per mesh (its x, y and triangles stored once); a frame sets every trace's visibility and the
    # visible one's z only: the page holds the geometry once per mesh, and z per frame
    first = {m: next(fr[2] for fr in frames if fr[1] == m) for m in used}
    lit = dict(color="#dcdcdc", flatshading=False,
               lighting=dict(ambient=0.3, diffuse=0.9, specular=0.1, roughness=0.7, fresnel=0.05),
               lightposition=dict(x=-5e4, y=2.5e4, z=1e5),
               hovertemplate="x %{x:.3f} km, y %{y:.3f} km<br>Zs %{z:.1f} m<extra></extra>")
    cur = frames[-1][1]
    data = [go.Mesh3d(x=meshes[m][0].astype(np.float32), y=meshes[m][1].astype(np.float32),
                      z=(frames[-1][2] if m == cur else first[m]), i=meshes[m][2][:, 0], j=meshes[m][2][:, 1],
                      k=meshes[m][2][:, 2], visible=(m == cur), **lit) for m in used]
    ftr = []
    for t, m, Z in frames:
        ftr.append(go.Frame(name=f"{t:g}", traces=list(range(len(used))),
                            data=[go.Mesh3d(visible=(u == m), **({"z": Z} if u == m else {})) for u in used]))
    wx, wy = xr[1] - xr[0], yr[1] - yr[0]
    zr = (zhi - zlo) * vex / 1e3                      # km, exaggerated
    mx = max(wx, wy, zr)
    scene = dict(xaxis=dict(title="x (km)", range=xr), yaxis=dict(title="y (km)", range=yr),
                 zaxis=dict(title="Zs (m)", range=[zlo, zhi]), aspectmode="manual",
                 aspectratio=dict(x=wx / mx, y=wy / mx, z=max(zr / mx, 0.02)))
    fig = go.Figure(data=data, frames=ftr)
    steps = [dict(method="animate", label=f"{fr[0]:g}",
                  args=[[f"{fr[0]:g}"], dict(mode="immediate", frame=dict(duration=0, redraw=True))]) for fr in frames]
    fig.update_layout(scene=scene, template="plotly_white", margin=dict(l=0, r=0, t=40, b=0), showlegend=False,
                      title=f"surface elevation, x {xr[0]:g}-{xr[1]:g} km, y {yr[0]:g}-{yr[1]:g} km, z x{vex:g}",
                      sliders=[dict(steps=steps, active=len(frames) - 1, currentvalue=dict(prefix="t (yr): "))]
                      if len(frames) > 1 else [])
    out = out or os.path.splitext(files[0])[0] + "_surfzoom.html"
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"{len(frames)} frames on {len(used)} mesh(es), {sum(len(meshes[m][0]) for m in used)} surface nodes; "
          f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
