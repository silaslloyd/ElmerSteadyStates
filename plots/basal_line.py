#!/usr/bin/env python3
"""The basal speed across a 3D strip at fixed x, one line per output frame (plotly HTML), from packed frames
(plots/job_frames.py / vtu_frames.py).

    python3 plots/basal_line.py OUT.html FRAMES_seg*.npz --x KM [KM ...] [--half KM] [--dy KM] [--field speed|vx|vy|z|T]

At each x: the speed |(vx, vy)| (m/yr) interpolated linearly in the triangles of the base nodes, every --dy km
(default 0.05) across the strip (the finite element field itself, at any mesh resolution); one line per frame, coloured by time; a drop-down for x. A second panel
the same lines minus each frame's own mean across the strip (the lateral variation alone).
"""
import argparse
import glob

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("frames", nargs="+")
    ap.add_argument("--x", type=float, nargs="+", required=True)
    ap.add_argument("--half", type=float, default=0.25)
    ap.add_argument("--dy", type=float, default=0.05)
    ap.add_argument("--field", default="speed", choices=("speed", "vx", "vy", "z", "T"))
    a = ap.parse_args()
    import plotly.graph_objects as go
    from plotly.colors import sample_colorscale
    from plotly.subplots import make_subplots

    files = sorted(f for p in a.frames for f in glob.glob(p))
    rows = {}                                   # t -> {x: (yc, v)}
    from scipy.spatial import Delaunay
    for f in files:
        d = np.load(f, allow_pickle=True)
        bx, by = d["base_x"] / 1e3, d["base_y"] / 1e3
        # the field on the line x = const by linear interpolation in the triangles of the base nodes (the finite
        # element field itself, every --dy km), not by averaging the nodes near x: on the coarse mesh (2-3 km away from
        # the refined bands) only a few nodes lie within --half km of any x
        tri = Delaunay(np.c_[bx, by])
        yc = np.arange(np.ceil(by.min() / a.dy) * a.dy, by.max(), a.dy)
        lines = {}
        for x in a.x:
            P = np.c_[np.full(len(yc), x), yc]
            s_ = tri.find_simplex(P)
            ok = s_ >= 0
            T_ = tri.transform[s_[ok]]
            b2 = np.einsum("ijk,ik->ij", T_[:, :2], P[ok] - T_[:, 2])
            w = np.c_[b2, 1 - b2.sum(1)]
            lines[x] = (ok, tri.simplices[s_[ok]], w)
        for n, t in enumerate(d["frame_times"]):
            if a.field == "speed":
                v = np.hypot(d["base_vx"][n], d["base_vy"][n])
            elif a.field == "z":
                v = d["base_z"][n]
            elif a.field == "T":
                v = d["base_T"][n] - 273.15
            else:
                v = d[f"base_{a.field}"][n]
            r = rows.setdefault(round(float(t), 1), {})
            for x in a.x:
                ok, simp, w = lines[x]
                r[x] = (yc[ok], np.sum(v[simp] * w, axis=1))
    times = sorted(rows)
    if not times:
        raise SystemExit("no frames")
    unit = {"z": "m", "T": "C"}.get(a.field, "m/yr")
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.12,
                        subplot_titles=(f"basal {a.field} ({unit})", f"minus the mean across the strip ({unit})"))
    cols = sample_colorscale("Viridis", list(np.linspace(0, 1, len(times))))
    groups = []
    for x in a.x:
        i0 = len(fig.data)
        for t, c in zip(times, cols):
            y, v = rows[t][x]
            fig.add_trace(go.Scatter(x=y, y=v, mode="lines", line=dict(color=c, width=1.5), name=f"t {t:g} yr",
                                     legendgroup=f"{t}", visible=x == a.x[0]), row=1, col=1)
            fig.add_trace(go.Scatter(x=y, y=v - np.mean(v), mode="lines", line=dict(color=c, width=1.5),
                                     name=f"t {t:g} yr", legendgroup=f"{t}", showlegend=False,
                                     visible=x == a.x[0]), row=2, col=1)
        groups.append((x, i0, len(fig.data)))
        print(f"x {x:g} km: " + ", ".join(f"t {t:g}: mean {np.mean(rows[t][x][1]):.2f}, range "
                                            f"{np.ptp(rows[t][x][1]):.3f}" for t in (times[0], times[-1])))
    buttons = []
    for x, i0, i1 in groups:
        vis = [i0 <= i < i1 for i in range(len(fig.data))]
        buttons.append(dict(label=f"x = {x:g} km", method="update",
                            args=[{"visible": vis}, {"title.text": f"basal {a.field} across the strip at x = {x:g} km"}]))
    fig.update_layout(title=f"basal {a.field} across the strip at x = {a.x[0]:g} km", height=850,
                      updatemenus=[dict(buttons=buttons, x=1.0, y=1.12, xanchor="right")] if len(a.x) > 1 else [])
    for rw in (1, 2):
        fig.update_xaxes(title_text="y (km)", row=rw, col=1)
    fig.write_html(a.out, include_plotlyjs="cdn")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
