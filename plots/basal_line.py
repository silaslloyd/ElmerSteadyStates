#!/usr/bin/env python3
"""The basal speed across a 3D strip at fixed x, one line per output frame (plotly HTML), from packed frames
(plots/job_frames.py / vtu_frames.py).

    python3 plots/basal_line.py OUT.html FRAMES_seg*.npz --x KM [KM ...] [--half KM] [--dy KM] [--field speed|vx|vy|z]

At each x: the base nodes within --half km of it (default 0.25), binned across the strip (--dy, default 0.5 km), the
bins' mean speed |(vx, vy)| (m/yr) against y; one line per frame, coloured by time; a drop-down for x. A second panel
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
    ap.add_argument("--dy", type=float, default=0.5)
    ap.add_argument("--field", default="speed", choices=("speed", "vx", "vy", "z"))
    a = ap.parse_args()
    import plotly.graph_objects as go
    from plotly.colors import sample_colorscale
    from plotly.subplots import make_subplots

    files = sorted(f for p in a.frames for f in glob.glob(p))
    rows = {}                                   # t -> {x: (yc, v)}
    for f in files:
        d = np.load(f, allow_pickle=True)
        bx, by = d["base_x"] / 1e3, d["base_y"] / 1e3
        ye = np.arange(np.floor(by.min()), np.ceil(by.max()) + a.dy, a.dy)
        yc = 0.5 * (ye[1:] + ye[:-1])
        for n, t in enumerate(d["frame_times"]):
            if a.field == "speed":
                v = np.hypot(d["base_vx"][n], d["base_vy"][n])
            elif a.field == "z":
                v = d["base_z"][n]
            else:
                v = d[f"base_{a.field}"][n]
            r = rows.setdefault(round(float(t), 1), {})
            for x in a.x:
                s = np.abs(bx - x) <= a.half
                k = np.clip(np.searchsorted(ye, by[s]) - 1, 0, len(yc) - 1)
                cnt = np.bincount(k, minlength=len(yc)).astype(float)
                sm = np.bincount(k, weights=v[s], minlength=len(yc))
                with np.errstate(invalid="ignore"):
                    m = sm / cnt
                ok = cnt > 0
                r[x] = (yc[ok], m[ok])
    times = sorted(rows)
    if not times:
        raise SystemExit("no frames")
    unit = "m" if a.field == "z" else "m/yr"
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
