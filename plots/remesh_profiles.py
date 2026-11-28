#!/usr/bin/env python3
"""Plotly page: the surface elevation Zs and the bed temperature (the ice base) of a point before and after its remeshing
(jobs/gl_remesh_point.py), x along the flow in km. Three panels: Zs; the bed temperature; the bed temperature zoomed on the temperate head
(markers = the mesh's nodes there, so the resolution shows). Original: black; remeshed: red.

    python3 plots/remesh_profiles.py ORIGINAL.npz REMESHED.npz [--zoom KM] [--out FILE.html]

--zoom: the half-width of the zoom window around the head x = x_gl - d (km, default 2).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sweep_profiles import one  # noqa: E402


def main():
    a = sys.argv[1:]
    out, zoom = "remesh_profiles.html", 2.0
    for name in ("--out", "--zoom"):
        if name in a:
            i = a.index(name)
            v = a[i + 1]
            del a[i:i + 2]
            if name == "--out":
                out = v
            else:
                zoom = float(v)
    if len(a) != 2:
        sys.exit(__doc__)
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    items = []
    for lab, p, col in (("original mesh", a[0], "black"), ("remeshed", a[1], "red")):
        d, xgl, surf, bed, _ = one(p)
        with np.load(p) as z:
            tsurf = float(z["p"])
        items.append((lab, d, xgl, surf, bed, col, tsurf))
    d, xgl = items[1][1], items[1][2]
    head = (xgl - d) if (d is not None and xgl is not None) else None
    fig = make_subplots(rows=3, cols=1, vertical_spacing=0.08,
                        subplot_titles=("surface elevation Zs (m)", "bed temperature at the ice base (K)",
                                        "bed temperature near the temperate head (markers: mesh nodes)"))
    for lab, d, xgl, (xs, zs), (xb, tb), col, ts in items:
        nn = f" ({len(xb)} bed columns)"
        fig.add_trace(go.Scatter(x=xs, y=zs, mode="lines", name=lab + nn, legendgroup=lab, line=dict(color=col, width=1.5)), 1, 1)
        fig.add_trace(go.Scatter(x=xb, y=tb, mode="lines", name=lab, legendgroup=lab, showlegend=False, line=dict(color=col, width=1.5)), 2, 1)
        sel = (np.abs(xb - head) <= zoom) if head is not None else np.ones(len(xb), bool)
        fig.add_trace(go.Scatter(x=xb[sel], y=tb[sel], mode="lines+markers", name=lab, legendgroup=lab, showlegend=False,
                                 line=dict(color=col, width=1), marker=dict(color=col, size=5)), 3, 1)
    if head is not None:
        fig.update_xaxes(range=[head - zoom, head + zoom], row=3, col=1)
    fig.update_xaxes(title_text="x (km)", row=3, col=1)
    t = f"Tsurf = {items[1][6]:.2f} K" + (f", d = {d:.2f} km, temperate head at x = {head:.2f} km" if head is not None else "")
    fig.update_layout(title=t, height=1100, hovermode="x unified", legend=dict(title="mesh"), plot_bgcolor="#eef1f8")
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"{out}: {t}; bed columns {len(items[0][4][0])} -> {len(items[1][4][0])}")


if __name__ == "__main__":
    main()
