#!/usr/bin/env python3
"""
Surface profile Zs(x) (with the ice base and the bed where the state has them) and basal temperature Tb(x) (with the pressure-melting point Tm = 273.15 - 8.7e-4 K/m x ice
thickness) and Tb - Tm, of one or more steady states, one small html. Run it where the states are (cluster) and fetch only the html.

    python3 plots/plot_state_lines.py work/gl_ssa_gl549/sweep_gl549s100p_g500/seg_sm0500/points/state_00449.npz [more.npz ...] [OUT.html]
Several states are drawn on top of each other, one colour each (the legend names the state and its Tsurf). A dotted vertical line marks the grounding line.
Env: X_MIN / X_MAX (km) zoom.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from plot_branch_states import extract  # noqa: E402

PAL = ["#1f5fbf", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b"]


def main():
    files = [a for a in sys.argv[1:] if a.endswith(".npz")]
    outs = [a for a in sys.argv[1:] if a.endswith(".html")]
    if not files:
        raise SystemExit(__doc__)
    out = outs[0] if outs else "state_lines.html"
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.38, 0.31, 0.31],
                        subplot_titles=("surface profile", "basal temperature and the pressure-melting point", "basal temperature relative to the pressure-melting point, Tb - Tm (0 = temperate)"))
    for i, f in enumerate(files):
        s = extract(f)
        col = PAL[i % len(PAL)]
        lab = f"{os.path.basename(f)[:-4]} (Tsurf {s['p']:.2f})"
        if "zs" in s:
            fig.add_trace(go.Scatter(x=s["xs"] / 1e3, y=s["zs"], mode="lines", line=dict(color=col, width=2), name=lab, legendgroup=lab,
                                     hovertemplate="x %{x:.2f} km<br>Zs %{y:.1f} m<extra>" + lab + "</extra>"), row=1, col=1)
        if "zb" in s:
            fig.add_trace(go.Scatter(x=s["xzb"] / 1e3, y=s["zb"], mode="lines", line=dict(color=col, width=1.2, dash="dash"), name=lab + " ice base", legendgroup=lab, showlegend=False,
                                     hovertemplate="x %{x:.2f} km<br>ice base %{y:.1f} m<extra>" + lab + "</extra>"), row=1, col=1)
        if "bed" in s:
            fig.add_trace(go.Scatter(x=s["xbed"] / 1e3, y=s["bed"], mode="lines", line=dict(color=col, width=1.2, dash="dot"), name=lab + " bed", legendgroup=lab, showlegend=False,
                                     hovertemplate="x %{x:.2f} km<br>bed %{y:.1f} m<extra>" + lab + "</extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=s["xb"] / 1e3, y=s["Tb"], mode="lines", line=dict(color=col, width=2), name=lab, legendgroup=lab, showlegend=False,
                                 hovertemplate="x %{x:.2f} km<br>Tb %{y:.3f} K<extra>" + lab + "</extra>"), row=2, col=1)
        if "zs" in s and "zb" in s:                                           # the pressure-melting point at the bed nodes
            H = np.interp(s["xb"], s["xs"], s["zs"]) - np.interp(s["xb"], s["xzb"], s["zb"])
            fig.add_trace(go.Scatter(x=s["xb"] / 1e3, y=273.15 - 8.7e-4 * H, mode="lines", line=dict(color=col, width=1.2, dash="dash"), name=lab + " Tm", legendgroup=lab, showlegend=False,
                                     hovertemplate="x %{x:.2f} km<br>Tm %{y:.3f} K<extra>" + lab + "</extra>"), row=2, col=1)
            fig.add_trace(go.Scatter(x=s["xb"] / 1e3, y=np.asarray(s["Tb"]) - (273.15 - 8.7e-4 * H), mode="lines", line=dict(color=col, width=2), name=lab, legendgroup=lab, showlegend=False,
                                     hovertemplate="x %{x:.2f} km<br>Tb - Tm %{y:.3f} K<extra>" + lab + "</extra>"), row=3, col=1)
        if s.get("x_gl") is not None and np.isfinite(s["x_gl"]):
            for r in (1, 2, 3):
                fig.add_vline(x=float(s["x_gl"]) / 1e3, line=dict(color=col, width=1, dash="dot"), row=r, col=1)
        tb = np.asarray(s["Tb"])
        print(f"{os.path.basename(f)}: Tsurf {s['p']:.3f} K; x {s['xb'].min() / 1e3:.1f} .. {s['xb'].max() / 1e3:.1f} km; Tb {tb.min():.3f} .. {tb.max():.3f} K; grounding line " + (f"{float(s['x_gl']) / 1e3:.2f} km" if s.get("x_gl") is not None else "n/a"))
    xm = os.environ.get("X_MIN"), os.environ.get("X_MAX")
    if xm[0] or xm[1]:
        fig.update_xaxes(range=[float(xm[0]) if xm[0] else None, float(xm[1]) if xm[1] else None])
    fig.add_hline(y=0.0, line=dict(color="black", width=1, dash="dot"), row=3, col=1)
    fig.update_xaxes(title_text="x (km)", row=3, col=1)
    fig.update_yaxes(title_text="elevation (m)", row=1, col=1)
    fig.update_yaxes(title_text="basal temperature (K)", row=2, col=1)
    fig.update_yaxes(title_text="Tb - Tm (K)", row=3, col=1)
    fig.update_layout(template="plotly_white", height=950, legend=dict(orientation="h", y=-0.12), title="surface profile and basal temperature (dashed: ice base and bed in the upper panel, pressure-melting point in the lower; dotted vertical: grounding line)")
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
