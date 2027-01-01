#!/usr/bin/env python3
"""Vertical temperature profiles of a full 3D state (e.g. a mesh's <work>/<mesh>_start.npz) at chosen points:
temperature against height through the ice and the top of the bedrock, one line per point (plotly, one HTML page;
never opens a browser).

    python3 plots/temp_profiles.py STATE.npz OUT.html [--at X Y ...] [--rock 1000] [--G MW_PER_M2] [--params PARAMETERS.lua]

--at X Y (km, repeatable): the points; each uses the mesh column nearest it. Default: x 420 km at y 31 (the
surviving stream), 80 (the stagnant ridge), 98 (the collapsed stream), and x 250 km, y 65 (upstream).
--rock M: how much of the bedrock below the ice base to show (m, default 1000; the rock goes down ~10.7 km).
Drawn for reference: the melting point (0 C) and, per point, the straight conductive profile from the surface
temperature with the geothermal slope G/k (--G in mW/m^2, e.g. 65 for the run with hydro_overrides' gthf;
default the parameters' gthf) (dashed: the linear profile the ice would have with no
advection; where it passes 0 C above the bed, conduction alone would melt the bed). Printed per point: the column's
position, thickness, surface and basal temperature, and the temperature gradient in the bottom element.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ess.case import eval_lua_parameters  # noqa: E402
from ess.statefile import find_name, load_state  # noqa: E402


def opt(a, name, conv=float, default=None):
    if name not in a:
        return default
    i = a.index(name)
    v = conv(a[i + 1])
    del a[i:i + 2]
    return v


def main():
    a = sys.argv[1:]
    pts = []
    while "--at" in a:
        i = a.index("--at")
        pts.append((float(a[i + 1]), float(a[i + 2])))
        del a[i:i + 3]
    rock = opt(a, "--rock", default=1000.0)
    params = opt(a, "--params", conv=str, default="case/parameters.lua")
    Gm = opt(a, "--G", default=None)              # --G mW/m^2: the geothermal flux of the run (default: the parameters')
    if len(a) != 2:
        raise SystemExit(__doc__)
    src, out = a
    if not pts:
        pts = [(420.0, 31.0), (420.0, 80.0), (420.0, 98.0), (250.0, 65.0)]
    P = eval_lua_parameters(params)
    ki = P["heatconductivity"] * P["MPainPa"] / P["yearinsec"]
    G = Gm / 1e3 if Gm else float(P.get("gthf", 0.155)) * P["MPainPa"] / P["yearinsec"]
    s = load_state(src)
    allf = dict(s.diag)
    allf.update(s.frozen)
    blocks = s.layout.split(s.x)
    for b in s.layout.blocks:
        allf[b.name] = (b.gids, blocks[b.name])

    def on(name, g):
        rg, rv = allf[find_name(allf, name)]
        rg = np.asarray(rg)
        o = np.argsort(rg)
        j = np.clip(np.searchsorted(rg[o], g), 0, len(rg) - 1)
        return np.where(rg[o][j] == g, np.asarray(rv, float)[o][j], np.nan)
    g, T = allf[find_name(allf, "Temperature")]
    g = np.asarray(g)
    T = np.asarray(T, float)
    x, y, z = (on(f"coordinate {k}", g) for k in (1, 2, 3))
    zb = on("Zb", g)
    t = float(s.meta.get("time", np.nan))
    import plotly.graph_objects as go
    fig = go.Figure()
    cols = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
    colkey = np.round(x, 1) * 1e7 + np.round(y, 1)
    for k, (px, py) in enumerate(pts):
        d = np.hypot(x / 1e3 - px, y / 1e3 - py)
        j = int(np.nanargmin(d))
        m = colkey == colkey[j]                        # that column: the nodes with the same x, y
        o = np.argsort(z[m])
        zc, Tc = z[m][o], T[m][o]
        base = np.nanmax(zb[m]) if np.isfinite(zb[m]).any() else zc[np.argmin(np.abs(zc))]
        ib = int(np.argmin(np.abs(zc - base)))        # the ice base node
        ztop, Ttop = zc[-1], Tc[-1]
        H = ztop - zc[ib]
        keep = zc >= zc[ib] - rock
        c = cols[k % len(cols)]
        lab = f"x {x[j] / 1e3:.0f}, y {y[j] / 1e3:.0f} km (H {H:.0f} m)"
        fig.add_trace(go.Scatter(x=Tc[keep] - 273.15, y=zc[keep] - zc[ib], mode="lines+markers", name=lab,
                                 line=dict(color=c), marker=dict(size=4)))
        zz = np.linspace(0, H, 50)                     # the straight conductive profile with the geothermal slope
        fig.add_trace(go.Scatter(x=(Ttop - 273.15) + G / ki * (H - zz), y=zz, mode="lines", showlegend=False,
                                 line=dict(color=c, dash="dash", width=1), hoverinfo="skip"))
        grad = (Tc[ib + 1] - Tc[ib]) / (zc[ib + 1] - zc[ib]) if ib + 1 < len(zc) else np.nan
        print(f"{lab}: surface {Ttop - 273.15:.2f} C, base {Tc[ib] - 273.15:.2f} C, basal gradient "
              f"{-grad * 1e3:.1f} K/km (geothermal slope {G / ki * 1e3:.1f} K/km); column at {d[j]:.2f} km from the point")
    fig.add_vline(x=0, line=dict(color="black", dash="dot"), annotation_text="melting")
    fig.add_hline(y=0, line=dict(color="grey", width=1), annotation_text="ice base", annotation_position="bottom left")
    fig.update_layout(title=f"temperature profiles, t {t:.6g} yr (solid: the model; dashed: straight conduction from "
                            f"the surface with G = {1e3 * G:.0f} mW/m^2)",
                      xaxis_title="temperature (C)", yaxis_title="height above the ice base (m)", height=800,
                      legend=dict(x=0.01, y=0.99))
    fig.write_html(out, include_plotlyjs="cdn", auto_open=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
