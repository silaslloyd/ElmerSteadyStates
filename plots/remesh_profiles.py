#!/usr/bin/env python3
"""Plotly page: the surface elevation Zs, the bed temperature (the ice base) and the basal melt rate of a point before and after its
remeshing (jobs/gl_remesh_point.py), x along the flow in km. Seven panels: Zs; the bed temperature; the basal melt rate (m/yr of ice, positive
melting, negative refreezing, temperate grounded bed only: solid = the energy balance at the bed, rho L m = rock flux + friction heating C|u_b|^2
- conduction into the ice (plots/plot_melt.py melt_energy_profile); dotted = the heat solver's reaction loads); and the bed temperature and the
melt rate and the frictional heating C(T)|u_b|^2 (mW/m^2; the third panel below the melt) zoomed on the temperate head (markers = the
mesh's nodes there, so the resolution shows). Original: black; remeshed: red.

    python3 plots/remesh_profiles.py [ORIGINAL.npz] REMESHED.npz [--zoom KM] [--label TEXT] [--colour C] [--out FILE.html]

One file: only the remeshed state is drawn. --zoom: the half-width of the zoom window around the head x = x_gl - d (km, default 2).
A state without Temperature Loads (saved without the heat diagnostics) gets no melt line.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sweep_profiles import one  # noqa: E402
from plot_melt import MW_PER_MPA_M_YR, melt_energy_profile, melt_profile  # noqa: E402


def main():
    a = sys.argv[1:]
    out, zoom, label, colour = "remesh_profiles.html", 2.0, None, None
    for name in ("--out", "--zoom", "--label", "--colour"):
        if name in a:
            i = a.index(name)
            v = a[i + 1]
            del a[i:i + 2]
            if name == "--out":
                out = v
            elif name == "--label":
                label = v
            elif name == "--colour":
                colour = v
            else:
                zoom = float(v)
    if len(a) not in (1, 2):
        sys.exit(__doc__)
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    labs = (("original mesh", "black"), ("remeshed", "red"))
    if len(a) == 1:
        labs = ((label or "remeshed", colour or "red"),)      # --label / --colour: one state's name (page title, legend) and line colour
    items = []
    for (lab, col), p in zip(labs, a):
        d, xgl, surf, bed = one(p)[:4]
        try:
            melt = melt_profile(p)
        except Exception as e:                                       # noqa: BLE001
            print(f"{p}: no melt rate ({e})")
            melt = None
        if melt is None:
            print(f"{p}: no Temperature Loads / boundary weights in the state: no load-based melt line")
        try:
            emelt = melt_energy_profile(p, cold=True)
        except Exception as e:                                       # noqa: BLE001
            print(f"{p}: no energy-balance melt ({e})")
            emelt = None
        if emelt is None:
            print(f"{p}: no velocities / temperatures for the energy-balance melt")
        elif melt is not None:
            both = np.isfinite(emelt[1]) & np.isfinite(melt[1]) if len(emelt[0]) == len(melt[0]) else None
            if both is not None and both.any():
                de, dl = emelt[1][both], melt[1][both]
                print(f"{lab}: melt, energy balance vs reaction loads on {int(both.sum())} columns: rms(energy) {np.sqrt(np.mean(de ** 2)):.3g}, "
                      f"rms(loads) {np.sqrt(np.mean(dl ** 2)):.3g}, rms(difference) {np.sqrt(np.mean((de - dl) ** 2)):.3g} m/yr")
        fric = emelt[2] if emelt is not None else None            # the three fluxes of the energy balance (also on the cold bed)
        if emelt is not None:                                     # the melt line: the temperate bed only
            emelt = (emelt[0], np.where(emelt[2]["temperate"] > 0.5, emelt[1], np.nan), emelt[2], emelt[3])
        with np.load(p) as z:
            tsurf = float(z["p"])
        items.append((lab, d, xgl, surf, bed, (melt, emelt, fric), col, tsurf))
    d, xgl = items[-1][1], items[-1][2]
    head = (xgl - d) if (d is not None and xgl is not None) else None
    fig = make_subplots(rows=7, cols=1, vertical_spacing=0.04,
                        subplot_titles=("surface elevation Zs (m)", "bed temperature at the ice base (K)",
                                        "basal melt rate on the temperate bed (m/yr of ice; negative: refreezing; solid: energy balance, dotted: reaction loads)",
                                        "grounded bed: frictional heating C(T)|u_b|^2 (solid) and heat-flux jump across the bed k_ice dT/dn - k_rock dT/dn (dashed), mW/m^2",
                                        "bed temperature near the temperate head (markers: mesh nodes)",
                                        "basal melt rate near the temperate head (markers: mesh nodes)",
                                        "frictional heating (solid) and flux jump (dashed) near the temperate head (markers: mesh nodes)"))
    for lab, d, xgl, (xs, zs), (xb, tb), melt, col, ts in items:
        nn = f" ({len(xb)} bed columns)"
        fig.add_trace(go.Scatter(x=xs, y=zs, mode="lines", name=lab + nn, legendgroup=lab, line=dict(color=col, width=1.5)), 1, 1)
        fig.add_trace(go.Scatter(x=xb, y=tb, mode="lines", name=lab, legendgroup=lab, showlegend=False, line=dict(color=col, width=1.5)), 2, 1)
        sel = (np.abs(xb - head) <= zoom) if head is not None else np.ones(len(xb), bool)
        fig.add_trace(go.Scatter(x=xb[sel], y=tb[sel], mode="lines+markers", name=lab, legendgroup=lab, showlegend=False,
                                 line=dict(color=col, width=1), marker=dict(color=col, size=5)), 5, 1)
        melt, emelt, fric = melt
        for src, nm, line, show in ((emelt, "energy balance", dict(color=col, width=1.5), True),
                                    (melt, "reaction loads", dict(color=col, width=1, dash="dot"), True)):
            if src is None or not show:
                continue
            xm, mm = src[0], src[1]
            fig.add_trace(go.Scatter(x=xm, y=mm, mode="lines", name=f"{lab}: melt, {nm}", legendgroup=lab, showlegend=False, connectgaps=False,
                                     line=line), 3, 1)
            selm = (np.abs(xm - head) <= zoom) if head is not None else np.ones(len(xm), bool)
            fig.add_trace(go.Scatter(x=xm[selm], y=mm[selm], mode="lines+markers" if nm == "energy balance" else "lines", name=f"{lab}: melt, {nm}",
                                     legendgroup=lab, showlegend=False, connectgaps=False, line=line,
                                     marker=dict(color=col, size=5)), 6, 1)
        if fric is not None:
            xv, parts = emelt[0], fric
            for key, nm, line in (("friction", "frictional heating", dict(color=col, width=1.5)),
                                  ("jump", "flux jump k_ice dT/dn - k_rock dT/dn", dict(color=col, width=1.5, dash="dash"))):
                vv = parts["friction"] * MW_PER_MPA_M_YR if key == "friction" else (parts["rock"] - parts["ice"]) * MW_PER_MPA_M_YR
                fig.add_trace(go.Scatter(x=xv, y=vv, mode="lines", name=f"{lab}: {nm}", legendgroup=lab, showlegend=False, connectgaps=False,
                                         line=line), 4, 1)
                selv = (np.abs(xv - head) <= zoom) if head is not None else np.ones(len(xv), bool)
                fig.add_trace(go.Scatter(x=xv[selv], y=vv[selv], mode="lines+markers", name=f"{lab}: {nm}", legendgroup=lab, showlegend=False,
                                         connectgaps=False, line=line, marker=dict(color=col, size=5)), 7, 1)
    for row in (3, 6):
        fig.add_hline(y=0, line=dict(color="grey", width=0.8), row=row, col=1)
    if head is not None:
        for row in (5, 6, 7):
            fig.update_xaxes(range=[head - zoom, head + zoom], row=row, col=1)
    fig.update_xaxes(title_text="x (km)", row=7, col=1)
    for row in (3, 6):
        fig.update_yaxes(title_text="m/yr", row=row, col=1)
    for row in (4, 7):
        fig.update_yaxes(title_text="mW/m^2", row=row, col=1)
    t = (f"{label}: " if label else "") + f"Tsurf = {items[-1][7]:.2f} K" + (f", d = {d:.2f} km, temperate head at x = {head:.2f} km" if head is not None else "")
    fig.update_layout(title=t, height=2000, hovermode="x unified", legend=dict(title="mesh"), plot_bgcolor="#eef1f8")
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"{out}: {t}; bed columns " + " -> ".join(str(len(q[4][0])) for q in items))


if __name__ == "__main__":
    main()
