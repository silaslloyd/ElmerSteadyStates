#!/usr/bin/env python3
"""The two frictional-heating forms of [elmer] friction_heat on the same state, along the bed.

  flux  (the Newton runs' default):  q = C(T) |u_b|^2 * grounded, C = TDepSliding(fcoeff, T, dT, x)
  loads (the transients, ElmerStreams): q_i = frictionloads(L1, L2, L3, u, v, w, W, W) / s_i at bed node i,
        L = Flow Solution Loads (nodal reaction forces of the Stokes solve), s_i = Elmer's Temperature
        Boundary Weights at node i (the integral of its basis function over the bed: a nodal load divided by
        it is the heat flux it stands for; the weights the hydrology already divides the heat loads by). Also shown: -L.u without the per-component max(.,0).

Input: states written by `ess velocity --diag "Flow Solution Loads 1" ...` (one Stokes solve on the state),
and the parameters.lua of the run (fcoeff, dT, ess_slide_maxfactor, W, ess_marine).

  python3 plots/friction_heat_compare.py PARAMS_LUA OUT.html STATE_vel.npz [STATE_vel.npz ...]

Bed nodes along one side of the strip. Units as in Elmer (MPa, m, yr): MPa m/yr, shown as mW/m^2 (x 1e9 / 3.1557e7)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from ess.case import eval_lua_parameters  # noqa: E402
from ess.statefile import find_name, load_state  # noqa: E402
from flowline_transient_slider import field, on  # noqa: E402

MW = 1e9 / 3.15576e7          # MPa m/yr -> mW/m^2


def compare(path, P):
    s = load_state(path)
    cx, cy = field(s, "coordinate 1"), field(s, "coordinate 2")
    side = np.nanmin(cy[1])
    gb = s.frozen[find_name(s.frozen, "ColdTempMask")][0]
    gb = gb[np.isclose(on(cy, gb), side)]
    x = on(cx, gb)
    o = np.argsort(x)
    gb, x = gb[o], x[o]
    gm = field(s, "GroundedMask")
    grounded = (on(gm, gb) > -0.5).astype(float) if gm is not None else np.ones(len(gb))
    T = on(field(s, "Temperature"), gb)
    u = [on(field(s, f"Velocity {k}"), gb) if field(s, f"Velocity {k}") is not None else np.zeros(len(gb)) for k in (1, 2, 3)]
    L = []
    for k in (1, 2, 3):
        f = field(s, f"Flow Solution Loads {k}")
        if f is None and k < 3:
            raise SystemExit(f"{path}: no 'Flow Solution Loads {k}' (make it with ess velocity --diag ...)")
        L.append(on(f, gb) if f is not None else np.zeros(len(gb)))
    u = [np.nan_to_num(a) for a in u]
    L = [np.nan_to_num(a) for a in L]

    # flux: TDepSliding(fcoeff, T, dT, x) * grounded * |u|^2 (elmer/ess_utils.lua)
    e = -np.minimum(T - 273.15, 0.0) / P["dT"]
    mf = float(P.get("ess_slide_maxfactor", 0))
    if mf > 0:
        e = np.minimum(e, np.log(mf))
    C = P["fcoeff"] * np.exp(e)
    if int(P.get("ess_marine", 0)) == 0:
        print(f"  note: ess_marine = 0: the frontal zone (C/2 within 10 km of the front) is not applied here")
    q_flux = C * grounded * (u[0] ** 2 + u[1] ** 2 + u[2] ** 2)

    # loads: frictionloads(...) / nodal bed length, on GroundedMask (Temperature Load Condition)
    wf = field(s, "Strain Heating Boundary Weights") or field(s, "Temperature Boundary Weights")
    if wf is None:
        raise SystemExit(f"{path}: no Temperature / Strain Heating Boundary Weights (ess velocity --diag ...)")
    s_i = on(wf, gb)                                    # Elmer's own: the integral of each node's basis function over the bed
    load = sum(np.maximum(-L[k] * u[k], 0.0) for k in range(3))
    if float(P["W"]) < 1:
        load = load / 2
    fl = field(s, "Friction Loads")                      # Elmer's own frictionloads(...) export, when saved
    if fl is not None:
        d_ = np.nanmax(np.abs(on(fl, gb) - load)) if len(gb) else 0
        print(f"  Elmer's Friction Loads vs frictionloads recomputed here: max |diff| {d_:.3g}")
        load = np.nan_to_num(on(fl, gb))
    q_loads = load / s_i * grounded
    q_raw = -sum(L[k] * u[k] for k in range(3)) / s_i * grounded * (0.5 if float(P["W"]) < 1 else 1.0)

    ig = grounded > 0
    tot_f, tot_l = np.sum(q_flux * s_i), np.sum(q_loads * s_i)
    print(f"{os.path.basename(path)}: t = {float(s.meta.get('time', 0.0)):g} yr; grounded bed to {x[ig].max()/1e3:.2f} km")
    print(f"  sum over the side line  flux {tot_f*MW/1e3:.6g}  loads {tot_l*MW/1e3:.6g}  (W)  loads/flux {tot_l/tot_f:.6f}")
    d = (q_loads - q_flux)[ig]
    k = np.argmax(np.abs(d))
    print(f"  max |loads - flux| {abs(d[k])*MW:.4g} mW/m^2 at x = {x[ig][k]/1e3:.2f} km (flux there {q_flux[ig][k]*MW:.4g})")
    return dict(name=os.path.basename(path), t=float(s.meta.get("time", 0.0)), x=x / 1e3, flux=q_flux * MW,
                loads=q_loads * MW, raw=q_raw * MW, T=T)


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    P = eval_lua_parameters(sys.argv[1])
    for k in ("fcoeff", "dT", "W"):
        if k not in P:
            raise SystemExit(f"{sys.argv[1]}: no {k}")
    print(f"fcoeff {P['fcoeff']:g}  dT {P['dT']:g}  ess_slide_maxfactor {P.get('ess_slide_maxfactor', 0)}  "
          f"W {P['W']:g}  ess_marine {P.get('ess_marine', 0)}")
    res = [compare(f, P) for f in sys.argv[3:]]
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    n = len(res)
    fig = make_subplots(rows=2 * n, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        subplot_titles=sum([[f"{r['name']} (t = {r['t']:g} yr): frictional heating",
                                             "loads - flux"] for r in res], []))
    for i, r in enumerate(res):
        a, b = 2 * i + 1, 2 * i + 2
        fig.add_trace(go.Scatter(x=r["x"], y=r["flux"], name="flux: C(T)|u_b|^2", line=dict(color="#1f77b4"),
                                 legendgroup="f", showlegend=i == 0), row=a, col=1)
        fig.add_trace(go.Scatter(x=r["x"], y=r["loads"], name="loads: frictionloads / nodal length",
                                 line=dict(color="#d62728", dash="dash"), legendgroup="l", showlegend=i == 0), row=a, col=1)
        fig.add_trace(go.Scatter(x=r["x"], y=r["raw"], name="-L.u / nodal length (no max(.,0))",
                                 line=dict(color="#7f7f7f", dash="dot"), legendgroup="r", showlegend=i == 0,
                                 visible="legendonly"), row=a, col=1)
        fig.add_trace(go.Scatter(x=r["x"], y=r["loads"] - r["flux"], name="loads - flux", line=dict(color="black"),
                                 legendgroup="d", showlegend=i == 0), row=b, col=1)
        fig.update_yaxes(title_text="mW/m²", row=a, col=1)
        fig.update_yaxes(title_text="mW/m²", row=b, col=1)
    fig.update_xaxes(title_text="x (km)", row=2 * n, col=1)
    fig.update_layout(height=520 * n, template="simple_white", hovermode="x unified")
    fig.write_html(sys.argv[2], include_plotlyjs="cdn")
    print(f"wrote {sys.argv[2]}")


if __name__ == "__main__":
    main()
