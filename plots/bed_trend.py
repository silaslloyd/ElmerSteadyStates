#!/usr/bin/env python3
"""The trend of the basal heat balance and of the surface elevation through a series of full 3D states (e.g. every
mesh's start state since a restart): is the bed heading towards refreezing, is the surface dropping?

    python3 plots/bed_trend.py STATE.npz [STATE2.npz ...] OUT.html --params RUNDIR/parameters.lua
        [--bands 0 200 380 480 549 650]   (x bands, km)

Per state and x band (grounded bed only, area-weighted on a 1 km grid over the whole width), from the same column
budget as plots/basal_heat_budget.py (W/m^2 shown as mW/m^2, + = upward):
  q_rock  heat from the bedrock into the bed       q_ice  heat conducted away into the ice
  fric    friction heat                             net    q_rock + fric - q_ice (> 0: melting / warming,
                                                           < 0: cooling / refreezing)
  temp%   temperate share of the grounded bed       Zs     mean surface elevation (m), H mean thickness (m)
The page: net, q_ice and temperate share and Zs against time, one line per band. --params: a parameters.lua of the
run (for the sliding cap; the case's own has none and the cold-bed friction would be uncapped).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from basal_heat_budget import column_budget  # noqa: E402
from ess.case import eval_lua_parameters  # noqa: E402
from ess.statefile import find_name, load_state  # noqa: E402


def main():
    a = sys.argv[1:]
    params = None
    if "--params" in a:
        i = a.index("--params")
        params = a[i + 1]
        del a[i:i + 2]
    bands = [0, 200, 380, 480, 549, 650]
    if "--bands" in a:
        i = a.index("--bands")
        j = i + 1
        while j < len(a) and not a[j].startswith("--") and not a[j].endswith((".npz", ".html")):
            j += 1
        bands = [float(v) for v in a[i + 1:j]]
        del a[i:j]
    if len(a) < 2 or not params:
        raise SystemExit(__doc__)
    srcs, out = a[:-1], a[-1]
    P = eval_lua_parameters(params)
    from scipy.spatial import cKDTree
    rows = []
    for f in srcs:
        s = load_state(f)
        C, K, t = column_budget(s, P)
        # the surface elevation of each column: from the state's Zs record at the base nodes' (x, y)
        allf = dict(s.diag)
        allf.update(s.frozen)
        blocks = s.layout.split(s.x)
        for b in s.layout.blocks:
            allf[b.name] = (b.gids, blocks[b.name])
        zs = None
        try:
            gz, vz = allf[find_name(allf, "Zs")]
            gx = np.asarray(allf[find_name(allf, "coordinate 1")][0])
            X1 = dict(zip(gx, allf[find_name(allf, "coordinate 1")][1]))
            Y1 = dict(zip(np.asarray(allf[find_name(allf, "coordinate 2")][0]), allf[find_name(allf, "coordinate 2")][1]))
            zx = np.array([X1.get(g, np.nan) for g in gz]) / 1e3
            zy = np.array([Y1.get(g, np.nan) for g in gz]) / 1e3
            ok = np.isfinite(zx) & np.isfinite(zy)
            zs = (cKDTree(np.c_[zx[ok], zy[ok]]), np.asarray(vz, float)[ok])
        except KeyError:
            pass
        x, y = C["x"], C["y"]
        grd = C["gm"] > -0.5
        gx_ = np.arange(bands[0], bands[-1], 1.0) + 0.5
        gy_ = np.arange(np.nanmin(y), np.nanmax(y), 1.0) + 0.5
        GX, GY = np.meshgrid(gx_, gy_)
        near = cKDTree(np.c_[x, y]).query(np.c_[GX.ravel(), GY.ravel()])[1]
        bx = GX.ravel()
        per = []
        for b0, b1 in zip(bands[:-1], bands[1:]):
            cell = (bx >= b0) & (bx < b1)
            nodes = near[cell]
            g = grd[nodes]
            v = {}
            for k in ("q_rock", "q_ice", "fric", "net", "H"):
                arr = np.asarray(C[k], float)[nodes][g]
                v[k] = float(np.nanmean(arr)) if arr.size else np.nan
            v["temp"] = 100 * float(np.nanmean((C["ct"][nodes][g] > 0))) if g.any() else np.nan
            v["grounded"] = 100 * float(g.mean())
            if zs is not None:
                v["Zs"] = float(np.nanmean(zs[1][zs[0].query(np.c_[GX.ravel()[cell], GY.ravel()[cell]])[1]]))
            else:
                v["Zs"] = np.nan
            per.append(v)
        rows.append((t, os.path.basename(f), per))
        print(f"t {t:9.0f} {os.path.basename(f)}", flush=True)
    rows.sort(key=lambda r: r[0])
    names = [f"{b0:g}-{b1:g} km" for b0, b1 in zip(bands[:-1], bands[1:])]
    print(f"\n{'t (yr)':>9} {'band':>12} {'grnd%':>6} {'temp%':>6} {'q_rock':>7} {'q_ice':>7} {'fric':>7} {'net':>7} "
          f"{'H m':>6} {'Zs m':>7}   (mW/m^2; grounded bed)")
    for t, f, per in rows:
        for nm, v in zip(names, per):
            print(f"{t:9.0f} {nm:>12} {v['grounded']:6.1f} {v['temp']:6.1f} {1e3 * v['q_rock']:7.1f} "
                  f"{1e3 * v['q_ice']:7.1f} {1e3 * v['fric']:7.1f} {1e3 * v['net']:7.1f} {v['H']:6.0f} {v['Zs']:7.1f}")
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=["net basal heat (mW/m^2; > 0 melting, < 0 refreezing)",
                                        "heat conducted into the ice q_ice (mW/m^2)", "temperate share of the grounded bed (%)",
                                        "mean surface elevation Zs (m)"])
    ts = [r[0] for r in rows]
    cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]
    for k, nm in enumerate(names):
        c = cols[k % len(cols)]
        for r_, key, sc in ((1, "net", 1e3), (2, "q_ice", 1e3), (3, "temp", 1), (4, "Zs", 1)):
            fig.add_trace(go.Scatter(x=ts, y=[r[2][k][key] * sc for r in rows], mode="lines+markers", name=nm,
                                     line=dict(color=c), legendgroup=nm, showlegend=(r_ == 1)), row=r_, col=1)
    fig.add_hline(y=0, line=dict(color="black", dash="dot"), row=1, col=1)
    fig.update_xaxes(title_text="model time (yr)", row=4, col=1)
    fig.update_layout(height=1200, title="basal heat balance and surface elevation through the states")
    fig.write_html(out, include_plotlyjs="cdn", auto_open=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
