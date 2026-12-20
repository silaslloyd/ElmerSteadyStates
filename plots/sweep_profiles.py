#!/usr/bin/env python3
"""
One plotly page with four plots: all a sweep's points' surface profiles (Zs over x), all their bed temperatures (the ice base,
K), all their steady-state hydrology (the water sheet thickness on the bed, m) and their basal melt rates (m/yr of ice, the states' "Melt Rate"
record: positive melting, negative refreezing, temperate bed only), one line per point, coloured by the patch length d. A slider picks the sweep by its parameter value (surface temperature Tsurf).

  python3 plots/sweep_profiles.py STATE [STATE ...] [-- STATE [STATE ...]] ... --out page.html
One sweep per group of states, groups separated by --; the first state of a group (e.g. steady_temperate.npz) is drawn as d = whole
grounded bed when it has no meta::sweep_d. Tsurf is the state's p. Groups without a readable state are left out.
The SIA steady state (plots/data/sia_profile.npz) is drawn on the Tsurf 268.15 K slider position (--sia-tsurf K, --no-sia): its surface in the "temperate fit" of plot_section.py --sia
(fitted to the surface of that sweep's point whose patch length is nearest the SIA's, over the SIA's temperate range), its basal temperature, the cold/temperate transition marked.
Needs numpy and plotly.
"""
import csv
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from plot_state import load, on_side  # noqa: E402
from ess.statefile import find_name  # noqa: E402


def one(path):
    """(d km or None, x_gl km or None, (x, Zs), (x of bed, bed temperature), water sheet (x, h) or None, melt rate (x, m/yr) or None)"""
    layout, fields, diag, frozen, _, _ = load(path, 0)
    coords = {f"coordinate {c}": diag[find_name(diag, f"coordinate {c}")] for c in (1, 2, 3)}
    gx, X = coords["coordinate 1"]
    gz, Z = coords["coordinate 3"]
    xs = lambda g: X[np.searchsorted(gx, g)] / 1e3
    zs_ = lambda g: Z[np.searchsorted(gz, g)]
    nm = next(n for n in layout.names if n.lower() == "zs")
    g = next(b.gids for b in layout.blocks if b.name == nm)
    s = on_side(g, coords)
    x = xs(g[s])
    o = np.argsort(x)
    surf = (x[o], fields[nm][s][o])
    tn = next(n for n in layout.names if n.lower() == "temperature")
    g = next(b.gids for b in layout.blocks if b.name == tn)
    s = on_side(g, coords)
    x, z, T = np.round(xs(g[s]), 3), zs_(g[s]), fields[tn][s]
    # the ice base Zb (layout block, else a frozen / diagnostic record): the bed temperature is the ice's lowest node, not the rock's
    zb = None
    nb = next((n for n in layout.names if n.lower() == "zb"), None)
    if nb is not None:
        gb, vb = next(b.gids for b in layout.blocks if b.name == nb), fields[nb]
    else:
        src = {**diag, **frozen}
        kb = next((k for k in src if k.lower() == "zb"), None)
        gb, vb = src[kb] if kb is not None else (None, None)
    if gb is not None:
        sb = on_side(gb, coords)
        o = np.argsort(xs(gb[sb]))
        zb = (xs(gb[sb])[o], vb[sb][o])
        ice = z >= np.interp(x, *zb) - 0.5
        x, z, T = x[ice], z[ice], T[ice]
    else:
        print(f"{path}: no Zb, the lowest temperature node of each column is used")
    ux = np.unique(x)
    bx, bt = [], []
    for u in ux:
        m = x == u
        bx.append(u)
        bt.append(T[m][np.argmin(z[m])])
    hyd = None                                   # the water sheet (SheetSolverhw) is among the state's diagnostics (the map's end
    for recs in (diag, frozen):                  # value) or its frozen fields (carried between chunks)
        hk = next((k for k in recs if k.lower() == "water sheet thickness"), None)
        if hk is not None:
            gh, vh = recs[hk]
            sh = on_side(gh, coords)
            xh = xs(gh[sh])
            o = np.argsort(xh)
            hyd = (xh[o], np.asarray(vh, float)[sh][o])
            break
    melt = None                                  # the melt rate on the temperate bed (the state's "Melt Rate" record, as the hydrology check wrote it)
    for recs in (diag, frozen):
        mk = next((k for k in recs if k.lower() == "melt rate"), None)
        if mk is not None:
            gm, vm = recs[mk]
            sm = on_side(gm, coords)
            xm = xs(gm[sm])
            ok = np.isfinite(np.asarray(vm, float)[sm])
            if ok.any():
                xr = np.round(xm[ok], 4)
                ux_, inv_ = np.unique(xr, return_inverse=True)       # one value per x (the nodes across the flowline averaged)
                mm = np.bincount(inv_, weights=np.asarray(vm, float)[sm][ok]) / np.bincount(inv_)
                melt = (ux_, mm)
            break
    if hyd is None and not getattr(one, "_told", False):
        one._told = True
        print(f"{path}: no 'Water Sheet Thickness' record; diagnostics: {', '.join(diag)}; frozen: {', '.join(frozen)}")
    with np.load(path) as zz:
        d = float(zz["meta::sweep_d"]) / 1e3 if "meta::sweep_d" in zz.files else None
        xgl = float(zz["meta::x_gl"]) / 1e3 if "meta::x_gl" in zz.files else None
    return d, xgl, surf, (np.array(bx), np.array(bt)), hyd, melt


_CSV = {}


def _rows(f):
    if f not in _CSV:
        try:
            with open(f) as fh:
                _CSV[f] = list(csv.DictReader(fh))
        except OSError:
            _CSV[f] = []
    return _CSV[f]


def consistency(path):
    """True / False: the consistency flag of a point, from the csv of its folder (sweep.csv or bisect.csv, the row of its d; check.csv for a
    fully temperate state); None: not recorded"""
    folder, base = os.path.dirname(path), os.path.basename(path)
    flag = lambda r: {"1": True, "0": False}.get(str(r.get("consistent", "")).strip())
    if base == "steady_temperate.npz":
        rows = _rows(os.path.join(folder, "check.csv"))
        return flag(rows[0]) if rows else None
    m = re.match(r"state_(\d+)\.npz$", base)
    if not m:
        return None
    top = os.path.dirname(folder)
    for name in ("sweep.csv", "bisect.csv"):
        for r in _rows(os.path.join(top, name)):
            try:
                if round(float(r["d_km"]) * 10) == int(m.group(1)) and str(r.get("converged", "1")).strip() == "1":
                    return flag(r)
            except (KeyError, ValueError):
                continue
    return None


def load_group(paths):
    pts = []
    for p in paths:
        try:
            pts.append((p,) + one(p))
        except Exception as e:
            print(f"skip {p}: {e}")
    if not pts:
        return None
    with np.load(next(q[0] for q in pts)) as zz:
        tsurf = float(zz["p"])
    xgl = next((q[2] for q in pts if q[2] is not None), None)
    if xgl is not None:
        _XGL.setdefault("v", xgl)
    known = [q[1] for q in pts if q[1] is not None]
    top = xgl if xgl is not None else (max(known) + 25 if known else 0.0)   # the whole grounded bed
    pts = [(p, d if d is not None else top, s, b, h, consistency(p), ml) for p, d, xg, s, b, h, ml in pts]
    pts.sort(key=lambda q: -q[1])
    nh = sum(q[4] is None for q in pts)
    if nh:
        print(f"Tsurf {tsurf:.2f}: {nh} of {len(pts)} states have no water sheet thickness record")
    return tsurf, pts


SIA_FILE = os.path.join(HERE, "data", "sia_profile.npz")
_XGL = {}                                    # the grounding line (km), from the first state that has it


def add_sia(fig, go, owner, k, xgl, ref, path=SIA_FILE, vis=False):
    """the dimensionless SIA steady state (plots/data/sia_profile.npz) drawn on the slider position of sweep k: its surface and bed in the
    "temperate fit" of plots/plot_section.py --sia (x scale from the grounding line's position, the geometry scaled vertically and translated, both by
    least squares on the reference surface `ref` = (x km, Zs) over the profile's TEMPERATE range x_t .. grounding line), its basal temperature
    T0 + 5 K Tb (jobs/sia_start.py's bed value; Tb = 0 melting) in the second panel, no water sheet. Returns the fit text, or None (no file / no
    cold-temperate transition / no reference)."""
    try:
        z = np.load(path)
        xd, bd, hd, tb = z["x"], z["bed"], z["h"], z["Tb"]
    except Exception as e:                                           # noqa: BLE001
        print(f"no SIA state: {e}")
        return None
    fl = hd * 920.0 / 1003.27 < -bd                                  # RHO_I, RHO_W of case/parameters.lua (plot_section.py)
    i = int(np.argmax(fl)) if fl.any() else len(xd) - 1
    xd, bd, hd, tb = xd[:i + 1], bd[:i + 1], hd[:i + 1], tb[:i + 1]
    warm = tb >= -1e-9
    if not warm.any() or warm[0] or xgl is None or ref is None:
        print(f"no SIA state drawn: cold/temperate transition {'found' if warm.any() and not warm[0] else 'NOT found'}, grounding line "
              f"{'unknown (no meta::x_gl in the states)' if xgl is None else f'{xgl:.1f} km'}, reference surface {'missing' if ref is None else 'ok'}")
        return None
    xk = xd / xd[-1] * xgl                                           # km
    xt = float(xk[int(np.argmax(warm))])
    mt = xk >= xt
    target = np.interp(xk[mt], ref[0], ref[1])
    (Z, c), *_ = np.linalg.lstsq(np.c_[bd[mt] + hd[mt], np.ones(int(mt.sum()))], target, rcond=None)
    zs_fit, zb_fit = Z * (bd + hd) + c, Z * bd + c
    rms = float(np.sqrt(np.mean((zs_fit[mt] - target) ** 2)))
    col = "#8e44ad"
    lab = "SIA steady state"
    fig.add_trace(go.Scatter(x=xk, y=zs_fit, mode="lines", name=lab, legendgroup="sia", visible=vis, line=dict(color=col, width=2.6, dash="dash")), 1, 1)
    fig.add_trace(go.Scatter(x=xk, y=zb_fit, mode="lines", name="SIA bed (fitted)", legendgroup="sia", showlegend=False, visible=vis,
                             line=dict(color=col, width=1.2, dash="dot")), 1, 1)
    fig.add_trace(go.Scatter(x=[xt], y=[float(np.interp(xt, xk, zs_fit))], mode="markers", name=f"cold / temperate transition, x = {xt:.0f} km",
                             legendgroup="sia", visible=vis, marker=dict(symbol="diamond", size=12, color=col)), 1, 1)
    fig.add_trace(go.Scatter(x=xk, y=273.15 + 5.0 * np.minimum(tb, 0.0), mode="lines", name=lab, legendgroup="sia", showlegend=False, visible=vis,
                             line=dict(color=col, width=2.6, dash="dash")), 2, 1)
    fig.add_trace(go.Scatter(x=[], y=[], mode="lines", name=lab, legendgroup="sia", showlegend=False, visible=vis), 3, 1)
    owner += [k] * 5
    return (f"SIA steady state (temperate fit): transition at x = {xt:.1f} km of {xgl:.1f} km (temperate fraction {1 - xt / xgl:.3f}), z scale {Z:.0f} m, "
            f"translated {c:+.0f} m, rms surface misfit {rms:.1f} m over {xt:.0f} .. {xgl:.0f} km")


def write_with_map(fig, mapf, marks, tsurfs, k0, out):
    """the profiles (left) and the consistency map (right, plots/consistency_map.py --json; stays in view while scrolling) on one page;
    the map carries a marker at (Tsurf, head x) of the state on the slider (marks: Tsurf -> head km), moved when the slider moves"""
    import json
    import plotly
    m = json.load(open(mapf))
    md = m["fig"]
    pos = []
    for t in tsurfs:
        x = marks.get(round(t, 2))
        if x is not None and m.get("frac"):
            x = 1.0 - x / m.get("xgl", 548.93)
        pos.append((t, x) if m.get("swap") else (x, t))
    md["data"].append(dict(type="scatter", mode="markers", name="this state", x=[pos[k0][0]], y=[pos[k0][1]], showlegend=True,
                           marker=dict(symbol="star", size=20, color="black", line=dict(color="white", width=1.5)),
                           hovertemplate="this state<extra></extra>"))
    imark = len(md["data"]) - 1
    md["layout"]["height"] = 900
    ver = plotly.offline.get_plotlyjs_version()
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{os.path.basename(out)}</title>
<script src="https://cdn.plot.ly/plotly-{ver}.min.js"></script></head>
<body style="margin:0"><div style="display:flex;align-items:flex-start">
<div id="prof" style="flex:1 1 55%;min-width:0"></div>
<div id="cmap" style="flex:1 1 45%;min-width:0;position:sticky;top:0"></div></div>
<script>
const P = {fig.to_json()};
const M = {json.dumps(md)};
const POS = {json.dumps(pos)};
Plotly.newPlot("prof", P.data, P.layout, {{responsive: true}});
Plotly.newPlot("cmap", M.data, M.layout, {{responsive: true}});
document.getElementById("prof").on("plotly_sliderchange", function (e) {{
  const p = POS[e.slider.active] || [null, null];
  Plotly.restyle("cmap", {{x: [[p[0]]], y: [[p[1]]]}}, [{imark}]);
}});
</script></body></html>"""
    with open(out, "w") as fh:
        fh.write(page)


def main():
    a = sys.argv[1:]
    out = "sweep_profiles.html"
    sia_T = 268.15                               # the SIA steady state's Tsurf: drawn on that sweep's slider position (--sia-tsurf K; --no-sia: none)
    if "--no-sia" in a:
        a.remove("--no-sia"); sia_T = None
    if "--sia-tsurf" in a:
        i = a.index("--sia-tsurf"); sia_T = float(a[i + 1]); del a[i:i + 2]
    if "--out" in a:
        i = a.index("--out"); out = a[i + 1]; del a[i:i + 2]
    mapf, marks = None, {}                       # --map FIG.json (plots/consistency_map.py --json) --marks T:X,T:X..: the map beside
    if "--map" in a:                             # the profiles, a marker at (Tsurf, head x km) of the slider's Tsurf
        i = a.index("--map"); mapf = a[i + 1]; del a[i:i + 2]
    if "--marks" in a:
        i = a.index("--marks"); marks = {round(float(u.split(":")[0]), 2): float(u.split(":")[1]) for u in a[i + 1].split(",") if u}
        del a[i:i + 2]
    groups, cur = [], []
    for t in a + ["--"]:
        if t == "--":
            if cur:
                groups.append(cur)
            cur = []
        else:
            cur.append(t)
    import plotly.graph_objects as go
    from plotly.colors import sample_colorscale
    from plotly.subplots import make_subplots
    sweeps = [g for g in (load_group(g) for g in groups) if g]
    if not sweeps:
        sys.exit("no states")
    sweeps.sort(key=lambda t: t[0])
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=("surface elevation Zs (m)", "bed temperature at the ice base (K)", "water sheet thickness on the bed, steady-state hydrology (m)",
                                        "basal melt rate on the temperate bed (m/yr of ice; negative: refreezing)"))
    owner = []                                   # per trace: the sweep it belongs to
    k0 = min(range(len(sweeps)), key=lambda j: abs(sweeps[j][0] - sia_T)) if sia_T is not None else 0     # the slider opens at the SIA's Tsurf (the base sweep)
    for k, (ts, pts) in enumerate(sweeps):
        ds = [q[1] for q in pts]
        lo, hi = min(ds), max(ds)
        seen = set()
        dc = [q[1] for q in pts if q[5] is not False]            # the colour scale runs over the CONSISTENT states: the first one is its start
        di = [q[1] for q in pts if q[5] is False]
        lc, hc = (min(dc), max(dc)) if dc else (lo, hi)
        li, hi_ = (min(di), max(di)) if di else (lo, hi)
        for p, d, s, b, h, cons, ml in pts:
            if cons is False:                                   # an inconsistent state: shades of grey (dark to light with d), not coloured
                g = int(round(70 + 130 * (0.0 if hi_ == li else (d - li) / (hi_ - li))))
                c = f"rgb({g},{g},{g})"
            else:
                c = sample_colorscale("Viridis", [0.0 if hc == lc else (d - lc) / (hc - lc)])[0]
            lab = f"d = {d:.1f} km"
            first = lab not in seen                  # two states at the same d (overlapping segments, a bisection point): one legend entry, both toggle together
            seen.add(lab)
            vis = k == k0
            fig.add_trace(go.Scatter(x=s[0], y=s[1], mode="lines", name=lab, legendgroup=lab, showlegend=first, visible=vis, line=dict(color=c, width=1.5)), 1, 1)
            fig.add_trace(go.Scatter(x=b[0], y=b[1], mode="lines", name=lab, legendgroup=lab, showlegend=False, visible=vis, line=dict(color=c, width=1.5)), 2, 1)
            fig.add_trace(go.Scatter(x=h[0] if h is not None else [], y=h[1] if h is not None else [], mode="lines", name=lab, legendgroup=lab,
                                     showlegend=False, visible=vis, line=dict(color=c, width=1.5)), 3, 1)
            fig.add_trace(go.Scatter(x=ml[0] if ml is not None else [], y=ml[1] if ml is not None else [], mode="lines", name=lab, legendgroup=lab,
                                     showlegend=False, visible=vis, line=dict(color=c, width=1.5)), 4, 1)
            owner += [k, k, k, k]
    titles = [f"Tsurf = {ts:.2f} K: {len(pts)} sweep points, d {max(q[1] for q in pts):.1f} to {min(q[1] for q in pts):.1f} km" for ts, pts in sweeps]
    steps = [dict(method="update", label=f"{ts:.2f}", args=[{"visible": [o == k for o in owner]}, {"title": titles[k]}])
             for k, (ts, _) in enumerate(sweeps)]
    if sia_T is not None:
        # on the slider position whose Tsurf is the SIA's (268.15 K: the base sweep). The reference surface of the temperate fit: the point of that sweep
        # whose patch length d is nearest the SIA's own temperate length
        kb = min(range(len(sweeps)), key=lambda j: abs(sweeps[j][0] - sia_T))
        if abs(sweeps[kb][0] - sia_T) > 0.01:
            print(f"no sweep at Tsurf {sia_T:g} K for the SIA steady state")
        else:
            ref, sh = None, None
            try:
                z = np.load(SIA_FILE)
                fl = z["h"] * 920.0 / 1003.27 < -z["bed"]
                i = int(np.argmax(fl)) if fl.any() else len(z["x"]) - 1
                wm = z["Tb"][:i + 1] >= -1e-9
                sh = 1.0 - float(z["x"][int(np.argmax(wm))] / z["x"][i]) if wm.any() and not wm[0] else None
            except Exception:                                        # noqa: BLE001
                pass
            print(f"SIA steady state: slider position Tsurf {sweeps[kb][0]:.2f} K ({len(sweeps[kb][1])} points), grounding line {_XGL.get('v')}, temperate fraction {sh}")
            if sh is not None and _XGL.get("v"):
                ref = min(sweeps[kb][1], key=lambda q: abs(q[1] - sh * _XGL["v"]))[2]
            txt = add_sia(fig, go, owner, kb, _XGL.get("v"), ref, vis=(kb == k0))
            if txt:
                print(txt)
    fig.update_xaxes(title_text="x (km)", row=4, col=1)
    # y axes fixed to the extremes over all sweeps (a little padding), so the slider does not rescale them
    for row, k in ((1, 2), (2, 3), (3, 4), (4, 6)):
        v = np.concatenate([np.asarray(q[k][1], float) for _, pts in sweeps for q in pts if q[k] is not None] or [np.zeros(1)])
        v = v[np.isfinite(v)]
        pad = 0.03 * (v.max() - v.min() or 1.0)
        fig.update_yaxes(range=[float(v.min() - pad), float(v.max() + pad)], row=row, col=1)
    # the slider at the top, above the first panel (below the title)
    fig.update_layout(title=dict(text=titles[k0], y=0.995, yanchor="top"), height=1700, legend=dict(title="patch length d"),
                      hovermode="x unified", margin=dict(t=210),
                      sliders=[dict(active=k0, steps=steps, currentvalue=dict(prefix="Tsurf (K) = "), x=0.0, len=1.0,
                                    y=1.035, yanchor="bottom", pad=dict(t=0, b=0))])
    if mapf:
        write_with_map(fig, mapf, marks, [ts for ts, _ in sweeps], k0, out)
    else:
        fig.write_html(out, include_plotlyjs="cdn")
    print(f"{out}: {len(sweeps)} sweeps, Tsurf " + ", ".join(f"{ts:.2f}" for ts, _ in sweeps))


if __name__ == "__main__":
    main()
