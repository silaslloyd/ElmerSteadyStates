#!/usr/bin/env python3
"""One plotly page for the steady states of ONE sweep (one Tsurf), a slider over the mask (temperate patch) length d.
Four panels: surface profile Zs, bed temperature (ice base), melt rate m, water sheet thickness h. The chosen state in colour, every other
state of the sweep faint grey behind it.

The sheet is re-solved for each state (ess/spectrum.py patch_hydrology_cs, from the grounding line upstream over the patch of length d) with
D0 (default 1e7) and, with --melt-N, the melt-opening term in N: N = (N0 hr + Cm m)/sqrt(h^2 + eps^2), Cm the ice viscosity (MPa yr)
or the value given. The state's own stored sheet (as the sweep wrote it) is drawn dashed.

  python3 plots/mask_slider.py STATE [STATE ...] [--D0 1e7] [--melt-N [CM]] [--dx 250] [--eps 0] [--kh 0.01 [--alpha 1.25] [--beta 1.5]]
         [--melt-fit KM [--fit-skip 0.05] [--dx-fine 1]]  (m = a + b/sqrt(x - x_h) fitted over KM from the head, extrapolated to it, the sheet solved at dx-fine m there) [--config CONFIG] [--out page.html]
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from sweep_profiles import consistency, one  # noqa: E402
from ess.case import eval_lua_parameters  # noqa: E402
from ess.spectrum import _bed, cs_sheet_params, patch_hydrology_cs  # noqa: E402
from ess.statefile import load_state  # noqa: E402


def binned(g_ct, xpos, rec):
    """a node record (gids, values) of patch_hydrology_cs back to one value per x (km), nodes across the flowline averaged"""
    gh, v = rec
    idx = {k: i for i, k in enumerate(g_ct.tolist())}
    xs = np.round(xpos[[idx[k] for k in gh.tolist()]] / 1e3, 3)
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if not ok.any():
        return np.array([]), np.array([])
    ux, inv = np.unique(xs[ok], return_inverse=True)
    return ux, np.bincount(inv, weights=v[ok]) / np.bincount(inv)


def main():
    a = sys.argv[1:]
    out, cfgf, d0, cm = None, os.path.join(ROOT, "configs", "flowline_rect_coarse.toml"), 1e7, None
    if "--out" in a:
        i = a.index("--out"); out = a[i + 1]; del a[i:i + 2]
    if "--config" in a:
        i = a.index("--config"); cfgf = a[i + 1]; del a[i:i + 2]
    dx, eps = 250.0, None
    if "--eps" in a:                             # the regularisation of N (m); 0: none, N = (N0 hr + Cm m) / h
        i = a.index("--eps"); eps = float(a[i + 1]); del a[i:i + 2]
    if "--dx" in a:                              # the sheet's bin width along x (m)
        i = a.index("--dx"); dx = float(a[i + 1]); del a[i:i + 2]
    fitkm, skipkm, dxf = 0.0, 0.05, 1.0
    for o in ("--melt-fit", "--fit-skip", "--dx-fine"):     # the melt fit m = a + b/sqrt(x - x_h) over --melt-fit KM from the head
        if o in a:                                           # (nodes closer than --fit-skip KM left out), solved at --dx-fine M there
            i = a.index(o); v = float(a[i + 1]); del a[i:i + 2]
            if o == "--melt-fit":
                fitkm = v
            elif o == "--fit-skip":
                skipkm = v
            else:
                dxf = v
    kh = None
    if "--kh" in a:                              # the conductivity a function of h: q = -kh h^alpha |Phi'|^(beta-2) Phi' (SI)
        i = a.index("--kh"); kh = float(a[i + 1]); del a[i:i + 2]
    albe = {}
    for o in ("--alpha", "--beta"):
        if o in a:
            i = a.index(o); albe[o[2:]] = float(a[i + 1]); del a[i:i + 2]
    if "--D0" in a:
        i = a.index("--D0"); d0 = float(a[i + 1]); del a[i:i + 2]
    if "--melt-N" in a:
        i = a.index("--melt-N")
        if i + 1 < len(a) and not a[i + 1].startswith("--") and not a[i + 1].endswith(".npz"):
            cm = float(a[i + 1]); del a[i:i + 2]
        else:
            cm = -1.0; del a[i]
    if not a:
        raise SystemExit(__doc__)
    try:
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib
        with open(cfgf, "rb") as fh:
            cfg = tomllib.load(fh)
    except Exception as e:                       # noqa: BLE001
        print(f"config {cfgf} not read ({e}): Marine_Term's sheet parameters")
        cfg = {}
    P = eval_lua_parameters(os.path.join(ROOT, cfg.get("case", {}).get("parameters") or "case/parameters_fine2x.lua"))
    hp = {**cs_sheet_params(cfg), "D0": d0}
    if eps is not None:
        hp["eps"] = eps
    if kh:
        hp.update(kh=kh, **albe)
    if cm is not None:
        hp["Cm"] = float(P["viscosity"]) if cm < 0 else cm
    if fitkm > 0:
        hp.update(melt_fit_km=fitkm, melt_fit_skip_km=skipkm, dx_fine=dxf)
    hp["return_bins"] = True
    print("sheet: " + ", ".join(f"{k} {v:g}" for k, v in hp.items() if k != "return_bins") + f", bins {dx:g} m")

    from state_pick import prefer_fine
    paths = prefer_fine(a)
    pts, tsurf, t0 = [], None, time.time()
    for n, p in enumerate(paths, 1):
        try:
            d, xgl, surf, bedT, hstore, melt0 = one(p)
            s = load_state(p)
            if tsurf is None:
                tsurf = float(s.meta["p"]) if "p" in s.meta else None
                if tsurf is None:
                    with np.load(p) as zz:
                        tsurf = float(zz["p"]) if "p" in zz.files else None
            g_ct, xpos, grounded = _bed(s.frozen, s.diag)
            xg = float(xpos[grounded].max())
            dd = d * 1e3 if d is not None else xg - float(xpos[grounded].min())
            ok, st, row, hyd = patch_hydrology_cs(s.diag, s.layout, s.x, s.frozen, xg, dd, hp, rhoi=P["rhoi"], Lw=P["Lw"],
                                                  rhow=P["rhow"], gravity=P["gravity"], dx_bin=dx)
            fit, fitc = row.get("melt_fit"), None
            if hyd:
                hx, hv = row["bins"]["x"] / 1e3, row["bins"]["h"]       # the solve's own points (1 m near the head with the fit)
                mx, mv = binned(g_ct, xpos, hyd["Melt Rate"])
                if fit:
                    sx = np.r_[np.geomspace(0.1, 10.0, 40), np.linspace(10.0, fit["L"], 200)]
                    fitc = ((xg - dd + sx) / 1e3, fit["a"] + fit["b"] / np.sqrt(sx))
                    print(f"    melt fit m = a + b/sqrt(x - x_h) over {fit['skip']:g}..{fit['L']:g} m ({fit['n']} nodes): "
                          f"a {fit['a']:.4g} m/yr, b {fit['b']:.4g} m^1.5/yr, R^2 {fit['r2']:.4f}; Cm|m| = N0 hr at "
                          + (f"x - x_h = {(hp['Cm'] * fit['b'] / (-hp['N0'] * hp['hr'] - hp['Cm'] * fit['a'])) ** 2:.3g} m"
                             if hp.get("Cm") and fit["b"] < 0 and -hp["N0"] * hp["hr"] - hp["Cm"] * fit["a"] < 0 else "nowhere"),
                          flush=True)
            else:
                hx = hv = np.array([])
                mx, mv = melt0 if melt0 is not None else (np.array([]), np.array([]))
            pts.append(dict(p=p, d=dd / 1e3, xg=xg / 1e3, surf=surf, bedT=bedT, hstore=hstore, h=(hx, hv), m=(mx, mv), mfit=fitc, st=st,
                            cons=consistency(p)))
            el = time.time() - t0
            print(f"  [{n}/{len(paths)}] d = {dd / 1e3:.1f} km: sheet {st}  ({el:.0f} s, ~{el / n * (len(paths) - n):.0f} s left)",
                  flush=True)
        except Exception as e:                   # noqa: BLE001
            print(f"  [{n}/{len(paths)}] skip {p}: {e}", flush=True)
    if not pts:
        raise SystemExit("no readable state")
    pts.sort(key=lambda q: q["d"])

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=("surface Zs (m)", "bed temperature (K, ice base)", "melt rate m (m/yr of ice; < 0 refreezing)",
                                        "water sheet thickness h (m): re-solved (solid), the state's stored sheet (dashed)"))
    grey = dict(color="rgba(150,150,150,0.35)", width=1)
    for q in pts:                               # the whole sweep, faint, always shown
        for r_, (x, y) in ((1, q["surf"]), (2, q["bedT"]), (3, q["m"]), (4, q["h"])):
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=grey, showlegend=False, hoverinfo="skip"), row=r_, col=1)
    nbg = len(fig.data)
    per = []
    for k, q in enumerate(pts):
        lab = f"d = {q['d']:.1f} km, sheet {q['st']}" + ({True: ", consistent", False: ", inconsistent"}.get(q["cons"], ""))
        i0 = len(fig.data)
        vis = k == 0
        c = "#c0392b"
        for r_, (x, y), nm in ((1, q["surf"], "Zs"), (2, q["bedT"], "Tb"), (3, q["m"], "m"), (4, q["h"], "h")):
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=c, width=2.2), visible=vis, showlegend=False,
                                     hovertemplate=f"{lab}<br>x %{{x:.2f}} km<br>{nm} %{{y:.4g}}<extra></extra>"), row=r_, col=1)
        if q.get("mfit") is not None:
            fig.add_trace(go.Scatter(x=q["mfit"][0], y=q["mfit"][1], mode="lines", line=dict(color="black", width=1.4, dash="dash"),
                                     visible=vis, showlegend=False,
                                     hovertemplate=f"{lab}: melt fit<br>x %{{x:.4f}} km<br>m %{{y:.4g}}<extra></extra>"), row=3, col=1)
        if q["hstore"] is not None:
            fig.add_trace(go.Scatter(x=q["hstore"][0], y=q["hstore"][1], mode="lines", line=dict(color="#2166ac", width=1.6, dash="dash"),
                                     visible=vis, showlegend=False,
                                     hovertemplate=f"{lab}: stored sheet<br>x %{{x:.2f}} km<br>h %{{y:.4g}}<extra></extra>"), row=4, col=1)
        per.append((i0, len(fig.data), lab))
    ntot = len(fig.data)
    steps = []
    for i0, i1, lab in per:
        v = [True] * nbg + [False] * (ntot - nbg)
        v[i0:i1] = [True] * (i1 - i0)
        steps.append(dict(method="update", label=f"{float(lab.split()[2]):.1f}", args=[{"visible": v}, {"title.text": title(tsurf, hp, lab)}]))
    fig.add_hline(y=0, line=dict(color="grey", width=0.8), row=3, col=1)
    fig.add_hline(y=273.15, line=dict(color="grey", width=0.8, dash="dot"), row=2, col=1)
    fig.update_xaxes(title_text="x (km)", row=4, col=1)
    fig.update_layout(template="plotly_white", height=1250, hovermode="closest", title=title(tsurf, hp, per[0][2]),
                      sliders=[dict(active=0, steps=steps, currentvalue=dict(prefix="mask length d (km) = "), pad=dict(t=50))])
    out = out or "mask_slider.html"
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"-> {out} ({len(pts)} states, {os.path.getsize(out) / 1e6:.1f} MB)")


def title(tsurf, hp, lab):
    kt = (f"q = -kh h^{hp.get('alpha', 1.25):g} |Phi'|^{hp.get('beta', 1.5) - 2:g} Phi', kh {hp['kh']:g} (SI)" if hp.get("kh")
          else f"D0 {hp['D0']:g}")
    return (f"Tsurf {tsurf:.2f} K: {lab}<br><sup>sheet re-solved: {kt}"
            + (f", N = (N0 hr + Cm m)/{'h' if hp['eps'] <= 0 else 'sqrt(h^2+eps^2)'}, Cm {hp['Cm']:.3g} MPa yr" if hp.get("Cm")
                else f", N = N0 hr/{'h' if hp['eps'] <= 0 else 'sqrt(h^2+eps^2)'}") + "</sup>")


if __name__ == "__main__":
    main()
