#!/usr/bin/env python3
"""The basal heat budget across a 3D strip: can a stagnant (switched-off) stream region warm back to melting?

    python3 plots/basal_heat_budget.py --work W --job J [--frames "W/w130_seg*.npz"] [--x X0 X1] [--dy KM]
        [--span YR] [--out OUT.html]
    python3 plots/basal_heat_budget.py --state STATE.npz --params RUNDIR/parameters.lua ...   (a state instead)

--job J: the newest run directory of job J in W/runs with a checkpoint is turned into W/budget_state.npz (as
jobs/restart_wide.sh does; the job may still be running: its last finished checkpoint). From that state, per column
of the extruded mesh (grounded base nodes only), in W/m^2, positive = upward:
  q_rock   heat conducted up from the bedrock into the bed: -k_rock dT/dz between the base node and the node below
  q_ice    heat conducted up from the bed into the ice:     -k_ice  dT/dz between the base node and the node above
  fric     friction heat: TDepSliding(fcoeff, Tb, dT) |u_b|^2 (the run's Weertman coefficient; printed from run.sif)
  net      q_rock + fric - q_ice: > 0 warms the bed (or melts it, where temperate); < 0 cools it
  G        the geothermal flux the bedrock bottom gets (gthf), for comparison with q_rock
  H_need   k_ice (Tm - Ts) / G: the thickness at which conduction alone would carry G from a melting bed to the
           surface (no vertical advection: with the downward advection of accumulation the ice must be thicker still)
The gradients are one-sided over the first element above and below the bed (first order).
Everything averaged over x0..x1 (--x, default 380 480 km) on a 250 m grid (each cell its nearest column: area
weights), in y bins of --dy km (2).

--frames (default W/w130_seg*.npz, the packed outputs of plots/pages_3d.sh): the basal temperature, thickness and
basal speed in the same x window against time and y (heatmaps), and their trends over the last --span yr (5000):
dTb/dt (K/kyr) and dH/dt (m/kyr) per y bin. A region that is cooling (dTb/dt < 0) and not thickening towards H_need
has no way back to melting.
Writes --out (default W/w130_heat_budget.html); never opens a browser.
"""
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ess.case import eval_lua_parameters  # noqa: E402
from ess.statefile import find_name, load_state  # noqa: E402


def opt(a, name, n=1, conv=str, default=None):
    if name not in a:
        return default
    i = a.index(name)
    v = [conv(s) for s in a[i + 1:i + 1 + n]]
    del a[i:i + 1 + n]
    return v if n > 1 else v[0]


def state_from_job(w, j):
    import contextlib
    from ess.checkpoint import checkpoint_state
    runs = sorted(glob.glob(f"{w}/runs/*_job{j}_*/"), key=lambda r: os.path.basename(r.rstrip("/")), reverse=True)
    if not runs:
        raise SystemExit(f"no run directories of job {j} in {w}")
    for r in runs:
        r = r.rstrip("/")
        m = None
        for ln in open(os.path.join(r, "run.sif")):
            if "mesh db" in ln.lower():
                m = re.findall(r'"([^"]*)"', ln)[-1]
        s = f"{w}/{m}_start.npz"
        if not (m and os.path.isfile(s)):
            raise SystemExit(f"{r}: mesh {m} / start state {s} not found")
        with contextlib.redirect_stdout(sys.stderr):
            ck = checkpoint_state(r, s, f"{w}/budget_state.npz")
        if ck is not None:
            print(f"state: checkpoint of {r} (mesh {m}) at model time {ck[1]:.6g} yr -> {w}/budget_state.npz")
            return ck[0], r
        print(f"  no checkpoint in {r}: the run before it")
    raise SystemExit("no checkpoint in any run of the job")


def records(s):
    allf = dict(s.diag)
    allf.update(s.frozen)
    blocks = s.layout.split(s.x)
    for b in s.layout.blocks:
        allf[b.name] = (b.gids, blocks[b.name])
    return allf


def on(allf, name, g, required=True):
    """the record `name` at the gids g (nan where it has no value)"""
    try:
        rg, rv = allf[find_name(allf, name)]
    except KeyError:
        if required:
            raise
        return None
    rg = np.asarray(rg)
    o = np.argsort(rg)
    rg, rv = rg[o], np.asarray(rv, float)[o]
    j = np.clip(np.searchsorted(rg, g), 0, len(rg) - 1)
    return np.where(rg[j] == g, rv[j], np.nan)


def friction_check(rundir):
    """the run's Weertman coefficient expression (must be TDepSliding(fcoeff, T, dT, x) * ess_grounded(mask))"""
    if not rundir or not os.path.isfile(os.path.join(rundir, "run.sif")):
        print("friction: no run.sif to check the Weertman coefficient against")
        return
    txt = open(os.path.join(rundir, "run.sif")).read()
    for m in re.finditer(r"Weertman Friction Coefficient\s*=\s*([^\n]*)\n\s*(Real[^\n]*)", txt):
        expr = m.group(2).strip()
        print(f"friction: run.sif Weertman Friction Coefficient = {m.group(1).strip()} / {expr}")
        body = re.sub(r"\s", "", expr)
        if not re.fullmatch(r'Reallua"TDepSliding\(fcoeff,tx\[0\],dT,tx\[1\]\)\*ess_grounded\(tx\[2\]\)"', body, re.I):
            print("friction: WARNING the expression has more than TDepSliding(fcoeff,..)*ess_grounded(..): the "
                  "friction column below leaves that out")
    if re.search(r"Water Sliding C", txt):
        print("friction: WARNING water sliding is on in run.sif: the friction column below leaves its factor out")


def column_budget(s, P):
    yr, MPa = P["yearinsec"], P["MPainPa"]
    ki = P["heatconductivity"] * MPa / yr                  # W m^-1 K^-1
    kr = P["heatconductivityrock"] * MPa / yr
    G = P["gthf"] * MPa / yr                              # W m^-2
    Tm = P["T0"]
    allf = records(s)
    g, T = allf[find_name(allf, "Temperature")]
    g = np.asarray(g)
    T = np.asarray(T, float)
    x, y, z = (on(allf, f"coordinate {k}", g) for k in (1, 2, 3))
    zb = on(allf, "Zb", g)
    key = np.round(x, 2) * 1e9 + np.round(y, 2)
    _, inv = np.unique(key, return_inverse=True)
    nc = inv.max() + 1
    zbc = np.full(nc, np.nan)
    ok = np.isfinite(zb)
    np.fmax.at(zbc, inv[ok], zb[ok])
    order = np.lexsort((z, inv))                          # columns, bottom to top
    rank = np.empty(len(g), int)
    rank[order] = np.arange(len(g))
    d = np.abs(z - zbc[inv])
    d[~np.isfinite(d)] = np.inf
    o2 = np.lexsort((d, inv))
    first = np.r_[True, np.diff(inv[o2]) != 0]
    b = o2[first]                                         # the base node of each column (nearest Zb)
    col = inv[b]
    top = order[np.r_[np.flatnonzero(np.diff(inv[order])), len(g) - 1]]   # the highest node of each column
    tcol = np.empty(nc, int)
    tcol[inv[top]] = top
    t = tcol[col]
    rb = rank[b]
    a = order[np.minimum(rb + 1, len(g) - 1)]
    bl = order[np.maximum(rb - 1, 0)]
    a_ok = (inv[a] == col) & (a != b)
    b_ok = (inv[bl] == col) & (bl != b)
    with np.errstate(invalid="ignore", divide="ignore"):
        q_ice = np.where(a_ok, -ki * (T[a] - T[b]) / (z[a] - z[b]), np.nan)
        q_rock = np.where(b_ok, -kr * (T[b] - T[bl]) / (z[b] - z[bl]), np.nan)
    u = [on(allf, f"velocity {k}", g[b]) for k in (1, 2, 3)]
    sp = np.sqrt(sum(np.nan_to_num(c) ** 2 for c in u))
    cap = float(P.get("ess_slide_maxfactor", 0) or 0)
    if cap <= 0:
        print("friction: WARNING no ess_slide_maxfactor in the parameters: the cold-bed friction is uncapped (the "
              "marine runs cap it at 1e6); pass the run's own parameters.lua (--params)")
    e = -np.minimum(T[b] - 273.15, 0.0) / P["dT"]
    if cap > 0:
        e = np.minimum(e, np.log(cap))
    beta = P["fcoeff"] * np.exp(e)                        # MPa yr m^-1
    fric = beta * sp ** 2 * MPa / yr                      # W m^-2
    gm = on(allf, "GroundedMask", g[b])
    ct = on(allf, "ColdTempMask", g[b], required=False)
    H = z[t] - z[b]
    Ts = T[t]
    out = dict(x=x[b] / 1e3, y=y[b] / 1e3, Tb=T[b], Ts=Ts, H=H, sp=sp, q_ice=q_ice, q_rock=q_rock, fric=fric,
               net=q_rock + fric - q_ice, gm=gm, ct=ct if ct is not None else np.full(len(b), np.nan),
               dz_ice=np.where(a_ok, z[a] - z[b], np.nan), H_need=ki * (Tm - Ts) / G)
    return out, dict(ki=ki, kr=kr, G=G, Tm=Tm, cap=cap), float(s.meta.get("time", np.nan))


def grid_bins(px, py, x0, x1, ye):
    """nearest point to each cell of a 250 m grid in x0..x1 x (ye[0]..ye[-1]), and each cell's y bin"""
    from scipy.spatial import cKDTree
    gx, gy = np.meshgrid(np.arange(x0, x1, 0.25) + 0.125, np.arange(ye[0], ye[-1], 0.25) + 0.125)
    near = cKDTree(np.c_[px, py]).query(np.c_[gx.ravel(), gy.ravel()])[1]
    iy = np.clip(np.searchsorted(ye, gy.ravel()) - 1, 0, len(ye) - 2)
    return near, iy


def bin_mean(v, near, iy, nb, keep=None):
    w = np.isfinite(v[near])
    if keep is not None:
        w &= keep[near]
    n = np.bincount(iy[w], minlength=nb).astype(float)
    s_ = np.bincount(iy[w], weights=v[near][w], minlength=nb)
    with np.errstate(invalid="ignore"):
        return s_ / n


def main():
    a = sys.argv[1:]
    w = opt(a, "--work", default="work/coarse_rect_gl549_w130")
    job = opt(a, "--job")
    state = opt(a, "--state")
    params = opt(a, "--params")
    fr = opt(a, "--frames", default=f"{w}/w130_seg*.npz")
    x0, x1 = opt(a, "--x", n=2, conv=float, default=[380.0, 480.0])
    dy = opt(a, "--dy", conv=float, default=2.0)
    span = opt(a, "--span", conv=float, default=5000.0)
    out = opt(a, "--out", default=f"{w}/w130_heat_budget.html")
    rundir = None
    if state is None:
        if job is None:
            raise SystemExit(__doc__)
        state, rundir = state_from_job(w, job)
    if params is None:
        params = os.path.join(rundir, "parameters.lua") if rundir else os.path.join(w, "case", "parameters.lua")
    P = eval_lua_parameters(params)
    friction_check(rundir)
    s = load_state(state)
    C, K, tnow = column_budget(s, P)
    print(f"state t = {tnow:.6g} yr; k_ice {K['ki']:.3g}, k_rock {K['kr']:.3g} W/m/K; G = {1e3 * K['G']:.3g} mW/m^2; "
          f"sliding cap {K['cap']:g}; first ice element above the bed {np.nanmedian(C['dz_ice']):.1f} m (median)")
    grd = C["gm"] > -0.5
    y0, y1 = np.nanmin(C["y"]), np.nanmax(C["y"])
    ye = np.arange(y0, y1 + 1e-9, dy)
    if ye[-1] < y1 - 1e-6:
        ye = np.r_[ye, y1]
    yc = 0.5 * (ye[1:] + ye[:-1])
    nb = len(yc)
    near, iy = grid_bins(C["x"], C["y"], x0, x1, ye)
    prof = {k: bin_mean(np.asarray(C[k], float), near, iy, nb, grd) for k in
            ("Tb", "Ts", "H", "sp", "q_ice", "q_rock", "fric", "net", "H_need")}
    prof["temp"] = 100 * bin_mean((C["ct"] > 0).astype(float), near, iy, nb, grd)
    prof["grounded"] = 100 * bin_mean(grd.astype(float), near, iy, nb)

    # trends from the frames
    tr = None
    files = sorted(glob.glob(fr))
    if files:
        ts, TB, HH, SP = [], [], [], []
        for f in files:
            d = np.load(f, allow_pickle=True)
            bx, by = d["base_x"] / 1e3, d["base_y"] / 1e3
            tx, ty = d["top_x"] / 1e3, d["top_y"] / 1e3
            nb_, ib_ = grid_bins(bx, by, x0, x1, ye)
            nt_, it_ = grid_bins(tx, ty, x0, x1, ye)
            for n, t in enumerate(d["frame_times"]):
                m = d["base_mask"][n] >= -0.5 if "base_mask" in d else None
                ts.append(float(t))
                TB.append(bin_mean(np.asarray(d["base_T"][n], float), nb_, ib_, nb, m))
                zs = bin_mean(np.asarray(d["top_z"][n], float), nt_, it_, nb)
                HH.append(zs - bin_mean(np.asarray(d["base_z"][n], float), nb_, ib_, nb))
                SP.append(bin_mean(np.hypot(d["base_vx"][n], d["base_vy"][n]).astype(float), nb_, ib_, nb, m))
        o = np.argsort(ts)
        ts = np.array(ts)[o]
        keep = np.r_[True, np.diff(ts) > 1e-6]
        ts, TB, HH, SP = ts[keep], np.array(TB)[o][keep], np.array(HH)[o][keep], np.array(SP)[o][keep]
        sel = ts >= ts[-1] - span
        rate = lambda V: np.array([np.polyfit(ts[sel], V[sel, k], 1)[0] * 1e3 if np.isfinite(V[sel, k]).all()
                                   and sel.sum() > 2 else np.nan for k in range(nb)])
        tr = dict(t=ts, Tb=TB, H=HH, sp=SP, dTb=rate(TB), dH=rate(HH))
        print(f"frames: {len(ts)} outputs, t {ts[0]:.6g} .. {ts[-1]:.6g} yr; trends over the last {span:g} yr "
              f"({sel.sum()} outputs)")
    else:
        print(f"frames: none matching {fr}: no trends")

    print(f"\nbasal heat budget, x {x0:g}..{x1:g} km, grounded bed only (W/m^2 as mW/m^2; + = upward / warming)")
    hd = (f"{'y km':>6} {'speed':>7} {'temp%':>5} {'Tb C':>6} {'H m':>6} {'H_need':>6} {'q_rock':>6} {'q_ice':>6} "
          f"{'fric':>6} {'net':>6}")
    if tr:
        hd += f" {'dTb K/kyr':>9} {'dH m/kyr':>8}"
    print(hd)
    for k in range(nb):
        ln = (f"{yc[k]:6.1f} {prof['sp'][k]:7.2f} {prof['temp'][k]:5.0f} {prof['Tb'][k] - 273.15:6.2f} "
              f"{prof['H'][k]:6.0f} {prof['H_need'][k]:6.0f} {1e3 * prof['q_rock'][k]:6.1f} "
              f"{1e3 * prof['q_ice'][k]:6.1f} {1e3 * prof['fric'][k]:6.1f} {1e3 * prof['net'][k]:6.1f}")
        if tr:
            ln += f" {tr['dTb'][k]:9.3f} {tr['dH'][k]:8.1f}"
        print(ln)
    print(f"(speed m/yr; temp%: temperate share of the bins' grounded bed; H_need = k_ice (Tm - Ts) / G, "
          f"G = {1e3 * K['G']:.2f} mW/m^2)")

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    rows = 5 if tr else 2
    titles = [f"basal heat fluxes across the strip (mean over x {x0:g}..{x1:g} km, state t {tnow:.6g} yr)",
              "thickness H against H_need = k(Tm - Ts)/G (conduction alone reaching melting)"]
    if tr:
        titles += ["basal temperature (C) against time", "thickness H (m) against time", "basal speed (m/yr, log10)"]
    fig = make_subplots(rows=rows, cols=1, subplot_titles=titles, vertical_spacing=0.06,
                        specs=[[{"secondary_y": True}]] + [[{}]] * (rows - 1))
    for k, nm, c in (("q_rock", "q_rock (from the bedrock)", "#8c564b"), ("q_ice", "q_ice (into the ice)", "#1f77b4"),
                     ("fric", "friction", "#d62728"), ("net", "net = q_rock + fric - q_ice", "#000000")):
        fig.add_trace(go.Scatter(x=yc, y=1e3 * prof[k], name=nm, line=dict(color=c)), row=1, col=1)
    fig.add_hline(y=1e3 * K["G"], line_dash="dot", annotation_text=f"G {1e3 * K['G']:.2f}", row=1, col=1)
    fig.add_trace(go.Scatter(x=yc, y=prof["sp"], name="basal speed (m/yr)", line=dict(color="#aaaaaa", dash="dash")),
                  row=1, col=1, secondary_y=True)
    fig.add_trace(go.Scatter(x=yc, y=prof["H"], name="H"), row=2, col=1)
    fig.add_trace(go.Scatter(x=yc, y=prof["H_need"], name="H_need"), row=2, col=1)
    if tr:
        for r, V, cs, nm in ((3, tr["Tb"] - 273.15, "RdBu_r", "Tb C"), (4, tr["H"], "Viridis", "H m"),
                             (5, np.log10(np.maximum(tr["sp"], 1e-3)), "Magma", "log10 u_b")):
            fig.add_trace(go.Heatmap(x=tr["t"], y=yc, z=V.T, colorscale=cs, colorbar=dict(title=nm, len=0.15,
                          y=1 - (r - 0.5) / rows)), row=r, col=1)
            fig.update_xaxes(title_text="model time (yr)", row=r, col=1)
    fig.update_yaxes(title_text="mW/m^2", row=1, col=1)
    fig.update_yaxes(title_text="m/yr", secondary_y=True, row=1, col=1)
    fig.update_yaxes(title_text="m", row=2, col=1)
    for r in range(1, 3):
        fig.update_xaxes(title_text="y (km)", row=r, col=1)
    for r in range(3, rows + 1):
        fig.update_yaxes(title_text="y (km)", row=r, col=1)
    fig.update_layout(height=380 * rows, title="basal heat budget", legend=dict(orientation="h", y=1.03))
    fig.write_html(out, include_plotlyjs="cdn", auto_open=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
