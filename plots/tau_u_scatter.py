#!/usr/bin/env python3
"""Basal shear stress against basal speed at N randomly sampled grounded bed nodes of one output of a 3D run: does the
coupled model trace out a multi-valued (N-shaped) sliding relation, as the triple-valued laws of Sayag & Tziperman (2009)
or Kyrke-Smith et al. (2014) do?

    python3 plots/tau_u_scatter.py FRAMES_seg*.npz --t YEARS [--n 20000] [--x XMIN XMAX] [--config CONFIG.toml]
                                    [--seed 0] [--by-node] [--3d] [--out FILE.html]

Sampling: uniform in bed area (the node nearest each of uniformly random positions: Voronoi-area weights; accurate while
--n is well below the number of coarse-mesh nodes); --by-node: nodes picked uniformly (follows the mesh density).
--color T|x|y: the point colour (default T_b - T_m).
--3d [--z x|y|taud|ratio|H|T]: a 3D scatter instead: |u_b|, tau_b (log) and the third quantity (default x: the bed
  itself as the parameter, so the (u, tau) cloud opens into the curved sheet it is).
  taud (default): the driving stress rho_i g H |grad s| (surface gradient of a linear interpolant on the surface nodes,
  H = surface - base of the same column); ratio: tau_b / tau_d (1 = the bed carries the local driving stress; grey
  plane). T is the sliding law itself (the points lie in a plane: tau_b is computed from u and T).

FRAMES: packs of plots/job_frames.py / vtu_frames.py (base_x, base_y, base_vx/vy/vz, base_T, base_mask, frame_times);
the frame nearest --t over all the packs is used. Grounded nodes: base_mask >= 0 (0 = the grounding line);
--x: only nodes in that x window (km).

tau_b is not written by Elmer; it is the model's own sliding law at each node (elmer/ess_utils.lua TDepSliding, Weertman
exponent 1): tau_b = fcoeff * min(exp(-(T - 273.15)/dT), maxfactor) * |u_b|, T - 273.15 clipped at 0 (T above melting
slides as at melting); fcoeff and dT from the case's parameters file, maxfactor ([lua] ess_slide_maxfactor) from CONFIG
(default configs/coarse_rect_gl549.toml). Uniform friction is assumed: a config with slide_ybump / slide_ydip /
slide_ymid is refused (those factors are not applied here).

The page: tau_b (kPa) against |u_b| (m/yr), log-log (buttons: linear), each point coloured by T_b - T_m (K); the
median of tau_b in bins of log |u_b| (black); the temperate law tau = fcoeff u (dashed blue: every temperate node lies on
it); lines of constant frictional heating tau u = 10, 30, 100 mW/m^2 (dotted grey: where a subtemperate node whose
friction heat balances a fixed conductive deficit would sit, the falling branch of an N-shaped relation).
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
YR = 365.25 * 24 * 3600.0


def opt(a, name, n=1, conv=float, default=None):
    if name not in a:
        return a, default
    k = a.index(name)
    v = [conv(x) for x in a[k + 1:k + 1 + n]]
    return a[:k] + a[k + 1 + n:], (v[0] if n == 1 else v)


def main():
    a = sys.argv[1:]
    a, t_want = opt(a, "--t")
    a, n = opt(a, "--n", conv=int, default=20000)
    a, xwin = opt(a, "--x", n=2)
    a, cfgf = opt(a, "--config", conv=str, default=os.path.join(ROOT, "configs", "coarse_rect_gl549.toml"))
    a, seed = opt(a, "--seed", conv=int, default=0)
    a, out = opt(a, "--out", conv=str)
    by_node = "--by-node" in a                   # sample mesh nodes uniformly (follows the mesh density)
    a = [v for v in a if v != "--by-node"]
    three = "--3d" in a                          # a 3D scatter: u, tau and a third quantity (--z), coloured by T_b - T_m
    a = [v for v in a if v != "--3d"]
    a, zsel = opt(a, "--z", conv=str, default="x")
    a, csel = opt(a, "--color", conv=str, default="T")   # point colour: T (T_b - T_m), x, y
    files = [f for p in a for f in (sorted(glob.glob(p)) or [p])]
    if not files or t_want is None:
        raise SystemExit(__doc__)
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    with open(cfgf, "rb") as fh:
        cfg = tomllib.load(fh)
    case = cfg.get("case", {})
    for k in ("slide_ybump", "slide_ydip", "slide_ymid", "slide_yside"):
        if float(case.get(k, 0.0) or 0.0) != 0.0:
            raise SystemExit(f"{cfgf}: [case] {k} = {case[k]}: a non-uniform friction factor, not applied here")
    from ess.case import eval_lua_parameters
    pf = os.path.join(ROOT, case.get("parameters") or "case/parameters_fine2x.lua")
    P = eval_lua_parameters(pf)
    fco, dT = float(P["fcoeff"]), float(P["dT"])          # MPa yr / m, K
    cap = float(cfg.get("lua", {}).get("ess_slide_maxfactor", 0.0) or 0.0)
    print(f"sliding: fcoeff {fco:.4g} MPa yr/m ({fco * 1e6:.4g} Pa yr/m), dT {dT:g} K, cap {cap:g} (from {pf}, {cfgf})")

    best = None                                          # (|t - t_want|, file, frame index, t)
    for f in files:
        with np.load(f) as z:
            ts = np.asarray(z["frame_times"], float)
        k = int(np.argmin(np.abs(ts - t_want)))
        if best is None or abs(ts[k] - t_want) < best[0]:
            best = (abs(ts[k] - t_want), f, k, float(ts[k]))
    _, f, k, t = best
    print(f"frame: {os.path.basename(f)} #{k}, t = {t:g} yr (asked {t_want:g})")
    z = np.load(f)
    x, y = z["base_x"] / 1e3, z["base_y"] / 1e3
    g = lambda name: np.asarray(z[name][k], float) if name in z.files else None
    vx, vy, vz, T, mask = g("base_vx"), g("base_vy"), g("base_vz"), g("base_T"), g("base_mask")
    if vx is None or T is None or mask is None:
        raise SystemExit(f"{f}: needs base_vx/vy/vz, base_T and base_mask (keys: {', '.join(z.files)})")
    u = np.sqrt(vx ** 2 + vy ** 2 + (vz if vz is not None else 0.0) ** 2)          # m/yr
    Tr = np.minimum(T - 273.15, 0.0)
    fac = np.exp(-Tr / dT)
    if cap > 0:
        fac = np.minimum(fac, cap)
    tau = fco * fac * u * 1e3                                                        # kPa
    # the driving stress rho_i g H |grad s| at the bed nodes: the surface of the same column (the mesh is extruded: a base
    # node and its surface node share x, y), its gradient from a linear interpolant on the surface nodes
    taud = H = None
    zb, zs_top = g("base_z"), g("top_z")
    if zb is not None and zs_top is not None:
        from matplotlib.tri import LinearTriInterpolator, Triangulation
        tx_, ty_ = z["top_x"], z["top_y"]
        tri = Triangulation(tx_ / 1e3, ty_ / 1e3)
        itp = LinearTriInterpolator(tri, zs_top)
        zs_b = np.asarray(itp(x, y).filled(np.nan), float)
        gx_, gy_ = itp.gradient(x, y)
        grad = np.hypot(np.asarray(gx_.filled(np.nan)), np.asarray(gy_.filled(np.nan))) / 1e3     # m/m (coords in km)
        H = zs_b - zb
        taud = 920.0 * 9.81 * H * grad / 1e3                                # kPa
    sel = (mask >= 0) & np.isfinite(tau) & (u > 0)
    if xwin:
        sel &= (x >= xwin[0]) & (x <= xwin[1])
    idx = np.flatnonzero(sel)
    rng = np.random.default_rng(seed)
    if len(idx) > n:
        if by_node:
            idx = rng.choice(idx, n, replace=False)
        else:                                    # uniform in area: n random positions over the grounded bed, every
            # quantity linearly interpolated there from the mesh (not the nearest nodes: with n near the node count that
            # collapses into every node once, i.e. the mesh density)
            from matplotlib.tri import LinearTriInterpolator, Triangulation
            tri_ = Triangulation(x, y)
            tf_ = tri_.get_trifinder()
            x0_, x1_ = x[idx].min(), x[idx].max()
            y0_, y1_ = y.min(), y.max()
            gm = LinearTriInterpolator(tri_, mask, trifinder=tf_)
            got_x, got_y, tries = [], [], 0
            while sum(len(v) for v in got_x) < n and tries < 50:
                cx = rng.uniform(x0_, x1_, 4 * n); cy = rng.uniform(y0_, y1_, 4 * n)
                mv = np.asarray(gm(cx, cy).filled(np.nan))
                keep = np.isfinite(mv) & (mv >= -1e-6)
                got_x.append(cx[keep]); got_y.append(cy[keep]); tries += 1
            px, py = np.concatenate(got_x)[:n], np.concatenate(got_y)[:n]
            ip = lambda v: np.asarray(LinearTriInterpolator(tri_, v, trifinder=tf_)(px, py).filled(np.nan), float)
            u, T = ip(u), ip(T)
            Tr = np.minimum(T - 273.15, 0.0)
            fac = np.exp(-Tr / dT)
            if cap > 0:
                fac = np.minimum(fac, cap)
            tau = fco * fac * u * 1e3
            taud = ip(taud) if taud is not None else None
            H = ip(H) if H is not None else None
            x, y = px, py
            idx = np.flatnonzero(np.isfinite(tau) & (u > 0))
    print(f"{sel.sum()} grounded bed nodes{' in the x window' if xwin else ''}; {len(idx)} sampled")
    us, ts_, Ts, xs, ys = u[idx], tau[idx], Tr[idx], x[idx], y[idx]
    tds = taud[idx] if taud is not None else None
    Hs = H[idx] if H is not None else None
    if csel == "x":
        cdict = dict(color=xs, colorscale="Viridis", colorbar=dict(title="x (km)"))
    elif csel == "y":
        cdict = dict(color=ys, colorscale="Twilight", colorbar=dict(title="y (km)"))
    elif csel == "T":
        # the colour range from the data: its 1st percentile (the coldest outliers saturate) up to its warmest value
        tlo_ = float(np.percentile(Ts, 1)) if Ts.size else -2.0
        thi_ = float(Ts.max()) if Ts.size else 0.0
        if thi_ - tlo_ < 1e-6:
            tlo_ = thi_ - 1e-3
        print(f"colour: T_b - T_m {tlo_:.3f} .. {thi_:.3f} K (data min {float(Ts.min()):.3f})")
        cdict = dict(color=Ts, colorscale="RdBu_r", reversescale=False, cmin=tlo_, cmax=thi_, colorbar=dict(title="T_b - T_m (K)"))
    else:
        raise SystemExit("--color T | x | y")
    q = ts_ * 1e3 * us / YR * 1e3                                                     # frictional heat, mW/m^2
    temp = Ts >= -1e-3
    print(f"temperate {temp.sum()} ({100 * temp.mean():.0f}%), u {np.percentile(us, 5):.3g} .. {np.percentile(us, 95):.3g} m/yr "
          f"(5-95%), tau_b {np.percentile(ts_, 5):.3g} .. {np.percentile(ts_, 95):.3g} kPa")

    # the median tau in bins of log u, and where it falls with u (the falling branch of an N-shaped relation)
    lu = np.log10(np.maximum(us, 1e-6))
    edges = np.linspace(lu.min(), lu.max(), 31)
    bc, med = [], []
    for i in range(30):
        m_ = (lu >= edges[i]) & (lu < edges[i + 1] if i < 29 else lu <= edges[i + 1])
        if m_.sum() >= 10:
            bc.append(10 ** (0.5 * (edges[i] + edges[i + 1])))
            med.append(float(np.median(ts_[m_])))
    bc, med = np.array(bc), np.array(med)
    if len(med) > 2:
        d = np.diff(np.log(np.maximum(med, 1e-9)))
        fall = np.flatnonzero(d < -0.05)
        if fall.size:
            print(f"median tau_b falls with u between u = {bc[fall[0]]:.3g} and {bc[fall[-1] + 1]:.3g} m/yr "
                  f"(from {med[fall[0]]:.3g} to {med[fall[-1] + 1]:.3g} kPa): a velocity-weakening (falling) branch")
        else:
            print("median tau_b does not fall with u anywhere: no falling branch (single-valued)")

    import plotly.graph_objects as go
    if three:
        zopt = {"taud": (tds, "driving stress tau_d = rho g H |grad s| (kPa)", "log"),
                "ratio": (None if tds is None else ts_ / np.where(tds > 0, tds, np.nan), "tau_b / tau_d", "log"),
                "H": (Hs, "ice thickness H (m)", "linear"),
                "x": (xs, "x (km)", "linear"), "y": (ys, "y (km)", "linear"),
                "T": (Ts, "T_b - T_m (K)", "linear")}
        if zsel not in zopt or zopt[zsel][0] is None:
            raise SystemExit(f"--z {zsel}: one of {', '.join(k for k, v in zopt.items() if v[0] is not None)}")
        zv, ztitle, ztype = zopt[zsel]
        ok3 = np.isfinite(zv) & ((zv > 0) if ztype == "log" else True)
        if zsel in ("taud", "ratio"):
            print(f"{zsel}: median {np.nanmedian(zv):.3g}, 5-95% {np.nanpercentile(zv, 5):.3g} .. {np.nanpercentile(zv, 95):.3g}"
                  f"; {(~ok3).sum()} nodes without a value left out")
        fig = go.Figure()
        fig.add_trace(go.Scatter3d(x=us[ok3], y=ts_[ok3], z=zv[ok3], mode="markers", name=f"bed nodes ({ok3.sum()})",
                                   marker=dict(size=2, opacity=0.8, **{k_: (v_[ok3] if k_ == "color" else v_)
                                                                                  for k_, v_ in cdict.items()}),
                                   hovertext=[f"x {a_:.1f} km, y {b_:.1f} km<br>u {c_:.3g} m/yr, tau {d_:.3g} kPa<br>"
                                              f"T_b - T_m {e_:.3f} K, {zsel} {f_:.3g}"
                                              for a_, b_, c_, d_, e_, f_ in zip(xs[ok3], ys[ok3], us[ok3], ts_[ok3], Ts[ok3], zv[ok3])],
                                   hoverinfo="text"))
        if zsel == "ratio":
            ug = np.logspace(np.log10(max(us.min(), 1e-4)), np.log10(us.max() * 1.5), 2)
            fig.add_trace(go.Mesh3d(x=[ug[0], ug[1], ug[1], ug[0]], y=[ts_.min(), ts_.min(), ts_.max(), ts_.max()],
                                    z=[1, 1, 1, 1], i=[0, 0], j=[1, 2], k=[2, 3], opacity=0.15, color="grey",
                                    name="tau_b = tau_d", showlegend=True))
        fig.update_layout(title=f"tau_b, |u_b| and {zsel} at {ok3.sum()} grounded bed nodes, t = {t:g} yr ({os.path.basename(f)})",
                          template="plotly_white", height=850, legend=dict(orientation="h", x=0, y=-0.05),
                          scene=dict(xaxis=dict(type="log", title="|u_b| (m/yr)"),
                                     yaxis=dict(type="log", title="tau_b (kPa)"),
                                     zaxis=dict(type=ztype, title=ztitle),
                                     camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9))))
        out = out or os.path.join(os.path.dirname(f), f"tau_u_{zsel}_c{csel}_t{int(round(t))}.html")
        fig.write_html(out, include_plotlyjs="cdn")
        print(f"-> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
        return
    fig = go.Figure()
    # many points: WebGL for every trace (all in the same WebGL layer, so the lines stay on top of the points)
    SC = go.Scattergl if len(idx) > 30000 else go.Scatter
    fig.add_trace(SC(x=us, y=ts_, mode="markers", name=f"bed nodes ({len(idx)})",
                               marker=dict(size=4 if len(idx) <= 30000 else 2, opacity=0.7 if len(idx) <= 30000 else 0.5, **cdict),
                               hovertext=[f"x {a_:.1f} km, y {b_:.1f} km<br>u {c_:.3g} m/yr, tau {d_:.3g} kPa<br>"
                                          f"T_b - T_m {e_:.3f} K, friction heat {h_:.3g} mW/m2"
                                          for a_, b_, c_, d_, e_, h_ in zip(xs, ys, us, ts_, Ts, q)],
                               hoverinfo="text"))
    if len(med):
        fig.add_trace(SC(x=bc, y=med, mode="lines+markers", name="median tau_b in bins of log u",
                                 line=dict(color="black", width=3), marker=dict(size=6)))
    ug = np.logspace(np.log10(max(us.min(), 1e-4)), np.log10(us.max() * 1.5), 200)
    fig.add_trace(SC(x=ug, y=fco * ug * 1e3, mode="lines", name=f"temperate law tau = fcoeff u (lower bound)",
                             line=dict(color="#1f78b4", width=2, dash="dash")))
    if cap > 0:                                    # the cold cap: every bed point lies between the two lines
        fig.add_trace(SC(x=ug, y=fco * cap * ug * 1e3, mode="lines",
                         name=f"cold cap tau = {cap:g} fcoeff u (upper bound; T_b <= T_m - {dT * np.log(cap):.2f} K)",
                         line=dict(color="#b2182b", width=2, dash="dash")))
    for qq in (10, 30, 100):
        fig.add_trace(SC(x=ug, y=qq * 1e-3 * YR / ug / 1e3, mode="lines", name=f"tau u = {qq} mW/m2",
                                 line=dict(color="grey", width=1, dash="dot")))
    lo, hi = max(np.percentile(ts_, 0.5) / 3, 1e-3), np.percentile(ts_, 99.5) * 3
    fig.update_xaxes(type="log", title="basal speed |u_b| (m/yr)")
    fig.update_yaxes(type="log", title="basal shear stress tau_b (kPa)", range=[np.log10(lo), np.log10(hi)])
    fig.update_layout(title=f"tau_b against |u_b| at {len(idx)} grounded bed nodes, t = {t:g} yr ({os.path.basename(f)})",
                      template="plotly_white", height=800, legend=dict(orientation="h", x=0, y=-0.15),
                      updatemenus=[dict(type="buttons", direction="right", x=1.0, xanchor="right", y=1.08,
                                        buttons=[dict(label="log-log", method="relayout",
                                                      args=[{"xaxis.type": "log", "yaxis.type": "log",
                                                             "yaxis.range": [np.log10(lo), np.log10(hi)]}]),
                                                 dict(label="linear", method="relayout",
                                                      args=[{"xaxis.type": "linear", "yaxis.type": "linear",
                                                             "yaxis.autorange": True}])])])
    out = out or os.path.join(os.path.dirname(f), f"tau_u_t{int(round(t))}.html")
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"-> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
