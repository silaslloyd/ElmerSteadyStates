#!/usr/bin/env python3
"""The ice flux through the grounding line of a 3D state (e.g. a run's latest checkpoint, periodic_test/
checkpoint_state.py), two ways, along the grounding line in rows of --dy km across y:

  true    q = (U - V dx_g/dy), U, V = the depth integrals of the velocity components (trapezoid over the column's
          ice nodes, Zb .. Zs): the flux through the grounding line per unit y (m^2/yr). A grounding line x_g(y) with
          normal n ~ (1, -dx_g/dy): q_n ds = (U - V dx_g/dy) dy, so the sum over the rows of q dy is the whole flux.
  approx  q_a = (u_s - v_s dx_g/dy) H_f, the surface velocity times the flotation thickness from the SURFACE
          elevation (Archimedes, sea level 0): H_f = Zs / (1 - rho_i / rho_w).

The grounding-line column of a row: the most downstream column whose base node is grounded (GroundedMask >= -0.5, the
model's grounded test); dx_g/dy from those positions (centred differences, periodic across y). Also printed: the same at
the first floating column seaward (H_f from Zs is exact there if the shelf floats freely).

    python3 plots/gl_flux_column.py PARAMS_LUA STATE.npz [--dy KM] [--html OUT.html]

Totals in km^3/yr over the rows; per-row values in m^2/yr. The difference q_a - q_t = u_s,n H_f - U_n H (U_n = q_t / H, the
depth-mean normal velocity) split exactly and symmetrically: (u_s,n - U_n)(H + H_f)/2 from using the surface velocity,
(H_f - H)(u_s,n + U_n)/2 from using the flotation thickness.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from cross_section_3d import rec_of  # noqa: E402
from ess.case import eval_lua_parameters  # noqa: E402
from ess.statefile import load_state  # noqa: E402


def main():
    a = sys.argv[1:]

    def opt(name, conv=float, default=None):
        if name in a:
            i = a.index(name)
            v = conv(a[i + 1])
            del a[i:i + 2]
            return v
        return default
    dy = opt("--dy", default=0.25) * 1e3
    html = opt("--html", str)
    if len(a) != 2:
        raise SystemExit(__doc__)
    P = eval_lua_parameters(a[0])
    r = float(P["rhoi"]) / float(P["rhow"])
    s = load_state(a[1])
    t = float(s.meta.get("time", np.nan))
    gX, X = rec_of(s, "coordinate 1")
    _, Y = rec_of(s, "coordinate 2")
    _, Z = rec_of(s, "coordinate 3")
    o = np.argsort(gX)
    gs = gX[o]

    def on_nodes(name):
        g, v = rec_of(s, name)
        out = np.full(len(gX), np.nan)
        out[o[np.searchsorted(gs, np.asarray(g))]] = v
        return out
    U = [on_nodes(f"velocity {c}") for c in (1, 2, 3)]
    M = on_nodes("GroundedMask")
    ice = np.isfinite(U[0])
    # the columns of ice nodes (an extruded mesh: the nodes sharing x, y to 1 m)
    idx = np.flatnonzero(ice)
    key = np.round(X[idx]).astype(np.int64) * 10 ** 8 + np.round(Y[idx]).astype(np.int64)
    oo = np.lexsort((Z[idx], key))
    idx, key = idx[oo], key[oo]
    st = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    en = np.r_[st[1:], len(idx)]
    nc = len(st)
    # depth integrals by the trapezoid rule, all columns at once (np.trapezoid / trapz differ between numpy versions):
    # each pair of successive nodes in a column contributes (u_i + u_i+1)/2 (z_i+1 - z_i)
    zz = Z[idx]
    same = np.r_[key[1:] == key[:-1], False]             # node k and k+1 in one column
    dz = np.where(same, np.r_[np.diff(zz), 0.0], 0.0)

    def colint(f):
        ff = f[idx]
        seg = 0.5 * (ff + np.r_[ff[1:], 0.0]) * dz
        return np.add.reduceat(seg, st)
    Ui, Vi = colint(U[0]), colint(U[1])
    first, last = idx[st], idx[en - 1]
    cx, cy, zb, zs = X[first], Y[first], Z[first], Z[last]
    us, vs, mb = U[0][last], U[1][last], M[first]
    gr = mb >= -0.5
    ye = np.arange(cy.min(), cy.max() + dy, dy)
    iy = np.clip(np.searchsorted(ye, cy) - 1, 0, len(ye) - 2)
    rows = []
    for k in range(len(ye) - 1):
        sr = iy == k
        g = np.flatnonzero(sr & gr)
        if not len(g):
            continue
        i = g[np.argmax(cx[g])]
        f = np.flatnonzero(sr & ~gr & (cx > cx[i]))
        j = f[np.argmin(cx[f])] if len(f) else -1
        rows.append((0.5 * (ye[k] + ye[k + 1]), i, j))
    yr = np.array([q[0] for q in rows])
    I = np.array([q[1] for q in rows])
    J = np.array([q[2] for q in rows])
    xg = cx[I]
    W = ye[-1] - ye[0]
    # dx_g/dy, centred, periodic across the strip
    dxg = (np.roll(xg, -1) - np.roll(xg, 1)) / ((np.roll(yr, -1) - np.roll(yr, 1)) % W)
    Hf = lambda k_: zs[k_] / (1 - r)

    def fluxes(K):
        ok = K >= 0
        Kk = np.where(ok, K, 0)
        qt = np.where(ok, Ui[Kk] - Vi[Kk] * dxg, np.nan)
        qa = np.where(ok, (us[Kk] - vs[Kk] * dxg) * Hf(Kk), np.nan)
        H = np.where(ok, zs[Kk] - zb[Kk], np.nan)
        return qt, qa, H, np.where(ok, Hf(Kk), np.nan)
    print(f"{os.path.basename(a[1])}: t = {t:g} yr; rho_i/rho_w {r:.5f}; {len(rows)} rows of {dy / 1e3:g} km across "
          f"{W / 1e3:.1f} km; grounding line x {xg.mean() / 1e3:.2f} km (min {xg.min() / 1e3:.2f}, max {xg.max() / 1e3:.2f})")
    res = {}
    for lab, K in (("last grounded column", I), ("first floating column", J)):
        qt, qa, H, Hfz = fluxes(K)
        res[lab] = (qt, qa, H, Hfz)
        ok = np.isfinite(qt)
        Qt, Qa = np.sum(qt[ok]) * dy / 1e9, np.sum(qa[ok]) * dy / 1e9
        print(f"  {lab}: total flux true {Qt:.5g} km^3/yr, u_s H_f(Zs) {Qa:.5g} km^3/yr (ratio {Qa / Qt:.4f}); per unit "
              f"width mean {np.mean(qt[ok]):.4g} / {np.mean(qa[ok]):.4g} m^2/yr; H {np.nanmean(H):.1f} m, "
              f"H_f(Zs) {np.nanmean(Hfz):.1f} m (H/H_f {np.nanmean(H / Hfz):.4f})")
        # the difference split (exactly, symmetric in the two factors): q_a - q_t = u_s,n H_f - U_n H with the depth mean
        # U_n = q_t / H: velocity part (u_s,n - U_n)(H + H_f)/2, thickness part (H_f - H)(u_s,n + U_n)/2
        Kk = np.where(K >= 0, K, 0)
        usn = np.where(K >= 0, us[Kk] - vs[Kk] * dxg, np.nan)
        Un = qt / H
        dv = (usn - Un) * (H + Hfz) / 2
        dh = (Hfz - H) * (usn + Un) / 2
        res[lab] += (dv, dh)
        okk = np.isfinite(qt)
        Qt_ = np.sum(qt[okk]) * dy / 1e9
        Dv, Dh = np.sum(dv[okk]) * dy / 1e9, np.sum(dh[okk]) * dy / 1e9
        print(f"      split of the difference: surface velocity for the depth mean {Dv:+.4g} km^3/yr ({100 * Dv / Qt_:+.2f} %), "
              f"flotation thickness for the true thickness {Dh:+.4g} km^3/yr ({100 * Dh / Qt_:+.2f} %); "
              f"u_s/U mean {np.nanmean(usn / Un):.4f}, H_f/H mean {np.nanmean(Hfz / H):.4f}")
    if html:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        qt, qa, _, _, dv, dh = res["last grounded column"]
        ok = np.isfinite(qt)
        Qt, Qa = np.sum(qt[ok]) * dy / 1e9, np.sum(qa[ok]) * dy / 1e9
        err = 100 * (qa - qt) / qt
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                            subplot_titles=("flux through the grounding line per unit y (m²/yr)",
                                            "error of u_s·n × H_f(Zs) against the true flux (%)",
                                            "grounding-line x (km)"))
        fig.add_trace(go.Scatter(x=yr / 1e3, y=qt, name="true: ∫u dz · n", line=dict(color="#d62728")), row=1, col=1)
        fig.add_trace(go.Scatter(x=yr / 1e3, y=qa, name="u_s · n × H_f(Zs)", line=dict(color="#1f77b4", dash="dash")),
                      row=1, col=1)
        fig.add_trace(go.Scatter(x=yr / 1e3, y=err, name="error (total)", line=dict(color="black")), row=2, col=1)
        fig.add_trace(go.Scatter(x=yr / 1e3, y=100 * dv / qt, name="of which u_s for the depth mean",
                                 line=dict(color="#2ca02c")), row=2, col=1)
        fig.add_trace(go.Scatter(x=yr / 1e3, y=100 * dh / qt, name="of which H_f(Zs) for H",
                                 line=dict(color="#9467bd")), row=2, col=1)
        Dv, Dh = np.sum(dv[ok]) * dy / 1e9, np.sum(dh[ok]) * dy / 1e9
        fig.add_hline(y=0, line=dict(color="grey", dash="dot"), row=2, col=1)
        fig.add_annotation(xref="x2 domain", yref="y2 domain", x=0.01, y=0.97, showarrow=False, align="left",
                           bgcolor="rgba(255,255,255,0.85)", font=dict(size=13),
                           text=(f"integrated along the grounding line: true {Qt:.5g} km³/yr, u_s H_f {Qa:.5g} km³/yr<br>"
                                 f"difference {Qa - Qt:+.4g} km³/yr ({100 * (Qa - Qt) / Qt:+.2f} % of the true flux)<br>"
                                 f"  surface velocity for the depth mean: {Dv:+.4g} km³/yr ({100 * Dv / Qt:+.2f} %)<br>"
                                 f"  flotation thickness H_f(Zs) for H: {Dh:+.4g} km³/yr ({100 * Dh / Qt:+.2f} %)"))
        fig.add_trace(go.Scatter(x=yr / 1e3, y=xg / 1e3, name="x_g", line=dict(color="black"), showlegend=False), row=3, col=1)
        fig.update_xaxes(title_text="y (km)", row=3, col=1)
        fig.update_layout(height=900, template="simple_white",
                          title=f"{os.path.basename(a[1])}: t = {t:g} yr, flux through the grounding line "
                                f"(the last grounded column of each {dy / 1e3:g} km row)")
        fig.write_html(html, include_plotlyjs="cdn")
        print(f"wrote {html}")


if __name__ == "__main__":
    main()
