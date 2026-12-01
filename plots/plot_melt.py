#!/usr/bin/env python3
"""The basal melt rate along x of flowline steady states (plotly), one line per state on one page: the fully temperate
steady state and the bed sweep's points (work/<case>/sweep_*/points/state_*.npz). The melt rate as the sweep computes
it (ess/spectrum.py melt_rate, ElmerStreams getmeltrate): m = -Temperature Loads / (boundary weight x rho_i x L), m/yr
of ice, positive melting, negative refreezing; on the temperate bed only (cold nodes: no line). The nodes across the
flowline (one element wide) are averaged per x. The grounding line of each state as a dotted line of its colour; a marker (on y = 0) where the melt
integrated upstream from the grounding line, Q(x) = int_x^x_gl m dx', first returns to zero (all zeros printed).

    python3 plots/plot_melt.py STATE.npz [STATE2.npz ...] [--x XMIN XMAX (km)] [--ymax M/YR] [--shelf]
                               [--params case/parameters_fine2x.lua] [--out FILE.html]

--shelf: the floating base too (default: the grounded bed only, the shelf's melt is the sea's temperature condition).
States without Temperature Loads (e.g. a Newton state saved without the heat diagnostics) are skipped with a message.
Default page: the first state's name + _melt.html.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ess.case import eval_lua_parameters  # noqa: E402
from ess.masks import _get, _on, _xy_key  # noqa: E402
from ess.spectrum import _bed, melt_rate  # noqa: E402
from ess.statefile import find_name, load_state  # noqa: E402


def opt(args, name, n=1, conv=float, default=None):
    if name not in args:
        return args, default
    k = args.index(name)
    v = [conv(a) for a in args[k + 1:k + 1 + n]]
    return args[:k] + args[k + 1 + n:], (v[0] if n == 1 else v)


def zero_flux(ux, mm, xgl):
    """Q(x) = integral of the melt from x to the grounding line (trapezoids on the columns, the grounded temperate
    bed only: from the grounding line upstream to the first column without a value, the patch head). Returns the x
    (km) where Q crosses zero, from the grounding line upstream (linear between columns); [] if none."""
    if xgl is None:
        return []
    i = int(np.searchsorted(ux, xgl + 1e-6)) - 1          # the grounding-line column
    xs, Q, q = [ux[i]], [0.0], 0.0
    for j in range(i - 1, -1, -1):
        if not (np.isfinite(mm[j]) and np.isfinite(mm[j + 1])):
            break
        q += 0.5 * (mm[j] + mm[j + 1]) * (ux[j + 1] - ux[j]) * 1e3
        xs.append(ux[j])
        Q.append(q)
    out = []
    for k in range(1, len(Q) - 1):
        a, b = Q[k], Q[k + 1]
        if a == 0.0 or a * b < 0:
            out.append(float(xs[k]) + (xs[k + 1] - xs[k]) * (a / (a - b) if a != b else 0.0))
    return out


DEFAULT_PARAMS = os.path.join(os.path.dirname(HERE), "case", "parameters_fine2x.lua")


def melt_profile(path, params=None, shelf=False):
    """The melt rate along x of one state, as main() computes it: (x km of each bed column, melt m/yr averaged over
    the column's nodes (NaN: cold bed / no value), x_gl km or None). None if the state has no Temperature Loads /
    boundary weights. Used by plots/remesh_profiles.py for its melt panels."""
    P = eval_lua_parameters(params or DEFAULT_PARAMS)
    s = load_state(path)
    g, xpos, grounded = _bed(s.frozen, s.diag)
    m = melt_rate(s.diag, g, P["rhoi"], P["Lw"])
    if m is None:
        return None
    ct = s.frozen[find_name(s.frozen, "ColdTempMask")]
    ctv = dict(zip(ct[0].tolist(), ct[1]))
    temp = np.array([ctv.get(k, -1.0) > 0 for k in g.tolist()])
    keep = temp & (grounded | shelf) & np.isfinite(m)
    ux, inv = np.unique(np.round(xpos / 1e3, 4), return_inverse=True)
    num = np.bincount(inv[keep], weights=m[keep], minlength=len(ux))
    cnt = np.bincount(inv[keep], minlength=len(ux))
    mm = np.where(cnt > 0, num / np.maximum(cnt, 1), np.nan)
    xgl = float(xpos[grounded].max()) / 1e3 if grounded.any() else None
    return ux, mm, xgl


def _one_sided(T0, d, Tn, order):
    """derivative at the boundary from the nodes at signed distances d[0], d[1] (along z) with values Tn[0], Tn[1]; T0 at the boundary.
    order 1: (T1 - T0) / d1; order 2 (needs two nodes): the quadratic through the three points (nonuniform spacing)"""
    if order >= 2 and len(d) >= 2:
        d1, d2 = d[0], d[1]
        return (-(1.0 / d1 + 1.0 / d2) * T0 + d2 / (d1 * (d2 - d1)) * Tn[0] - d1 / (d2 * (d2 - d1)) * Tn[1])
    return (Tn[0] - T0) / d[0]


def melt_energy_profile(path, params=None, shelf=False, order=2, cold=False, maxfactor=1.0e6):
    """The melt rate from the energy balance at the bed instead of the heat solver's reaction loads:
        rho_i L m = q_rock + C |u_b|^2 - q_ice                       (per unit bed area)
    q_ice = -k_ice dT/dn, the conduction upward into the ice, from the temperature nodes of the bed node's column ABOVE it; q_rock
    likewise from the nodes BELOW (rock conductivity), or the prescribed geothermal flux gthf if the column has no rock node.
    Derivative: one-sided, order 2 = the quadratic through the bed node and the next two nodes of the column (nonuniform spacing),
    order 1 = the first node only. Normal derivative at a sloping bed (slope s = dZb/dx, T_b' = dT_bed/dx, T continuous across the bed):
    dT/dn = sqrt(1 + s^2) T_z - s T_b' / sqrt(1 + s^2). Friction heating C |u_b|^2 = tau_b . u_b of the linear Weertman law at the melting
    point; on a cold bed C(T) = fcoeff exp((T0 - T)/dT) capped at maxfactor (elmer/ess_utils.lua TDepSliding). Returns (x km, m in m/yr
    (NaN: cold bed / no value), {"friction", "rock", "ice": the three fluxes in MPa m/yr, upward positive; "temperate": the fraction of each
    column's nodes that are temperate}, x_gl km) or None without velocities. cold=True: the fluxes (and m, which should be ~0 there)
    on the cold grounded bed too."""
    P = eval_lua_parameters(params or DEFAULT_PARAMS)
    s = load_state(path)
    if _get(s.diag, "velocity 1") is None:
        return None
    g, xpos, grounded = _bed(s.frozen, s.diag)
    blk = next(b for b in s.layout.blocks if b.name.lower() == "temperature")
    gT = np.asarray(blk.gids)
    T = np.asarray(s.layout.split(np.asarray(s.x))[blk.name], float)
    kx, ky, _ = _xy_key(s.diag, gT)
    zc = s.diag[find_name(s.diag, "coordinate 3")]
    zT, zb, Tb = _on(*zc, gT), _on(*zc, g), _on(gT, T, g)
    bx, by, _ = _xy_key(s.diag, g)
    u2 = np.zeros(len(g))
    for nm in ("velocity 1", "velocity 2", "velocity 3"):
        r = _get(s.diag, nm)
        if r is not None:
            u2 += _on(*r, g) ** 2
    ct = s.frozen[find_name(s.frozen, "ColdTempMask")]
    ctv = dict(zip(ct[0].tolist(), ct[1]))
    temp = np.array([ctv.get(k, -1.0) > 0 for k in g.tolist()])
    keep = (temp | cold) & (grounded | shelf)
    # the bed slope and the bed temperature's x-gradient, along the columns (x ascending; the same for every y node of a column)
    ux, inv = np.unique(np.round(xpos / 1e3, 4), return_inverse=True)

    def col_mean(v):
        ok = np.isfinite(v)
        num = np.bincount(inv[ok], weights=v[ok], minlength=len(ux))
        cnt = np.bincount(inv[ok], minlength=len(ux))
        return np.where(cnt > 0, num / np.maximum(cnt, 1), np.nan)
    xm = col_mean(xpos)
    zbm, Tbm = col_mean(zb), col_mean(Tb)
    okc = np.isfinite(xm) & np.isfinite(zbm) & np.isfinite(Tbm)
    slope_c = np.zeros(len(ux))                                # (a state with fewer than 3 columns: a flat bed)
    dTb_c = np.zeros(len(ux))
    if okc.sum() > 2:
        slope_c[okc] = np.gradient(zbm[okc], xm[okc])
        dTb_c[okc] = np.gradient(Tbm[okc], xm[okc])
    sl, dTb = slope_c[inv], dTb_c[inv]
    col = {}
    for i, key in enumerate(zip(kx.tolist(), ky.tolist())):
        col.setdefault(key, []).append(i)
    ki, kr, qg, C, eps = P["heatconductivity"], P["heatconductivityrock"], P["gthf"], P["fcoeff"], 0.01
    mrho = np.full(len(g), np.nan)
    qf, qr, qi = (np.full(len(g), np.nan) for _ in range(3))
    for j in np.flatnonzero(keep & np.isfinite(zb) & np.isfinite(u2) & np.isfinite(sl)):
        idx = np.array(col.get((bx[j], by[j]), []), int)
        if not idx.size:
            continue
        z = zT[idx]
        up = idx[z > zb[j] + eps]
        dn = idx[z < zb[j] - eps]
        if not up.size:
            continue
        up = up[np.argsort(zT[up])][:2]                                  # the two nodes nearest above
        dz_up = _one_sided(Tb[j], zT[up] - zb[j], T[up], order)
        w = np.sqrt(1.0 + sl[j] ** 2)
        tb_ = dTb[j] if np.isfinite(dTb[j]) else 0.0
        qi[j] = -ki * (w * dz_up - sl[j] * tb_ / w)
        if dn.size:
            dn = dn[np.argsort(-zT[dn])][:2]                             # the two nodes nearest below
            dz_dn = _one_sided(Tb[j], zT[dn] - zb[j], T[dn], order)
            qr[j] = -kr * (w * dz_dn - sl[j] * tb_ / w)
        else:
            qr[j] = qg
        Cj = C * np.exp(min(-min(Tb[j] - P["T0"], 0.0) / P["dT"], np.log(maxfactor) if maxfactor > 0 else np.inf))
        qf[j] = Cj * u2[j]
        mrho[j] = qr[j] + qf[j] - qi[j]
    m = col_mean(mrho) / (P["rhoi"] * P["Lw"])
    xgl = float(xpos[grounded].max()) / 1e3 if grounded.any() else None
    return ux, m, {"friction": col_mean(qf), "rock": col_mean(qr), "ice": col_mean(qi),
                                  "temperate": col_mean(np.where(grounded | shelf, temp.astype(float), np.nan))}, xgl


MW_PER_MPA_M_YR = 1e6 / (365.25 * 86400.0) * 1e3          # 1 MPa m/yr = 31.69 mW/m^2


def friction_heat_profile(path, params=None, maxfactor=1.0e6):
    """The frictional heating at the grounded bed, C(T) |u_b|^2 = tau_b . u_b of the Weertman law as the model applies it
    (elmer/ess_utils.lua TDepSliding): C(T) = fcoeff exp((T0 - T) / dT) for a bed below T0 (dT = delta Tscale), capped at
    fcoeff x maxfactor (the configs' ess_slide_maxfactor, 1e6), C = fcoeff at T0. In mW/m^2 (cold and temperate bed alike).
    Returns (x km, heating averaged over the nodes of each column, x_gl km or None); None without velocities."""
    P = eval_lua_parameters(params or DEFAULT_PARAMS)
    s = load_state(path)
    if _get(s.diag, "velocity 1") is None:
        return None
    g, xpos, grounded = _bed(s.frozen, s.diag)
    blk = next(b for b in s.layout.blocks if b.name.lower() == "temperature")
    Tb = _on(np.asarray(blk.gids), np.asarray(s.layout.split(np.asarray(s.x))[blk.name], float), g)
    u2 = np.zeros(len(g))
    for nm in ("velocity 1", "velocity 2", "velocity 3"):
        r = _get(s.diag, nm)
        if r is not None:
            u2 += _on(*r, g) ** 2
    e = np.minimum(-np.minimum(Tb - P["T0"], 0.0) / P["dT"], np.log(maxfactor) if maxfactor > 0 else np.inf)
    q = np.where(grounded, P["fcoeff"] * np.exp(e) * u2 * MW_PER_MPA_M_YR, np.nan)
    ux, inv = np.unique(np.round(xpos / 1e3, 4), return_inverse=True)
    ok = np.isfinite(q)
    num = np.bincount(inv[ok], weights=q[ok], minlength=len(ux))
    cnt = np.bincount(inv[ok], minlength=len(ux))
    xgl = float(xpos[grounded].max()) / 1e3 if grounded.any() else None
    return ux, np.where(cnt > 0, num / np.maximum(cnt, 1), np.nan), xgl


def main():
    args = sys.argv[1:]
    args, xwin = opt(args, "--x", n=2)
    args, ymax = opt(args, "--ymax")
    args, params = opt(args, "--params", conv=str,
                       default=os.path.join(os.path.dirname(HERE), "case", "parameters_fine2x.lua"))
    args, out = opt(args, "--out", conv=str)
    shelf = "--shelf" in args
    args = [a for a in args if a != "--shelf"]
    if not args:
        raise SystemExit(__doc__)
    import plotly.graph_objects as go
    from plotly.colors import sample_colorscale
    P = eval_lua_parameters(params)
    rows = []
    sys.path.insert(0, HERE)
    from state_pick import prefer_fine
    for path in prefer_fine(args):          # one state per sweep length d: the finest mesh's
        s = load_state(path)
        d = float(s.meta["sweep_d"]) if "sweep_d" in s.meta else None
        g, xpos, grounded = _bed(s.frozen, s.diag)
        m = melt_rate(s.diag, g, P["rhoi"], P["Lw"])
        if m is None:
            print(f"{path}: no Temperature Loads / boundary weights in the state: skipped")
            continue
        ct = s.frozen[find_name(s.frozen, "ColdTempMask")]
        ctv = dict(zip(ct[0].tolist(), ct[1]))
        temp = np.array([ctv.get(k, -1.0) > 0 for k in g.tolist()])
        keep = temp & (grounded | shelf)
        xk = np.round(xpos / 1e3, 4)
        ux = np.unique(xk)
        mm = np.full(len(ux), np.nan)
        for i, xc in enumerate(ux):
            sel = (xk == xc) & keep
            if sel.any():
                mm[i] = np.nanmean(m[sel])
        xgl = float(xpos[grounded].max()) / 1e3 if grounded.any() else None
        lab = (f"d = {d / 1e3:.1f} km" + (f", it {int(s.meta['newton_it'])}" if "newton_it" in s.meta else "")
               if d is not None else os.path.basename(path))
        gm = grounded & temp
        print(f"{lab}: grounded temperate bed {int(gm.sum())} nodes, melt {np.nanmin(m[gm]):.4g} .. {np.nanmax(m[gm]):.4g} "
              f"m/yr, total {np.nansum(mm[ux <= (xgl or np.inf)][:-1] * np.diff(ux[ux <= (xgl or np.inf)]) * 1e3):.4g} "
              f"m^2/yr (grounded, per unit width); grounding line {xgl} km")
        x0s = zero_flux(ux, mm, xgl)
        print(f"   integrated from the grounding line upstream, zero at x = "
              + (", ".join(f"{v:.2f}" for v in x0s) + " km" if x0s else "nowhere on the patch"))
        rows.append((d, lab, ux, mm, xgl, path, x0s))
    if not rows:
        raise SystemExit("no state with a melt rate")
    rows.sort(key=lambda r: (r[0] is not None, -(r[0] or 0)))      # the plain states first, then d from long to short
    cols = sample_colorscale("Plasma", [0.05 + 0.85 * k / max(len(rows) - 1, 1) for k in range(len(rows))])
    fig = go.Figure()
    for (d, lab, ux, mm, xgl, _, x0s), c in zip(rows, cols):
        sel = np.ones(len(ux), bool) if not xwin else (ux >= xwin[0]) & (ux <= xwin[1])
        fig.add_trace(go.Scatter(x=ux[sel], y=mm[sel], mode="lines", name=lab, legendgroup=lab, line=dict(color=c, width=1.6),
                                 connectgaps=False, hovertemplate=f"{lab}<br>x %{{x:.2f}} km<br>melt %{{y:.4g}} m/yr<extra></extra>"))
        if xgl is not None:
            fig.add_trace(go.Scatter(x=[xgl, xgl], y=[0, 1], yaxis="y2", mode="lines", legendgroup=lab, showlegend=False,
                                     line=dict(color=c, width=1, dash="dot"), hoverinfo="skip"))
        if x0s:                                  # the first zero of the melt integrated upstream from the grounding line
            fig.add_trace(go.Scatter(x=[x0s[0]], y=[0.0], mode="markers", legendgroup=lab, showlegend=False,
                                     marker=dict(color=c, size=9, line=dict(color="black", width=1)),
                                     hovertemplate=f"{lab}<br>integrated melt from the grounding line = 0<br>"
                                                   f"x {x0s[0]:.2f} km<extra></extra>"))
    fig.add_hline(y=0, line=dict(color="grey", width=0.8))
    fig.update_layout(title="basal melt rate on the temperate bed (m/yr of ice; negative: refreezing); dotted: grounding lines",
                      template="plotly_white", xaxis=dict(title="x (km)", range=xwin),
                      yaxis=dict(title="melt rate (m/yr)", range=[-ymax, ymax] if ymax else None),
                      yaxis2=dict(overlaying="y", range=[0, 1], visible=False),
                      legend=dict(title="state (click to hide, double-click to isolate)"), hovermode="closest")
    out = out or os.path.splitext(args[0])[0] + "_melt.html"
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"-> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
