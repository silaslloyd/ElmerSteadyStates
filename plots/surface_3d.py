#!/usr/bin/env python3
"""The ice surface of a 3D strip as a shaded grey 3D model (plotly, one HTML page; never opens a browser).

    python3 plots/surface_3d.py STATE.npz|FRAMES.npz OUT.html [--vexag 20] [--res 0.5] [--frame -1] [--tile 1]
        [--ambient 0.35] [--light-elev 0.4] [--hillshade Z] [--sun-alt 25] [--vel-max V] [--lin-max V] [--vel-cmap turbo|rignot] [--no-block] [--tb-min C]   (stronger shading: --ambient 0.1 --light-elev 0.15)

STATE.npz: a full state (e.g. <work>/<mesh>_start.npz); FRAMES.npz: a pack of plots/job_frames.py (--frame: which
frame, default the last). The surface Zs is interpolated linearly onto a regular grid of --res km (0.5) and drawn as one
uniform grey surface lit from the north-west (the shading alone shows the relief), z exaggerated --vexag times (20)
against x and y.
The sides of the strip coloured by speed (from the full 3D state when the input is a state; from a frames pack linear in
height between the basal and the surface speed) and the ice base coloured by basal temperature, each with a colour
bar (--no-block: off; --tb-min: the base's colour scale bottom, C).
The surface speed (from the state's velocity) as a semi-transparent colour overlay, switched on and off with a
button (log scale up to --vel-max, default the largest speed).
--hillshade Z: the grey is a hillshade baked into the surface (z exaggerated Z times in it, sun from the NW at
--sun-alt degrees): much stronger relief than the 3D lighting alone. --tile N: the periodic strip drawn N times side by side in y.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def opt(a, name, conv=float, default=None):
    if name not in a:
        return default
    i = a.index(name)
    v = conv(a[i + 1])
    del a[i:i + 2]
    return v


def hillshade(Z, dx, zf, alt_deg, az_deg=315.0):
    """a hillshade (0 dark .. 1 lit) of the grid Z (m) with spacing dx (m), z exaggerated zf times, sun at azimuth
    az_deg (clockwise from +y) and altitude alt_deg"""
    Zf = np.where(np.isfinite(Z), Z, np.nanmean(Z)) * zf
    gy, gx = np.gradient(Zf, dx)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    alt, az = np.radians(alt_deg), np.radians(az_deg)
    h = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    h = np.clip(h, 0, 1)
    h[~np.isfinite(Z)] = np.nan
    return h


_NODES = {}


def _state_nodes(state_path):
    """the ice nodes' coordinates (x, y, z in m) and horizontal speed of a full state (read once)"""
    if state_path not in _NODES:
        from ess.statefile import find_name, load_state
        s = load_state(state_path)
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
        g = np.asarray(allf[find_name(allf, "Velocity 1")][0])
        xyz = [on(f"coordinate {k}", g) for k in (1, 2, 3)]
        sp = np.sqrt(sum(on(f"Velocity {k}", g) ** 2 for k in (1, 2)))
        _NODES[state_path] = (xyz, sp)
    return _NODES[state_path]


def wall_from_state(state_path, axis, value, lo, hi, nl=24):
    """speed on one side of the strip from the full 3D state: the columns of the extruded mesh on the plane
    coordinate[axis] = value (m), their ice nodes (at or above the ice base), each column's speed profile sampled at nl
    levels of zeta = (z - base) / (surface - base); returns along (km), Zwall, Swall (nl x ncolumns) or None"""
    xyz, sp = _state_nodes(state_path)
    # the plane: the node coordinate nearest the asked value (the strip's sides and ends are exact planes)
    value = xyz[axis][np.nanargmin(np.abs(xyz[axis] - value))]
    sel = np.abs(xyz[axis] - value) < 1.0
    if sel.sum() < 4:
        return None
    other = xyz[1 - axis][sel]
    zz, ss = xyz[2][sel], sp[sel]
    key = np.round(other, 1)
    cols = np.unique(key)
    cols = cols[(cols >= lo - 1) & (cols <= hi + 1)]
    zeta = np.linspace(0, 1, nl)
    Zw = np.full((nl, len(cols)), np.nan)
    Sw = np.full((nl, len(cols)), np.nan)
    for k, c in enumerate(cols):
        m = key == c
        o = np.argsort(zz[m])
        zc, sc = zz[m][o], ss[m][o]
        ok = np.isfinite(sc)
        if ok.sum() < 2:
            continue
        zc, sc = zc[ok], sc[ok]                     # the velocity exists on ice nodes only (not in the rock)
        Zw[:, k] = zc[0] + (zc[-1] - zc[0]) * zeta          # the state's own heights (not used for drawing: its
        Sw[:, k] = np.interp(Zw[:, k], zc, sc)              # z may differ from the plotted surface); the speed vs zeta
    return cols / 1e3, Zw, Sw


def add_block(fig, X, Y, Z, ZB, TB, S, SB, state_path, cmap, vtop, t_cap, vmin=None, vmax=None):
    """the four sides of the strip, filling each side from the ice base to the surface: plain grey, and coloured by
    speed only while the speed overlay is on (its log / linear buttons; the overlay's colour bar stands for them too).
    The speed on a side: from the full 3D state when the input is a state (each column's profile against
    zeta = (z - base) / (surface - base), drawn between the grid's base and surface at that edge), else linear in zeta
    between the basal and the surface speed. The ice base coloured by basal temperature (C, with its colour bar)."""
    import plotly.graph_objects as go
    from rema_3d import colour_lut
    cs = colour_lut(cmap)[1]
    grey = [[0, "rgb(175,175,175)"], [1, "rgb(175,175,175)"]]
    nl = 24
    zeta = np.linspace(0, 1, nl)[:, None]
    exact, sides = 0, []
    ok2 = np.isfinite(Z) & np.isfinite(ZB)
    for axis, i in ((0, 0), (0, -1), (1, 0), (1, -1)):
        # the outermost grid point with data in each column (sides) or row (ends): the strip's periodic sides are
        # jagged, so the first / last grid row has gaps; the side follows the edge of the data instead
        M = ok2 if axis == 0 else ok2.T
        n = M.shape[0]
        first = np.where(M.any(axis=0), np.argmax(M, axis=0) if i == 0 else n - 1 - np.argmax(M[::-1], axis=0), -1)
        cols = np.where(first >= 0)[0]
        r = first[cols]
        pick = (lambda A: A[r, cols]) if axis == 0 else (lambda A: A.T[r, cols])
        zs, zb = pick(Z), pick(ZB)
        ss = pick(S) if S is not None else None
        sb = pick(SB) if SB is not None else None
        if axis == 0:
            along, across = pick(X), pick(Y)
        else:
            along, across = pick(Y), pick(X)
        fixed = float(np.median(across))
        Zw = zb[None, :] + (zs - zb)[None, :] * zeta          # the whole side, base to surface
        Sw = None
        w = wall_from_state(state_path, 1 - axis, fixed * 1e3, along.min() * 1e3, along.max() * 1e3, nl) \
            if state_path else None
        if w is not None:                                     # the state's profiles against zeta, onto this edge
            al, _, Sp = w
            Sw = np.array([np.interp(along, al, Sp[k], left=np.nan, right=np.nan) for k in range(nl)])
            exact += 1
        elif ss is not None and sb is not None:
            Sw = sb[None, :] + (ss - sb)[None, :] * zeta
        A = np.broadcast_to(along[None, :], Zw.shape)
        F = np.broadcast_to(across[None, :], Zw.shape)
        xw, yw = (A, F) if axis == 0 else (F, A)
        fig.add_trace(go.Surface(x=xw, y=yw, z=Zw, surfacecolor=np.zeros_like(Zw), colorscale=grey, cmin=0, cmax=1,
                                 showscale=False, name="side", lighting=dict(ambient=0.75, diffuse=0.4),
                                 customdata=Sw if Sw is not None else np.zeros_like(Zw),
                                 hovertemplate="z %{z:.0f} m<br>speed %{customdata:.1f} m/yr<extra></extra>"))
        sides.append((len(fig.data) - 1, Sw))
    if TB is not None:
        T = TB - 273.15
        lo = t_cap if t_cap is not None else float(np.floor(np.nanmin(T)))
        fig.add_trace(go.Surface(x=X, y=Y, z=ZB, surfacecolor=np.clip(T, lo, 0), colorscale="RdYlBu_r", cmin=lo, cmax=0,
                                 name="base", colorbar=dict(title="basal T (C)", x=-0.02, xanchor="right", len=0.5),
                                 lighting=dict(ambient=0.9, diffuse=0.2), customdata=T,
                                 hovertemplate="x %{x:.1f} km<br>y %{y:.1f} km<br>Zb %{z:.0f} m<br>T %{customdata:.2f} C"
                                               "<extra></extra>"))
    # the speed buttons also recolour the sides: grey with "shading only", the overlay's log / linear colours otherwise
    menus = fig.layout.updatemenus
    if menus and all(Sw is not None for _, Sw in sides) and vmin and vmax:
        lmax = vtop
        def norm(Sw, mode):
            Sf = np.where(np.isfinite(Sw), Sw, 0.0)
            if mode == "log":
                return (np.log10(np.clip(Sf, vmin, vmax)) - np.log10(vmin)) / (np.log10(vmax) - np.log10(vmin))
            return np.clip(Sf / lmax, 0, 1)
        buttons = []
        idx = [k for k, _ in sides]
        for b in menus[0].buttons:
            args0, tr = dict(b.args[0]), list(b.args[1])
            n0 = len(tr)
            for key in list(args0):
                args0[key] = list(args0[key]) + [None] * len(idx)
            lab = b.label
            mode = "log" if "log" in lab else ("linear" if "linear" in lab else None)
            args0["surfacecolor"] = [None] * n0 + [np.zeros_like(Sw) if mode is None else norm(Sw, mode)
                                                   for _, Sw in sides]
            args0["colorscale"] = [None] * n0 + [grey if mode is None else cs] * len(idx)
            buttons.append(dict(label=lab, method="restyle", args=[args0, tr + idx]))
        fig.update_layout(updatemenus=[dict(menus[0].to_plotly_json(), buttons=buttons)])
    print(f"  sides: {exact} of 4 speed profiles from the full 3D state" + ("" if exact == 4 else
          " (the rest linear in height between the basal and the surface speed)") + "; grey unless the speed is on")

def main():
    a = sys.argv[1:]
    vexag = opt(a, "--vexag", default=20.0)
    res = opt(a, "--res", default=0.5)
    frame = opt(a, "--frame", conv=int, default=-1)
    tile = opt(a, "--tile", conv=int, default=1)
    vmax = opt(a, "--vel-max", default=None)
    lin_max = opt(a, "--lin-max", default=None)   # the linear colour scale's top (m/yr; default the log scale's top)
    cmap = opt(a, "--vel-cmap", conv=str, default="turbo")   # turbo | rignot (the MEaSUREs Antarctic map's colours)    # the speed overlay's top (m/yr; default the largest speed)
    amb = opt(a, "--ambient", default=0.35)     # lower: stronger shading (0.35 soft, 0.1 strong)
    hs = opt(a, "--hillshade", default=None)    # --hillshade Z: grey = a hillshade of the surface (z exaggerated Z x in it), baked in
    hs_alt = opt(a, "--sun-alt", default=25.0)  # the hillshade's sun altitude (degrees; lower: stronger relief)
    elev = opt(a, "--light-elev", default=0.4)  # the light's height against its horizontal distance (lower: grazing)
    no_block = "--no-block" in a                # --no-block: the surface only (no sides, no base)
    a = [v for v in a if v != "--no-block"]
    t_cap = opt(a, "--tb-min", default=None)    # the base's colour scale bottom (C; default the coldest basal T)
    if len(a) != 2:
        raise SystemExit(__doc__)
    src, out = a
    import plot_state_3d as P3
    state_path = None
    if not P3.is_frames(src):
        from strip_maps import state_pack
        state_path = src
        src = state_pack(src)
    d = np.load(src, allow_pickle=True)
    t = float(d["frame_times"][frame])
    x, y = d["top_x"] / 1e3, d["top_y"] / 1e3
    z = np.asarray(d["top_z"][frame], float)
    from scipy.interpolate import LinearNDInterpolator
    W = y.max() - y.min()
    gx = np.arange(x.min(), x.max() + 1e-9, res)
    gy = np.arange(y.min(), y.max() + 1e-9, res)
    X, Y = np.meshgrid(gx, gy)
    Z = LinearNDInterpolator(np.c_[x, y], z)(X, Y)
    S = None
    if "top_vx" in d and "top_vy" in d:                # the surface speed, for the toggled overlay
        sp = np.hypot(np.asarray(d["top_vx"][frame], float), np.asarray(d["top_vy"][frame], float))
        S = LinearNDInterpolator(np.c_[x, y], sp)(X, Y)
    else:
        print("  no surface velocity in this file: no speed overlay")
    # the ice base (Zb) and the basal temperature on the same grid, for the base and the sides
    bx, by = d["base_x"] / 1e3, d["base_y"] / 1e3
    ZB = LinearNDInterpolator(np.c_[bx, by], np.asarray(d["base_z"][frame], float))(X, Y)
    TB = LinearNDInterpolator(np.c_[bx, by], np.asarray(d["base_T"][frame], float))(X, Y) if "base_T" in d else None
    SB = None
    if "base_vx" in d:
        SB = LinearNDInterpolator(np.c_[bx, by], np.hypot(np.asarray(d["base_vx"][frame], float),
                                                          np.asarray(d["base_vy"][frame], float)))(X, Y)
    if tile > 1:
        Y = np.vstack([Y + k * W for k in range(tile)])
        X = np.vstack([X] * tile)
        Z = np.vstack([Z] * tile)
        if S is not None:
            S = np.vstack([S] * tile)
    import plotly.graph_objects as go
    if hs:
        C = hillshade(Z, res*1e3, hs, hs_alt)
        C = np.clip(C / np.sin(np.radians(hs_alt)), 0, 1.6)   # flat ground = 1: light grey, not the raw (dark) value
        CS = [[0, "rgb(70,70,70)"], [1 / 1.6, "rgb(215,215,215)"], [1, "rgb(255,255,255)"]]
    else:
        C = np.zeros_like(Z)
        CS = [[0, "rgb(200,200,200)"], [1, "rgb(200,200,200)"]]
    zr = np.nanmax(Z) - min(np.nanmin(Z), np.nanmin(ZB) if tile == 1 else np.nanmin(Z))
    xr, yr = X.max() - X.min(), Y.max() - Y.min()
    fig = go.Figure(go.Surface(
        x=X, y=Y, z=Z, surfacecolor=C, colorscale=CS, cmin=0, cmax=(1.6 if hs else 1),
        showscale=False, hovertemplate="x %{x:.1f} km<br>y %{y:.1f} km<br>Zs %{z:.0f} m<extra></extra>",
        lighting=(dict(ambient=0.8, diffuse=0.3, specular=0.0, roughness=1.0, fresnel=0.0) if hs else
                  dict(ambient=amb, diffuse=1.0, specular=0.1, roughness=0.7, fresnel=0.05)),
        lightposition=dict(x=-1e5, y=1e5, z=elev * 1.414e5)))
    post = None
    if S is not None:
        from rema_3d import add_speed_overlay
        top = vmax or float(np.nanmax(S))
        post = add_speed_overlay(fig, X, Y, Z, S, C, hs, max(0.1, top / 1000), top, lin_max, cmap)
        print(f"  speed overlay: surface speed {np.nanmin(S):.2f} .. {np.nanmax(S):.1f} m/yr (toggle button)")
    if tile == 1 and not no_block:
        top_ = (vmax or float(np.nanmax(S))) if S is not None else None
        add_block(fig, X, Y, Z, ZB, TB, S, SB, state_path, cmap, lin_max or top_ or 100.0, t_cap,
                  vmin=max(0.1, top_ / 1000) if top_ else None, vmax=top_)
    fig.update_layout(
        title=f"ice surface, t {t:.6g} yr ({vexag:g}x vertical)",
        scene=dict(xaxis_title="x (km)", yaxis_title="y (km)", zaxis_title="Zs (m)",
                   aspectmode="manual", aspectratio=dict(x=1, y=yr / xr, z=vexag * zr / 1e3 / xr),
                   camera=dict(eye=dict(x=-0.6, y=-1.4, z=0.6))),
        height=800, margin=dict(l=0, r=0, t=40, b=0))
    fig.write_html(out, include_plotlyjs="cdn", auto_open=False, post_script=post)
    print(f"{out}: t {t:.6g} yr, grid {len(gx)} x {len(gy)} at {res:g} km, Zs {np.nanmin(Z):.0f} .. {np.nanmax(Z):.0f} m, "
          f"{vexag:g}x vertical")


if __name__ == "__main__":
    main()
