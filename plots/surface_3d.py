#!/usr/bin/env python3
"""The ice surface of a 3D strip as a shaded grey 3D model (plotly, one HTML page; never opens a browser).

    python3 plots/surface_3d.py STATE.npz|FRAMES.npz OUT.html [--vexag 20] [--res 0.5] [--frame -1] [--tile 1]
        [--ambient 0.35] [--light-elev 0.4] [--hillshade Z] [--sun-alt 25] [--vel-max V] [--lin-max V] [--vel-cmap turbo|rignot]   (stronger shading: --ambient 0.1 --light-elev 0.15)

STATE.npz: a full state (e.g. <work>/<mesh>_start.npz); FRAMES.npz: a pack of plots/job_frames.py (--frame: which
frame, default the last). The surface Zs is interpolated linearly onto a regular grid of --res km (0.5) and drawn as one
uniform grey surface lit from the north-west (the shading alone shows the relief), z exaggerated --vexag times (20)
against x and y.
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
    if len(a) != 2:
        raise SystemExit(__doc__)
    src, out = a
    import plot_state_3d as P3
    if not P3.is_frames(src):
        from strip_maps import state_pack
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
    zr = np.nanmax(Z) - np.nanmin(Z)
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
