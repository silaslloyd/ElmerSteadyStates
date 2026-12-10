#!/usr/bin/env python3
"""Two flat 2D maps of a periodic strip, the surface (top) and the base (bottom), one frame per output on a slider:
plain plotly heatmaps on a regular grid (no 3D), so the page is small.

    python3 plots/strip_maps.py FRAMES_seg001.npz [FRAMES_seg002.npz ..] [--x XMIN XMAX] [--res KM] [--fs-ssa KM]
        [--stream-km KM] [--sheet-km KM] [--true-aspect] [--bedT-min T] [--bedT-max T] [--hw-max H] [--vmax V] [--out FILE.html]

Surface map: the surface speed (the 3D page's colours: 0 .. --vmax, default 100 m/yr). Base map, buttons: basal speed | basal T | water sheet | cold / temperate bed.
Lines, each with on / off buttons: the grounding line (red, both maps), the cold/temperate boundary of the grounded bed
(magenta, both), the full-Stokes | SSA boundary (--fs-ssa KM beyond the grounding line, violet, both; default 10, 0:
none), streamlines of the surface velocity (white, surface map), the sheet's flow lines (orange, base map).
The fields are sampled from the model's triangles onto a --res km grid (default 0.25; the page holds one float32 map
per field and frame: about 2.7 MB per map for the whole 649 x 65 km strip at 0.25 km). Shifted frames
(plots/shift_frames.py) work as any other. Default OUT: the first file's name with _maps.html.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_state_3d as P3  # noqa: E402


def opt(args, name, n=1, conv=float, default=None):
    if name not in args:
        return args, default
    k = args.index(name)
    v = [conv(a) for a in args[k + 1:k + 1 + n]]
    return args[:k] + args[k + 1 + n:], (v[0] if n == 1 else v)


def lines_xy(xs, ys):
    """plotly line lists (None gaps) from lists that may hold None"""
    return [None if v is None else float(v) for v in xs], [None if v is None else float(v) for v in ys]


def main():
    args = sys.argv[1:]
    args, xwin = opt(args, "--x", n=2)
    args, res = opt(args, "--res", default=0.25)
    args, fsssa = opt(args, "--fs-ssa", default=10.0)
    args, skm = opt(args, "--stream-km", default=5.0)
    args, hkm = opt(args, "--sheet-km", default=8.0)
    args, bt0 = opt(args, "--bedT-min")
    args, bt1 = opt(args, "--bedT-max")
    args, hwmax = opt(args, "--hw-max")
    args, out = opt(args, "--out", conv=str)
    args, vmax = opt(args, "--vmax", default=P3.VMAX)
    true_aspect = "--true-aspect" in args
    args = [a for a in args if a != "--true-aspect"]
    if not args:
        raise SystemExit(__doc__)
    import matplotlib.tri as mtri
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    items = []                                     # (time, file, k)
    for f in args:
        for k, t in enumerate(P3._frames(f)["frame_times"]):
            items.append((float(t), f, k))
    items.sort()
    print(f"{len(items)} frames, t {items[0][0]:g} .. {items[-1][0]:g} yr")
    # the grid: the window in x, all frames' y range
    allx = np.concatenate([P3._frames(f)["base_x"] for f in args]).astype(float)
    ally = np.concatenate([P3._frames(f)["base_y"] for f in args]).astype(float)
    x0, x1 = (xwin if xwin else (allx.min() / 1e3, allx.max() / 1e3))
    gx = np.arange(x0, x1 + res / 2, res)
    gy = np.arange(ally.min() / 1e3, ally.max() / 1e3 + res / 2, res)
    GX, GY = np.meshgrid(gx * 1e3, gy * 1e3)
    F0 = P3._frames(args[0])
    W = float(F0["shift_width"]) if "shift_width" in F0 else P3.strip_width(allx, ally)   # shifted: the true width
    print(f"grid {len(gx)} x {len(gy)} at {res:g} km, x {x0:g} .. {x1:g} km; strip width {W / 1e3:.2f} km")
    tri_cache = {}

    def sampler(d):
        key = (len(d["x"]), float(d["x"][0]), float(d["y"][0]), float(d["x"][-1]))
        if key not in tri_cache:
            i, j, k = P3.triangles(d["x"], d["y"])
            tr = mtri.Triangulation(d["x"], d["y"], np.c_[i, j, k])
            tri_cache[key] = tr.get_trifinder(), tr
        finder, tr = tri_cache[key]

        def f(v):
            z = mtri.LinearTriInterpolator(tr, np.asarray(v, float), trifinder=finder)(GX, GY)
            return np.ma.filled(z, np.nan).astype(np.float32)
        return f

    frames = []
    for t, f, k in items:
        top, base, _ = P3.frame_surfaces(f"{f}#{k}")
        st, sb = sampler(top), sampler(base)
        m = {"surface speed": st(np.hypot(top["vx"], top["vy"]))}
        m["basal speed"] = sb(np.hypot(base["vx"], base["vy"]))
        grounded = base["mask"] > -0.5 if "mask" in base else np.ones(len(base["x"]), bool)
        if "T" in base:
            m["basal T"] = sb(base["T"])
        if "hw" in base:
            m["water sheet"] = sb(np.where(grounded, base["hw"], np.nan))
        if "ct" in base and "mask" in base:
            m["cold / temperate bed"] = sb(np.where(base["mask"] < -0.5, 0.0,
                                                    np.where(np.nan_to_num(base["ct"], nan=-1.0) > 0, 1.0, -1.0)))
        L = {}
        if "mask" in base:
            gxl, gyl = P3.contour(base["x"], base["y"], base["mask"], 0.0, [])[:2]
            L["grounding line"] = lines_xy(gxl, gyl)
            if "ct" in base:
                fm = np.where(base["mask"] > -0.5, np.nan_to_num(base["ct"], nan=-1.0), -1.0)
                L["cold/temperate"] = lines_xy(*P3.contour(base["x"], base["y"], fm, 0.0, [])[:2])
            if fsssa > 0:
                dist = P3.gl_distance(base, periodic=True)
                L["FS | SSA"] = lines_xy(*P3.contour(base["x"], base["y"], np.where(base["mask"] < -0.5, dist, 0.0),
                                                     fsssa, [])[:2])
        try:
            sx, sy, _ = P3.streamlines(top, skm, W, periodic=True)
            L["streamlines"] = lines_xy(sx, sy)
        except Exception as e:
            print(f"  no streamlines ({e})")
        if all(n in base for n in ("phi0", "N", "hw", "mask")):
            try:
                fx, fy, _, _ = P3.sheet_flow_lines(base, hkm, 0.0, periodic=True)
                L["sheet flow"] = lines_xy(fx, fy)
            except Exception as e:
                print(f"  no sheet flow lines ({e})")
        frames.append((t, m, L))
        print(f"  t {t:g} yr: {', '.join(m)}; lines: {', '.join(L)}")

    # colour ranges over all frames
    def pool(name, sel=None):
        v = np.concatenate([fr[1][name].ravel() for fr in frames if name in fr[1]])
        return v[np.isfinite(v)]
    smax = vmax                                    # as plot_state_3d.py: SPEED_CS, 0 .. 100 m/yr (--vmax)
    base_fields = [n for n in ("basal speed", "basal T", "water sheet", "cold / temperate bed") if n in frames[-1][1]]
    style = {"surface speed": dict(colorscale=P3.SPEED_CS, zmin=0, zmax=smax, title="surface speed (m/yr)"),
             "basal speed": dict(colorscale=P3.SPEED_CS, zmin=0, zmax=smax, title="basal speed (m/yr)")}
    if "basal T" in base_fields:
        tv = pool("basal T")
        style["basal T"] = dict(colorscale="RdYlBu_r", zmin=bt0 if bt0 is not None else float(np.percentile(tv, 1)),
                                zmax=bt1 if bt1 is not None else float(tv.max()), title="basal T")
    if "water sheet" in base_fields:
        hv = pool("water sheet")
        style["water sheet"] = dict(colorscale="Blues", zmin=0,
                                    zmax=hwmax if hwmax else max(float(np.percentile(hv[hv > 0], 99)) if (hv > 0).any() else 1e-3, 1e-3),
                                    title="water sheet (m)")
    if "cold / temperate bed" in base_fields:
        style["cold / temperate bed"] = dict(colorscale=[[0, "#2166ac"], [0.333, "#2166ac"], [0.333, "#bbbbbb"],
                                                         [0.667, "#bbbbbb"], [0.667, "#b2182b"], [1, "#b2182b"]],
                                             zmin=-1.5, zmax=1.5, title="cold | floating | temperate")
    LINES = {"grounding line": ("red", 3, (1, 2)), "cold/temperate": ("magenta", 2, (1, 2)),
             "FS | SSA": ("#7b3fbf", 2, (1, 2)), "streamlines": ("white", 1, (1,)), "sheet flow": ("#ff7f00", 1, (2,))}
    line_names = [n for n in LINES if any(n in fr[2] for fr in frames)]

    def frame_traces(m, L, full):
        tr = []
        for name, row in [("surface speed", 1)] + [(n, 2) for n in base_fields]:
            st = style[name]
            z = m.get(name, np.full((len(gy), len(gx)), np.nan, np.float32))
            d = dict(type="heatmap", z=z)
            if full:
                cy = 0.78 if row == 1 else 0.24
                d.update(x=gx, y=gy, colorscale=st["colorscale"], zmin=st["zmin"], zmax=st["zmax"], name=name,
                         colorbar=dict(title=st["title"], y=cy, len=0.42), xaxis="x" if row == 1 else "x2",
                         yaxis="y" if row == 1 else "y2", visible=(row == 1 or name == base_fields[0]),
                         hovertemplate=f"x %{{x:.2f}} km, y %{{y:.2f}} km<br>{name} %{{z:.4g}}<extra></extra>")
            tr.append(d)
        for name in line_names:
            col, wd, rows = LINES[name]
            xs, ys = L.get(name, ([], []))
            for row in rows:
                d = dict(type="scatter", x=xs, y=ys)
                if full:
                    d.update(mode="lines", line=dict(color=col, width=wd), name=name, hoverinfo="skip",
                             xaxis="x" if row == 1 else "x2", yaxis="y" if row == 1 else "y2",
                             showlegend=(row == rows[0]), legendgroup=name, connectgaps=False)
                tr.append(d)
        return tr

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("surface", "base"))
    t0, m0, L0 = frames[-1]
    for d in frame_traces(m0, L0, True):
        fig.add_trace(go.Heatmap(**{k: v for k, v in d.items() if k != "type"}) if d["type"] == "heatmap"
                      else go.Scatter(**{k: v for k, v in d.items() if k != "type"}))
    nh = 1 + len(base_fields)
    gfr = [go.Frame(data=frame_traces(m, L, False), name=str(n)) for n, (t, m, L) in enumerate(frames)]
    fig.frames = gfr
    steps = [dict(method="animate", label=f"t {t:,.0f} yr", args=[[str(n)], dict(mode="immediate",
                  frame=dict(duration=0, redraw=True), transition=dict(duration=0))]) for n, (t, _, _) in enumerate(frames)]
    # base field buttons: one heatmap visible
    bidx = list(range(1, nh))
    bbtn = [dict(label=n, method="restyle", args=[{"visible": [i == q for i in range(len(base_fields))]}, bidx])
            for q, n in enumerate(base_fields)]
    menus = [dict(type="buttons", direction="right", buttons=bbtn, x=0.0, y=0.47, xanchor="left", yanchor="bottom",
                  pad=dict(r=4, t=0), showactive=True, active=0)]
    # line toggles
    idx = nh
    for q, name in enumerate(line_names):
        xb, yb = (q % 3) * 0.3, 1.04 + 0.055 * (q // 3)
        nr = len(LINES[name][2])
        ii = list(range(idx, idx + nr))
        idx += nr
        menus.append(dict(type="buttons", direction="right", x=xb, y=yb, xanchor="left", yanchor="bottom",
                          pad=dict(r=4, t=0), showactive=True, active=0,
                          buttons=[dict(label=f"{name} on", method="restyle", args=[{"visible": True}, ii]),
                                   dict(label=f"{name} off", method="restyle", args=[{"visible": False}, ii])]))
    fig.update_layout(updatemenus=menus, template="plotly_white", margin=dict(l=60, r=20, t=110, b=40),
                      sliders=[dict(steps=steps, active=len(frames) - 1, currentvalue=dict(prefix="state: "),
                                    pad=dict(t=40), x=0.0, len=1.0)],
                      showlegend=False, title=dict(text=f"{os.path.basename(args[0])}", x=0.99, xanchor="right"))
    fig.update_xaxes(range=[x0, x1])
    fig.update_xaxes(title_text="x (km)", row=2, col=1)
    fig.update_yaxes(title_text="y (km)", range=[gy.min(), gy.max()])
    if true_aspect:
        fig.update_yaxes(scaleanchor="x", scaleratio=1, row=1, col=1)
        fig.update_yaxes(scaleanchor="x2", scaleratio=1, row=2, col=1)
    out = out or os.path.splitext(args[0])[0] + "_maps.html"
    fig.write_html(out, include_plotlyjs="cdn", config=dict(responsive=True), default_width="100%",
                   default_height="95vh")
    print(f"-> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
