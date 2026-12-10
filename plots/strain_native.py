#!/usr/bin/env python3
"""The maps of plots/base_strain.py for ONE frame, at full resolution: on the model's own base nodes (no regridding),
drawn as one flat triangulated surface in true aspect (x and y on one scale, as plot_state_3d.py --true-aspect), with
one dropdown over every map of the base and of the surface ("base: e_xx", ..., "surface: e_xx", ...). The grounding
line in black, the cold/temperate transition on the grounded bed in magenta (when the frames hold ColdTempMask). What the maps are, and the approximations they test: see plots/base_strain.py.

    python3 plots/strain_native.py FRAMES.npz [--t YEARS | --frame K] [--x XMIN XMAX] [--shear-factor F]
                                   [--keep-shelf] [--side base|surface] [--bp] [--parts [RUNDIR]] [--out FILE.html]

Default: the last frame, the whole x range, grounded ice only. The page holds every map's nodal values once
(float32), so its size is about 36 maps x the nodes in the x window x ~5 bytes. --side: only the base or the surface
maps; --bp: only the Blatter-Pattyn tests (dw/dx, dw/dy against the vertical shear and against the membrane terms,
and the non-hydrostatic estimate). --parts: the partition (rank) boundaries on top, with an on/off switch: from the
base VTU pieces (one per rank) of the run the frames came from (RUNDIR: another run directory, on this mesh or another one:
then each node gets the rank of the nearest piece point).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_strain import Joined, dominant_terms, frame_fields, opt  # noqa: E402


def main():
    args = sys.argv[1:]
    args, frame = opt(args, "--frame", conv=int)
    args, tsel = opt(args, "--t")
    args, xwin = opt(args, "--x", n=2)
    args, sf = opt(args, "--shear-factor", default=1.0)
    args, out = opt(args, "--out", conv=str)
    args, side_sel = opt(args, "--side", conv=str)
    bp_only = "--bp" in args
    parts_dir = None
    if "--parts" in args:                          # --parts [RUNDIR]
        k_ = args.index("--parts")
        nxt = args[k_ + 1] if k_ + 1 < len(args) else None
        if nxt is not None and os.path.isdir(nxt):
            parts_dir = nxt
            args = args[:k_] + args[k_ + 2:]
        else:
            parts_dir = ""
            args = args[:k_] + args[k_ + 1:]
    args = [a for a in args if a != "--bp"]
    if side_sel not in (None, "base", "surface"):
        raise SystemExit("--side base or surface")
    grounded_only = "--keep-shelf" not in args
    args = [a for a in args if a != "--keep-shelf"]
    if len(args) != 1:
        raise SystemExit(__doc__)
    path = args[0]
    from scipy.spatial import Delaunay
    from scipy.interpolate import LinearNDInterpolator
    import plotly.graph_objects as go

    d = Joined([path])
    times = d["frame_times"]
    k = (int(np.argmin(np.abs(times - tsel))) if tsel is not None else
         (frame % len(times) if frame is not None else len(times) - 1))
    t = float(times[k])
    x, y = d["base_x"].astype(float), d["base_y"].astype(float)
    tx, ty = d["top_x"].astype(float), d["top_y"].astype(float)
    same = len(tx) == len(x) and np.allclose(tx, x) and np.allclose(ty, y)
    tt = None if same else Delaunay(np.c_[tx, ty])

    def interp_top(k_):
        f = (lambda a: a.astype(float)) if same else (lambda a: LinearNDInterpolator(tt, a.astype(float))(x, y))
        s = f(d["top_z"][k_])
        return f(d["top_vx"][k_]), f(d["top_vy"][k_]), f(d["top_vz"][k_]), s - d["base_z"][k_].astype(float), s

    tri = Delaunay(np.c_[x, y])
    maps = []                                      # (label, nodal values, kind)
    for side in ((side_sel,) if side_sel else ("base", "surface")):
        for lab, f, kind in frame_fields(d, k, x, y, tri, sf, interp_top, grounded_only, side):
            if bp_only and "Blatter-Pattyn" not in lab:
                continue
            maps.append((f"{side}: {lab}", np.asarray(f, float), kind))
    # the drawn triangles: in the x window, all three nodes with values (grounded unless --keep-shelf)
    x0, x1 = (xwin if xwin else (x.min() / 1e3, x.max() / 1e3))
    T = tri.simplices
    ok = np.any([np.isfinite(m[1]) for m in maps], 0)[T].all(1)   # a value in any map (a ratio can be undefined)
    cx = x[T].mean(1) / 1e3
    ok &= (cx >= x0) & (cx <= x1)
    # Delaunay of the nodes bridges the jagged periodic sides with slivers: drop triangles much larger than the mesh's
    L = np.max([np.hypot(x[T[:, a]] - x[T[:, b]], y[T[:, a]] - y[T[:, b]]) for a, b in ((0, 1), (1, 2), (2, 0))], 0)
    ok &= L < 6.0 * np.median(L[ok]) if ok.any() else ok
    T = T[ok]
    used = np.unique(T)
    re = -np.ones(len(x), np.int64)
    re[used] = np.arange(len(used))
    I, J, K = re[T[:, 0]], re[T[:, 1]], re[T[:, 2]]
    vx, vy = x[used] / 1e3, y[used] / 1e3
    print(f"t {t:g} yr: {len(used)} nodes, {len(T)} triangles in x {x0:g} .. {x1:g} km, {len(maps)} maps")

    # colour ranges as base_strain.py: one per kind, pooled over the maps of that kind
    def pooled(kind):
        z = [m[1][used] for m in maps if m[2] == kind]
        z = np.concatenate(z) if z else np.zeros(0)
        return z[np.isfinite(z)]
    zs = pooled("signed")
    a_s = float(np.percentile(np.abs(zs), 99)) if zs.size else 1.0
    zl = pooled("log")
    lo_l, hi_l = (float(v) for v in np.percentile(zl, [1, 99.5])) if zl.size else (-6.0, 0.0)
    names = [n_ for n_, _ in dominant_terms(*([np.zeros(1)] * 7))]
    cols = ["#1f77b4", "#2ca02c", "#9467bd", "#d62728", "#ff7f0e"]
    cat_cs = []
    for i, c in enumerate(cols[:len(names)]):
        cat_cs += [[i / len(names), c], [(i + 1) / len(names), c]]

    def style(kind):
        if kind == "signed":
            return dict(colorscale="RdBu_r", cmin=-a_s, cmax=a_s, cmid=0, title="1/yr")
        if kind == "log":
            return dict(colorscale="Viridis", cmin=lo_l, cmax=hi_l, title="log10 1/yr")
        if kind == "share":
            return dict(colorscale="Cividis", cmin=0, cmax=1, title="0 SIA .. 1 SSA")
        if kind == "ratio":
            return dict(colorscale="RdBu_r", cmin=-3, cmax=1, cmid=0, title="log10 ratio")
        if kind == "nh":
            return dict(colorscale="RdBu_r", cmin=-4, cmax=0, cmid=-2, title="log10 of rho g H")
        return dict(colorscale=cat_cs, cmin=-0.5, cmax=len(names) - 0.5, title="dominant")

    def values(f, kind):
        v = f[used].astype(np.float32)
        st = style(kind)
        # nodes without a value inside drawn triangles (e.g. no vertical shear for the ratio): below the range, grey
        return np.where(np.isfinite(v), v, np.float32(st["cmin"] - 1e6)).astype(np.float32)

    def restyle(lab, f, kind):
        st = style(kind)
        cs = st["colorscale"]
        if isinstance(cs, str):
            cs = cs                                        # named scale: grey is set by cmin trick via lowest colour
        cb = dict(title=st["title"])
        if kind == "nh":
            cb.update(tickvals=[-4, -3, -2, -1, 0], ticktext=["1e-4", "1e-3", "1%", "10%", "100%"])
        if kind == "cat":
            cb.update(tickvals=list(range(len(names))), ticktext=names)
        u = dict(intensity=[values(f, kind)], colorscale=[cs], cmin=[st["cmin"]], cmax=[st["cmax"]],
                 colorbar=[cb])
        if "cmid" in st:
            u["cmid"] = [st["cmid"]]
        return u

    lab0, f0, k0 = maps[0]
    r0 = restyle(lab0, f0, k0)
    mesh = go.Mesh3d(x=vx, y=vy, z=np.zeros(len(vx), np.float32), i=I, j=J, k=K, intensity=r0["intensity"][0],
                     intensitymode="vertex", colorscale=r0["colorscale"][0], cmin=r0["cmin"][0], cmax=r0["cmax"][0],
                     colorbar=r0["colorbar"][0], flatshading=True, lighting=dict(ambient=1, diffuse=0, specular=0),
                     hovertemplate="%{intensity:.3g}<br>x %{x:.1f} y %{y:.1f} km<extra></extra>", name="map")
    traces = [mesh]
    # the grounding line: the mask's 0 contour on the base nodes
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.tri as mtri
        gm = d["base_mask"][k].astype(float)
        cs_ = plt.tricontour(mtri.Triangulation(x / 1e3, y / 1e3, tri.simplices), gm, levels=[0.0])
        gxs, gys = [], []
        for seg in cs_.allsegs[0]:
            sel = (seg[:, 0] >= x0) & (seg[:, 0] <= x1)
            if sel.sum() > 1:
                gxs += list(seg[sel, 0]) + [None]
                gys += list(seg[sel, 1]) + [None]
        if gxs:
            traces.append(go.Scatter3d(x=gxs, y=gys, z=[0.0 if v is not None else None for v in gxs], mode="lines",
                                       line=dict(color="black", width=4), hoverinfo="skip", name="grounding line"))
        # the cold/temperate transition on the grounded bed (ColdTempMask 0 between -1 cold and +1 temperate)
        try:
            ct = np.nan_to_num(d["base_ct"][k].astype(float), nan=-1.0)
        except KeyError:
            ct = None
            print("no ColdTempMask in the frames: no cold/temperate line")
        if ct is not None:
            Tg = mtri.Triangulation(x / 1e3, y / 1e3, tri.simplices, mask=~(gm[tri.simplices] > -0.5).all(1))
            cs2 = plt.tricontour(Tg, ct, levels=[0.0])
            cxs, cys = [], []
            for seg in cs2.allsegs[0]:
                sel = (seg[:, 0] >= x0) & (seg[:, 0] <= x1)
                if sel.sum() > 1:
                    cxs += list(seg[sel, 0]) + [None]
                    cys += list(seg[sel, 1]) + [None]
            if cxs:
                traces.append(go.Scatter3d(x=cxs, y=cys, z=[0.0 if v is not None else None for v in cxs],
                                           mode="lines", line=dict(color="magenta", width=3), hoverinfo="skip",
                                           name="cold/temperate transition"))
        plt.close("all")
    except Exception as e:
        print(f"no grounding line / transition drawn ({e})")
    if parts_dir is not None:
        try:
            lines = partition_lines(parts_dir or str(d.ref["frame_run"]), x, y, tri, ok, x0, x1)
        except Exception as e:
            lines = None
            print(f"no partition boundaries ({e})")
        if lines is not None:
            traces.append(go.Scatter3d(x=lines[0], y=lines[1], z=[0.0 if v is not None else None for v in lines[0]],
                                       mode="lines", line=dict(color="#444", width=1.5), hoverinfo="skip",
                                       name="partition boundaries"))
            ip = len(traces) - 1
    buttons = []
    for lab, f, kind in maps:
        buttons.append(dict(label=lab, method="restyle", args=[restyle(lab, f, kind), [0]]))
    wx, wy = x1 - x0, (vy.max() - vy.min())
    fig = go.Figure(traces)
    menus = [dict(buttons=buttons, direction="down", x=0, y=1.08, xanchor="left", yanchor="bottom", active=0)]
    if parts_dir is not None and lines is not None:
        menus.append(dict(type="buttons", direction="right", x=1, y=1.0, xanchor="right", yanchor="bottom", active=0,
                          buttons=[dict(label="partitions on", method="restyle", args=[{"visible": [True]}, [ip]]),
                                   dict(label="partitions off", method="restyle", args=[{"visible": [False]}, [ip]])]))
    fig.update_layout(
        title=f"{os.path.basename(path)}, t {t:,.0f} yr: strain rates on the model's nodes (dropdown: base / surface "
              f"maps; du/dz = {sf:g} x (u_s - u_b)/H)",
        updatemenus=menus,
        scene=dict(aspectmode="manual", aspectratio=dict(x=1.0, y=float(wy / wx), z=0.02),
                   xaxis=dict(title="x (km)", range=[x0, x1]), yaxis=dict(title="y (km)"),
                   zaxis=dict(visible=False),
                   camera=dict(projection=dict(type="orthographic"), eye=dict(x=0, y=0, z=1.5),
                               up=dict(x=0, y=1, z=0))),
        template="plotly_white", margin=dict(t=90, l=10, r=10, b=10), showlegend=False,
        annotations=[dict(x=1, y=1.08, xref="paper", yref="paper", xanchor="right", yanchor="bottom",
                          showarrow=False, font=dict(size=11),
                          text="black: grounding line, magenta: cold/temperate transition | SIA: du/dz, dv/dz only | "
                               "SSA: e_xx, e_yy, e_xy | Blatter-Pattyn: all but dw/dx, dw/dy")])
    tag = (f"_{side_sel}" if side_sel else "") + ("_bp" if bp_only else "")
    out = out or os.path.splitext(path)[0] + f"_strain_native{tag}_t{t:.0f}.html"
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"-> {out} ({os.path.getsize(out) / 1e6:.0f} MB)")


def partition_lines(rundir, x, y, tri, ok, x0, x1):
    """the boundaries between ranks as line segments (xs, ys in km, None-separated): each drawn triangle gets the rank
    whose base VTU piece holds all three of its nodes; an edge between two triangles of different ranks is a boundary"""
    import glob
    import xml.etree.ElementTree as ET
    from scipy.spatial import cKDTree
    from plot_state_3d import read_vtu
    pv = sorted(glob.glob(os.path.join(rundir, "base_t*.pvtu"))) or sorted(glob.glob(os.path.join(rundir, "basestart_t*.pvtu")))
    if not pv:
        raise SystemExit(f"{rundir}: no base_t*.pvtu")
    root = ET.parse(pv[-1]).getroot()
    srcs = [q.get("Source") for q in root.iter("Piece")]
    kd = cKDTree(np.c_[x, y])
    keys = []
    for r, q in enumerate(srcs):
        P = read_vtu(os.path.join(os.path.dirname(pv[-1]), q))[0]
        if not len(P):
            continue
        dist, j = kd.query(P[:, :2])
        j = np.unique(j[dist < 1.0])
        keys.append(j.astype(np.int64) * len(srcs) + r)
    keys = np.unique(np.concatenate(keys))
    if len(keys) < 0.9 * len(x):                           # another mesh: ranks by the nearest piece point, lines
        return partition_lines_other(pv[-1], srcs, x, y, tri, ok)   # through the triangles where the ranks change
    node, rank = keys // len(srcs), keys % len(srcs)
    start = np.searchsorted(node, np.arange(len(x)))
    cnt = np.searchsorted(node, np.arange(len(x)), side="right") - start
    S = tri.simplices
    trank = -np.ones(len(S), np.int64)
    a = S[:, 0]
    for m in range(int(cnt.max()) if len(cnt) else 0):    # each rank of the first node: in the other two nodes' too?
        has = cnt[a] > m
        rr = np.where(has, rank[np.minimum(start[a] + m, len(rank) - 1)], -1)
        good = has & (trank < 0)
        for c in (1, 2):
            good &= np.isin(S[:, c].astype(np.int64) * len(srcs) + rr, keys)
        trank[good] = rr[good]
    nb = tri.neighbors
    xs, ys = [], []
    for e_ in range(3):                                    # the edge opposite vertex e_, to neighbour nb[:, e_]
        o = nb[:, e_]
        sel = ok & (o >= 0) & (trank >= 0)
        sel[sel] &= ok[o[sel]] & (trank[o[sel]] >= 0) & (trank[o[sel]] != trank[sel])
        sel &= np.arange(len(S)) < np.where(o >= 0, o, 0)  # each edge once
        i1, i2 = S[sel, (e_ + 1) % 3], S[sel, (e_ + 2) % 3]
        for p1, p2 in zip(i1, i2):
            xs += [x[p1] / 1e3, x[p2] / 1e3, None]
            ys += [y[p1] / 1e3, y[p2] / 1e3, None]
    print(f"partitions: {len(srcs)} pieces of {os.path.basename(pv[-1])}, {len(xs) // 3} boundary edges")
    return xs, ys


def partition_lines_other(pvtu, srcs, x, y, tri, ok):
    """the rank boundaries of another mesh's partitions drawn on this frame: each node the rank of the nearest piece
    point; in each triangle whose nodes differ, a line between the midpoints of its edges whose ends differ (to the
    centroid when all three differ)"""
    from scipy.spatial import cKDTree
    from plot_state_3d import read_vtu
    P, R = [], []
    for r, q in enumerate(srcs):
        pts = read_vtu(os.path.join(os.path.dirname(pvtu), q))[0]
        P.append(pts[:, :2])
        R.append(np.full(len(pts), r))
    rk = np.concatenate(R)[cKDTree(np.concatenate(P)).query(np.c_[x, y])[1]]
    S = tri.simplices
    xs, ys = [], []
    for t_ in np.where(ok)[0]:
        a = S[t_]
        ra = rk[a]
        if ra[0] == ra[1] == ra[2]:
            continue
        mids = [((x[a[i]] + x[a[j]]) / 2e3, (y[a[i]] + y[a[j]]) / 2e3) for i, j in ((0, 1), (1, 2), (2, 0))
                if ra[i] != ra[j]]
        if len(mids) == 2:
            xs += [mids[0][0], mids[1][0], None]
            ys += [mids[0][1], mids[1][1], None]
        else:
            cx, cy = x[a].mean() / 1e3, y[a].mean() / 1e3
            for m in mids:
                xs += [m[0], cx, None]
                ys += [m[1], cy, None]
    print(f"partitions: {len(srcs)} pieces of {os.path.basename(pvtu)} (another mesh: ranks by the nearest piece "
          f"point), {len(xs) // 3} boundary segments")
    return xs, ys


if __name__ == "__main__":
    main()
