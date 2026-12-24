#!/usr/bin/env python3
"""A zoomed window of a run's frames as an interactive plotly page: one large map you can zoom and pan, a drop-down
for the field and a slider (time) over the frames. Drawn on the model's own triangles (flat Mesh3d seen from above,
orthographic; the values interpolated across each triangle), so 10 m elements show as they are; the grounding line
(red) and the cold/temperate transition of the grounded bed (magenta) on top; the same colour limits in every frame.

    python3 plots/zoom_plotly.py FRAMES.npz [FRAMES2.npz ..] OUT.html --x XMIN XMAX [--y YMIN YMAX]
                                 [--fields zsa,speed,ub,Tb,hw,melt,ct]

Every frame of the files, in time order; frames on another mesh than the first are left out (named). --y default: the
cold/temperate transition inside the x window +- 1 km. Fields as plots/zoom_panels.py: zsa surface elevation minus
its mean across the strip at each x (m), speed surface speed, ub basal speed (m/yr), Tb basal temperature (deg C), hw
water sheet (m), melt (m/yr; red freeze-on, white 0, blue melt), ct cold (blue) / temperate (red).
Drag: pan; scroll: zoom; double-click: reset.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_state_3d as P3  # noqa: E402
from zoom_panels import NAMES, opt  # noqa: E402


def load(paths):
    from scipy.spatial import cKDTree
    frames = []
    for p in paths:
        F = P3._frames(p)
        for k in range(len(F["frame_times"])):
            top, b, t = P3.frame_surfaces(f"{p}#{k}")
            frames.append((t, top, b))
    frames.sort(key=lambda f: f[0])
    out = []
    for t, top, b in frames:
        n = len(b["x"])
        xt = top["x"] / 1e3
        zs = top["v"]
        bins = np.arange(np.floor(xt.min()), np.ceil(xt.max()) + 0.05, 0.05)
        idx = np.clip(np.digitize(xt, bins) - 1, 0, len(bins) - 2)
        cnt = np.bincount(idx, minlength=len(bins) - 1)
        mean = np.bincount(idx, weights=zs, minlength=len(bins) - 1) / np.maximum(cnt, 1)
        ok = cnt > 0
        zsa = zs - np.interp(xt, 0.5 * (bins[:-1] + bins[1:])[ok], mean[ok])
        _, it = cKDTree(np.c_[top["x"], top["y"]]).query(np.c_[b["x"], b["y"]])
        nan = np.full(n, np.nan)
        d = dict(zsa=zsa[it], speed=top["speed"][it] if "speed" in top else nan, ub=b.get("speed", nan),
                 Tb=b["T"] - 273.15 if "T" in b else nan, hw=b.get("hw", nan), melt=b.get("melt", nan),
                 ct=b.get("ct", nan))
        out.append((t, b["x"], b["y"], b.get("mask"), d))
    return out


def main():
    args = sys.argv[1:]
    args, xwin = opt(args, "--x", n=2)
    args, ywin = opt(args, "--y", n=2)
    args, fields = opt(args, "--fields", conv=str, default="zsa,speed,ub,Tb,hw,melt,ct")
    if len(args) < 2 or xwin is None:
        sys.exit(__doc__)
    paths, out = args[:-1], args[-1]
    fields = fields.split(",")
    data = load(paths)
    x0, x1 = xwin
    t_, X, Y, GM, D = data[0]
    keep = [f for f in data if len(f[1]) == len(X) and np.allclose(f[1], X) and np.allclose(f[2], Y)]
    for f in data:
        if not any(f is g for g in keep):
            print(f"  t {f[0]:.0f}: another mesh, left out")
    data = keep
    xk, yk = X / 1e3, Y / 1e3
    i, j, k = P3.triangles(X, Y)
    tri = np.c_[i, j, k]
    if ywin is None:
        ys = []
        for t, _, _, gm, d in data:
            for a, c in ((i, j), (j, k), (k, i)):
                g = (gm[a] > -0.5) & (gm[c] > -0.5) if gm is not None else np.ones(len(a), bool)
                xm = 0.5 * (xk[a] + xk[c])
                sel = g & ((d["ct"][a] > 0) != (d["ct"][c] > 0)) & (xm >= x0) & (xm <= x1)
                ys.append(0.5 * (yk[a] + yk[c])[sel])
        ys = np.concatenate(ys)
        ywin = (max(ys.min() - 1, yk.min()), min(ys.max() + 1, yk.max())) if len(ys) else (yk.min(), yk.max())
    y0, y1 = ywin
    cx, cy = xk[tri].mean(1), yk[tri].mean(1)
    tri = tri[(cx >= x0 - 0.3) & (cx <= x1 + 0.3) & (cy >= y0 - 0.3) & (cy <= y1 + 0.3)]
    used = np.unique(tri)
    re = -np.ones(len(X), int)
    re[used] = np.arange(len(used))
    T = re[tri]
    xs, ys_ = xk[used].astype(np.float32), yk[used].astype(np.float32)
    print(f"window x {x0:g}..{x1:g} km, y {y0:.2f}..{y1:.2f} km: {len(used)} nodes, {len(T)} triangles; "
          f"{len(data)} frames: " + ", ".join(f"{f[0]:.0f}" for f in data))

    import plotly.graph_objects as go
    lims = {}
    for f in fields:
        v = np.concatenate([d[f][used] for *_, d in data])
        v = v[np.isfinite(v)]
        lims[f] = (float(np.percentile(v, 2)), float(np.percentile(v, 98))) if len(v) else (0.0, 1.0)

    def val(d, f):
        v = d[f][used]
        if f == "ct":
            v = np.where(v > 0, 1.0, 0.0)
        return np.nan_to_num(v, nan=lims[f][0]).astype(np.float32)

    def style(f):
        lo, hi = lims[f]
        if f == "melt":
            m_ = max(abs(lo), abs(hi), 1e-9)
            return dict(colorscale="RdBu", cmin=-m_, cmax=m_)
        if f == "zsa":
            m_ = max(abs(lo), abs(hi), 1e-9)
            return dict(colorscale="RdBu", reversescale=True, cmin=-m_, cmax=m_)
        if f == "ct":
            return dict(colorscale=[[0, "#4a7bd0"], [0.5, "#4a7bd0"], [0.5, "#d04a4a"], [1, "#d04a4a"]], cmin=0, cmax=1,
                        showscale=False)
        return dict(colorscale="Viridis", cmin=lo, cmax=hi if hi > lo else lo + 1e-9)

    def lines(gm, d):
        zs0 = [np.zeros(len(used))]
        out = []
        for fld, lev, col in ((gm, 0.0, "red"), (None, 0.0, "magenta")):
            if gm is None:
                out.append(([], []))
                continue
            f_ = gm[used] if fld is not None else np.where(gm[used] > -0.5, np.nan_to_num(d["ct"][used], nan=-1.0),
                                                            np.nan)
            seg = P3.contour(X[used], Y[used], f_, lev, zs0)
            out.append((seg[0], seg[1]))
        return out
    t, _, _, gm, d = data[-1]
    traces = []
    for n, f in enumerate(fields):
        traces.append(go.Mesh3d(x=xs, y=ys_, z=np.zeros(len(xs), np.float32), i=T[:, 0], j=T[:, 1], k=T[:, 2],
                                intensity=val(d, f), intensitymode="vertex", flatshading=True, visible=(n == 0),
                                lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0), hoverinfo="skip",
                                colorbar=dict(title=NAMES.get(f, f), len=0.8), name=f, **style(f)))
    for (lx, ly), col in zip(lines(gm, d), ("red", "magenta")):
        traces.append(go.Scatter3d(x=lx, y=ly, z=[0.0 if v is not None else None for v in lx], mode="lines",
                                   line=dict(color=col, width=3), hoverinfo="skip", showlegend=False))
    nt = len(traces)
    frames = []
    for t, _, _, gm, d in data:
        fd = [go.Mesh3d(intensity=val(d, f)) for f in fields]
        for lx, ly in lines(gm, d):
            fd.append(go.Scatter3d(x=lx, y=ly, z=[0.0 if v is not None else None for v in lx]))
        frames.append(go.Frame(data=fd, traces=list(range(nt)), name=f"{t:.0f}"))
    fig = go.Figure(data=traces, frames=frames)
    nf = len(fields)
    buttons = [dict(label=NAMES.get(f, f), method="restyle",
                    args=[{"visible": [m == n for m in range(nf)] + [True, True]}]) for n, f in enumerate(fields)]
    steps = [dict(label=fr.name, method="animate",
                  args=[[fr.name], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
             for fr in frames]
    asp = (y1 - y0) / (x1 - x0)
    fig.update_layout(
        template="plotly_white", height=900, margin=dict(l=0, r=0, t=60, b=0),
        title=f"x {x0:g}..{x1:g} km, y {y0:.1f}..{y1:.1f} km: drag to pan, scroll to zoom; red grounding line, "
              f"magenta cold/temperate",
        scene=dict(xaxis=dict(title="x (km)", range=[x0, x1]), yaxis=dict(title="y (km)", range=[y0, y1]),
                   zaxis=dict(visible=False, range=[-1, 1]), aspectmode="manual",
                   aspectratio=dict(x=1, y=asp, z=0.01) if asp <= 1 else dict(x=1 / asp, y=1, z=0.01),
                   camera=dict(eye=dict(x=0, y=0, z=1.6), up=dict(x=0, y=1, z=0),
                               projection=dict(type="orthographic")), dragmode="pan"),
        updatemenus=[dict(buttons=buttons, direction="down", x=0.0, y=1.06, xanchor="left", yanchor="top")],
        sliders=[dict(steps=steps, active=len(frames) - 1, currentvalue=dict(prefix="t (yr): "), y=0.02)])
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out}: {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
