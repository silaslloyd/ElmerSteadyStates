#!/usr/bin/env python3
"""A zoomed window of a run's frames as an interactive 2D plotly page: one large map you can zoom into, a drop-down
for the field and a slider (time) over the frames. Each map drawn on the model's own triangles into an image
of --res km pixels (default 0.005: 5 m, so the 10 m elements show), shown on zoomable 2D axes; the grounding line
(red) and the cold/temperate transition of the grounded bed (magenta) on top; the same colour limits in every frame.

    python3 plots/zoom_plotly.py FRAMES.npz [FRAMES2.npz ..] OUT.html --x XMIN XMAX [--y YMIN YMAX]
                                 [--fields zsa,speed,ub,Tb,hw,melt,ct] [--res KM]

Every frame of the files, in time order; frames on different meshes are fine (each drawn on its own). --y default: the
cold/temperate transition inside the x window +- 1 km. Fields as plots/zoom_panels.py: zsa surface elevation minus
its mean across the strip at each x (m), speed surface speed, ub basal speed (m/yr), Tb basal temperature (deg C), hw
water sheet (m), melt (m/yr; red freeze-on, white 0, blue melt), ct cold (blue) / temperate (red).
Drag a box: zoom; double-click: reset.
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
    args, res = opt(args, "--res", default=0.005)
    if len(args) < 2 or xwin is None:
        sys.exit(__doc__)
    paths, out = args[:-1], args[-1]
    fields = fields.split(",")
    data = load(paths)
    x0, x1 = xwin
    cache = {}

    def tris(X, Y):
        key = (len(X), float(X[0]), float(Y[0]), float(X[-1]), float(Y[-1]))
        if key not in cache:
            i, j, k = P3.triangles(X, Y)
            cache[key] = {"tri": np.c_[i, j, k]}
        return key, cache[key]
    if ywin is None:
        ys = []
        for t, X, Y, gm, d in data:
            _, g_ = tris(X, Y)
            xk, yk = X / 1e3, Y / 1e3
            i, j, k = g_["tri"].T
            for a_, c_ in ((i, j), (j, k), (k, i)):
                g = (gm[a_] > -0.5) & (gm[c_] > -0.5) if gm is not None else np.ones(len(a_), bool)
                xm = 0.5 * (xk[a_] + xk[c_])
                sel = g & ((d["ct"][a_] > 0) != (d["ct"][c_] > 0)) & (xm >= x0) & (xm <= x1)
                ys.append(0.5 * (yk[a_] + yk[c_])[sel])
        ys = np.concatenate(ys)
        ylo = min(f[2].min() for f in data) / 1e3
        yhi = max(f[2].max() for f in data) / 1e3
        ywin = (max(ys.min() - 1, ylo), min(ys.max() + 1, yhi)) if len(ys) else (ylo, yhi)
    y0, y1 = ywin

    def geom(X, Y):
        """this frame's mesh cropped to the window (once per mesh: frames on the same mesh share it)"""
        key, g_ = tris(X, Y)
        if "used" not in g_:
            from matplotlib.tri import Triangulation
            xk, yk = X / 1e3, Y / 1e3
            tri = g_["tri"]
            cx, cy = xk[tri].mean(1), yk[tri].mean(1)
            tri = tri[(cx >= x0 - 0.3) & (cx <= x1 + 0.3) & (cy >= y0 - 0.3) & (cy <= y1 + 0.3)]
            used = np.unique(tri)
            re = -np.ones(len(X), int)
            re[used] = np.arange(len(used))
            g_.update(used=used, Tr=Triangulation(xk[used], yk[used], re[tri]), X=X[used], Y=Y[used])
            print(f"  mesh of {len(X)} nodes: {len(used)} nodes, {len(tri)} triangles in the window")
        return g_
    print(f"window x {x0:g}..{x1:g} km, y {y0:.2f}..{y1:.2f} km; {len(data)} frames: "
          + ", ".join(f"{f[0]:.0f}" for f in data))

    import plotly.graph_objects as go
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize, TwoSlopeNorm
    from matplotlib.tri import Triangulation
    import base64
    import io
    from PIL import Image
    # each field of each frame drawn on the model's triangles (gouraud) into an image of --res km pixels, shown as a
    # plotly image on 2D axes (PNG: a fraction of the size of the raw maps)
    nx, ny = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    lims = {}
    for f in fields:
        v = np.concatenate([d[f][geom(X, Y)["used"]] for _, X, Y, _, d in data])
        v = v[np.isfinite(v)]
        lims[f] = (float(np.percentile(v, 2)), float(np.percentile(v, 98))) if len(v) else (0.0, 1.0)

    def cmap_norm(f):
        lo, hi = lims[f]
        if f == "melt":
            m_ = max(abs(lo), abs(hi), 1e-9)
            return (LinearSegmentedColormap.from_list("melt", ["#b2182b", "#ffffff", "#08306b"]), Normalize(-m_, m_),
                    [[0, "#b2182b"], [0.5, "#ffffff"], [1, "#08306b"]])
        if f == "zsa":
            m_ = max(abs(lo), abs(hi), 1e-9)
            return plt.get_cmap("RdBu_r"), Normalize(-m_, m_), "RdBu_r"
        if f == "ct":
            return ListedColormap(["#4a7bd0", "#d04a4a"]), Normalize(0, 1), None
        return plt.get_cmap("viridis"), Normalize(lo, hi if hi > lo else lo + 1e-9), "Viridis"

    def image(G, d, f):
        v = d[f][G["used"]].astype(float)
        Tr = G["Tr"]
        cm, nm, _ = cmap_norm(f)
        fig_ = plt.figure(figsize=(nx / 100, ny / 100), dpi=100)
        ax = fig_.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        if f == "ct":
            ax.tripcolor(Tr, np.where(v > 0, 1.0, 0.0), shading="flat", cmap=cm, norm=nm, antialiased=False)
        else:
            ax.tripcolor(Tr, np.nan_to_num(v, nan=nm.vmin), shading="gouraud", cmap=cm, norm=nm)
        fig_.canvas.draw()
        a_ = np.asarray(fig_.canvas.buffer_rgba())[:, :, :3]
        plt.close(fig_)
        buf = io.BytesIO()
        Image.fromarray(a_[::-1].copy()).save(buf, format="PNG")      # bottom row first: y up
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def lines(G, gm, d):
        used = G["used"]
        zs0 = [np.zeros(len(used))]
        out = []
        if gm is None:
            return [([], []), ([], [])]
        for f_ in (gm[used], np.where(gm[used] > -0.5, np.nan_to_num(d["ct"][used], nan=-1.0), np.nan)):
            seg = P3.contour(G["X"], G["Y"], f_, 0.0, zs0)
            out.append((seg[0], seg[1]))
        return out
    t, X, Y, gm, d = data[-1]
    G = geom(X, Y)
    traces = []
    for n, f in enumerate(fields):
        traces.append(go.Image(source=image(G, d, f), x0=x0 + res / 2, dx=res, y0=y0 + res / 2, dy=res,
                               visible=(n == 0), hoverinfo="skip", name=f))
    for n, f in enumerate(fields):                         # the colour bars (one per field, shown with it)
        cm, nm, cs = cmap_norm(f)
        traces.append(go.Scatter(x=[None], y=[None], mode="markers", visible=(n == 0), showlegend=False,
                                 hoverinfo="skip",
                                 marker=dict(colorscale=cs or "Viridis", cmin=nm.vmin, cmax=nm.vmax, color=[nm.vmin],
                                             showscale=cs is not None, colorbar=dict(title=NAMES.get(f, f), len=0.8))))
    for (lx, ly), col in zip(lines(G, gm, d), ("red", "magenta")):
        traces.append(go.Scattergl(x=lx, y=ly, mode="lines", line=dict(color=col, width=1.5), hoverinfo="skip",
                                   showlegend=False))
    nt = len(traces)
    nf = len(fields)
    frames = []
    for t, X, Y, gm, d in data:
        G = geom(X, Y)
        fd = [go.Image(source=image(G, d, f)) for f in fields] + [go.Scatter() for f in fields]
        for lx, ly in lines(G, gm, d):
            fd.append(go.Scattergl(x=lx, y=ly))
        frames.append(go.Frame(data=fd, traces=list(range(nt)), name=f"{t:.0f}"))
        print(f"  frame t {t:.0f}")
    fig = go.Figure(data=traces, frames=frames)
    buttons = [dict(label=NAMES.get(f, f), method="restyle",
                    args=[{"visible": [m == n for m in range(nf)] * 2 + [True, True]}]) for n, f in enumerate(fields)]
    steps = [dict(label=fr.name, method="animate",
                  args=[[fr.name], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
             for fr in frames]
    fig.update_layout(
        template="plotly_white", height=900, margin=dict(l=60, r=20, t=70, b=40),
        title=f"x {x0:g}..{x1:g} km, y {y0:.1f}..{y1:.1f} km, {res * 1e3:g} m pixels: drag a box to zoom, double-click "
              f"to reset; red grounding line, magenta cold/temperate",
        xaxis=dict(title="x (km)", range=[x0, x1], constrain="domain", showgrid=False),
        yaxis=dict(title="y (km)", range=[y0, y1], autorange=False, scaleanchor="x", scaleratio=1, constrain="domain",
                   showgrid=False),
        updatemenus=[dict(buttons=buttons, direction="down", x=0.0, y=1.08, xanchor="left", yanchor="top")],
        sliders=[dict(steps=steps, active=len(frames) - 1, currentvalue=dict(prefix="t (yr): "), y=-0.02)])
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out}: {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
