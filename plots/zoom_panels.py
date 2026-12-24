#!/usr/bin/env python3
"""A zoomed window of a few frames as ONE static PNG that fits a screen: one row per frame, one column per field,
drawn on the model's own triangles (no regridding, so 10 m elements show as they are), shared colour limits per field
across the frames, the grounding line (red) and the cold/temperate transition of the grounded bed (magenta) on every
panel.

    python3 plots/zoom_panels.py FRAMES.npz [FRAMES2.npz ..] OUT.png|OUT.html --x XMIN XMAX [--y YMIN YMAX] [--mesh]
                                 [--fields zsa,speed,ub,Tb,hw,melt,ct] [--width-px 1900] [--height-px 1000]

OUT.html: a page with a slider (and the arrow keys) over the frames, one row of fields per frame, the same colour
limits in every frame. Every frame of the files, in time order. --y default: the cold/temperate transition inside the x window +- 1 km (the
fine region), else the whole width. Fields: zsa surface elevation minus its mean across the strip at each x (m),
speed surface speed (m/yr), ub basal speed, Tb basal temperature (deg C), hw water sheet (m), melt (m/yr; red
freeze-on, white 0, blue melt), ct cold (blue) / temperate (red) bed. --mesh: the triangle edges drawn thinly on top.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_state_3d as P3  # noqa: E402

NAMES = {"zsa": "surface anomaly (m)", "speed": "surface speed (m/yr)", "ub": "basal speed (m/yr)",
         "Tb": "basal T (deg C)", "hw": "water sheet (m)", "melt": "melt (m/yr)", "ct": "cold / temperate"}


def opt(args, name, n=1, conv=float, default=None):
    if name not in args:
        return args, default
    k = args.index(name)
    v = [conv(a) for a in args[k + 1:k + 1 + n]]
    return args[:k] + args[k + 1 + n:], (v[0] if n == 1 else v)


def main():
    args = sys.argv[1:]
    args, xwin = opt(args, "--x", n=2)
    args, ywin = opt(args, "--y", n=2)
    args, fields = opt(args, "--fields", conv=str, default="zsa,speed,ub,Tb,hw,melt,ct")
    args, wpx = opt(args, "--width-px", default=1900.0)
    args, hpx = opt(args, "--height-px", default=1000.0)
    mesh = "--mesh" in args
    args = [a for a in args if a != "--mesh"]
    html = out_is_html = None
    if len(args) < 2 or xwin is None:
        sys.exit(__doc__)
    paths, out = args[:-1], args[-1]
    html = out.endswith(".html")        # a page with a slider over the frames (one row of fields per frame)
    fields = fields.split(",")
    frames = []
    for p in paths:
        F = P3._frames(p)
        for k in range(len(F["frame_times"])):
            top, b, t = P3.frame_surfaces(f"{p}#{k}")
            frames.append((t, top, b, f"{os.path.basename(p)}#{k}"))
    frames.sort(key=lambda f: f[0])
    x0, x1 = xwin
    # the fields per frame on the base nodes (the surface ones interpolated to the base footprint: same mesh)
    data = []
    for t, top, b, lab in frames:
        xb, yb = b["x"] / 1e3, b["y"] / 1e3
        d = {}
        zs = top["v"]
        xt = top["x"] / 1e3
        bins = np.arange(np.floor(xt.min()), np.ceil(xt.max()) + 0.05, 0.05)
        idx = np.clip(np.digitize(xt, bins) - 1, 0, len(bins) - 2)
        cnt = np.bincount(idx, minlength=len(bins) - 1)
        mean = np.bincount(idx, weights=zs, minlength=len(bins) - 1) / np.maximum(cnt, 1)
        ok = cnt > 0
        zsa_t = zs - np.interp(xt, 0.5 * (bins[:-1] + bins[1:])[ok], mean[ok])
        # top and base share the footprint: match by coordinates
        from scipy.spatial import cKDTree
        _, it = cKDTree(np.c_[top["x"], top["y"]]).query(np.c_[b["x"], b["y"]])
        d["zsa"] = zsa_t[it]
        d["speed"] = top.get("speed", np.full(len(it), np.nan))[it] if "speed" in top else np.full(len(xb), np.nan)
        d["ub"] = b.get("speed", np.full(len(xb), np.nan))
        d["Tb"] = b["T"] - 273.15 if "T" in b else np.full(len(xb), np.nan)
        d["hw"] = b.get("hw", np.full(len(xb), np.nan))
        d["melt"] = b.get("melt", np.full(len(xb), np.nan))
        d["ct"] = b.get("ct", np.full(len(xb), np.nan))
        data.append((t, xb, yb, b.get("mask"), d, lab))
    # the y window: the transition inside the x window +- 1 km
    if ywin is None:
        ys = []
        for t, xb, yb, gm, d, lab in data:
            i, j, k = P3.triangles(xb * 1e3, yb * 1e3)
            for a, c in ((i, j), (j, k), (k, i)):
                g = (gm[a] > -0.5) & (gm[c] > -0.5) if gm is not None else np.ones(len(a), bool)
                tr = g & ((d["ct"][a] > 0) != (d["ct"][c] > 0))
                xm = 0.5 * (xb[a] + xb[c])
                sel = tr & (xm >= x0) & (xm <= x1)
                ys.append(0.5 * (yb[a] + yb[c])[sel])
        ys = np.concatenate(ys) if ys else np.array([])
        if len(ys):
            ywin = (max(ys.min() - 1.0, min(d_[2].min() for d_ in data)),
                    min(ys.max() + 1.0, max(d_[2].max() for d_ in data)))
        else:
            ywin = (min(d_[2].min() for d_ in data), max(d_[2].max() for d_ in data))
    y0, y1 = ywin
    print(f"window x {x0:g}..{x1:g} km, y {y0:.2f}..{y1:.2f} km; {len(data)} frames: "
          + ", ".join(f"{t:.0f}" for t, *_ in data))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize, ListedColormap
    from matplotlib.tri import Triangulation
    nr, nc = (1 if html else len(data)), len(fields)
    # panel size: the window's aspect, as large as the screen allows (labels and colour bars around)
    asp = (y1 - y0) / (x1 - x0)
    pw = (wpx - 80) / nc - 70
    ph = pw * asp
    if ph * nr + 60 * nr + 60 > hpx:
        ph = (hpx - 60 - 60 * nr) / nr
        pw = ph / asp
    W, H = nc * (pw + 70) + 80, nr * (ph + 60) + 60
    dpi = 100
    # shared colour limits per field, from the window
    lims = {}
    for f in fields:
        vals = []
        for t, xb, yb, gm, d, lab in data:
            s = (xb >= x0) & (xb <= x1) & (yb >= y0) & (yb <= y1)
            if gm is not None and f in ("ub", "Tb", "hw", "melt", "ct"):
                s &= gm > -0.5
            v = d[f][s]
            vals.append(v[np.isfinite(v)])
        v = np.concatenate(vals) if vals else np.array([0.0])
        if not len(v):
            v = np.array([0.0])
        lims[f] = (float(np.percentile(v, 2)), float(np.percentile(v, 98)))
    imgs = []
    fig = None
    for r0, (t, xb, yb, gm, d, lab) in enumerate(data):
        if fig is None:
            fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
        r = 0 if html else r0
        i, j, k = P3.triangles(xb * 1e3, yb * 1e3)
        tri = np.c_[i, j, k]
        cx, cy = xb[tri].mean(1), yb[tri].mean(1)
        tri = tri[(cx >= x0 - 0.5) & (cx <= x1 + 0.5) & (cy >= y0 - 0.5) & (cy <= y1 + 0.5)]
        fl = (gm[tri] < -0.5).any(1) if gm is not None else np.zeros(len(tri), bool)
        for c, f in enumerate(fields):
            left = 60 + c * (pw + 70)
            bottom = H - 40 - (r + 1) * (ph + 60) + 30
            ax = fig.add_axes([left / W, bottom / H, pw / W, ph / H])
            ax.set_facecolor("#bbbbbb")
            lo, hi = lims[f]
            v = d[f]
            mask = fl if f in ("ub", "Tb", "hw", "melt", "ct") else np.zeros(len(tri), bool)
            T = Triangulation(xb, yb, tri, mask=mask)
            if f == "melt":
                lo, hi = min(lo, 0.0), max(hi, 0.0)
                cmap = LinearSegmentedColormap.from_list("melt", ["#b2182b", "#ffffff", "#08306b"])
                norm = TwoSlopeNorm(0.0, lo - 1e-12, hi + 1e-12)
                pc = ax.tripcolor(T, v, shading="gouraud", cmap=cmap, norm=norm, rasterized=True)
            elif f == "ct":
                pc = ax.tripcolor(T, np.where(v > 0, 1.0, 0.0), shading="flat",
                                  cmap=ListedColormap(["#4a7bd0", "#d04a4a"]), vmin=0, vmax=1, rasterized=True)
            elif f == "zsa":
                m_ = max(abs(lo), abs(hi), 1e-9)
                pc = ax.tripcolor(T, v, shading="gouraud", cmap="RdBu_r", norm=Normalize(-m_, m_), rasterized=True)
            else:
                pc = ax.tripcolor(T, v, shading="gouraud", cmap="viridis",
                                  norm=Normalize(lo, hi if hi > lo else lo + 1e-9), rasterized=True)
            if mesh:
                ax.triplot(Triangulation(xb, yb, tri), color="k", lw=0.1, alpha=0.5)
            zs0 = [np.zeros(len(xb))]
            if gm is not None:
                seg = P3.contour(xb * 1e3, yb * 1e3, gm, 0.0, zs0)
                ax.plot(np.array(seg[0], float), np.array(seg[1], float), color="red", lw=0.8)
                c2 = np.where(gm > -0.5, np.nan_to_num(d["ct"], nan=-1.0), np.nan)
                seg = P3.contour(xb * 1e3, yb * 1e3, c2, 0.0, zs0)
                ax.plot(np.array(seg[0], float), np.array(seg[1], float), color="magenta", lw=0.6)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
            if r == nr - 1 or html:
                ax.set_xlabel("x (km)", fontsize=8)
            if c == 0:
                ax.set_ylabel(f"t {t:.0f} yr\ny (km)", fontsize=8)
            if r == 0:
                ax.set_title(NAMES.get(f, f), fontsize=9)
            if html and c == 0:
                fig.suptitle(f"t {t:.0f} yr", fontsize=11, x=0.02, ha="left")
            if f != "ct":
                cax = fig.add_axes([(left + pw + 4) / W, bottom / H, 8 / W, ph / H])
                cb = fig.colorbar(pc, cax=cax)
                cb.ax.tick_params(labelsize=6)
                cb.formatter.set_useOffset(False)
                cb.update_ticks()
        if html:
            import base64
            import io
            buf = io.BytesIO()
            fig.savefig(buf, dpi=dpi, format="png")
            plt.close(fig)
            fig = None
            imgs.append((t, base64.b64encode(buf.getvalue()).decode()))
            print(f"  frame t {t:.0f} drawn")
    if not html:
        fig.savefig(out, dpi=dpi)
        print(f"wrote {out}: {int(W)} x {int(H)} px")
        return
    opts = "".join(f'<img id="f{n}" src="data:image/png;base64,{b}" style="display:{"block" if n == 0 else "none"};'
                   f'max-width:100%;height:auto">' for n, (t, b) in enumerate(imgs))
    times = ",".join(f"{t:.0f}" for t, _ in imgs)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{os.path.basename(out)}</title></head>
<body style="margin:8px;font-family:sans-serif">
<div><input type="range" id="s" min="0" max="{len(imgs) - 1}" value="0" step="1" style="width:60%">
<span id="lab"></span></div>{opts}
<script>
const T=[{times}];const s=document.getElementById('s');const lab=document.getElementById('lab');let cur=0;
function show(n){{document.getElementById('f'+cur).style.display='none';document.getElementById('f'+n).style.display='block';
cur=n;lab.textContent='t '+T[n]+' yr ('+(n+1)+' of '+T.length+')';}}
s.oninput=()=>show(+s.value);document.addEventListener('keydown',e=>{{if(e.key==='ArrowRight'&&cur<T.length-1){{s.value=cur+1;show(cur+1);}}
if(e.key==='ArrowLeft'&&cur>0){{s.value=cur-1;show(cur-1);}}}});show(0);
</script></body></html>"""
    open(out, "w").write(page)
    print(f"wrote {out}: {len(imgs)} frames, {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
