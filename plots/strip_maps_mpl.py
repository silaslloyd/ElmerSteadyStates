#!/usr/bin/env python3
"""Publication figure (matplotlib) of one frame of the strip maps (plots/strip_maps.py --t T --dump FRAME.npz): stacked map
panels in true aspect (x and y on one scale), each with its own colour bar, the grounding line (red), the cold/temperate
boundary of the grounded bed (magenta) and optional basal-velocity streamlines (white).

    python3 plots/strip_maps_mpl.py FRAME.npz [--fields "basal speed,basal T,water sheet,melt rate"] [--x XMIN XMAX]
        [--vmax 100] [--bedT-min -2] [--hw-max H] [--melt-max M] [--no-streamlines] [--fs-ssa] [--width 6.5]
        [--out-dir DIR] [--name NAME]

Fields (any of those in the file): surface elevation, surface anomaly, surface speed, basal speed, basal T, water sheet, melt rate,
cold / temperate bed. Panels are labelled (a), (b), ... with the model time in the first panel's title.
-> DIR/NAME.pdf and .png (default ~/Downloads/strip_figs/strip_t<T>).
"""
import argparse
import os

import numpy as np

TM = 273.15
# the 3D page's speed colours (plot_state_3d.SPEED_CS)
SPEED = ["#d5fcfe", "#a4ecfc", "#95ddfb", "#8bcefa", "#86c0fa", "#81b1f9", "#7ea2f8", "#7d94f8", "#7d86f7", "#7e77f7",
         "#8068f2", "#855bf6", "#894df5", "#8f40f6", "#9536f6", "#9c2cf6", "#a626f6"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frame")
    ap.add_argument("--fields", default="basal speed,basal T,water sheet,melt rate")
    ap.add_argument("--x", type=float, nargs=2, default=None)
    ap.add_argument("--vmax", type=float, default=100.0)
    ap.add_argument("--bedT-min", type=float, default=None, help="lowest basal T - Tm shown (K; default: 2nd percentile)")
    ap.add_argument("--hw-max", type=float, default=None)
    ap.add_argument("--melt-max", type=float, default=None)
    ap.add_argument("--no-streamlines", action="store_true")
    ap.add_argument("--zs-bands", type=int, default=20, help="surface elevation: colours in this many bands")
    ap.add_argument("--sheet-every", type=int, default=2, help="draw every N-th sheet flow line (default 2)")
    ap.add_argument("--sheet-arrow-km", type=float, default=25.0, help="an arrowhead every this many km along each drawn sheet flow line (0 = none)")
    ap.add_argument("--fs-ssa", action="store_true", help="draw the full-Stokes | SSA boundary too")
    ap.add_argument("--width", type=float, default=6.5)
    ap.add_argument("--out-dir", default="~/Downloads/strip_figs")
    ap.add_argument("--name", default=None)
    ap.add_argument("--open", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args()

    z = np.load(a.frame)
    t = float(z["t"])
    gx, gy = z["gx"], z["gy"]
    maps = {k[5:]: z[k] for k in z.files if k.startswith("map::")}
    lines = {k[8:]: (z[k], z["line_y::" + k[8:]]) for k in z.files if k.startswith("line_x::")}
    fields = [f.strip() for f in a.fields.split(",") if f.strip() in maps]
    missing = [f.strip() for f in a.fields.split(",") if f.strip() and f.strip() not in maps]
    if missing:
        print(f"not in the file (left out): {', '.join(missing)}; available: {', '.join(maps)}")
    if not fields:
        raise SystemExit("no field to plot")
    sel = np.ones(len(gx), bool) if a.x is None else (gx >= a.x[0]) & (gx <= a.x[1])
    gx = gx[sel]
    x0, x1 = float(gx[0]), float(gx[-1])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                         "ytick.right": True, "axes.linewidth": 0.6, "savefig.dpi": 300})
    n = len(fields)
    plot_w = a.width - 1.3                                         # room for the y label and the colour bars
    pan_h = plot_w * (gy[-1] - gy[0]) / (x1 - x0)
    # no sharex: with shared axes matplotlib may keep the equal aspect by stretching the data limits instead of the box
    fig, axs = plt.subplots(n, 1, figsize=(a.width, n * (pan_h + 0.32) + 0.45), constrained_layout=True)
    axs = np.atleast_1d(axs)
    speed_cm = LinearSegmentedColormap.from_list("speed", SPEED)

    def style(name, v):
        fin = v[np.isfinite(v)]
        if name in ("basal speed", "surface speed"):
            return speed_cm, Normalize(0, a.vmax), f"{name} (m yr$^{{-1}}$)", "max"
        if name == "basal T":
            lo = a.bedT_min if a.bedT_min is not None else float(np.percentile(fin - TM, 2)) if fin.size else -2
            return plt.get_cmap("RdYlBu_r"), Normalize(lo, 0.0), r"$T_b - T_m$ (K)", "min"
        if name == "water sheet":
            hi = a.hw_max if a.hw_max else (float(np.percentile(fin[fin > 0], 99)) if (fin > 0).any() else 1e-3)
            return plt.get_cmap("Blues"), Normalize(0, hi), "sheet thickness (m)", "max"
        if name == "melt rate":
            if a.melt_max:
                m = a.melt_max
            else:
                m = float(np.percentile(np.abs(fin[fin != 0]), 98)) if (fin != 0).any() else 1e-3
            return plt.get_cmap("RdBu"), TwoSlopeNorm(0.0, -m, m), r"melt rate (m yr$^{-1}$)", "both"
        if name == "surface elevation":
            return plt.get_cmap("viridis", a.zs_bands), Normalize(float(fin.min()), float(fin.max())), r"$z_s$ (m)", "neither"
        if name == "surface anomaly":
            m = float(np.percentile(np.abs(fin), 99)) if fin.size else 1.0
            return plt.get_cmap("RdBu_r"), TwoSlopeNorm(0.0, -m, m), r"$z_s - \langle z_s\rangle_y$ (m)", "both"
        if name == "cold / temperate bed":
            return LinearSegmentedColormap.from_list("ct", ["#2c7bb6", "#bdbdbd", "#d7191c"]), Normalize(-1.5, 1.5), \
                "cold | floating | temperate", "neither"
        return plt.get_cmap("viridis"), Normalize(float(fin.min()), float(fin.max())), name, "neither"

    def sheet_lines(ax, lx, ly, col="#e07b00"):
        """every --sheet-every-th flow line (traced upstream to downstream), with arrowheads every --sheet-arrow-km along it"""
        brk = np.where(~np.isfinite(lx) | ~np.isfinite(ly))[0]
        starts = np.r_[0, brk + 1]
        ends = np.r_[brk, len(lx)]
        segs = [(lx[s_:e_], ly[s_:e_]) for s_, e_ in zip(starts, ends) if e_ - s_ > 1]
        for q, (sx, sy) in enumerate(segs):
            if q % max(a.sheet_every, 1):
                continue
            inw = (sx >= x0) & (sx <= x1)
            if inw.sum() < 2:
                continue
            ax.plot(sx, sy, color=col, lw=0.45, alpha=0.9, zorder=3)
            if a.sheet_arrow_km <= 0:
                continue
            ds = np.hypot(np.diff(sx), np.diff(sy))
            ds = np.where(ds > 5.0, 0.0, ds)                 # a jump across the periodic seam is not a length
            s_ = np.r_[0.0, np.cumsum(ds)]
            for sa in np.arange(0.5 * a.sheet_arrow_km, s_[-1], a.sheet_arrow_km):
                j = int(np.searchsorted(s_, sa))
                if j < 1 or j >= len(sx) or ds[j - 1] == 0:
                    continue
                if not (x0 <= sx[j] <= x1):
                    continue
                ax.annotate("", xy=(sx[j], sy[j]), xytext=(sx[j - 1], sy[j - 1]),
                            arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", color=col, lw=0.45,
                                            mutation_scale=6, shrinkA=0, shrinkB=0), zorder=4)

    def draw_lines(ax, names, **kw):
        for nm in names:
            if nm in lines:
                lx, ly = lines[nm]
                ax.plot(lx, ly, **kw)

    for i, (ax, name) in enumerate(zip(axs, fields)):
        v = np.asarray(maps[name], float)[:, sel]
        if name == "basal T":
            v = v - TM
        cm, nm, lab, ext = style(name, v + (TM if name == "basal T" else 0))
        if name == "basal T":
            v = np.minimum(v, 0.0)
        pc = ax.pcolormesh(gx, gy, v, cmap=cm, norm=nm, shading="nearest", rasterized=True)
        if not a.no_streamlines and name in ("basal speed", "surface speed"):
            draw_lines(ax, ["streamlines"], color="white", lw=0.35, alpha=0.8)
        if name == "water sheet" and "sheet flow" in lines:
            sheet_lines(ax, *lines["sheet flow"])
        draw_lines(ax, ["cold/temperate"], color="#d01c8b", lw=0.7)
        draw_lines(ax, ["grounding line"], color="#e41a1c", lw=0.9)
        if a.fs_ssa:
            draw_lines(ax, ["FS | SSA"], color="#7b3294", lw=0.6, ls="--")
        ax.set_xlim(x0, x1)
        ax.set_ylim(gy[0], gy[-1])
        ax.set_aspect("equal", adjustable="box")          # true aspect: 1 km in x = 1 km in y, the box adapts
        if i < n - 1:
            ax.tick_params(labelbottom=False)
        ax.set_ylabel(r"$y$ (km)")
        title = rf"$\bf{{({chr(97 + i)})}}$  {name}" + (rf",  $t = {t / 1e3:.1f}$ kyr" if i == 0 else "")
        ax.set_title(title, loc="left", fontsize=9, pad=2)
        cb = fig.colorbar(pc, ax=ax, pad=0.01, aspect=8, fraction=0.04, extend=ext)
        cb.set_label(lab, fontsize=8)
        cb.ax.tick_params(direction="in", labelsize=7)
        cb.outline.set_linewidth(0.6)
    axs[-1].set_xlabel(r"$x$ (km)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="#e41a1c", lw=0.9, label="grounding line"),
         Line2D([], [], color="#d01c8b", lw=0.7, label="cold/temperate boundary")]
    if not a.no_streamlines and any(f in ("basal speed", "surface speed") for f in fields):
        h.append(Line2D([], [], color="0.55", lw=0.5, label="basal streamlines (white)"))
    if "water sheet" in fields and "sheet flow" in lines:
        h.append(Line2D([], [], color="#e07b00", lw=0.6, marker=">", ms=3, label="sheet flow"))
    if a.fs_ssa:
        h.append(Line2D([], [], color="#7b3294", lw=0.6, ls="--", label="full-Stokes | SSA"))
    fig.legend(handles=h, loc="outside lower center", ncol=min(len(h), 4), frameon=False, fontsize=7.5)
    fig.canvas.draw()                                         # check the true aspect on the drawn page
    for ax, name in zip(axs, fields):
        bb = ax.get_window_extent()
        (xa, xb), (ya, yb) = ax.get_xlim(), ax.get_ylim()
        r = (bb.width / (xb - xa)) / (bb.height / (yb - ya))
        print(f"{name}: {xb - xa:.0f} x {yb - ya:.0f} km, drawn {bb.width / fig.dpi:.2f} x {bb.height / fig.dpi:.2f} in, "
              f"x/y scale ratio {r:.3f} (1 = true aspect)")
    out_dir = os.path.expanduser(a.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    name = a.name or f"strip_t{t:.0f}"
    for ext in ("pdf", "png"):
        p = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(p, bbox_inches="tight")
        print(f"-> {p}")
    if a.open:
        import subprocess
        import sys
        if sys.platform == "darwin":
            subprocess.run(["open", os.path.join(out_dir, f"{name}.pdf")], check=False)


if __name__ == "__main__":
    main()
