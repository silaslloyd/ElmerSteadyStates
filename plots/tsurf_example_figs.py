#!/usr/bin/env python3
"""Publication figures (matplotlib) of example steady states at one surface temperature: all their ice-surface profiles Zs(x) on one
figure, all their bed temperatures T_b(x) (the ice base) on another. One line per state.

    python3 plots/tsurf_example_figs.py LABEL=STATE.npz [LABEL=STATE.npz ...] [--out-dir DIR] [--name PREFIX]
                                        [--width IN] [--height IN] [--xmax-bed KM] [--inset-km KM] [--inset-loc X,Y,W,H]

LABEL: cons_hydro | cons_mid | cons_thermal | inc_hydro | inc_thermal (the picks of jobs/tsurf_examples.py; they set the colour,
line style and legend text) or any other text (drawn grey). Writes DIR/PREFIX_surface.pdf/.png and DIR/PREFIX_bed_temperature.pdf/.png
(default DIR: ~/Downloads, PREFIX: tsurf<Tsurf>). The bed-temperature figure has an inset zoomed on the thermally inconsistent state's
cold / temperate transition (x = x_gl - d, +- --inset-km, default 0.5 km; --inset-km 0: none; --inset-loc: its box in axes fractions).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from sweep_profiles import one  # noqa: E402

T0 = 273.15
STYLE = {   # label: (legend text, colour, line style, order)
    "cons_hydro": ("consistent, near the hydrological edge", "#1b7837", "-", 0),
    "cons_mid": ("consistent", "#4daf4a", "--", 1),
    "cons_thermal": ("consistent, near the thermal edge", "#00441b", "-.", 2),
    "inc_hydro": ("hydrologically inconsistent", "#e08214", (0, (1.2, 1.2)), 3),
    "inc_thermal": ("thermally inconsistent", "#c51b1b", (0, (4, 1.5, 1, 1.5)), 4),
}


def main():
    a = sys.argv[1:]
    opts = {"--out-dir": os.path.expanduser("~/Downloads"), "--name": None, "--width": "6.5", "--height": "2.6", "--xmax-bed": None,
            "--inset-km": "0.5", "--inset-loc": "0.74,0.08,0.22,0.42"}
    for k in list(opts):
        if k in a:
            i = a.index(k); opts[k] = a[i + 1]; del a[i:i + 2]
    items = []
    for arg in a:
        if "=" not in arg:
            sys.exit(__doc__)
        lab, path = arg.split("=", 1)
        d, xgl, surf, bed = one(path)[:4]
        with np.load(path) as z:
            ts = float(z["p"])
        items.append((lab, path, d, xgl, surf, bed, ts))
    if not items:
        sys.exit(__doc__)
    items.sort(key=lambda it: STYLE.get(it[0], ("", "", "", 9))[3])
    ts = items[0][6]
    name = opts["--name"] or f"tsurf{ts:.2f}"
    os.makedirs(opts["--out-dir"], exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "lines.linewidth": 1.2, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
    W, H = float(opts["--width"]), float(opts["--height"])

    def lab_of(it):
        lab, _, d, xgl = it[:4]
        txt, col, ls, _ = STYLE.get(lab, (lab, "0.5", "-", 9))
        extra = f", $d$ = {d:.0f} km" if d is not None else ""
        return txt + extra, col, ls

    # --- surface
    fig, ax = plt.subplots(figsize=(W, H))
    for it in items:
        txt, col, ls = lab_of(it)
        x, zs = it[4]
        ax.plot(x, zs, color=col, ls=ls, label=txt)
    xgl = next((it[3] for it in items if it[3] is not None), None)
    if xgl is not None:
        ax.axvline(xgl, color="0.6", lw=0.6, ls=":", zorder=0)
        ax.annotate("grounding line", (xgl, ax.get_ylim()[1]), xytext=(-3, -3), textcoords="offset points", ha="right", va="top",
                    fontsize=7, color="0.4")
    ax.set_xlabel(r"$x$ (km)")
    ax.set_ylabel(r"surface elevation $z_s$ (m)")
    ax.set_xlim(0, max(it[4][0].max() for it in items))
    ax.minorticks_on()
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=len(items), handlelength=2.6, columnspacing=1.2)
    spread = max(np.ptp(np.vstack([np.interp(items[0][4][0], it[4][0], it[4][1]) for it in items]), axis=0)) if len(items) > 1 else 0.0
    print(f"surface: largest difference between the states {spread:.1f} m")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(opts["--out-dir"], f"{name}_surface.{ext}"))
    plt.close(fig)

    # --- bed temperature
    fig, ax = plt.subplots(figsize=(W, H))
    for it in items:
        txt, col, ls = lab_of(it)
        x, tb = it[5]
        ax.plot(x, tb - T0, color=col, ls=ls, label=txt)
    ax.axhline(0.0, color="0.6", lw=0.6, ls=":", zorder=0)
    ax.set_xlabel(r"$x$ (km)")
    ax.set_ylabel(r"bed temperature $T_b - T_m$ (K)")
    xm = float(opts["--xmax-bed"]) if opts["--xmax-bed"] else (xgl if xgl is not None else max(it[5][0].max() for it in items))
    ax.set_xlim(0, xm)
    ax.minorticks_on()
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=len(items), handlelength=2.6, columnspacing=1.2)
    # inset: the thermally inconsistent state's bed temperature right at its cold / temperate transition (x = x_gl - d), where the
    # cold bed ends above melting; +-inset-km around it, every state's line drawn, the y range from that state's values in the window
    thr = next((it for it in items if it[0] == "inc_thermal"), None)
    if thr is not None and thr[2] is not None and thr[3] is not None and float(opts["--inset-km"]) > 0:
        hx, w = thr[3] - thr[2], float(opts["--inset-km"])
        x0, x1 = hx - w, hx + w
        bx = [float(v) for v in opts["--inset-loc"].split(",")]
        ins = ax.inset_axes(bx)
        for it in items:
            txt, col, ls = lab_of(it)
            x, tb = it[5]
            m = (x >= x0 - w) & (x <= x1 + w)
            ins.plot(x[m], tb[m] - T0, color=col, ls=ls, lw=1.0)
        x, tb = thr[5]
        m = (x >= x0) & (x <= x1)
        if m.any():
            lo_, hi_ = float(np.min(tb[m] - T0)), float(np.max(tb[m] - T0))
            pad = 0.15 * max(hi_ - lo_, 1e-3)
            ins.set_ylim(lo_ - pad, hi_ + pad)
            print(f"inset: x {x0:.2f} .. {x1:.2f} km; thermally inconsistent T_b - T_m {lo_:.4f} .. {hi_:.4f} K there "
                  f"(max above melting on the cold bed: {max(0.0, float(np.max(np.where(x < hx, tb - T0, -np.inf)))):.4f} K)")
        ins.set_xlim(x0, x1)
        ins.axhline(0.0, color="0.6", lw=0.5, ls=":", zorder=0)
        ins.axvline(hx, color="0.6", lw=0.5, ls="--", zorder=0)
        right_side = bx[0] + 0.5 * bx[2] > 0.5                # tick labels on the side away from the main y axis
        ins.tick_params(labelsize=6.5, length=2, labelleft=right_side, labelright=not right_side)
        ins.minorticks_on()
        from matplotlib.ticker import MaxNLocator
        ins.xaxis.set_major_locator(MaxNLocator(3))
        ins.yaxis.set_major_locator(MaxNLocator(3))
        ins.set_facecolor("white")

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(opts["--out-dir"], f"{name}_bed_temperature.{ext}"))
    plt.close(fig)
    print(f"-> {opts['--out-dir']}/{name}_surface.pdf/.png, {name}_bed_temperature.pdf/.png "
          f"(Tsurf {ts:.2f} K)")


if __name__ == "__main__":
    main()
