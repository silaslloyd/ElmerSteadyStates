#!/usr/bin/env python3
"""Publication figures (matplotlib) of example steady states at one surface temperature: all their ice-surface profiles Zs(x) on one
figure, all their bed temperatures T_b(x) (the ice base) on another. One line per state.

    python3 plots/tsurf_example_figs.py LABEL=STATE.npz [LABEL=STATE.npz ...] [--out-dir DIR] [--name PREFIX]
                                        [--width IN] [--height IN] [--xmax-bed KM]

LABEL: cons_hydro | cons_mid | cons_thermal | inc_hydro | inc_thermal (the picks of jobs/tsurf_examples.py; they set the colour,
line style and legend text) or any other text (drawn grey). Writes DIR/PREFIX_surface.pdf/.png and DIR/PREFIX_bed_temperature.pdf/.png
(default DIR: ~/Downloads, PREFIX: tsurf<Tsurf>). Each state's temperate head (x = x_gl - d) is marked on its bed-temperature line.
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
    "cons_mid": ("consistent, inside the window", "#4daf4a", "--", 1),
    "cons_thermal": ("consistent, near the thermal edge", "#00441b", "-.", 2),
    "inc_hydro": ("hydrologically inconsistent", "#e08214", (0, (1.2, 1.2)), 3),
    "inc_thermal": ("thermally inconsistent", "#c51b1b", (0, (4, 1.5, 1, 1.5)), 4),
}


def main():
    a = sys.argv[1:]
    opts = {"--out-dir": os.path.expanduser("~/Downloads"), "--name": None, "--width": "6.5", "--height": "2.6", "--xmax-bed": None}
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
        extra = f" ($d$ = {d:.0f} km)" if d is not None else ""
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
    ax.legend(loc="lower left")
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
        d, xg = it[2], it[3]
        if d is not None and xg is not None:                 # the temperate head on this state's line
            hx = xg - d
            ax.plot([hx], [np.interp(hx, x, tb - T0)], marker="o", ms=3.5, mfc="white", mec=col, mew=1.0, ls="none", zorder=5)
    ax.axhline(0.0, color="0.6", lw=0.6, ls=":", zorder=0)
    ax.set_xlabel(r"$x$ (km)")
    ax.set_ylabel(r"bed temperature $T_b - T_m$ (K)")
    xm = float(opts["--xmax-bed"]) if opts["--xmax-bed"] else (xgl if xgl is not None else max(it[5][0].max() for it in items))
    ax.set_xlim(0, xm)
    ax.minorticks_on()
    ax.legend(loc="lower right")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(opts["--out-dir"], f"{name}_bed_temperature.{ext}"))
    plt.close(fig)
    print(f"-> {opts['--out-dir']}/{name}_surface.pdf/.png, {name}_bed_temperature.pdf/.png "
          f"(Tsurf {ts:.2f} K; open circles: temperate heads)")


if __name__ == "__main__":
    main()
