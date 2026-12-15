#!/usr/bin/env python3
"""Steady states of the infinite slab with subtemperate sliding (the slab LSA document, section 1): bed temperature T_b against
surface temperature T_s, with the fold.

Uniform slab of thickness s0 on slope theta, Newtonian ice, linear subtemperate sliding u_b = tau_b / C exp((T_b - T_m) / delta),
no strain heating, no advection (w = 0, d/dx = 0): the ice temperature is linear, T = T_s + (T_b - T_s)(1 - z / s0), and the basal
energy balance k (T_b - T_s) / s0 = q_geo + tau_b^2 / C exp((T_b - T_m) / delta), tau_b = rho g s0 sin(theta), gives T_s(T_b)
explicitly; the curve is drawn parametrically in T_b <= T_m. Fold: dT_s/dT_b = 0, i.e. (s0 / k)(tau_b^2 / (C delta)) exp((T_b - T_m) / delta) = 1.

Defaults: the Elmer model's parameters (case/parameters.lua): k 2.1 W/m/K, rho 920, g 9.81, C = fcoeff 2.965e-4 MPa yr/m,
delta = 0.15 K, q_geo 4.91 mW/m^2; slab s0 = 1069 m (the model's z scale), sin(theta) = 1e-3.

    python3 plots/slab_steady_states.py [--s0 1069] [--sin 1e-3] [--C 2.965e-4] [--delta 0.15] [--qgeo 4.91e-3] [--k 2.1]
                                        [--span 6 (K below melting drawn)] [--arrows 9 (columns of stability arrows; 0 = none)] [--out-dir DIR] [--name slab_steady_states]
"""
import os
import sys

import numpy as np

YR = 365.25 * 86400.0


def phase_arrows(ax, Ts_of, Tbf, Tm, lo, Ts_melt, Ts_fold, n, fold):
    """the direction a bed-temperature perturbation moves at fixed T_s (the sign of the net basal heating, i.e. of the
    uniform mode's growth): n columns of arrows, one per segment between the branches. dT_b/dt > 0 (net heating) where
    Ts_of(T_b) < T_s: below the lower branch and above the upper one; < 0 between them; > 0 everywhere past the fold."""
    from scipy.optimize import brentq
    x0 = Ts_of(lo)
    cols = np.linspace(x0, Ts_fold + 0.12 * (Ts_fold - x0), n + 2)[1:-1]     # the last column past the fold
    col = "#2b6cb0"
    for xs in cols:
        brk = [lo]
        if fold and xs < Ts_fold:
            if Ts_of(lo) < xs:                                         # the lower branch crosses this column
                brk.append(brentq(lambda t: Ts_of(t) - xs, lo, Tbf))
            if xs > Ts_melt:                                           # the upper branch crosses it below T_m
                brk.append(brentq(lambda t: Ts_of(t) - xs, Tbf, Tm))
        brk.append(Tm)
        for j in range(len(brk) - 1):
            a, b = brk[j], brk[j + 1]
            mid = 0.5 * (a + b)
            up = Ts_of(mid) < xs                                       # net basal heating q + tau u - k (T_b - T_s)/s0 > 0: the bed warms
            h = b - a
            if h < 0.06 * (Tm - lo):
                continue
            y0, y1 = (a + 0.25 * h, b - 0.25 * h) if up else (b - 0.25 * h, a + 0.25 * h)
            ax.annotate("", xy=(xs, y1), xytext=(xs, y0),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.2", color=col, lw=0.8,
                                        mutation_scale=7, shrinkA=0, shrinkB=0), zorder=2)
    ax.plot([], [], color=col, lw=0.8, marker=r"$\uparrow$", ms=7, ls="none", label=r"$\mathrm{d}T_b/\mathrm{d}t$ at fixed $T_s$")


def main():
    a = sys.argv[1:]

    def opt(name, default, conv=float):
        if name in a:
            i = a.index(name)
            v = conv(a[i + 1])
            del a[i:i + 2]
            return v
        return default
    s0 = opt("--s0", 1069.0)
    sn = opt("--sin", 1e-3)
    C = opt("--C", 2.965e-4) * 1e6 * YR             # MPa yr/m -> Pa s/m
    dl = opt("--delta", 0.15)
    q = opt("--qgeo", 4.91e-3)
    k = opt("--k", 2.1)
    rho, g, Tm = 920.0, 9.81, 273.15
    out_dir = os.path.expanduser(opt("--out-dir", ".", str))
    name = opt("--name", "slab_steady_states", str)
    opt_span = opt("--span", 6.0)
    arrows = int(opt("--arrows", 9))

    tau = rho * g * s0 * sn
    H = tau ** 2 / C                                   # frictional heating at the melting point (W/m^2)
    Ts_of = lambda Tb: Tb - s0 / k * (q + H * np.exp((Tb - Tm) / dl))   # noqa: E731
    xf = dl * np.log(k * dl / (s0 * H))                # T_b - T_m at the fold
    Tbf = Tm + xf
    Tsf = Ts_of(Tbf)
    Ts_melt = Ts_of(Tm)
    print(f"tau_b = {tau / 1e3:.2f} kPa, sliding speed at T_m {tau / C * YR:.1f} m/yr, heating at T_m {H * 1e3:.2f} mW/m^2 "
          f"(geothermal {q * 1e3:.2f} mW/m^2)")
    if xf >= 0:
        print("no fold below the melting point (the heating is too weak): the curve is single-valued up to T_m")
    else:
        print(f"fold: T_s = {Tsf:.3f} K, T_b = {Tbf:.3f} K ({xf:+.3f} K from melting); the upper branch reaches T_m at T_s = {Ts_melt:.3f} K: "
              f"two subtemperate steady states for {Ts_melt:.2f} < T_s < {Tsf:.2f} K")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                         "ytick.right": True, "axes.linewidth": 0.6, "savefig.dpi": 300})
    fig, ax = plt.subplots(figsize=(4.5, 3.6), constrained_layout=True)
    lo = Tm - opt_span                                 # the lowest bed temperature drawn (--span K below melting, default 6)
    if xf < 0:
        Tb1 = np.linspace(lo, Tbf, 600)
        Tb2 = np.linspace(Tbf, Tm, 300)
        ax.plot(Ts_of(Tb1), Tb1, "-", color="k", lw=1.2, label="stable (lower branch)")
        ax.plot(Ts_of(Tb2), Tb2, "--", color="k", lw=1.2, label="unstable (upper branch)")
        ax.plot([Tsf], [Tbf], "o", ms=4, color="#d62728", zorder=3)
        ax.annotate("fold", (Tsf, Tbf), xytext=(6, -10), textcoords="offset points", fontsize=8, color="#d62728")
        ax.axvspan(Ts_melt, Tsf, color="0.92", lw=0, zorder=0, label="two subtemperate states")
    else:
        Tb1 = np.linspace(lo, Tm, 600)
        ax.plot(Ts_of(Tb1), Tb1, "-", color="k", lw=1.2)
    ax.axhline(Tm, color="0.4", lw=0.7, ls=":")
    if arrows > 0:
        phase_arrows(ax, Ts_of, Tbf if xf < 0 else Tm, Tm, lo, Ts_melt, max(Tsf, Ts_melt), arrows, xf < 0)

    ax.set_xlabel(r"surface temperature $T_s$ (K)")
    ax.set_ylabel(r"bed temperature $T_b$ (K)")
    x0, x1 = min(Ts_of(lo), Ts_melt), max(Tsf, Ts_melt)
    x0 -= 0.04 * (x1 - x0)
    ax.set_xlim(x0, x1 + 0.16 * (x1 - x0))
    ax.set_ylim(lo, Tm + 0.06 * (Tm - lo))
    ax.text(x1 + 0.15 * (x1 - x0), Tm, r"$T_m$", va="bottom", ha="right", fontsize=8, color="0.3")
    h_, l_ = ax.get_legend_handles_labels()
    fig.legend(h_, l_, loc="outside lower center", ncol=2, frameon=False, fontsize=7.5, columnspacing=1.2)
    ax.set_title(rf"$s_0 = {s0:g}$ m, $\sin\theta = {sn:g}$, $\delta = {dl:g}$ K", loc="left", fontsize=8, pad=3)
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(p, bbox_inches="tight")
        print(f"-> {p}")


if __name__ == "__main__":
    main()
