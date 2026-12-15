#!/usr/bin/env python3
"""Publication figure (matplotlib) of the lowest flowline family of 3D-strip Arnoldi runs: growth rate sigma against the spanwise wavenumber
k, one series per run, each with its own fit (as plots/plot_mode_branch.py: the family with the fewest nodes along the flow, the highest mode
at each k, a smoothing spline through the converged points and within the errors of the others; FIT=poly DEG=3 for a polynomial) and its
maximum (star). Filled symbols = converged, open = not.

    python3 plots/plot_mode_branch_mpl.py /tmp/modes3d/Z0400w300n100s5h1g1_d01489.csv /tmp/modes3d/Z0400w300n100s5h1g1_d01489_family.csv
            [--others] [--diffusion] [--names "A;B"] [--out-dir DIR] [--name NAME]

--others: the modes of the other families as small grey points; --diffusion: the bedrock-conduction line -kappa k^2 (default off);
--names: legend names, ;-separated (default from the file names). Error bars: sigma_err of the table (the Arnoldi residual / (|mu| T));
ERRSCALE=n enlarges them (they are tiny for converged modes). Env: NODES=k (the family), CONVONLY=1, FIT, DEG, FITFLOOR as plot_mode_branch.py.
-> DIR/NAME.pdf and .png (default ~/Downloads/mode_figs/mode_branch).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("NO_K0", "1")                       # the kx = 0 (2D) modes have no place here
import plot_mode_branch as pmb  # noqa: E402


def fit_curve(k, s, conv, err):
    rng_ = max(float(np.ptp(s)), 1e-12)
    floor_ = pmb.FITFLOOR * rng_
    ee = np.where(conv, floor_, np.where(np.isfinite(err), np.maximum(err, floor_), 0.1 * rng_))
    if pmb.FIT == "poly" and len(np.unique(np.round(k, 9))) > pmb.DEG:
        c = np.polyfit(k, s, pmb.DEG, w=1.0 / ee)
        return (lambda t: np.polyval(c, t)), f"degree {pmb.DEG} fit"
    if pmb.FIT != "poly" and len(k) >= 3:
        from scipy.interpolate import UnivariateSpline
        sp = UnivariateSpline(k, s, w=1.0 / ee, k=min(3, len(k) - 1), s=float(len(k)))
        return sp, "spline"
    return None, ""


def main():
    a = sys.argv[1:]

    def opt(name, default=None):
        if name in a:
            i = a.index(name)
            v = a[i + 1]
            del a[i:i + 2]
            return v
        return default
    out_dir = os.path.expanduser(opt("--out-dir", "~/Downloads/mode_figs"))
    name = opt("--name", "mode_branch")
    names = opt("--names")
    others, nodiff = "--others" in a, "--diffusion" not in a          # the bedrock-conduction line only with --diffusion
    files = [s for s in a if s.endswith(".csv")]
    if not files:
        raise SystemExit(__doc__)
    allm = os.environ.get("CONVONLY") != "1"
    D = [pmb.load_table(f) for f in files]
    for d in D:
        d["usable"] = np.isfinite(d["k"]) & (d["k"] > 0) & (d["conv"] | allm)
    K = int(os.environ["NODES"]) if "NODES" in os.environ else min(int(d["nodes"][d["usable"]].min()) for d in D)
    if names:
        for d, nm in zip(D, names.split(";")):
            d["name"] = nm
    else:
        for d in D:
            d["name"] = d["name"].replace(", projected on the lowest family", ", projected onto the lowest flowline family")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True,
                         "axes.linewidth": 0.6, "savefig.dpi": 300})
    fig, ax = plt.subplots(figsize=(5.0, 3.8), constrained_layout=True)
    STY = [("#1f5fbf", "o", "-"), ("#d95f02", "s", "--"), ("#2e8b57", "D", "-.")]
    kmax_all = 0.0
    ypts = []                                                   # the points and fits (not the error bars) set the lower limit
    for di, d in enumerate(D):
        col, mk, ls = STY[di % len(STY)]
        zb = 2.0 + 2.0 * (len(D) - di)                          # the first run's points in front of the later ones
        k, sig, conv, nodes = d["k"], d["sig"] * 1e3, d["conv"], d["nodes"]
        err = np.asarray(d["err"], float) * 1e3
        pick = d["usable"] & (nodes == K)
        if others:
            o = d["usable"] & ~pick
            ax.plot(k[o], sig[o], mk, ms=2.5, color="0.75", mec="none", zorder=1)
        best = {}
        for i in np.where(pick)[0]:
            q = round(float(k[i]), 7)
            if q not in best or sig[i] > sig[best[q]]:
                best[q] = i
        idx = np.array(sorted(best.values(), key=lambda i: k[i]), int)
        if not len(idx):
            print(f"{d['name']}: no mode of the {K}-node family")
            continue
        kk, ss, cc = k[idx], sig[idx], conv[idx]
        ypts += list(ss)
        kmax_all = max(kmax_all, float(kk.max()))
        fx, fname = fit_curve(kk, ss, cc, err[idx])
        if fx is not None:
            xf = np.linspace(kk.min(), kk.max(), 600)
            yf = fx(xf)
            j = int(np.argmax(yf))
            ax.plot(xf, yf, ls, color=col, lw=1.1, zorder=zb)
            ax.plot(xf[j], yf[j], "*", ms=9, color=col, mec="k", mew=0.4, zorder=zb + 1.5)
            print(f"{d['name']}: {fname} maximum at k = {xf[j]:.4f} rad/km (wavelength {2 * np.pi / xf[j]:.1f} km), "
                  f"sigma = {yf[j]:+.4f} /kyr (e-folding {1 / yf[j]:.2f} kyr)" if yf[j] > 0 else
                  f"{d['name']}: {fname} maximum at k = {xf[j]:.4f} rad/km, sigma = {yf[j]:+.4f} /kyr")
        eb = np.where(np.isfinite(err[idx]), err[idx], 0.0) * pmb.ERRSCALE        # sigma_err = Arnoldi residual / (|mu| T), x ERRSCALE
        ax.errorbar(kk, ss, yerr=eb, fmt="none", ecolor=col, elinewidth=0.7, capsize=2.0, capthick=0.7, zorder=zb + 0.5)
        if not np.any(eb > 0):
            print(f"{d['name']}: no error estimates in the table (sigma_err): no bars")
        else:
            print(f"{d['name']}: error bars up to {eb.max():.3g} /kyr" + (f" (x {pmb.ERRSCALE:g})" if pmb.ERRSCALE != 1 else ""))
        ax.plot(kk[cc], ss[cc], mk, ms=4.5, color=col, mec="k", mew=0.4, zorder=zb + 1, label=d["name"])
        if (~cc).any():
            ax.plot(kk[~cc], ss[~cc], mk, ms=4.5, mfc="white", mec=col, mew=0.9, zorder=zb + 1,
                    label=None if cc.any() else d["name"])
        print(f"{d['name']}: {len(idx)} modes of the {K}-node family ({int(cc.sum())} converged)")
    if not nodiff and kmax_all > 0:
        kd = np.linspace(0.0, kmax_all * 1.05, 200)
        ax.plot(kd, -pmb.KAPPA_ROCK * (kd * 1e-3) ** 2 * 1e3, ":", color="k", lw=0.8,
                label=r"bedrock conduction, $-\kappa k^2$")
    ax.axhline(0, color="0.5", lw=0.5, zorder=0)
    if ypts:                                                    # the bottom just below the lowest point (an error bar may run off the plot)
        lo, hi = min(ypts), max(ypts)
        ax.set_ylim(bottom=lo - 0.06 * (hi - lo))
    ax.set_xlim(0, kmax_all * 1.05)
    ax.set_xlabel(r"spanwise wavenumber $k$ (rad km$^{-1}$)")
    ax.set_ylabel(r"growth rate $\sigma$ (kyr$^{-1}$)")
    top = ax.secondary_xaxis("top", functions=(lambda v: 2 * np.pi / np.maximum(v, 1e-9), lambda v: 2 * np.pi / np.maximum(v, 1e-9)))
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    wl = [v for v in (30, 40, 50, 70, 100, 150, 200, 300, 500) if 2 * np.pi / v <= kmax_all * 1.05]
    top.xaxis.set_major_locator(FixedLocator(wl))
    top.xaxis.set_major_formatter(FixedFormatter([str(v) for v in wl]))
    top.xaxis.set_minor_locator(NullLocator())
    top.set_xlabel("wavelength (km)")
    top.tick_params(direction="in")
    # a legend entry for the open symbols, if any
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    if any((~d["conv"][d["usable"]]).any() for d in D):
        h += [Line2D([], [], marker="o", ls="none", mfc="white", mec="0.3", ms=4.5), Line2D([], [], marker="*", ls="none", color="0.3", ms=8)]
        l += ["not converged (open)", "fit maximum"]
    else:
        h += [Line2D([], [], marker="*", ls="none", color="0.3", ms=8)]
        l += ["fit maximum"]
    fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False, fontsize=7.5, columnspacing=1.5, handletextpad=0.4)
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(p, bbox_inches="tight")
        print(f"-> {p}")


if __name__ == "__main__":
    main()
