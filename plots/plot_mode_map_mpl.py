#!/usr/bin/env python3
"""Publication figure (matplotlib) of the 3D-strip growth-rate map: the modes' along-flow nodes (x, log) against their spanwise
wavenumber k (y, log), coloured by the growth rate sigma, linearly interpolated over everything the modes enclose (their convex hull,
in log-log space; a Delaunay triangulation of the points).

    python3 plots/plot_mode_map_mpl.py /tmp/modes3d/Z0400n100s5h1g1_d01489.csv [/tmp/modes3d/Z0400w300n100s5h1g1_d01489.csv]
            [--all] [--with-k0] [--labels] [--out-dir DIR] [--name NAME]

The tables are the ones stability_modes.sh (D3=1 BRANCH=1) fetches; several runs form one dataset (plot_mode_map.load_tables).
Default: only the converged modes and no kx = 0 (2D) modes (--all: the unconverged too; --with-k0: the n = 0 modes kept, but they
have no place on a log k axis and are dropped from the map anyway). --labels: each point's mode number (w<j>: the 300 km strip).
-> DIR/NAME.pdf and .png (default ~/Downloads/mode_figs/mode_growth_map).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    a = sys.argv[1:]

    def opt(name, default=None):
        if name in a:
            k = a.index(name)
            v = a[k + 1]
            del a[k:k + 2]
            return v
        return default
    out_dir = os.path.expanduser(opt("--out-dir", "~/Downloads/mode_figs"))
    name = opt("--name", "mode_growth_map")
    allm, labels = "--all" in a, "--labels" in a
    with_k0 = "--with-k0" in a
    a = [s for s in a if s not in ("--all", "--labels", "--with-k0")]
    if not a:
        raise SystemExit(__doc__)
    if not allm:
        os.environ["CONV_ONLY"] = "1"
    if not with_k0:
        os.environ["NO_K0"] = "1"
    from plot_mode_map import label, load_tables
    T, _, _ = load_tables(a)
    ids, nsp, lam, sig, conv, nodes = (T["mode"].astype(int), T["n"], T["wavelength_km"], T["sigma"] * 1e3,
                                       T["converged"].astype(bool), T["nodes"].astype(float))
    ok = np.isfinite(sig) & np.isfinite(lam) & (lam > 0) & (nsp > 0) & (nodes > 0)
    ids, lam, sig, conv, nodes = ids[ok], lam[ok], sig[ok], conv[ok], nodes[ok]
    k = 2 * np.pi / lam
    print(f"{len(sig)} modes on the map ({int(conv.sum())} converged)")

    # duplicates (the same nodes and k from two runs) averaged for the triangulation
    key = np.round(np.c_[np.log10(nodes), np.log10(k)], 6)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    su = np.array([sig[inv == j].mean() for j in range(len(uk))])
    xu, yu = 10 ** uk[:, 0], 10 ** uk[:, 1]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.colors import TwoSlopeNorm, Normalize
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                         "ytick.right": True, "axes.linewidth": 0.6, "savefig.dpi": 300})
    fig, ax = plt.subplots(figsize=(5.0, 3.6), constrained_layout=True)
    if su.min() < 0 < su.max():
        cmap, norm = "RdBu_r", TwoSlopeNorm(vcenter=0.0, vmin=su.min(), vmax=su.max())
    else:
        cmap, norm = "viridis", Normalize(vmin=min(su.min(), sig.min()), vmax=max(su.max(), sig.max()))
    # the triangulation in log space, each axis scaled to [0, 1] (so the triangles are not squeezed by the different ranges)
    lx, ly = np.log10(xu), np.log10(yu)
    sx = (lx - lx.min()) / (np.ptp(lx) or 1.0)
    sy = (ly - ly.min()) / (np.ptp(ly) or 1.0)
    tri0 = mtri.Triangulation(sx, sy)
    # fill on a fine grid in log space (straight lines in log-log, smooth colour), inside the convex hull only
    gx = np.linspace(lx.min(), lx.max(), 400)
    gy = np.linspace(ly.min(), ly.max(), 400)
    GX, GY = np.meshgrid(gx, gy)
    itp = mtri.LinearTriInterpolator(tri0, su)
    G = itp((GX - lx.min()) / (np.ptp(lx) or 1.0), (GY - ly.min()) / (np.ptp(ly) or 1.0))
    pc = ax.pcolormesh(10 ** GX, 10 ** GY, G, cmap=cmap, norm=norm, shading="gouraud", rasterized=True)
    # the hull outline
    from matplotlib.tri import TriAnalyzer  # noqa: F401
    edges = tri0.edges
    cnt = {}
    for t in tri0.triangles:
        for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            e = tuple(sorted(e))
            cnt[e] = cnt.get(e, 0) + 1
    for (i0, i1), c in cnt.items():
        if c == 1:
            ax.plot([xu[i0], xu[i1]], [yu[i0], yu[i1]], color="0.3", lw=0.5)
    # the modes
    cv = conv
    ax.scatter(nodes[cv], k[cv], c=sig[cv], cmap=cmap, norm=norm, s=22, edgecolors="k", linewidths=0.6, zorder=3,
               label="converged mode")
    if (~cv).any():
        ax.scatter(nodes[~cv], k[~cv], c=sig[~cv], cmap=cmap, norm=norm, s=22, marker="D", edgecolors="0.4",
                   linewidths=0.6, zorder=3, label="not converged")
    if labels:
        for xi, yi, i in zip(nodes, k, ids):
            ax.annotate(label(i), (xi, yi), xytext=(3, 3), textcoords="offset points", fontsize=6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    xt = np.unique(np.round(nodes).astype(int))
    ax.set_xticks(xt)
    ax.set_xticklabels([str(v) for v in xt])
    ax.minorticks_off()
    yt = [v for v in (0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5) if yu.min() * 0.9 <= v <= yu.max() * 1.1]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{v:g}" for v in yt])
    pad = 0.06
    ax.set_xlim(10 ** (lx.min() - pad * (np.ptp(lx) or 1)), 10 ** (lx.max() + pad * (np.ptp(lx) or 1)))
    ax.set_ylim(10 ** (ly.min() - pad * np.ptp(ly)), 10 ** (ly.max() + pad * np.ptp(ly)))
    ax.set_xlabel("nodes of the surface profile along the flow")
    ax.set_ylabel(r"spanwise wavenumber $k$ (rad km$^{-1}$)")
    # wavelength on the right
    sec = ax.secondary_yaxis("right", functions=(lambda v: 2 * np.pi / np.maximum(v, 1e-12), lambda v: 2 * np.pi / np.maximum(v, 1e-12)))
    wl = [v for v in (20, 30, 50, 70, 100, 150, 200, 300) if yu.min() * 0.9 <= 2 * np.pi / v <= yu.max() * 1.1]
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    sec.yaxis.set_major_locator(FixedLocator(wl))
    sec.yaxis.set_major_formatter(FixedFormatter([str(v) for v in wl]))
    sec.yaxis.set_minor_locator(NullLocator())
    sec.set_ylabel("wavelength (km)")
    sec.tick_params(direction="in", which="both")
    ax.tick_params(right=False)
    cb = fig.colorbar(pc, ax=ax, pad=0.02, aspect=30)
    cb.set_label(r"growth rate $\sigma$ (kyr$^{-1}$)")
    cb.ax.tick_params(direction="in")
    if (~cv).any():
        ax.legend(loc="lower right", frameon=False, fontsize=7)
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(p, bbox_inches="tight")
        print(f"-> {p}")


if __name__ == "__main__":
    main()
