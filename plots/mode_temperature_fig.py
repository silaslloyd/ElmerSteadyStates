#!/usr/bin/env python3
"""Publication figure (matplotlib) of the temperature part of a linear-stability mode, one panel per run, stacked vertically.

Two steps (the Arnoldi vectors stay on the cluster; only the chosen mode on a column grid comes over):

  1. on tethys, per run: the mode's temperature perturbation on the ice section, on the extruded mesh's node columns
     interpolated to nz levels between bed and surface (true geometry), into a small npz:
        python3 plots/mode_temperature_fig.py --extract work/gl_ssa_gl549/stability/state_01489 [--mode N] [--nz 60] --out m.npz
     FOLDER/stability_all.npz (every Ritz pair; plots/stability_all_modes.py), else FOLDER/stability.npz.
     Default mode: the oscillating (complex) mode with the largest |mu| among the converged ones (else among all); --mode N: that one.
     The complex eigenvector's phase is fixed so that its largest temperature entry is real and positive; the real part is shown
     (the imaginary part, a quarter period later, is saved too: --imag on the plot step), normalised to max |dT| = 1 over the ice.

  2. on the Mac: the figure
        python3 plots/mode_temperature_fig.py a.npz b.npz [--x XMIN XMAX] [--imag] [--out-dir DIR] [--name NAME]
     -> DIR/NAME.pdf and .png; panels (a), (b), ... in the order given; a shared colour bar; the cold/temperate boundary dashed.
"""
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
X_GL = 548.93


def opt(a, name, n=1, conv=float, default=None):
    if name not in a:
        return a, default
    k = a.index(name)
    v = [conv(s) for s in a[k + 1:k + 1 + n]]
    return a[:k] + a[k + 1 + n:], (v[0] if n == 1 else v)


def extract(folder, mode, nz, out):
    from ess.statefile import StateLayout
    folder = folder.rstrip("/")
    f = os.path.join(folder, "stability_all.npz")
    if not os.path.exists(f):
        f = os.path.join(folder, "stability.npz")
    z = np.load(f)
    lay = StateLayout.from_npz(z)
    mu, sigma, V, conv = z["mu"], z["sigma"], z["vectors"], np.asarray(z["converged"], bool)
    res = z["residual"] if "residual" in z.files else np.full(len(mu), np.nan)
    if mode is None:
        cx = [i for i in range(len(mu)) if complex(mu[i]).imag > 1e-10 * abs(complex(mu[i]))]
        if not cx:
            raise SystemExit(f"{f}: no complex mode; give --mode N")
        pool = [i for i in cx if conv[i]] or cx
        mode = max(pool, key=lambda i: abs(complex(mu[i])))
    mode = int(mode)
    rec = lambda pre: {k[len(pre):]: (z[k], z[k.replace("gids", "vals")]) for k in z.files if k.startswith(pre)}
    diag, frozen = rec("diag_gids::"), rec("frozen_gids::")
    look = lambda d, name: next(v for k, v in d.items() if k.lower() == name)
    gx, X = look(diag, "coordinate 1")
    gz, Z = look(diag, "coordinate 3")
    gb, B = look(frozen, "bedrock")
    xo, zo, bo = (dict(zip(g.tolist(), v)) for g, v in ((gx, X), (gz, Z), (gb, B)))
    bT = next(b for b in lay.blocks if b.name.lower() == "temperature")
    sl = lay.slices()
    vT = V[:, mode].astype(complex)[sl[bT.name]] / bT.scale
    xT = np.array([xo.get(g, np.nan) for g in bT.gids]) / 1e3
    zT = np.array([zo.get(g, np.nan) for g in bT.gids])
    ice = np.array([zo.get(g, np.nan) >= bo.get(g, np.nan) - 0.5 for g in bT.gids]) & np.isfinite(xT) & np.isfinite(zT)
    xT, zT, vT = xT[ice], zT[ice], vT[ice]
    k = np.argmax(np.abs(vT))
    vT = vT * np.exp(-1j * np.angle(vT[k]))                 # the phase: the largest entry real and positive
    vT = vT / np.abs(vT).max()
    xk = np.round(xT, 4)
    ux = np.unique(xk)
    zeta = np.linspace(0.0, 1.0, nz)
    zb, zs = np.full(len(ux), np.nan), np.full(len(ux), np.nan)
    G = np.full((nz, len(ux)), np.nan, complex)
    for j, xc in enumerate(ux):
        m = xk == xc
        o = np.argsort(zT[m])
        zc, vc = zT[m][o], vT[m][o]
        if len(zc) < 2:
            continue
        zb[j], zs[j] = zc[0], zc[-1]
        zz = zc[0] + zeta * (zc[-1] - zc[0])
        G[:, j] = np.interp(zz, zc, vc.real) + 1j * np.interp(zz, zc, vc.imag)
    ok = np.isfinite(zb)
    m_ = re.search(r"state_(\d+)", os.path.basename(folder))
    d_km = int(m_.group(1)) / 10.0 if m_ else np.nan
    T = float(z["dt"]) * int(z["n_steps"])
    np.savez_compressed(out, x=ux[ok], zb=zb[ok], zs=zs[ok], zeta=zeta, Gr=G[:, ok].real.astype(np.float32),
                        Gi=G[:, ok].imag.astype(np.float32), mu=complex(mu[mode]), sigma=complex(sigma[mode]), T=T,
                        p=float(z["p"]), mode=mode, converged=bool(conv[mode]), residual=float(res[mode]),
                        x_head=X_GL - d_km, folder=folder)
    s = complex(sigma[mode])
    print(f"{folder}: mode {mode}, mu {complex(mu[mode]):.6f}, |mu| {abs(complex(mu[mode])):.6f}, sigma {s.real * 1e3:+.4f}/kyr"
          + (f", period {2 * np.pi / abs(s.imag) / 1e3:.2f} kyr" if abs(s.imag) > 0 else "")
          + f", {'converged' if conv[mode] else 'NOT converged'} -> {out}")


def figure(files, xwin, imag, out_dir, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                         "ytick.right": True, "axes.linewidth": 0.6, "savefig.dpi": 300})
    n = len(files)
    fig, axs = plt.subplots(n, 1, figsize=(6.5, 1.9 * n + 0.5), sharex=True, sharey=True, constrained_layout=True)
    axs = np.atleast_1d(axs)
    pc = None
    for i, (ax, f) in enumerate(zip(axs, files)):
        z = np.load(f)
        x, zb, zs, zeta = z["x"], z["zb"], z["zs"], z["zeta"]
        G = z["Gi"] if imag else z["Gr"]
        if xwin:
            k = (x >= xwin[0]) & (x <= xwin[1])
            x, zb, zs, G = x[k], zb[k], zs[k], G[:, k]
        XX = np.broadcast_to(x, G.shape)
        ZZ = zb[None, :] + zeta[:, None] * (zs - zb)[None, :]
        pc = ax.pcolormesh(XX, ZZ, G, cmap="RdBu_r", vmin=-1, vmax=1, shading="gouraud", rasterized=True)
        ax.plot(x, zs, color="k", lw=0.6)
        ax.plot(x, zb, color="k", lw=0.6)
        xh = float(z["x_head"])
        if np.isfinite(xh) and x.min() <= xh <= x.max():
            ax.axvline(xh, color="0.25", lw=0.7, ls="--")
        s, Tm = complex(z["sigma"]), float(z["T"])
        info = rf"$T_s = {float(z['p']):.2f}$ K"
        if abs(s.imag) > 0:
            info += rf",  period ${2 * np.pi / abs(s.imag) / 1e3:.1f}$ kyr"
        info += (rf",  growth $e$-folding ${1 / s.real / 1e3:.1f}$ kyr" if s.real > 0
                 else rf",  decay $e$-folding ${-1 / s.real / 1e3:.1f}$ kyr")
        ax.set_title(rf"$\bf{{({chr(97 + i)})}}$  " + info, loc="left", fontsize=9, pad=3)
        ax.set_ylabel(r"$z$ (m)")
        if not bool(z["converged"]):
            print(f"warning: {f}: mode {int(z['mode'])} is not converged (residual {float(z['residual']):.1e})")
    axs[-1].set_xlabel(r"$x$ (km)")
    cb = fig.colorbar(pc, ax=list(axs), shrink=0.9, pad=0.015, aspect=30)
    cb.set_label(r"$\delta T$ (normalised)" + (" , quarter period on" if imag else ""))
    cb.set_ticks([-1, -0.5, 0, 0.5, 1])
    cb.ax.tick_params(direction="in")
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(p, bbox_inches="tight")
        print(f"-> {p}")


def main():
    a = sys.argv[1:]
    a, mode = opt(a, "--mode", conv=int)
    a, nz = opt(a, "--nz", conv=int, default=60)
    a, out = opt(a, "--out", conv=str)
    a, xwin = opt(a, "--x", n=2)
    a, out_dir = opt(a, "--out-dir", conv=str, default=".")
    a, name = opt(a, "--name", conv=str, default="mode_temperature")
    imag = "--imag" in a
    a = [s for s in a if s != "--imag"]
    if "--extract" in a:
        a.remove("--extract")
        if len(a) != 1 or not out:
            raise SystemExit(__doc__)
        extract(a[0], mode, nz, out)
        return
    if not a:
        raise SystemExit(__doc__)
    figure(a, xwin, imag, os.path.expanduser(out_dir), name)


if __name__ == "__main__":
    main()
