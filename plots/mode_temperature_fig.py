#!/usr/bin/env python3
"""Publication figure (matplotlib) of the temperature part of a linear-stability mode, one panel per run, stacked vertically.

Two steps (the Arnoldi vectors stay on the cluster; only the chosen mode on a column grid comes over):

  1. on tethys, per run: the mode's temperature perturbation on the ice section, on the extruded mesh's node columns
     interpolated to nz levels between bed and surface (true geometry), into a small npz:
        python3 plots/mode_temperature_fig.py --extract work/gl_ssa_gl549/stability/state_01489 [--mode N] [--nz 60] [--rock-m 200] --out m.npz
     FOLDER/stability_all.npz (every Ritz pair; plots/stability_all_modes.py), else FOLDER/stability.npz.
     Default mode: the oscillating (complex) mode with the largest |mu| among the converged ones (else among all); --mode N: that one.
     The complex eigenvector's phase is fixed so that its largest temperature entry is real and positive; the real part is shown
     (the imaginary part, a quarter period later, is saved too: --imag on the plot step), normalised to max |dT| = 1 over what is
     shown: the ice and the top --rock-m (200 m; 0 = none) of the bedrock (its lower edge dotted).

  2. on the Mac: the figure
        python3 plots/mode_temperature_fig.py a.npz b.npz [--x XMIN XMAX] [--imag] [--out-dir DIR] [--name NAME]
     [--zs-amp 80: the perturbed surface z_s + eps dz_s drawn, eps such that its largest displacement is 80 m; 0 = not drawn;
      --arrows 60: that many vertical displacement arrows, evenly spaced over the x range (those shorter than 3 pt on the page left out)]
     -> DIR/NAME.pdf and .png;
     --spectrum: instead the Ritz values of each run in the complex sigma plane, one panel per run (shared axes); --max-res 1: pairs
     with residual / |mu| above it (spurious) left out panels (a), (b), ... in the order given; a shared colour bar; the cold/temperate boundary dashed.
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


def extract(folder, mode, nz, out, rock_m=200.0):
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
    vfull = V[:, mode].astype(complex)
    vT = vfull[sl[bT.name]] / bT.scale
    xT = np.array([xo.get(g, np.nan) for g in bT.gids]) / 1e3
    zT = np.array([zo.get(g, np.nan) for g in bT.gids])
    bT_ = np.array([bo.get(g, np.nan) for g in bT.gids])
    fin = np.isfinite(xT) & np.isfinite(zT)
    ice = (zT >= bT_ - 0.5) & fin
    rk = (zT < bT_ + 0.5) & (zT >= bT_ - rock_m - 0.5) & fin if rock_m > 0 else np.zeros_like(ice)
    # only under the grounded ice: a column whose lowest ice node sits on the bed (not under the shelf, where the rock is the sea floor)
    xk_ = np.round(xT, 4)
    gr_cols = {xc for xc in np.unique(xk_[ice]) if abs(zT[ice & (xk_ == xc)].min() - bT_[ice & (xk_ == xc)][0]) < 1.0}
    rk &= np.isin(xk_, list(gr_cols))
    shown = ice | rk
    k = np.argmax(np.where(shown, np.abs(vT), 0))
    rot = np.exp(-1j * np.angle(vT[k])) / np.abs(vT[shown]).max()
    vT = vT * rot                                           # the phase: the largest shown entry real and positive; max |dT| = 1
    # the surface part with the same phase and factor: metres of surface per kelvin of the peak temperature perturbation
    bZ = next((b for b in lay.blocks if b.name.lower() == "zs"), None)
    if bZ is not None:
        xzs = np.array([xo.get(g, np.nan) for g in bZ.gids]) / 1e3
        dzs = vfull[sl[bZ.name]] / bZ.scale * rot
        o = np.argsort(xzs)
        xzs, dzs = xzs[o], dzs[o]
        okz = np.isfinite(xzs)
        xzs, dzs = xzs[okz], dzs[okz]
        xzs, iu = np.unique(np.round(xzs, 4), return_index=True)
        dzs = dzs[iu]
    else:
        xzs, dzs = np.zeros(0), np.zeros(0, complex)
    xR, zR, vR, bR = xT[rk], zT[rk], vT[rk], bT_[rk]
    xT, zT, vT = xT[ice], zT[ice], vT[ice]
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
    # the bedrock: down to rock_m below the bed, on the same columns (NaN where a column has no rock: under the shelf)
    nr = max(int(nz * rock_m / 1000.0) + 2, 8)
    eta = np.linspace(0.0, 1.0, nr)                          # 0 = rock_m below the bed, 1 = the bed
    R = np.full((nr, len(ux)), np.nan, complex)
    if rock_m > 0 and len(xR):
        xrk = np.round(xR, 4)
        for j, xc in enumerate(ux):
            m = xrk == xc
            if m.sum() < 2:
                continue
            o = np.argsort(zR[m])
            zc, vc = zR[m][o], vR[m][o]
            zz = (zb[j] - rock_m) + eta * rock_m
            inside = (zz >= zc[0] - 1e-6) & (zz <= zc[-1] + 1e-6)
            R[inside, j] = np.interp(zz[inside], zc, vc.real) + 1j * np.interp(zz[inside], zc, vc.imag)
    m_ = re.search(r"state_(\d+)", os.path.basename(folder))
    d_km = int(m_.group(1)) / 10.0 if m_ else np.nan
    T = float(z["dt"]) * int(z["n_steps"])
    np.savez_compressed(out, x=ux[ok], zb=zb[ok], zs=zs[ok], zeta=zeta, Gr=G[:, ok].real.astype(np.float32),
                        Gi=G[:, ok].imag.astype(np.float32), eta=eta, rock_m=rock_m, Rr=R[:, ok].real.astype(np.float32),
                        Ri=R[:, ok].imag.astype(np.float32), x_zs=xzs, dzs_r=dzs.real, dzs_i=dzs.imag,
                        all_mu=np.asarray(mu, complex), all_sigma=np.asarray(sigma, complex), all_res=np.asarray(res, float),
                        all_conv=np.asarray(conv, bool), mu=complex(mu[mode]), sigma=complex(sigma[mode]), T=T,
                        p=float(z["p"]), mode=mode, converged=bool(conv[mode]), residual=float(res[mode]),
                        x_head=X_GL - d_km, folder=folder)
    s = complex(sigma[mode])
    print(f"{folder}: mode {mode}, mu {complex(mu[mode]):.6f}, |mu| {abs(complex(mu[mode])):.6f}, sigma {s.real * 1e3:+.4f}/kyr"
          + (f", period {2 * np.pi / abs(s.imag) / 1e3:.2f} kyr" if abs(s.imag) > 0 else "")
          + f", {'converged' if conv[mode] else 'NOT converged'}"
          + (f"; surface part: max |dzs| {np.abs(dzs).max():.3g} m per K of peak dT" if len(dzs) else "") + f" -> {out}")


def _style(plt):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                         "ytick.right": True, "axes.linewidth": 0.6, "savefig.dpi": 300})


def figure(files, xwin, imag, out_dir, name, zs_amp=80.0, n_arrows=60):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    n = len(files)
    fig, axs = plt.subplots(n, 1, figsize=(6.5, 1.9 * n + 0.5), sharex=True, sharey=True, constrained_layout=True)
    axs = np.atleast_1d(axs)
    pc = None
    arrows = []
    for i, (ax, f) in enumerate(zip(axs, files)):
        z = np.load(f)
        x, zb, zs, zeta = z["x"], z["zb"], z["zs"], z["zeta"]
        G = z["Gi"] if imag else z["Gr"]
        R = (z["Ri"] if imag else z["Rr"]) if "Rr" in z.files else None
        if xwin:
            k = (x >= xwin[0]) & (x <= xwin[1])
            x, zb, zs, G = x[k], zb[k], zs[k], G[:, k]
            R = R[:, k] if R is not None else None
        XX = np.broadcast_to(x, G.shape)
        ZZ = zb[None, :] + zeta[:, None] * (zs - zb)[None, :]
        pc = ax.pcolormesh(XX, ZZ, G, cmap="RdBu_r", vmin=-1, vmax=1, shading="gouraud", rasterized=True)
        if R is not None and np.isfinite(R).any():
            rm = float(z["rock_m"])
            ZR = (zb - rm)[None, :] + z["eta"][:, None] * rm
            Rm = np.ma.masked_invalid(R)
            ax.pcolormesh(np.broadcast_to(x, R.shape), ZR, Rm, cmap="RdBu_r", vmin=-1, vmax=1, shading="gouraud", rasterized=True)
            has = np.isfinite(R).any(axis=0)
            ax.plot(np.where(has, x, np.nan), np.where(has, zb - rm, np.nan), color="k", lw=0.4, ls=":")
        ax.plot(x, zs, color="k", lw=0.6)
        ax.plot(x, zb, color="k", lw=0.9)
        if zs_amp > 0 and "x_zs" in z.files and len(z["x_zs"]):
            # z_s + eps dz_s: eps so that the largest surface displacement is zs_amp metres (the same phase as the temperature shown)
            xz = z["x_zs"]
            dz = z["dzs_i"] if imag else z["dzs_r"]
            amax = np.abs(z["dzs_r"] + 1j * z["dzs_i"]).max()
            if amax > 0:
                eps = zs_amp / amax
                zs_i = np.interp(xz, z["x"], z["zs"])
                kk = (xz >= x.min()) & (xz <= x.max())
                ax.plot(xz[kk], zs_i[kk] + eps * dz[kk], color="#d95f02", lw=0.9,
                        label=rf"$z_s + \epsilon\,\delta z_s$ (max displacement {zs_amp:g} m)")
                # vertical arrows from the steady surface to the perturbed one, evenly spaced in x (drawn after all panels, when the
                # axis scale is final: an arrow shorter than about twice its head is left out)
                if n_arrows > 0:
                    xa = np.linspace(x.min(), x.max(), n_arrows + 2)[1:-1]
                    arrows.append((ax, xa, np.interp(xa, z["x"], z["zs"]), eps * np.interp(xa, xz, dz)))
                if i == 0:
                    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.99), frameon=False, fontsize=8, handlelength=1.8, borderaxespad=0.1, borderpad=0.1)
                print(f"{f}: eps = {eps:.4g} (peak dT {eps:.4g} K for a {zs_amp:g} m surface displacement)")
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
    fig.canvas.draw()                                         # the final axis scales, for the arrow lengths in points
    for ax, xa, za, da in arrows:
        for xa_, za_, da_ in zip(xa, za, da):
            p0, p1 = ax.transData.transform([(xa_, za_), (xa_, za_ + da_)])
            if abs(p1[1] - p0[1]) * 72.0 / fig.dpi < 3.0:      # under 3 pt: the head alone
                continue
            ax.annotate("", xy=(xa_, za_ + da_), xytext=(xa_, za_),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.15", color="#d95f02", lw=0.5,
                                        mutation_scale=5, shrinkA=0, shrinkB=0))
    cb = fig.colorbar(pc, ax=list(axs), shrink=0.9, pad=0.015, aspect=30)
    cb.set_label(r"$\delta T$ (normalised)" + (" , quarter period on" if imag else ""))
    cb.set_ticks([-1, -0.5, 0, 0.5, 1])
    cb.ax.tick_params(direction="in")
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(p, bbox_inches="tight")
        print(f"-> {p}")


def spectrum(files, out_dir, name, max_res=1.0):
    """the Ritz values of each run in the complex sigma plane (1/kyr), one panel per run, shared axes; converged filled, not
    converged open, the mode of the temperature figure ringed; Re sigma = 0 dashed; Im sigma = +-pi/T dotted (beyond it the period
    is aliased); pairs with residual / |mu| > max_res (spurious) left out"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    n = len(files)
    fig, axs = plt.subplots(n, 1, figsize=(4.5, 2.2 * n + 0.4), sharex=True, sharey=True, constrained_layout=True)
    axs = np.atleast_1d(axs)
    for i, (ax, f) in enumerate(zip(axs, files)):
        z = np.load(f)
        if "all_sigma" not in z.files:
            raise SystemExit(f"{f}: no spectrum in it (an older extract): run the extract step again")
        sg, res, mu, cv = z["all_sigma"] * 1e3, z["all_res"], z["all_mu"], z["all_conv"]
        keep = res / np.maximum(np.abs(mu), 1e-300) <= max_res
        if (~keep).any():
            print(f"{f}: {int((~keep).sum())} spurious pair(s) left out (residual / |mu| > {max_res:g})")
        T = float(z["T"])
        lim = np.pi / T * 1e3
        ax.axhspan(lim, 1e9, color="0.93", lw=0)
        ax.axhspan(-1e9, -lim, color="0.93", lw=0)
        ax.axvline(0, color="#d62728", lw=0.7, ls="--")
        ax.axhline(0, color="0.6", lw=0.4)
        c = keep & cv
        o = keep & ~cv
        ax.plot(sg.real[c], sg.imag[c], "o", ms=3.5, color="k", label="converged")
        ax.plot(sg.real[o], sg.imag[o], "o", ms=3.5, mfc="none", mec="0.45", mew=0.7, label="not converged")
        sm = complex(z["sigma"]) * 1e3
        ax.plot([sm.real, sm.real], [sm.imag, -sm.imag], "o", ms=8, mfc="none", mec="#d95f02", mew=1.0,
                label="mode in the temperature figure")
        ax.set_title(rf"$\bf{{({chr(97 + i)})}}$  $T_s = {float(z['p']):.2f}$ K", loc="left", fontsize=9, pad=3)
        ax.set_ylabel(r"$\mathrm{Im}\,\sigma$ (kyr$^{-1}$)")
        ax.set_ylim(-1.15 * lim, 1.15 * lim)
    axs[-1].set_xlabel(r"$\mathrm{Re}\,\sigma$ (kyr$^{-1}$): growth rate")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False, fontsize=7.5, handletextpad=0.3, columnspacing=1.2)
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(p, bbox_inches="tight")
        print(f"-> {p}")


def main():
    a = sys.argv[1:]
    a, mode = opt(a, "--mode", conv=int)
    a, nz = opt(a, "--nz", conv=int, default=60)
    a, rock_m = opt(a, "--rock-m", default=200.0)
    a, out = opt(a, "--out", conv=str)
    a, xwin = opt(a, "--x", n=2)
    a, out_dir = opt(a, "--out-dir", conv=str, default=".")
    a, zs_amp = opt(a, "--zs-amp", default=80.0)
    a, n_arrows = opt(a, "--arrows", conv=int, default=60)
    a, name = opt(a, "--name", conv=str, default="mode_temperature")
    imag = "--imag" in a
    a = [s for s in a if s != "--imag"]
    a, max_res = opt(a, "--max-res", default=1.0)
    if "--spectrum" in a:
        a.remove("--spectrum")
        spectrum(a, os.path.expanduser(out_dir), name, max_res)
        return
    if "--extract" in a:
        a.remove("--extract")
        if len(a) != 1 or not out:
            raise SystemExit(__doc__)
        extract(a[0], mode, nz, out, rock_m)
        return
    if not a:
        raise SystemExit(__doc__)
    figure(a, xwin, imag, os.path.expanduser(out_dir), name, zs_amp, n_arrows)


if __name__ == "__main__":
    main()
