#!/usr/bin/env python3
"""Publication figures (matplotlib) of example steady states at one surface temperature: all their ice-surface profiles Zs(x) on one
figure, all their bed temperatures T_b(x) (the ice base) on another. One line per state.

    python3 plots/tsurf_example_figs.py LABEL=STATE.npz [LABEL=STATE.npz ...] [--out-dir DIR] [--name PREFIX]
                                        [--width IN] [--height IN] [--xmax-bed KM] [--inset-km KM] [--inset-loc X,Y,W,H] [--D0 V] [--sheet-xmin KM]

LABEL: cons_hydro | cons_mid | cons_thermal | inc_hydro | inc_thermal (the picks of jobs/tsurf_examples.py; they set the colour,
line style and legend text) or any other text (drawn grey). Writes DIR/PREFIX_surface.pdf/.png and DIR/PREFIX_bed_temperature.pdf/.png
and DIR/PREFIX_water_sheet.pdf/.png: each state's steady water sheet on its temperate patch (linear h; down to h = 0 at its patch head, dotted: the transition), as the consistency
check computes it (patch_hydrology_cs, integrated upstream from the grounding line; the flux from q = 0 AT the patch head,
--old-flux: the sweeps' version, q = 0 half a bin (125 m) downstream of it; x where a sheet ran dry or flooded; --D0: another
sheet conductivity, default Marine_Term's 1e7; --sheet-xmin: the x axis start, default 0), and DIR/PREFIX_melt_rate.pdf/.png:
the basal melt rate on each patch (mm/yr of ice; negative: refreezing), the sheet's source in that calculation; and
DIR/PREFIX_water_flux.pdf/.png: the steady water flux q (m^2/yr, positive towards the grounding line) along the patch of the
states named in --flux (comma-separated labels, default cons_mid); --flux-x A,B: only x = A .. B km (y range fitted to it); --flux-fit sqrt: a least-squares fit q = a - b sqrt(x - x_h)
(x_h the state's transition) over that window, drawn black, a, b and R^2 in the legend; --flux-fit sqrt0: q = -b sqrt(x - x_h)
(zero at the transition, b only); --flux-fit sqrtlin: q = a (x - x_h) - b sqrt(x - x_h) (the integral of the melt fit m = a - c/sqrt, b = 2c); --melt-x A,B / --melt-fit isqrt|isqrt_a: the same zoom and a fit m = -c/sqrt(x - x_h)
(or a - c/sqrt(x - x_h)) for the melt-rate figure; --fit-skip KM: bins closer than this to x_h are left out of the fits (default 0.25)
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


def steady_sheet(path, D0=None, dx=250.0):
    """the steady water sheet of a state's temperate patch, as the consistency check computes it (ess/spectrum.py patch_hydrology_cs,
    integrated upstream from the grounding line; plots/sweep_hydrology.py): (x km, h m, status, x where it ended km or None)"""
    from ess.case import eval_lua_parameters
    from ess.spectrum import _bed, cs_sheet_params, patch_hydrology_cs
    from ess.statefile import find_name, load_state
    root = os.path.dirname(HERE)
    hp = cs_sheet_params({})
    hp["flux_from_head"] = not steady_sheet.old_flux   # q = 0 at the patch head itself (ess/spectrum.py patch_hydrology_cs)
    if D0 is not None:
        hp["D0"] = float(D0)
    P = eval_lua_parameters(os.path.join(root, "case", "parameters_fine2x.lua"))
    st_ = load_state(path)
    g, xpos, grounded = _bed(st_.frozen, st_.diag)
    ct = st_.frozen[find_name(st_.frozen, "ColdTempMask")]
    ctv = dict(zip(ct[0].tolist(), ct[1]))
    temp = np.array([ctv.get(k, -1.0) > 0 for k in g.tolist()])
    if not (grounded & temp).any():
        return None
    xg = float(xpos[grounded].max())
    d = xg - float(xpos[grounded & temp].min())
    ok, status, row, hyd = patch_hydrology_cs(st_.diag, st_.layout, st_.x, st_.frozen, xg, d, hp, rhoi=P["rhoi"], Lw=P["Lw"],
                                             rhow=P["rhow"], gravity=P["gravity"], dx_bin=dx)
    if status == "no-diag":
        return None
    gh, hv = hyd["Water Sheet Thickness"]
    gm, mv = hyd["Melt Rate"]
    gq, qv = hyd["Water Flux"]
    idx = {k: i for i, k in enumerate(g.tolist())}
    xs = np.round(xpos[[idx[k] for k in gh.tolist()]] / 1e3, 3)
    xm = np.round(xpos[[idx[k] for k in gm.tolist()]] / 1e3, 3)
    ux = np.unique(xs)
    with np.errstate(invalid="ignore"):
        hc = np.array([np.nanmean(hv[xs == u]) if np.isfinite(hv[xs == u]).any() else np.nan for u in ux])
        umx = np.unique(xm)
        mc = np.array([np.nanmean(mv[xm == u]) if np.isfinite(mv[xm == u]).any() else np.nan for u in umx])
    fin = np.isfinite(hc) & (hc > 0)
    end = float(ux[fin].min()) if status in ("dry", "flood") and fin.any() else None
    steady_sheet.melt = (umx, mc)                      # the melt rate on the patch (m/yr of ice), the sheet's source
    xq = np.round(xpos[[idx[k] for k in gq.tolist()]] / 1e3, 3)
    with np.errstate(invalid="ignore"):
        uqx = np.unique(xq)
        qc = np.array([np.nanmean(qv[xq == u]) if np.isfinite(qv[xq == u]).any() else np.nan for u in uqx])
    steady_sheet.flux = (uqx, qc)                      # the steady water flux along the patch (m^2/yr; positive towards the grounding line)
    return ux, hc, status, end


steady_sheet.old_flux = False


def main():
    a = sys.argv[1:]
    if "--old-flux" in a:                                  # the sweeps' version: q = 0 half a bin downstream of the head
        a.remove("--old-flux")
        steady_sheet.old_flux = True
    opts = {"--out-dir": os.path.expanduser("~/Downloads"), "--name": None, "--width": "6.5", "--height": "2.6", "--xmax-bed": None,
            "--inset-km": "0.5", "--inset-loc": "0.74,0.08,0.22,0.42",
            "--D0": None, "--sheet-xmin": None, "--flux": "cons_mid", "--flux-x": None, "--flux-fit": None, "--melt-x": None, "--melt-fit": None, "--fit-skip": "0.25"}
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
    # --- steady water sheet on each temperate patch (log scale), as the consistency check computes it
    fig, ax = plt.subplots(figsize=(W, H))
    drew = 0
    melts, fluxes = [], []
    for it in items:
        txt, col, ls = lab_of(it)
        try:
            sh = steady_sheet(it[1], opts["--D0"])
        except Exception as e:                              # noqa: BLE001
            print(f"{it[0]}: no steady sheet ({e})")
            sh = None
        if sh is None:
            print(f"{it[0]}: no temperate patch / no hydrology diagnostics: no sheet line")
            continue
        x, h, status, end = sh
        melts.append((it, getattr(steady_sheet, "melt", None)))
        fluxes.append((it, getattr(steady_sheet, "flux", None)))
        m = np.isfinite(h) & (h > 0)
        head = (it[3] - it[2]) if (it[2] is not None and it[3] is not None) else float(x[m].min())
        xs_, hs_ = x[m], h[m]
        o = np.argsort(xs_); xs_, hs_ = xs_[o], hs_[o]
        if end is not None:                                 # ran dry: along h = 0 from where it ended back to the patch head
            xs_ = np.r_[head, xs_[0], xs_]; hs_ = np.r_[0.0, 0.0, hs_]
        else:                                               # reaches the head: a vertical drop to h = 0 at the boundary
            xs_ = np.r_[xs_[0], xs_]; hs_ = np.r_[0.0, hs_]
        ax.plot(xs_, hs_, color=col, ls=ls, label=txt)
        ax.axvline(head, color=col, lw=0.6, ls=":", zorder=0)   # the cold / temperate transition
        drew += 1
        print(f"{it[0]}: steady sheet {status}, h {np.nanmin(h[m]):.3g} .. {np.nanmax(h[m]):.3g} m over x {x[m].min():.1f} .. {x[m].max():.1f} km"
              + (f"; ends at x = {end:.1f} km" if end is not None else ""))
    if drew:
        top = ax.get_ylim()[1]
        ax.set_ylim(-0.03 * top, top)                       # just below 0, so the h = 0 stretch is not hidden by the axis
        ax.axhline(0.0, color="0.6", lw=0.5, zorder=0)
        ax.set_xlabel(r"$x$ (km)")
        ax.set_ylabel(r"water sheet thickness $h$ (m)")
        xmin = float(opts["--sheet-xmin"]) if opts["--sheet-xmin"] else 0.0
        ax.set_xlim(xmin, xgl if xgl is not None else ax.get_xlim()[1])
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=len(items), handlelength=2.6, columnspacing=1.2)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(opts["--out-dir"], f"{name}_water_sheet.{ext}"))
    plt.close(fig)

    # --- basal melt rate on each temperate patch (positive melting, negative refreezing), the sheet's source
    drew_m = False
    if melts:
        fig, ax = plt.subplots(figsize=(W, H))
        for it, mm in melts:
            if mm is None:
                continue
            txt, col, ls = lab_of(it)
            xm_, mv_ = mm
            ok_ = np.isfinite(mv_)
            ax.plot(xm_[ok_], mv_[ok_] * 1e3, color=col, ls=ls, label=txt)
            if it[2] is not None and it[3] is not None:
                ax.axvline(it[3] - it[2], color=col, lw=0.6, ls=":", zorder=0)
            if opts["--melt-fit"] in ("isqrt", "isqrt_a") and it[2] is not None and it[3] is not None:
                # m = -c / sqrt(x - x_h)  (isqrt: the derivative of q = -b sqrt(x - x_h), c = b / 2 in mm/yr, km)
                # or m = a - c / sqrt(x - x_h)  (isqrt_a); least squares over the --melt-x window (else the whole patch)
                xh_ = it[3] - it[2]
                sel_ = ok_ & (xm_ > xh_ + float(opts["--fit-skip"]))   # bins at x_h itself (1/sqrt -> inf) would dominate the fit
                if opts["--melt-x"]:
                    fa_, fb_ = (float(v) for v in opts["--melt-x"].split(","))
                    sel_ &= (xm_ >= fa_) & (xm_ <= fb_)
                y_ = mv_[sel_] * 1e3
                if sel_.sum() >= 3:
                    r_ = 1.0 / np.sqrt(xm_[sel_] - xh_)
                    if opts["--melt-fit"] == "isqrt":
                        a_, c_ = 0.0, float(-np.sum(y_ * r_) / np.sum(r_ ** 2))
                    else:
                        (a_, c_), *_ = np.linalg.lstsq(np.c_[np.ones(len(r_)), -r_], y_, rcond=None)
                    res_ = y_ - (a_ - c_ * r_)
                    r2_ = 1.0 - np.sum(res_ ** 2) / max(np.sum((y_ - y_.mean()) ** 2), 1e-30)
                    xf_ = np.linspace(xh_ + 1e-3 * (xm_[sel_].max() - xh_), xm_[sel_].max(), 400)
                    lab_ = (rf"fit $m = -c/\sqrt{{x - x_h}}$: $c$ = {c_:.3g} mm yr$^{{-1}}$ km$^{{1/2}}$ ($R^2$ = {r2_:.3f})"
                            if opts["--melt-fit"] == "isqrt" else
                            rf"fit $m = a - c/\sqrt{{x - x_h}}$: $a$ = {a_:.3g} mm yr$^{{-1}}$, $c$ = {c_:.3g} mm yr$^{{-1}}$ km$^{{1/2}}$ ($R^2$ = {r2_:.3f})")
                    ax.plot(xf_, a_ - c_ / np.sqrt(xf_ - xh_), color="k", lw=0.8, zorder=6, label=lab_)
                    print(f"{it[0]}: melt fit ({opts['--melt-fit']}) x_h = {xh_:.3f} km over {int(sel_.sum())} bins: a = {a_:.4g} mm/yr, "
                          f"c = {c_:.4g} mm/yr km^0.5, R^2 = {r2_:.4f} (the flux fit q = -b sqrt(x - x_h) implies c = b / 2)")
                else:
                    print(f"{it[0]}: too few bins for the melt fit")
            print(f"{it[0]}: melt {np.nanmin(mv_) * 1e3:.3g} .. {np.nanmax(mv_) * 1e3:.3g} mm/yr, mean {np.nanmean(mv_) * 1e3:.3g} mm/yr")
            drew_m = True
        if drew_m:
            ax.axhline(0.0, color="0.6", lw=0.5, zorder=0)
            ax.set_xlabel(r"$x$ (km)")
            ax.set_ylabel(r"basal melt rate $m$ (mm yr$^{-1}$)")
            xmin = float(opts["--sheet-xmin"]) if opts["--sheet-xmin"] else 0.0
            ax.set_xlim(xmin, xgl if xgl is not None else ax.get_xlim()[1])
            if opts["--melt-x"]:                            # --melt-x A,B: zoom, y range from the lines inside (the fit can dive at x_h)
                fa, fb = (float(v) for v in opts["--melt-x"].split(","))
                ax.set_xlim(fa, fb)
                vals_ = [mm[1][np.isfinite(mm[1]) & (mm[0] >= fa) & (mm[0] <= fb)] * 1e3 for _, mm in melts if mm is not None]
                vals_ = np.concatenate([v for v in vals_ if len(v)]) if any(len(v) for v in vals_) else None
                if vals_ is not None:
                    lo_, hi_ = min(0.0, float(vals_.min())), max(0.0, float(vals_.max()))
                    pad_ = 0.08 * (hi_ - lo_ or 1.0)
                    ax.set_ylim(lo_ - pad_, hi_ + pad_)
            ax.minorticks_on()
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1 if opts["--melt-fit"] else len(items), handlelength=2.6,
                      columnspacing=1.2)
            for ext in ("pdf", "png"):
                fig.savefig(os.path.join(opts["--out-dir"], f"{name}_melt_rate.{ext}"))
        plt.close(fig)
    # --- steady water flux along the patch of the states in --flux (default the consistent one)
    want = set(opts["--flux"].split(",")) if opts["--flux"] else set()
    drew_q = False
    fl = [(it, q) for it, q in fluxes if it[0] in want and q is not None]
    if fl:
        fig, ax = plt.subplots(figsize=(W, H))
        for it, (xq_, qv_) in fl:
            txt, col, ls = lab_of(it)
            ok_ = np.isfinite(qv_)
            ax.plot(xq_[ok_], qv_[ok_], color=col, ls=ls, label=txt)
            if it[2] is not None and it[3] is not None:
                ax.axvline(it[3] - it[2], color=col, lw=0.6, ls=":", zorder=0)
            if opts["--flux-fit"] in ("sqrt", "sqrt0", "sqrtlin") and it[2] is not None and it[3] is not None:
                # q = a - b sqrt(x - x_h), x_h the transition; least squares over the --flux-x window (else the whole patch)
                xh_ = it[3] - it[2]
                sel_ = ok_ & (xq_ > xh_ + float(opts["--fit-skip"]))
                if opts["--flux-x"]:
                    fa_, fb_ = (float(v) for v in opts["--flux-x"].split(","))
                    sel_ &= (xq_ >= fa_) & (xq_ <= fb_)
                if sel_.sum() >= 3:
                    r_ = np.sqrt(xq_[sel_] - xh_)
                    if opts["--flux-fit"] == "sqrt0":           # through zero at the transition: q = -b sqrt(x - x_h)
                        A_ = np.c_[np.zeros(sel_.sum()), -r_]
                        a_, b_ = 0.0, float(-np.sum(qv_[sel_] * r_) / np.sum(r_ ** 2))
                    elif opts["--flux-fit"] == "sqrtlin":     # q = a (x - x_h) - b sqrt(x - x_h): the integral of m = a - c/sqrt (b = 2c)
                        A_ = np.c_[r_ ** 2, -r_]
                        (a_, b_), *_ = np.linalg.lstsq(A_, qv_[sel_], rcond=None)
                    else:
                        A_ = np.c_[np.ones(sel_.sum()), -r_]
                        (a_, b_), *_ = np.linalg.lstsq(A_, qv_[sel_], rcond=None)
                    res_ = qv_[sel_] - A_ @ np.array([a_, b_])
                    r2_ = 1.0 - np.sum(res_ ** 2) / max(np.sum((qv_[sel_] - qv_[sel_].mean()) ** 2), 1e-30)
                    xf_ = np.linspace(xh_, xq_[sel_].max(), 300)
                    lin_ = opts["--flux-fit"] == "sqrtlin"
                    ax.plot(xf_, (a_ * (xf_ - xh_) if lin_ else a_) - b_ * np.sqrt(xf_ - xh_), color="k", lw=0.8, ls="-", zorder=6,
                            label=(rf"fit $q = a\,(x - x_h) - b\sqrt{{x - x_h}}$: $a$ = {a_:.3g} mm yr$^{{-1}}$, $b$ = {b_:.3g} m$^2$ yr$^{{-1}}$ km$^{{-1/2}}$ ($R^2$ = {r2_:.3f})"
                                   if lin_ else
                                   rf"fit $q = -b\sqrt{{x - x_h}}$: $b$ = {b_:.3g} m$^2$ yr$^{{-1}}$ km$^{{-1/2}}$ ($R^2$ = {r2_:.3f})"
                                   if opts["--flux-fit"] == "sqrt0" else
                                   rf"fit $q = a - b\sqrt{{x - x_h}}$: $a$ = {a_:.3g} m$^2$ yr$^{{-1}}$, $b$ = {b_:.3g} m$^2$ yr$^{{-1}}$ km$^{{-1/2}}$ ($R^2$ = {r2_:.3f})"))
                    form_ = {"sqrt": "a - b sqrt(x - x_h)", "sqrt0": "-b sqrt(x - x_h)", "sqrtlin": "a (x - x_h) - b sqrt(x - x_h)"}[opts["--flux-fit"]]
                    print(f"{it[0]}: fit q = {form_}, x_h = {xh_:.3f} km, over {int(sel_.sum())} bins: a = {a_:.4g} "
                          f"{'mm/yr' if opts['--flux-fit'] == 'sqrtlin' else 'm^2/yr'}, b = {b_:.4g} m^2/yr/km^0.5, R^2 = {r2_:.4f}"
                          + (f" (the melt fit m = a - c/sqrt(x - x_h) implies the same a and b = 2c = {b_:.4g}, i.e. c = {b_ / 2:.4g})"
                             if opts["--flux-fit"] == "sqrtlin" else ""))
                else:
                    print(f"{it[0]}: too few bins for the sqrt fit")
            print(f"{it[0]}: water flux {np.nanmin(qv_):.3g} .. {np.nanmax(qv_):.3g} m^2/yr, at the grounding line {qv_[ok_][np.argmax(xq_[ok_])]:.3g}")
            drew_q = True
        ax.axhline(0.0, color="0.6", lw=0.5, zorder=0)
        ax.set_xlabel(r"$x$ (km)")
        ax.set_ylabel(r"water flux $q$ (m$^2$ yr$^{-1}$)")
        xmin = float(opts["--sheet-xmin"]) if opts["--sheet-xmin"] else 0.0
        ax.set_xlim(xmin, xgl if xgl is not None else ax.get_xlim()[1])
        if opts["--flux-x"]:                                 # --flux-x A,B: zoom (the y range from the lines inside it)
            fa, fb = (float(v) for v in opts["--flux-x"].split(","))
            ax.set_xlim(fa, fb)
            ins_ = [qv_[np.isfinite(qv_) & (xq_ >= fa) & (xq_ <= fb)] for _, (xq_, qv_) in fl]
            ins_ = np.concatenate([v for v in ins_ if len(v)]) if any(len(v) for v in ins_) else None
            if ins_ is not None:
                lo_, hi_ = min(0.0, float(ins_.min())), max(0.0, float(ins_.max()))
                pad_ = 0.06 * (hi_ - lo_ or 1.0)
                ax.set_ylim(lo_ - pad_, hi_ + pad_)
        ax.minorticks_on()
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1 if opts["--flux-fit"] else len(fl), handlelength=2.6,
                  columnspacing=1.2)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(opts["--out-dir"], f"{name}_water_flux.{ext}"))
        plt.close(fig)
    print(f"-> {opts['--out-dir']}/{name}_surface, _bed_temperature" + (", _water_sheet" if drew else "") + (", _melt_rate" if drew_m else "") + (", _water_flux" if drew_q else "") + ".pdf/.png "
          f"(Tsurf {ts:.2f} K)")


if __name__ == "__main__":
    main()
