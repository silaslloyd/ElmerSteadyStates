#!/usr/bin/env python3
"""
The LOWEST FLOWLINE MODE of a 3D-strip Arnoldi (`ess stability --spanwise`): growth rate sigma (/yr) against the spanwise wavenumber k = 2 pi / wavelength
(rad/km), one point per mode of the flowline family with the fewest nodes along the flow, and a cubic fit through them. The other modes are drawn in grey.

    python3 plots/plot_mode_branch.py /tmp/modes3d/Z0400n100s5h1g1_d01489.npz [OUT.html]
    TABLE=modes.csv [TABLE2D=work/gl_ssa_gl549/stability/state_01489] NOPLOT=1 python3 plots/plot_mode_branch.py stability_all.npz     (on the cluster: only the small table: mode, n, wavelength, sigma, converged, nodes)
    python3 plots/plot_mode_branch.py modes.csv [more.csv ...] [OUT.html]            (on the Mac: plot from the table(s), no eigenvectors needed; several runs on one page, each with its own fit; w300 in a file name: the 300 km strip)
    (that file is the stability_all.npz of plots/stability_all_modes.py --spanwise; `BRANCH=1 D3=1 MODES=30 bash plots/stability_modes.sh` fetches it and runs this)
Flowline families = the number of nodes of each mode's along-flow profile, exactly as plots/plot_mode_3d.py counts them (surface perturbation, real part,
decaying tail +1; env NODE_FIELD / NODE_FLOOR / NODE_PLUS as there). Env:
    NODES=k      the family with k nodes (default: the fewest nodes among the modes shown)
    DEG=3        the degree of the polynomial fit (default cubic; needs more distinct k than DEG)
    ERRSCALE=1   multiplies the error bars (sigma_err = Arnoldi residual / (|mu| T); they are tiny for converged modes: try 10)
    NODE_PLUS_3D=n  added to the 3D modes' sign changes (default NODE_PLUS - 1 = 0: the lowest family has 1 node, like the 2D modes; 1 = the old count, one more)
    FITW=0       an unweighted fit (default: weighted by 1/sigma_err, so the modes with small errors count most; errors below FITFLOOR=0.0005 x the family's sigma range count as that)
    CONVONLY=1   leave out the modes that are not converged (default: all modes, unconverged as open symbols)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from ess.statefile import StateLayout  # noqa: E402
from plot_mode_3d import NODE_FIELD, NODE_FLOOR, NODE_PLUS, count_nodes, grid, look, records  # noqa: E402

DEG = int(os.environ.get("DEG", "3"))
NODE_PLUS_3D = int(os.environ.get("NODE_PLUS_3D", str(NODE_PLUS - 1)))     # the 3D modes: one node less than the viewer counts, so their lowest family is the 1-node line, as the 2D flowline modes


def node_numbers(z):
    """the number of nodes of every mode's along-flow profile (as the 3D viewer: the sign changes of the real part of the profile projected on its own
    across-flow wavelength, + NODE_PLUS for the decaying tail)"""
    lay = StateLayout.from_npz(z)
    V = z["vectors"]
    gids = {b.name: b.gids for b in lay.blocks}
    diag, frozen = records(z, "diag_"), records(z, "frozen_")
    tname = next(n for n in lay.names if n.lower() == "temperature")
    zname = next(n for n in lay.names if n.lower() == "zs")
    gb = frozen[next(k for k in frozen if k.lower() == "coldtempmask")][0]
    xb, yb = look(diag, "coordinate 1", gb), look(diag, "coordinate 2", gb)
    gs = gids[zname]
    xs, ys = look(diag, "coordinate 1", gs), look(diag, "coordinate 2", gs)
    ibT = np.searchsorted(gids[tname], gb)
    use_bed = NODE_FIELD == "bed"
    nodes = []
    for i in range(V.shape[1]):
        sr, si = lay.split(V[:, i].real), lay.split(V[:, i].imag)
        lam_i = float(z["spanwise_wavelength"][i])
        xx, yy, nme, ind = (xb, yb, tname, ibT) if use_bed else (xs, ys, zname, None)
        fr = sr[nme] if ind is None else sr[nme][ind]
        fi = si[nme] if ind is None else si[nme][ind]
        _, uy_, Gr = grid(xx, yy, fr)
        _, _, Gi = grid(xx, yy, fi)
        ker = np.exp(-2j * np.pi * uy_ / lam_i) if np.isfinite(lam_i) and lam_i > 0 else np.ones(len(uy_))
        a_ = np.nansum(np.nan_to_num(Gr + 1j * Gi) * ker[:, None], axis=0)
        nodes.append(count_nodes(a_, NODE_FLOOR)[0] + NODE_PLUS_3D)
    return np.array(nodes)


def profiles_2d(z):
    """the along-flow surface perturbation Zs(x) of every mode of a 2D flowline Arnoldi (stability_all.npz): (x in km, [complex profile per mode])"""
    lay = StateLayout.from_npz(z)
    V = z["vectors"]
    gids = {b.name: b.gids for b in lay.blocks}
    diag = records(z, "diag_")
    zname = next(n for n in lay.names if n.lower() == "zs")
    gs = gids[zname]
    xs = look(diag, "coordinate 1", gs)
    _, iu = np.unique(np.round(xs, 0), return_index=True)                      # one node per x, ordered along the flow
    out = []
    for i in range(V.shape[1]):
        sr, si = lay.split(V[:, i].real), lay.split(V[:, i].imag)
        out.append((sr[zname] + 1j * si[zname])[iu])
    return xs[iu] / 1e3, out


def node_numbers_2d(z):
    """the nodes of every mode of a 2D flowline Arnoldi (stability_all.npz of plots/stability_all_modes.py, no --spanwise): as node_numbers(), on the surface perturbation Zs(x)"""
    return np.array([count_nodes(a, NODE_FLOOR)[0] + NODE_PLUS for a in profiles_2d(z)[1]])


def rows_2d(folder):
    """the kx = 0 modes: the Ritz pairs of the 2D flowline Arnoldi the 3D strip is based on. Returns sigma (/yr), converged, nodes, sigma_err and the state's Tsurf; a complex pair once"""
    f = os.path.join(folder, "stability_all.npz")
    if not os.path.exists(f):
        raise SystemExit(f"no {f}: python3 plots/stability_all_modes.py {folder} --modes 20")
    z = np.load(f, allow_pickle=False)
    sg = np.asarray(z["sigma"])
    keep = sg.imag >= -1e-9 * np.maximum(np.abs(sg), 1e-300)                     # a complex pair is listed with its conjugate: once
    T = float(z["dt"]) * int(z["n_steps"])
    err = np.asarray(z["residual"], float) / np.maximum(np.abs(np.asarray(z["mu"])), 1e-300) / T
    if "spanwise_n" in z.files:                                                   # a 3D strip's Arnoldi (without the across-flow projection): its modes whose dominant n is 0 = the flowline modes
        keep &= np.asarray(z["spanwise_n"]) == 0
        nodes = node_numbers(z) if keep.any() else np.zeros(len(sg), int)
    else:                                                                          # a 2D flowline Arnoldi
        nodes = node_numbers_2d(z)
    return sg.real[keep], np.asarray(z["converged"], bool)[keep], nodes[keep], err[keep], float(np.asarray(z["p"])), np.abs(sg.imag[keep])


KAPPA_ROCK = float(os.environ.get("KAPPA_ROCK", str(3.0851 / (2780.0 * 700.0) * 365 * 86400)))      # m^2/yr: conductivity 3.0851 W/m/K, density 2780 kg/m^3, heat capacity 700 J/kg/K (case/parameters.lua)
FIT = os.environ.get("FIT", "spline")                                  # spline: a cubic spline THROUGH the converged points (default); poly: the least-squares polynomial of degree DEG
FITW = os.environ.get("FITW", "1") != "0"
FITFLOOR = float(os.environ.get("FITFLOOR", "0.0005"))
ERRSCALE = float(os.environ.get("ERRSCALE", "1"))


def mode_label(ids, i):
    return f"2D mode {int(ids[i]) - 1000}" if ids is not None and ids[i] >= 1000 else f"mode {int(i) if ids is None else int(ids[i])}"


def freq_path(out):
    return out[:-5] + "_freq.html" if out.endswith(".html") else out + "_freq.html"


def branch_page(datasets, out, deg=DEG, label=""):
    """datasets: list of dicts (name, k [rad/km], sig [/yr], nodes, lam, nsp, conv, pick, ids), one per Arnoldi run (the 100 km and the 300 km strip ...): the family of each as points
    (circle = converged, open = not), its own polynomial fit and maximum, the other families in grey. Writes the page. Returns {name: (peak k, peak sigma, coefficients)}"""
    import plotly.graph_objects as go
    fig = go.Figure()
    p2 = []                                                    # the frequency panel: one entry per run, drawn after the growth-rate traces

    def wl(a):                                                 # k (rad/km) -> wavelength (km), none for k = 0 (the 2D modes); the page has a toggle between the two x variables
        a = np.asarray(a, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(a > 0, 2 * np.pi / a, np.nan)

    COL = [("#1f5fbf", "#d62728", "circle"), ("#e07b00", "#6a1b9a", "square"), ("#2e8b57", "#8b4513", "diamond")]
    xk, xw = [], []                                            # the x of every trace in k and in wavelength, for the toggle buttons
    fits = {}
    for di, d in enumerate(datasets):
        col, fcol, sym = COL[di % len(COL)]
        k, sig, nodes, lam, nsp, conv, pick, ids, nm = d["k"], d["sig"], d["nodes"], d["lam"], d["nsp"], d["conv"], d["pick"], d["ids"], d["name"]
        other = ~pick & np.isfinite(k)
        err = np.asarray(d.get("err", np.full(len(k), np.nan)), float) * ERRSCALE
        eb = lambda sel, c: dict(type="data", array=np.where(np.isfinite(err[sel]), err[sel], 0.0), visible=True, color=c, thickness=1.3, width=3)
        fig.add_trace(go.Scatter(x=k[other], y=sig[other], mode="markers", name=f"{nm}: other families", legendgroup=nm, error_y=eb(other, "lightgrey"),
                                 marker=dict(color="lightgrey", size=7, symbol=[(("triangle-up" if nsp[i] == 0 else sym) + ("" if conv[i] else "-open")) for i in np.where(other)[0]]),
                                 text=[f"{nm}, {mode_label(ids, i)}: {int(nodes[i])} nodes, n = {int(nsp[i])}, wavelength {lam[i]:.3g} km, sigma {sig[i]:+.3e} /yr" for i in np.where(other)[0]], hoverinfo="text"))
        xk.append(k[other]); xw.append(wl(k[other]))
        idx = np.where(pick & np.isfinite(k))[0]
        best = {}                                              # only the highest point of each wavelength (k) is plotted and fitted
        for i in idx:
            q = round(float(k[i]), 7)
            if q not in best or sig[i] > sig[best[q]]:
                best[q] = i
        if len(best) < len(idx):
            print(f"{nm}: {len(idx) - len(best)} lower point(s) at a wavelength that has a higher one are left out")
        idx = np.array(sorted(best.values(), key=lambda i: k[i]), int)
        fig.add_trace(go.Scatter(x=k[idx], y=sig[idx], mode="markers", name=f"{nm}: {label}", legendgroup=nm, error_y=eb(idx, col),
                                 marker=dict(color=col, size=11, line=dict(width=1, color="white"), symbol=[(("triangle-up" if nsp[i] == 0 else sym) + ("" if conv[i] else "-open")) for i in idx]),
                                 text=[f"{nm}, {mode_label(ids, i)}: n = {int(nsp[i])}, wavelength {lam[i]:.3g} km, k = {k[i]:.4f} rad/km, sigma {sig[i]:+.4e} /yr"
                                       + ("" if conv[i] else " (not converged)") for i in idx], hoverinfo="text"))
        xk.append(k[idx]); xw.append(wl(k[idx]))
        om_all = np.asarray(d.get("om", np.full(len(k), np.nan)), float)
        p2.append(dict(k=k[idx], om=om_all[idx], err=err[idx], col=col, sym=sym, conv=conv[idx], nsp=nsp[idx], lam=lam[idx], ids=ids[idx], nm=nm,
                       ko=k[other], omo=om_all[other], erro=err[other]))
        kk, ss = k[idx], sig[idx]
        kf, sf = kk, ss
        ee = np.asarray(err[idx], float) / ERRSCALE
        rng_ = max(float(np.ptp(ss)), 1e-12)
        floor_ = FITFLOOR * rng_                                       # a converged mode: its error is this small, so the curve goes through it
        ee = np.where(conv[idx], floor_, np.where(np.isfinite(ee), np.maximum(ee, floor_), 0.1 * rng_))      # an unconverged one: its own error (0.1 x the range if unknown): the curve only passes within it
        if FIT == "poly" and len(np.unique(np.round(kf, 9))) > deg:
            c = np.polyfit(kf, sf, deg, w=1.0 / ee)
            fx = lambda t, c=c: np.polyval(c, t)                       # noqa: E731
            fname = f"degree {deg} fit"
        elif FIT != "poly" and len(kf) >= 3:
            from scipy.interpolate import UnivariateSpline
            sp = UnivariateSpline(kf, sf, w=1.0 / ee, k=min(3, len(kf) - 1), s=float(len(kf)))      # smoothing spline, weights 1/error: through the converged points, within the errors of the others
            fx = sp
            c = None
            nc = int(conv[idx].sum())
            fname = f"spline: through the {nc} converged mode{'s' if nc != 1 else ''}, within the error of the others"
        else:
            fx = None
        if fx is not None:
            xf = np.linspace(kf.min(), kf.max(), 600)
            yf = fx(xf)
            j = int(np.argmax(yf))
            fits[nm] = (float(xf[j]), float(yf[j]), c)
            fig.add_trace(go.Scatter(x=xf, y=yf, mode="lines", name=f"{nm}: {fname}", legendgroup=nm, line=dict(color=fcol, width=2.5)))
            xk.append(xf); xw.append(wl(xf))
            fig.add_trace(go.Scatter(x=[xf[j]], y=[yf[j]], mode="markers", legendgroup=nm,
                                     name=f"{nm}: fit maximum k = {xf[j]:.4f} rad/km (wavelength {(2 * np.pi / xf[j]) if xf[j] > 0 else float('inf'):.3g} km), sigma = {yf[j]:+.3e} /yr",
                                     marker=dict(color=fcol, size=14, symbol="star")))
            xk.append([xf[j]]); xw.append([wl(xf[j])])
        else:
            print(f"{nm}: only {len(kf)} point(s) to fit: no curve")
    fig.add_trace(go.Scatter(x=[0.0], y=[0.0], mode="markers", name="origin (k = 0, sigma = 0)", marker=dict(color="black", size=10, symbol="cross"),
                             hovertext=["k = 0, sigma = 0 (wavelength infinite: not drawn on the wavelength axis, nor on a log x axis)"], hoverinfo="text"))
    xk.append([0.0]); xw.append([np.nan])
    kd = np.linspace(0.0, max(float(np.nanmax(d["k"])) for d in datasets), 200)                  # the pure thermal diffusion of the bedrock, semi-infinite, T' = 0 at its surface (Tm = 273.15 K pinned): sigma = -kappa (k^2 + m^2), m > 0 continuous: no highest mode, the edge of the spectrum is -kappa k^2
    sd = -KAPPA_ROCK * (kd * 1e-3) ** 2                                                         # kappa in m^2/yr, k in rad/m
    fig.add_trace(go.Scatter(x=kd, y=sd, mode="lines", name=f"bedrock conduction, edge of the spectrum: -kappa k^2 (kappa = {KAPPA_ROCK:.1f} m^2/yr)", line=dict(color="black", width=1.5, dash="dash"),
                             hovertemplate="k %{x:.4f} rad/km<br>sigma %{y:.3e} /yr<extra>-kappa k^2</extra>"))
    xk.append(kd); xw.append(wl(kd))
    fq = lambda o: o / (2 * np.pi) * 1000.0                                                          # rad/yr -> cycles per 1000 yr
    pr = lambda o: np.where(o > 0, 2 * np.pi / np.where(o > 0, o, np.nan) / 1000.0, np.nan)          # the apparent period in 1000 yr (none for a stationary mode)
    have_om = any(np.isfinite(q["om"]).any() for q in p2)
    fig2 = go.Figure()                                                                               # the second page: the apparent frequency of the same points
    xk2, xw2, yf_, yp_ = [], [], [], []
    for q in p2:
        eo = np.where(np.isfinite(q["erro"]), fq(q["erro"]), 0.0)
        fig2.add_trace(go.Scatter(x=q["ko"], y=fq(q["omo"]), mode="markers", name=f"{q['nm']}: other families", legendgroup=q["nm"], hoverinfo="skip",
                                  error_y=dict(type="data", array=eo, visible=True, color="lightgrey", thickness=1.0, width=2),
                                  marker=dict(color="lightgrey", size=6)))
        xk2.append(q["ko"]); xw2.append(wl(q["ko"])); yf_.append(fq(q["omo"])); yp_.append(pr(q["omo"]))
        fig2.add_trace(go.Scatter(x=q["k"], y=fq(q["om"]), mode="markers", name=f"{q['nm']}: {label}", legendgroup=q["nm"],
                                  error_y=dict(type="data", array=np.where(np.isfinite(q["err"]), fq(q["err"]), 0.0), visible=True, color=q["col"], thickness=1.3, width=3),
                                  marker=dict(color=q["col"], size=10, line=dict(width=1, color="white"), symbol=[(("triangle-up" if q["nsp"][i] == 0 else q["sym"]) + ("" if q["conv"][i] else "-open")) for i in range(len(q["k"]))]),
                                  text=[f"{q['nm']}, {mode_label(q['ids'], i)}: n = {int(q['nsp'][i])}, wavelength {q['lam'][i]:.3g} km, apparent frequency {fq(q['om'][i]):.4g} cycles/kyr"
                                        + (f" (period {pr(q['om'][i:i + 1])[0]:.4g} kyr)" if q["om"][i] > 0 else " (stationary)") + ("" if q["conv"][i] else ", not converged") for i in range(len(q["k"]))],
                                  hoverinfo="text"))
        xk2.append(q["k"]); xw2.append(wl(q["k"])); yf_.append(fq(q["om"])); yp_.append(pr(q["om"]))
    if not have_om:
        print("no frequency in these tables (written before the omega column): rebuild them with plots/stability_modes.sh for the frequency page")
    fig.add_hline(y=0.0, line=dict(color="black", width=1, dash="dot"))
    ttl = lambda w: f"lowest flowline mode: growth rate against spanwise {'wavelength' if w else 'wavenumber'} ({label})"
    xt = ("spanwise wavenumber k = 2 pi / wavelength (rad/km)", "spanwise wavelength (km)")
    bar = dict(type="buttons", direction="right", xanchor="left", y=1.02, yanchor="bottom", showactive=True, active=0)
    yt2 = ("apparent frequency |arg mu| / (2 pi T) (cycles per 1000 yr; aliased: the map is sampled every T)", "apparent period (1000 yr)")
    fig.update_layout(title=dict(text=ttl(False), x=0.01, y=0.97, yanchor="top"), xaxis_title=xt[0], yaxis_title="growth rate sigma (/yr)", height=720, template="plotly_white",
                      margin=dict(t=140), legend=dict(x=1.02, xanchor="left", y=1, yanchor="top", groupclick="toggleitem"),
                      updatemenus=[dict(bar, x=0.0, buttons=[                                            # the x variable
                                       dict(label="wavenumber k", method="update", args=[{"x": [list(a) for a in xk]}, {"xaxis.title.text": xt[0], "xaxis.autorange": True, "title.text": ttl(False)}]),
                                       dict(label="wavelength", method="update", args=[{"x": [list(a) for a in xw]}, {"xaxis.title.text": xt[1], "xaxis.autorange": True, "title.text": ttl(True)}])]),
                                   dict(bar, x=0.3, buttons=[                                            # the x scale
                                       dict(label="linear x", method="relayout", args=[{"xaxis.type": "linear", "xaxis.autorange": True}]),
                                       dict(label="log x", method="relayout", args=[{"xaxis.type": "log", "xaxis.autorange": True}])])])
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out}")
    if have_om:
        out2 = freq_path(out)
        t2 = lambda w: f"apparent frequency of the same modes against spanwise {'wavelength' if w else 'wavenumber'} ({label}); the map is sampled every T, so frequencies are aliased"
        fig2.add_hline(y=0.0, line=dict(color="black", width=1, dash="dot"))
        fig2.update_layout(title=dict(text=t2(False), x=0.01, y=0.97, yanchor="top"), xaxis_title=xt[0], yaxis_title=yt2[0], height=720, template="plotly_white",
                           margin=dict(t=140), legend=dict(x=1.02, xanchor="left", y=1, yanchor="top", groupclick="toggleitem"),
                           updatemenus=[dict(bar, x=0.0, buttons=[
                                            dict(label="wavenumber k", method="update", args=[{"x": [list(a) for a in xk2]}, {"xaxis.title.text": xt[0], "xaxis.autorange": True, "title.text": t2(False)}]),
                                            dict(label="wavelength", method="update", args=[{"x": [list(a) for a in xw2]}, {"xaxis.title.text": xt[1], "xaxis.autorange": True, "title.text": t2(True)}])]),
                                        dict(bar, x=0.3, buttons=[
                                            dict(label="linear x", method="relayout", args=[{"xaxis.type": "linear", "xaxis.autorange": True}]),
                                            dict(label="log x", method="relayout", args=[{"xaxis.type": "log", "xaxis.autorange": True}])]),
                                        dict(bar, x=0.6, buttons=[
                                            dict(label="frequency", method="update", args=[{"y": yf_}, {"yaxis.title.text": yt2[0], "yaxis.autorange": True}]),
                                            dict(label="period", method="update", args=[{"y": yp_}, {"yaxis.title.text": yt2[1], "yaxis.autorange": True}])])])
        fig2.write_html(out2, include_plotlyjs="cdn")
        print(f"wrote {out2}")
    return fits


def load_table(f):
    """one run's table: the arrays of branch_page (k with k = 0 for the n = 0 modes), a name from the file name (w300 in it: the 300 km strip)"""
    import re
    T = np.atleast_1d(np.genfromtxt(f, delimiter=",", names=True))
    if os.environ.get("NO_K0", "") not in ("", "0"):                 # NO_K0=1: leave out the kx = 0 (n = 0, 2D flowline) modes
        T = T[T["n"] > 0]
    if os.environ.get("CONV_ONLY", "") not in ("", "0"):             # CONV_ONLY=1: only the converged modes
        T = T[T["converged"].astype(bool)]
    sig, nsp, lam, conv, nodes, ids = T["sigma"], T["n"], T["wavelength_km"], T["converged"].astype(bool), T["nodes"], T["mode"].astype(int)
    k = np.where(nsp == 0, 0.0, np.where(np.isfinite(lam) & (lam > 0), 2 * np.pi / np.where(lam > 0, lam, np.nan), np.nan))      # n = 0: the 2D modes, k = 0
    m = re.search(r"w(\d+)", os.path.basename(f))
    err = T["sigma_err"] if "sigma_err" in T.dtype.names else np.full(len(sig), np.nan)
    om = T["omega"] if "omega" in T.dtype.names else np.full(len(sig), np.nan)
    nm_ = f"{m.group(1)} km strip" if m else "100 km strip"
    if "family" in os.path.basename(f):
        nm_ += ", projected on the lowest family"
    return dict(name=nm_, err=err, om=om, k=k, sig=sig, nodes=nodes, lam=lam, nsp=nsp, conv=conv, ids=ids)


def plot_tables(files, out):
    """the lowest flowline family of one or several runs' tables (plots/plot_mode_branch.py A.csv [B.csv ...] [OUT.html])"""
    allm = os.environ.get("CONVONLY") != "1"
    D = [load_table(f) for f in files]
    for d in D:
        d["usable"] = np.isfinite(d["k"]) & (d["conv"] | allm)
        if not d["usable"].any():
            raise SystemExit(f"{d['name']}: no usable mode (none with a finite wavelength)")
    K = int(os.environ["NODES"]) if "NODES" in os.environ else min(int(d["nodes"][d["usable"]].min()) for d in D)
    for d in D:
        d["pick"] = d["usable"] & (d["nodes"] == K)
        print(f"{d['name']}: {len(d['sig'])} modes, {int(d['conv'].sum())} converged; families (nodes: modes): " +
              ", ".join(f"{int(v)}: {int(((d['nodes'] == v) & d['usable']).sum())}" for v in sorted(set(d['nodes'][d['usable']]))))
        print(f"  the family with {K} node{'' if K == 1 else 's'}: {int(d['pick'].sum())} modes")
        print("    mode        n   wavelength km   k rad/km     sigma /yr   converged")
        for i in np.where(d["pick"])[0]:
            print(f"    {mode_label(d['ids'], i):>9s} {int(d['nsp'][i]):3d} {d['lam'][i]:12.4g} {d['k'][i]:10.4f} {d['sig'][i]:+12.4e}   {bool(d['conv'][i])}")
    fits = branch_page(D, out, label=f"{K} node{'' if K == 1 else 's'}")
    for nm, fit in fits.items():
        print(f"{nm}: fit maximum k = {fit[0]:.4f} rad/km, wavelength {(2 * np.pi / fit[0]) if fit[0] > 0 else float('inf'):.3g} km, sigma = {fit[1]:+.4e} /yr")
    if os.environ.get("SHOW", "1") == "1":
        import webbrowser
        webbrowser.open("file://" + os.path.abspath(out))
        if os.path.exists(freq_path(out)) and os.path.getmtime(freq_path(out)) >= os.path.getmtime(out) - 60:
            webbrowser.open("file://" + os.path.abspath(freq_path(out)))


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    csvs = [a for a in sys.argv[1:] if a.endswith(".csv")]
    if csvs and not os.environ.get("TABLE"):
        outs = [a for a in sys.argv[1:] if a.endswith(".html")]
        return plot_tables(csvs, outs[0] if outs else os.path.join(os.path.dirname(os.path.abspath(csvs[0])), "mode_branch.html"))
    f = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(f)), "mode_branch.html")
    if f.endswith(".csv"):                                  # the small table written by TABLE= on the cluster (no eigenvectors needed)
        T = np.genfromtxt(f, delimiter=",", names=True)
        sig, nsp, lam, conv, nodes, ids = T["sigma"], T["n"], T["wavelength_km"], T["converged"].astype(bool), T["nodes"], T["mode"].astype(int)
    else:
        z = np.load(f, allow_pickle=False)
        sig = np.asarray(z["sigma"]).real
        conv = np.asarray(z["converged"], bool)
        nsp = np.asarray(z["spanwise_n"], float)
        lam = np.asarray(z["spanwise_wavelength"], float) / 1e3
        nodes = node_numbers(z)
        ids = np.arange(len(sig))
        if os.environ.get("TABLE"):
            with open(os.environ["TABLE"], "w") as fh:
                T_ = float(z["dt"]) * int(z["n_steps"])                                    # sigma = ln|mu| / T: an error of the Ritz value, residual / |mu|, is an error of sigma of residual / (|mu| T)
                serr = np.asarray(z["residual"], float) / np.maximum(np.abs(np.asarray(z["mu"])), 1e-300) / T_
                fh.write("mode,n,wavelength_km,sigma,converged,nodes,sigma_err,omega\n")
                om_ = np.abs(np.asarray(z["sigma"]).imag)                                      # the apparent angular frequency |arg mu| / T (rad/yr): aliased, the map is sampled every T
                for i in range(len(sig)):
                    fh.write(f"{i},{int(nsp[i])},{lam[i]:.9g},{sig[i]:.9e},{int(conv[i])},{int(nodes[i])},{serr[i]:.6e},{om_[i]:.6e}\n")
                n2 = 0
                if os.environ.get("TABLE2D"):                                              # the kx = 0 modes of the 2D Arnoldi the strip is based on: n = 0, wavelength inf, ids 1000 + i
                    s2, c2, nd2, e2, p2, o2 = rows_2d(os.environ["TABLE2D"])
                    if len(s2) == 0:
                        print(f"*** {os.environ['TABLE2D']}: no mode with n = 0 among its Ritz pairs: no kx = 0 modes added")
                    p3 = float(np.asarray(z["p"])) if "p" in z.files else float("nan")
                    print(f"2D Arnoldi {os.environ['TABLE2D']}: Tsurf {p2:.4f} K; the 3D state: {p3:.4f} K" + ("" if abs(p2 - p3) < 1e-3 else "   *** NOT THE SAME STATE: check D2 ***"))
                    for i in range(len(s2)):
                        fh.write(f"{1000 + i},0,inf,{s2[i]:.9e},{int(c2[i])},{int(nd2[i])},{e2[i]:.6e},{o2[i]:.6e}\n")
                    n2 = len(s2)
            print(f"wrote the table {os.environ['TABLE']} ({len(sig)} modes" + (f" + {n2} 2D modes)" if n2 else ")"))
        if os.environ.get("NOPLOT") == "1":
            return
    raise SystemExit("plot from the table: python3 plots/plot_mode_branch.py modes.csv (write it with TABLE=modes.csv NOPLOT=1 first)")


if __name__ == "__main__":
    main()
