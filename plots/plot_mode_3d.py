#!/usr/bin/env python3
"""
One eigenmode of a 3D-strip stability analysis (`ess stability --spanwise`): maps over x and y of the
basal-temperature and surface perturbations, the across-flow spectrum of every mode, and the leading
modes' growth rates against spanwise wavelength.

Press Run in an IDE (settings below), or:
    python plots/plot_mode_3d.py work/land_margin_3d/stability/<label>_spanwise/stability.npz [first mode]
One page, a slider through all modes (and the imaginary part of each). Along-flow section (x-z) of the temperature perturbation and bed/surface lines at the
stripe of largest rms bed perturbation (STRIPE=max: the one holding the largest single value; Y_KM=<y in km> to fix the y of the section).
(stability_all.npz of plots/stability_all_modes.py --spanwise works too: every Ritz pair of the checkpoint, also of a run still going.)
Needs numpy and plotly. Eigenvectors have arbitrary scale and sign; complex modes show the real part.
"""
import os
import sys
import webbrowser

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
from ess.statefile import StateLayout  # noqa: E402
from plot_section import binned  # noqa: E402

# ---- settings for pressing Run (paths relative to the repository)
FILE = "work/land_margin_3d/stability/steady_p268.228_spanwise/stability.npz"
MODE = 0
SHOW = True


def records(z, prefix):
    return {k.split("::", 1)[1]: (z[k], z[prefix + "vals::" + k.split("::", 1)[1]])
            for k in z.files if k.startswith(prefix + "gids::")}


def look(rec, name, g):
    key = next(k for k in rec if k.lower() == name)
    gc, vc = rec[key]
    return vc[np.searchsorted(gc, g)]


def grid(x, y, v):
    """Values on the structured (x, y) node grid of the strip: unique x by unique y."""
    xk, yk = np.round(x, 0), np.round(y, 0)
    ux, uy = np.unique(xk), np.unique(yk)
    G = np.full((len(uy), len(ux)), np.nan)
    G[np.searchsorted(uy, yk), np.searchsorted(ux, xk)] = v
    return ux, uy, G


FAM_TOL = float(os.environ.get("FAM_TOL", "0.95"))     # env FAM_TOL: two modes are one flowline family when their along-flow profiles correlate at least this much
FAM_COLOURS = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]


def cluster_profiles(P, order, tol):
    """Greedy grouping of the rows of P (one complex along-flow profile per mode) by their overlap |<p_i, p_j>| / (|p_i||p_j|): invariant
    to a complex scalar (the cos/sin phase, the normalisation), sensitive to where a profile changes sign. The modes are taken in `order`
    (largest |mu| first); a mode joins the family whose leading member it overlaps best, when that is >= tol, else it starts a new family.
    Returns the family index of every mode (0 = the leading mode's family) and the overlap matrix."""
    Q = np.nan_to_num(np.asarray(P, complex))
    nrm = np.linalg.norm(Q, axis=1)
    Q = Q / np.where(nrm > 0, nrm, 1.0)[:, None]
    C = np.abs(Q @ Q.conj().T)
    fam, reps = np.full(len(Q), -1), []
    for i in order:
        best = max(range(len(reps)), key=lambda f: C[i, reps[f]], default=None)
        if best is not None and C[i, reps[best]] >= tol:
            fam[i] = best
        else:
            reps.append(i)
            fam[i] = len(reps) - 1
    return fam, C


NODE_FLOOR = float(os.environ.get("NODE_FLOOR", "1e-3"))   # env NODE_FLOOR: a node is counted where the profile is above this fraction of its maximum (the decaying tail up to there is included)
NODE_LOBE = float(os.environ.get("NODE_LOBE", "0.03"))   # env NODE_LOBE: a lobe (run of one sign) must peak above this fraction of the profile maximum to count: wiggles of noise around zero are ignored (0: every sign change counts)
NODE_PLUS = int(os.environ.get("NODE_PLUS", "1"))          # env NODE_PLUS: added to the sign changes: the decay of the tail to zero counts as a node (0 to count only the sign changes)
NODE_FIELD = os.environ.get("NODE_FIELD", "surface")      # env NODE_FIELD=bed: the nodes counted on the bed temperature profile instead of the surface perturbation
INTERP = os.environ.get("INTERP", "cubic")                 # env INTERP=linear: the colour surface between the modes (cubic: Clough-Tocher, smooth; clipped to the range of the modes' sigma)
GROUP = os.environ.get("GROUP", "nodes")                   # env GROUP=overlap: the families by profile overlap (FAM_TOL) instead of by the number of nodes


PARULA = [(0.2422, 0.1504, 0.6603), (0.2810, 0.3228, 0.9579), (0.1786, 0.5289, 0.9682), (0.0689, 0.6948, 0.8394),
          (0.2161, 0.7843, 0.5923), (0.6720, 0.7793, 0.2227), (0.9970, 0.7659, 0.2199), (0.9769, 0.9839, 0.0805)]


def growth_colorscale(zmin, zmax):
    """parula above zero, greys below it (light near zero, dark at the most negative), the break at 0 on the colour bar"""
    rgb = lambda c: f"rgb({int(round(255 * c[0]))},{int(round(255 * c[1]))},{int(round(255 * c[2]))})"
    pos = [[0.0, rgb(c)] for c in PARULA]
    neg = [(0.35, 0.35, 0.35), (0.55, 0.55, 0.55), (0.75, 0.75, 0.75), (0.9, 0.9, 0.9)]          # dark -> light, towards 0
    if zmin >= 0:
        return [[i / (len(PARULA) - 1), rgb(c)] for i, c in enumerate(PARULA)]
    if zmax <= 0:
        return [[i / (len(neg) - 1), rgb(c)] for i, c in enumerate(neg)]
    f0 = -zmin / (zmax - zmin)
    sc = [[f0 * i / (len(neg) - 1), rgb(c)] for i, c in enumerate(neg)]
    sc[-1][0] = max(f0 - 1e-6, sc[-2][0] + 1e-9)
    sc += [[f0 + (1 - f0) * i / (len(PARULA) - 1), rgb(c)] for i, c in enumerate(PARULA)]
    sc[-1][0] = 1.0
    return sc


def sign_changes(p, lobe):
    """the sign changes of a profile that are robust to noise: a run of one sign counts only if its peak |p| reaches `lobe`; the weaker runs (wiggles around zero) are dropped
    and the runs of the same sign on either side of them merge, so a noisy zero crossing is one node, not three"""
    p = np.asarray(p, float)
    p = p[p != 0]
    if len(p) < 2:
        return 0
    s = np.sign(p)
    cut = np.flatnonzero(s[1:] != s[:-1]) + 1
    runs = np.split(np.arange(len(p)), cut)
    sg = [int(s[r[0]]) for r in runs if np.abs(p[r]).max() >= lobe]
    return int(sum(1 for a, b in zip(sg[:-1], sg[1:]) if a != b))


def count_nodes(a, floor):
    """The nodes (sign changes) of a complex along-flow profile a(x): the global complex phase is rotated away so that the real part is the
    dominant one, then the sign changes of the real part between the points where |a| >= floor x max|a| (so the decaying tail counts as far
    as the profile is above the floor). Returns (nodes of the real part, nodes of the imaginary part: 0 for a real mode)."""
    a = np.nan_to_num(np.asarray(a, complex))
    amp = np.abs(a)
    if not amp.max() > 0:
        return 0, 0
    r = a * np.exp(-0.5j * np.angle(np.sum(a * a)))
    keep = amp >= floor * amp.max()
    out = []
    for k_, part in enumerate((r.real, r.imag)):
        if k_ == 1 and np.linalg.norm(r.imag) < 1e-3 * np.linalg.norm(r.real):
            out.append(0)                                                    # a real mode: its imaginary part is only noise
            continue
        out.append(sign_changes(part[keep], NODE_LOBE * np.abs(part).max()))
    return out[0], out[1]


def main():
    f = sys.argv[1] if len(sys.argv) > 1 else FILE
    f = f if os.path.isabs(f) else os.path.join(REPO, f)
    first = int(sys.argv[2]) if len(sys.argv) > 2 else MODE
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    z = np.load(f, allow_pickle=False)
    lay = StateLayout.from_npz(z)
    V = z["vectors"]
    nm = V.shape[1]
    gids = {b.name: b.gids for b in lay.blocks}
    diag, frozen = records(z, "diag_"), records(z, "frozen_")
    tname = next(n for n in lay.names if n.lower() == "temperature")
    zname = next(n for n in lay.names if n.lower() == "zs")
    gb = frozen[next(k for k in frozen if k.lower() == "coldtempmask")][0]      # bed nodes: those carrying the cold/temperate mask
    xb, yb = look(diag, "coordinate 1", gb), look(diag, "coordinate 2", gb)
    gs = gids[zname]
    xs, ys = look(diag, "coordinate 1", gs), look(diag, "coordinate 2", gs)
    gT = gids[tname]                                                              # every temperature node: for the sections
    xT, yT, zT = (look(diag, f"coordinate {c}", gT) for c in (1, 2, 3))
    yTr = np.round(yT, 0)
    zbed = look(diag, "coordinate 3", gb)                                          # bed elevation: the section keeps only the ice above it
    ibT = np.searchsorted(gT, gb)
    has_span = "spanwise_n" in z.files
    mu, sigma, conv = z["mu"], z["sigma"], z["converged"]
    y_fix = os.environ.get("Y_KM")

    rows = 6 if has_span else 4
    titles = ["basal temperature perturbation (K, scaled to max 1); dashed: the section's y",
              "surface perturbation (m, scaled to max 1)",
              "section along the flow (x-z) of the temperature perturbation at that y (scaled to max 1)",
              "along the flow at that y: bed temperature and surface perturbation (each scaled to max 1 over the strip)"]
    if has_span:
        titles += ["across-flow spectrum of each mode (energy fraction in n)",
                   "growth rate sigma: number of nodes along the flow against the spanwise wavenumber k = 2 pi / wavelength (parula: growing, grey: decaying)"]
    fig = make_subplots(rows=rows, cols=1, subplot_titles=titles, vertical_spacing=0.045)
    r_sp = 5
    if has_span:                                                                  # static traces first: 0 spectrum, 1 growth rate
        S = z["spanwise_spectrum"]
        fig.add_trace(go.Heatmap(z=S, x=np.arange(S.shape[1]), y=np.arange(S.shape[0]), colorscale="Viridis",
                                 colorbar=dict(len=0.12, y=1 - (r_sp - 0.5) / rows, title="fraction"),
                                 hovertemplate="mode %{y}<br>n %{x}<br>%{z:.2f}<extra></extra>"), r_sp, 1)
        fig.update_xaxes(title_text="n (across-flow wavenumber: wavelength W/n periodic, 2W/n walls)", row=r_sp, col=1)
        fig.update_yaxes(title_text="mode", row=r_sp, col=1)
        lam = z["spanwise_wavelength"] / 1e3
        prof, nodes = [], []                                                      # every mode's complex along-flow profile at its own wavelength: the bed T and surface perturbation
        for i in range(nm):                                                       # projected on exp(-i 2 pi y / lambda) over y (cos and sin together: the phase drops out)
            sr, si = lay.split(V[:, i].real), lay.split(V[:, i].imag)
            lam_i = float(z["spanwise_wavelength"][i])
            parts, nd = [], []
            for xx, yy, nme, ind in ((xb, yb, tname, ibT), (xs, ys, zname, None)):
                fr = sr[nme] if ind is None else sr[nme][ind]
                fi = si[nme] if ind is None else si[nme][ind]
                _, uy_, Gr = grid(xx, yy, fr)
                _, _, Gi = grid(xx, yy, fi)
                ker = np.exp(-2j * np.pi * uy_ / lam_i) if np.isfinite(lam_i) and lam_i > 0 else np.ones(len(uy_))
                a_ = np.nansum(np.nan_to_num(Gr + 1j * Gi) * ker[:, None], axis=0)
                nd.append(count_nodes(a_, NODE_FLOOR))
                parts.append(a_ / (np.linalg.norm(a_) or 1.0))
            prof.append(np.concatenate(parts))
            nodes.append(nd)                                                      # [(bed T real, imag), (surface real, imag)]
        fidx = 0 if NODE_FIELD == "bed" else 1                                       # nodes[i] = [(bed T re, im), (surface re, im)]
        nb = np.array([nd[fidx][0] for nd in nodes]) + NODE_PLUS                   # sign changes of that profile's real part (+1: the tail's decay to zero)
        if GROUP == "overlap":
            fam, Cov = cluster_profiles(np.array(prof), np.argsort(-np.abs(mu)), FAM_TOL)
            flab = [f"family {k_ + 1}" for k_ in range(int(fam.max()) + 1)]
            print(f"flowline families by overlap |<p_i,p_j>| >= {FAM_TOL:g} (env FAM_TOL); overlap matrix of modes 0..{min(nm, 14) - 1}:")
            for i in range(min(nm, 14)):
                print(f"  {i:2d} " + " ".join(f"{Cov[i, j]:.2f}" for j in range(min(nm, 14))))
        else:                                                                     # by the number of nodes of the bed temperature profile (real part, decaying tail included)
            keys = sorted(set(int(v) for v in nb))
            fam = np.array([keys.index(int(v)) for v in nb])
            flab = [f"{k_} node{'' if k_ == 1 else 's'}" for k_ in keys]
            print(f"nodes of every mode's flowline profile (sign changes where |profile| >= {NODE_FLOOR:g} x its max, env NODE_FLOOR; families by the {NODE_FIELD} profile's real part):")
            print(f"  (sign changes of the real / imaginary part; nodes of the map = the {NODE_FIELD} real part + {NODE_PLUS})")
            print("  mode  bedT(re,im)  surface(re,im)  nodes   n   wavelength km   sigma /yr")
            for i in range(nm):
                print(f"  {i:3d}   {nodes[i][0][0]:2d},{nodes[i][0][1]:2d}        {nodes[i][1][0]:2d},{nodes[i][1][1]:2d}      {int(nb[i]):3d}   {int(z['spanwise_n'][i]):3d}   {lam[i]:10.3g}   {sigma[i].real:+.3e}")
        print("families:")
        for k_ in range(int(fam.max()) + 1):
            m_ = [int(i) for i in np.where(fam == k_)[0]]
            print(f"  {flab[k_]}: modes {m_}; n = {[int(z['spanwise_n'][i]) for i in m_]}; sigma = {[float(f'{sigma[i].real:.3g}') for i in m_]}")
        nsp = np.asarray(z["spanwise_n"], float)
        xl = np.log10(np.maximum(nsp, 0.5))                                        # the map, both axes logarithmic: each mode a point (log10 n, log10 nodes along the flow); the leading (largest sigma) mode of a cell if several coincide
        cells = {}
        for i in range(nm):
            k_ = (round(float(xl[i]), 6), int(nb[i]))
            if k_ not in cells or sigma[i].real > sigma[cells[k_]].real:
                cells[k_] = i
        lead = np.array(sorted(cells.values()))
        kw = 2 * np.pi / lam                                                       # the spanwise wavenumber 2 pi / wavelength (rad/km)
        px, py, pz = np.log10(np.maximum(nb[lead].astype(float), 0.5)), np.log10(kw[lead]), sigma.real[lead]     # x: nodes along the flow, y: the spanwise wavenumber k (both log10)
        LINE = os.environ.get("LINE") == "1" or len(set(int(v) for v in nb[lead])) == 1                  # one node row (the projected Arnoldi: one family): a line plot sigma against k, not a colour map
        if LINE:
            kk_ = kw[lead]
            for nd_ in sorted(set(int(v) for v in nb[lead])):
                m_ = [j for j in range(len(lead)) if int(nb[lead][j]) == nd_]
                m_.sort(key=lambda j: kk_[j])
                fig.add_trace(go.Scatter(x=[kk_[j] for j in m_], y=[pz[j] for j in m_], mode="lines+markers+text", text=[str(lead[j]) for j in m_], textposition="top center",
                                         name=f"{nd_} node" + ("" if nd_ == 1 else "s"), line=dict(width=1.5),
                                         marker=dict(size=10, symbol=["circle" if conv[lead[j]] else "diamond" for j in m_], line=dict(color="black", width=1)),
                                         customdata=np.column_stack([lam[lead][m_], nsp[lead][m_], nb[lead][m_]]),
                                         hovertemplate="mode %{text}<br>k = %{x:.3g} rad/km (n = %{customdata[1]:.0f}, wavelength %{customdata[0]:.3g} km)<br>%{customdata[2]:.0f} nodes along the flow<br>sigma %{y:+.3e} /yr<extra></extra>"), r_sp + 1, 1)
            fig.add_hline(y=0, line=dict(color="grey", width=1, dash="dot"), row=r_sp + 1, col=1)
            fig.update_xaxes(type="log", title_text="spanwise wavenumber k = 2 pi / wavelength (rad/km, log scale); label = mode number, diamond = not converged", row=r_sp + 1, col=1)
            fig.update_yaxes(title_text="growth rate sigma (1/yr)", row=r_sp + 1, col=1)
        else:
            zmax_, zmin_ = float(pz.max()), float(pz.min())
            zmin_ = max(zmin_, -zmax_) if zmax_ > 0 else zmin_                     # symmetric about 0 when there are growing modes: the greys saturate at -max
            csc = growth_colorscale(zmin_, zmax_)
            gx = np.linspace(px.min(), px.max(), 300)
            y0, y1 = (py.min(), py.max()) if np.ptp(py) > 0 else (py.min() - 0.5, py.max() + 0.5)
            gy = np.linspace(y0, y1, 120)
            Zi = None
            try:                                                                       # linear interpolation between the points (Delaunay), on axes scaled to 0..1
                from scipy.interpolate import griddata
                sx_, sy_ = (np.ptp(px) or 1.0), (np.ptp(py) or 1.0)
                GX, GY = np.meshgrid(gx, gy)
                if np.ptp(px) > 0 and np.ptp(py) > 0:
                    src_, dst_ = ((px - px.min()) / sx_, (py - py.min()) / sy_), ((GX - px.min()) / sx_, (GY - py.min()) / sy_)
                    try:
                        Zi = griddata(src_, pz, dst_, method=INTERP)
                    except Exception as e2_:                                           # noqa: BLE001  (cubic needs at least 3 points that are not on a line)
                        print(f"colour surface: {INTERP} failed ({e2_!r}); linear")
                        Zi = griddata(src_, pz, dst_, method="linear")
                    if INTERP == "cubic":
                        Zi = np.clip(Zi, pz.min(), pz.max())                            # a cubic can overshoot: no stronger extreme than the modes'

            except Exception as e_:                                                    # noqa: BLE001  (no scipy, or the points are collinear)
                print(f"colour surface: {e_!r}")
            if Zi is None or not np.isfinite(Zi).any():
                if np.ptp(py) == 0 and len(px) > 1:                                    # one node row: interpolate along it, over a band around the row
                    o_ = np.argsort(px)
                    Zi = np.tile(np.interp(gx, px[o_], pz[o_]), (len(gy), 1))
                elif np.ptp(px) == 0 and len(py) > 1:                                  # one wavelength: along the nodes
                    o_ = np.argsort(py)
                    Zi = np.tile(np.interp(gy, py[o_], pz[o_])[:, None], (1, len(gx)))
                else:
                    Zi = None
                    print("colour surface: not interpolated (needs scipy and points that are not on a line)")
            if Zi is not None:
                fig.add_trace(go.Heatmap(x=gx, y=gy, z=Zi, colorscale=csc, zmin=zmin_, zmax=zmax_, hoverinfo="skip", zsmooth="best",
                                         colorbar=dict(len=0.12, y=1 - (r_sp + 0.5) / rows, title="sigma (1/yr)")), r_sp + 1, 1)
            fig.add_trace(go.Scatter(x=px, y=py, mode="markers+text", text=[str(i) for i in lead], textposition="top center",
                                     marker=dict(size=13, color=pz, colorscale=csc, cmin=zmin_, cmax=zmax_, showscale=(Zi is None),
                                                 symbol=["circle" if conv[i] else "diamond" for i in lead], line=dict(color="black", width=1.2)),
                                     customdata=np.column_stack([lam[lead], pz, nsp[lead], nb[lead], kw[lead]]),
                                     hovertemplate="mode %{text}<br>k = %{customdata[4]:.3g} rad/km (n = %{customdata[2]:.0f}, wavelength %{customdata[0]:.3g} km)<br>%{customdata[3]:.0f} nodes along the flow<br>sigma %{customdata[1]:+.3e} /yr<extra></extra>"),
                          r_sp + 1, 1)
            nx_ = [v for v in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100) if px.min() - 0.02 <= np.log10(v) <= px.max() + 0.02]
            fig.update_xaxes(tickmode="array", tickvals=[float(np.log10(v)) for v in nx_], ticktext=[str(v) for v in nx_], row=r_sp + 1, col=1)
            ky_ = [m_ * 10.0 ** e_ for e_ in range(-4, 3) for m_ in (1, 2, 5) if py.min() - 0.05 <= np.log10(m_ * 10.0 ** e_) <= py.max() + 0.05]
            fig.update_yaxes(tickmode="array", tickvals=[float(np.log10(v)) for v in ky_], ticktext=[f"{v:g}" for v in ky_], row=r_sp + 1, col=1)
            fig.update_xaxes(title_text=f"nodes along the flow of the {NODE_FIELD} profile (log scale; sign changes + 1: the decaying tail counts); points = modes (label = mode number, diamond = not converged), colours interpolated between them", row=r_sp + 1, col=1)
            fig.update_yaxes(title_text="spanwise wavenumber k = 2 pi / wavelength (rad/km, log scale; hover for n and km)", row=r_sp + 1, col=1)
    nstat = len(fig.data)
    combos = [(i, part) for i in range(nm) for part in ("real", "imag")]
    NT = 6                                                                        # traces per (mode, part)
    ystars = []
    for k, (i, part) in enumerate(combos):
        v = V[:, i].real if part == "real" else V[:, i].imag
        split = lay.split(v)
        vis = (k == 2 * first)
        ux, uy, Gb = grid(xb, yb, split[tname][ibT])
        uxs, uys, Gs = grid(xs, ys, split[zname])
        nb, ns = (np.nanmax(np.abs(Gb)) or 1.0), (np.nanmax(np.abs(Gs)) or 1.0)
        Gb, Gs = Gb / nb, Gs / ns
        if y_fix is not None:
            iy = int(np.argmin(np.abs(uy - float(y_fix) * 1e3)))
        else:
            if os.environ.get("STRIPE", "rms") == "max":
                iy = int(np.nanargmax(np.nanmax(np.abs(Gb), axis=1)))              # the stripe holding the single largest bed value (one hot pixel can decide it)
            else:
                iy = int(np.nanargmax(np.nanmean(np.nan_to_num(Gb) ** 2, axis=1)))  # the stripe with the largest rms bed perturbation along the flow: not decided by one pixel (STRIPE=max: the old choice)
        ystar = uy[iy]
        ystars.append(ystar)
        for r, G in ((1, Gb), (2, Gs)):
            fig.add_trace(go.Heatmap(x=ux / 1e3, y=uy / 1e3, z=G, colorscale="RdBu_r", zmin=-1, zmax=1, visible=vis,
                                     showscale=(r == 1), colorbar=dict(len=0.12, y=1 - 0.5 / rows, title="rel."),
                                     hovertemplate="x %{x:.1f} km<br>y %{y:.2f} km<br>%{z:.3g}<extra></extra>"), r, 1)
        fig.add_trace(go.Scatter(x=[ux[0] / 1e3, ux[-1] / 1e3], y=[ystar / 1e3] * 2, mode="lines", visible=vis, hoverinfo="skip", showlegend=False,
                                 line=dict(color="black", width=1, dash="dash")), 1, 1)
        sel = yTr == ystar                                                        # the section: the nodes of this y, ice only (no bedrock)
        mb = np.round(yb, 0) == ystar
        ob = np.argsort(xb[mb])
        sel &= zT >= np.interp(xT, xb[mb][ob], zbed[mb][ob]) - 1e-3
        xg, zg, Gt = binned(xT[sel], zT[sel], split[tname][sel], 60, 500)
        Gt = Gt / (np.nanmax(np.abs(Gt)) or 1.0)
        fig.add_trace(go.Heatmap(x=xg / 1e3, y=zg, z=Gt, colorscale="RdBu_r", zmin=-1, zmax=1, visible=vis, showscale=True,
                                 colorbar=dict(len=0.12, y=1 - 2.5 / rows, title="rel."),
                                 hovertemplate="x %{x:.1f} km<br>z %{y:.0f} m<br>%{z:.3g}<extra></extra>"), 3, 1)
        fig.add_trace(go.Scatter(x=ux / 1e3, y=Gb[iy], mode="lines", visible=vis, showlegend=False, name="bed T", line=dict(color="#d62728"),
                                 hovertemplate="x %{x:.1f} km<br>%{y:.3g}<extra>bed T</extra>"), 4, 1)
        fig.add_trace(go.Scatter(x=uxs / 1e3, y=Gs[int(np.argmin(np.abs(uys - ystar)))], mode="lines", visible=vis, showlegend=False, name="surface",
                                 line=dict(color="#1f77b4"), hovertemplate="x %{x:.1f} km<br>%{y:.3g}<extra>surface</extra>"), 4, 1)
    for r in (1, 2):
        fig.update_yaxes(title_text="y (km)", row=r, col=1)
        fig.update_xaxes(title_text="x (km)", row=r, col=1)
    fig.update_yaxes(title_text="z (m)", row=3, col=1)
    fig.update_xaxes(title_text="x (km)", row=3, col=1)
    fig.update_yaxes(title_text="scaled", row=4, col=1)
    fig.update_xaxes(title_text="x (km)", row=4, col=1)

    def head(k):
        i, part = combos[k]
        return (f"mode {i} ({part} part): |mu| = {abs(mu[i]):.5f}, Im(mu)/|mu| = {mu[i].imag / abs(mu[i]):+.3f}, sigma = {sigma[i].real:+.3e} /yr"
                + (f", dominant n = {z['spanwise_n'][i]} (wavelength {z['spanwise_wavelength'][i] / 1e3:.3g} km)" if has_span else "")
                + (f", flowline: {flab[fam[i]]}" if has_span else "") + ("" if conv[i] else "  [not converged]") + f"; section at y = {ystars[k] / 1e3:.1f} km  -  Tsurf = {float(z['p']):.4f} K")
    steps = []
    for k, (i, part) in enumerate(combos):
        vis = [False] * (NT * len(combos))                                        # only the mode traces: the static ones (spectrum, family legend toggles) are left alone
        for j in range(NT):
            vis[NT * k + j] = True
        steps.append(dict(method="update", label=f"{i}{'' if part == 'real' else 'i'}",
                          args=[{"visible": vis}, {"title": head(k)}, list(range(nstat, nstat + NT * len(combos)))]))
    fig.update_layout(title=head(2 * first), height=330 * rows + 80, template="plotly_white", showlegend=False,
                      sliders=[dict(active=2 * first, steps=steps, currentvalue=dict(prefix="mode (suffix i = imaginary part): "), pad=dict(t=40))])
    out = os.path.join(os.path.dirname(f), "modes_3d.html")
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out}  ({nm} modes)")
    if SHOW:
        webbrowser.open("file://" + os.path.abspath(out))


if __name__ == "__main__":
    main()
