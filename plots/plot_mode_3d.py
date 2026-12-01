#!/usr/bin/env python3
"""
One eigenmode of a 3D-strip stability analysis (`ess stability --spanwise`): maps over x and y of the
basal-temperature and surface perturbations, the across-flow spectrum of every mode, and the leading
modes' growth rates against spanwise wavelength.

Press Run in an IDE (settings below), or:
    python plots/plot_mode_3d.py work/land_margin_3d/stability/<label>_spanwise/stability.npz [first mode]
One page, a slider through all modes (and the imaginary part of each).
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
from ess.statefile import StateLayout  # noqa: E402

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
    has_span = "spanwise_n" in z.files
    mu, sigma, conv = z["mu"], z["sigma"], z["converged"]

    rows = 4 if has_span else 2
    titles = ["basal temperature perturbation (K, scaled to max 1)", "surface perturbation (m, scaled to max 1)"]
    if has_span:
        titles += ["across-flow spectrum of each mode (energy fraction in n)",
                   "modes: growth rate against spanwise wavelength (selected mode ringed)"]
    fig = make_subplots(rows=rows, cols=1, subplot_titles=titles, vertical_spacing=0.07)
    if has_span:                                                                  # static traces first: 0 spectrum, 1 growth rate
        S = z["spanwise_spectrum"]
        fig.add_trace(go.Heatmap(z=S, x=np.arange(S.shape[1]), y=np.arange(S.shape[0]), colorscale="Viridis",
                                 colorbar=dict(len=0.2, y=1 - 2.5 / rows, title="fraction"),
                                 hovertemplate="mode %{y}<br>n %{x}<br>%{z:.2f}<extra></extra>"), 3, 1)
        fig.update_xaxes(title_text="n (across-flow cos(n pi y / W))", row=3, col=1)
        fig.update_yaxes(title_text="mode", row=3, col=1)
        lam = z["spanwise_wavelength"] / 1e3
        fig.add_trace(go.Scatter(x=lam, y=sigma.real, mode="markers+text", text=[str(i) for i in range(nm)], textposition="top center",
                                 marker=dict(size=9, color=np.where(conv, "#1f77b4", "#bbbbbb")),
                                 hovertemplate="wavelength %{x:.3g} km<br>sigma %{y:.3e} /yr<extra></extra>"), 4, 1)
        fig.add_hline(y=0, line=dict(dash="dot", color="grey"), row=4, col=1)
        fig.update_xaxes(title_text="spanwise wavelength (km)", row=4, col=1)
        fig.update_yaxes(title_text="sigma (1/yr)", row=4, col=1)
    nstat = len(fig.data)
    combos = [(i, part) for i in range(nm) for part in ("real", "imag")]
    for k, (i, part) in enumerate(combos):                                        # one pair of maps per (mode, part)
        v = V[:, i].real if part == "real" else V[:, i].imag
        split = lay.split(v)
        Tb = split[tname][np.searchsorted(gids[tname], gb)]
        for r, (x, y, val, unit) in enumerate([(xb, yb, Tb, "K"), (xs, ys, split[zname], "m")], start=1):
            ux, uy, G = grid(x, y, val)
            G = G / (np.nanmax(np.abs(G)) or 1.0)
            fig.add_trace(go.Heatmap(x=ux / 1e3, y=uy / 1e3, z=G, colorscale="RdBu_r", zmin=-1, zmax=1, visible=(k == 2 * first),
                                     showscale=(r == 1 and True), colorbar=dict(len=0.2, y=1 - 0.5 / rows, title="rel."),
                                     hovertemplate="x %{x:.1f} km<br>y %{y:.2f} km<br>%{z:.3g}<extra></extra>"), r, 1)
    for r in (1, 2):
        fig.update_yaxes(title_text="y (km)", row=r, col=1)
        fig.update_xaxes(title_text="x (km)", row=r, col=1)

    def head(i, part):
        return (f"mode {i} ({part} part): |mu| = {abs(mu[i]):.5f}, Im(mu)/|mu| = {mu[i].imag / abs(mu[i]):+.3f}, sigma = {sigma[i].real:+.3e} /yr"
                + (f", dominant n = {z['spanwise_n'][i]} (wavelength {z['spanwise_wavelength'][i] / 1e3:.3g} km)" if has_span else "")
                + ("" if conv[i] else "  [not converged]") + f"  -  Tsurf = {float(z['p']):.4f} K")
    steps = []
    for k, (i, part) in enumerate(combos):
        vis = [True] * nstat + [False] * (2 * len(combos))
        vis[nstat + 2 * k] = vis[nstat + 2 * k + 1] = True
        steps.append(dict(method="update", label=f"{i}{'' if part == 'real' else 'i'}", args=[{"visible": vis}, {"title": head(i, part)}]))
    fig.update_layout(title=head(first, "real"), height=380 * rows + 80, template="plotly_white", showlegend=False,
                      sliders=[dict(active=2 * first, steps=steps, currentvalue=dict(prefix="mode (suffix i = imaginary part): "), pad=dict(t=40))])
    out = os.path.join(os.path.dirname(f), "modes_3d.html")
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out}  ({nm} modes)")
    if SHOW:
        webbrowser.open("file://" + os.path.abspath(out))


if __name__ == "__main__":
    main()
