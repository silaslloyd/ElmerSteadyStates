#!/usr/bin/env python3
"""
The growth-rate colour map of plots/plot_mode_3d.py (nodes along the flow against the spanwise wavenumber k, parula = growing, grey = decaying, a point per mode, diamond = not
converged), as a page of its own and built from the small eigenvalue table only (mode, n, wavelength_km, sigma, converged, nodes: no eigenvectors).

    python3 plots/plot_mode_map.py /tmp/modes3d/Z0400n100s5h1g1_d01489.csv [/tmp/modes3d/Z0400w300n100s5h1g1_d01489.csv ...] [OUT.html]   (several tables = one dataset, one surface; w<j> = 300 km modes)
    (`BRANCH=1 D3=1 MAP=1 MODES=32 bash plots/stability_modes.sh` builds the table from the current checkpoint on tethys, fetches only it, and plots this)
Env: INTERP=linear|cubic (colour surface between the modes; default linear: it never goes above or below the neighbouring modes; cubic overshoots into blobs where the points are sparse),
     MASK=0.2 (no colour farther than this from every mode, axes scaled to 0..1; MASK=0 colours the whole convex hull), ERRTOL=0.1 (a mode whose error sigma_err exceeds this fraction of the sigma range does not shape the surface and is drawn faded; 0: every mode counts), ALLMODES=1 (default: all modes drawn, unconverged ones as diamonds), SHOW=0.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from plot_mode_3d import growth_colorscale  # noqa: E402

INTERP = os.environ.get("INTERP", "linear")
MASK = float(os.environ.get("MASK", "0.2"))
ERRTOL = float(os.environ.get("ERRTOL", "0.1"))


def label(i):
    """mode label: 2D<j> for the kx = 0 modes, w<j> for the 300 km strip (its ids are offset by 5000), else the number"""
    i = int(i)
    return f"w{i - 5000}" if i >= 5000 else (f"2D{i - 1000}" if i >= 1000 else str(i))


def load_tables(args):
    """one or several eigenvalue tables (csv) as ONE dataset: the runs together form the surface. The 300 km table's modes get ids + 5000; its kx = 0 rows (the same 2D state) are dropped.
    Returns (structured array, list of the remaining args, e.g. the output html)"""
    no_k0 = "--no-k0" in args or os.environ.get("NO_K0", "") not in ("", "0")      # leave out the kx = 0 (n = 0, 2D flowline) modes
    conv_only = "--conv-only" in args or os.environ.get("CONV_ONLY", "") not in ("", "0")   # only the converged modes
    args = [a for a in args if a not in ("--no-k0", "--conv-only")]
    files = [a for a in args if a.endswith(".csv")]
    rest = [a for a in args if not a.endswith(".csv")]
    parts = []
    for j, f in enumerate(files):
        T = np.genfromtxt(f, delimiter=",", names=True)
        T = np.atleast_1d(T)
        if j > 0:
            T = T[T["n"] > 0]
            T["mode"] = T["mode"] + 5000
        if no_k0:
            T = T[T["n"] > 0]
        if conv_only:
            T = T[T["converged"].astype(bool)]
        parts.append(T)
    names = set(parts[0].dtype.names)
    for q in parts[1:]:
        names &= set(q.dtype.names)
    keep = [n for n in parts[0].dtype.names if n in names]
    import numpy.lib.recfunctions as rfn
    return rfn.stack_arrays([q[keep] for q in parts], usemask=False), rest, files


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    T, rest, files = load_tables(sys.argv[1:])
    out = rest[0] if rest else os.path.splitext(files[0])[0] + "_map.html"
    ids, nsp, lam, sigma, conv, nodes = (T["mode"].astype(int), T["n"], T["wavelength_km"], T["sigma"], T["converged"].astype(bool), T["nodes"])
    ok = np.isfinite(sigma) & (((lam > 0) & np.isfinite(lam)) | (nsp == 0))          # n = 0: the 2D flowline modes (kx = 0), drawn on a row of their own below the smallest k
    ids, nsp, lam, sigma, conv, nodes = ids[ok], nsp[ok], lam[ok], sigma[ok], conv[ok], nodes[ok]
    err = (np.asarray(T["sigma_err"], float) if "sigma_err" in T.dtype.names else np.full(len(T), np.nan))[ok]
    srange = float(np.ptp(sigma)) if len(sigma) > 1 else 1.0
    good = ~(err > ERRTOL * srange) if ERRTOL > 0 else np.ones(len(ids), bool)          # a mode whose error (Arnoldi residual) is above ERRTOL x the sigma range is too uncertain to shape the surface
    print(f"{int(good.sum())} of {len(ids)} modes shape the surface (error <= {ERRTOL:g} x the sigma range = {ERRTOL * srange:.2e} /yr); the others are drawn faded" if ERRTOL > 0 else "all modes shape the surface")
    with np.errstate(divide="ignore", invalid="ignore"):
        kw = np.where(nsp > 0, 2 * np.pi / lam, 0.0)
    ymin = float(np.log10(kw[nsp > 0].min())) - 0.3 if (nsp > 0).any() else 0.0             # where k = 0 is drawn on the log axis
    cells = {}                                                                     # the leading (largest sigma) mode of a cell (k, nodes: the two strips have different k for the same n), as the 3D viewer
    for i in range(len(ids)):                                                      # the leading mode of a cell among those with a usable error (all of them if none has)
        c = (round(float(np.log10(kw[i])), 4) if kw[i] > 0 else -99.0, int(nodes[i]))
        if c not in cells or (good[i], sigma[i]) > (good[cells[c]], sigma[cells[c]]):
            cells[c] = i
    lead = np.array(sorted(cells.values()))
    cellof = {}
    for i in range(len(ids)):
        cellof[i] = (round(float(np.log10(kw[i])), 4) if kw[i] > 0 else -99.0, int(nodes[i]))
    shown = set(int(i) for i in lead)
    hid = [i for i in range(len(ids)) if i not in shown]
    if hid:
        print(f"{len(hid)} mode(s) share a cell (the same k and the same node count) with a better one and are not drawn (only the leading mode of a cell is; SHADOW=0 hides this list):")
        if os.environ.get("SHADOW", "1") != "0":
            for i in hid:
                L = cells[cellof[i]]
                print(f"    {label(ids[i]):>6s}: k {kw[i]:.4f} rad/km, {int(nodes[i])} nodes, sigma {sigma[i]:+.3e} /yr (err {err[i]:.1e}) -> behind {label(ids[L])}, sigma {sigma[L]:+.3e} /yr (err {err[L]:.1e})")
    px, py, pz = np.log10(np.maximum(nodes[lead].astype(float), 0.5)), np.where(kw[lead] > 0, np.log10(np.where(kw[lead] > 0, kw[lead], 1.0)), ymin), sigma[lead]
    pg = good[lead]
    zmax_, zmin_ = float(pz.max()), float(pz.min())
    zmin_ = max(zmin_, -zmax_) if zmax_ > 0 else zmin_
    csc = growth_colorscale(zmin_, zmax_)
    import plotly.graph_objects as go
    fig = go.Figure()
    gx = np.linspace(px.min(), px.max(), 300)
    y0, y1 = (py.min(), py.max()) if np.ptp(py) > 0 else (py.min() - 0.5, py.max() + 0.5)
    gy = np.linspace(y0, y1, 120)
    qs = pg if pg.sum() >= 4 else np.ones(len(px), bool)                         # the surface through the modes with a usable error (all of them if fewer than 4)
    qx, qy, qz = px[qs], py[qs], pz[qs]
    Zi = None
    if np.ptp(qx) > 0 and np.ptp(qy) > 0:
        from scipy.interpolate import griddata
        sx, sy = np.ptp(qx), np.ptp(qy)
        GX, GY = np.meshgrid(gx, gy)
        src, dst = ((qx - qx.min()) / sx, (qy - qy.min()) / sy), ((GX - qx.min()) / sx, (GY - qy.min()) / sy)
        try:
            Zi = griddata(src, qz, dst, method=INTERP)
        except Exception as e:                                                     # noqa: BLE001
            print(f"{INTERP} failed ({e!r}); linear")
            Zi = griddata(src, qz, dst, method="linear")
        if INTERP == "cubic":
            Zi = np.clip(Zi, qz.min(), qz.max())
        if MASK > 0:                                                               # no colour where no mode is near: farther than MASK (axes scaled to 0..1) from every point
            from scipy.spatial import cKDTree
            d_, _ = cKDTree(np.column_stack(src)).query(np.column_stack([dst[0].ravel(), dst[1].ravel()]))
            Zi = np.where(d_.reshape(Zi.shape) <= MASK, Zi, np.nan)
    elif len(qx) > 1:                                                              # all modes in one family (or one wavenumber): interpolate along the line
        if np.ptp(qy) == 0:
            o = np.argsort(qx)
            Zi = np.tile(np.interp(gx, qx[o], qz[o]), (len(gy), 1))
        else:
            o = np.argsort(qy)
            Zi = np.tile(np.interp(gy, qy[o], qz[o])[:, None], (1, len(gx)))
    if Zi is not None:
        fig.add_trace(go.Heatmap(x=gx, y=gy, z=Zi, colorscale=csc, zmin=zmin_, zmax=zmax_, hoverinfo="skip", zsmooth="best", colorbar=dict(title="sigma (1/yr)")))
    fig.add_trace(go.Scatter(x=px, y=py, mode="markers+text", text=[label(i) for i in ids[lead]], textposition="top center", showlegend=False,
                             marker=dict(size=13, color=pz, colorscale=csc, cmin=zmin_, cmax=zmax_, showscale=(Zi is None), opacity=[1.0 if g else 0.35 for g in pg],
                                         symbol=["circle" if conv[i] else "diamond" for i in lead], line=dict(color="black", width=1.2)),
                             customdata=np.column_stack([lam[lead], pz, nsp[lead], nodes[lead], kw[lead]]),
                             hovertemplate="mode %{text}<br>k = %{customdata[4]:.3g} rad/km (0: the 2D flowline modes) (n = %{customdata[2]:.0f}, wavelength %{customdata[0]:.3g} km)<br>%{customdata[3]:.0f} nodes along the flow<br>sigma %{customdata[1]:+.3e} /yr<extra></extra>"))
    nx = [v for v in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100) if px.min() - 0.02 <= np.log10(v) <= px.max() + 0.02]
    ky = [m * 10.0 ** e for e in range(-4, 3) for m in (1, 2, 5) if py.min() - 0.05 <= np.log10(m * 10.0 ** e) <= py.max() + 0.05]
    fig.update_xaxes(tickmode="array", tickvals=[float(np.log10(v)) for v in nx], ticktext=[str(v) for v in nx],
                     title_text="nodes along the flow of the surface profile (log scale; sign changes + 1: the decaying tail counts); points = modes (label = mode number, diamond = not converged)")
    if (nsp == 0).any():
        fig.add_hline(y=ymin + 0.15, line=dict(color="grey", width=1, dash="dot"))
    fig.update_yaxes(tickmode="array", tickvals=([ymin] if (nsp == 0).any() else []) + [float(np.log10(v)) for v in ky], ticktext=(["0 (2D)"] if (nsp == 0).any() else []) + [f"{v:g}" for v in ky],
                     title_text="spanwise wavenumber k = 2 pi / wavelength (rad/km, log scale; hover for n and km; 0 (2D) = the kx = 0 modes of the 2D Arnoldi)")
    fig.update_layout(title=f"growth rate sigma: nodes along the flow against the spanwise wavenumber ({len(ids)} modes; parula: growing, grey: decaying)", template="plotly_white", height=700)
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out}; sigma from {pz.min():+.3e} to {pz.max():+.3e} /yr")
    if os.environ.get("SHOW", "1") == "1":
        import webbrowser
        webbrowser.open("file://" + os.path.abspath(out))


if __name__ == "__main__":
    main()
