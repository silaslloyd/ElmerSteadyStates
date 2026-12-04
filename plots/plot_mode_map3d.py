#!/usr/bin/env python3
"""
3D version of plots/plot_mode_map.py: x = nodes along the flow (log), y = spanwise wavenumber k (log), z = growth rate sigma (/yr); a point per Ritz mode (circle = converged,
diamond = not converged), coloured by sigma, with a vertical error bar of its Arnoldi residual: sigma = ln|mu| / T, so a Ritz value off by residual / |mu| is a sigma off by
sigma_err = residual / (|mu| T) (the `sigma_err` column of the table). A faint plane marks sigma = 0.

    python3 plots/plot_mode_map3d.py /tmp/modes3d/Z0400n100s5h1g1_d01489.csv [OUT.html]
    (`BRANCH=1 D3=1 MAP=3 MODES=32 bash plots/stability_modes.sh` builds the table, with sigma_err, from the current checkpoint on tethys and plots this)
Env: INTERP=linear|cubic and MASK=0.2 for the coloured surface through the modes (as plots/plot_mode_map.py; black line = sigma 0); the z axis spans the modes' sigma, so a huge error bar is cut off at the frame;
ERRSCALE=1 multiplies the error bars (the residuals of converged modes are tiny next to sigma; try 100 to see them), SHOW=0.
The residual is the usual estimate for the Ritz value of a non-normal operator: a guide to how converged a mode is, not a strict bound.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from plot_mode_3d import growth_colorscale
from plot_mode_map import label, load_tables  # noqa: E402


INTERP = os.environ.get("INTERP", "linear")
MASK = float(os.environ.get("MASK", "0.2"))


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    T, rest, files = load_tables(sys.argv[1:])
    f = files[0]
    out = rest[0] if rest else os.path.splitext(f)[0] + "_map3d.html"
    if "sigma_err" not in T.dtype.names:
        raise SystemExit(f"{f} has no sigma_err column (an old table): make it again with BRANCH=1 D3=1 MAP=3 bash plots/stability_modes.sh")
    ids, nsp, lam, sig, conv, nodes, err = (T["mode"].astype(int), T["n"], T["wavelength_km"], T["sigma"], T["converged"].astype(bool), T["nodes"], T["sigma_err"])
    ok = np.isfinite(sig) & (((lam > 0) & np.isfinite(lam)) | (nsp == 0))          # n = 0: the 2D flowline modes (kx = 0), drawn on a row of their own below the smallest k
    ids, nsp, lam, sig, conv, nodes, err = ids[ok], nsp[ok], lam[ok], sig[ok], conv[ok], nodes[ok], err[ok]
    es = float(os.environ.get("ERRSCALE", "1"))
    with np.errstate(divide="ignore", invalid="ignore"):
        kw = np.where(nsp > 0, 2 * np.pi / lam, 0.0)
    ymin = float(np.log10(kw[nsp > 0].min())) - 0.3 if (nsp > 0).any() else 0.0
    px, py = np.log10(np.maximum(nodes.astype(float), 0.5)), np.where(kw > 0, np.log10(np.where(kw > 0, kw, 1.0)), ymin)
    zmax, zmin = float(sig.max()), float(sig.min())
    zmin_c = max(zmin, -zmax) if zmax > 0 else zmin
    csc = growth_colorscale(zmin_c, zmax)
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=px, y=py, z=sig, mode="markers+text", text=[label(i) for i in ids], textposition="top center", showlegend=False,
        marker=dict(size=6, color=sig, colorscale=csc, cmin=zmin_c, cmax=zmax, symbol=["circle" if c else "diamond" for c in conv], line=dict(color="black", width=1),
                    colorbar=dict(title="sigma (1/yr)", len=0.7)),
        error_z=dict(type="data", array=err * es, visible=True, color="black", thickness=3, width=4),
        customdata=np.column_stack([lam, nsp, nodes, kw, err, err / np.maximum(np.abs(sig), 1e-300)]),
        hovertemplate=("mode %{text}<br>k = %{customdata[3]:.3g} rad/km (n = %{customdata[1]:.0f}, wavelength %{customdata[0]:.3g} km)<br>%{customdata[2]:.0f} nodes along the flow"
                       "<br>sigma = %{z:+.4e} /yr<br>error (residual) = %{customdata[4]:.2e} /yr<extra></extra>")))
    cells = {}                                                                     # the surface through the leading (largest sigma) mode of every cell (k, nodes: the two strips have different k for the same n), as plots/plot_mode_map.py
    for i in range(len(ids)):
        c = (round(float(np.log10(kw[i])), 4) if kw[i] > 0 else -99.0, int(nodes[i]))
        if c not in cells or sig[i] > sig[cells[c]]:
            cells[c] = i
    lead = np.array(sorted(cells.values()))
    lx, ly, lz = px[lead], py[lead], sig[lead]
    gx, gy = np.linspace(lx.min(), lx.max(), 160), np.linspace(ly.min(), ly.max(), 100)
    Zi = None
    if np.ptp(lx) > 0 and np.ptp(ly) > 0:
        from scipy.interpolate import griddata
        from scipy.spatial import cKDTree
        src = ((lx - lx.min()) / np.ptp(lx), (ly - ly.min()) / np.ptp(ly))
        GX, GY = np.meshgrid(gx, gy)
        dst = ((GX - lx.min()) / np.ptp(lx), (GY - ly.min()) / np.ptp(ly))
        Zi = griddata(src, lz, dst, method=INTERP)
        if INTERP == "cubic":
            Zi = np.clip(Zi, lz.min(), lz.max())
        if MASK > 0:
            d_, _ = cKDTree(np.column_stack(src)).query(np.column_stack([dst[0].ravel(), dst[1].ravel()]))
            Zi = np.where(d_.reshape(Zi.shape) <= MASK, Zi, np.nan)
        fig.add_trace(go.Surface(x=gx, y=gy, z=Zi, surfacecolor=Zi, colorscale=csc, cmin=zmin_c, cmax=zmax, showscale=False, opacity=0.8, hoverinfo="skip",
                                 contours=dict(z=dict(show=True, start=0, end=0, size=1, color="black", width=3))))       # the black line is sigma = 0
    else:
        print("surface: needs modes of at least two families and two wavenumbers")
    zp = 0.08 * (zmax - zmin or 1.0)
    nx = [v for v in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100) if px.min() - 0.02 <= np.log10(v) <= px.max() + 0.02]
    ky = [m * 10.0 ** e for e in range(-4, 3) for m in (1, 2, 5) if py.min() - 0.05 <= np.log10(m * 10.0 ** e) <= py.max() + 0.05]
    fig.update_layout(title=f"growth rate sigma (/yr) of {len(ids)} Ritz modes, error bars = Arnoldi residual / (|mu| T)" + (f" x {es:g}" if es != 1 else "") + " (circle converged, diamond not)",
                      template="plotly_white", height=800,
                      scene=dict(xaxis=dict(title="nodes along the flow (log)", tickmode="array", tickvals=[float(np.log10(v)) for v in nx], ticktext=[str(v) for v in nx]),
                                 yaxis=dict(title="spanwise wavenumber k (rad/km, log; 0 (2D) = the kx = 0 modes)", tickmode="array", tickvals=([ymin] if (nsp == 0).any() else []) + [float(np.log10(v)) for v in ky], ticktext=(["0 (2D)"] if (nsp == 0).any() else []) + [f"{v:g}" for v in ky]),
                                 zaxis=dict(title="growth rate sigma (/yr)", exponentformat="e", range=[zmin - zp, zmax + zp])))
    fig.write_html(out, include_plotlyjs="cdn")
    nc = int((~conv).sum())
    print(f"wrote {out}: {len(ids)} modes ({nc} not converged); sigma {sig.min():+.3e} .. {sig.max():+.3e} /yr; error bars {err.min():.1e} .. {err.max():.1e} /yr"
          + (f" (x {es:g})" if es != 1 else ""))
    if os.environ.get("SHOW", "1") == "1":
        import webbrowser
        webbrowser.open("file://" + os.path.abspath(out))


if __name__ == "__main__":
    main()
