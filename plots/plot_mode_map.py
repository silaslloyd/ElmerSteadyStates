#!/usr/bin/env python3
"""
Colour map of the GROWTH RATE only of a 3D-strip Arnoldi (`ess stability --spanwise`): x = spanwise wavenumber (labelled with the wavelength), y = flowline family (the
number of nodes along the flow), colour = sigma (/yr) of the fastest converged mode of that cell; red grows, blue decays, white = 0. Cell text = sigma in 1e-4 /yr.

    python3 plots/plot_mode_map.py /tmp/modes3d/Z0400n100s5h1g1_d01489.csv [OUT.html]      (the small table of plots/plot_mode_branch.py: mode,n,wavelength_km,sigma,converged,nodes)
    (`BRANCH=1 D3=1 MAP=1 bash plots/stability_modes.sh` makes the table from the current checkpoint on tethys and plots this)
Env: ALLMODES=1 also the modes that are not converged (default: converged only); SHOW=0 does not open the browser.
"""
import os
import sys

import numpy as np


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    f = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(f)[0] + "_map.html"
    T = np.genfromtxt(f, delimiter=",", names=True)
    sig, lam, nodes, conv = T["sigma"], T["wavelength_km"], T["nodes"].astype(int), T["converged"].astype(bool)
    use = np.isfinite(sig) & (conv | (os.environ.get("ALLMODES") == "1"))
    ks = sorted({round(2 * np.pi / l, 6) if np.isfinite(l) and l > 0 else 0.0 for l in lam[use]})
    fam = sorted(set(nodes[use]))
    Z = np.full((len(fam), len(ks)), np.nan)
    for s, l, n in zip(sig[use], lam[use], nodes[use]):
        k = round(2 * np.pi / l, 6) if np.isfinite(l) and l > 0 else 0.0
        i, j = fam.index(n), ks.index(k)
        Z[i, j] = s if np.isnan(Z[i, j]) else max(Z[i, j], s)
    xl = [f"k = {k:.3f}<br>{'inf' if k == 0 else f'{2 * np.pi / k:.3g}'} km" for k in ks]
    zm = float(np.nanmax(np.abs(Z)))
    import plotly.graph_objects as go
    fig = go.Figure(go.Heatmap(z=Z, x=xl, y=[f"{n} nodes" for n in fam], zmin=-zm, zmax=zm, colorscale="RdBu_r", zmid=0, xgap=2, ygap=2,
                               text=[[("" if np.isnan(v) else f"{v * 1e4:+.2f}") for v in r] for r in Z], texttemplate="%{text}",
                               hovertemplate="%{y}, %{x}<br>sigma = %{z:+.4e} /yr<extra></extra>",
                               colorbar=dict(title="sigma (/yr)", exponentformat="e")))
    fig.update_layout(title=f"growth rate sigma (/yr): flowline family against spanwise wavenumber, {int(use.sum())} modes (cell text: sigma in 1e-4 /yr)",
                      xaxis_title="spanwise wavenumber k = 2 pi / wavelength (rad/km), wavelength", yaxis_title="flowline family", template="plotly_white",
                      height=max(450, 90 * len(fam) + 220))
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out}: {len(fam)} families x {len(ks)} wavenumbers; max sigma {np.nanmax(Z):+.4e} /yr")
    if os.environ.get("SHOW", "1") == "1":
        import webbrowser
        webbrowser.open("file://" + os.path.abspath(out))


if __name__ == "__main__":
    main()
