#!/usr/bin/env python3
"""Cross sections across the flow (y-z) of a 3D state: the three velocity components and the temperature at given
x, as one plotly panel with two drop-downs (the section x, the field).

The state's nodes form vertical columns (an extruded footprint, structured or not): the columns' footprint is
triangulated once (Delaunay in x, y) and every layer (the k-th ice node of each column, counted from the base) is
interpolated linearly to the section line (x = X, y over the strip); each section column is then interpolated in z
onto a common z grid (blank outside the ice). Ice nodes: those with a velocity (Velocity 1 lives on the ice only).

    python3 plots/cross_section_3d.py STATE.npz --x 980 1045 [--ny 400] [--nz 200] [--rock] [--out PAGE.html]

--rock: the temperature also in the bedrock / filler below the ice (every node of the column).
Velocity in m/yr, temperature in degrees C (T - 273.15).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ess.statefile import find_name, load_state  # noqa: E402


def rec_of(s, name):
    """(gids, values) of a field: the state vector's block, else the diagnostics, else the frozen fields"""
    for b in s.layout.blocks:
        if b.name.lower() == name.lower():
            return np.asarray(b.gids), s.x[s.layout.slices()[b.name]]
    for d in (s.diag, s.frozen):
        try:
            return d[find_name(d, name)]
        except KeyError:
            pass
    raise SystemExit(f"no field {name!r} in the state (diagnostics: {sorted(s.diag)})")


def main():
    a = sys.argv[1:]

    def opt(name, n=1, conv=float, default=None):
        if name not in a:
            return default
        i = a.index(name)
        j = i + 1
        while j < len(a) and (n == 0 and not a[j].startswith("--") or j < i + 1 + n):
            j += 1
        v = [conv(t) for t in a[i + 1:j]]
        del a[i:j]
        return v if n == 0 else v[0]
    xs = opt("--x", 0, float, [])
    ny = int(opt("--ny", default=400))
    nz = int(opt("--nz", default=200))
    out = opt("--out", conv=str)
    rock = "--rock" in a
    a = [t for t in a if t != "--rock"]
    if len(a) != 1 or not xs:
        raise SystemExit(__doc__)
    path = a[0]
    s = load_state(path)
    t = float(s.meta.get("time", np.nan))
    gX, X = rec_of(s, "coordinate 1")
    gY, Y = rec_of(s, "coordinate 2")
    gZ, Z = rec_of(s, "coordinate 3")
    if not (np.array_equal(gX, gY) and np.array_equal(gX, gZ)):
        raise SystemExit("the coordinate records differ in their nodes")
    o = np.argsort(gX)
    gsort = gX[o]
    pos = lambda g: o[np.searchsorted(gsort, g)]

    def on_nodes(name):
        g, v = rec_of(s, name)
        out_ = np.full(len(gX), np.nan)
        out_[pos(np.asarray(g))] = v
        return out_
    U = [on_nodes(f"velocity {c}") for c in (1, 2, 3)]
    T = on_nodes("temperature") - 273.15
    ice = np.isfinite(U[0])
    # columns: the nodes sharing (x, y) to 1 m
    key = np.round(X).astype(np.int64) * 10 ** 8 + np.round(Y).astype(np.int64)
    uc, ci = np.unique(key, return_inverse=True)
    if len(uc) > len(X) / 3:
        raise SystemExit("the nodes do not form vertical columns (an extruded mesh)")
    sel = np.ones(len(X), bool) if rock else ice
    # the layer of each node: its rank by z within its column (among the selected nodes)
    idx = np.flatnonzero(sel)
    oo = np.lexsort((Z[idx], ci[idx]))
    idx = idx[oo]
    cc = ci[idx]
    st = np.r_[0, np.flatnonzero(np.diff(cc)) + 1]
    rank = np.arange(len(idx)) - np.repeat(st, np.diff(np.r_[st, len(idx)]))
    nl = int(rank.max()) + 1
    nc = len(uc)
    if np.bincount(cc).min() != nl:
        print(f"note: columns with {np.bincount(cc).min()} .. {nl} {'nodes' if rock else 'ice nodes'}: "
              "the short ones padded with their top node")
    # the column grid: (column, layer) -> node
    grid = np.full((nc, nl), -1, np.int64)
    grid[cc, rank] = idx
    for k in range(1, nl):                       # pad short columns with their top node
        miss = grid[:, k] < 0
        grid[miss, k] = grid[miss, k - 1]
    cx = X[grid[:, 0]] / 1e3
    cy = Y[grid[:, 0]] / 1e3
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import Delaunay
    tri = Delaunay(np.c_[cx, cy])
    ylo, yhi = cy.min(), cy.max()
    yline = np.linspace(ylo, yhi, ny)
    fields = [("u (m/yr)", U[0]), ("v (m/yr)", U[1]), ("w (m/yr)", U[2]), ("T (deg C)", T)]
    import json
    import plotly.graph_objects as go
    from plotly.colors import get_colorscale
    colors = {"u (m/yr)": "Viridis", "v (m/yr)": "RdBu_r", "w (m/yr)": "RdBu_r", "T (deg C)": "Turbo"}
    data = {}                                    # "x|field" -> the section (z grid, values, colour range)
    for x0 in xs:
        pts = np.c_[np.full(ny, x0), yline]
        zl = np.empty((ny, nl))
        vl = {nm: np.empty((ny, nl)) for nm, _ in fields}
        for k in range(nl):
            nodes = grid[:, k]
            zl[:, k] = LinearNDInterpolator(tri, Z[nodes])(pts)
            for nm, f in fields:
                vl[nm][:, k] = LinearNDInterpolator(tri, f[nodes])(pts)
        if not np.isfinite(zl).any():
            raise SystemExit(f"x = {x0:g} km is outside the mesh ({cx.min():.1f} .. {cx.max():.1f} km)")
        zg = np.linspace(np.nanmin(zl), np.nanmax(zl), nz)
        for nm, _ in fields:
            G = np.full((nz, ny), np.nan)
            for j in range(ny):
                zc, vc = zl[j], vl[nm][j]
                ok = np.isfinite(zc) & np.isfinite(vc)
                if ok.sum() < 2:
                    continue
                inside = (zg >= zc[ok].min()) & (zg <= zc[ok].max())
                G[inside, j] = np.interp(zg[inside], zc[ok], vc[ok])
            fin = G[np.isfinite(G)]
            if nm in ("v (m/yr)", "w (m/yr)") and fin.size:
                m = float(np.nanpercentile(np.abs(fin), 99)) or 1.0
                lo, hi = -m, m
            else:
                lo, hi = (float(fin.min()), float(fin.max())) if fin.size else (0.0, 1.0)
            data[f"{x0:g}|{nm}"] = dict(y=[round(float(v), 2) for v in zg],
                                        z=[[None if not np.isfinite(v) else round(float(v), 4) for v in row]
                                           for row in G], zmin=lo, zmax=hi,
                                        cs=[list(c_) for c_ in get_colorscale(colors[nm])])   # explicit: plotly.js
                                                                                               # lacks e.g. Turbo
        print(f"x = {x0:g} km: ice z {np.nanmin(zl):.0f} .. {np.nanmax(zl):.0f} m, u {np.nanmin(vl['u (m/yr)']):.1f} .. "
              f"{np.nanmax(vl['u (m/yr)']):.1f} m/yr, T {np.nanmin(vl['T (deg C)']):.2f} .. "
              f"{np.nanmax(vl['T (deg C)']):.2f} C")
    # one panel; two drop-downs (x, field) switch what it shows
    k0 = f"{xs[0]:g}|{fields[0][0]}"
    d0 = data[k0]
    fig = go.Figure(go.Heatmap(x=yline, y=d0["y"], z=d0["z"], zmin=d0["zmin"], zmax=d0["zmax"], colorscale=d0["cs"],
                               hoverongaps=False, colorbar=dict(title=fields[0][0]),
                               hovertemplate="y %{x:.2f} km<br>z %{y:.0f} m<br>%{z:.3g}<extra></extra>"))
    head = f"{os.path.basename(path)}, t = {t:g} yr"
    fig.update_layout(title=f"{head}: x = {xs[0]:g} km, {fields[0][0]}", template="plotly_white", height=700,
                      xaxis_title="y (km)", yaxis_title="z (m)", margin=dict(t=110))
    opts_x = "".join(f'<option value="{x0:g}">x = {x0:g} km</option>' for x0 in xs)
    opts_f = "".join(f'<option value="{nm}">{nm}</option>' for nm, _ in fields)
    post = """
var gd = document.getElementById('{plot_id}');
var D = %s, HEAD = %s;
var bar = document.createElement('div');
bar.style.cssText = 'font: 14px sans-serif; margin: 8px 0 0 80px;';
bar.innerHTML = 'section <select id="xs_x">%s</select> &nbsp; field <select id="xs_f">%s</select>';
gd.parentNode.insertBefore(bar, gd);
function show() {
  var x = document.getElementById('xs_x').value, f = document.getElementById('xs_f').value, d = D[x + '|' + f];
  Plotly.restyle(gd, {z: [d.z], y: [d.y], zmin: [d.zmin], zmax: [d.zmax], colorscale: [d.cs],
                      'colorbar.title.text': [f]});
  Plotly.relayout(gd, {'title.text': HEAD + ': x = ' + x + ' km, ' + f});
}
document.getElementById('xs_x').onchange = show;
document.getElementById('xs_f').onchange = show;
""" % (json.dumps(data, separators=(",", ":")), json.dumps(head), opts_x, opts_f)
    out = out or os.path.splitext(path)[0] + "_xsec_" + "_".join(f"{x0:g}" for x0 in xs) + ".html"
    fig.write_html(out, include_plotlyjs="cdn", post_script=post)
    print(f"-> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
