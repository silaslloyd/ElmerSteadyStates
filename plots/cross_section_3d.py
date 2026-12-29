#!/usr/bin/env python3
"""Cross sections across the flow (y-z) of a 3D state: the three velocity components and the temperature at given
x, as one plotly panel with two drop-downs (the section x, the field).

The state's nodes form vertical columns (an extruded footprint, structured or not): the columns' footprint is
triangulated once (Delaunay in x, y) and every layer (the k-th ice node of each column, counted from the base) is
interpolated linearly to the section line (x = X, y over the strip); each section column is then interpolated in z
onto a common z grid (blank outside the ice). Ice nodes: those with a velocity (Velocity 1 lives on the ice only).

    python3 plots/cross_section_3d.py STATE.npz --x 980 1045 [--ny 400] [--nz 200] [--bed-m 100] [--rock]
                                     [--flow-density D] [--no-flowlines] [--out PAGE.html]

The temperature also in the top --bed-m m (default 100; 0: none) of the bed below the ice base (bedrock / filler);
--rock: the whole bed. The ice surface and base drawn black. Colours: parula for the velocities, blue (cold) to red (warm) for T;
each field's range its min .. max on the section (--clip P: the P .. 100-P percentiles, the extremes saturating).
Temperature contours over every field (labelled; every --t-step K, default 1 K, 2 K over a 20 K range), the -0.5 C
contour dashed white; a checkbox hides them.
Velocity in m/yr, temperature in degrees C (T - 273.15). One z range for all sections (the same vertical scale).
Flowlines in the section plane (y-z): streamlines of (v, w), the cross-flow circulation (u, out of the plane, left
out), in true proportions (y in km, z in m, so a line's slope is w / v as in the ice); arrows show the direction; a
checkbox hides them. --flow-density D (default 1.5, matplotlib's streamplot density); --no-flowlines: none.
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


def yz_flowlines(yline, zg, Gv, Gw, density):
    """streamlines of (v, w) on the section grid (y in km, z in m; Gv, Gw (nz, ny) in m/yr, NaN outside the ice):
    matplotlib's streamplot (its seeding and spacing), the lines joined into one polyline list with None between
    lines; "s": the marker size per point (an arrow head every ~25 points along each line, 0 elsewhere)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = dict(y=[], z=[], s=[])
    ok = np.isfinite(Gv) & np.isfinite(Gw)
    if ok.sum() < 4 or not np.any(np.hypot(Gv[ok] / 1e3, Gw[ok]) > 0):
        return out
    U = np.ma.masked_where(~ok, np.where(ok, Gv / 1e3, 0.0))      # dy/dt in km/yr: the paths in true proportion
    V = np.ma.masked_where(~ok, np.where(ok, Gw, 0.0))            # dz/dt in m/yr
    fig, ax = plt.subplots()
    sp = ax.streamplot(yline, zg, U, V, density=density)
    segs = [np.asarray(sg) for sg in sp.lines.get_segments() if len(sg) >= 2]
    plt.close(fig)
    lines = []                                   # older matplotlib: two-point segments; join those that continue
    for sg in segs:
        if lines and np.allclose(lines[-1][-1], sg[0]):
            lines[-1].extend(sg[1:].tolist())
        else:
            lines.append(sg.tolist())
    for ln in lines:
        p = np.asarray(ln)
        if len(p) < 3:
            continue
        out["y"] += [round(float(v), 3) for v in p[:, 0]] + [None]
        out["z"] += [round(float(v), 2) for v in p[:, 1]] + [None]
        sz = np.zeros(len(p) + 1, int)
        sz[np.arange(len(p) // 2 % 25 or 1, len(p) - 1, 25)] = 8
        out["s"] += sz.tolist()
    return out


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
    t_step = opt("--t-step", default=None)       # temperature contour spacing (K)
    clip = float(opt("--clip", default=0.0))       # colour range from the P .. 100-P percentiles (0: min .. max)
    bed_m = float(opt("--bed-m", default=100.0))   # how deep into the bed (below the ice base) the temperature goes
    flow_density = float(opt("--flow-density", default=1.5))   # streamplot density of the y-z flowlines
    flowlines = "--no-flowlines" not in a
    a = [t for t in a if t != "--no-flowlines"]
    rock = "--rock" in a                            # the whole bed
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
    sel = np.ones(len(X), bool) if (rock or bed_m > 0) else ice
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
    # MATLAB's parula (an 11-stop approximation) for the velocities; the temperature blue (cold) to red (warm)
    parula = [[0.0, "#352A87"], [0.1, "#0363E1"], [0.2, "#1485D4"], [0.3, "#06A7C6"], [0.4, "#38B99E"],
              [0.5, "#92BF73"], [0.6, "#D9BA56"], [0.7, "#FCCE2E"], [0.8, "#F5E41D"], [0.9, "#F8F513"],
              [1.0, "#F9FB0E"]]
    colors = {"u (m/yr)": parula, "v (m/yr)": parula, "w (m/yr)": parula, "T (deg C)": "RdBu_r"}
    cscale = lambda c: c if isinstance(c, list) else [list(c_) for c_ in get_colorscale(c)]
    data = {}                                    # "x|field" -> the section (z grid, values, colour range)
    zall = [np.inf, -np.inf]                     # one vertical range for every section (the same z scale throughout)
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
        # the ice base along the section: the lowest node with a velocity
        zbase = np.array([np.nanmin(np.where(np.isfinite(vl["u (m/yr)"][j]), zl[j], np.nan))
                          if np.isfinite(vl["u (m/yr)"][j]).any() else np.nan for j in range(ny)])
        zlo = np.nanmin(zl) if rock else np.nanmin(zbase) - bed_m
        zg = np.linspace(zlo, np.nanmax(zl), nz)
        zall = [min(zall[0], float(zlo)), max(zall[1], float(np.nanmax(zl)))]
        ztop = np.array([np.nanmax(np.where(np.isfinite(vl["u (m/yr)"][j]), zl[j], np.nan))
                         if np.isfinite(vl["u (m/yr)"][j]).any() else np.nan for j in range(ny)])
        data[f"{x0:g}|base"] = [None if not np.isfinite(v) else round(float(v), 2) for v in zbase]
        data[f"{x0:g}|top"] = [None if not np.isfinite(v) else round(float(v), 2) for v in ztop]
        grids = {}
        for nm, _ in fields:
            G = np.full((nz, ny), np.nan)
            for j in range(ny):
                zc, vc = zl[j], vl[nm][j]
                ok = np.isfinite(zc) & np.isfinite(vc)
                if ok.sum() < 2:
                    continue
                inside = (zg >= zc[ok].min()) & (zg <= zc[ok].max())
                if not rock and np.isfinite(zbase[j]):
                    inside &= zg >= zbase[j] - bed_m       # the bed only to bed_m below the ice base
                G[inside, j] = np.interp(zg[inside], zc[ok], vc[ok])
            fin = G[np.isfinite(G)]
            # the colour range: the field's own min .. max on this section (--clip P: its P .. 100-P percentiles,
            # the extremes beyond saturating)
            if not fin.size:
                lo, hi = 0.0, 1.0
            elif clip > 0:
                lo, hi = (float(v) for v in np.nanpercentile(fin, [clip, 100 - clip]))
            else:
                lo, hi = float(fin.min()), float(fin.max())
            if hi <= lo:
                hi = lo + 1e-9
            grids[nm] = G
            data[f"{x0:g}|{nm}"] = dict(y=[round(float(v), 2) for v in zg],
                                        z=[[None if not np.isfinite(v) else round(float(v), 4) for v in row]
                                           for row in G], zmin=lo, zmax=hi,
                                        cs=cscale(colors[nm]))   # explicit lists: plotly.js lacks some names
        if flowlines:
            data[f"{x0:g}|flow"] = yz_flowlines(yline, zg, grids["v (m/yr)"], grids["w (m/yr)"], flow_density)
        print(f"x = {x0:g} km: ice base {np.nanmin(zbase):.0f} .. {np.nanmax(zbase):.0f} m, top {np.nanmax(zl):.0f} m, u {np.nanmin(vl['u (m/yr)']):.1f} .. "
              f"{np.nanmax(vl['u (m/yr)']):.1f} m/yr, T {np.nanmin(vl['T (deg C)']):.2f} .. "
              f"{np.nanmax(vl['T (deg C)']):.2f} C")
    # one panel; two drop-downs (x, field) switch what it shows
    k0 = f"{xs[0]:g}|{fields[0][0]}"
    d0 = data[k0]
    fig = go.Figure(go.Heatmap(x=yline, y=d0["y"], z=d0["z"], zmin=d0["zmin"], zmax=d0["zmax"], colorscale=d0["cs"],
                               hoverongaps=False, colorbar=dict(title=fields[0][0]),
                               hovertemplate="y %{x:.2f} km<br>z %{y:.0f} m<br>%{z:.3g}<extra></extra>"))
    # temperature contours over every field: every --t-step K (default: 1 K, 2 K over a range above 20 K), the
    # pressure-melting neighbourhood (-0.5 C) dashed in white as well
    dT = float(t_step) if t_step else None
    tk = [k for k in data if k.endswith("|T (deg C)")]
    tmin = min(data[k]["zmin"] for k in tk)
    tmax = max(data[k]["zmax"] for k in tk)
    if dT is None:
        dT = 1.0 if tmax - tmin <= 20 else 2.0
    T0k = f"{xs[0]:g}|T (deg C)"
    fig.add_trace(go.Contour(x=yline, y=data[T0k]["y"], z=data[T0k]["z"], contours=dict(
        coloring="none", showlabels=True, start=np.floor(tmin / dT) * dT, end=np.ceil(tmax / dT) * dT, size=dT,
        labelfont=dict(size=10, color="black")), line=dict(color="black", width=0.8), showscale=False,
        hoverinfo="skip", name="T contours"))
    fig.add_trace(go.Contour(x=yline, y=data[T0k]["y"], z=data[T0k]["z"], contours=dict(
        coloring="none", start=-0.5, end=-0.5, size=1), line=dict(color="white", width=1.5, dash="dash"),
        showscale=False, hoverinfo="skip", name="-0.5 C"))
    fig.add_trace(go.Scatter(x=yline, y=data[f"{xs[0]:g}|top"], mode="lines", line=dict(color="black", width=1.5),
                             name="ice surface", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=yline, y=data[f"{xs[0]:g}|base"], mode="lines", line=dict(color="black", width=1.5),
                             name="ice base", hoverinfo="skip"))
    if flowlines:                                # trace 5: the y-z flowlines, arrow heads pointing along them
        f0 = data[f"{xs[0]:g}|flow"]
        kw = dict(x=f0["y"], y=f0["z"], line=dict(color="#222222", width=0.9), name="y-z flowlines",
                  hoverinfo="skip", connectgaps=False)
        try:                                     # plotly >= 5.11 (marker angleref): arrows along the lines
            tr = go.Scatter(mode="lines+markers", marker=dict(symbol="arrow", angleref="previous", size=f0["s"],
                                                              color="#222222", line=dict(width=0)), **kw)
        except ValueError:                       # older plotly: the lines alone
            tr = go.Scatter(mode="lines", **kw)
        fig.add_trace(tr)
    head = f"{os.path.basename(path)}, t = {t:g} yr"
    fig.update_layout(title=f"{head}: x = {xs[0]:g} km, {fields[0][0]}", template="plotly_white", height=700,
                      showlegend=False,
                      xaxis_title="y (km)", yaxis_title="z (m)", margin=dict(t=110))
    pad = 0.02 * (zall[1] - zall[0])
    fig.update_yaxes(range=[zall[0] - pad, zall[1] + pad], autorange=False)   # the same z scale for every section
    opts_x = "".join(f'<option value="{x0:g}">x = {x0:g} km</option>' for x0 in xs)
    opts_f = "".join(f'<option value="{nm}">{nm}</option>' for nm, _ in fields)
    post = """
var gd = document.getElementById('{plot_id}');
var D = %s, HEAD = %s, FLOW = %s;
var bar = document.createElement('div');
bar.style.cssText = 'font: 14px sans-serif; margin: 8px 0 0 80px;';
bar.innerHTML = 'section <select id="xs_x">%s</select> &nbsp; field <select id="xs_f">%s</select> &nbsp; ' +
  '<label><input type="checkbox" id="xs_c" checked> temperature contours</label>' +
  (FLOW ? ' &nbsp; <label><input type="checkbox" id="xs_s" checked> y-z flowlines</label>' : '');
gd.parentNode.insertBefore(bar, gd);
function show() {
  var x = document.getElementById('xs_x').value, f = document.getElementById('xs_f').value, d = D[x + '|' + f];
  Plotly.restyle(gd, {z: [d.z], y: [d.y], zmin: [d.zmin], zmax: [d.zmax], colorscale: [d.cs],
                      'colorbar.title.text': [f]}, [0]);
  var t = D[x + '|T (deg C)'];
  Plotly.restyle(gd, {z: [t.z, t.z], y: [t.y, t.y]}, [1, 2]);
  Plotly.restyle(gd, {y: [D[x + '|top'], D[x + '|base']]}, [3, 4]);
  if (FLOW) {
    var s = D[x + '|flow'];
    Plotly.restyle(gd, {x: [s.y], y: [s.z], 'marker.size': [s.s]}, [5]);
  }
  Plotly.relayout(gd, {'title.text': HEAD + ': x = ' + x + ' km, ' + f});
}
document.getElementById('xs_x').onchange = show;
document.getElementById('xs_f').onchange = show;
document.getElementById('xs_c').onchange = function () {
  Plotly.restyle(gd, {visible: this.checked}, [1, 2]);
};
if (FLOW) document.getElementById('xs_s').onchange = function () {
  Plotly.restyle(gd, {visible: this.checked}, [5]);
};
""" % (json.dumps(data, separators=(",", ":")), json.dumps(head), json.dumps(flowlines), opts_x, opts_f)
    out = out or os.path.splitext(path)[0] + "_xsec_" + "_".join(f"{x0:g}" for x0 in xs) + ".html"
    fig.write_html(out, include_plotlyjs="cdn", post_script=post)
    print(f"-> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
