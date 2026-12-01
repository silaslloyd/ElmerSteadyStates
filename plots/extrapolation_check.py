#!/usr/bin/env python3
"""
The extrapolation predictor (ess/predictor.py extrapolate_values) on a sweep's solved points, no model runs: the profiles
of the NEXT patch lengths beyond the last solved point, --step km apart (default 12.5) down to the grounding line (or
--next N of them), each from all the solved points. --retro instead: every solved point predicted from the points before it (to compare with what
the sweep found).

  python3 plots/extrapolation_check.py STATE [STATE ...] [--orders 2] [--head KM ...] [--next N] [--step 12.5] [--margin 2] [--zs-min 4] [--retro] [--out page.html]

Rule (surface Zs and bed temperature at the ice base, each at FIXED x): downstream of the new head (the new patch) the
latest point's value, unchanged; upstream of it every x with at least two earlier values where it was still cold
(upstream of that point's head, 2 km margin) is extrapolated in d: linearly through the two nearest points, the
quadratic (--orders 2) blended in where a third point was cold too (no steps). Between the last extrapolated x and the
new head: bed temperature the straight line to the latest value at the head; surface the temperate surface plus an
offset falling linearly to 0 at the head (never below the latest surface).

One plotly page, a slider over the predicted point: Zs and bed temperature (actual, the previous point as it is, the
extrapolations), Axes fixed over all the points. A table of rms errors
(upstream of the new head) is printed. Also written beside the page: <page>.npz, the predicted profiles.
Needs numpy and plotly.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from ess.predictor import extrapolate_values  # noqa: E402


def profiles(paths):
    """[(d km, head km, (x, Zs), (x, bed T))] of the sweep points among paths, longest patch first, one per d"""
    from sweep_profiles import one
    out = {}
    for p in paths:
        try:
            d, xgl, s, b = one(p)[:4]
        except Exception as e:
            print(f"skip {p}: {e}")
            continue
        if d is None or xgl is None:
            continue
        out.setdefault(round(d * 10), (d, xgl - d, s, b))
    return [out[k] for k in sorted(out, reverse=True)]


def _on(x, prof):
    """the profile (x, v) pooled over equal x and interpolated to x"""
    px, pv = prof
    ux, inv = np.unique(np.round(px, 4), return_inverse=True)
    mv = np.bincount(inv, pv) / np.bincount(inv)
    return np.interp(x, ux, mv)


def _common(prev):
    """the temperate (common) surface: the solved points' values at their own heads, and the latest point's surface
    downstream of its head; a function of x"""
    px, pv = [], []
    for d, head, (xz, zs), _ in prev:
        ux, inv = np.unique(np.round(xz, 4), return_inverse=True)
        mz = np.bincount(inv, zs) / np.bincount(inv)
        px.append(head)
        pv.append(float(np.interp(head, ux, mz)))
    d0, h0, (xz, zs), _ = prev[0]
    t = xz >= h0
    px += list(xz[t])
    pv += list(zs[t])
    o = np.argsort(px)
    px, pv = np.array(px)[o], np.array(pv)[o]
    return lambda x: np.interp(x, px, pv)


BED_EXTRAP = False      # True (--bed-extrap): also extrapolate the bed temperature per x in d (noisy where profiles cross)
ENV_TOL = 0.01          # K: the bed temperature change between the last two solved profiles below which a point is on the envelope


def predict(prev, x_z, x_t, d, head, orders, margin, zs_min=4):
    """prev: the solved points, the latest (nearest in d) first. Returns {'Zs': {...}, 'Tb': {...}} with x and the
    prediction per order (o<order>), 'previous' (the latest point) and 'x_a' (the last x extrapolated from data).
    At fixed x: every x upstream of the new head with enough earlier cold values (surface: --zs-min, default four; bed temperature: two) is extrapolated in d (linear
    through the two nearest, the saturating exponential where a third point shows the rise levelling off); between the
    last such x and the new head: the surface a STRAIGHT LINE to the latest point's value at the head, the bed temperature
    ONE envelope curve (the latest profile's cold side continued, saturating to melting, the same for every head) up to the head (then the
    temperate value: the mask); the new patch unchanged."""
    ds, hs = [q[0] for q in prev], [q[1] for q in prev]
    res = {"Zs": dict(x=x_z), "Tb": dict(x=x_t)}
    for name, x, j in (("Zs", x_z, 2), ("Tb", x_t, 3)):
        V = np.array([_on(x, q[j]) for q in prev])
        res[name]["previous"] = V[0]
        Tm = V.max()
        for od in orders:
            out, deg = extrapolate_values(x, V, ds, hs, d, head, order=od, join=False, margin=margin, saturate=True)
            nmin = zs_min if name == "Zs" else 2               # earlier cold values needed: the surface zs_min, the bed temperature 2
            ncold = (x[None, :] < (np.array(hs) - margin)[:, None]).sum(axis=0)
            full = (deg >= 1) & (ncold >= nmin) & (x < head)
            if name == "Zs":
                out = np.maximum(out, V[0])                    # cold ice is higher: never below the latest surface
            else:
                out = np.minimum(out, Tm)                      # never above the melting value of the data
            if full.any():
                ia = int(np.argmax(np.where(full, x, -np.inf)))
                xa = x[ia]
                rest = (x > xa) & (x < head)
                vb = float(np.interp(head, x, V[0]))           # the latest point's value at the new head (temperate side)
                if rest.any() and head > xa:
                    if name == "Zs":                           # the surface: a straight line to the temperate surface at the head
                        out[rest] = out[ia] + (vb - out[ia]) * (x[rest] - xa) / (head - xa)
                    else:                                      # the bed temperature: ONE envelope curve for every head (below)
                        x0 = hs[0] - margin                    # the latest solved profile's cold side is on the envelope; beyond its head
                        c0 = x <= x0                           # the envelope continues it: slope over the last 50 km, saturating to melting
                        T0 = float(np.interp(x0, x[c0], V[0][c0]))
                        nb = c0 & (x >= x0 - 50.0)
                        sl = np.polyfit(x[nb], V[0][nb], 1)[0] if nb.sum() > 2 else 0.0
                        k = max(sl, 0.0) / max(Tm - T0, 1e-9)
                        # where the last two solved profiles no longer differ (< ENV_TOL K) they lie on the envelope: nothing to extrapolate there
                        # (the per-x extrapolation of differences that small is noise); xe: the last x that is still extrapolated
                        x1 = (hs[1] if len(hs) > 1 else hs[0]) - margin
                        bad = (x < x1 - 20.0) & (np.abs(V[0] - V[1]) >= ENV_TOL) if len(V) > 1 else np.zeros(len(x), bool)
                        xe = min(float(xa), float(x[bad].max()) if bad.any() else float(x.min()))
                        if not BED_EXTRAP:                     # default: the latest solved profile everywhere (the profiles cross, no usable trend)
                            xe = float(x.min()) - 1.0
                        seg = (x > xe) & (x <= x0)             # from there to the latest head: the latest profile's values
                        out[seg & (x < head)] = V[0][seg & (x < head)]
                        far = (x > x0) & (x < head)            # beyond it: the same envelope curve for every head
                        out[far] = Tm - (Tm - T0) * np.exp(-k * (x[far] - x0))
                        w = np.clip((x - (xe - 30.0)) / 30.0, 0.0, 1.0)             # the extrapolated change dies out smoothly into it
                        w = w * w * (3.0 - 2.0 * w)
                        out = np.where(x <= xe, out * (1.0 - w) + V[0] * w, out)
                        out = np.minimum(out, Tm)
                res[name]["x_a"] = float(xa)
            out[x >= head] = V[0][x >= head]                   # the new patch: unchanged
            res[name][f"o{od}"] = out
    return res


def cases(pts, orders=(1, 2), margin=2.0, zs_min=4):
    """for each point k >= 1: predicted from the longer patches before it; dict(d, head, n, Zs, Tb) with 'actual' added"""
    res = []
    for k in range(1, len(pts)):
        d, head = pts[k][0], pts[k][1]
        prev = pts[:k][::-1]
        x_z = np.sort(pts[k][2][0])
        x_t = np.sort(pts[k][3][0])
        c = dict(d=d, head=head, n=len(prev), **predict(prev, x_z, x_t, d, head, orders, margin, zs_min))
        c["Zs"]["actual"] = _on(x_z, pts[k][2])
        c["Tb"]["actual"] = _on(x_t, pts[k][3])
        res.append(c)
    return res


def forward(pts, ds_new, orders=(2,), margin=2.0, zs_min=4):
    """the extrapolation to patch lengths beyond the solved points: each from ALL the points (not chained), on the last
    point's x grid. dicts like cases() without 'actual'"""
    prev = pts[::-1]                                   # the shortest patch (the latest) first
    xgl = pts[-1][0] + pts[-1][1]
    x_z, x_t = np.sort(pts[-1][2][0]), np.sort(pts[-1][3][0])
    res = []
    for d in ds_new:
        head = xgl - d
        c = dict(d=d, head=head, n=len(prev), **predict(prev, x_z, x_t, d, head, orders, margin, zs_min))
        res.append(c)
        o = f"o{orders[-1]}"
        if len(ds_new) <= 3:                           # a few extrapolations: the numbers at some x
            xs = c["Zs"]["x"]
            print(f"  last solved point: d = {prev[0][0]:.1f} km, head {prev[0][1]:.1f} km; extrapolated from data upstream of x = "
                  f"{c['Zs'].get('x_a', float('nan')):.1f} km (Zs), {c['Tb'].get('x_a', float('nan')):.1f} km (Tb); then the surface a straight line, the bed temperature its envelope, to the head")
            print(f"  {'x km':>8} {'Zs last':>10} {'Zs extrap':>10} {'Tb last':>10} {'Tb extrap':>10}")
            for xv in (0, 50, 100, 150, 200, 250, 275, 300, 325, c['head']):
                iz, it = int(np.argmin(np.abs(xs - xv))), int(np.argmin(np.abs(c['Tb']['x'] - xv)))
                print(f"  {xs[iz]:8.1f} {c['Zs']['previous'][iz]:10.2f} {c['Zs'][o][iz]:10.2f} {c['Tb']['previous'][it]:10.4f} {c['Tb'][o][it]:10.4f}")
        print(f"d = {d:.1f} km (head {head:.1f} km): max change from the last point: Zs "
              f"{np.max(np.abs(c['Zs'][o] - c['Zs']['previous'])):.3g} m, bed T {np.max(np.abs(c['Tb'][o] - c['Tb']['previous'])):.3g} K")
    return res


def table(cs, orders):
    names = ["previous"] + [f"order {o}" for o in orders]
    print(f"{'d km':>8} {'pts':>3}  " + "  ".join(f"Zs {n:>9}" for n in names) + "  |  " + "  ".join(f"Tb {n:>9}" for n in names))
    for c in cs:
        row = []
        for name in ("Zs", "Tb"):
            m = c[name]["x"] < c["head"]
            for key in ["previous"] + [f"o{o}" for o in orders]:
                e = c[name][key][m] - c[name]["actual"][m]
                row.append(f"{np.sqrt(np.mean(e ** 2)) if m.any() else np.nan:12.4g}")
        print(f"{c['d']:8.1f} {c['n']:3d}  " + "  ".join(row[:len(names)]) + "  |  " + "  ".join(row[len(names):]))


def page(pts, cs, orders, out):
    """one frame: every solved point's profile solid black, every extrapolated one dashed (one colour per order)"""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("surface elevation Zs (m)", "bed temperature at the ice base (K)"))
    col = {1: "#1f77b4", 2: "#d62728", 3: "#2ca02c"}
    for k, q in enumerate(pts):
        for j, r_ in ((2, 1), (3, 2)):
            x, v = q[j]
            o = np.argsort(x)
            fig.add_trace(go.Scatter(x=x[o], y=v[o], mode="lines", name="solved", legendgroup="solved",
                                     showlegend=k == 0 and r_ == 1, line=dict(color="black", width=1.5),
                                     hovertemplate=f"solved d = {q[0]:.1f} km<br>x = %{{x:.1f}} km<br>%{{y:.4g}}<extra></extra>"), r_, 1)
    first = True
    for c in cs:
        for name, r_ in (("Zs", 1), ("Tb", 2)):
            d = c[name]
            x = d["x"]
            xa = d.get("x_a", np.nan)
            for od in orders:
                y = d[f"o{od}"]
                ext = (x <= xa) | (x >= c["head"]) if np.isfinite(xa) else np.ones(len(x), bool)
                join = (x >= xa) & (x <= c["head"]) if (np.isfinite(xa) and name == "Zs") else np.zeros(len(x), bool)
                ext = ext | ((x >= xa) & (x <= c["head"]) & (name != "Zs")) if np.isfinite(xa) else ext
                hv = f"extrapolated d = {c['d']:.1f} km<br>x = %{{x:.1f}} km<br>%{{y:.4g}}<extra></extra>"
                fig.add_trace(go.Scatter(x=np.where(ext, x, np.nan), y=y, mode="lines", name=f"extrapolated, order {od}",
                                         legendgroup=f"o{od}", showlegend=first and r_ == 1,
                                         line=dict(color=col.get(od, "purple"), width=1.5, dash="dash"), hovertemplate=hv), r_, 1)
                fig.add_trace(go.Scatter(x=np.where(join, x, np.nan), y=y, mode="lines", name="straight-line join to the head (surface)",
                                         legendgroup="join", showlegend=first and r_ == 1,
                                         line=dict(color=col.get(od, "purple"), width=2.5), hovertemplate=hv), r_, 1)
        first = False
    fig.update_xaxes(title_text="x (km)", row=2, col=1)
    fig.update_layout(template="plotly_white", height=900, margin=dict(t=60, r=200),
                      legend=dict(x=1.01, y=1.0, xanchor="left", yanchor="top"))
    fig.write_html(out, include_plotlyjs="cdn")


def main():
    a = sys.argv[1:]

    def opt(name, default, conv):
        nonlocal a
        if name in a:
            i = a.index(name)
            v = a[i + 1]
            del a[i:i + 2]
            return conv(v)
        return default
    out = opt("--out", "extrapolation_check.html", str)
    orders = [2]
    if "--orders" in a:
        i = a.index("--orders")
        j = i + 1
        orders = []
        while j < len(a) and not a[j].startswith("--") and a[j].isdigit():
            orders.append(int(a[j]))
            j += 1
        del a[i:j]
    global ENV_TOL, BED_EXTRAP
    BED_EXTRAP = "--bed-extrap" in sys.argv
    ENV_TOL = opt("--env-tol", ENV_TOL, float)
    margin = opt("--margin", 2.0, float)
    zs_min = opt("--zs-min", 4, int)
    heads = []                                         # --head KM (repeatable): extrapolate only to these heads
    while "--head" in a:
        heads.append(opt("--head", None, float))
    nxt = opt("--next", None, int)
    step = opt("--step", 12.5, float)
    retro = "--retro" in a
    a = [t for t in a if t != "--retro"]
    pts = profiles(a)
    if len(pts) < 2:
        sys.exit("fewer than two sweep points")
    if retro:                                          # every point predicted from the longer patches before it
        cs = cases(pts, orders, margin, zs_min)
        table(cs, orders)
    else:                                              # the next patch lengths beyond the last solved point
        if heads:
            xgl = pts[-1][0] + pts[-1][1]
            dl = [xgl - h for h in heads]
        else:
            n = nxt if nxt else int(np.ceil(pts[-1][0] / step - 1e-9)) - 1      # down to the grounding line (d > 0)
            dl = [pts[-1][0] - step * (k + 1) for k in range(n)]
        cs = forward(pts, dl, orders, margin, zs_min)
    page(pts, cs, orders, out)
    np.savez(os.path.splitext(out)[0] + ".npz", **{f"d{c['d']:.1f}_{n}_{k}": c[n][k] for c in cs for n in ("Zs", "Tb")
                                                   for k in c[n]})
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
