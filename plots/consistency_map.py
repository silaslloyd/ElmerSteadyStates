#!/usr/bin/env python3
"""Plotly page: every converged sweep point as a scatter point, the surface temperature Tsurf on y, the temperate patch's head position
x_head (km, = grounding line - d) on x. Colours: green = consistent steady state; red = thermally forbidden (cold bed nodes above melting);
orange = hydrologically forbidden (thermally fine, but the patch's water sheet is not positive / the hydrology check failed).
A point failing both is red. Points: the sweeps' sweep.csv and the bisections' bisect.csv.

    python3 plots/consistency_map.py Tsurf_268.15_K(base) FILE.csv [FILE.csv ...] -- Tsurf_269.15_K FILE.csv ... [--out FILE.html]

A group headed Tsurf_auto takes each file's surface temperature from the state files beside it (points/state_*.npz, key p): for the
margin trackers (jobs/gl_margin_track.py), whose steps run at many different Tsurf.
"""
import csv
import glob
import os
import re
import sys

import numpy as np

_TCACHE = {}


def extrapolate_edge(edge, refined, direction, xgl, span=1.5, dt=0.05):
    """the edge (dict Tsurf -> head x km) continued beyond its coldest (direction -1) or warmest (+1) drawn row from the refined rows nearest
    that end: quadratic through three evenly spaced rows (spacings within a factor 3) if it stays monotone over the span, else the straight
    line through the two nearest. Returns (kind, [(x, T)...]) from the end row to where it reaches the divide (x = 0) / grounding line or the span."""
    drawn = sorted(edge)
    if not drawn:
        return None, []
    t_end = drawn[0] if direction < 0 else drawn[-1]
    rows = sorted(t for t in refined if (t - t_end) * direction <= 1e-9)           # the refined rows at / behind the end
    rows = rows[::-1][:3] if direction > 0 else rows[:3]
    rows = sorted(rows)
    if len(rows) < 2:
        return None, []
    # the end row itself must be one of them (else the line would start away from the last drawn point)
    if abs(rows[0] - t_end if direction < 0 else rows[-1] - t_end) > 1e-9:
        return None, []
    tg = t_end + direction * dt * np.arange(0, int(round(span / dt)) + 1)
    xs = np.array([edge[t] for t in rows])
    kind = "linear"
    near = rows[:2] if direction < 0 else rows[-2:]
    coef = np.polyfit([t - t_end for t in near], [edge[t] for t in near], 1)
    if len(rows) == 3:
        gaps = np.diff(rows)
        if gaps.max() <= 3 * gaps.min():
            c2 = np.polyfit(np.array(rows) - t_end, xs, 2)
            d = np.polyval(np.polyder(c2), tg - t_end)
            if np.all(d * d[0] > 0):
                coef, kind = c2, "quadratic"
    x = np.polyval(coef, tg - t_end)
    out = [(float(x[0]), float(tg[0]))]
    for xi, ti in zip(x[1:], tg[1:]):
        if xi < 0 or xi > xgl:
            lim = 0.0 if xi < 0 else xgl
            xp, tp = out[-1]
            f = (lim - xp) / (xi - xp)
            out.append((lim, float(tp + f * (ti - tp))))
            break
        out.append((float(xi), float(ti)))
    return kind, out


def tsurf_of(csvfile):
    """the surface temperature (K) of the points beside a sweep.csv / bisect.csv: p of any state in its points/ folder (None if none)"""
    d = os.path.dirname(csvfile)
    if d not in _TCACHE:
        t = None
        for st in sorted(glob.glob(os.path.join(d, "points", "state_*.npz"))):
            try:
                with np.load(st) as z:
                    t = round(float(z["p"]), 3)
                break
            except Exception:                                  # noqa: BLE001
                continue
        _TCACHE[d] = t
    return _TCACHE[d]

import plotly.graph_objects as go


def rows_of(files):
    out = []
    for f in files:
        try:
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    out.append((f, r))
        except OSError as e:
            print(f"skip {f}: {e}")
    return out


def num(v, default=None):
    try:
        x = float(v)
        return default if x != x else x
    except (TypeError, ValueError):
        return default


def main():
    a = sys.argv[1:]
    out = "consistency_map.html"
    if "--out" in a:
        i = a.index("--out"); out = a[i + 1]; del a[i:i + 2]
    groups, cur = [], []
    for t in a + ["--"]:
        if t == "--":
            if cur:
                groups.append(cur)
            cur = []
        else:
            cur.append(t)
    cls = {"green": ([], [], [], "consistent"), "orange": ([], [], [], "hydrologically forbidden"), "red": ([], [], [], "thermally forbidden")}
    counts = {k: 0 for k in cls}
    allp = []                                    # (x head km, Tsurf, class) of every point
    xgl = 0.0                                    # the grounding line: the head can be anywhere from the divide (0) to it
    for g in groups:
        m = re.match(r"Tsurf_([0-9.]+)_K", g[0])
        auto = g[0] == "Tsurf_auto"
        if not m and not auto:
            sys.exit(f"first item of a group must be Tsurf_<K>_K or Tsurf_auto, got {g[0]}")
        ts = None if auto else float(m.group(1))
        for f, r in rows_of(g[1:]):
            if auto:
                ts = tsurf_of(f)
                if ts is None:
                    print(f"skip {f}: no state file beside it to read Tsurf from")
                    continue
            if str(r.get("converged", "1")).strip() in ("0", "False", ""):
                continue
            if str(r.get("hydro_status", "")).strip().startswith("no-diag"):
                print(f"skip {f}: no hydrology diagnostics in the state")
                continue
            xh, d = num(r.get("x_head_km")), num(r.get("d_km"))
            xgl = max(xgl, num(r.get("x_gl_km"), 0.0) or 0.0)
            if xh is None:
                continue
            cold = int(num(r.get("n_cold_above_Tm"), 0) or 0)
            hyd = str(r.get("hydro_ok", "1")).strip() not in ("0", "False")
            k = "red" if cold > 0 else ("orange" if not hyd else "green")
            xs, ys, tx, _ = cls[k]
            xs.append(xh); ys.append(ts)
            tx.append(f"Tsurf {ts:.2f} K<br>head x = {xh:.2f} km (d = {d if d is None else round(d, 2)} km)<br>"
                      f"Newton its {r.get('newton_its', '')}, rms(F) {num(r.get('rms_F'), float('nan')):.2e}<br>"
                      f"cold nodes above melting: {cold}; hydrology: {r.get('hydro_status', 'n/a')}"
                      + (f"<br>{'bisection' if f.endswith('bisect.csv') else 'sweep'}" ))
            counts[k] += 1
            allp.append((xh, ts, k))
    fig = go.Figure()
    # the two edges of the consistent window, per Tsurf. A row only marks an edge where that edge is BRACKETED by the data: the left edge
    # (the smallest consistent x) needs a not-consistent point within BRACKET km to its left (or the divide, x ~ 0), the right edge (the largest
    # consistent x) one within BRACKET km to its right. A row with data near one edge only (a margin tracker's) marks that edge alone, never the other;
    # each edge's line joins the rows where it is bracketed.
    REFINED = 5.0       # km: an edge bracketed within this is a refined (bisected) boundary point; the extrapolations are built on these
    BRACKET = 55.0      # km: a not-consistent point farther than this from the consistent run does not bracket the edge (the sweeps' steps are 25-50 km, bisected to 2)
    byT = {}
    for x, t, k in allp:
        byT.setdefault(t, []).append((x, k))
    left, right = {}, {}
    refined_l, refined_r = set(), set()          # the rows whose edge is bracketed within REFINED km (a bisected boundary), not the divide (x ~ 0)
    for t, pts in byT.items():
        cons = [x for x, k in pts if k == "green"]
        if not cons:
            continue
        lo, hi = min(cons), max(cons)
        nl = [lo - x for x, k in pts if k != "green" and lo - BRACKET <= x < lo]
        nr = [x - hi for x, k in pts if k != "green" and hi < x <= hi + BRACKET]
        if lo <= 1.0 or nl:
            left[t] = lo
            if nl and lo > 1.0 and min(nl) <= REFINED:
                refined_l.add(t)
        if nr:
            right[t] = hi
            if min(nr) <= REFINED:
                refined_r.add(t)
    ts_all = sorted(byT)
    if left or right:
        print("left edge per Tsurf: " + ", ".join(f"{t:.2f} K at x = {left[t]:.2f} km" for t in sorted(left)))
        print("right edge per Tsurf: " + ", ".join(f"{t:.2f} K at x = {right[t]:.2f} km" for t in sorted(right)))
    # phase-space shading: every cell of the (x, Tsurf) plane takes the class of its nearest data point (distances in units of
    # LX km and LT K); cells farther than REACH from every point (beyond how far a sweep has got) stay blank
    LX, LT, REACH = 25.0, 1.0, 1.2
    if allp:
        try:
            import numpy as np
            from scipy.spatial import cKDTree
            P = np.array([(x / LX, t / LT) for x, t, _ in allp])
            code = np.array([{"green": 0, "orange": 1, "red": 2}[k] for _, _, k in allp], float)
            gx = np.linspace(-0.02 * (xgl or 550.0), 1.02 * (xgl or 550.0), 400)
            gt = np.linspace(min(t for _, t, _ in allp) - 0.6, max(t for _, t, _ in allp) + 0.6, 160)
            XX, TT = np.meshgrid(gx, gt)
            dist, idx = cKDTree(P).query(np.c_[XX.ravel() / LX, TT.ravel() / LT])
            if left or right:
                # the rule: at each Tsurf, between the left and the right edge green, left of the left edge orange, right of the right edge red;
                # the edges interpolated linearly in Tsurf between the rows where they are bracketed (nearest value beyond the last row); rows
                # colder than every consistent point: all orange. Cells far from every data point stay blank.
                cons_t = [t for t, pts in byT.items() if any(k == "green" for _, k in pts)]
                # colder than the coldest row where an edge is known: that edge is unknown, so no orange / red is claimed there
                Lg = np.interp(gt, sorted(left), [left[t] for t in sorted(left)], left=-np.inf) if left else np.full(gt.shape, -np.inf)
                Rg = np.interp(gt, sorted(right), [right[t] for t in sorted(right)], left=np.inf) if right else np.full(gt.shape, np.inf)
                C = np.where(XX < Lg[:, None], 1.0, np.where(XX > Rg[:, None], 2.0, 0.0))
                if cons_t:
                    C[gt < min(cons_t) - 1e-9, :] = 1.0
                Z = np.where(dist.reshape(XX.shape) < REACH, C, np.nan)
            else:
                Z = np.where(dist < REACH, code[idx], np.nan).reshape(XX.shape)
            col = [[0, "rgba(40,170,60,0.28)"], [1 / 3, "rgba(40,170,60,0.28)"], [1 / 3, "rgba(255,150,0,0.28)"],
                   [2 / 3, "rgba(255,150,0,0.28)"], [2 / 3, "rgba(220,30,30,0.28)"], [1, "rgba(220,30,30,0.28)"]]
            fig.add_trace(go.Heatmap(x=gx, y=gt, z=Z, zmin=0, zmax=2, colorscale=col, showscale=False, hoverinfo="skip",
                                     xgap=0, ygap=0, name="shading"))
        except Exception as e:                     # noqa: BLE001
            print(f"no shading: {e}")
    for edge, name, dash, sym in ((left, "left edge of the consistent window (smallest x)", "solid", "circle"),
                                  (right, "right edge of the consistent window (largest x)", "dash", "diamond")):
        if not edge:
            continue
        et = sorted(edge)                                      # only the Tsurf rows where this edge is bracketed, joined in order
        fig.add_trace(go.Scatter(x=[edge[t] for t in et], y=et, mode="lines+markers", name=name,
                                 line=dict(color="#1b7837", width=2.5, dash=dash), marker=dict(color="#1b7837", size=7, symbol=sym),
                                 hovertext=[f"Tsurf {t:.2f} K: {name.split(' (')[0]} at x = {edge[t]:.2f} km" for t in et], hoverinfo="text"))
    # the edges continued beyond their last drawn rows, from the refined rows (dotted)
    for edge, refined, label in ((left, refined_l, "left"), (right, refined_r, "right")):
        for direction in (-1, +1):
            kind, pts = extrapolate_edge(edge, refined, direction, xgl or 548.93)
            if len(pts) < 2:
                continue
            print(f"{label} edge extrapolated {'colder' if direction < 0 else 'warmer'} ({kind}): from x = {pts[0][0]:.1f} km at {pts[0][1]:.2f} K to "
                  f"x = {pts[-1][0]:.1f} km at {pts[-1][1]:.2f} K")
            fig.add_trace(go.Scatter(x=[q[0] for q in pts], y=[q[1] for q in pts], mode="lines", line=dict(color="#1b7837", width=2, dash="dot"),
                                     name=f"{label} edge extrapolated ({'colder' if direction < 0 else 'warmer'}, from the last refined rows)",
                                     hovertext=[f"extrapolated {label} edge ({kind}): x = {q[0]:.1f} km at {q[1]:.2f} K" for q in pts], hoverinfo="text"))
    for k, (xs, ys, tx, label) in cls.items():
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=f"{label} ({counts[k]})", text=tx, hoverinfo="text",
                                 marker=dict(color=k, size=9, line=dict(color="black", width=0.5))))
    fig.update_xaxes(range=[-0.02 * (xgl or 550.0), 1.02 * (xgl or 550.0)])      # the full range: divide (x = 0) to the grounding line
    fig.update_layout(title="steady-state consistency of the sweep points", xaxis_title="temperate head position x (km)",
                      yaxis_title="surface temperature Tsurf (K)", height=700, legend=dict(title="point"), plot_bgcolor="#eef1f8")
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"{out}: " + ", ".join(f"{k} {n}" for k, n in counts.items()))


if __name__ == "__main__":
    main()
