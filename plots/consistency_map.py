#!/usr/bin/env python3
"""Plotly page: every converged sweep point as a scatter point, the surface temperature Tsurf on y, the temperate patch's head position
x_head (km, = grounding line - d) on x. Colours: green = consistent steady state; red = thermally forbidden (cold bed nodes above melting);
orange = hydrologically forbidden (thermally fine, but the patch's water sheet is not positive / the hydrology check failed).
A point failing both is red. Points: the sweeps' sweep.csv and the bisections' bisect.csv.

    python3 plots/consistency_map.py Tsurf_268.15_K(base) FILE.csv [FILE.csv ...] -- Tsurf_269.15_K FILE.csv ... [--out FILE.html]
"""
import csv
import re
import sys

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
    xgl = 0.0                                    # the grounding line: the head can be anywhere from the divide (0) to it
    for g in groups:
        m = re.match(r"Tsurf_([0-9.]+)_K", g[0])
        if not m:
            sys.exit(f"first item of a group must be Tsurf_<K>_K..., got {g[0]}")
        ts = float(m.group(1))
        for f, r in rows_of(g[1:]):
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
    fig = go.Figure()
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
