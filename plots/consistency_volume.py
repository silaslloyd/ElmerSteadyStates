#!/usr/bin/env python3
"""Plotly page: the consistency map with the ice volume on x instead of the temperate patch's head position: every converged sweep point
(green = consistent, orange = hydrologically forbidden, red = thermally forbidden, as plots/consistency_map.py), Tsurf on y, and on x the
ice cross-section of its state, the area between the lower and the upper ice surface from the divide to the grounding line,
A = integral (Zs - Zb) dx  (km^2, per metre of flowline width; with --floating the shelf beyond the grounding line is included).

The arguments are those of plots/consistency_map.py (the groups `Tsurf_268.15_K FILE.csv ... -- Tsurf_auto FILE.csv ...`):
    python3 plots/consistency_volume.py Tsurf_268.15_K work/.../sweep.csv -- Tsurf_auto work/.../margin_q490c/seg_*/sweep.csv --out vol.html
    --cache FILE   the volumes found (default consistency_volume_cache.json): the states are read once, then the cache is used, so the page
                   can be rebuilt on a machine that does not have the (large) state files: build it once on the cluster, copy the cache.
    --floating     the area to the end of the state's shelf, not to the grounding line
    --x tb         the x axis is the MEAN BASAL TEMPERATURE of the grounded bed (K, length-weighted, divide to grounding line) instead of the area
    --table FILE   also write the points as a csv (Tsurf, d, x_head, class, area)
A state is <folder of the csv>/points/state_<d in 100 m>.npz. Points without a state file or a cached value are left out (counted).
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from consistency_map import num, rows_of, tsurf_of  # noqa: E402


def state_path(csvfile, d_km):
    """the state file of a sweep row: <csv folder>/points/state_<d in 100 m>.npz (5 digits; 4 in the older sweeps)"""
    base = os.path.join(os.path.dirname(csvfile), "points")
    k = int(round(d_km * 10))
    for fmt in (f"state_{k:05d}.npz", f"state_{k:04d}.npz"):
        p = os.path.join(base, fmt)
        if os.path.exists(p):
            return p
    return os.path.join(base, f"state_{k:05d}.npz")


def props(path):
    """what the plots need from one state: the ice area to the grounding line and to the shelf end (km^2) and the mean basal temperature of the grounded bed (K,
    length-weighted, divide to grounding line); None for what the state lacks"""
    from plot_branch_states import extract
    o = extract(path)
    trap = getattr(np, "trapezoid", None) or np.trapz
    res = {"area": None, "area_float": None, "tb": None}
    if "xs" in o and "xzb" in o:
        xs, zs, xz, zb = o["xs"], o["zs"], o["xzb"], o["zb"]
        xa = max(xs.min(), xz.min())
        for key, xe in (("area", o.get("x_gl") or xs.max()), ("area_float", max(xs.max(), xz.max()))):
            xg = np.linspace(xa, min(xe, xs.max(), xz.max()), 4000)
            h = np.interp(xg, xs, zs) - np.interp(xg, xz, zb)
            res[key] = float(trap(np.maximum(h, 0.0), xg) / 1e6)
    xb, tb = o["xb"], o["Tb"]
    xe = o.get("x_gl") or xb.max()
    sel = xb <= xe
    if sel.sum() > 1:
        res["tb"] = float(trap(tb[sel], xb[sel]) / (xb[sel].max() - xb[sel].min()))
    return res


def main():
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help"):
        raise SystemExit(__doc__)
    out, cache_f, table = "consistency_volume.html", "consistency_volume_cache.json", None
    floating = "--floating" in a
    if floating:
        a.remove("--floating")
    xq = "area"
    for flag in ("--out", "--cache", "--table", "--x"):
        if flag in a:
            i = a.index(flag)
            v = a[i + 1]
            del a[i:i + 2]
            if flag == "--out":
                out = v
            elif flag == "--cache":
                cache_f = v
            elif flag == "--x":
                if v not in ("area", "tb"):
                    sys.exit("--x area | tb")
                xq = v
            else:
                table = v
    try:
        with open(cache_f) as fh:
            cache = json.load(fh)
    except (OSError, ValueError):
        cache = {}
    ckey = lambda p: os.path.normpath(p)                                            # noqa: E731
    vkey = "tb" if xq == "tb" else ("area_float" if floating else "area")

    groups, cur = [], []
    for t in a + ["--"]:
        if t == "--":
            if cur:
                groups.append(cur)
            cur = []
        else:
            cur.append(t)
    classes = {"green": ([], [], [], "consistent"), "orange": ([], [], [], "hydrologically forbidden"),
               "red": ([], [], [], "thermally forbidden")}
    rows_out, nmiss, ncomp = [], 0, 0
    for g in groups:
        m = re.match(r"Tsurf_([0-9.]+)_K", g[0])
        auto = g[0] == "Tsurf_auto"
        if not m and not auto:
            sys.exit(f"first item of a group must be Tsurf_<K>_K or Tsurf_auto, got {g[0]}")
        ts = None if auto else float(m.group(1))
        for f, r in rows_of(g[1:]):
            if auto:
                ts = num(r.get("p")) if "p" in r else tsurf_of(f)
                if ts is None:
                    continue
            if str(r.get("converged", "1")).strip() in ("0", "False", ""):
                continue
            d, xh = num(r.get("d_km")), num(r.get("x_head_km"))
            if d is None or xh is None:
                continue
            p = state_path(f, d)
            k = ckey(p)
            if k in cache and not isinstance(cache[k], dict):
                del cache[k]                                                    # an old cache (a bare area)
            if k not in cache:
                if os.path.exists(p):
                    try:
                        cache[k] = props(p)
                        ncomp += 1
                        if ncomp % 20 == 0:
                            print(f"{ncomp} areas computed ...")
                    except Exception as e:                                       # noqa: BLE001
                        print(f"skip {p}: {e!r}")
                        continue
                else:
                    nmiss += 1
                    continue
            A = cache[k].get(vkey)
            if A is None:
                nmiss += 1
                continue
            cold = int(num(r.get("n_cold_above_Tm"), 0) or 0)
            hyd = str(r.get("hydro_ok", "1")).strip() not in ("0", "False")
            cl = "red" if cold > 0 else ("orange" if not hyd else "green")
            xs_, ys_, tx, _ = classes[cl]
            xs_.append(A)
            ys_.append(ts)
            tx.append(f"Tsurf {ts:.2f} K<br>" + (f"mean bed T {A:.3f} K" if xq == "tb" else f"ice area {A:.2f} km^2 (per m width)") + f"<br>head x = {xh:.2f} km (d = {d:g} km)<br>"
                      f"cold nodes above melting: {cold}; hydrology: {r.get('hydro_status', 'n/a')}")
            rows_out.append((ts, d, xh, cl, A))
    with open(cache_f, "w") as fh:
        json.dump(cache, fh)
    print(f"{ncomp} areas computed, {len(cache)} in {cache_f}; {nmiss} points left out (no state file and no cached value)")

    import plotly.graph_objects as go
    fig = go.Figure()
    colour = {"green": "#2e8b3d", "orange": "#e08a00", "red": "#c0272d"}
    for k, (xs_, ys_, tx, name) in classes.items():
        if xs_:
            fig.add_trace(go.Scatter(x=xs_, y=ys_, mode="markers", name=f"{name} ({len(xs_)})", text=tx, hoverinfo="text",
                                     marker=dict(color=colour[k], size=7, line=dict(width=0.5, color="white"))))
    ttl = ("mean basal temperature of the grounded bed" if xq == "tb" else
           "ice cross-section " + ("(to the end of the shelf)" if floating else "(divide to grounding line)"))
    fig.update_layout(title="steady-state consistency of the sweep points: " + ttl,
                      xaxis_title=("mean basal temperature, divide to grounding line (K)" if xq == "tb" else
                                   "ice area between the lower and upper surface (km^2, per m of width)"),
                      yaxis_title="surface temperature Tsurf (K)", height=820, plot_bgcolor="#eef1f8",
                      legend=dict(title="point", x=1.02, xanchor="left", y=1, yanchor="top"))
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out}: " + ", ".join(f"{k} {len(v[0])}" for k, v in classes.items()))
    if table:
        with open(table, "w") as fh:
            fh.write("Tsurf,d_km,x_head_km,class," + ("tb_mean_K" if xq == "tb" else "area_km2") + "\n")
            for row in sorted(rows_out):
                fh.write("%.3f,%g,%.3f,%s,%.5f\n" % row)
        print(f"wrote {table}")


if __name__ == "__main__":
    main()
