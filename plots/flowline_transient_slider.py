#!/usr/bin/env python3
"""
A flowline transient (jobs/gl_transient_point.cmd, jobs/flowline_remesh_transient.cmd) as one plotly page with a time slider: for the start
state and every EVERY-th chunk state (and the last), along the flow:
  1. surface Zs, ice base Zb and bed;
  2. basal temperature T_b (the melting point dashed), temperate bed nodes marked;
  3. speed at the bed and at the surface (m/yr);
  4. water sheet thickness (m), where the state has it;
  5. basal melt rate (m/yr of ice, negative = refreezing; the states' Melt Rate);
and, under them, the grounding line and the head of the temperate bed (its upstream end on grounded ice) against model time, with the
slider's time marked. Fixed axis ranges over all frames. Run it on tethys (login node, nice) and rsync the html.

    python3 plots/flowline_transient_slider.py work/gl_ssa_gl549/transient_U01489_dt10 [OUT.html]

Env: START (the start state, default <run>/start.npz), LAST (only the first LAST chunk states), EVERY (default: so that there are at most 150 frames), X_MIN / X_MAX (km) to zoom, TM (melting point, K, default 273.15).
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ess.statefile import find_name, load_state  # noqa: E402

TM = float(os.environ.get("TM", "273.15"))
XMIN = float(os.environ["X_MIN"]) if "X_MIN" in os.environ else None
XMAX = float(os.environ["X_MAX"]) if "X_MAX" in os.environ else None


def files(run):
    pts = sorted(glob.glob(os.path.join(run, "transient_chunks", "points", "state_[0-9][0-9][0-9][0-9].npz")))
    if os.environ.get("LAST"):
        pts = pts[:int(os.environ["LAST"])]
    every = int(os.environ.get("EVERY", max(1, int(np.ceil(len(pts) / 150)))))
    pick = pts[::every]
    if pts and pts[-1] not in pick:
        pick.append(pts[-1])
    start = os.environ.get("START") or os.path.join(run, "start.npz")      # START=<file>: the run's start (START_READY runs write none in their folder)
    return ([start] if os.path.exists(start) else []) + pick, every, len(pts)


def field(s, name):
    """(gids, values) of a field: the layout's unknowns, then the diagnostics, then the frozen fields (the evolving ones are in the diagnostics)"""
    for n in s.layout.names:
        if n.lower() == name.lower():
            b = next(b for b in s.layout.blocks if b.name == n)
            return b.gids, s.layout.split(s.x)[n]
    for src in (s.diag, s.frozen):
        try:
            return src[find_name(src, name)]
        except KeyError:
            pass
    return None


def on(rec, g):
    """values of rec = (gids, vals) at the nodes g (NaN where rec has none)"""
    gr, vr = rec
    o = np.argsort(gr)
    k = np.clip(np.searchsorted(gr[o], g), 0, len(gr) - 1)
    return np.where(gr[o][k] == g, np.asarray(vr, float)[o][k], np.nan)


def extract(path):
    s = load_state(path)
    cx, cy = field(s, "coordinate 1"), field(s, "coordinate 2")
    side = np.nanmin(cy[1])
    gb = s.frozen[find_name(s.frozen, "ColdTempMask")][0]
    gb = gb[np.isclose(on(cy, gb), side)]
    xb = on(cx, gb)
    o = np.argsort(xb)
    gb, xb = gb[o], xb[o]
    out = {"t": float(s.meta.get("time", 0.0)), "x": xb / 1e3}
    out["Tb"] = on(field(s, "Temperature"), gb)
    ct = field(s, "ColdTempMask")
    gm = field(s, "GroundedMask")
    temp = on(ct, gb) > 0
    grounded = on(gm, gb) > -0.5 if gm is not None else np.ones(len(gb), bool)
    out["temp"] = temp & grounded
    out["x_gl"] = float(xb[grounded].max() / 1e3) if grounded.any() else np.nan
    out["x_head"] = float(xb[temp & grounded].min() / 1e3) if (temp & grounded).any() else np.nan
    zb, bed = field(s, "Zb"), field(s, "bedrock")
    out["zb"] = on(zb, gb) if zb is not None else np.full(len(gb), np.nan)
    out["bed"] = on(bed, gb) if bed is not None else np.full(len(gb), np.nan)
    zs = field(s, "Zs")
    gs = zs[0][np.isclose(on(cy, zs[0]), side)]
    xs = on(cx, gs)
    os_ = np.argsort(xs)
    gs = gs[os_]
    out["xs"], out["zs"] = xs[os_] / 1e3, on(zs, gs)
    u = field(s, "Velocity 1")
    out["ub"] = on(u, gb) if u is not None else np.full(len(gb), np.nan)
    out["us"] = np.interp(xb, xs[os_], on(u, gs)) if u is not None else np.full(len(gb), np.nan)
    hw = field(s, "Water Sheet Thickness")
    out["hw"] = np.where(temp & grounded, on(hw, gb), np.nan) if hw is not None else np.full(len(gb), np.nan)
    mr = field(s, "Melt Rate")                     # m/yr of ice, negative = refreezing (the sheet's source; thermal = elmerstreams states)
    out["mr"] = np.where(grounded, on(mr, gb), np.nan) if mr is not None else np.full(len(gb), np.nan)
    return out


def r(a, n=7):      # 7 significant digits: x to 1 m (n=4 rounded x to 0.1 km and drew staircases)
    return [None if not np.isfinite(v) else float(f"{v:.{n}g}") for v in np.asarray(a, float)]


def main():
    args = [a for a in sys.argv[1:] if not a.endswith(".html")]
    if len(args) != 1:
        raise SystemExit(__doc__)
    run = args[0].rstrip("/")
    out_html = next((a for a in sys.argv[1:] if a.endswith(".html")), os.path.basename(run) + "_slider.html")
    fl, every, n_all = files(run)
    if not fl:
        raise SystemExit(f"no states in {run}")
    S = []
    for f in fl:
        try:
            S.append(extract(f))
            S[-1]["name"] = os.path.basename(f)
            print(f"{os.path.basename(f)}: t = {S[-1]['t']:g} yr, grounding line {S[-1]['x_gl']:.2f} km, head {S[-1]['x_head']:.2f} km", flush=True)
        except Exception as e:      # noqa: BLE001
            print(f"{f}: skipped ({e!r})", flush=True)
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=6, cols=1, shared_xaxes=False, vertical_spacing=0.04, row_heights=[0.2, 0.17, 0.17, 0.14, 0.14, 0.18],
                        subplot_titles=("geometry (m)", "basal temperature (K)", "speed (m/yr)", "water sheet (m)",
                                        "basal melt rate (m/yr of ice; < 0 refreezing)",
                                        "grounding line and head of the temperate bed (km)"))

    def traces(d):
        tx = np.where(d["temp"], d["x"], np.nan)
        return [go.Scatter(x=r(d["xs"]), y=r(d["zs"]), name="Zs", line=dict(color="#1f77b4")),
                go.Scatter(x=r(d["x"]), y=r(d["zb"]), name="Zb", line=dict(color="#17becf")),
                go.Scatter(x=r(d["x"]), y=r(d["bed"]), name="bed", line=dict(color="#7f7f7f")),
                go.Scatter(x=r(d["x"]), y=r(d["Tb"], 9), name="T_b", line=dict(color="#d62728")),
                go.Scatter(x=r(tx), y=[TM if np.isfinite(v) else None for v in tx], name="temperate", mode="markers",
                           marker=dict(color="#ff7f0e", size=4)),
                go.Scatter(x=r(d["x"]), y=r(d["ub"]), name="u bed", line=dict(color="#9467bd")),
                go.Scatter(x=r(d["x"]), y=r(d["us"]), name="u surface", line=dict(color="#2ca02c")),
                go.Scatter(x=r(d["x"]), y=r(d["hw"]), name="h_w", line=dict(color="#8c564b")),
                go.Scatter(x=r(d["x"]), y=r(d["mr"]), name="melt rate", line=dict(color="#e377c2")),
                go.Scatter(x=[d["t"], d["t"]], y=[lo_x, hi_x], name="now", mode="lines", line=dict(color="black", dash="dot"),
                           showlegend=False)]
    rows = [1, 1, 1, 2, 2, 3, 3, 4, 5, 6]
    t_all = np.array([d["t"] for d in S])
    xg = np.array([d["x_gl"] for d in S])
    xh = np.array([d["x_head"] for d in S])
    lo_x = float(np.nanmin(np.r_[xg, xh])) - 2 if np.isfinite(np.r_[xg, xh]).any() else 0
    hi_x = float(np.nanmax(np.r_[xg, xh])) + 2 if np.isfinite(np.r_[xg, xh]).any() else 1
    for tr, rw in zip(traces(S[0]), rows):
        fig.add_trace(tr, row=rw, col=1)
    fig.add_trace(go.Scatter(x=r(t_all), y=r(xg, 6), name="grounding line", line=dict(color="#1f77b4")), row=6, col=1)
    fig.add_trace(go.Scatter(x=r(t_all), y=r(xh, 6), name="temperate head", line=dict(color="#ff7f0e")), row=6, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="#999", row=5, col=1)
    fig.add_hline(y=TM, line_dash="dash", line_color="#999", row=2, col=1)
    idx = list(range(10))
    frames = [go.Frame(data=traces(d), traces=idx, name=str(i)) for i, d in enumerate(S)]
    fig.frames = frames

    def rng(keys, pad=0.05):
        v = np.concatenate([np.asarray(d[k], float) for d in S for k in keys])
        v = v[np.isfinite(v)]
        if not len(v):
            return None
        a, b = float(v.min()), float(v.max())
        return [a - pad * (b - a + 1e-9), b + pad * (b - a + 1e-9)]
    xr = [XMIN, XMAX] if XMIN is not None and XMAX is not None else [0, float(max(np.nanmax(d["x"]) for d in S))]
    for rw in (1, 2, 3, 4, 5):
        fig.update_xaxes(range=xr, row=rw, col=1, title_text="x (km)" if rw == 5 else None)
    fig.update_yaxes(range=rng(["zs", "zb", "bed"]), row=1, col=1)
    fig.update_yaxes(range=rng(["Tb"]), row=2, col=1)
    fig.update_yaxes(range=rng(["ub", "us"]), row=3, col=1)
    if rng(["hw"]):
        fig.update_yaxes(range=rng(["hw"]), row=4, col=1)
    if rng(["mr"]):
        fig.update_yaxes(range=rng(["mr"]), row=5, col=1)
    fig.update_xaxes(title_text="model time (yr)", row=6, col=1)
    fig.update_yaxes(range=[lo_x, hi_x], row=6, col=1)
    steps = [dict(method="animate", label=f"{d['t']:g}", args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                                            transition=dict(duration=0))]) for i, d in enumerate(S)]
    fig.update_layout(height=1750, title=f"{os.path.basename(run)}: {len(S)} states (every {every} of {n_all} chunks)",
                      sliders=[dict(active=0, steps=steps, currentvalue=dict(prefix="t = ", suffix=" yr"), x=0.06, len=0.94, y=1.035, yanchor="bottom", pad=dict(t=0, b=0))],
                      margin=dict(t=190),
                      updatemenus=[dict(type="buttons", showactive=False, x=0, y=1.035, xanchor="left", yanchor="bottom", direction="down",
                                        buttons=[dict(label="play", method="animate",
                                                      args=[None, dict(frame=dict(duration=150, redraw=True), fromcurrent=True)]),
                                                 dict(label="pause", method="animate",
                                                      args=[[None], dict(mode="immediate", frame=dict(duration=0))])])])
    fig.write_html(out_html, include_plotlyjs="cdn")
    print(f"wrote {out_html} ({os.path.getsize(out_html) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
