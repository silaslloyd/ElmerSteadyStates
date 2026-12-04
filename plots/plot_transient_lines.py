#!/usr/bin/env python3
"""
Line plots only of transient runs: basal temperature T_b(x) and surface Zs(x) of the start state and of every EVERY-th chunk
state (and the last), coloured by model time, one column per run. Writes ONE small html (a few hundred kB, no states in it):
run it on the cluster and rsync only the html.

    python3 plots/plot_transient_lines.py work/gl_ssa_gl549/transient_R0352dt1 work/gl_ssa_gl549/transient_R0450dt1+work/gl_ssa_gl549/transient_R0450dt5 [OUT.html]
A column of runs joined by + is one column: the later runs continue the first (a resumed run whose times start again near 0 is shifted to follow the last time of the run before it; T_OFFSET=yr sets that shift by hand).
Env: EVERY (default 5; EVERY_LATE for the later runs of a column, default 1: their chunks are longer), T_OFFSET, MELT=1 adds a row with the basal melt rate (mm/yr -> m/yr as stored), X_MIN / X_MAX (km) to zoom.
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from plot_branch_states import extract  # noqa: E402

EVERY = int(os.environ.get("EVERY", "5"))
EVERY_LATE = int(os.environ.get("EVERY_LATE", "1"))
MELT = os.environ.get("MELT", "0") == "1"
XMIN = float(os.environ["X_MIN"]) if "X_MIN" in os.environ else None
XMAX = float(os.environ["X_MAX"]) if "X_MAX" in os.environ else None


def run_files(run, every=None):
    start = os.path.join(run, "start.npz")
    pts = sorted(glob.glob(os.path.join(run, "transient_chunks", "points", "state_[0-9][0-9][0-9][0-9].npz")))
    pick = pts[::(every or EVERY)]
    if pts and pts[-1] not in pick:
        pick.append(pts[-1])
    return ([start] if os.path.exists(start) else []) + pick


def colour(f):
    """viridis (dark violet -> yellow) as an rgb string for f in [0, 1]"""
    stops = [(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)]
    f = min(max(f, 0.0), 1.0) * (len(stops) - 1)
    i = min(int(f), len(stops) - 2)
    a, b, w = stops[i], stops[i + 1], f - i
    return "rgb(%d,%d,%d)" % tuple(round(a[j] + w * (b[j] - a[j])) for j in range(3))


def main():
    args = [a for a in sys.argv[1:] if not a.endswith(".html")]
    outs = [a for a in sys.argv[1:] if a.endswith(".html")]
    if not args:
        raise SystemExit(__doc__)
    out = outs[0] if outs else "transient_lines.html"
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    nr = 3 if MELT else 2
    titles = []
    for run in args:
        titles.append("+".join(os.path.basename(r.rstrip("/")) for r in run.split("+")))
    fig = make_subplots(rows=nr, cols=len(args), shared_xaxes=True, vertical_spacing=0.05, horizontal_spacing=0.07,
                        subplot_titles=titles)
    for c, run in enumerate(args, 1):
        S, ts = [], []
        for ri, r1 in enumerate(run.split("+")):
            files = run_files(r1, EVERY_LATE if ri else None)
            if not files:
                print(f"{r1}: no states found")
                continue
            Sr = []
            for f in files:
                try:
                    Sr.append(extract(f))
                except Exception as e:                    # a half-written file
                    print(f"skipped {f}: {e}")
            tr = [s_.get("t", 0.0) for s_ in Sr]
            if ri and ts and tr:
                off = float(os.environ["T_OFFSET"]) if "T_OFFSET" in os.environ else (max(ts) if min(tr) < max(ts) else 0.0)
                print(f"{r1}: the times in its states run {min(tr):g} .. {max(tr):g} yr; shifted by {off:g} yr to follow the run before it")
                tr = [t_ + off for t_ in tr]
                for s_, t_ in zip(Sr, tr):
                    s_["t"] = t_
            S += Sr
            ts += tr
        if not S:
            continue
        t0, t1 = min(ts), max(ts)
        print(f"{run}: {len(S)} states, t = {t0:g} .. {t1:g} yr")
        for s, t in zip(S, ts):
            col = colour((t - t0) / (t1 - t0) if t1 > t0 else 0.0)
            lab = f"t = {t:g} yr"
            kw = dict(mode="lines", line=dict(color=col, width=1.4), name=lab, legendgroup=f"{c}-{lab}", showlegend=False)
            fig.add_trace(go.Scatter(x=s["xb"] / 1e3, y=s["Tb"], **kw, hovertemplate=lab + "<br>x %{x:.1f} km<br>Tb %{y:.3f} K<extra></extra>"), row=1, col=c)
            if "zs" in s:
                fig.add_trace(go.Scatter(x=s["xs"] / 1e3, y=s["zs"], **kw, hovertemplate=lab + "<br>x %{x:.1f} km<br>Zs %{y:.1f} m<extra></extra>"), row=2, col=c)
            if MELT and "mr" in s:
                fig.add_trace(go.Scatter(x=s["xmr"] / 1e3, y=s["mr"], **kw, hovertemplate=lab + "<br>x %{x:.1f} km<br>melt %{y:.3g}<extra></extra>"), row=3, col=c)
        fig.update_yaxes(title_text="basal T (K)" if c == 1 else None, row=1, col=c)
        fig.update_yaxes(title_text="surface Zs (m)" if c == 1 else None, row=2, col=c)
        if MELT:
            fig.update_yaxes(title_text="melt rate" if c == 1 else None, row=3, col=c)
        fig.update_xaxes(title_text="x (km)", row=nr, col=c)
    if XMIN is not None or XMAX is not None:
        fig.update_xaxes(range=[XMIN, XMAX])
    fig.update_layout(height=330 * nr, width=560 * len(args) + 80, template="plotly_white",
                      title=f"start state and every {EVERY}th chunk, dark = early, yellow = late",
                      margin=dict(l=70, r=20, t=80, b=50))
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out} ({os.path.getsize(out) / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
