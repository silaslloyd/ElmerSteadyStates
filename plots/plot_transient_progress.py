#!/usr/bin/env python3
"""
Progress of running transients from their slurm logs: the rms change of the state per chunk against model time (log y), one line per log, and the exponential growth rate
of the last LAST chunks (the slope of ln(rms change) against t, /yr).

    python3 plots/plot_transient_progress.py slurms/gl_transient_32663.out slurms/gl_transient_32664.out [OUT.html]
Env: LAST=10 chunks for the growth rate, SHOW=0.
"""
import os
import re
import sys

import numpy as np

LAST = int(os.environ.get("LAST", "10"))
PAT = re.compile(r"chunk\s+(\d+)/(\d+)\s+t\s*=\s*([\d.]+)\s+rms change\s+([\d.eE+-]+)")


def main():
    args = [a for a in sys.argv[1:] if not a.endswith(".html")]
    out = next((a for a in sys.argv[1:] if a.endswith(".html")), "transient_progress.html")
    if not args:
        raise SystemExit(__doc__)
    import plotly.graph_objects as go
    fig = go.Figure()
    for f in args:
        rows = [PAT.search(l) for l in open(f, errors="replace")]
        rows = [(int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4))) for m in rows if m]
        if not rows:
            print(f"{f}: no chunk lines")
            continue
        ch, tot, t, r = (np.array(c) for c in zip(*rows))
        lab = os.path.basename(f).replace("gl_transient_", "").replace(".out", "")
        k = min(LAST, len(t))
        g = np.polyfit(t[-k:], np.log(r[-k:]), 1)[0] if k >= 3 else float("nan")
        name = f"job {lab}: chunk {int(ch[-1])}/{int(tot[-1])}, t = {t[-1]:g} yr; last {k} chunks: sigma = {g:+.2e} /yr"
        print(name)
        fig.add_trace(go.Scatter(x=t, y=r, mode="lines+markers", name=name, marker=dict(size=4)))
    fig.update_layout(title="transient progress: rms change of the state per chunk", xaxis_title="model time (yr)", yaxis_title="rms change per chunk", yaxis_type="log",
                      template="plotly_white", height=600, legend=dict(orientation="h", y=-0.2))
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out}")
    if os.environ.get("SHOW", "1") == "1":
        import webbrowser
        webbrowser.open("file://" + os.path.abspath(out))


if __name__ == "__main__":
    main()
