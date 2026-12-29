#!/usr/bin/env python3
"""
Progress of running transients from their slurm logs: the rms change of the state per chunk against model time (log y), one line per log, and the exponential growth rate
of the last LAST chunks (the slope of ln(rms change) against t, /yr).

    python3 plots/plot_transient_progress.py slurms/gl_transient_32663.out slurms/gl_transient_32664.out [OUT.html]
A run that resumes another one (the log says "resuming from .../transient_X/... (chunk N)") is placed after chunk N of the log of X, if that log is among the arguments (or give OFFSETS="32697=5000").
A button switches the y axis between the rms change per chunk and per year (the chunks of different runs are of different lengths).
Env: LAST=10 chunks for the growth rate, OFFSETS="job=yr ...". Writes the html only (never opens a browser).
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
    runs = []                                                                          # (file, label, rows, output dir name, resume (dir name, chunk) or None)
    for f in args:
        txt = open(f, errors="replace").read().splitlines()
        rows = [PAT.search(l) for l in txt]
        rows = [(int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4))) for m in rows if m]
        if not rows:
            print(f"{f}: no chunk lines")
            continue
        outd = next((re.search(r"output\s+(\S+)", l).group(1).rstrip("/").split("/")[-1] for l in txt if "transient on" in l and re.search(r"output\s+(\S+)", l)), None)
        rs = next((re.search(r"resuming from (\S+) \(chunk (\d+)\)", l) for l in txt if "resuming from" in l and re.search(r"resuming from (\S+) \(chunk (\d+)\)", l)), None)
        src = None
        if rs:
            d = re.search(r"(transient_[^/]+)", rs.group(1))
            src = (d.group(1) if d else None, int(rs.group(2)))
        runs.append((f, os.path.basename(f).replace("gl_transient_", "").replace(".out", ""), rows, outd, src))
    env_off = dict(kv.split("=") for kv in os.environ.get("OFFSETS", "").split() if "=" in kv)
    ycs, yps = [], []
    for f, lab, rows, outd, src in runs:
        ch, tot, t, r = (np.array(c) for c in zip(*rows))
        off = 0.0
        if lab in env_off:
            off = float(env_off[lab])
        elif src and src[0]:
            for f2, lab2, rows2, outd2, src2 in runs:
                if outd2 == src[0]:
                    tt = {row[0]: row[2] for row in rows2}
                    if src[1] in tt:
                        off = tt[src[1]]
                        print(f"job {lab}: resumes {src[0]} after chunk {src[1]} (t = {off:g} yr): its time starts there")
        t = t + off
        k = min(LAST, len(t))
        g = np.polyfit(t[-k:], np.log(r[-k:]), 1)[0] if k >= 3 else float("nan")
        clen = float(np.median(np.diff(np.r_[0.0, t - off])))                                # the model years of one chunk
        name = f"job {lab}{(' (' + outd + ')') if outd else ''}: chunk {int(ch[-1])}/{int(tot[-1])}, t = {t[-1]:g} yr; last {k} chunks: sigma = {g:+.2e} /yr"
        print(name)
        fig.add_trace(go.Scatter(x=t, y=r, mode="lines+markers", name=name, marker=dict(size=4)))
        ycs.append(list(r)); yps.append(list(r / clen))
    fig.update_layout(title="transient progress: rms change of the state per chunk", xaxis_title="model time (yr)", yaxis_title="rms change per chunk", yaxis_type="log",
                      template="plotly_white", height=600, legend=dict(orientation="h", y=-0.2),
                      updatemenus=[dict(type="buttons", direction="right", x=0.0, y=1.12, xanchor="left", showactive=True, active=0, buttons=[
                          dict(label="per chunk", method="update", args=[{"y": ycs}, {"yaxis.title.text": "rms change per chunk"}]),
                          dict(label="per year", method="update", args=[{"y": yps}, {"yaxis.title.text": "rms change per model year (chunk change / chunk length)"}])]),
                          dict(type="buttons", direction="right", x=0.35, y=1.12, xanchor="left", showactive=True, active=0, buttons=[   # the vertical scale
                          dict(label="log y", method="relayout", args=[{"yaxis.type": "log"}]),
                          dict(label="linear y", method="relayout", args=[{"yaxis.type": "linear"}])])])
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out}")
    # no browser: on tethys webbrowser falls back to a text browser in the terminal (DISPLAY is set by ssh -X)


if __name__ == "__main__":
    main()
