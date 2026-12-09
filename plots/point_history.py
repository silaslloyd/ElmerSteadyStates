#!/usr/bin/env python3
"""One point of a 3D strip run against time, from packed frames (plots/job_frames.py): the base node nearest to
(x, y) in every frame (each segment its own nearest node, so frames on other meshes work too).

    python3 plots/point_history.py OUT.html FRAMES_seg*.npz --x KM [KM ...] --y KM [--field T|speed|z|hw]

--field T (default): the basal temperature (C); speed: the basal speed (m/yr); z: the base elevation (m); hw: the
water sheet (m). Several --x: one line each (same y). Frames of several runs (different prefixes before _seg, e.g.
hist_seg*.npz and fix_seg*.npz): one line per run and x. Prints the values; OUT.html a line plot.
"""
import argparse
import glob
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("frames", nargs="+")
    ap.add_argument("--x", type=float, nargs="+", required=True)
    ap.add_argument("--y", type=float, required=True)
    ap.add_argument("--field", default="T", choices=("T", "speed", "z", "hw"))
    a = ap.parse_args()
    import plotly.graph_objects as go
    from scipy.spatial import cKDTree

    files = sorted(f for p in a.frames for f in glob.glob(p))
    run_of = lambda f: os.path.basename(f).split("_seg")[0]       # frames of several runs: one line each
    runs = sorted(set(map(run_of, files)))
    series = {(x, r): {} for x in a.x for r in runs}
    for f in files:
        d = np.load(f, allow_pickle=True)
        bx, by = d["base_x"] / 1e3, d["base_y"] / 1e3
        tree = cKDTree(np.c_[bx, by])
        for x in a.x:
            dist, i = tree.query([x, a.y])
            for n, t in enumerate(d["frame_times"]):
                if a.field == "T":
                    v = float(d["base_T"][n][i]) - 273.15
                elif a.field == "speed":
                    v = float(np.hypot(d["base_vx"][n][i], d["base_vy"][n][i]))
                elif a.field == "z":
                    v = float(d["base_z"][n][i])
                else:
                    v = float(d["base_hw"][n][i])
                series[(x, run_of(f))][round(float(t), 1)] = v
            print(f"{f}: x {x:g} km -> node at ({bx[i]:.3f}, {by[i]:.3f}) km, {dist * 1e3:.0f} m away")
    unit = {"T": "C", "speed": "m/yr", "z": "m", "hw": "m"}[a.field]
    fig = go.Figure()
    for (x, r), ser in series.items():
        t = sorted(ser)
        if not t:
            continue
        v = [ser[k] for k in t]
        nm = f"x {x:g} km" + (f", {r}" if len(runs) > 1 else "")
        fig.add_trace(go.Scatter(x=t, y=v, mode="lines+markers", name=nm))
        print(f"{nm}, y {a.y:g} km: " + "  ".join(f"{k:g}: {ser[k]:.5f}" for k in t))
    fig.update_layout(title=f"basal {a.field} at y = {a.y:g} km", xaxis_title="t (yr)",
                      yaxis_title=f"{a.field} ({unit})", height=550)
    fig.write_html(a.out, include_plotlyjs="cdn")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
