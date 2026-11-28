#!/usr/bin/env python3
"""Print the sbatch line that remeshes a sweep's consistent point at 20 m (jobs/gl_remesh_point.cmd) and then submits the Arnoldi job on it (STAB=1).
The point: the CONSISTENT row of the sweep with the SMALLEST head x that is >= X_MIN (km), from SWEEP_DIR/seg_*/sweep.csv
(the first consistent state at or beyond X_MIN).
    cd <the repo> && python3 jobs/remesh_cmd.py work/gl_ssa_gl549/sweep_gl549s100q 262
"""
import csv
import glob
import os
import sys

root, xmin = sys.argv[1], float(sys.argv[2])
best = None
for f in glob.glob(os.path.join(root, "seg_*", "sweep.csv")):
    for r in csv.DictReader(open(f)):
        try:
            if int(float(r["consistent"])) != 1 or int(float(r["converged"])) != 1:
                continue
            x = float(r["x_head_km"])
            d = float(r["d_km"])
        except (KeyError, ValueError):
            continue
        if x >= xmin and (best is None or x < best[0]):
            best = (x, d, os.path.dirname(f))
if best is None:
    sys.exit(f"no consistent point with head x >= {xmin} km under {root}")
x, d, seg = best
state = os.path.join(seg, "points", f"state_{int(round(d * 10)):05d}.npz")
tag = os.path.basename(seg)[len("seg_"):]
cfg = os.path.join(os.path.dirname(os.path.dirname(seg)), "refined", tag + ".toml")
for p in (state, cfg):
    if not os.path.exists(p):
        sys.exit(f"missing {p}")
print(f"# head x = {x:g} km (d = {d:g} km), consistent; {state}")
print(f"cd {os.getcwd()} && git pull -q && CFG={cfg} STATE={state} FINE=20 STAB=1 sbatch jobs/gl_remesh_point.cmd")
