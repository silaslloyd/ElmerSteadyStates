#!/usr/bin/env python3
"""Time per step against mesh size, from a run's Elmer logs: every Elmer run (one per mesh: a remesh starts a new run)
of the jobs listed, its mesh (run.sif's Mesh DB), the mesh's footprint nodes and triangles (case/<mesh>/mesh.header),
and its steps' times: the whole step (every solver's REAL time summed between 'MAIN: Time:' lines, Solver Timing) and
Stokes alone. The first STEPS_SKIP steps of each run (default 2: factorisations, diagnostics) are left out; a run
needs at least 3 steps left to be shown.

    python3 plots/step_cost.py WORK JOB1,JOB2,.. OUT.png [--skip 2] [--title TEXT] [--x nodes|triangles]

Prints a table (run, job, mesh, nodes, triangles, steps, median step and Stokes seconds) and plots the median with the
25-75 % range as error bars, one colour per job."""
import glob
import os
import re
import sys

import numpy as np


def run_steps(log):
    """per complete step: (whole step REAL seconds, Stokes REAL seconds)"""
    steps, cur, stokes, started = [], 0.0, 0.0, False
    for line in open(log, errors="replace"):
        if "MAIN: Time:" in line:
            if started:
                steps.append((cur, stokes))
            started, cur, stokes = True, 0.0, 0.0
        elif "Solver time (CPU,REAL)" in line:
            try:
                v = float(line.split()[-2])
            except ValueError:
                continue
            cur += v
            if "stokes-vec" in line.lower():
                stokes += v
    return steps                       # the last (unfinished) step is not counted


def mesh_of(rundir):
    sif = os.path.join(rundir, "run.sif")
    if not os.path.exists(sif):
        return None
    m = re.search(r'Mesh DB\s+"([^"]*)"\s+"([^"]+)"', open(sif, errors="replace").read())
    return m.group(2) if m else None


def main(argv):
    args, opts, i = [], {}, 0
    while i < len(argv):
        if argv[i].startswith("--"):
            opts[argv[i][2:]] = argv[i + 1]
            i += 2
        else:
            args.append(argv[i])
            i += 1
    if len(args) != 3:
        raise SystemExit(__doc__)
    work, jobs, out = args[0], args[1].split(","), args[2]
    skip = int(opts.get("skip", 2))
    xkey = opts.get("x", "nodes")
    rows = []
    for j in jobs:
        for rd in sorted(glob.glob(os.path.join(work, "runs", f"*_job{j}_*/"))):
            log = os.path.join(rd, "elmer.log")
            if not os.path.exists(log):
                continue
            mesh = mesh_of(rd)
            hdr = os.path.join(work, "case", mesh or "-", "mesh.header")
            if not mesh or not os.path.exists(hdr):
                continue
            nn, nt = (int(v) for v in open(hdr).readline().split()[:2])
            st = run_steps(log)[skip:]
            if len(st) < 3:
                continue
            a = np.array(st)
            rows.append(dict(run=os.path.basename(rd.rstrip("/")), job=j, mesh=mesh, nodes=nn, tri=nt, n=len(a),
                             step=a[:, 0], stokes=a[:, 1]))
    if not rows:
        raise SystemExit("no runs with enough steps found")
    print(f"{'job':>6s} {'mesh':12s} {'nodes':>7s} {'triangles':>9s} {'steps':>5s} {'step s (median, 25-75%)':>26s} "
          f"{'Stokes s':>9s}")
    for r in rows:
        q = np.percentile(r["step"], [25, 50, 75])
        print(f"{r['job']:>6s} {r['mesh']:12s} {r['nodes']:7d} {r['tri']:9d} {r['n']:5d} {q[1]:10.1f} ({q[0]:5.1f}-{q[2]:5.1f})"
              f"      {np.median(r['stokes']):9.1f}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 6))
    # one colour per job (tab20: distinct up to 20 jobs; beyond, the marker shape changes as well)
    cols = [plt.cm.tab20(k % 20) for k in range(20)]
    shapes = "oDv^<>"
    for k, j in enumerate(jobs):
        rr = [r for r in rows if r["job"] == j]
        if not rr:
            continue
        x = np.array([r["nodes" if xkey == "nodes" else "tri"] for r in rr]) / 1e3
        for key, mk, fill in (("step", shapes[(k // 20) % len(shapes)], True), ("stokes", "s", False)):
            q = np.array([np.percentile(r[key], [25, 50, 75]) for r in rr])
            c = cols[(k * 2) % 20 if len(jobs) <= 10 else k % 20]
            ax.errorbar(x, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt=mk, color=c,
                        mfc=c if fill else "none", ms=6, capsize=2, lw=1,
                        label=f"{j} {'whole step' if key == 'step' else 'Stokes'}")
    ax.set_xlabel(f"footprint {'nodes' if xkey == 'nodes' else 'triangles'} (thousands)")
    ax.set_ylabel("seconds per step (median; bars 25-75 %)")
    ax.set_ylim(bottom=0)
    ax.set_title(opts.get("title", f"time per step vs mesh size, jobs {','.join(jobs)}"))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
