#!/usr/bin/env python3
"""The mesh size over model time for a run's remeshes: triangles of each mesh (case/<mesh>/mesh.header) at the model
time it started (<work>/<mesh>_start.npz, meta::time), against the triangle budget (--max-triangles).

    python3 plots/mesh_growth.py WORK JOB1,JOB2,.. OUT.png [--budget 500000] [--title TEXT]

Meshes: every <work>/<job>m<NNN>_start.npz of the jobs listed (the meshes made by each job's remeshes)."""
import glob
import os
import sys

import numpy as np


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    opts = {}
    for i, a in enumerate(argv):
        if a.startswith("--"):
            opts[a[2:]] = argv[i + 1]
            args.remove(argv[i + 1])
    if len(args) != 3:
        raise SystemExit(__doc__)
    work, jobs, out = args[0], args[1].split(","), args[2]
    budget = float(opts.get("budget", 500000))
    rows = []
    for j in jobs:
        for st in sorted(glob.glob(os.path.join(work, f"{j}m[0-9][0-9][0-9]_start.npz"))):
            name = os.path.basename(st)[:-len("_start.npz")]
            hdr = os.path.join(work, "case", name, "mesh.header")
            if not os.path.exists(hdr):
                continue
            with np.load(st) as z:
                t = float(z["meta::time"]) if "meta::time" in z.files else np.nan
            ntri = int(open(hdr).readline().split()[1])
            rows.append((t, ntri, name, j))
    if not rows:
        raise SystemExit("no meshes found")
    rows.sort()
    t = np.array([r[0] for r in rows])
    n = np.array([r[1] for r in rows])
    for r in rows:
        print(f"{r[2]:12s} t = {r[0]:8.0f} yr  {r[1]:7d} triangles  ({100 * r[1] / budget:5.1f} % of the budget)")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.step(t / 1e3, n / 1e3, where="post", color="#1f6fb4", lw=2, label="mesh size (each mesh until the next remesh)")
    ax.plot(t / 1e3, n / 1e3, "o", color="#1f6fb4", ms=4)
    ax.axhline(budget / 1e3, color="#c0392b", ls="--", lw=1.5, label=f"budget (--max-triangles {budget:,.0f})")
    k = int(np.argmax(n))
    ax.annotate(f"max {n[k] / 1e3:.0f}k ({rows[k][2]})", (t[k] / 1e3, n[k] / 1e3), textcoords="offset points",
                xytext=(-60, 10), fontsize=9)
    ax.set_xlabel("model time (kyr)")
    ax.set_ylabel("triangles (thousands)")
    ax.set_ylim(0, max(budget, n.max()) * 1.1 / 1e3)
    ax.set_title(opts.get("title", f"mesh size, jobs {','.join(jobs)}"))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
