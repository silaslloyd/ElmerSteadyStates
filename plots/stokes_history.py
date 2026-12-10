#!/usr/bin/env python3
"""How the Stokes solve behaved in each Elmer run of a job (one run per mesh: a remesh starts a new run), from the
run directories' elmer.log and run.sif.

    python3 plots/stokes_history.py WORK JOB[,JOB2..] [--every N]

Per run: the mesh, its footprint size (triangles; nodes per partition), the linear solver settings of the Stokes
section (preconditioner, recompute, tolerance), then every N steps (default 10): the Stokes time per step, the GCR
iterations of the step's solves (from the residual printout: each rounded down to the print interval), the
passive (SSA) elements, the ranks that rebuilt their ILU factors and the bed nodes that changed grounded/floating per
solve (FSSSALinsolve: the contact test flipping nodes).
"""
import glob
import os
import re
import sys

import numpy as np


def sif_settings(sif):
    out = {}
    if not os.path.exists(sif):
        return out
    txt = open(sif).read()
    m = re.search(r'Mesh DB\s+"[^"]*"\s+"([^"]+)"', txt)
    if m:
        out["mesh"] = m.group(1)
    # the Stokes section: the solver with the flow solution
    for blk in re.split(r"\n(?=Solver \d+)", txt):
        if re.search(r"IncompressibleNS|Flow Solution", blk) and "Linear System" in blk:
            for k in ("Linear System Preconditioning", "Linear System Precondition Recompute",
                      "Linear System Convergence Tolerance", "Linear System Max Iterations",
                      "FS SSA Rebuild Preconditioning"):
                m = re.search(re.escape(k) + r"[ \t]*=[ \t]*(?:(?:Integer|Real|String|Logical|File)[ \t]+)?([^\s!]+)", blk)
                if m:
                    out[k.replace("Linear System ", "")] = m.group(1)
            break
    return out


def mesh_size(case, mesh):
    d = os.path.join(case, mesh)
    nt = npart = None
    try:
        hdr = open(os.path.join(d, "mesh.header")).read().split()
        nt = int(hdr[1])
    except (OSError, IndexError, ValueError):
        pass
    parts = glob.glob(os.path.join(d, "partitioning.*"))
    if parts:
        p = parts[0]
        n = len(glob.glob(os.path.join(p, "part.*.nodes")))
        sizes = []
        for f in glob.glob(os.path.join(p, "part.*.nodes"))[:2000]:
            with open(f) as fh:
                sizes.append(sum(1 for _ in fh))
        if sizes:
            npart = (n, int(np.median(sizes)), max(sizes))
    return nt, npart


def steps(log):
    """per step: (step, stokes seconds, [GCR iterations per solve], passive elements, ranks rebuilt, solves at the limit)"""
    rows = []
    cur = None
    prev = 0
    its = []
    with open(log, errors="replace") as fh:
        for line in fh:
            if "MAIN: Time:" in line:
                if cur is not None:
                    rows.append(cur)
                m = re.search(r"Time:\s*(\d+)/", line)
                cur = dict(step=int(m.group(1)) if m else -1, t=np.nan, its=[], pas=np.nan, reb=np.nan, cap=0, gf=[], dzs=np.nan)
                prev = 0
                continue
            if cur is None:
                continue
            if "gcr:" in line:
                f = line.split()
                try:
                    k = int(f[1])
                except (IndexError, ValueError):
                    continue
                if k < prev:
                    cur["its"].append(prev)
                prev = k
            elif re.search(r"Solver time.*stokes-vec", line):
                cur["its"].append(prev)
                prev = 0
                try:
                    cur["t"] = float(line.split()[-2])
                except ValueError:
                    pass
            elif "FSSSALinsolve: solve" in line:
                m = re.search(r"passive elements (\d+).*rebuilt on ranks: (\d+)", line)
                if m:
                    cur["pas"], cur["reb"] = int(m.group(1)), int(m.group(2))
                m = None
            elif "step check t" in line and "max |dZs|" in line:
                m = re.search(r"max \|dZs\|\s+([0-9.Ee+-]+)", line)
                if m:
                    cur["dzs"] = float(m.group(1))
                m = None
            if cur is not None and "FSSSALinsolve: solve" in line:
                m = re.search(r"grounded/floating (\d+)", line)
                if m:
                    cur["gf"].append(int(m.group(1)))
    if cur is not None:
        rows.append(cur)
    return rows


def main():
    a = sys.argv[1:]
    every = 10
    if "--every" in a:
        i = a.index("--every")
        every = int(a[i + 1])
        del a[i:i + 2]
    if len(a) != 2:
        raise SystemExit(__doc__)
    work, jobs = a[0], a[1].split(",")
    case = os.path.join(work, "case")
    dirs = []
    for j in jobs:
        dirs += sorted(glob.glob(os.path.join(work, "runs", f"*_job{j}_*")))
    for d in dirs:
        s = sif_settings(os.path.join(d, "run.sif"))
        mesh = s.get("mesh", "?")
        nt, npart = mesh_size(case, mesh)
        rows = steps(os.path.join(d, "elmer.log"))
        print(f"\n== {os.path.basename(d)}: mesh {mesh}"
              + (f", {nt} footprint/3D elements" if nt else "")
              + (f", {npart[0]} partitions, nodes per partition median {npart[1]}, max {npart[2]}" if npart else ""))
        print("   Stokes: " + ", ".join(f"{k} {v}" for k, v in s.items() if k != "mesh"))
        if not rows:
            print("   (no steps)")
            continue
        print(f"   {'steps':>11} {'Stokes s/step':>13} {'GCR per solve (mean, max)':>26} {'passive el.':>12} {'rebuilt ranks':>13}"
              f" {'GL flips/solve':>14} {'max|dZs| m/step':>15}")
        for i0 in range(0, len(rows), every):
            ch = rows[i0:i0 + every]
            t = [r["t"] for r in ch if np.isfinite(r["t"])]
            its = [k for r in ch for k in r["its"]]
            pas = [r["pas"] for r in ch if np.isfinite(r["pas"])]
            reb = [r["reb"] for r in ch if np.isfinite(r["reb"])]
            gf = [k for r in ch for k in r["gf"]]
            dz = [r["dzs"] for r in ch if np.isfinite(r["dzs"])]
            print(f"   {ch[0]['step']:5d}-{ch[-1]['step']:<5d} {np.mean(t) if t else np.nan:13.1f} "
                  f"{(f'{np.mean(its):.0f}, {max(its)}' if its else '-'):>26} "
                  f"{(f'{np.mean(pas):.0f}' if pas else '-'):>12} {(f'{np.mean(reb):.0f}' if reb else '-'):>13}"
                  f" {(f'{np.mean(gf):.0f}' if gf else '-'):>14} {(f'{np.mean(dz):.3f}' if dz else '-'):>15}")


if __name__ == "__main__":
    main()
