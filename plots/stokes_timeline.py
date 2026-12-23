#!/usr/bin/env python3
"""Per Stokes solve of one run, from its elmer.log: GCR iterations, the active/passive switch and grounded/floating
changes (FSSSALinsolve), ILU rebuild rank count, and ResidualMap's worst rank (its share of |r|^2, where its largest
|r| is), to line up what happens when the iteration level changes.

    python3 plots/stokes_timeline.py RUNDIR [--from N] [--to M] [--log-window N]
--log-window N: also print the log lines of solves N-1 .. N without the GCR iterations, solver chatter and warnings
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from switch_analysis import log_switches, opts  # noqa: E402

NOISE = ("WARNING", "FreeSurfaceSolver", "gcr:", "GCR", "BiCGStab", "HeatSolver:", "ComputeChange", "SolverActivate",
         "IncompressibleNSSolver: ---", "FixPeriodicLoads", "SolveSystem")


def main(argv):
    o, pos = opts(argv)
    rd = pos[0]
    L = os.path.join(rd, "elmer.log")
    sw, its = log_switches(L)
    swd = {s: t for s, t in sw}
    a, b = int(o.get("from", 1)), int(o.get("to", 10 ** 9))
    win = int(o["log-window"]) if "log-window" in o else None
    n = 0
    rows = {}
    lines = []
    for line in open(L, errors="replace"):
        if "FSSSALinsolve: solve" in line and "passive elements" in line:
            n += 1
            m = re.search(r"changed active/passive since the previous solve (\d+), grounded/floating (\d+); "
                          r"ILU factors rebuilt on ranks: (\d+)", line)
            rows[n] = dict(chg=m.group(1), gm=m.group(2), reb=m.group(3)) if m else {}
        elif n in rows and "flow solution" in line and "share" in line and "rank " in line and "centre" in line:
            m = re.search(r"rank (\d+) share\s+([0-9.]+) %, centre \(km\)\s+([-0-9.]+)\s+([-0-9.]+), largest \|r\| at "
                          r"\(km, km, m\)\s+([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)", line)
            if m and "rank" not in rows[n]:
                rows[n].update(rank=m.group(1), share=m.group(2), at=f"{m.group(5)} {m.group(6)} {m.group(7)}")
        elif n in rows and "scaled (as the solver sees it)" in line and "flow solution" in line:
            m = re.search(r"\|r\|/\|b\|\s+([0-9.E+-]+), largest rank share\s+([0-9.]+)", line)
            if m and "rel" not in rows[n]:
                rows[n].update(rel=m.group(1), sshare=m.group(2))
        if win is not None and win - 1 <= n <= win and line.strip() and not any(z in line for z in NOISE) \
                and not re.match(r"^\s*\d+\s+[0-9.E+-]+\s*$", line):
            lines.append(line.rstrip()[:230])
    print(" solve  its  switch  chg  grd/flt  rebuilt   |r|/|b| scaled  worst rank: share %  scaled %  largest |r| at (km km m)")
    for k in sorted(rows):
        if not a <= k <= b:
            continue
        r = rows[k]
        print(f"{k:6d} {its.get(k, -1):4d}  {'SW' if k in swd else '  ':6s} {r.get('chg', ''):>5s} {r.get('gm', ''):>6s} "
              f"{r.get('reb', ''):>6s}   {r.get('rel', ''):>10s}   {r.get('rank', ''):>5s} {r.get('share', ''):>6s} "
              f"{r.get('sshare', ''):>8s}   {r.get('at', '')}")
    if win is not None:
        print(f"\n--- the log of solves {win - 1} .. {win} ({len(lines)} lines, noise removed) ---")
        print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
