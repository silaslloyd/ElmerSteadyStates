#!/usr/bin/env python3
"""Is the Stokes iteration jump after a full-Stokes switch stale ILU factors? From the logs alone, over every run:
at each switch of the FS region and at each scheduled ILU recompute (solve = multiple of the Linear System
Precondition Recompute interval, read from the run's sif), the mean GCR iterations of the 6 solves before and the 6
from it on, and their ratio. Stale factors predict: switches raise the level (some), recomputes lower it after a
raising switch, and nothing else moves it.

    python3 plots/recompute_check.py WORKDIR [--jobs 32856,32857,32864]
"""
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from switch_analysis import log_switches  # noqa: E402


def recompute_of(rd):
    for f in glob.glob(os.path.join(rd, "*.sif")):
        txt = open(f, errors="replace").read()
        m = re.search(r'Procedure = [^\n]*"IncompressibleNSSolver".*?\nEnd', txt, re.S)
        sec = m.group(0) if m else txt
        m2 = re.search(r"Linear System Precondition Recompute\s*=\s*(?:Integer\s*)?(\d+)", sec)
        if m2:
            return int(m2.group(1))
    return None


def win(its, s, before):
    q = [its[k] for k in sorted(its) if (s - 6 <= k < s if before else s <= k < s + 6)]
    return float(np.mean(q)) if len(q) == 6 else None


def main(argv):
    wd = argv[0]
    jobs = None
    if "--jobs" in argv:
        jobs = argv[argv.index("--jobs") + 1].split(",")
    runs = sorted(glob.glob(os.path.join(wd, "runs", "*_job*")))
    if jobs:
        runs = [r for r in runs if any(f"_job{j}_" in os.path.basename(r) for j in jobs)]
    events = []
    for rd in runs:
        log = os.path.join(rd, "elmer.log")
        if not os.path.exists(log):
            continue
        nrec = recompute_of(rd)
        sw, its = log_switches(log)
        if not its:
            continue
        name = os.path.basename(rd)
        line = [f"{name}: {len(its)} solves, recompute every {nrec}"]
        pts = [(s, "switch") for s, _ in sw]
        if nrec:
            pts += [(k + 1, "recompute") for k in range(nrec, max(its) + 1, nrec)]
        for s, kind in sorted(pts):
            a, b = win(its, s, True), win(its, s, False)
            if a is None or b is None:
                continue
            events.append((kind, a, b, name, s))
            line.append(f"   {kind:9s} at solve {s:4d}: {a:6.0f} -> {b:6.0f}  (x{b / a:4.2f})")
        print("\n".join(line), flush=True)
    for kind in ("switch", "recompute"):
        r = np.array([b / a for k, a, b, *_ in events if k == kind])
        if len(r):
            print(f"\n{kind}: {len(r)} events; ratio after/before: up > 1.3: {np.sum(r > 1.3)}, down < 0.77: "
                  f"{np.sum(r < 0.77)}, within: {np.sum((r >= 0.77) & (r <= 1.3))}; median {np.median(r):.2f}")
    # recomputes split by whether a switch since the previous recompute raised the level
    up, other = [], []
    for kind, a, b, name, s in events:
        if kind != "recompute":
            continue
        raised = [b2 / a2 for k2, a2, b2, n2, s2 in events if k2 == "switch" and n2 == name and s - 200 < s2 < s]
        (up if raised and max(raised) > 1.3 else other).append(b / a)
    if up or other:
        print(f"recomputes after a raising switch: {len(up)}, ratios {' '.join(f'{x:.2f}' for x in up)}")
        print(f"recomputes otherwise: {len(other)}, ratios {' '.join(f'{x:.2f}' for x in other)}")


if __name__ == "__main__":
    main(sys.argv[1:])
