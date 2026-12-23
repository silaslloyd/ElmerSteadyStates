#!/usr/bin/env python3
"""Shared rows whose parts disagree in kind, in a set of rank dumps (switch<K>_rank*_*.bin, global row numbers):
each rank's local part of a row is 'zero' (no nonzero), 'lone' (only its diagonal: a passive node there) or
'assembled' (couplings). A global row with a lone part on one rank and an assembled part on another is neither a
passive row (x fixed) nor a proper momentum/continuity row: its sum has the couplings plus an extra diagonal.
Printed: per kind combination the number of rows (only rows present in at least two dumped ranks), and the mixed
lone+assembled rows: where (x, y, z), which unknowns, which ranks, the lone part's diagonal against the assembled
part's.

    python3 plots/shared_row_kinds.py RUNDIR K [K2 ..]
"""
import glob
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from global_system import read  # noqa: E402


def kinds(path):
    d = read(path)
    n = d["n"]
    r = np.repeat(np.arange(n), np.diff(d["rows"]))
    c = d["cols"]
    nz = d["vals"] != 0
    diag = np.zeros(n)
    on = nz & (r == c)
    diag[r[on]] = d["vals"][on]
    off = np.bincount(r[nz & (r != c)], minlength=n)
    has = np.bincount(r[nz], minlength=n)
    k = np.where(has == 0, 0, np.where(off == 0, 1, 2))          # 0 zero, 1 lone, 2 assembled
    return d, k, diag


def main(a):
    rd = a[0].rstrip("/")
    for K in a[1:]:
        files = sorted(glob.glob(os.path.join(rd, f"switch{K}_rank*.bin")))
        parts = defaultdict(list)           # global row -> [(rank, kind, diag, x, y, z)]
        for f in files:
            d, k, dg = kinds(f)
            for i in np.nonzero(d["sh"])[0]:
                parts[int(d["g"][i])].append((d["rank"], int(k[i]), dg[i], d["X"][i], d["Y"][i], d["Z"][i]))
        multi = {g: p for g, p in parts.items() if len(p) >= 2}
        combo = defaultdict(int)
        mixed = []
        for g, p in multi.items():
            ks = tuple(sorted({q[1] for q in p}))
            combo[ks] += 1
            if 1 in ks and 2 in ks:
                mixed.append((g, p))
        name = {0: "zero", 1: "lone", 2: "assembled"}
        print(f"\n== switch{K}: {len(files)} ranks dumped; {len(multi)} shared rows present in >= 2 dumped ranks")
        for ks, c in sorted(combo.items()):
            print(f"   {'+'.join(name[q] for q in ks):22s} {c:8d}")
        print(f"   mixed lone + assembled: {len(mixed)} rows")
        if mixed:
            X = np.array([p[0][3] for _, p in mixed]) / 1e3
            Y = np.array([p[0][4] for _, p in mixed]) / 1e3
            unk = np.array([g % 4 + 1 for g, _ in mixed])
            rk = sorted({q[0] for _, p in mixed for q in p})
            print(f"   at x {X.min():.2f} .. {X.max():.2f} km, y {Y.min():.2f} .. {Y.max():.2f} km; unknowns "
                  f"{dict(zip(*np.unique(unk, return_counts=True)))}; ranks {rk[:20]}{' ..' if len(rk) > 20 else ''}")
            for g, p in mixed[:12]:
                s = "; ".join(f"rank {q[0]} {name[q[1]]} a_ii {q[2]:.3e}" for q in p)
                print(f"     row {g} (unknown {g % 4 + 1}) at {p[0][3] / 1e3:.2f} {p[0][4] / 1e3:.2f} {p[0][5]:.1f}: {s}")


if __name__ == "__main__":
    main(sys.argv[1:])
