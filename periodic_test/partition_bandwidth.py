#!/usr/bin/env python3
"""Per partition of a periodic strip's footprint partitioning: how hard its local matrix is for a partition-local
ILU. Elmer factorises each rank's own block after reordering it (Cuthill-McKee, OptimizeBandwidth); the fill of
ILU(k) grows with that ordering's bandwidth, and a partition holding both periodic sides is coupled across the seam
(its slave rows tied to its master nodes), which can close it into a ring and multiply its bandwidth. This prints,
for every partition, the footprint bandwidth after reverse Cuthill-McKee without and with the periodic links inside
the partition (x the extruded levels x 4 unknowns for the 3D block), and lists the worst ones and those asked for.

  python3 periodic_test/partition_bandwidth.py CASE/M/partitioning.N --side CASE/strip_side1_M.txt [--parts P,P,..]
      [--top 15]

--parts: partition file numbers (Elmer rank + 1), e.g. where ResidualMap found a stalled solve."""
import argparse
import glob
import os
import re

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, reverse_cuthill_mckee

ap = argparse.ArgumentParser()
ap.add_argument("pdir")
ap.add_argument("--side", required=True, help="side 1 of the jagged strip (x, y m): CASE/strip_side1_<mesh>.txt")
ap.add_argument("--side-tol", type=float, default=0.5)
ap.add_argument("--parts", default="")
ap.add_argument("--top", type=int, default=15)
a = ap.parse_args()

files = sorted(glob.glob(os.path.join(a.pdir, "part.*.nodes")), key=lambda f: int(re.findall(r"part\.(\d+)\.nodes", f)[0]))
Xs, Ys = np.loadtxt(a.side, ndmin=2).T
o = np.argsort(Xs)
Xs, Ys = Xs[o], Ys[o]


def bandwidth(n, rows, cols):
    """the bandwidth of the graph (n nodes, symmetric edges) after reverse Cuthill-McKee"""
    if len(rows) == 0:
        return 0
    m = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    m = m + m.T
    perm = reverse_cuthill_mckee(m, symmetric_mode=True)
    inv = np.empty(n, int)
    inv[perm] = np.arange(n)
    c = m.tocoo()
    return int(np.abs(inv[c.row] - inv[c.col]).max())


out = []
for f in files:
    p = int(re.findall(r"part\.(\d+)\.nodes", f)[0])
    ids, xs, ys = [], [], []
    for line in open(f):
        s = line.split()
        ids.append(int(s[0])); xs.append(float(s[2])); ys.append(float(s[3]))
    ids = np.array(ids); xs = np.array(xs); ys = np.array(ys)
    loc = {g: i for i, g in enumerate(ids.tolist())}
    r, c = [], []
    for line in open(f.replace(".nodes", ".elements")):
        s = line.split()
        ns = [loc[int(g)] for g in s[3:] if int(g) in loc]
        for i in range(len(ns)):
            for j in range(i + 1, len(ns)):
                r.append(ns[i]); c.append(ns[j])
    n = len(ids)
    bw0 = bandwidth(n, np.array(r), np.array(c))
    # the periodic links inside this partition: a side-1 node and the side-2 node at the same x, both here
    yp = ys - np.interp(xs, Xs, Ys)
    out.append(dict(p=p, n=n, r=r, c=c, xs=xs, ys=ys, yp=yp, bw0=bw0))
W = max(float(d["yp"].max()) for d in out)
rows = []
for d in out:
    on1 = np.nonzero(np.abs(d["yp"]) < a.side_tol)[0]
    on2 = np.nonzero(np.abs(d["yp"] - W) < a.side_tol)[0]
    k2 = {round(float(d["xs"][i]), 3): i for i in on2}
    pr = [(i, k2[round(float(d["xs"][i]), 3)]) for i in on1 if round(float(d["xs"][i]), 3) in k2]
    r = list(d["r"]) + [i for i, _ in pr]
    c = list(d["c"]) + [j for _, j in pr]
    bw1 = bandwidth(d["n"], np.array(r), np.array(c)) if pr else d["bw0"]
    m = coo_matrix((np.ones(len(d["r"])), (d["r"], d["c"])), shape=(d["n"], d["n"]))
    npieces = connected_components(m, directed=False)[0] if len(d["r"]) else d["n"]
    rows.append(dict(p=d["p"], n=d["n"], bw0=d["bw0"], bw1=bw1, links=len(pr), pieces=npieces,
                     x0=d["xs"].min() / 1e3, x1=d["xs"].max() / 1e3, yspan=(d["yp"].max() - d["yp"].min()) / 1e3))
bw1s = np.array([q["bw1"] for q in rows])
ns = np.array([q["n"] for q in rows])
print(f"{len(rows)} partitions, width {W / 1e3:.3f} km; footprint nodes per partition {ns.min()}..{ns.max()} "
      f"(median {np.median(ns):.0f}); RCM bandwidth with the periodic links: median {np.median(bw1s):.0f}, "
      f"max {bw1s.max()}; partitions with periodic links {sum(q['links'] > 0 for q in rows)}")
hdr = (f"{'part':>5} {'rank':>5} {'nodes':>6} {'bw':>5} {'bw+per':>6} {'x bw+per/median':>15} {'links':>5} "
       f"{'pieces':>6} {'x km':>15} {'y span km':>9}")


def line(q):
    return (f"{q['p']:5d} {q['p'] - 1:5d} {q['n']:6d} {q['bw0']:5d} {q['bw1']:6d} {q['bw1'] / max(np.median(bw1s), 1):15.1f} "
            f"{q['links']:5d} {q['pieces']:6d} {q['x0']:7.1f}-{q['x1']:<7.1f} {q['yspan']:9.2f}")


print(f"the {a.top} largest bandwidths (with the periodic links):")
print(hdr)
for q in sorted(rows, key=lambda q: -q["bw1"])[:a.top]:
    print(line(q))
want = [int(v) for v in a.parts.split(",") if v.strip()]
if want:
    print("asked for:")
    print(hdr)
    for q in rows:
        if q["p"] in want:
            rk = 1 + sum(z["bw1"] > q["bw1"] for z in rows)
            print(line(q) + f"   (bandwidth rank {rk} of {len(rows)})")
