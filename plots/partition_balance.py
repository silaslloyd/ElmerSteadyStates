#!/usr/bin/env python3
"""Load balance of a periodic strip's partitioning: each partition's share of the Stokes matrix, estimated from the 2D
footprint (the 3D mesh is its extrusion, so a partition's rows and entries are its footprint's times the layers).

    python3 plots/partition_balance.py CASE MESH NPROCS [--log ELMER.LOG] [--part PARTFILE] [--top N] [--width W] [--seam-factor F]

CASE/MESH: the Elmer 2D mesh (mesh.nodes, mesh.elements) with CASE/MESH/partitioning.NPROCS (part.K.elements, K =
rank + 1), or --part: an element partitioning, one partition 1..N per line in mesh.elements' order (ElmerGrid
-partfile's format), e.g. a weighted test partition. The periodic pairs from CASE/strip_side1_MESH.txt (side 1's
vertices; side 2 = side 1 + width in y; --width, else found from the nodes).

A partition's local matrix has a row for every node of its elements, and each row's entries are the node's
neighbours within those elements. On the periodic seam Elmer also couples each slave node's row and its master's
row with each other's neighbours, so seam rows are about twice as long. Two models of a partition's entries:
  plain   the footprint's own neighbours only (no seam coupling)
  seam    master and slave rows both carry the merged (both-side) neighbours
With --log (an elmer.log of a run on this partitioning, with DIAGNOSTICS: 'MatrixStats: solve 1 rank R local: rows
.. nnz ..'), each model is compared with the measured entries per rank (correlation; the ratio measured / model should
be constant across ranks if the model is right). Then: the heaviest partitions, their seam share and y extent, and
max / mean of the work (the slowest rank sets the time of every Krylov iteration). The work counts the seam
coupling (seam minus plain) times F: --seam-factor, else (with --log) fitted to the measured entries, else 1."""
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def read_mesh(meshdir):
    nodes = np.loadtxt(os.path.join(meshdir, "mesh.nodes"), ndmin=2)
    ids = nodes[:, 0].astype(np.int64)
    n = int(ids.max())
    x = np.zeros(n + 1)
    y = np.zeros(n + 1)
    x[ids], y[ids] = nodes[:, 2], nodes[:, 3]
    eid, tri = [], []
    for line in open(os.path.join(meshdir, "mesh.elements")):
        f = line.split()
        if f[2] == "303":
            eid.append(int(f[0]))
            tri.append([int(f[3]), int(f[4]), int(f[5])])
    return x, y, np.array(eid), np.array(tri, np.int64)


def seam_pairs(case, mesh, x, y, width=None):
    """master[node]: the node itself, or for a side-2 node its side-1 partner; side[node]: 0, 1 or 2"""
    sf = os.path.join(case, f"strip_side1_{mesh}.txt")
    Xs, Ys = np.loadtxt(sf, ndmin=2).T
    W = None
    n = len(x)
    master = np.arange(n)
    side = np.zeros(n, np.int8)
    # side vertices: exact (x within 1 cm, y within 1e-6 m); side 2 at y + W
    order = np.argsort(Xs)
    Xo, Yo = Xs[order], Ys[order]
    k = np.clip(np.searchsorted(Xo, x[1:]), 1, len(Xo) - 1)
    k = np.where(np.abs(Xo[k - 1] - x[1:]) < np.abs(Xo[k] - x[1:]), k - 1, k)
    near = np.abs(Xo[k] - x[1:]) < 0.01
    on1 = near & (np.abs(y[1:] - Yo[k]) < 1e-6)
    d = y[1:] - Yo[k]
    cand = near & ~on1 & (d > 0)
    if width:
        W = float(width)
    elif cand.any():         # the width: the commonest largest offset at a side vertex's x (side 2 is the image)
        best = {}
        for kk, dd in zip(k[cand], d[cand]):
            if dd > best.get(kk, -1.0):
                best[kk] = dd
        vals, cnt = np.unique(np.round(list(best.values()), 3), return_counts=True)
        W = float(vals[np.argmax(cnt)])
    on2 = near & (np.abs(d - W) < 1e-3) if W else np.zeros_like(on1)
    side[1:][on1], side[1:][on2] = 1, 2
    key = {(round(a, 2), round(b, 2)): i for i, a, b in zip(np.nonzero(side == 1)[0], x[side == 1], y[side == 1])}
    miss = 0
    for i in np.nonzero(side == 2)[0]:
        j = key.get((round(x[i], 2), round(y[i] - W, 2)))
        if j is None:
            miss += 1
        else:
            master[i] = j
    return master, side, W, miss


def partitions(case, mesh, n, eid, part_file):
    """partition (1..n) of each triangle, in eid's order"""
    if part_file:
        p = np.loadtxt(part_file, dtype=np.int64)
        if len(p) == len(eid):
            return p
        # a partfile over all elements of mesh.elements (boundary elements too): keep the triangles'
        allid = [int(l.split()[0]) for l in open(os.path.join(case, mesh, "mesh.elements"))]
        pos = {e: i for i, e in enumerate(allid)}
        return p[[pos[e] for e in eid]]
    pos = {e: i for i, e in enumerate(eid)}
    out = np.zeros(len(eid), np.int64)
    d = os.path.join(case, mesh, f"partitioning.{n}")
    for k in range(1, n + 1):
        for line in open(os.path.join(d, f"part.{k}.elements")):
            e = int(line.split()[0])
            if e in pos:
                out[pos[e]] = k
    if (out == 0).any():
        raise SystemExit(f"{(out == 0).sum()} triangles in no partition file")
    return out


def local_entries(tri, master, seam):
    """(rows, entries) of a set of triangles' local matrix (footprint): rows = its nodes; entries = sum over rows of
    the distinct neighbours (incl. itself) within these triangles; seam: rows of a pair joined (both carry both)"""
    a = np.repeat(tri, 3, axis=1).ravel()
    b = np.tile(tri, (1, 3)).ravel()
    nodes = np.unique(tri)
    if not seam:
        pairs = np.unique(a * 10_000_000 + b)
        return len(nodes), len(pairs)
    ma, mb = master[a], master[b]
    pairs = np.unique(ma * 10_000_000 + mb)            # merged stencil of each merged node
    deg = np.bincount(pairs // 10_000_000)
    # every local raw node's row carries its merged node's stencil
    return len(nodes), int(deg[master[nodes]].sum())


def measured(log, n):
    rows = np.full(n, np.nan)
    nnz = np.full(n, np.nan)
    pat = re.compile(r"MatrixStats: solve 1 rank (\d+) local: rows (\d+) nnz (\d+)")
    for line in open(log, errors="replace"):
        m = pat.search(line)
        if m:
            r = int(m.group(1))
            rows[r], nnz[r] = int(m.group(2)), int(m.group(3))
    return rows, nnz


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in argv if a.startswith("--"))
    # --log FILE / --part FILE given as separate words
    for k in ("log", "part", "top", "width", "seam-factor"):
        if k in opts and opts[k] == "1" and f"--{k}" in argv:
            i = argv.index(f"--{k}")
            opts[k] = argv[i + 1]
            args.remove(argv[i + 1])
    if len(args) != 3:
        raise SystemExit(__doc__)
    case, mesh, n = args[0], args[1], int(args[2])
    top = int(opts.get("top", 10))
    x, y, eid, tri = read_mesh(os.path.join(case, mesh))
    master, side, W, miss = seam_pairs(case, mesh, x, y, opts.get("width"))
    print(f"{mesh}: {len(tri)} triangles, {len(x) - 1} nodes; side 1 {np.sum(side == 1)}, side 2 {np.sum(side == 2)} "
          f"nodes (width {W} m, {miss} side-2 nodes without a partner)")
    part = partitions(case, mesh, n, eid, opts.get("part"))
    res = np.zeros((n, 5))
    for k in range(1, n + 1):
        t = tri[part == k]
        if len(t) == 0:
            continue
        r, e0 = local_entries(t, master, False)
        _, e1 = local_entries(t, master, True)
        nd = np.unique(t)
        res[k - 1] = [len(t), r, e0, e1, np.mean(side[nd] > 0)]
    tri_, rows_, e_plain, e_seam, seamfrac = res.T
    F = float(opts.get("seam-factor", 1.0))
    if "log" in opts:
        mr, mn = measured(opts["log"], n)
        ok = np.isfinite(mn)
        print(f"measured ranks: {ok.sum()}")

        def rank_corr(a_, b_):
            ra, rb = np.argsort(np.argsort(a_)), np.argsort(np.argsort(b_))
            return np.corrcoef(ra, rb)[0, 1]
        for name, e in (("plain", e_plain), ("seam", e_seam)):
            ratio = mn[ok] / e[ok]
            print(f"  model {name:5s}: correlation with measured entries {np.corrcoef(mn[ok], e[ok])[0, 1]:.3f} (rank "
                  f"order {rank_corr(mn[ok], e[ok]):.3f}); measured/model median {np.median(ratio):.1f}, 1-99 % "
                  f"{np.percentile(ratio, 1):.1f} .. {np.percentile(ratio, 99):.1f}")
        # measured = a plain + b (seam - plain): the seam coupling's real weight F = b / a
        A = np.c_[e_plain[ok], (e_seam - e_plain)[ok]]
        (a_, b_), *_ = np.linalg.lstsq(A, mn[ok], rcond=None)
        fit = A @ [a_, b_]
        r2 = 1 - np.sum((mn[ok] - fit) ** 2) / np.sum((mn[ok] - mn[ok].mean()) ** 2)
        F = b_ / a_ if "seam-factor" not in opts else F
        print(f"  fit measured = {a_:.1f} x plain + {b_:.1f} x seam coupling: seam factor {b_ / a_:.2f}, R^2 {r2:.3f}"
              f"{'' if 'seam-factor' not in opts else f' (using --seam-factor {F:g})'}")
        res_ = (mn[ok] - fit) / fit
        ids = np.nonzero(ok)[0]
        o2 = np.argsort(-np.abs(res_))[:8]
        print("  worst fitted ranks: rank  measured  fitted  rel.err  seam share  footprint rows  measured rows")
        for i in o2:
            r = ids[i]
            print(f"    {r:5d} {mn[r]:9.0f} {fit[i]:9.0f} {res_[i]:+7.2f} {seamfrac[r]:6.2f} {rows_[r]:6.0f} {mr[r]:8.0f}")
        mw = mn[ok]
        print(f"  measured entries: mean {mw.mean():.0f}, max {mw.max():.0f}, max/mean {mw.max() / mw.mean():.2f}")
    work = e_plain + F * (e_seam - e_plain)
    o = np.argsort(-work)
    print(f"\nwork (seam factor {F:.2f}, footprint entries): mean {work.mean():.0f}, max {work.max():.0f} (rank {o[0]}), "
          f"max/mean {work.max() / work.mean():.2f}; triangles per partition: mean {tri_.mean():.0f}, max "
          f"{tri_.max():.0f}; partitions holding seam nodes: {np.sum(seamfrac > 0)}")
    print(f"heaviest {top}: rank  work  work/mean  triangles  rows  seam-node share  x range (km)  y range (km)")
    for r in o[:top]:
        t = tri[part == r + 1]
        nd = np.unique(t)
        print(f"  {r:5d} {work[r]:8.0f} {work[r] / work.mean():6.2f} {tri_[r]:7.0f} {rows_[r]:6.0f} {seamfrac[r]:6.2f}"
              f"   {x[nd].min() / 1e3:7.2f}-{x[nd].max() / 1e3:7.2f}   {y[nd].min() / 1e3:6.2f}-{y[nd].max() / 1e3:6.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
