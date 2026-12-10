#!/usr/bin/env python3
"""Footprint meshes side by side: the triangles' quality and the partitions' shape, the things that make a block
(per-rank) ILU preconditioner converge slowly on one mesh and not on another.

    python3 plots/mesh_quality.py MESHDIR [MESHDIR2 ..] [--ranks N]

Per mesh: triangles; the smallest angle (min, 0.1 / 1 percentiles, counts below 10 and 20 degrees); the size jump
between neighbouring triangles (mean edge length ratio: max, 99.9 percentile, count above 2); then for the partitioning
with N parts (default: the only one, or the largest): nodes per part (min, median, max), the parts in more than one
piece (triangles connected through edges), and how ragged the parts are: the interface (edges between two parts) per
part against a compact part of the same area (ratio median, max; 1: a hexagon-like blob).
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ess.remesh import read_footprint  # noqa: E402


def part_of_triangles(meshdir, ntri, ranks):
    """the partition of every footprint triangle (from partitioning.N/part.K.elements, element ids)"""
    ps = sorted(glob.glob(os.path.join(meshdir, "partitioning.*")), key=lambda p: int(p.rsplit(".", 1)[1]))
    if ranks:
        ps = [p for p in ps if p.endswith(f".{ranks}")]
    if not ps:
        return None, None
    p = ps[-1]
    n = int(p.rsplit(".", 1)[1])
    part = -np.ones(ntri + 1, np.int64)
    for k in range(1, n + 1):
        f = os.path.join(p, f"part.{k}.elements")
        if not os.path.exists(f):
            continue
        ids = np.loadtxt(f, usecols=0, dtype=np.int64, ndmin=1)
        ids = ids[ids <= ntri]
        part[ids] = k - 1
    return part[1:], n


def main():
    args = sys.argv[1:]
    ranks = None
    if "--ranks" in args:
        k = args.index("--ranks")
        ranks = int(args[k + 1])
        del args[k:k + 2]
    if not args:
        raise SystemExit(__doc__)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    for md in args:
        _, x, y, tri = read_footprint(md)
        T = np.asarray(tri)
        P = np.stack([np.c_[x[T[:, c]], y[T[:, c]]] for c in range(3)], 1)       # (n, 3, 2)
        e = [P[:, (c + 1) % 3] - P[:, c] for c in range(3)]
        L = np.stack([np.hypot(*v.T) for v in e], 1)
        ang = []
        for c in range(3):
            a, b = -e[(c - 1) % 3], e[c]
            ang.append(np.degrees(np.arccos(np.clip(np.sum(a * b, 1) / (np.hypot(*a.T) * np.hypot(*b.T)), -1, 1))))
        amin = np.min(np.stack(ang, 1), 1)
        h = L.mean(1)
        # neighbours through edges
        E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
        tid = np.tile(np.arange(len(T)), 3)
        key = E[:, 0].astype(np.int64) * (len(x) + 1) + E[:, 1]
        o = np.argsort(key, kind="stable")
        ks, ts = key[o], tid[o]
        same = ks[1:] == ks[:-1]
        A, B = ts[:-1][same], ts[1:][same]
        r = np.maximum(h[A] / h[B], h[B] / h[A])
        print(f"== {md}: {len(T)} triangles, {len(x)} nodes")
        print(f"   smallest angle: min {amin.min():.2f} deg, 0.1% {np.percentile(amin, 0.1):.1f}, 1% "
              f"{np.percentile(amin, 1):.1f}; below 10 deg {int(np.sum(amin < 10))}, below 20 deg {int(np.sum(amin < 20))}")
        print(f"   size jump to a neighbour: max {r.max():.2f}, 99.9% {np.percentile(r, 99.9):.2f}, above 2: "
              f"{int(np.sum(r > 2))}, above 1.5: {int(np.sum(r > 1.5))}")
        part, n = part_of_triangles(md, len(T), ranks)
        if part is None:
            print("   no partitioning found")
            continue
        if (part < 0).any():
            print(f"   {int(np.sum(part < 0))} triangles not in any part (element ids beyond the footprint's?)")
        nodes_per = [len(np.unique(T[part == k])) for k in range(n)]
        inner = part[A] == part[B]
        g = coo_matrix((np.ones(int(inner.sum())), (A[inner], B[inner])), shape=(len(T), len(T)))
        nc, lab = connected_components(g, directed=False)
        pl = np.unique(np.c_[part[part >= 0], lab[part >= 0]], axis=0)
        pieces = np.bincount(pl[:, 0], minlength=n)
        # interface length per part against a compact part of the same area (perimeter of a circle)
        area = 0.5 * np.abs(e[0][:, 0] * e[2][:, 1] - e[0][:, 1] * e[2][:, 0])
        Ap = np.bincount(part[part >= 0], area[part >= 0], minlength=n)
        el = np.hypot(*(np.c_[x[E[o][:-1][same][:, 0]], y[E[o][:-1][same][:, 0]]]
                        - np.c_[x[E[o][:-1][same][:, 1]], y[E[o][:-1][same][:, 1]]]).T)
        cut = ~inner
        Ip = np.bincount(part[A[cut]], el[cut], minlength=n) + np.bincount(part[B[cut]], el[cut], minlength=n)
        rag = Ip / (2 * np.sqrt(np.pi * np.maximum(Ap, 1)))
        print(f"   partitioning {n}: nodes per part min {min(nodes_per)}, median {int(np.median(nodes_per))}, "
              f"max {max(nodes_per)}; parts in more than one piece: {int(np.sum(pieces > 1))} (most pieces "
              f"{pieces.max()}); interface / compact perimeter: median {np.median(rag):.2f}, 95% "
              f"{np.percentile(rag, 95):.2f}, max {rag.max():.2f}")


if __name__ == "__main__":
    main()
