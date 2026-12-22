#!/usr/bin/env python3
"""Why does one mesh solve in 50 GCR iterations and the next in 150? Every Elmer run of the jobs listed (one per mesh)
against the properties of its mesh, partitioning and matrix, and the rank correlation of each with the run's Stokes
iteration level. From the run logs and the case dir only (no run needed).

    python3 plots/mesh_lottery.py WORK JOB1,JOB2,.. [--steps 3:10]

Level: the median GCR iterations of the step's FIRST Stokes solve over the run's steps --steps (default 3..10: after
the first factorisation and diagnostics, before the grounding line drifts far from the fine band). Also the second
solve's median (its2) and the grounded/floating changes at the first solve (gflip, FSSSALinsolve).

Per mesh (case/<mesh>): footprint nodes, triangles; the triangles' smallest angles (1st percentile, and how many
below 10 and 20 degrees); the largest edge ratio. Per run log ('Diagnostics:' lines, DIAGNOSTICS=K: every rank,
first K solves; the worst over ranks and solves): negative diagonals (sum), weakest diagonal dominance, ILU sign flips
(sum), smallest pivot/diagonal, thinnest layer (m), flattest element h/dz; 'MatrixStats:' entries max/mean; the ranks
printing a CRS_IncompleteLUSelect line (patch 05: a breakdown in Elmer's order) at the first solves.
Spearman's rank correlation of the level with each, over the runs that have it: |rho| near 1 = that property
orders the meshes as their iteration counts do."""
import glob
import os
import re
import sys

import numpy as np

FLT = r"([-+]?\d*\.?\d+(?:[eE]?[-+]\d+)?)"


def num(s):
    s = s.strip()
    m = re.match(r"^([-+]?\d*\.?\d+)([-+]\d+)$", s)        # Fortran ES9.2 with a 3-digit exponent: 1.80+308
    if m:
        return float(m.group(1) + "e" + m.group(2))
    return float(s)


def mesh_quality(meshdir):
    nodes = np.loadtxt(os.path.join(meshdir, "mesh.nodes"), ndmin=2)
    n = int(nodes[:, 0].max())
    x = np.zeros(n + 1)
    y = np.zeros(n + 1)
    x[nodes[:, 0].astype(int)], y[nodes[:, 0].astype(int)] = nodes[:, 2], nodes[:, 3]
    tri = []
    for line in open(os.path.join(meshdir, "mesh.elements")):
        f = line.split()
        if f[2] == "303":
            tri.append([int(f[3]), int(f[4]), int(f[5])])
    t = np.array(tri)
    P = np.stack([np.c_[x[t[:, k]], y[t[:, k]]] for k in range(3)], 1)
    e = [np.linalg.norm(P[:, (k + 1) % 3] - P[:, k], axis=1) for k in range(3)]
    a, b, c = e[1], e[2], e[0]                  # sides opposite the vertices 0, 1, 2
    ang = []
    for opp, s1, s2 in ((a, b, c), (b, c, a), (c, a, b)):
        cosv = np.clip((s1 ** 2 + s2 ** 2 - opp ** 2) / (2 * s1 * s2), -1, 1)
        ang.append(np.degrees(np.arccos(cosv)))
    amin = np.min(ang, axis=0)
    E = np.stack(e, 1)
    ratio = E.max(1) / E.min(1)
    return dict(tri=len(t), amin_p1=np.percentile(amin, 1), below10=int(np.sum(amin < 10)),
                below20=int(np.sum(amin < 20)), edge_ratio_max=float(ratio.max()),
                edge_ratio_p99=float(np.percentile(ratio, 99)))


def run_log(log, s0, s1):
    """first/second Stokes solve iterations per step, grounded flips at the first, and the diagnostics"""
    its1, its2, gf1 = [], [], []
    step, gm, in_ns, k, nl = 0, None, False, 0, 0
    d = dict(neg=0, dom=np.inf, flips=0, piv=np.inf, dz=np.inf, asp=0.0, select=0)
    nnz = []
    pat_d = re.compile(r"Diagnostics: solve (\d+) rank (\d+):.*?negative (\d+); weakest dominance\s+" + FLT +
                       r".*?smallest pivot/diag\s+(\S+).*?sign flips (\d+).*?thinnest layer \(m\)\s+" + FLT +
                       r".*?flattest element h/dz\s+" + FLT)
    for line in open(log, errors="replace"):
        if "MAIN: Time:" in line:
            step += 1
            continue
        f = line.split()
        if f and f[0] == "gcr:":
            if in_ns:
                try:
                    k = int(f[1])
                except ValueError:
                    pass
            continue
        if "FSSSALinsolve: solve" in line:
            m = re.search(r"grounded/floating (\d+)", line)
            gm = int(m.group(1)) if m else None
        elif "IncompressibleNSSolver: Nonlinear iteration" in line:
            in_ns, k, nl = True, 0, int(f[-1])
        elif in_ns and "Linear system time" in line and "flow solution" in line:
            in_ns = False
            if s0 <= step <= s1:
                if nl == 1:
                    its1.append(k)
                    if gm is not None:
                        gf1.append(gm)
                elif nl == 2:
                    its2.append(k)
        elif line.startswith("Diagnostics: solve"):
            m = pat_d.search(line)
            if m:
                d["neg"] += int(m.group(3)) if m.group(1) == "1" else 0
                d["dom"] = min(d["dom"], num(m.group(4)))
                try:
                    d["piv"] = min(d["piv"], num(m.group(5)))
                except ValueError:
                    pass
                d["flips"] += int(m.group(6))
                d["dz"] = min(d["dz"], num(m.group(7)))
                d["asp"] = max(d["asp"], num(m.group(8)))
        elif line.startswith("MatrixStats: solve 1 rank") and " local:" in line:
            try:
                nnz.append(int(f[f.index("nnz") + 1]))
            except (ValueError, IndexError):
                pass
        elif line.startswith("CRS_IncompleteLUSelect: rank"):
            d["select"] += 1
    d["imb"] = max(nnz) / np.mean(nnz) if nnz else np.nan
    return its1, its2, gf1, d


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4:
        return np.nan, int(ok.sum())
    ra = np.argsort(np.argsort(a[ok]))
    rb = np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1]), int(ok.sum())


def main(argv):
    args, opts, i = [], {}, 0
    while i < len(argv):
        if argv[i].startswith("--"):
            opts[argv[i][2:]] = argv[i + 1]
            i += 2
        else:
            args.append(argv[i])
            i += 1
    if len(args) != 2:
        raise SystemExit(__doc__)
    work, jobs = args[0], args[1].split(",")
    s0, s1 = (int(v) for v in opts.get("steps", "3:10").split(":"))
    rows, qcache = [], {}
    for j in jobs:
        for rd in sorted(glob.glob(os.path.join(work, "runs", f"*_job{j}_*/"))):
            log = os.path.join(rd, "elmer.log")
            sif = os.path.join(rd, "run.sif")
            if not (os.path.exists(log) and os.path.exists(sif)):
                continue
            m = re.search(r'Mesh DB\s+"[^"]*"\s+"([^"]+)"', open(sif, errors="replace").read())
            if not m:
                continue
            mesh = m.group(1)
            md = os.path.join(work, "case", mesh)
            if not os.path.exists(os.path.join(md, "mesh.header")):
                continue
            its1, its2, gf1, d = run_log(log, s0, s1)
            if len(its1) < 3:
                continue
            if mesh not in qcache:
                qcache[mesh] = mesh_quality(md)
            q = qcache[mesh]
            nn = int(open(os.path.join(md, "mesh.header")).readline().split()[0])
            rows.append(dict(job=j, mesh=mesh, nodes=nn, level=float(np.median(its1)),
                             its2=float(np.median(its2)) if its2 else np.nan,
                             gflip=float(np.median(gf1)) if gf1 else np.nan, **q, **d))
    if not rows:
        raise SystemExit("no runs")
    cols = [("nodes", "nodes", "%7d"), ("tri", "triangles", "%9d"), ("level", "its1", "%5.0f"),
            ("its2", "its2", "%5.0f"), ("gflip", "gflip", "%6.0f"), ("amin_p1", "minang1%", "%8.1f"),
            ("below10", "<10deg", "%6d"), ("below20", "<20deg", "%6d"), ("edge_ratio_max", "edgeR", "%6.1f"),
            ("neg", "negdiag", "%8d"), ("dom", "mindom", "%8.1e"), ("flips", "ILUflip", "%7d"),
            ("piv", "minpiv", "%8.1e"), ("dz", "dzmin", "%6.2f"), ("asp", "h/dz", "%8.1f"),
            ("imb", "imb", "%5.2f"), ("select", "sel", "%4d")]
    widths = [max(len(h), len(f % 1)) for _, h, f in cols]
    print(f"{'job':>6s} {'mesh':11s} " + " ".join(h.rjust(w) for (_, h, _), w in zip(cols, widths)))
    for r in rows:
        vals = []
        for (key, h, f), w in zip(cols, widths):
            v = r[key]
            vals.append(("-" if (isinstance(v, float) and not np.isfinite(v)) else (f % v)).rjust(w))
        print(f"{r['job']:>6s} {r['mesh']:11s} " + " ".join(vals))
    print(f"\nSpearman rank correlation with the level (first-solve GCR its, steps {s0}..{s1}):")
    lv = [r["level"] for r in rows]
    res = []
    for key, h, f in cols:
        if key == "level":
            continue
        rho, n = spearman(lv, [r[key] for r in rows])
        res.append((abs(rho) if np.isfinite(rho) else -1, h, rho, n))
    for _, h, rho, n in sorted(res, reverse=True):
        print(f"  {h:10s} rho {rho:+.2f}  (n = {n})" if np.isfinite(rho) else f"  {h:10s} -  (n = {n})")


if __name__ == "__main__":
    main(sys.argv[1:])
