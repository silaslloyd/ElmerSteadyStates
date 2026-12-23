#!/usr/bin/env python3
"""Why does a switch of the moving full-Stokes region make the Stokes solve harder? The Stokes systems the ranks near
each switch dumped (FSSSALinsolve -> ResidualMap: switch<K>_rank<R>_*.bin in the run directory, the solve right
after the switch), put back together over the ranks dumped, and compared between the switches of the run:

    python3 plots/switch_analysis.py RUNDIR [--switch K] [--band KM] [--log-only 1] [--per-rank 1 [--fast 1]] [--tol 1e-6]
                                    [--its 600] [--k 2] [--top 25] [--restart 250] [--xrange X0:X1]
--per-rank 1: each dumped rank's own block alone (small: one rank at a time), its ILU pivots and how many GMRES
iterations it needs: the weak blocks of block Jacobi.
--log-only 1: only the switches and Elmer's iterations around each (harmful or not), no dumps read. --band KM: only
the ranks owning rows within KM of the switched x range (a smaller region: the whole dump set of one switch can be
2 million rows).

Per switch K:
  - the switch from the run's log (solve number, elements switched, x range) and the GCR iterations Elmer needed at
    that solve and the next ones (the harm: compare with the solves before the switch);
  - the region: every row owned by a dumped rank, summed over the ranks' parts (Elmer's parallel convention); the
    couplings to rows outside the dumped ranks dropped, and the right-hand side made consistent with the dumped
    solution (b = A x), so the region is a system of its own with the same matrix rows;
  - its solve as Elmer does it: right-preconditioned GMRES (restart 250, as GCR) with block Jacobi, one level-of-fill
    ILU(k) (plots/iluk.py: Elmer's CRS_IncompleteLU) per owner rank in its own row order: the iterations to --tol;
  - where the residual stays: after 25 % of those iterations, the --top rows with the largest scaled residual (row
    and column scaling by |a_ii|^-1/2, as the solver sees it): position, unknown (1-3 velocity, 4 pressure), owner,
    diagonal, entries, |offdiag| sum, whether the row couples to a lone-diagonal row (a passive node);
  - the matrix near the switch: lone-diagonal rows (passive nodes), rows with |a_ii| < 1e-3 sum|a_ij| (weak), zero
    diagonals, by unknown, within 2 km of the switched x range.
A harmful switch shows as more iterations in the region than a harmless one, and the rows where its residual stays
are the cause."""
import glob
import os
import re
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from global_system import read  # noqa: E402


def opts(argv):
    o, pos, i = {}, [], 0
    while i < len(argv):
        if argv[i].startswith("--"):
            o[argv[i][2:]] = argv[i + 1]
            i += 2
        else:
            pos.append(argv[i])
            i += 1
    return o, pos


def log_switches(log):
    """[(solve, line)] of 'switch at solve' and the Stokes GCR iterations per solve {solve: its}"""
    sw, its = [], {}
    n, ns, k = 0, False, 0
    for line in open(log, errors="replace"):
        if "FSSSALinsolve: solve" in line and "passive elements" in line:
            n += 1
        elif "switch at solve" in line:
            m = re.search(r"switch at solve (\d+)", line)
            sw.append((int(m.group(1)), line.split("switch at solve", 1)[1].strip()))
        elif "IncompressibleNSSolver: Nonlinear iteration" in line:
            ns, k = True, 0
        elif ns and line.split()[:1] == ["gcr:"]:
            try:
                k = int(line.split()[1])
            except ValueError:
                pass
        elif ns and "Linear system time" in line and "flow solution" in line:
            its[n] = k
            ns = False
    return sw, its


def region(files):
    """rows owned by the dumped ranks, summed; couplings to other rows dropped; b = A x (the dumped solution)"""
    ds = [read(f) for f in files]
    ranks = sorted({d["rank"] for d in ds})
    R, C, V, xs, pos, own = [], [], [], {}, {}, {}
    for d in ds:
        r_ = np.repeat(np.arange(d["n"]), np.diff(d["rows"]))
        insel = np.isin(d["ow"], ranks)
        m = insel[r_] & (d["vals"] != 0)
        R.append(d["g"][r_][m]); C.append(d["g"][d["cols"]][m]); V.append(d["vals"][m])
        mine = d["ow"] == d["rank"]
        for gi, xv, px, py, pz in zip(d["g"][mine], d["x"][mine], d["X"][mine], d["Y"][mine], d["Z"][mine]):
            xs[int(gi)] = xv; pos[int(gi)] = (px, py, pz); own[int(gi)] = d["rank"]
    R, C, V = np.concatenate(R), np.concatenate(C), np.concatenate(V)
    rows = np.array(sorted(xs))
    N = int(max(R.max(), C.max(), rows.max())) + 1
    ri = -np.ones(N, np.int64); ri[rows] = np.arange(len(rows))
    keep = (ri[R] >= 0) & (ri[C] >= 0)
    n = len(rows)
    A = sp.csr_matrix((V[keep], (ri[R[keep]], ri[C[keep]])), shape=(n, n)); A.sum_duplicates()
    x = np.array([xs[g] for g in rows])
    P = np.array([pos[g] for g in rows])
    owner = np.array([own[g] for g in rows])
    dof = rows % 4 + 1                              # global row (0-based) = 4 (node - 1) + d - 1
    return A, A @ x, x, P, owner, dof, ranks


def solve(A, b, owner, k, tol, its, restart=250):
    import iluk
    blocks = []
    t0 = time.time()
    for r in np.unique(owner):
        ix = np.nonzero(owner == r)[0]
        blocks.append((ix, iluk.iluk(A[ix][:, ix].tocsr(), k)))
    tf = time.time() - t0

    def M(v):
        out = np.empty_like(v)
        for ix, f in blocks:
            out[ix] = iluk.ilu_solve(f, v[ix])
        return out
    res = []
    AM = sla.LinearOperator(A.shape, matvec=lambda v: A @ M(v), dtype=float)
    rst = min(its, restart)
    try:
        y, _ = sla.gmres(AM, b, rtol=tol, restart=rst, maxiter=int(np.ceil(its / rst)), callback=res.append,
                         callback_type="pr_norm")
    except TypeError:
        y, _ = sla.gmres(AM, b, tol=tol, restart=rst, maxiter=int(np.ceil(its / rst)), callback=res.append,
                         callback_type="pr_norm")
    return len(res), res, M, tf


def where(A, b, M, n_its, P, owner, dof, top, lone):
    """the residual after n_its iterations of the same GMRES: the rows that keep it"""
    AM = sla.LinearOperator(A.shape, matvec=lambda v: A @ M(v), dtype=float)
    try:
        y, _ = sla.gmres(AM, b, rtol=1e-30, restart=max(n_its, 1), maxiter=1)
    except TypeError:
        y, _ = sla.gmres(AM, b, tol=1e-30, restart=max(n_its, 1), maxiter=1)
    r = b - A @ M(y)
    dg = A.diagonal()
    s = 1.0 / np.sqrt(np.maximum(np.abs(dg), 1e-300))
    rs = np.abs(s * r)
    o = np.argsort(-rs)[:top]
    off = np.asarray(abs(A).sum(1)).ravel() - np.abs(dg)
    nnz = np.diff(A.indptr)
    tolone = np.asarray((abs(A[:, lone]) > 0).sum(1)).ravel() if len(lone) else np.zeros(A.shape[0])
    print(f"    the residual after {n_its} iterations (scaled), the rows that hold it: share of |r|^2 in the top {top}: "
          f"{np.sum(rs[o] ** 2) / np.sum(rs ** 2):.2f}")
    print("      x km     y km     z m   unknown owner   diag       entries  |off| sum   couples to lone rows   scaled r")
    for i in o:
        print(f"    {P[i, 0] / 1e3:8.2f} {P[i, 1] / 1e3:7.2f} {P[i, 2]:8.1f}   {dof[i]}  {owner[i]:5d}  {dg[i]:10.3e} "
              f"{nnz[i]:5d}  {off[i]:10.3e}   {int(tolone[i]):3d}   {rs[i]:.2e}")


def per_rank(files, k, tol, its, top, fast=0):
    """each dumped rank alone: its owned rows and columns (Elmer's inside matrix), ILU(k) in its own order, the pivots'
    sign flips and growth (as patch 05 judges them), and GMRES on that block with b = A x (the dumped solution): the
    iterations it needs. A rank whose own block is much harder than the others' is the weak block of block Jacobi."""
    import iluk
    out = []
    t0 = time.time()
    for f in files:
        d = read(f)
        mine = np.nonzero(d["ow"] == d["rank"])[0]
        if len(mine) == 0:
            continue
        L = sp.csr_matrix((d["vals"], d["cols"], d["rows"]), shape=(d["n"], d["n"]))
        B = L[mine][:, mine].tocsr()
        B.eliminate_zeros()
        xb = d["x"][mine]
        bb = B @ xb
        fac = iluk.iluk(B, k)
        # pivots: u_ii = the U factor's diagonal (first entry of each U row)
        ud = fac["Ux"][fac["Up"][:-1]]
        dg = B.diagonal()
        ok = (dg != 0) & (ud != 0)
        flips = int(np.sum(np.sign(ud[ok]) != np.sign(dg[ok])))
        growth = float(np.max(np.abs(ud[ok] / dg[ok]))) if ok.any() else 0.0
        res = []
        Mv = lambda v: iluk.ilu_solve(fac, v)
        if fast:
            # one preconditioner application instead of a GMRES run: how far M^-1 A x is from x (0 = exact inverse).
            # A bad block (flipped or tiny pivots, wrong order) shows here as an error of order 1 or more.
            e = float(np.linalg.norm(xb - Mv(bb)) / max(np.linalg.norm(xb), 1e-300))
            res = [None] * 0
            row = (e, d["rank"], len(mine), flips, growth, float(np.mean(d["X"][mine])) / 1e3,
                   float(np.mean(d["Y"][mine])) / 1e3, int(np.sum((np.asarray(abs(B).sum(1)).ravel() - np.abs(dg)) == 0)),
                   replaced_of(fac))
            out.append(row)
            print(f"     rank {row[1]:4d}: error {e:9.2e}, {row[2]} rows, flips {flips}, growth {growth:.2e}, "
                  f"x {row[5]:.1f} km, pivots replaced {row[8]}  ({time.time() - t0:.0f} s)", flush=True)
            continue
        AM = sla.LinearOperator(B.shape, matvec=lambda v: B @ Mv(v), dtype=float)
        try:
            sla.gmres(AM, bb, rtol=tol, restart=min(its, 250), maxiter=int(np.ceil(its / min(its, 250))),
                      callback=res.append, callback_type="pr_norm")
        except TypeError:
            sla.gmres(AM, bb, tol=tol, restart=min(its, 250), maxiter=int(np.ceil(its / min(its, 250))),
                      callback=res.append, callback_type="pr_norm")
        offd = np.asarray(abs(B).sum(1)).ravel() - np.abs(dg)
        out.append((len(res), d["rank"], len(mine), flips, growth, float(np.mean(d["X"][mine])) / 1e3,
                    float(np.mean(d["Y"][mine])) / 1e3, int(np.sum(offd == 0)), replaced_of(fac)))
    if fast:
        print(f"   per rank, sorted ({len(out)} ranks, {time.time() - t0:.0f} s): error of one ILU({k}) application "
              f"|x - M^-1 A x| / |x|; median {np.median([o_[0] for o_ in out]):.2e}")
        print("     rank   error      rows   ILU flips   growth     centre x km  y km   lone-diagonal rows   pivots replaced")
        for o_ in sorted(out, reverse=True)[:top]:
            print(f"     {o_[1]:4d}  {o_[0]:9.2e}  {o_[2]:6d}  {o_[3]:6d}   {o_[4]:9.2e}   {o_[5]:8.1f} {o_[6]:6.1f}   "
                  f"{o_[7]:8d}   {o_[8]:6d}")
        return
    print(f"   per rank ({len(out)} ranks, {time.time() - t0:.0f} s): GMRES iterations of the rank's own block with "
          f"its ILU({k}), to {tol:g} (cap {its}); median {np.median([o_[0] for o_ in out]):.0f}")
    print("     rank   its   rows   ILU flips   growth     centre x km  y km   lone-diagonal rows   pivots replaced")
    for o_ in sorted(out, reverse=True)[:top]:
        print(f"     {o_[1]:4d}  {o_[0]:4d}  {o_[2]:6d}  {o_[3]:6d}   {o_[4]:9.2e}   {o_[5]:8.1f} {o_[6]:6.1f}   {o_[7]:8d}   {o_[8]:6d}")


def replaced_of(fac):
    return int(fac.get("replaced", 0))


def main(argv):
    o, pos = opts(argv)
    if len(pos) != 1:
        raise SystemExit(__doc__)
    rd = pos[0].rstrip("/")
    tol, its, k, top = float(o.get("tol", 1e-6)), int(o.get("its", 600)), int(o.get("k", 2)), int(o.get("top", 25))
    sw, logits = log_switches(os.path.join(rd, "elmer.log"))
    tags = sorted({int(re.search(r"switch(\d+)_rank", f).group(1)) for f in glob.glob(os.path.join(rd, "switch*_rank*.bin"))})
    if not tags:
        raise SystemExit(f"{rd}: no switch*_rank*.bin dumps")
    if "switch" in o:                             # --switch K: one switch only (less memory and time)
        tags = [t for t in tags if t == int(o["switch"])]
    for K in tags:
        files = sorted(glob.glob(os.path.join(rd, f"switch{K}_rank*.bin")))
        s_ = sw[K - 1] if K - 1 < len(sw) else (None, "")
        print(f"\n== switch {K}: {len(files)} ranks dumped; the log: solve {s_[0]}: {s_[1][:160]}")
        if s_[0]:
            ks = sorted(logits)
            before = [logits[q] for q in ks if s_[0] - 8 <= q < s_[0]]
            after = [logits[q] for q in ks if s_[0] <= q < s_[0] + 8]
            print(f"   Elmer's GCR iterations, 8 solves before: {before}; from the switch on: {after}")
        if "log-only" in o:
            continue
        m0 = re.search(r"their x \(km\)\s+([-0-9.]+)\s+([-0-9.]+)", s_[1])
        if m0 and "band" in o:                    # only the ranks owning rows within --band km of the switched x
            bx0, bx1 = float(m0.group(1)) - float(o["band"]), float(m0.group(2)) + float(o["band"])
            keep = []
            for f in files:
                d = read(f)
                mine = d["ow"] == d["rank"]
                if np.any(mine & (d["X"] >= bx0 * 1e3) & (d["X"] <= bx1 * 1e3)):
                    keep.append(f)
            print(f"   --band {o['band']}: {len(keep)} of {len(files)} ranks own rows within x {bx0:.1f} .. {bx1:.1f} km")
            files = keep
        if "xrange" in o:                         # --xrange X0:X1 (km): only the ranks owning rows in that x range
            bx0, bx1 = (float(v) for v in o["xrange"].split(":"))
            keep = []
            for f in files:
                d = read(f)
                mine = d["ow"] == d["rank"]
                if np.any(mine & (d["X"] >= bx0 * 1e3) & (d["X"] <= bx1 * 1e3)):
                    keep.append(f)
            print(f"   --xrange: {len(keep)} of {len(files)} ranks own rows within x {bx0:.1f} .. {bx1:.1f} km")
            files = keep
        if "per-rank" in o:
            per_rank(files, k, tol, min(its, 400), int(o.get("top", 25)), fast=int(o.get("fast", 0)))
            continue
        t0 = time.time()
        A, b, x, P, owner, dof, ranks = region(files)
        dg = A.diagonal()
        nnz = np.diff(A.indptr)
        offd = np.asarray(abs(A).sum(1)).ravel() - np.abs(dg)
        lone = np.nonzero(offd == 0)[0]
        print(f"   region: ranks {','.join(map(str, ranks))}: {A.shape[0]} rows, {A.nnz} nonzeros ({time.time() - t0:.0f} s)")
        m = re.search(r"their x \(km\)\s+([-0-9.]+)\s+([-0-9.]+)", s_[1])
        if m:
            x0, x1 = float(m.group(1)) * 1e3 - 2e3, float(m.group(2)) * 1e3 + 2e3
            nb = (P[:, 0] >= x0) & (P[:, 0] <= x1)
            for d in (1, 2, 3, 4):
                sel = nb & (dof == d)
                print(f"   within 2 km of the switched x range, unknown {d}: {sel.sum()} rows, lone-diagonal "
                      f"{np.sum(sel & (offd == 0))}, weak |a_ii| < 1e-3 |off| {np.sum(sel & (np.abs(dg) < 1e-3 * offd))}, "
                      f"zero diagonal {np.sum(sel & (dg == 0))}")
        n_its, res, M, tf = solve(A, b, owner, k, tol, its, int(o.get("restart", 250)))
        print(f"   block Jacobi ILU({k}) per owner rank ({tf:.0f} s to factor), GMRES({int(o.get('restart', 250))}): {n_its} iterations to {tol:g}"
              f"{' (cap)' if n_its >= its else ''}; residual at 25/50/100/200: "
              + " ".join(f"{res[q - 1]:.1e}" for q in (25, 50, 100, 200) if q <= len(res)))
        where(A, b, M, max(1, n_its // 4), P, owner, dof, top, lone)


if __name__ == "__main__":
    main(sys.argv[1:])
