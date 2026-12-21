#!/usr/bin/env python3
"""What is different about one rank's Stokes system: reads the stokes_rank<R>_<k>.bin files written with DUMP_RANKS
(FSSSALinsolve: the rank's local CRS matrix, b, x, each row's node position, slave and shared flags) and, for each,

  - the size, the slave (periodic) rows, the shared (interface) rows;
  - the subdomain block of a block-Jacobi preconditioner: the rows and columns of the rank's unshared nodes (its
    interface held fixed), and on it
  - its smallest eigenvalues (shift-invert at 0) against its diagonal's size: a near-singular block is one no
    incomplete factorisation can approximate well;
  - the eigenvector of the smallest one: how it splits between u, v, w, p; how uniform each velocity component is
    over the block (1 = a rigid translation); how much sits on slave nodes; where it is largest;
  - the bandwidth and profile of the matrix in the order Elmer holds it against reverse Cuthill-McKee of the same
    matrix, and the same threshold ILU (no reordering inside it) in both orders: if Elmer's order is the problem, the
    seam rank's GMRES count drops a lot under RCM and the other ranks' does not;
  - an incomplete factorisation's quality on that block (scipy's threshold ILU, the same parameters for every file):
    GMRES iterations to 1e-6 with it, and the residual after 50.

    python3 plots/rank_matrix.py RUNDIR/stokes_rank990_2.bin RUNDIR/stokes_rank500_2.bin ...
"""
import functools
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph  # noqa: F401  (sp.csgraph)
import scipy.sparse.linalg as sla

print = functools.partial(print, flush=True)   # noqa: A001  (piped to tee: show each line as it comes)


def read(path):
    with open(path, "rb") as f:
        n, nnz, dofs, solve = np.fromfile(f, np.int32, 4)
        rows = np.fromfile(f, np.int32, n + 1)
        cols = np.fromfile(f, np.int32, nnz)
        vals = np.fromfile(f, np.float64, nnz)
        b = np.fromfile(f, np.float64, n)
        x = np.fromfile(f, np.float64, n)
        X = np.fromfile(f, np.float64, n)
        Y = np.fromfile(f, np.float64, n)
        Z = np.fromfile(f, np.float64, n)
        sl = np.fromfile(f, np.int32, n)
        sh = np.fromfile(f, np.int32, n)
    A = sp.csr_matrix((vals, cols - 1, rows - 1), shape=(n, n))
    return dict(A=A, b=b, x=x, X=X, Y=Y, Z=Z, sl=sl.astype(bool), sh=sh.astype(bool), dofs=int(dofs), solve=int(solve))


def report(path):
    d = read(path)
    A, dofs = d["A"], d["dofs"]
    n = A.shape[0]
    print(f"== {path}: {n} rows ({dofs} unknowns per node), {A.nnz} nonzeros, solve {d['solve']}")
    print(f"   slave rows {int(d['sl'].sum())}, shared (interface) rows {int(d['sh'].sum())}; "
          f"x {d['X'].min() / 1e3:.1f}..{d['X'].max() / 1e3:.1f} km, y {d['Y'].min() / 1e3:.1f}..{d['Y'].max() / 1e3:.1f} km")
    asym = abs(A - A.T).sum() / max(abs(A).sum(), 1e-300)
    print(f"   asymmetry |A - A^T| / |A| {asym:.3e}")
    ii, jj = A.nonzero()
    bw = np.abs(ii - jj)
    prof = np.zeros(n, int)
    np.maximum.at(prof, ii, ii - np.minimum(ii, jj))
    sl_rows = np.nonzero(d["sl"])[0]
    print(f"   Elmer's ordering: bandwidth {bw.max()}, mean |i-j| {bw.mean():.0f}, profile {prof.sum():.3e}"
          + (f"; entries in slave rows: mean |i-j| {np.abs(ii - jj)[np.isin(ii, sl_rows)].mean():.0f}" if len(sl_rows) else ""))
    perm = sp.csgraph.reverse_cuthill_mckee(A + A.T, symmetric_mode=True)
    Ar = A[perm][:, perm]
    ir, jr = Ar.nonzero()
    pr = np.zeros(n, int)
    np.maximum.at(pr, ir, ir - np.minimum(ir, jr))
    print(f"   RCM of this matrix:  bandwidth {np.abs(ir - jr).max()}, profile {pr.sum():.3e} "
          f"(profile ratio Elmer/RCM {prof.sum() / max(pr.sum(), 1):.2f})")
    for name, M_, P_ in (("Elmer's ordering", A, None), ("RCM", Ar, perm)):   # same threshold ILU, natural order
        try:
            il = sla.spilu(M_.tocsc(), drop_tol=1e-4, fill_factor=10, permc_spec="NATURAL")
            rhs = d["b"] if P_ is None else d["b"][P_]
            it = [0]
            def cb(r):
                it[0] += 1
            Mop = sla.LinearOperator(M_.shape, matvec=il.solve, dtype=float)
            try:
                sla.gmres(M_, rhs, M=Mop, rtol=1e-5, restart=250, maxiter=8, callback=cb, callback_type="pr_norm")
            except TypeError:
                sla.gmres(M_, rhs, M=Mop, tol=1e-5, restart=250, maxiter=8, callback=cb, callback_type="pr_norm")
            print(f"   whole local matrix, threshold ILU in {name}: factor nnz {il.L.nnz + il.U.nnz}, "
                  f"GMRES iterations to 1e-5 {it[0]}")
        except Exception as ex:
            print(f"   whole local matrix, threshold ILU in {name}: failed ({type(ex).__name__}: {ex})")
    keep = np.nonzero(~d["sh"])[0]                       # the block-Jacobi subdomain: unshared rows and columns
    B = A[keep][:, keep].tocsc()
    dg = np.abs(B.diagonal())
    dmed = np.median(dg[dg > 0])
    print(f"   subdomain block {B.shape[0]} rows, |diag| median {dmed:.3e}, min {dg.min():.3e}, max {dg.max():.3e}")
    comp = np.arange(n)[keep] % dofs                     # 0 u, 1 v, 2 w, 3 p (rows ordered node by node)
    try:
        lu = sla.splu(B, permc_spec="COLAMD")
        op = sla.LinearOperator(B.shape, matvec=lu.solve, dtype=float)
        mu, V = sla.eigs(op, k=6, which="LM", tol=1e-8, maxiter=2000)
        lam = 1.0 / mu
        o = np.argsort(np.abs(lam))
        lam, V = lam[o], V[:, o]
        print("   smallest |eigenvalues| / median |diag|: " + ", ".join(f"{abs(l) / dmed:.3e}" for l in lam))
        for q in range(2):
            v = np.real(V[:, q])
            v = v / np.linalg.norm(v)
            e = np.array([np.sum(v[comp == c] ** 2) for c in range(dofs)])
            uni = [abs(np.mean(v[comp == c])) / max(np.sqrt(np.mean(v[comp == c] ** 2)), 1e-300) for c in range(min(3, dofs))]
            s_sl = float(np.sum(v[d["sl"][keep]] ** 2))
            j = int(np.argmax(np.abs(v)))
            print(f"   mode {q + 1} (|lambda|/diag {abs(lam[q]) / dmed:.3e}): energy u v w p "
                  + " ".join(f"{t:.2f}" for t in e) + "; uniformity u v w " + " ".join(f"{t:.2f}" for t in uni)
                  + f"; on slave rows {s_sl:.2f}; largest at ({d['X'][keep][j] / 1e3:.2f} km, {d['Y'][keep][j] / 1e3:.2f} km, "
                  f"{d['Z'][keep][j]:.0f} m)")
    except Exception as ex:                          # memory or a singular block: say so, go on
        print(f"   eigenvalues: failed ({type(ex).__name__}: {ex})")
    try:
        il = sla.spilu(B, drop_tol=1e-4, fill_factor=8)
        M = sla.LinearOperator(B.shape, matvec=il.solve, dtype=float)
        rhs = d["b"][keep]
        it = [0]
        res = []
        def cb(r):
            it[0] += 1
            res.append(r)
        try:
            sla.gmres(B, rhs, M=M, rtol=1e-6, restart=200, maxiter=10, callback=cb, callback_type="pr_norm")
        except TypeError:                            # scipy before 1.12: tol
            sla.gmres(B, rhs, M=M, tol=1e-6, restart=200, maxiter=10, callback=cb, callback_type="pr_norm")
        print(f"   threshold ILU (drop 1e-4, fill 8): factor nnz {il.L.nnz + il.U.nnz}, GMRES iterations to 1e-6 {it[0]}"
              + (f", residual after 50: {res[49]:.2e}" if len(res) >= 50 else ""))
    except Exception as ex:
        print(f"   threshold ILU: failed ({type(ex).__name__}: {ex})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for p in sys.argv[1:]:
        report(p)
