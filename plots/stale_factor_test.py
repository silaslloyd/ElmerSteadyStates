#!/usr/bin/env python3
"""Does a rank's old ILU factorisation still precondition its new matrix? Two dumps of the SAME rank on the same mesh
(e.g. switch1_rank267_*.bin at the solve its factors were computed, switch2_rank267_*.bin after a later switch):
the rank's own block (owned rows and columns) in each; rows that changed between coupled and decoupled (a node gone
passive or active), the largest relative diagonal change of the rest; then GMRES on the NEW block with b = A_new x_new,
preconditioned by ILU(k) of the OLD block (what Elmer did, factors not rebuilt) and of the NEW block (rebuilt):
the iterations of each.

    python3 plots/stale_factor_test.py OLD.bin NEW.bin [--k 0] [--tol 1e-6] [--its 400]
"""
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from global_system import read  # noqa: E402
import iluk  # noqa: E402


def block(path):
    d = read(path)
    mine = np.nonzero(d["ow"] == d["rank"])[0]
    L = sp.csr_matrix((d["vals"], d["cols"], d["rows"]), shape=(d["n"], d["n"]))
    B = L[mine][:, mine].tocsr()
    B.sort_indices()
    return d, mine, B


def decoupled(B):
    B = B.tocsr()
    dg = B.diagonal()
    off = np.asarray(abs(B).sum(1)).ravel() - np.abs(dg)
    return off == 0


def gmres_its(A, b, M, tol, its):
    res = []
    AM = sla.LinearOperator(A.shape, matvec=lambda v: A @ M(v), dtype=float)
    try:
        sla.gmres(AM, b, rtol=tol, restart=min(its, 250), maxiter=int(np.ceil(its / min(its, 250))), callback=res.append,
                  callback_type="pr_norm")
    except TypeError:
        sla.gmres(AM, b, tol=tol, restart=min(its, 250), maxiter=int(np.ceil(its / min(its, 250))), callback=res.append,
                  callback_type="pr_norm")
    return len(res)


def main(a):
    o = {a[i][2:]: a[i + 1] for i in range(len(a)) if a[i].startswith("--")}
    paths = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    k, tol, its = int(o.get("k", 0)), float(o.get("tol", 1e-6)), int(o.get("its", 400))
    d0, m0, B0 = block(paths[0])
    d1, m1, B1 = block(paths[1])
    if d0["rank"] != d1["rank"] or not np.array_equal(d0["g"][m0], d1["g"][m1]):
        raise SystemExit("not the same rank's rows (another rank or another mesh)")
    print(f"rank {d1['rank']}: {B1.shape[0]} own rows, {B0.nnz} -> {B1.nnz} nonzeros")
    c0, c1 = decoupled(B0), decoupled(B1)
    print(f"  rows decoupled (passive nodes): {c0.sum()} -> {c1.sum()}; became decoupled {np.sum(c1 & ~c0)}, "
          f"coupled again {np.sum(c0 & ~c1)}")
    both = ~c0 & ~c1
    g0, g1 = B0.diagonal(), B1.diagonal()
    ref = 1e-3 * np.abs(g0).max()
    rel = np.abs(g1 - g0) / np.maximum(np.abs(g0), ref)
    for lab, m_ in (("coupled", both), ("decoupled (in both)", c0 & c1)):
        if m_.any():
            print(f"  {lab} rows' diagonal change: max {rel[m_].max():.3e}, rows over 5 %: {np.sum(rel[m_] > 0.05)}; "
                  f"|a_ii| old {np.abs(g0[m_]).min():.3e} .. {np.abs(g0[m_]).max():.3e}, new {np.abs(g1[m_]).min():.3e} .. "
                  f"{np.abs(g1[m_]).max():.3e}; ratio new/old {np.min(g1[m_] / g0[m_]):.3e} .. {np.max(g1[m_] / g0[m_]):.3e}")
    rel_ = np.where(c0 & c1, rel, 0.0)
    if (c0 & c1).any() and rel_.max() > 0.05:
        k_ = (c0 & c1) & (rel > 0.05)
        X_, Y_ = d1["X"][m1] / 1e3, d1["Y"][m1] / 1e3
        print(f"  the decoupled rows whose diagonal changed > 5 %: x {X_[k_].min():.2f} .. {X_[k_].max():.2f} km, "
              f"y {Y_[k_].min():.2f} .. {Y_[k_].max():.2f}, unknowns {sorted(set((np.nonzero(k_)[0] % 4 + 1).tolist()))}")
    X, Y = d1["X"][m1] / 1e3, d1["Y"][m1] / 1e3
    ch = (c1 & ~c0) | (c0 & ~c1)
    if ch.any():
        print(f"  the changed rows at x {X[ch].min():.2f} .. {X[ch].max():.2f} km, y {Y[ch].min():.2f} .. {Y[ch].max():.2f} km")
    b = B1 @ d1["x"][m1]
    f0, f1 = iluk.iluk(B0, k), iluk.iluk(B1, k)
    n_old = gmres_its(B1, b, lambda v: iluk.ilu_solve(f0, v), tol, its)
    n_new = gmres_its(B1, b, lambda v: iluk.ilu_solve(f1, v), tol, its)
    print(f"  GMRES on the new block to {tol:g}: ILU({k}) of the OLD block (not rebuilt) {n_old} iterations"
          f"{' (cap)' if n_old >= its else ''}; of the NEW block (rebuilt) {n_new}")


if __name__ == "__main__":
    main(sys.argv[1:])
