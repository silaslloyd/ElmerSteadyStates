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

    python3 plots/rank_matrix.py [--no-eig] RUNDIR/stokes_rank990_2.bin RUNDIR/stokes_rank500_2.bin ...
"""
import functools
import time
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph  # noqa: F401  (sp.csgraph)
import scipy.sparse.linalg as sla

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from iluk import iluk, ilu_solve  # noqa: E402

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
    residual_report(d)
    if NO_EIG:                                        # --no-eig: only the seam tests (scaled, Elmer-like ILU)
        seam_tests(d)
        return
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


CUR = {}


def growth_report(name, f, M, perm):
    """Where ILU's pivots blow up: the first rows (in elimination order) with |u_ii|/|a_ii| > 10, and the unknown kinds of
    the sign flips. perm: elimination order -> original row (for positions)."""
    d = CUR
    u = f["diag"]
    dref = M.diagonal()
    rel = np.abs(u) / np.maximum(np.abs(dref), 1e-300)
    flip = np.sign(u) != np.sign(dref)
    orig = perm if perm is not None else np.arange(len(u))
    dofs = d["dofs"]
    comp = orig % dofs
    names = "uvwp"[:dofs] if dofs <= 4 else [str(c) for c in range(dofs)]
    print(f"   {name}: sign flips by unknown " + ", ".join(f"{names[c]} {int(np.sum(flip & (comp == c)))}" for c in range(dofs))
          + f"; growth > 10 by unknown " + ", ".join(f"{names[c]} {int(np.sum((rel > 10) & (comp == c)))}" for c in range(dofs)))
    bad = np.nonzero((rel > 10) | flip)[0]
    for i in bad[:5]:
        o = orig[i]
        print(f"      elimination row {i} ({names[comp[i]]}, slave {int(d['sl'][o])}, shared {int(d['sh'][o])}) at "
              f"({d['X'][o] / 1e3:.2f} km, {d['Y'][o] / 1e3:.2f} km, {d['Z'][o]:.0f} m): u_ii/a_ii {u[i] / dref[i]:.2e}")


def ilu_test(name, M, rhs, k=2, perm=None, quiet=False):
    """Elmer's ILU(k) (plots/iluk.py: levels of fill, no pivoting, natural order, tiny pivots -> 1) on the scaled
    matrix; its pivots, and one GMRES cycle of ITS iterations: the true residual reached."""
    t0 = time.time()
    print(f"   {name}, ILU{k}: factorising ...")
    f = iluk(M, k)
    u = f["diag"]
    dref = M.diagonal()
    rel = np.abs(u) / np.maximum(np.abs(dref), 1e-300)
    flips = int(np.sum(np.sign(u) != np.sign(dref)))
    print(f"   {name}, ILU{k}: factor nnz {f['nnz']} ({time.time() - t0:.0f} s); pivots |u_ii|/|a_ii| min {rel.min():.2e}, "
          f"below 1e-3 {int(np.sum(rel < 1e-3))}, sign flips {flips}, replaced {f['replaced']}, largest |u_ii|/|a_ii| "
          f"{rel.max():.2e}")
    if not quiet:
        growth_report(f"{name}, ILU{k}", f, M, perm)
    res = []                                          # right preconditioning, as Elmer's GCR: the residual is the true one
    AM = sla.LinearOperator(M.shape, matvec=lambda r: M @ ilu_solve(f, r), dtype=float)
    t1 = time.time()
    try:
        ys, _ = sla.gmres(AM, rhs, rtol=TOL, restart=ITS, maxiter=1, callback=res.append, callback_type="pr_norm")
    except TypeError:
        ys, _ = sla.gmres(AM, rhs, tol=TOL, restart=ITS, maxiter=1, callback=res.append, callback_type="pr_norm")
    xs = ilu_solve(f, ys)
    true = np.linalg.norm(rhs - M @ xs) / max(np.linalg.norm(rhs), 1e-300)
    marks = "  ".join(f"{q}: {res[q - 1]:.1e}" for q in (10, 50, 100, 200, 300, 500) if q <= len(res))
    print(f"   {name}, ILU{k}: GMRES {len(res)} iterations{' (cap)' if len(res) >= ITS else ' (converged)'}, true "
          f"|b-Ax|/|b| {true:.1e} ({time.time() - t1:.0f} s); relative residual at {marks}")


def residual_report(d):
    """the dumped solution's residual r = b - A x on this rank: where it sits (unshared rows: complete; shared rows:
    only this rank's part of an assembled row), on Dirichlet-like rows (a lone diagonal), and the worst rows'
    content: a row of the solve that cannot reach the tolerance shows here"""
    A, b, x = d["A"].tocsr(), d["b"], d["x"]
    r = b - A @ x
    sh = d["sh"]
    nnz_off = np.diff(A.indptr) - (A.diagonal() != 0)
    offv = np.asarray(abs(A).sum(axis=1)).ravel() - np.abs(A.diagonal())
    dir_ = offv <= 1e-12 * np.maximum(np.abs(A.diagonal()), 1e-300)        # a lone diagonal: a Dirichlet row
    bn = max(np.linalg.norm(b), 1e-300)
    for nm, m in (("unshared", ~sh), ("shared", sh)):
        if not m.any():
            continue
        rr = np.abs(r[m])
        print(f"   residual of the dumped x, {nm} rows ({int(m.sum())}): |r|/|b| {np.linalg.norm(r[m]) / bn:.2e}, max |r| "
              f"{rr.max():.3e}; Dirichlet-like rows {int((dir_ & m).sum())} holding |r|^2 share "
              f"{np.sum(r[dir_ & m] ** 2) / max(np.sum(r[m] ** 2), 1e-300):.2f}")
    order = np.argsort(-np.abs(r))
    for i in order[:5]:
        cols = A.indices[A.indptr[i]:A.indptr[i + 1]]
        vals = A.data[A.indptr[i]:A.indptr[i + 1]]
        print(f"      row {i} ({'shared' if sh[i] else 'own'}{', Dirichlet' if dir_[i] else ''}) at ({d['X'][i] / 1e3:.2f} km, "
              f"{d['Y'][i] / 1e3:.2f} km, {d['Z'][i]:.0f} m): r {r[i]:.3e}, b {b[i]:.4g}, x {x[i]:.6g}, diag {A[i, i]:.4g}, "
              f"{len(cols)} entries, off-diagonal sum {offv[i]:.3g}")


def ilut_test(name, M, rhs, drop=1e-3):
    """an ILUT like Elmer's heat preconditioner (scipy's threshold ILU: drop_tol relative, natural order, no pivoting;
    Elmer drops relative to the row norm: close, not identical), right-preconditioned GMRES as GCR"""
    t0 = time.time()
    try:
        il = sla.spilu(M.tocsc(), drop_tol=drop, fill_factor=20, permc_spec="NATURAL", diag_pivot_thresh=0.0,
                       options=dict(SymmetricMode=True))
    except Exception as ex:
        print(f"   {name}, ILUT({drop:g}): failed ({type(ex).__name__}: {ex})")
        return
    u = il.U.diagonal()
    dref = M.diagonal()
    rel = np.abs(u) / np.maximum(np.abs(dref), 1e-300)
    flips = int(np.sum(np.sign(u) != np.sign(dref)))
    res = []
    AM = sla.LinearOperator(M.shape, matvec=lambda r: M @ il.solve(r), dtype=float)
    try:
        ys, _ = sla.gmres(AM, rhs, rtol=TOL, restart=ITS, maxiter=1, callback=res.append, callback_type="pr_norm")
    except TypeError:
        ys, _ = sla.gmres(AM, rhs, tol=TOL, restart=ITS, maxiter=1, callback=res.append, callback_type="pr_norm")
    xs = il.solve(ys)
    true = np.linalg.norm(rhs - M @ xs) / max(np.linalg.norm(rhs), 1e-300)
    marks = "  ".join(f"{q}: {res[q - 1]:.1e}" for q in (10, 50, 100, 200, 300, 500) if q <= len(res))
    print(f"   {name}, ILUT({drop:g}): factor nnz {il.L.nnz + il.U.nnz}, pivots min |u/a| {rel.min():.2e}, flips {flips}; "
          f"GMRES {len(res)} its{' (cap)' if len(res) >= ITS else ''}, true |b-Ax|/|b| {true:.1e} "
          f"({time.time() - t0:.0f} s); residual at {marks}")


def seam_tests(d):
    """The periodic slave unknowns: their constraint rows against the physics rows, after Elmer's diagonal scaling
    (1/sqrt|a_ii| on both sides), and the same Elmer-like ILU with and without them (slave unknowns substituted by
    their constraint rows: u_s = -sum a_sm u_m / a_ss, constraint rows dropped; an exact rewrite)."""
    CUR.clear(); CUR.update(d)
    A = d["A"].tocsr()
    n = A.shape[0]
    dg = A.diagonal()
    sq = 1.0 / np.sqrt(np.maximum(np.abs(dg), 1e-300))
    S = sp.diags(sq) @ A @ sp.diags(sq)
    S = S.tocsr()
    rhs = d["b"] * sq
    sl = np.nonzero(d["sl"])[0]
    if len(sl):
        Asl = A[sl]
        lens = np.diff(Asl.indptr)
        off_sl = Asl.copy(); off_sl.setdiag(0); off_sl.eliminate_zeros()
        to_slave = int(off_sl[:, sl].nnz)
        print(f"   slave rows: |a_ss| min {np.abs(dg[sl]).min():.3g} median {np.median(np.abs(dg[sl])):.3g} max "
              f"{np.abs(dg[sl]).max():.3g}; row length median {int(np.median(lens))} max {lens.max()}; "
              f"entries pointing at other slaves {to_slave}")
        Sc = S.tocsc()
        def colratio(cols):
            r = []
            for c in cols:
                v = Sc.data[Sc.indptr[c]:Sc.indptr[c + 1]]
                rr = Sc.indices[Sc.indptr[c]:Sc.indptr[c + 1]]
                off = np.abs(v[rr != c])
                dd = np.abs(v[rr == c])
                r.append(off.max() / max(dd.max() if len(dd) else 0.0, 1e-300) if len(off) else 0.0)
            return np.array(r)
        rng = np.random.default_rng(0)
        oth = np.setdiff1d(np.arange(n), sl)
        oth = rng.choice(oth, size=min(len(oth), 20000), replace=False)
        rs, ro = colratio(sl), colratio(oth)
        print(f"   scaled matrix, largest off-diagonal / diagonal in a column: slave columns median {np.median(rs):.3g}, "
              f"max {rs.max():.3g}; other columns median {np.median(ro):.3g}, max {ro.max():.3g}")
    ilu_test("as is", S, rhs, 2)
    ilu_test("as is", S, rhs, 3, quiet=True)
    dofs = d["dofs"]
    nn = n // dofs
    # orderings, all node-blocked (a node's unknowns kept together, as Elmer) unless said otherwise
    G = A.copy(); G.data[:] = 1.0
    Gn = (sp.kron(sp.identity(nn), np.ones((1, dofs))) @ G @ sp.kron(sp.identity(nn), np.ones((dofs, 1)))).tocsr()
    rcm_n = sp.csgraph.reverse_cuthill_mckee(Gn + Gn.T, symmetric_mode=True)
    orders = {
        "RCM of the nodes": (rcm_n[:, None] * dofs + np.arange(dofs)[None, :]).ravel(),
        "velocity first, pressure last": np.concatenate([np.nonzero(np.arange(n) % dofs != dofs - 1)[0],
                                                          np.nonzero(np.arange(n) % dofs == dofs - 1)[0]]),
        "RCM of the nodes, pressure last": np.concatenate([(rcm_n[:, None] * dofs + np.arange(dofs - 1)[None, :]).ravel(),
                                                          rcm_n * dofs + dofs - 1]),
        "reversed": np.arange(n)[::-1],
    }
    if ILUT:
        ilut_test("as is", S, rhs)
    for nm, pm in orders.items():
        Sp = S[pm][:, pm].tocsr()
        ilu_test(nm, Sp, rhs[pm], 2, perm=pm)
        if ILUT:
            ilut_test(nm, Sp, rhs[pm])
    if not len(sl):
        return
    keep = np.setdiff1d(np.arange(n), sl)
    pos = -np.ones(n, int); pos[keep] = np.arange(len(keep))
    psl = -np.ones(n, int); psl[sl] = np.arange(len(sl))
    Asl = A[sl].tocoo()
    nzm = (Asl.data != 0) & (Asl.col != sl[Asl.row])
    cnt = np.bincount(Asl.row[nzm], minlength=len(sl))
    print(f"   slave rows, stored nonzeros besides the diagonal: median {int(np.median(cnt))}, max {cnt.max()}, "
          f"rows with none {int(np.sum(cnt == 0))}")
    # a_ss u_s + sum_k a_sk u_k + sum_s' a_ss' u_s' = 0  =>  u_sl = (I - Cs)^-1 Ck u_keep (chains of slaves resolved)
    c = -Asl.data[nzm] / dg[sl[Asl.row[nzm]]]
    r, col = Asl.row[nzm], Asl.col[nzm]
    tk = pos[col] >= 0
    Ck = sp.csr_matrix((c[tk], (r[tk], pos[col[tk]])), shape=(len(sl), len(keep)))
    Cs = sp.csr_matrix((c[~tk], (r[~tk], psl[col[~tk]])), shape=(len(sl), len(sl)))
    lost = 0
    if Cs.nnz:
        T_sl = sp.csr_matrix(sla.spsolve((sp.identity(len(sl)) - Cs).tocsc(), Ck.tocsc()))
    else:
        T_sl = Ck
    print(f"   slave-to-slave links {Cs.nnz} (resolved); each slave expressed by {T_sl.nnz / max(len(sl), 1):.1f} "
          f"non-slave unknowns on average")
    T = sp.vstack([sp.identity(len(keep), format="csr"), T_sl]).tocsr()
    order = np.concatenate([keep, sl])
    Ar = (A[keep][:, order] @ T).tocsr()             # rows: the physics rows; columns: the non-slave unknowns
    dr = Ar.diagonal()
    sr = 1.0 / np.sqrt(np.maximum(np.abs(dr), 1e-300))
    Sr = (sp.diags(sr) @ Ar @ sp.diags(sr)).tocsr()
    print(f"   slaves substituted: {len(keep)} rows, {Ar.nnz} nonzeros"
          + (f" ({lost} slave-to-slave entries ignored)" if lost else ""))
    ilu_test("slaves substituted", Sr, d["b"][keep] * sr, 2)


NO_EIG = "--no-eig" in sys.argv
ILUT = "--ilut" in sys.argv                     # also Elmer-like ILUT(1e-3) (the heat solver's preconditioner)
ITS = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--its=")), 300)
TOL = next((float(a.split("=")[1]) for a in sys.argv if a.startswith("--tol=")), 1e-5)   # --tol=5e-9: the heat solve's


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for p in [a for a in sys.argv[1:] if not a.startswith("--")]:
        report(p)
