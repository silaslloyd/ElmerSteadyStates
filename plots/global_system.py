#!/usr/bin/env python3
"""The whole parallel linear system put back together from every rank's dump (HEAT_DUMP=K:all, or any
"Residual Map Dump Ranks = all"; the dumps carry each row's global number and owner rank), and why its iterative
solve stalls:

  - the global matrix and right-hand side as Elmer's parallel solver sees them: each rank's local rows summed by
    global row number (a shared row is split between the ranks holding it);
  - the solution x the solve ended with (from each row's owner), and how far the ranks' copies of a shared row's x
    differ;
  - the global residual r = b - A x, plain and scaled as the solver sees it (rows and columns by 1/sqrt|a_ii|):
    its |r|/|b| (the plateau), and the rows that hold it: where, which ranks share them, and whether the ranks'
    own parts of such a row disagree in kind (one rank a lone diagonal, a Dirichlet row, another an assembled
    row), or are otherwise odd;
  - the solve itself: right-preconditioned GMRES (as GCR) to --tol with block Jacobi, an ILUT per rank on the rows
    it owns (Elmer's), against one ILUT of the whole matrix (no blocks): if the blocks stall and the whole one does
    not, the stall is between the ranks.

    python3 plots/global_system.py DIR/heat_rank*_2.bin [--tol=5e-9] [--its=300] [--no-solve] [--whole]
    python3 plots/global_system.py DIR/heat_rank*_2.bin --ranks=192,804,215 [--tol=..]   (a small region: low memory)
"""
import functools
import glob
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

print = functools.partial(print, flush=True)   # noqa: A001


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
        np.fromfile(f, np.int32, n)                   # slave flags (not set for these dumps)
        sh = np.fromfile(f, np.int32, n)
        g = np.fromfile(f, np.int32, n)
        ow = np.fromfile(f, np.int32, n)
    if len(g) != n or len(ow) != n:
        raise SystemExit(f"{path}: no global row numbers (an older dump): needs the HEAT_DUMP of 22 Dec 15:30 or later")
    rank = int(path.rsplit("_rank", 1)[1].split("_")[0])
    return dict(rank=rank, n=int(n), rows=rows - 1, cols=cols - 1, vals=vals, b=b, x=x, X=X, Y=Y, Z=Z,
                sh=sh.astype(bool), g=g.astype(np.int64) - 1, ow=ow)


def fold_local(d, gcon=None):
    """the in-place fold of elmer/GLDistance.F90 ESSFoldLinsolve on one rank's local matrix, emulated: constraint
    rows = a negative diagonal and at most 12 nonzero entries; in every other row each entry in such a column goes to
    the constraint row's master columns, within the row's stored pattern (Elmer's, zeros included); entries whose
    masters are not all in the pattern are left (counted). Returns (vals, b, moved, missed, constraint rows)."""
    n, rows, cols = d["n"], d["rows"], d["cols"]
    vals, b = d["vals"].copy(), d["b"].copy()
    diag = np.full(n, -1, np.int64)
    r_ = np.repeat(np.arange(n), np.diff(rows))
    dmask = cols == r_
    diag[r_[dmask]] = np.nonzero(dmask)[0]
    nzc = np.bincount(r_[vals != 0], minlength=n)
    dv = np.where(diag >= 0, vals[np.maximum(diag, 0)], 0.0)
    con = (dv < 0) & (nzc <= 12) & (nzc > 1)
    if gcon is not None:                          # only the rows of real slave nodes (as the projector in Fortran)
        con &= gcon[d["g"]]
    if "--fold-shared" not in sys.argv:           # slaves shared with another rank: their local row may be only a part
        con &= ~d["sh"]                           # of the global one (left unfolded: exact)
    moved = missed = 0
    for q in range(n):
        if con[q]:
            continue
        a0, a1 = rows[q], rows[q + 1]
        cq = cols[a0:a1]
        for L in range(a0, a1):
            k = cols[L]
            if not con[k] or vals[L] == 0:
                continue
            c = vals[L]
            k0, k1 = rows[k], rows[k + 1]
            ms = [(cols[t], vals[t]) for t in range(k0, k1) if cols[t] != k and vals[t] != 0]
            posn = [np.searchsorted(cq, m) for m, _ in ms]
            if not all(p_ < len(cq) and cq[p_] == m for p_, (m, _) in zip(posn, ms)):
                missed += 1
                continue
            akk = vals[diag[k]]
            for p_, (m, w) in zip(posn, ms):
                vals[a0 + p_] -= c * w / akk
            b[q] -= c * b[k] / akk
            vals[L] = 0.0
            moved += 1
    return vals, b, moved, missed, int(con.sum())


def global_constraints(files):
    """the global constraint (periodic slave) rows, as Elmer's projector names them: rows whose summed diagonal is
    negative and whose largest local part has at most 12 nonzero entries"""
    gd, gn, N = {}, {}, 0
    parts = []
    for f in files:
        d = read(f)
        n = d["n"]
        r_ = np.repeat(np.arange(n), np.diff(d["rows"]))
        dm = d["cols"] == r_
        dv = np.zeros(n); dv[r_[dm]] = d["vals"][dm]
        nz = np.bincount(r_[d["vals"] != 0], minlength=n)
        parts.append((d["g"], dv, nz))
        N = max(N, int(d["g"].max()) + 1)
    D = np.zeros(N); M = np.zeros(N, np.int64)
    for g, dv, nz in parts:
        np.add.at(D, g, dv); np.maximum.at(M, g, nz)
    con = (D < 0) & (M <= 12) & (M > 1)
    print(f"global constraint rows (summed diagonal < 0, <= 12 entries): {int(con.sum())}")
    return con


def region(files, ranks, tol, its):
    """--ranks R1,R2,..: only the rows those ranks own (complete: every rank's part of them summed; the right-hand
    side the owner's, Elmer's convention), every value outside held at the solve's x (moved to the right-hand side):
    a small system with the same seam rows, solved as is and with the slaves folded out. Memory: a few hundred MB."""
    t0 = time.time()
    R, C, V, xs = [], [], [], {}
    bo, own, posd = {}, {}, {}
    N = 0
    floc = "--fold-local" in sys.argv
    gcon = global_constraints(files) if floc else None
    if "--fold-shape" in sys.argv:                  # job 32853's rule (the row's shape alone): for comparison
        gcon = None
        print("constraint rows by the local row's shape alone (job 32853's rule)")
    out = {}
    for mode in ((False, True) if floc else (False,)):
        out[mode] = region_system(files, ranks, mode, gcon)
    if floc:
        (A0, b0, x0, ow0, p0), (A1, b1, x1, ow1, p1) = out[False], out[True]
        t1 = time.time()
        u0 = sla.spsolve(A0.tocsc(), b0)
        u1 = sla.spsolve(A1.tocsc(), b1)
        dd = np.abs(u1 - u0)
        print(f"exact solutions of the region, as is and folded: largest difference {dd.max():.3e} K (T range "
              f"{u0.min():.2f} .. {u0.max():.2f}), at ({p0[np.argmax(dd), 0] / 1e3:.2f} km, {p0[np.argmax(dd), 1] / 1e3:.2f} km, "
              f"{p0[np.argmax(dd), 2]:.0f} m) ({time.time() - t1:.0f} s)  <- must be ~0: the fold an exact rewrite")
        def sres(A_, b_, u_):
            s_ = 1.0 / np.sqrt(np.maximum(np.abs(A_.diagonal()), 1e-300))
            return np.linalg.norm(s_ * (b_ - A_ @ u_)) / np.linalg.norm(s_ * b_)
        print(f"  cross-check (scaled |r|/|b|): as-is solution in the as-is system {sres(A0, b0, u0):.2e}, in the folded "
              f"{sres(A1, b1, u0):.2e}; folded solution in the folded system {sres(A1, b1, u1):.2e}, in the as-is "
              f"{sres(A0, b0, u1):.2e}  (all ~1e-12: the fold exact, the difference the direct solver's error)")
        for nm, (A_, b_, x_, ow_, p_) in (("as is", out[False]), ("folded in place", out[True])):
            print(f"== solve: {nm}")
            solve_tests(A_, b_, ow_, tol, its)
        return
    A, b, x, owner, pos = out[False]
    yy = pos[:, 1]
    W = 65000.0 if (yy.max() - yy.min()) < 60000 else float(yy.max() - yy.min())
    side1 = yy > yy.min() + W - 1000.0
    print("== solve: as is")
    solve_tests(A, b, owner, tol, its)
    Ar, br, ow2 = fold(A, b, x, owner, side1, pos)
    print("== solve: slaves folded out")
    solve_tests(Ar, br, ow2, tol, its)


def region_system(files, ranks, floc, gcon):
    t0 = time.time()
    R, C, V, xs = [], [], [], {}
    bo, own, posd = {}, {}, {}
    N = 0
    tot = [0, 0, 0]
    for f in files:
        d = read(f)
        if floc and np.isin(d["ow"], ranks).any():
            d["vals"], d["b"], mv, ms, nc = fold_local(d, gcon)
            tot[0] += mv; tot[1] += ms; tot[2] += nc
        N = max(N, int(d["g"].max()) + 1)
        mine = d["ow"] == d["rank"]
        for gi, xv in zip(d["g"][mine], d["x"][mine]):
            xs[int(gi)] = xv
        insel = np.isin(d["ow"], ranks)            # rows owned by the region's ranks (this rank's part of them)
        if insel.any():
            r_ = np.repeat(np.arange(d["n"]), np.diff(d["rows"]))
            m = insel[r_] & (d["vals"] != 0)
            R.append(d["g"][r_][m]); C.append(d["g"][d["cols"]][m]); V.append(d["vals"][m])
            sel = insel & mine
            for gi, bv, ow, px, py, pz in zip(d["g"][sel], d["b"][sel], d["ow"][sel], d["X"][sel], d["Y"][sel], d["Z"][sel]):
                bo[int(gi)] = bv; own[int(gi)] = ow; posd[int(gi)] = (px, py, pz)
    R, C, V = np.concatenate(R), np.concatenate(C), np.concatenate(V)
    rows = np.array(sorted(bo))
    ri = -np.ones(N, np.int64); ri[rows] = np.arange(len(rows))
    inside = ri[C] >= 0
    xg = np.full(N, np.nan)
    kk = np.fromiter(xs.keys(), np.int64); xg[kk] = np.fromiter(xs.values(), float)
    n = len(rows)
    A = sp.csr_matrix((V[inside], (ri[R[inside]], ri[C[inside]])), shape=(n, n)); A.sum_duplicates()
    bnd = sp.csr_matrix((V[~inside], (ri[R[~inside]], C[~inside])), shape=(n, N)); bnd.sum_duplicates()
    b = np.array([bo[g] for g in rows]) - bnd @ np.nan_to_num(xg)
    x = xg[rows]
    owner = np.array([own[g] for g in rows], np.int32)
    pos = np.array([posd[g] for g in rows])
    if floc:
        print(f"in-place fold on the local matrices (as ESSFoldLinsolve): {tot[2]} constraint rows, {tot[0]} entries moved, "
              f"{tot[1]} left (a master not in the row's pattern)")
    print(f"region{' (folded in place)' if floc else ''}: ranks {','.join(map(str, ranks))}: {n} rows, {A.nnz} nonzeros, "
          f"{bnd.nnz} couplings to outside (held at x) ({time.time() - t0:.0f} s)")
    dg = A.diagonal()
    s_ = 1.0 / np.sqrt(np.maximum(np.abs(dg), 1e-300))
    print(f"  the solve's x in the region: scaled |r|/|b| {np.linalg.norm(s_ * (b - A @ x)) / np.linalg.norm(s_ * b):.3e}; "
          f"negative diagonals {int(np.sum(dg < 0))}")
    return A, b, x, owner, pos


def main():
    files = sorted(a for a in sys.argv[1:] if not a.startswith("--"))
    rk = next((a.split("=")[1] for a in sys.argv if a.startswith("--ranks=")), None)
    if rk:
        tol = next((float(a.split("=")[1]) for a in sys.argv if a.startswith("--tol=")), 5e-9)
        its = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--its=")), 300)
        region(files, [int(v) for v in rk.split(",")], tol, its)
        return
    if not files:
        raise SystemExit(__doc__)
    tol = next((float(a.split("=")[1]) for a in sys.argv if a.startswith("--tol=")), 5e-9)
    its = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--its=")), 300)
    t0 = time.time()
    D = [read(f) for f in files]
    N = int(max(d["g"].max() for d in D)) + 1
    print(f"{len(D)} ranks, {N} global rows, {sum(len(d['vals']) for d in D)} local nonzeros ({time.time() - t0:.0f} s)")

    # the global system: local rows summed by global number
    R, C, V = [], [], []
    Ro, Co, Vo = [], [], []                          # the owner's local rows only
    bown = np.zeros(N)
    bg = np.zeros(N)
    nrank = np.zeros(N, np.int32)                    # ranks holding each row
    xg = np.full(N, np.nan)
    xmin = np.full(N, np.inf)
    xmax = np.full(N, -np.inf)
    owner = np.full(N, -1, np.int32)
    pos = np.zeros((N, 3))
    lone = np.zeros(N, np.int32)                     # ranks whose part of the row is a lone diagonal (Dirichlet-like)
    for d in D:
        n = d["n"]
        r_ = np.repeat(np.arange(n), np.diff(d["rows"]))
        R.append(d["g"][r_]); C.append(d["g"][d["cols"]]); V.append(d["vals"])
        om = (d["ow"] == d["rank"])[r_]
        Ro.append(d["g"][r_][om]); Co.append(d["g"][d["cols"]][om]); Vo.append(d["vals"][om])
        mine0 = d["ow"] == d["rank"]
        bown[d["g"][mine0]] = d["b"][mine0]
        np.add.at(bg, d["g"], d["b"])
        np.add.at(nrank, d["g"], 1)
        np.minimum.at(xmin, d["g"], d["x"]); np.maximum.at(xmax, d["g"], d["x"])
        mine = d["ow"] == d["rank"]
        xg[d["g"][mine]] = d["x"][mine]
        owner[d["g"][mine]] = d["rank"]
        pos[d["g"], 0], pos[d["g"], 1], pos[d["g"], 2] = d["X"], d["Y"], d["Z"]
        A_ = sp.csr_matrix((d["vals"], d["cols"], d["rows"]), shape=(n, n))
        off = np.asarray(abs(A_).sum(axis=1)).ravel() - np.abs(A_.diagonal())
        ld = off <= 1e-12 * np.maximum(np.abs(A_.diagonal()), 1e-300)
        np.add.at(lone, d["g"][ld], 1)
    A = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(N, N))
    del R, C, V
    A.sum_duplicates()
    A.eliminate_zeros()                              # Elmer keeps zero entries in its rows: real entries only
    miss = np.isnan(xg)
    if miss.any():
        print(f"  {int(miss.sum())} rows without their owner's dump: x from another rank")
        xg[miss] = xmin[miss]
    print(f"global matrix: {A.nnz} nonzeros ({time.time() - t0:.0f} s); rows held by 1/2/3/4+ ranks: "
          + " / ".join(str(int(np.sum(nrank == k))) for k in (1, 2, 3)) + f" / {int(np.sum(nrank >= 4))}")
    dx = xmax - xmin
    print(f"ranks' copies of x on shared rows: largest difference {np.nanmax(dx[nrank > 1]):.3e} "
          f"(x range {np.nanmin(xg):.4g} .. {np.nanmax(xg):.4g})")
    mixed = (lone > 0) & (lone < nrank)
    print(f"rows a lone diagonal on some ranks and assembled on others (mixed Dirichlet): {int(mixed.sum())}; "
          f"lone on all ranks: {int(np.sum((lone > 0) & (lone == nrank)))}")

    Ao = sp.csr_matrix((np.concatenate(Vo), (np.concatenate(Ro), np.concatenate(Co))), shape=(N, N))
    del Ro, Co, Vo
    Ao.sum_duplicates()
    Ao.eliminate_zeros()
    # which convention is Elmer's: the one whose residual of the solve's x is at the solver's level (~1e-7)
    print("conventions for a shared row (the solve's x should leave ~1e-7 in Elmer's):")
    best = None
    for nm, M_, b_ in (("rows summed, b summed", A, bg), ("rows summed, b the owner's", A, bown),
                       ("the owner's row and b", Ao, bown), ("the owner's row, b summed", Ao, bg)):
        d_ = M_.diagonal()
        s_ = 1.0 / np.sqrt(np.maximum(np.abs(d_), 1e-300))
        rr = b_ - M_ @ xg
        v = np.linalg.norm(s_ * rr) / max(np.linalg.norm(s_ * b_), 1e-300)
        print(f"  {nm}: scaled |r|/|b| {v:.3e}, plain {np.linalg.norm(rr) / max(np.linalg.norm(b_), 1e-300):.3e}")
        if best is None or v < best[0]:
            best = (v, nm, M_, b_)
    print(f"  -> {best[1]} (used below)")
    A, bg = best[2], best[3]
    del Ao, best
    dg = A.diagonal()
    zero_d = np.abs(dg) == 0
    neg = dg < 0
    W = float(np.nanmax(pos[:, 1]) - np.nanmin(pos[:, 1]))
    y0 = np.nanmin(pos[:, 1])
    side0 = pos[:, 1] < y0 + 1000.0                  # within 1 km of side y = 0 (jagged: +-0.5 km)
    side1 = pos[:, 1] > y0 + W - 1000.0              # within 1 km of side y = W
    mid = ~side0 & ~side1
    rs0 = (bg - A @ xg) / np.sqrt(np.maximum(np.abs(dg), 1e-300))
    w0 = rs0 ** 2
    print(f"by band (strip width {W / 1e3:.2f} km): rows / negative diagonals / scaled |r|^2 share")
    for nm, m in (("side y = 0 (1 km)", side0), ("side y = W (1 km)", side1), ("interior", mid)):
        print(f"  {nm}: {int(m.sum())} / {int(np.sum(neg & m))} / {w0[m].sum() / max(w0.sum(), 1e-300):.3f}")
    # what the worst rows couple to: their columns' sides
    print("  the worst rows' couplings (columns on side y = 0 / interior / side y = W; the row's own entries):")
    for i in np.argsort(-np.abs(rs0))[:4]:
        cols = A.indices[A.indptr[i]:A.indptr[i + 1]]
        vals = A.data[A.indptr[i]:A.indptr[i + 1]]
        far = side1[cols]
        print(f"    row {i} ({pos[i, 0] / 1e3:.2f} km, {pos[i, 1] / 1e3:.2f} km, {pos[i, 2]:.0f} m), diag {dg[i]:.4g}: columns "
              f"{int(side0[cols].sum())} / {int(mid[cols].sum())} / {int(far.sum())}; sum of entries to side W "
              f"{vals[far].sum():.4g}, to the rest {vals[~far & (cols != i)].sum():.4g}")
    if neg.any():
        z = pos[neg, 2]
        print(f"negative diagonals: {int(neg.sum())}; z {z.min():.0f} .. {z.max():.0f} m (median {np.median(z):.0f}); "
              f"on shared rows {int(np.sum(neg & (nrank > 1)))}; lone-diagonal rows among them {int(np.sum(neg & (lone > 0)))}")
        for i in np.nonzero(neg)[0][np.argsort(dg[neg])[:3]]:
            cols = A.indices[A.indptr[i]:A.indptr[i + 1]]
            vals = A.data[A.indptr[i]:A.indptr[i + 1]]
            print(f"    row {i}: ({pos[i, 0] / 1e3:.2f} km, {pos[i, 1] / 1e3:.2f} km, {pos[i, 2]:.0f} m), {nrank[i]} rank(s): diag "
                  f"{dg[i]:.4g}, b {bg[i]:.4g}, x {xg[i]:.5g}, off-diagonal sum {vals[cols != i].sum():.4g} "
                  f"(abs {np.abs(vals[cols != i]).sum():.4g})")
    print(f"zero diagonals: {int(zero_d.sum())}; negative: {int(np.sum(dg < 0))}")
    s = 1.0 / np.sqrt(np.maximum(np.abs(dg), 1e-300))
    r = bg - A @ xg
    rs, bs = s * r, s * bg
    print(f"global residual of the solve's x: |r|/|b| {np.linalg.norm(r) / np.linalg.norm(bg):.3e}, scaled (as the "
          f"solver sees it) {np.linalg.norm(rs) / np.linalg.norm(bs):.3e}")
    w = rs ** 2
    tot = w.sum()
    for nm, m in (("held by 1 rank", nrank == 1), ("shared", nrank > 1), ("mixed Dirichlet", mixed),
                  ("lone diagonal everywhere", (lone > 0) & (lone == nrank))):
        print(f"  scaled |r|^2 share on rows {nm}: {w[m].sum() / max(tot, 1e-300):.3f} ({int(m.sum())} rows)")
    print("  largest scaled residuals:")
    for i in np.argsort(-np.abs(rs))[:12]:
        cols = A.indices[A.indptr[i]:A.indptr[i + 1]]
        print(f"    row {i}: ({pos[i, 0] / 1e3:.2f} km, {pos[i, 1] / 1e3:.2f} km, {pos[i, 2]:.0f} m), owner {owner[i]}, "
              f"{nrank[i]} rank(s), lone on {lone[i]}; scaled r {rs[i]:.3e}, diag {dg[i]:.4g}, b {bg[i]:.4g}, "
              f"x {xg[i]:.6g} (ranks' copies differ by {dx[i]:.2e}), {len(cols)} entries")
    # by rank: who owns the residual
    if (owner >= 0).all():
        byr = np.bincount(owner, weights=w, minlength=owner.max() + 1)
        top = np.argsort(-byr)[:6]
        print("  scaled |r|^2 by owner rank: " + ", ".join(f"{k} {byr[k] / tot:.3f}" for k in top))

    if "--no-solve" in sys.argv:
        return
    systems = [("as is", A, bg, owner)]
    if "--fold" in sys.argv:
        systems.append(("slaves folded out",) + fold(A, bg, xg, owner, side1, pos))
    for nm, A_, b_, own_ in systems:
        print(f"== solve: {nm}")
        solve_tests(A_, b_, own_, tol, its)


def fold(A, b, x, owner, side1, pos):
    """the periodic slaves substituted out: a slave's constraint row (on side W: a negative diagonal, a few entries
    to its masters) a_ss u_s + sum a_sm u_m = 0 gives u_s = -sum a_sm u_m / a_ss; every row's slave columns go to the
    masters' columns and the constraint rows are dropped (an exact rewrite of the system)"""
    t1 = time.time()
    dg = A.diagonal()
    ln = np.diff(A.indptr)
    cand = side1 & (dg < 0)
    sl = np.nonzero(cand & (ln <= 12))[0]
    print(f"fold: {len(sl)} slave constraint rows (side W, negative diagonal, <= 12 nonzero entries); side-W negative "
          f"diagonals with more entries: {int(np.sum(cand & (ln > 12)))} (entries median "
          f"{int(np.median(ln[cand])) if cand.any() else 0})")
    N = A.shape[0]
    keep = np.setdiff1d(np.arange(N), sl)
    pk = -np.ones(N, np.int64); pk[keep] = np.arange(len(keep))
    ps = -np.ones(N, np.int64); ps[sl] = np.arange(len(sl))
    As = A[sl].tocoo()
    nd = As.col != sl[As.row]
    c = -As.data[nd] / dg[sl[As.row[nd]]]
    r_, col_ = As.row[nd], As.col[nd]
    tk = pk[col_] >= 0
    Ck = sp.csr_matrix((c[tk], (r_[tk], pk[col_[tk]])), shape=(len(sl), len(keep)))
    Cs = sp.csr_matrix((c[~tk], (r_[~tk], ps[col_[~tk]])), shape=(len(sl), len(sl)))
    Tsl = sp.csr_matrix(sla.spsolve((sp.identity(len(sl)) - Cs).tocsc(), Ck.tocsc())) if Cs.nnz else Ck
    print(f"  slave-to-slave links {Cs.nnz}; each slave by {Tsl.nnz / max(len(sl), 1):.1f} unknowns")
    T = sp.vstack([sp.identity(len(keep), format="csr"), Tsl]).tocsr()
    order = np.concatenate([keep, sl])
    Ar = (A[keep][:, order] @ T).tocsr()
    br = b[keep]
    xr = x[keep]
    d2 = Ar.diagonal()
    s2 = 1.0 / np.sqrt(np.maximum(np.abs(d2), 1e-300))
    rr = s2 * (br - Ar @ xr)
    print(f"  folded: {Ar.shape[0]} rows, {Ar.nnz} nonzeros ({time.time() - t1:.0f} s); negative diagonals "
          f"{int(np.sum(d2 < 0))}; the solve's x there: scaled |r|/|b| {np.linalg.norm(rr) / np.linalg.norm(s2 * br):.3e}")
    return Ar, br, owner[keep]


def solve_tests(A, bg, owner, tol, its):
    dg = A.diagonal()
    s = 1.0 / np.sqrt(np.maximum(np.abs(dg), 1e-300))
    S = (sp.diags(s) @ A @ sp.diags(s)).tocsr()
    rhs = s * bg

    def gmres(Minv, name):
        res = []
        AM = sla.LinearOperator(S.shape, matvec=lambda v: S @ Minv(v), dtype=float)
        t1 = time.time()
        rst = min(its, 60)                            # restarted (the Krylov basis of millions of rows: memory)
        mi = int(np.ceil(its / rst))
        try:
            y, _ = sla.gmres(AM, rhs, rtol=tol, restart=rst, maxiter=mi, callback=res.append, callback_type="pr_norm")
        except TypeError:
            y, _ = sla.gmres(AM, rhs, tol=tol, restart=rst, maxiter=mi, callback=res.append, callback_type="pr_norm")
        xs = Minv(y)
        tr = np.linalg.norm(rhs - S @ xs) / np.linalg.norm(rhs)
        marks = "  ".join(f"{q}: {res[q - 1]:.1e}" for q in (10, 50, 100, 200, 300, 500) if q <= len(res))
        print(f"  {name}: {len(res)} its{' (cap)' if len(res) >= its else ' (converged)'}, true scaled |r|/|b| {tr:.2e} "
              f"({time.time() - t1:.0f} s); residual at {marks}")

    # block Jacobi: one ILUT per owner rank on its owned rows and columns (Elmer's InsideMatrix)
    blocks = []
    t1 = time.time()
    for k in np.unique(owner):
        ix = np.nonzero(owner == k)[0]
        try:
            il = sla.spilu(S[ix][:, ix].tocsc(), drop_tol=1e-3, fill_factor=20, permc_spec="NATURAL",
                           diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        except Exception as ex:
            print(f"  rank {k}: ILUT failed ({ex})")
            il = None
        blocks.append((ix, il))
    print(f"block ILUT(1e-3) on {len(blocks)} ranks ({time.time() - t1:.0f} s)")

    def bj(v):
        out = np.empty_like(v)
        for ix, il in blocks:
            out[ix] = il.solve(v[ix]) if il is not None else v[ix]
        return out
    gmres(bj, "block Jacobi ILUT (Elmer's set-up)")
    if "--whole" not in sys.argv:                 # one ILUT of millions of rows: minutes and many GB
        print("  (one ILUT of the whole matrix: --whole)")
        return
    try:
        t1 = time.time()
        ilg = sla.spilu(S.tocsc(), drop_tol=1e-3, fill_factor=20, permc_spec="NATURAL", diag_pivot_thresh=0.0,
                        options=dict(SymmetricMode=True))
        print(f"whole-matrix ILUT(1e-3) ({time.time() - t1:.0f} s)")
        gmres(ilg.solve, "one ILUT of the whole matrix")
    except Exception as ex:
        print(f"  whole-matrix ILUT: failed ({type(ex).__name__}: {ex})")


if __name__ == "__main__":
    main()
