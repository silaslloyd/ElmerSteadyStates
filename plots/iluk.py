"""Level-of-fill ILU(k) like Elmer's CRS_IncompleteLU (fem/src/CRSMatrix.F90): the fill pattern by levels (an entry
of level > k is never created), no pivoting, natural order, a pivot with |u_ii| < AEPS replaced by 1 (Elmer: AEPS =
10 * eps * max |a|... here 1e-12 * max |a_ii|). Row-wise IKJ elimination with a sorted linked list per row; numba.

    fac = iluk(A_csr, k)          -> dict(Lp, Li, Lx, Up, Ui, Ux, replaced, nnz)
    y = ilu_solve(fac, r)
"""
import numpy as np
import scipy.sparse as sp

try:
    from numba import njit
except ImportError:                                   # correct, but 100-200 times slower without numba
    import sys
    print("iluk: numba is not installed: the factorisation runs in pure Python, 100-200 times slower. On tethys use "
          "/SCRATCH/slloyd/venv-ess/bin/python", file=sys.stderr, flush=True)
    def njit(*a, **k):
        return (lambda f: f) if not a or not callable(a[0]) else a[0]


@njit(cache=True)
def _iluk(n, ap, ai, ax, K, cap, aeps):
    Lp = np.zeros(n + 1, np.int64)
    Up = np.zeros(n + 1, np.int64)
    Li = np.empty(cap, np.int32)
    Lx = np.empty(cap, np.float64)
    Ui = np.empty(cap, np.int32)
    Ux = np.empty(cap, np.float64)
    Ul = np.empty(cap, np.int16)                      # levels of U entries
    udiag = np.zeros(n, np.int64)                     # position of u_ii in Ux
    w = np.zeros(n, np.float64)
    lev = np.zeros(n, np.int32)
    nxt = -np.ones(n + 1, np.int64)                   # sorted list: head at nxt[n]
    inrow = np.zeros(n, np.bool_)
    nl = 0
    nu = 0
    replaced = 0
    for i in range(n):
        head = n
        nxt[head] = -1
        # the row's own entries, sorted (CSR rows are sorted)
        last = head
        hasdiag = False
        for p in range(ap[i], ap[i + 1]):
            j = ai[p]
            if inrow[j]:
                w[j] += ax[p]
                continue
            inrow[j] = True
            w[j] = ax[p]
            lev[j] = 0
            nxt[last] = j
            nxt[j] = -1
            last = j
            if j == i:
                hasdiag = True
        if not hasdiag:                               # keep a diagonal slot
            prev = head
            cur = nxt[head]
            while cur != -1 and cur < i:
                prev = cur
                cur = nxt[cur]
            nxt[prev] = i
            nxt[i] = cur
            inrow[i] = True
            w[i] = 0.0
            lev[i] = 0
        j = nxt[head]
        while j != -1 and j < i:
            mult = w[j] / Ux[udiag[j]]
            w[j] = mult
            lj = lev[j]
            pos = j                                   # insertion scan starts here (columns > j)
            for q in range(udiag[j] + 1, Up[j + 1]):
                kk = Ui[q]
                nl_ = lj + Ul[q] + 1
                if inrow[kk]:
                    w[kk] -= mult * Ux[q]
                    if nl_ < lev[kk]:
                        lev[kk] = nl_
                    pos = kk
                elif nl_ <= K:
                    prev = pos
                    cur = nxt[pos]
                    while cur != -1 and cur < kk:
                        prev = cur
                        cur = nxt[cur]
                    nxt[prev] = kk
                    nxt[kk] = cur
                    inrow[kk] = True
                    w[kk] = -mult * Ux[q]
                    lev[kk] = nl_
                    pos = kk
            j = nxt[j]
        # store
        j = nxt[head]
        while j != -1:
            if j < i:
                if nl >= cap:
                    return Lp, Li, Lx, Up, Ui, Ux, -1
                Li[nl] = j
                Lx[nl] = w[j]
                nl += 1
            else:
                if nu >= cap:
                    return Lp, Li, Lx, Up, Ui, Ux, -1
                if j == i:
                    udiag[i] = nu
                    if abs(w[j]) < aeps:
                        w[j] = 1.0
                        replaced += 1
                Ui[nu] = j
                Ux[nu] = w[j]
                Ul[nu] = lev[j]
                nu += 1
            inrow[j] = False
            w[j] = 0.0
            j = nxt[j]
        Lp[i + 1] = nl
        Up[i + 1] = nu
    return Lp, Li[:nl], Lx[:nl], Up, Ui[:nu], Ux[:nu], replaced


@njit(cache=True)
def _solve(n, Lp, Li, Lx, Up, Ui, Ux, r):
    y = r.copy()
    for i in range(n):
        s = y[i]
        for p in range(Lp[i], Lp[i + 1]):
            s -= Lx[p] * y[Li[p]]
        y[i] = s
    for i in range(n - 1, -1, -1):
        s = y[i]
        d = Ux[Up[i]]                                 # the diagonal is the first U entry of the row
        for p in range(Up[i] + 1, Up[i + 1]):
            s -= Ux[p] * y[Ui[p]]
        y[i] = s / d
    return y


def iluk(A, k):
    A = sp.csr_matrix(A)
    A.sort_indices()
    n = A.shape[0]
    aeps = 1e-12 * np.abs(A.diagonal()).max()
    cap = max(4 * A.nnz, 1000)
    while True:
        Lp, Li, Lx, Up, Ui, Ux, rep = _iluk(n, A.indptr.astype(np.int64), A.indices.astype(np.int32), A.data.astype(np.float64),
                                            int(k), int(cap), aeps)
        if rep >= 0:
            break
        cap *= 2
    return dict(n=n, Lp=Lp, Li=Li, Lx=Lx, Up=Up, Ui=Ui, Ux=Ux, replaced=int(rep), nnz=int(len(Li) + len(Ui)),
                diag=Ux[Up[:-1]])


def ilu_solve(f, r):
    return _solve(f["n"], f["Lp"], f["Li"], f["Lx"], f["Up"], f["Ui"], f["Ux"], np.asarray(r, np.float64))
