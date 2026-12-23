#!/usr/bin/env python3
"""Stale factors at region scale, from two switch dumps on the same mesh: the region (plots/global_system.py --ranks:
complete owned rows, outside held at x) of switch K2 solved with block Jacobi ILUT per rank built from the SAME
region of switch K1 (what Elmer does on ranks that do not refactorise at the switch) and built from K2's own (fresh).

    python3 plots/stale_region_test.py RUNDIR K1 K2 RANKS [--tol 1e-6] [--its 600]
"""
import glob
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import global_system as gs  # noqa: E402


def scaled(A, b):
    s = 1.0 / np.sqrt(np.maximum(np.abs(A.diagonal()), 1e-300))
    return (sp.diags(s) @ A @ sp.diags(s)).tocsr(), s * b


def blocks_of(S, owner):
    out = []
    for k in np.unique(owner):
        ix = np.nonzero(owner == k)[0]
        try:
            il = sla.spilu(S[ix][:, ix].tocsc(), drop_tol=1e-3, fill_factor=20, permc_spec="NATURAL",
                           diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        except Exception as ex:
            print(f"  rank {k}: ILUT failed ({ex})")
            il = None
        out.append((k, ix, il))
    return out


def run(S, rhs, blocks, tol, its, name):
    def M(v):
        o = np.empty_like(v)
        for _, ix, il in blocks:
            o[ix] = il.solve(v[ix]) if il is not None else v[ix]
        return o
    res = []
    AM = sla.LinearOperator(S.shape, matvec=lambda v: S @ M(v), dtype=float)
    t1 = time.time()
    try:
        y, _ = sla.gmres(AM, rhs, rtol=tol, restart=60, maxiter=int(np.ceil(its / 60)), callback=res.append,
                         callback_type="pr_norm")
    except TypeError:
        y, _ = sla.gmres(AM, rhs, tol=tol, restart=60, maxiter=int(np.ceil(its / 60)), callback=res.append,
                         callback_type="pr_norm")
    r = rhs - S @ M(y)
    print(f"  {name}: {len(res)} its{' (cap)' if len(res) >= its else ''} ({time.time() - t1:.0f} s); residual at "
          + "  ".join(f"{q}: {res[q - 1]:.1e}" for q in (10, 50, 100, 200, 400) if q <= len(res)))
    return r


def main(a):
    o = {a[i][2:]: a[i + 1] for i in range(len(a)) if a[i].startswith("--")}
    pos_ = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    rd, k1, k2, rk = pos_[0], pos_[1], pos_[2], [int(v) for v in pos_[3].split(",")]
    tol, its = float(o.get("tol", 1e-6)), int(o.get("its", 600))
    f1 = sorted(glob.glob(os.path.join(rd, f"switch{k1}_rank*.bin")))
    f2 = sorted(glob.glob(os.path.join(rd, f"switch{k2}_rank*.bin")))
    A1, b1, x1, ow1, p1 = gs.region_system(f1, rk, False, None)
    A2, b2, x2, ow2, p2 = gs.region_system(f2, rk, False, None)
    # the same rows: same owners and the same (x, y) (z moves with the free surfaces between the two solves)
    if A1.shape != A2.shape or not np.array_equal(ow1, ow2) or not np.allclose(p1[:, :2], p2[:, :2], atol=1.0):
        raise SystemExit(f"the two regions do not have the same rows (another mesh?): shapes {A1.shape} {A2.shape}, "
                         f"owners equal {np.array_equal(ow1, ow2)}, largest x/y difference "
                         f"{np.abs(p1[:, :2] - p2[:, :2]).max() if A1.shape == A2.shape else float('nan'):.3g} m")
    S1, _ = scaled(A1, b1)
    S2, rhs2 = scaled(A2, b2)
    t0 = time.time()
    B1 = blocks_of(S1, ow1)
    B2 = blocks_of(S2, ow2)
    print(f"block ILUT(1e-3) per rank of switch {k1} (stale) and of switch {k2} (fresh) ({time.time() - t0:.0f} s)")
    run(S2, rhs2, B2, tol, its, f"switch {k2} with its own factors (fresh)")
    r = run(S2, rhs2, B1, tol, its, f"switch {k2} with switch {k1}'s factors (stale)")
    # which ranks' stale factors cost: one rank at a time fresh, the rest stale (the ranks with the largest share of
    # the stale run's final residual first)
    sh = {k: float(np.sum(r[ix] ** 2)) for k, ix, _ in B1}
    tot = sum(sh.values()) or 1.0
    top = sorted(sh, key=lambda k: -sh[k])[:8]
    print("  the stale run's residual by rank: " + ", ".join(f"{k} {100 * sh[k] / tot:.1f} %" for k in top))
    X = p2[:, 0] / 1e3
    for k in top[:3]:
        ix = [b_ for b_ in B1 if b_[0] == k][0][1]
        mixed = [(kk, ixx, (il2 if kk == k else il1)) for (kk, ixx, il1), (_, _, il2) in zip(B1, B2)]
        run(S2, rhs2, mixed, tol, its, f"stale except rank {k} (x {X[ix].mean():.1f} km) fresh")


if __name__ == "__main__":
    main(sys.argv[1:])
