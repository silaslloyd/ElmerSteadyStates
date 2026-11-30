#!/usr/bin/env python3
"""Which Arnoldi runs have complex Ritz values: every state folder under work/gl_ssa_gl549/stability/ (or the folders given), from its checkpoint
arnoldi.npz (the finished and the running ones), all the Ritz pairs. Per folder: Tsurf (from stability.npz when it exists), the Arnoldi steps done, the
leading |mu|, and every complex pair (the one with positive imaginary part): mu, |mu|, the period 2 pi T / |arg mu| (T = the map time, 5000 yr unless
stability.npz says otherwise; a period shorter than 2 T is aliased), the residual and whether it is converged (residual <= 1e-3 |mu|).
    python3 plots/stability_complex.py [FOLDER ...]
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ess.linalg import ArnoldiState, ritz  # noqa: E402

TOL_IM = 1e-8          # |Im mu| / |mu| below this: real


def one(folder):
    ck = os.path.join(folder, "arnoldi.npz")
    if not os.path.exists(ck):
        return
    with np.load(ck) as z:
        st = ArnoldiState(np.array(z["V"]), np.array(z["H"]), int(z["k"]))
    T, tsurf, nsaved = 5000.0, None, None
    base = os.path.join(folder, "stability.npz")
    if os.path.exists(base):
        with np.load(base) as zb:
            if "dt" in zb.files and "n_steps" in zb.files:
                T = float(zb["dt"]) * int(zb["n_steps"])
            if "p" in zb.files:
                tsurf = float(zb["p"])
    mu, _, res = ritz(st)
    mu = np.asarray(mu)
    aw = np.abs(mu)
    cx = [i for i in range(len(mu)) if abs(mu[i].imag) > TOL_IM * max(aw[i], 1e-300) and mu[i].imag > 0]
    lead = f"leading |mu| {aw[0]:.4f} (res {res[0]:.1e})" if len(mu) else "no Ritz values yet"
    print(f"{os.path.basename(folder.rstrip('/'))}: " + (f"Tsurf {tsurf:.2f} K, " if tsurf is not None else "") +
          f"{st.k} Arnoldi steps, {len(mu)} Ritz values, {lead}, " + (f"{len(cx)} complex pair(s)" if cx else "no complex values"))
    for i in cx:
        per = 2 * np.pi * T / abs(np.angle(mu[i]))
        conv = res[i] <= 1e-3 * aw[i]
        print(f"    mode {i}: mu = {mu[i].real:+.5f}{mu[i].imag:+.5f}j  |mu| {aw[i]:.4f}  period {per:,.0f} yr{' (aliased)' if per < 2 * T else ''}  "
              f"res {res[i]:.1e}  {'converged' if conv else 'not converged'}")


def main():
    folders = sys.argv[1:] or sorted(glob.glob("work/gl_ssa_gl549/stability/state_*"))
    for f in folders:
        one(f)


if __name__ == "__main__":
    main()
