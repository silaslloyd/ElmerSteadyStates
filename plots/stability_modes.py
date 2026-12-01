#!/usr/bin/env python3
"""Every Ritz value of an Arnoldi stability run, from its checkpoint arnoldi.npz (running or finished), real and complex.

    python3 plots/stability_modes.py                 # the newest stability folder under work/gl_ssa_gl*/stability/
    python3 plots/stability_modes.py FOLDER [T]      # a given folder; T = the map time in yr (default 5000, or from stability.npz)

One row per Ritz value, largest |mu| first: |mu|, arg(mu), sigma = ln|mu| / T (1/yr, > 0 unstable), the period 2 pi T / |arg mu|
(a period shorter than 2 T is aliased), the residual and whether it is converged (residual <= 1e-3 |mu|).
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ess.linalg import ArnoldiState, ritz  # noqa: E402


def newest():
    c = glob.glob("work/gl_ssa_gl*/stability/*/arnoldi.npz")
    if not c:
        sys.exit("no work/gl_ssa_gl*/stability/*/arnoldi.npz here (run from the repo root on tethys)")
    return os.path.dirname(max(c, key=os.path.getmtime))


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else newest()
    T = float(sys.argv[2]) if len(sys.argv) > 2 else 5000.0
    ck = os.path.join(folder, "arnoldi.npz")
    if not os.path.exists(ck):
        sys.exit(f"no {ck}")
    base = os.path.join(folder, "stability.npz")
    if len(sys.argv) <= 2 and os.path.exists(base):
        with np.load(base) as zb:
            if "dt" in zb.files and "n_steps" in zb.files:
                T = float(zb["dt"]) * int(zb["n_steps"])
    with np.load(ck) as z:
        st = ArnoldiState(np.array(z["V"]), np.array(z["H"]), int(z["k"]))
    mu, _, res = ritz(st)
    print(f"{folder}\nArnoldi steps done k = {st.k}, map time T = {T:g} yr, {len(mu)} Ritz values")
    print(f"{'#':>3} {'|mu|':>12} {'arg(mu)':>10} {'sigma (1/yr)':>13} {'period (yr)':>12} {'res':>9} {'conv':>5}  type")
    for i, (m, r) in enumerate(zip(mu, res)):
        a = abs(m)
        arg = np.angle(m)
        sig = np.log(a) / T if a > 0 else float("-inf")
        cplx = abs(m.imag) > 1e-8 * a
        per = 2 * np.pi * T / abs(arg) if cplx else float("inf")
        ok = "yes" if r <= 1e-3 * a else "no"
        kind = ("complex" if cplx else "real") + (" UNSTABLE" if a > 1 else "")
        print(f"{i:>3} {a:>12.6f} {arg:>10.4f} {sig:>13.3e} {per:>12.4g} {r:>9.1e} {ok:>5}  {kind}")


if __name__ == "__main__":
    main()
