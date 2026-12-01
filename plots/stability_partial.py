#!/usr/bin/env python3
"""Eigenmodes of a stability run that has not finished: the Ritz vectors of its checkpoint arnoldi.npz written as stability-style files
that plots/plot_state.py shows (it plots stability.npz files: the mode's basal temperature and surface, its temperature field and
velocities; the real part, normalised to max |T'| = 1).

    python3 plots/stability_partial.py STATE.npz [FOLDER] [--modes 0 2 3] [--T 5000]

STATE.npz   the state the stability job linearised at (its STATE=)
FOLDER      the stability folder with arnoldi.npz (default: the newest work/gl_ssa_gl*/stability/*/)
--modes     Ritz indices (0 = the largest |mu|; 0 and 1 are one complex pair), default 0 2 3
--T         the map time in yr (default 5000 = dt 50 x 100 steps) for sigma = ln(mu) / T

Writes FOLDER/partial_mode<i>.npz for each mode (one mode per file, as plot_state.py shows mode 0 of a file). Then:
    python3 plots/plot_state.py FOLDER/partial_mode0.npz        (writes FOLDER/partial_mode0_mode0.html)
A Ritz vector that is not converged (res column) is only a rough picture of the mode.
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ess.linalg import ArnoldiState, ritz  # noqa: E402
from ess.statefile import load_state  # noqa: E402


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    modes, T, pos = [0, 2, 3], 5000.0, []
    i = 0
    while i < len(a):
        if a[i] == "--modes":
            i += 1
            modes = []
            while i < len(a) and not a[i].startswith("--"):
                modes.append(int(a[i]))
                i += 1
        elif a[i] == "--T":
            T = float(a[i + 1])
            i += 2
        else:
            pos.append(a[i])
            i += 1
    state = pos[0]
    if len(pos) > 1:
        folder = pos[1]
    else:
        c = glob.glob("work/gl_ssa_gl*/stability/*/arnoldi.npz")
        if not c:
            sys.exit("no work/gl_ssa_gl*/stability/*/arnoldi.npz (run from the repo root on tethys)")
        folder = os.path.dirname(max(c, key=os.path.getmtime))
    with np.load(os.path.join(folder, "arnoldi.npz")) as z:
        st = ArnoldiState(np.array(z["V"]), np.array(z["H"]), int(z["k"]))
    mu, X, res = ritz(st)
    saved = load_state(state)
    s = saved.layout.scale_vector()
    if X.shape[0] != len(s):
        sys.exit(f"the checkpoint's vectors have {X.shape[0]} entries, the state's layout {len(s)}: not the state this run linearised at")
    print(f"{folder}: {st.k} Arnoldi steps, {len(mu)} Ritz values")
    for m in modes:
        if m >= len(mu):
            print(f"mode {m}: only {len(mu)} Ritz values, skipped")
            continue
        d = saved.layout.to_npz_dict()
        sigma = np.log(mu[m:m + 1].astype(complex)) / T
        d.update(mu=mu[m:m + 1], sigma=sigma, residual=res[m:m + 1], converged=np.array([res[m] <= 1e-3 * abs(mu[m])]),
                 vectors=(X[:, m] * s)[:, None], x=saved.x, p=saved.p, T=T)
        for k_, (g, v) in saved.frozen.items():
            d[f"frozen_gids::{k_}"] = g
            d[f"frozen_vals::{k_}"] = v
        for k_, (g, v) in saved.diag.items():
            d[f"diag_gids::{k_}"] = g
            d[f"diag_vals::{k_}"] = v
        out = os.path.join(folder, f"partial_mode{m}.npz")
        np.savez(out, **d)
        print(f"mode {m}: |mu| {abs(mu[m]):.6f}  sigma {sigma[0].real:+.3e} {sigma[0].imag:+.3e}i  res {res[m]:.1e}"
              f"{'' if res[m] <= 1e-3 * abs(mu[m]) else '  (not converged)'}  -> {out}")


if __name__ == "__main__":
    main()
