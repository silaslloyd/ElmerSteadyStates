#!/usr/bin/env python3
"""All the Ritz pairs of a finished (or running) `ess stability` run, not only the first nev = 10 it saves: the Krylov basis and the Hessenberg matrix
are in the checkpoint arnoldi.npz, so the Ritz values, vectors and residuals of every step come out without a single model run (as ess.linalg.ritz and
ess/stability.py do for the first 10). Writes stability_all.npz beside stability.npz: a copy of it with mu, sigma, sigma_be, residual, converged and
vectors replaced by the first N pairs (default 20), for plots/plot_modes_2d.py and plots/stability_modes.py.
    python3 plots/stability_all_modes.py work/gl_ssa_gl549/stability/state_05239 [--modes 20]
    python3 plots/stability_all_modes.py FOLDER --state STATE.npz [--modes 20] [--dt 50 --n-steps 100]     (a run still going: no stability.npz yet;
        the layout, coordinates and Tsurf come from the state the job linearised at, the map time from --dt x --n-steps = [stability_map])
The first nev pairs are compared with the ones in stability.npz (a check that the reconstruction is the same: the printed differences should be ~0).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ess.linalg import ArnoldiState, ritz  # noqa: E402
from ess.statefile import StateLayout, load_state  # noqa: E402


def build(folder, nmodes=20, tol=1e-3, state=None, dt=50.0, n_steps=100):
    ck = os.path.join(folder, "arnoldi.npz")
    base = os.path.join(folder, "stability.npz")
    with np.load(ck) as z:
        st = ArnoldiState(np.array(z["V"]), np.array(z["H"]), int(z["k"]))
    if os.path.exists(base):
        zb = np.load(base)
        d = {k: zb[k] for k in zb.files}
        lay = StateLayout.from_npz(zb)
    else:
        if not state:
            raise SystemExit(f"no {base} (the run has not finished): give the state it linearised at, --state STATE.npz")
        sv = load_state(state)
        lay = sv.layout
        d = lay.to_npz_dict()
        d.update(x=sv.x, p=sv.p, dt=dt, n_steps=n_steps)
        for k_, (g, v) in sv.frozen.items():
            d[f"frozen_gids::{k_}"] = g
            d[f"frozen_vals::{k_}"] = v
        for k_, (g, v) in sv.diag.items():
            d[f"diag_gids::{k_}"] = g
            d[f"diag_vals::{k_}"] = v
        zb = None
    mu, X, res = ritz(st)
    n = min(nmodes, len(mu))
    mu, X, res = mu[:n], X[:, :n], res[:n]
    T, steps, dt = float(d["dt"]) * int(d["n_steps"]), int(d["n_steps"]), float(d["dt"])
    s = lay.scale_vector()
    if X.shape[0] != len(s):
        raise SystemExit(f"the checkpoint's vectors have {X.shape[0]} entries, the layout {len(s)}: not the state this run linearised at")
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma = np.log(mu.astype(complex)) / T
        sigma_be = (1 - mu.astype(complex) ** (-1.0 / steps)) / dt
    conv = res <= tol * np.maximum(np.abs(mu), 1e-300)
    vec = X * s[:, None]
    # the check: the saved first pairs against these
    m0 = min(len(d["mu"]), n) if zb is not None else 0
    dmu = float(np.max(np.abs(d["mu"][:m0] - mu[:m0]))) if m0 else 0.0
    cos = []
    for i in range(m0):
        a, b = d["vectors"][:, i], vec[:, i]
        cos.append(abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))
    print(f"{folder}: {st.k} Arnoldi steps, {n} Ritz pairs"
          + (f"; against the saved first {m0}: max |mu - mu_saved| = {dmu:.2e}, min cosine of the vectors {min(cos):.6f}" if cos else ""))
    d.update(mu=mu, sigma=sigma, sigma_be=sigma_be, residual=res, converged=conv, vectors=vec)
    out = os.path.join(folder, "stability_all.npz")
    np.savez(out, **d)
    print(f"-> {out}")
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    nm = 20
    if "--modes" in args:
        i = args.index("--modes")
        nm = int(args[i + 1])
        del args[i:i + 2]
    st_path = None
    if "--state" in args:
        i = args.index("--state")
        st_path = args[i + 1]
        del args[i:i + 2]
    dt_, ns_ = 50.0, 100
    if "--dt" in args:
        i = args.index("--dt")
        dt_ = float(args[i + 1])
        del args[i:i + 2]
    if "--n-steps" in args:
        i = args.index("--n-steps")
        ns_ = int(args[i + 1])
        del args[i:i + 2]
    if len(args) != 1:
        raise SystemExit(__doc__)
    build(args[0].rstrip("/"), nm, state=st_path, dt=dt_, n_steps=ns_)
