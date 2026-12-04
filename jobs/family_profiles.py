#!/usr/bin/env python3
"""
The lowest-flowline-family profiles of a finished spanwise Arnoldi, for a projected Arnoldi (`ess stability --spanwise --family FILE`).

    python3 jobs/family_profiles.py work/gl_ssa_gl549/stability/Z0400n100s5h1g1_d01489_spanwise/stability_all.npz  OUT.npz  [--n 1,2,3,4] [--converged-only]

For every across-flow wavenumber n the leading mode (largest sigma; converged ones only with --converged-only) whose dominant n it is: its flowline profile h(line) on the node lines
across the flow (the unit-norm leading singular vector of the cos / sin amplitudes: any phase across and any global phase), in the Arnoldi's scaled variables, with the key (block, x,
rank in the column) of every line, so the profile can be put on another strip of the same x-z structure (another width). Prints each n's mode, sigma and the energy fraction in that n.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "plots"))
from ess.spanwise import Spanwise  # noqa: E402
from ess.statefile import StateLayout  # noqa: E402
from plot_mode_3d import records  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz")
    ap.add_argument("out")
    ap.add_argument("--n", help="the wavenumbers wanted, e.g. 1,2,3,4 (default: every n that has a mode)")
    ap.add_argument("--converged-only", action="store_true")
    ap.add_argument("--walls", action="store_true", help="free-slip walls instead of periodic sides")
    a = ap.parse_args()
    z = np.load(a.npz, allow_pickle=False)
    lay = StateLayout.from_npz(z)
    span = Spanwise(lay, records(z, "diag_"), periodic=not a.walls)
    s = lay.scale_vector()
    V = np.asarray(z["vectors"]) / s[:, None]                         # the Arnoldi's scaled variables
    nd = np.asarray(z["spanwise_n"])
    sg = np.asarray(z["sigma"]).real
    cv = np.asarray(z["converged"], bool)
    want = [int(x) for x in a.n.split(",")] if a.n else sorted(set(int(x) for x in nd if x > 0))
    ns, hs, ks, sig, src = [], [], [], [], []
    for n in want:
        cand = [i for i in range(len(nd)) if nd[i] == n and (cv[i] or not a.converged_only)]
        if not cand:
            print(f"n = {n}: no mode{' (converged)' if a.converged_only else ''}")
            continue
        i = max(cand, key=lambda j: sg[j])
        h = span.family_profile(V[:, i], n)
        frac = float(np.asarray(z["spanwise_spectrum"])[i, n]) if "spanwise_spectrum" in z.files else float("nan")
        print(f"n = {n}: wavelength {span.wavenumber(n)[1] / 1e3:.4g} km: mode {i}, sigma {sg[i]:+.4e} /yr, {frac:.0%} of its energy in n{'' if cv[i] else ', not converged'}")
        ns.append(n); hs.append(h); ks.append(float(span.wavenumber(n)[0])); sig.append(float(sg[i])); src.append(i)
    if not ns:
        raise SystemExit("no profiles")
    keys = np.array(span.line_keys, dtype=np.int64)
    np.savez(a.out, n=np.array(ns), k=np.array(ks), h=np.array(hs), sigma=np.array(sig), mode=np.array(src), keys=keys, width_m=span.W, periodic=span.periodic, source=a.npz)
    print(f"wrote {a.out}: {len(ns)} profiles on {len(keys)} lines, strip width {span.W / 1e3:g} km")


if __name__ == "__main__":
    main()
