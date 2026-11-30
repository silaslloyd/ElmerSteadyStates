#!/usr/bin/env python3
"""gl_extrapolate.py: where does the Stokes transient's grounding line end up? Fits x(t) = x_inf + A exp(-t/tau) to the "BRANCH <tag>: N chunks (T yr): ...
grounding line X km" lines of jobs/gl_branch.py (one per batch of 5 chunks = 5000 yr), prints x_inf, tau and the uncertainty, and with --target the bed
shift to change by to make x_inf the target (GL moves ~15 km per metre of BED_SHIFT, see diag/ssa_profile.py --gl-km). Needs >= 4 batches; the fit is
repeated on the first n batches to show whether x_inf has settled.

    python3 jobs/gl_extrapolate.py slurms/ssa_start_gl_<id>.out --tag gl1000 --target 1000 [--shift 24]
"""
import argparse
import re

import numpy as np
from scipy.optimize import curve_fit

RX = re.compile(r"BRANCH (\S+): (\d+) chunks \(([\d.e+]+) yr\): .*?grounding line ([\d.]+) km")


def fit(t, x):
    f = lambda t, xi, A, tau: xi + A * np.exp(-t / tau)
    span = max(t.max() - t.min(), 1.0)
    p0 = [x[-1] + (x[-1] - x[0]) * 0.5, x[0] - x[-1], span / 3]
    p, c = curve_fit(f, t, x, p0=p0, maxfev=20000, bounds=([-np.inf, -np.inf, 50.0], [np.inf, np.inf, 1e7]))
    return p, np.sqrt(np.diag(c))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="+")
    ap.add_argument("--tag", default=None, help="the branch tag (default: the last one in the log)")
    ap.add_argument("--target", type=float, default=None, help="km: the grounding line wanted")
    ap.add_argument("--shift", type=float, default=None, help="m: the BED_SHIFT of this run (to print the new one)")
    ap.add_argument("--sens", type=float, default=15.0, help="km of grounding line per metre of bed shift (default 15)")
    a = ap.parse_args()
    rows = []
    for fn in a.log:
        rows += RX.findall(open(fn, errors="replace").read())
    if not rows:
        raise SystemExit("no BRANCH lines with a grounding line found")
    tag = a.tag or rows[-1][0]
    d = {}
    for tg, n, t, x in rows:
        if tg == tag:
            d[int(n)] = (float(t), float(x))                 # a resumed run repeats lines: the last one of a chunk count wins
    t = np.array([d[k][0] for k in sorted(d)]); x = np.array([d[k][1] for k in sorted(d)])
    print(f"{tag}: {len(t)} batches, {t[-1]:g} yr, grounding line {x[0]:.2f} -> {x[-1]:.2f} km")
    if len(t) < 4:
        raise SystemExit("need at least 4 batches for the fit")
    res = None
    for n in range(4, len(t) + 1):
        try:
            p, e = fit(t[:n], x[:n])
        except Exception as ex:                              # noqa: BLE001
            print(f"  first {n} batches: no fit ({ex})"); continue
        print(f"  first {n:2d} batches: x_inf = {p[0]:8.2f} +- {e[0]:.2f} km, tau = {p[2]:8.0f} yr")
        res = (p, e)
    if res and a.target is not None:
        xi = res[0][0]
        dc = (a.target - xi) / a.sens
        print(f"x_inf {xi:.1f} km vs target {a.target:g}: change the bed shift by {dc:+.2f} m" +
              (f" (BED_SHIFT {a.shift:g} -> {a.shift + dc:.2f})" if a.shift is not None else ""))


if __name__ == "__main__":
    main()
