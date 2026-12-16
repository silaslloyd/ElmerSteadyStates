#!/usr/bin/env python3
"""The sweep states next to a given patch length d at one Tsurf: the converged sweep / bisect rows on either side of d (d itself left out),
their consistency, and the two states either side of the consistency border nearest d (adjacent rows whose flags differ).

    python3 jobs/neighbour_state.py --d 68.9 [--tsurf 270.15] [--work work/gl_ssa_gl549] [--n 3]

Prints the rows around d, then
    PICK below|above <state path> d_km <d> consistent <0|1> <note>
"""
import argparse
import csv
import glob
import os

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=float, required=True)
ap.add_argument("--tsurf", type=float, default=270.15)
ap.add_argument("--tol", type=float, default=0.02)
ap.add_argument("--work", default="work/gl_ssa_gl549")
ap.add_argument("--n", type=int, default=3)
a = ap.parse_args()


def f(r, k, dflt=None):
    try:
        return float(r[k])
    except (KeyError, TypeError, ValueError):
        return dflt


import numpy as np

_pc = {}


def csv_tsurf(cf, rr):
    """the Tsurf of a csv's rows: its p column, else the p of the first of its states that exists"""
    if cf not in _pc:
        _pc[cf] = None
        pdir = os.path.join(os.path.dirname(cf), "points")
        for r in rr:
            d = f(r, "d_km")
            if d is None:
                continue
            for fmt in ("05d", "04d"):
                sp = os.path.join(pdir, f"state_{int(round(d * 10)):{fmt}}.npz")
                if os.path.exists(sp):
                    try:
                        with np.load(sp) as z:
                            _pc[cf] = float(z["p"])
                    except Exception:            # noqa: BLE001
                        continue
                    return _pc[cf]
    return _pc[cf]


rows = {}
for cf in glob.glob(f"{a.work}/**/sweep.csv", recursive=True) + glob.glob(f"{a.work}/**/bisect.csv", recursive=True):
    if "/remesh_" in cf:
        continue
    try:
        with open(cf) as fh:
            rr = list(csv.DictReader(fh))
    except OSError:
        continue
    for r in rr:
        d, p = f(r, "d_km"), f(r, "p")
        if p is None:
            p = csv_tsurf(cf, rr)
        if d is None or p is None or abs(p - a.tsurf) > a.tol or int(f(r, "converged", 1) or 0) != 1:
            continue
        sp = os.path.join(os.path.dirname(cf), "points", f"state_{int(round(d * 10)):05d}.npz")
        if not os.path.exists(sp):
            sp4 = os.path.join(os.path.dirname(cf), "points", f"state_{int(round(d * 10)):04d}.npz")
            if not os.path.exists(sp4):
                continue
            sp = sp4
        c = f(r, "consistent")
        cold = int(f(r, "n_cold_above_Tm", 0) or 0)
        rows.setdefault(round(d, 2), (d, sp, None if c is None else int(c), cold))
if not rows:
    raise SystemExit(f"no converged sweep rows at Tsurf {a.tsurf}")
ds = sorted(rows)
here = rows.get(round(a.d, 2))
below = [rows[k] for k in ds if k < a.d - 1e-6][-a.n:]
above = [rows[k] for k in ds if k > a.d + 1e-6][:a.n]
why = lambda v: "consistent" if v[2] == 1 else (f"thermally forbidden ({v[3]} cold nodes above Tm)" if v[3] else "hydrologically forbidden")
for v in below + ([here] if here else []) + above:
    print(f"  d {v[0]:8.2f} km  {why(v):45s} {v[1]}" + ("   <- d" if v is here else ""))
pairs = [(rows[k1], rows[k2]) for k1, k2 in zip(ds[:-1], ds[1:])
         if rows[k1][2] is not None and rows[k2][2] is not None and rows[k1][2] != rows[k2][2]]
if not pairs:
    raise SystemExit("no consistency border among the rows")
lo, hi = min(pairs, key=lambda pr: abs(0.5 * (pr[0][0] + pr[1][0]) - a.d))
print(f"border between d = {lo[0]:.2f} and {hi[0]:.2f} km")
for lab, v in (("below", lo), ("above", hi)):
    print(f"PICK {lab} {v[1]} d_km {v[0]:.2f} consistent {v[2]} {why(v)}")
