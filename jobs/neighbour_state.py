#!/usr/bin/env python3
"""The sweep states next to a given patch length d at one Tsurf: the converged sweep / bisect rows on either side of d (d itself left out),
their consistency, and the one just over the consistency border (the nearest neighbour whose flag differs from the row at d, else the
nearest inconsistent one).

    python3 jobs/neighbour_state.py --d 68.9 [--tsurf 270.15] [--work work/gl_ssa_gl549] [--n 3]

Prints the rows around d, then
    PICK neighbour <state path> d_km <d> consistent <0|1> <note>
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
ref = here[2] if here and here[2] is not None else 1
cand = [v for v in (below[-1:] + above[:1]) if v[2] is not None and v[2] != ref]
if not cand:
    cand = [v for v in below[::-1] + above if v[2] == 0]
if not cand:
    raise SystemExit("no neighbour over the consistency border")
v = min(cand, key=lambda w: abs(w[0] - a.d))
print(f"PICK neighbour {v[1]} d_km {v[0]:.2f} consistent {v[2]} {why(v)}")
