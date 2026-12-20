#!/usr/bin/env python3
"""Pick five example steady states at one surface temperature, for single-state profile pages (plots/tsurf_example_pages.sh):

  cons_hydro    consistent, next to the hydrological edge (the LONGEST consistent patch: smallest head x), a 20 m head-remeshed state
  cons_mid      consistent, inside the window (the remeshed state nearest the middle of the two above), a 20 m state
  cons_thermal  consistent, next to the thermal edge (the SHORTEST consistent patch: largest head x), a 20 m state
  inc_hydro     hydrologically forbidden (thermally fine, the sheet check failed) nearest the hydrological edge
  inc_thermal   thermally forbidden (cold bed nodes above melting) nearest the thermal edge

    python3 jobs/tsurf_examples.py [--tsurf 270.15] [--tol 0.02] [--work work/gl_ssa_gl549]

The consistent ones are taken from the 20 m remeshed states (<work>/remesh_*/seg_*/points/state_*.npz; consistency from the sweep.csv
beside them, or else from the original point of the same d at that Tsurf); the inconsistent ones from every sweep.csv / bisect.csv
under <work> (their points/ beside them). Tsurf of a state = its p. Prints one line per pick:
    PICK <label> <state path> head_km <x> d_km <d> <note>
and whether an Arnoldi folder (<work>/stability/state_NNNNN*) exists for the remeshed ones.
"""
import argparse
import csv
import glob
import os
import re

import numpy as np


def tsurf_of(path, cache={}):
    if path not in cache:
        try:
            with np.load(path) as z:
                cache[path] = float(z["p"])
        except Exception:                        # noqa: BLE001
            cache[path] = None
    return cache[path]


def rows_of(csvf):
    try:
        with open(csvf) as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def fnum(r, k, default=None):
    try:
        return float(r[k])
    except (KeyError, TypeError, ValueError):
        return default


def edges(W, tol=10.0):
    """the thermal-edge consistent state at every Tsurf (see --edges): only where the edge is BRACKETED, i.e. a thermally
    forbidden converged state (cold bed nodes above melting) lies within tol km beyond the consistent state's head; Tsurf
    without such a bracket (a fixed-d scan, a tracker step, a sweep that never reached the edge) are left out and listed"""
    cons, therm = {}, {}
    for csvf in glob.glob(f"{W}/**/sweep.csv", recursive=True) + glob.glob(f"{W}/**/bisect.csv", recursive=True):
        pdir = os.path.join(os.path.dirname(csvf), "points")
        for r in rows_of(csvf):
            d = fnum(r, "d_km")
            if d is None or int(fnum(r, "converged", 1) or 0) != 1:
                continue
            head, c = fnum(r, "x_head_km"), fnum(r, "consistent")
            sp = os.path.join(pdir, f"state_{int(round(d * 10)):05d}.npz")
            if head is None or c is None or not os.path.exists(sp):
                continue
            t = fnum(r, "p")
            t = tsurf_of(sp) if t is None else t
            if t is None:
                continue
            key = round(t, 2)
            if int(c) == 1:
                cand = (head, "remesh" in sp, d, sp)
                if key not in cons or cand[:2] > cons[key][:2]:
                    cons[key] = cand
            elif (fnum(r, "n_cold_above_Tm", 0) or 0) > 0:
                therm.setdefault(key, []).append(head)
    if not cons:
        raise SystemExit(f"no converged consistent sweep / bisect states under {W}")
    skipped = []
    for t in sorted(cons):
        head, _, d, sp = cons[t]
        beyond = [h for h in therm.get(t, []) if h > head]
        if not beyond or min(beyond) - head > tol:
            skipped.append(f"{t:.2f} (consistent up to {head:.1f} km, " +
                           (f"thermally forbidden from {min(beyond):.1f} km)" if beyond else "no thermally forbidden state beyond)"))
            continue
        print(f"EDGE {t:.2f} {sp} head_km {head:.2f} d_km {d:.2f} bracket_km {min(beyond) - head:.2f}")
    if skipped:
        print(f"not bracketed within {tol:g} km, left out: " + "; ".join(skipped))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tsurf", type=float, default=270.15)
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--work", default="work/gl_ssa_gl549")
    ap.add_argument("--mid-x", type=float, default=None, help="km: the interior example's head position: the 20 m state nearest it "
                    "(within 5 km), else the consistent sweep point nearest it (on its own mesh)")
    ap.add_argument("--hydro-frac", type=float, default=None, help="the hydrologically inconsistent example at this temperate fraction "
                    "d / x_gl (e.g. 0.7): the hydrologically forbidden point nearest it (default: the one next to the edge)")
    ap.add_argument("--edges", action="store_true", help="instead: at EVERY Tsurf the consistent state next to the thermal edge "
                    "(the largest head x of the converged consistent sweep / bisect rows; a 20 m remeshed one when it has the same head): "
                    "one line 'EDGE <Tsurf> <state path> head_km <x> d_km <d>' per Tsurf, coldest first")
    ap.add_argument("--edge-tol", type=float, default=10.0, help="--edges: the largest gap (km) between the consistent state and the "
                    "nearest thermally forbidden one beyond it for a Tsurf to count")
    ap.add_argument("--only", default=None, help="comma-separated labels to print (default all five)")
    a = ap.parse_args()
    W = a.work
    if a.edges:
        return edges(W, a.edge_tol)
    def at_t(path):
        t = tsurf_of(path)
        return t is not None and abs(t - a.tsurf) <= a.tol

    # every sweep / bisect row at this Tsurf: (head, d, consistent, cold, state path)
    rows = {}
    for csvf in glob.glob(f"{W}/**/sweep.csv", recursive=True) + glob.glob(f"{W}/**/bisect.csv", recursive=True):
        pdir = os.path.join(os.path.dirname(csvf), "points")
        for r in rows_of(csvf):
            d = fnum(r, "d_km")
            if d is None or int(fnum(r, "converged", 1) or 0) != 1:
                continue
            sp = os.path.join(pdir, f"state_{int(round(d * 10)):05d}.npz")
            tr = fnum(r, "p")                    # the row's own Tsurf (cheap); else the state's
            if tr is not None and abs(tr - a.tsurf) > a.tol:
                continue
            if not os.path.exists(sp) or (tr is None and not at_t(sp)):
                continue
            head = fnum(r, "x_head_km")
            cons = fnum(r, "consistent")
            cold = fnum(r, "n_cold_above_Tm", 0) or 0
            if head is None or cons is None:
                continue
            rows[sp] = (head, d, int(cons), int(cold), "remesh" in sp)
    allr = sorted(rows.items(), key=lambda kv: kv[1][0])
    if not allr:
        raise SystemExit(f"no converged sweep / bisect states at Tsurf {a.tsurf} +- {a.tol} K under {W}")
    print(f"{len(allr)} converged states at Tsurf {a.tsurf:g} K: heads {allr[0][1][0]:.1f} .. {allr[-1][1][0]:.1f} km; "
          f"{sum(v[2] for _, v in allr)} consistent")

    # the 20 m remeshed consistent states at this Tsurf
    rem = []
    for sp in glob.glob(f"{W}/remesh_*/seg_*/points/state_*.npz"):
        if not at_t(sp):
            continue
        v = rows.get(sp)
        d = int(re.search(r"state_(\d+)\.npz$", sp).group(1)) / 10.0
        if v is None:                            # no sweep.csv row beside it: take the consistency of an original point of the same d
            same = [w for p_, w in rows.items() if abs(w[1] - d) < 1e-6 and not w[4]]
            if not same:
                print(f"  {sp}: no consistency information, skipped")
                continue
            v = same[0]
        if v[2] == 1:
            rem.append((v[0], d, sp))
    rem.sort()
    if not rem:
        raise SystemExit(f"no consistent 20 m remeshed state at Tsurf {a.tsurf:g} K (remesh_*/seg_*/points)")
    print(f"{len(rem)} consistent 20 m states: " + ", ".join(f"head {h:.1f} km" for h, _, _ in rem))
    lo, hi = rem[0], rem[-1]
    mids = [r for r in rem if r not in (lo, hi)]
    mid_note = "20 m"
    if a.mid_x is not None:
        near = [r for r in rem if abs(r[0] - a.mid_x) <= 5.0]
        if near:
            mid = min(near, key=lambda r: abs(r[0] - a.mid_x))
        else:
            cons = [(v[0], v[1], sp) for sp, v in allr if v[2] == 1 and not v[4]]
            mid = min(cons, key=lambda r: abs(r[0] - a.mid_x)) if cons else None
            mid_note = "NO 20 m state there: the sweep point on its own mesh"
            if mid:
                print(f"no 20 m state within 5 km of x = {a.mid_x:g} km: using the consistent sweep point at head {mid[0]:.1f} km")
    else:
        mid = min(mids, key=lambda r: abs(r[0] - 0.5 * (lo[0] + hi[0]))) if mids else None

    cons_heads = [v[0] for _, v in allr if v[2] == 1]
    hyd = [(sp, v) for sp, v in allr if v[2] == 0 and v[3] == 0]
    thr = [(sp, v) for sp, v in allr if v[2] == 0 and v[3] > 0]
    if a.hydro_frac is not None and hyd:              # temperate fraction d / x_gl (x_gl = head + d of each row)
        inc_h = min(hyd, key=lambda q: abs(q[1][1] / (q[1][0] + q[1][1]) - a.hydro_frac))
        print(f"inc_hydro at temperate fraction {inc_h[1][1] / (inc_h[1][0] + inc_h[1][1]):.3f} (asked {a.hydro_frac:g})")
    else:
        inc_h = max((q for q in hyd if q[1][0] < min(cons_heads)), key=lambda q: q[1][0], default=None) or \
            (min(hyd, key=lambda q: abs(q[1][0] - min(cons_heads))) if hyd else None)
    inc_t = min((q for q in thr if q[1][0] > max(cons_heads)), key=lambda q: q[1][0], default=None) or \
        (min(thr, key=lambda q: abs(q[1][0] - max(cons_heads))) if thr else None)

    def stab(sp):
        n = re.search(r"state_(\d+)\.npz$", sp).group(1)
        fo = glob.glob(f"{W}/stability/state_{n}*")
        return "Arnoldi " + ",".join(os.path.basename(f) for f in fo) if fo else "no Arnoldi folder"

    picks = [("cons_hydro", lo[2], lo[0], lo[1], "consistent, hydrological edge, 20 m; " + stab(lo[2])),
             ("cons_mid", mid[2], mid[0], mid[1], f"consistent, inside the window, {mid_note}; " + stab(mid[2])) if mid else None,
             ("cons_thermal", hi[2], hi[0], hi[1], "consistent, thermal edge, 20 m; " + stab(hi[2])) if hi is not lo else None,
             ("inc_hydro", inc_h[0], inc_h[1][0], inc_h[1][1], "hydrologically forbidden (sheet check failed)") if inc_h else None,
             ("inc_thermal", inc_t[0], inc_t[1][0], inc_t[1][1], f"thermally forbidden ({inc_t[1][3]} cold bed nodes above melting)") if inc_t else None]
    keep = set(a.only.split(",")) if a.only else None
    for p in picks:
        if p is None or (keep is not None and p[0] not in keep):
            continue
        lab, sp, h, d, note = p
        print(f"PICK {lab} {sp} head_km {h:.2f} d_km {d:.2f} {note}")
    for lab, ok in (("cons_mid", mid), ("inc_hydro", inc_h), ("inc_thermal", inc_t)):
        if not ok and (keep is None or lab in keep):
            print(f"(no {lab} found)")


if __name__ == "__main__":
    main()
