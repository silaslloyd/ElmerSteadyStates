#!/usr/bin/env python3
"""A Tsurf sweep at a FIXED temperate patch: from a converged sweep point, step Tsurf by DT (signed; default -0.25 K) down (or up) to TEND, each step
a Newton at the same patch length d on the same mesh, from the previous step's state (the machinery of jobs/gl_margin_track.py step 1: `ess sweep
--d-start = --d-end --gl-rounds 1`, a Newton that fails is retried in halves of the step, up to 3 halvings). The patch (the cold/temperate mask) stays
where it is, the grounding line follows by contact. Every point is kept whether or not it is consistent (the `consistent` flag of the sweep row is in the csv).
One job, one node, nothing submitted from inside. Resubmitting with the same LABEL continues from the last row.
Environment: C_STATE (the start state: a sweep point, its Tsurf is the start), C_CFG (its config; default from its path, seg_<tag>/ -> refined/<tag>.toml),
LABEL (default tc: output work/gl_ssa_gl549/tsurf_<LABEL>/tsurf.csv and a folder per Tsurf), DT (K, default -0.25), TEND (K, default 266.15), DRY=1.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gl_margin_track as mt  # noqa: E402  (the helpers; its main() is not run)

E = os.environ.get
LABEL = E("LABEL", "tc")
DT = float(E("DT", "-0.25"))
TEND = float(E("TEND", "266.15"))
ODIR = f"{mt.W}/tsurf_{LABEL}"
CSV = f"{ODIR}/tsurf.csv"
COLS = ["k", "T", "d_km", "head_km", "x_gl_km", "consistent", "state"]


def main():
    cs = E("C_STATE")
    if not cs or not os.path.exists(cs):
        sys.exit(f"gl_tsurf_chain: C_STATE not set or no such file: {cs}")
    cfg = E("C_CFG") or mt.cfg_of(cs)
    if not os.path.exists(cfg):
        sys.exit(f"gl_tsurf_chain: no config {cfg} (give C_CFG)")
    os.makedirs(ODIR, exist_ok=True)
    T0, d0 = mt.read_state(cs)
    pt = dict(d=d0, state=cs, cfg=cfg)
    T, k = T0, 0
    rws = mt.rows(CSV)
    if rws:                                              # resume
        last = rws[-1]
        T, k = float(last["T"]), int(last["k"])
        pt = dict(d=float(last["d_km"]), state=last["state"], cfg=cfg)
        mt.log(f"resuming from step {k}: Tsurf {T:.3f} K, {pt['state']}")
    else:
        mt.log(f"start: {cs} at Tsurf {T0:.3f} K, d = {d0:g} km, config {cfg}; steps of {DT:+g} K down to {TEND:g} K")
        with open(CSV, "w", newline="") as fh:
            csv.writer(fh).writerow(COLS)
    sgn = 1 if DT > 0 else -1
    while sgn * (TEND - T) > 1e-6:
        Tn = T + DT
        if sgn * (Tn - TEND) > 0:
            Tn = TEND
        mt.log(f"== step {k + 1}: Tsurf {T:.3f} -> {Tn:.3f} K at d = {pt['d']:g} km (the patch fixed)")
        got = mt.advance(pt, T, Tn, ODIR)
        if got is None:
            mt.log(f"Newton failed at Tsurf {Tn:.3f} K even in halves: stopping")
            sys.exit(1)
        k += 1
        T, pt = Tn, got
        with open(CSV, "a", newline="") as fh:
            csv.writer(fh).writerow([k, f"{T:.4f}", f"{got['d']:.3f}", f"{got['head']:.3f}", f"{got['xgl']:.3f}", got["cons"], got["state"]])
        mt.log(f"step {k}: Tsurf {T:.3f} K, head x = {got['head']:.2f} km, grounding line {got['xgl']:.2f} km, "
               f"{'consistent' if got['cons'] else 'INCONSISTENT'}")
    mt.log("done")


if __name__ == "__main__":
    main()
