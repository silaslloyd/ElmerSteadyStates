#!/usr/bin/env python3
"""One job, start to end, on one node (no job submits another): from a converged CONSISTENT point, sweep in STEP km steps towards the grounding line
(each step: jobs/gl_sweep.cmd, run here, one segment); at the FIRST inconsistent point stop the sweep and bisect the last interval down to
BISECT km (jobs/gl_bisect.cmd, run here); then the 20 m head remesh of the consistent side of the boundary (jobs/gl_remesh_point.cmd) and
the Arnoldi stability (jobs/gl_stability.cmd) on the remeshed state. Prints one line per stage; a stage that fails stops the chain.
Environment: START (the start state file; default the +1 K x = 375 km check's), CFG0 (its config), HEAD0 (km, its head), TAG (the branch, default
gl549s100p), PREFIX (output name prefix: sweep_<PREFIX><head>), STEP (km, 25), BISECT (km, 2), FINE (m, 20), M (20), DRY=1 (print only).
"""
import csv
import glob
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
W = "work/gl_ssa_gl549"
E = os.environ.get
DRY = E("DRY", "0") == "1"
TAG = E("TAG", "gl549s100p")
PREFIX = E("PREFIX", TAG + "_c")
STEP = float(E("STEP", "25"))
BISECT = float(E("BISECT", "2"))
FINE = E("FINE", "20")
M = E("M", "20")


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} chain: {msg}", flush=True)


def sh(script, **env):
    """run a job script with bash (not sbatch) and this environment; returns its exit code"""
    e = {k: v for k, v in os.environ.items() if not k.startswith("BIS_")}
    e.update({k: str(v) for k, v in env.items()})
    log(f"$ {' '.join(f'{k}={v}' for k, v in env.items())} bash {script}")
    if DRY:
        return 0
    return subprocess.run(["bash", script], env=e).returncode


def rows(path):
    try:
        return list(csv.DictReader(open(path)))
    except OSError:
        return []


def state_name(d_km):
    return f"state_{int(round(d_km * 10)):05d}.npz"


def find_point(out, d_km):
    """the row and files of the converged point at d_km in a step's sweep output folder (one segment)"""
    for seg in sorted(glob.glob(os.path.join(W, f"sweep_{out}", "seg_*"))):
        for r in rows(os.path.join(seg, "sweep.csv")):
            try:
                if abs(float(r["d_km"]) - d_km) < 0.06 and int(float(r["converged"])) == 1:
                    tag = os.path.basename(seg)[len("seg_"):]
                    return dict(row=r, seg=seg, tag=tag, state=os.path.join(seg, "points", state_name(float(r["d_km"]))),
                                cfg=os.path.join(W, "refined", tag + ".toml"), start=os.path.join(W, tag, "start.npz"),
                                d=float(r["d_km"]), head=float(r["x_head_km"]), cons=int(float(r["consistent"])))
            except (KeyError, ValueError):
                continue
    return None


def main():
    start = E("START") or (sorted(glob.glob(os.path.join(W, "extrap_sweep_gl549s100p_h375", "newton", "points", "state_*.npz")) or [""])[0])
    cfg0 = E("CFG0", os.path.join(W, "refined", "x_gl549s100p_h375.toml"))
    if not (os.path.exists(start) and os.path.exists(cfg0)) and not DRY:
        sys.exit(f"chain: start state {start!r} or config {cfg0!r} missing")
    d0 = float(np.load(start)["meta::sweep_d"]) / 1e3 if os.path.exists(start) else 173.93
    cur = dict(state=start, cfg=cfg0, d=d0, head=float(E("HEAD0", "375")))
    log(f"start {start} (d = {d0:g} km, head x = {cur['head']:g} km, consistent); steps of {STEP:g} km, bisection to {BISECT:g} km")
    bad = None
    while True:
        dt = round(cur["d"] - STEP, 4)
        if dt <= 0.5:
            log("the grounding line is reached without an inconsistent point: nothing to bisect")
            return 0
        out = f"{PREFIX}{int(round(cur['head'] + STEP))}"
        rc = sh("jobs/gl_sweep.cmd", TAG=TAG, OUT=out, TAGP="bn", STEP=STEP, D_END=dt, FROM_POINT=cur["state"], BISECT=0, BISECT_SPAWN=0)
        pt = find_point(out, dt)
        if pt is None:
            log(f"no converged point at d = {dt:g} km (exit {rc}): the chain stops")
            return 1
        log(f"head x = {pt['head']:g} km: {'consistent' if pt['cons'] else 'INCONSISTENT'}")
        if pt["cons"] == 1:
            cur = dict(state=pt["state"], cfg=pt["cfg"], d=pt["d"], head=pt["head"])
            continue
        bad = pt
        break
    # the first inconsistent point: the bisection of (cur, bad), from the segment's own start state on its mesh
    bout = os.path.join(bad["seg"], f"bisect_{cur['d']:g}_{bad['d']:g}")
    rc = sh("jobs/gl_bisect.cmd", BIS_CFG=bad["cfg"], BIS_A=bad["start"], BIS_AD=f"{cur['d']:g}", BIS_ACONS=1, BIS_B=bad["state"],
            BIS_BD=f"{bad['d']:g}", BIS_BCONS=0, BIS_OUT=bout, BIS_KM=f"{BISECT:g}")
    log(f"bisection exit {rc}")
    # the consistent side of the boundary: the consistent bisection point nearest the inconsistent end, else the last consistent sweep point
    best = cur
    for r in rows(os.path.join(bout, "bisect.csv")):
        try:
            if int(float(r["converged"])) == 1 and int(float(r["consistent"])) == 1 and float(r["d_km"]) < best["d"] + 1e-9:
                best = dict(state=os.path.join(bout, "points", state_name(float(r["d_km"]))), cfg=bad["cfg"], d=float(r["d_km"]),
                            head=float(r["x_head_km"]))
        except (KeyError, ValueError):
            continue
    log(f"consistent side of the boundary: head x = {best['head']:g} km ({best['state']})")
    tag = f"R{int(round(best['head'])):04d}"
    rc = sh("jobs/gl_remesh_point.cmd", CFG=best["cfg"], STATE=best["state"], TAG=tag, FINE=FINE)
    new = os.path.join(W, f"remesh_{tag}", f"seg_{tag}", "points", state_name(best["d"]))
    if rc != 0 or (not os.path.exists(new) and not DRY):
        log(f"remesh failed (exit {rc}, {new}): the chain stops")
        return 1
    rc = sh("jobs/gl_stability.cmd", CFG=os.path.join(W, "refined", tag + ".toml"), STATE=new, M=M)
    log(f"stability exit {rc}; chain done")
    return rc


if __name__ == "__main__":
    sys.exit(main())
