#!/usr/bin/env python3
"""One job, one node, nothing submitted from inside: fill in a sweep's heads by EXTRAPOLATED-start checks, bisect the boundary the same way,
then remesh the consistent side at 20 m and run the Arnoldi on it.
  1. for each head in HEADS (km, beyond the sweep's newest point, in order): jobs/gl_extrap_newton.cmd (extrapolate from the sweep's points and
     the checks done so far with nearer heads, heat solve, Newton) -- run here with bash
  2. the first neighbouring pair of heads (the sweep's newest point, the checks, ...) whose consistency differs: bisected by more such checks at the
     midpoint heads, down to BISECT km (each midpoint extrapolated from every converged point with a nearer head)
  3. the consistent side of the boundary: jobs/gl_remesh_point.cmd (FINE m head band), then jobs/gl_stability.cmd (M)
A check that does not converge is skipped (logged); a failed remesh stops the chain. Environment: SWEEP (default sweep_gl549s100p), HEADS (default
"275 300 325 350 375"), BISECT (2), FINE (20), M (20), SCAN_FROM (249.9: the boundary is looked for from this head on), DRY=1 (print only; no files needed beyond the sweep's).
"""
import csv
import glob
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
W = "work/gl_ssa_gl549"
E = os.environ.get
DRY = E("DRY", "0") == "1"
SWEEP = E("SWEEP", "sweep_gl549s100p")
HEADS = [float(h) for h in E("HEADS", "275 300 325 350 375").split()]
BISECT = float(E("BISECT", "2"))
FINE = E("FINE", "20")
M = E("M", "20")
SCAN_FROM = float(E("SCAN_FROM", "249.9"))          # the boundary is looked for among the heads from here on (km)


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} chain: {msg}", flush=True)


def sh(script, **env):
    e = dict(os.environ)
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


def out_dir(head):
    return f"{W}/extrap_{SWEEP}_h{head:g}"


def check_result(head):
    """the converged check at that head: dict(head, d, cons, state, cfg) or None"""
    r = rows(os.path.join(out_dir(head), "newton", "sweep.csv"))
    r = [x for x in r if x.get("converged") not in ("", None) and int(float(x["converged"])) == 1]
    if not r:
        return None
    r = r[-1]
    d = float(r["d_km"])
    name = "x_" + os.path.basename(out_dir(head)).replace("extrap_sweep_", "")
    return dict(head=head, d=d, cons=int(float(r["consistent"])), state=os.path.join(out_dir(head), "newton", "points", state_name(d)),
                cfg=os.path.join(W, "refined", name + ".toml"))


def sweep_points():
    """the sweep's own converged points: [(head, consistent, dict(d, state, cfg))]"""
    out = []
    for seg in sorted(glob.glob(os.path.join(W, SWEEP, "seg_*"))):
        tag = os.path.basename(seg)[len("seg_"):]
        for r in rows(os.path.join(seg, "sweep.csv")):
            try:
                if int(float(r["converged"])) != 1:
                    continue
                d = float(r["d_km"])
                out.append((float(r["x_head_km"]), int(float(r["consistent"])),
                            dict(head=float(r["x_head_km"]), d=d, cons=int(float(r["consistent"])), state=os.path.join(seg, "points", state_name(d)),
                                 cfg=os.path.join(W, "refined", tag + ".toml"))))
            except (KeyError, ValueError):
                continue
    return sorted(out, key=lambda t: t[0])


def run_check(head, known):
    """one extrapolated-start check at head (km); EXTRA: the converged checks with nearer heads; returns its result or None"""
    if check_result(head) is None:
        extra = " ".join(c["state"] for h, c in sorted(known.items()) if h < head - 0.01 and c.get("check"))
        sh("jobs/gl_extrap_newton.cmd", SWEEP=SWEEP, HEAD=f"{head:g}", EXTRA=extra)
    else:
        log(f"head {head:g} km: a converged check exists already")
    return check_result(head)


def main():
    sp = sweep_points()
    if not sp and not DRY:
        sys.exit(f"chain: no converged points in {W}/{SWEEP}")
    known = {}                                      # head -> dict(cons, state, cfg, d, check)
    for h, c, info in sp:
        known[round(h, 2)] = dict(info, check=False)
    h_sw = max(known) if known else 0.0
    log(f"the sweep's newest point: head x = {h_sw:g} km" + (f" ({'consistent' if known[h_sw]['cons'] else 'inconsistent'})" if known else "") + f"; heads to check: {HEADS}")
    for head in HEADS:
        if head <= h_sw + 0.01:
            log(f"head {head:g} km is within the sweep's points: skipped")
            continue
        res = run_check(head, known)
        if res is None:
            log(f"head {head:g} km: no converged result: skipped")
            continue
        known[round(head, 2)] = dict(res, check=True)
        log(f"head x = {head:g} km: {'consistent' if res['cons'] else 'INCONSISTENT'}")
    # the first neighbouring pair with different consistency
    order = [h for h in sorted(known) if h >= SCAN_FROM]
    pair = next(((a, b) for a, b in zip(order, order[1:]) if known[a]["cons"] != known[b]["cons"]), None)
    if pair is None:
        log("no change of consistency among the heads: no boundary to bisect")
        return 0
    lo, hi = pair
    log(f"consistency changes between head x = {lo:g} ({'consistent' if known[lo]['cons'] else 'inconsistent'}) and {hi:g} km "
        f"({'consistent' if known[hi]['cons'] else 'inconsistent'}): bisecting to {BISECT:g} km")
    while hi - lo > BISECT * 1.01:
        mid = round(0.5 * (lo + hi), 2)
        res = run_check(mid, known)
        if res is None:
            log(f"head {mid:g} km: no converged result: the bisection stops with the boundary between {lo:g} and {hi:g} km")
            break
        known[mid] = dict(res, check=True)
        log(f"head x = {mid:g} km: {'consistent' if res['cons'] else 'INCONSISTENT'}")
        if res["cons"] == known[lo]["cons"]:
            lo = mid
        else:
            hi = mid
    log(f"the boundary lies between head x = {lo:g} and {hi:g} km")
    best = known[lo] if known[lo]["cons"] else known[hi]
    tag = f"R{int(round(best['head'])):04d}"
    log(f"consistent side: head x = {best['head']:g} km ({best['state']}); remesh as {tag}")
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
