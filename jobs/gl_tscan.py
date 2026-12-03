#!/usr/bin/env python3
"""A Tsurf scan at a fixed patch length d: Newton at d for a list of Tsurf values, each from the previous result (the first from --state).

For telling a fold (the Jacobian turning singular as T approaches a limit: the Newton iterations and the GMRES iterations per step grow
without bound) from a residual that only stalls (the mask switching: the counts stay as they were). Prints per T: converged or not, the Newton
iterations, the GMRES iterations in all and per step, the model runs, the final rms(F); stops at the first T that does not converge.

  python3 jobs/gl_tscan.py --state work/gl_ssa_gl549/sweep_q490c_t06a/seg_g06a0510/points/state_00352.npz \
      --cfg work/gl_ssa_gl549/refined/g06a0510.toml --d-km 35.2 --label q490c --p 269.54 269.52 269.50 269.48 269.46
Output: work/gl_ssa_gl549/tscan_<label>/T<p>/ (a sweep folder each: sweep.csv, points/), tscan.csv (the table below).
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import time


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} tscan: {msg}", flush=True)


def run_sweep(cfg, state, p, d_km, out):
    """one ess sweep (Newton at d, Tsurf p, from state); returns (return code, the output lines)"""
    cmd = [sys.executable, "-u", "-m", "ess", "sweep", cfg, "--state", state, "--p", f"{p:.4f}", "--d-start-km", f"{d_km:g}",
           "--d-end-km", f"{d_km:g}", "--gl-rounds", "1", "--out", out]
    log("$ " + " ".join(cmd[2:]))
    lines = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as pr:
        for ln in pr.stdout:
            print(ln, end="", flush=True)
            lines.append(ln)
    return pr.returncode, lines


def summarise(lines):
    """the Newton iterations (the largest 'it N'), the GMRES iterations (all, and the steps counted), the model runs, the last rms(F)"""
    its = [int(m.group(1)) for ln in lines for m in [re.search(r"\bit (\d+)\s+rms\(F\)", ln)] if m]
    gm = [int(m.group(1)) for ln in lines for m in [re.search(r"gmres (\d+) its", ln)] if m]
    runs = [int(m.group(1)) for ln in lines for m in [re.search(r"model runs so far (\d+)", ln)] if m]
    fs = [float(m.group(1)) for ln in lines for m in [re.search(r"rms\(F\) = ([0-9.eE+-]+)", ln)] if m]
    return dict(newton=max(its) if its else 0, gmres=sum(gm), steps=len(gm), runs=runs[-1] if runs else 0, rmsF=fs[-1] if fs else float("nan"))


def converged_state(out, d_km):
    """the converged point's state file of a sweep folder, or None"""
    try:
        rows = list(csv.DictReader(open(os.path.join(out, "sweep.csv"))))
    except OSError:
        return None
    for r in reversed(rows):
        try:
            if int(float(r["converged"])) == 1:
                f = os.path.join(out, "points", f"state_{int(round(float(r['d_km']) * 10)):05d}.npz")
                return f if os.path.exists(f) else None
        except (KeyError, ValueError):
            continue
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True, help="the start state (converged, at the first T's neighbour)")
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--d-km", type=float, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--p", type=float, nargs="+", required=True, help="the Tsurf values, in order")
    ap.add_argument("--work", default="work/gl_ssa_gl549")
    a = ap.parse_args()
    base = os.path.join(a.work, f"tscan_{a.label}")
    os.makedirs(base, exist_ok=True)
    table = os.path.join(base, "tscan.csv")
    if not os.path.exists(table):
        with open(table, "w") as f:
            f.write("p,converged,newton_its,gmres_its,gmres_steps,gmres_per_step,model_runs,final_rmsF\n")
    state = a.state
    for p in a.p:
        out = os.path.join(base, f"T{p:.4f}")
        t0 = time.time()
        rc, lines = run_sweep(a.cfg, state, p, a.d_km, out)
        sm = summarise(lines)
        new = converged_state(out, a.d_km)
        ok = new is not None
        per = sm["gmres"] / sm["steps"] if sm["steps"] else float("nan")
        row = f"{p:.4f},{int(ok)},{sm['newton']},{sm['gmres']},{sm['steps']},{per:.1f},{sm['runs']},{sm['rmsF']:.3e}"
        with open(table, "a") as f:
            f.write(row + "\n")
        log(f"T = {p:.4f} K: {'converged' if ok else 'NOT converged'}; Newton its {sm['newton']}, GMRES {sm['gmres']} in {sm['steps']} steps "
            f"({per:.1f} per step), {sm['runs']} model runs, last rms(F) {sm['rmsF']:.3e}; {(time.time() - t0) / 60:.0f} min")
        if not ok:
            log("stopping: no converged state at this T")
            break
        state = new
    log(f"table: {table}")
    print(open(table).read())
    return 0


if __name__ == "__main__":
    sys.exit(main())
