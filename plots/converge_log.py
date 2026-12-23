#!/usr/bin/env python3
"""Is the run converging? Per model-time bin over all runs (meshes) of a job set, from the elmer logs only:
  u      the Stokes solution's norm (Elmer's ComputeChange NRM of stokes-vec, last nonlinear iteration of the step)
  T      the temperature solution's norm (homologous temperature equation)
  zs zb  the free surfaces' norms (every 'free surface' ComputeChange; the first two names found)
  temp   temperate nodes (ColdTempMask: previously temperate)
  GL     grounding-line nodes (RemeshTrigger)
  dZs    max |dZs| per step (StepCheck, m)
  ssa    the largest SSA shelf speed (FSSSAShelf, m/a)
A norm is an rms over the mesh's nodes, so it can jump at a remesh (a new mesh weights regions differently): read its
trend within a mesh. Also printed per mesh: the change per 1000 yr of each norm over the mesh's second half.

    python3 plots/converge_log.py WORKDIR JOBS [--bin 1000] [--t0 YR] [--plot OUT.png [--label L] [--jobs2 J2 --label2 L2]]     (JOBS e.g. 32848,32849,32864; --t0: the
    model time the first run starts at, e.g. 63000 for the -3 K branch)
"""
import glob
import os
import re
import sys

import numpy as np

KEYS = ["u", "T", "zs", "zb", "temp", "GL", "dZs", "ssa"]


def parse(log):
    steps, cur, fsn = [], {}, []
    for line in open(log, errors="replace"):
        if "ComputeChange" in line and "(NRM,RELC)" in line:
            m = re.search(r"\(\s*([0-9.E+-]+)\s+([0-9.E+-]+)\s*\)\s*::\s*(.+)$", line)
            if not m:
                continue
            v, name = float(m.group(1)), m.group(3).strip()
            if name == "stokes-vec":
                cur["u"] = v
            elif name.startswith("homologous temperature"):
                cur["T"] = v
            elif "free surface" in name:
                if name not in fsn:
                    fsn.append(name)
                k = fsn.index(name)
                if k < 2:
                    cur[["zb", "zs"][k] if "sea" in fsn[0] else ["zs", "zb"][k]] = v
        elif "ColdTempMask diag" in line:
            n = re.findall(r"\s(\d+)", line.split(":")[-1])
            if len(n) >= 2:
                cur["temp"] = float(n[1])
        elif "RemeshTrigger: remesh check t" in line:
            m = re.search(r"grounding line \d+ of (\d+) nodes", line)
            if m:
                cur["GL"] = float(m.group(1))
        elif "StepCheck: step check t" in line and "max |dZs|" in line:
            m = re.search(r"max \|dZs\|\s+([0-9.E+-]+)", line)
            if m:
                cur["dZs"] = float(m.group(1))
        elif "FSSSAShelf:" in line and "largest SSA speed" in line:
            m = re.search(r"largest SSA speed:?\s+([0-9.E+-]+)", line)
            if m:
                cur["ssa"] = float(m.group(1))
        elif "MAIN: Time:" in line:
            try:
                t = float(line.split()[-1])
            except ValueError:
                continue
            steps.append((t, dict(cur)))
            cur = {}
    return steps


def compute(wd, jobs, t_start=0.0):
    runs = sorted(r for r in glob.glob(os.path.join(wd, "runs", "*_job*_*"))
                  if any(f"_job{j}_" in os.path.basename(r) for j in jobs))
    t0, allrows, permesh = t_start, [], []
    # each job's true start (TIME_OFFSET in its settings snapshot slurms/scaling_<job>.env): a restart resumes from the
    # last checkpoint, so summing the runs' lengths across jobs overcounts (2.8 kyr up to 32864)
    sl = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(wd))), "slurms")
    offs = {}
    for j in jobs:
        try:
            for line in open(os.path.join(sl, f"scaling_{j}.env"), errors="replace"):
                if line.startswith("TIME_OFFSET="):
                    offs[j] = float(line.split("=", 1)[1])
        except OSError:
            pass
    seen = set()
    for r in runs:
        j_ = next((j for j in jobs if f"_job{j}_" in os.path.basename(r)), None)
        if j_ not in seen:
            seen.add(j_)
            if j_ in offs:
                t0 = offs[j_]
        L = os.path.join(r, "elmer.log")
        if not os.path.exists(L):
            continue
        st = parse(L)
        if not st:
            continue
        # the values logged during a step come BEFORE its MAIN line of the next step: attach them to the previous time
        rows = [(t0 + st[i - 1][0], st[i][1]) for i in range(1, len(st))]
        allrows += [(t, d, r) for t, d in rows]
        dur = st[-1][0]
        if len(rows) > 20:
            half = [x for x in rows if x[0] >= t0 + dur / 2]
            slope = {}
            for k in ("u", "T", "zs", "zb", "temp"):
                pts = [(t, d[k]) for t, d in half if k in d]
                if len(pts) > 5:
                    tt, vv = np.array(pts).T
                    p = np.polyfit(tt, vv, 1)[0] * 1000.0
                    slope[k] = p / max(abs(np.mean(vv)), 1e-30) * 100.0
            permesh.append((os.path.basename(r)[:15], t0 / 1000, dur, slope))
        t0 += dur
    return allrows, permesh, t0


def binned_rates(allrows, b=1000.0):
    """per b-yr bin: each measure's rate (% of its mean per 1000 yr) from a linear fit over the bin's steps, within one
    mesh (Elmer run) only: a bin that a remesh splits uses its longer part (a norm can jump at a remesh)"""
    if not allrows:
        return []
    ts = np.array([t for t, _, _ in allrows])
    out = []
    for a in np.arange(np.floor(ts.min() / b) * b, ts.max() + b, b):
        sel = [(t, d, r) for t, d, r in allrows if a <= t < a + b]
        if not sel:
            continue
        runs = {}
        for t, d, r in sel:
            runs.setdefault(r, []).append((t, d))
        part = max(runs.values(), key=len)
        if len(part) < 6:
            continue
        rate = {}
        for k in ("u", "T", "zs", "zb", "temp"):
            pts = [(t, d[k]) for t, d in part if k in d]
            if len(pts) > 5:
                tt, vv = np.array(pts).T
                rate[k] = np.polyfit(tt, vv, 1)[0] * 1000.0 / max(abs(np.mean(vv)), 1e-30) * 100.0
        out.append((a + b / 2, rate))
    return out


def main(argv):
    wd, jobs = argv[0], argv[1].split(",")
    opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
    b = float(opt("--bin", 1000.0))
    t_start = float(opt("--t0", 0.0))
    allrows, permesh, t_end = compute(wd, jobs, t_start)
    if opt("--plot"):
        sets = [(opt("--label", "run 1"), binned_rates(allrows, b))]
        if opt("--jobs2"):
            sets.append((opt("--label2", "run 2"), binned_rates(compute(wd, opt("--jobs2").split(","))[0], b)))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = {"u": "velocity norm", "T": "temperature norm", "zs": "surface (zs) norm", "zb": "base (zb) norm",
                 "temp": "temperate nodes"}
        fig, ax = plt.subplots(5, 1, figsize=(14, 15), sharex=True)
        for (lab, pm), col in zip(sets, ("tab:red", "tab:blue")):
            for a_, k in zip(ax, names):
                pts = [(tc / 1000, r_[k]) for tc, r_ in pm if k in r_]
                if pts:
                    xx, yy = np.array(pts).T
                    a_.plot(xx, yy, "o-", color=col, ms=4, lw=0.8, label=lab)
        for a_, k in zip(ax, names):
            a_.axhline(0, color="k", lw=0.6)
            a_.set_ylabel(f"{names[k]}\n% per 1000 yr")
            a_.legend(loc="upper right")
        ax[-1].set_xlabel(f"model time (kyr): each point a {b:g}-yr interval, its trend within one mesh")
        fig.suptitle(f"rate of change per {b:g} yr")
        fig.tight_layout()
        fig.savefig(opt("--plot"), dpi=120)
        print(f"-> {opt('--plot')}")
        return
    print(f"# per {b:.0f} yr bin (mean of the steps); model time in kyr at the bin centre")
    print("  t_kyr " + " ".join(f"{k:>11s}" for k in KEYS))
    edges = np.arange(np.floor(t_start / b) * b, t_end + b, b)
    for a in edges[:-1]:
        sel = [d for t, d, _ in allrows if a <= t < a + b]
        if not sel:
            continue
        vals = []
        for k in KEYS:
            v = [d[k] for d in sel if k in d]
            vals.append(f"{np.mean(v):11.5g}" if v else f"{'':>11s}")
        print(f"{(a + b / 2) / 1000:7.2f} " + " ".join(vals))
    print("\n# per mesh, second half: change per 1000 yr in % of the mean (u, T, zs, zb, temperate nodes)")
    for name, ts, dur, s in permesh:
        print(f"{name} start {ts:6.1f} kyr, {dur:7.0f} yr: " + "  ".join(f"{k} {s[k]:+.3f}" for k in s))


if __name__ == "__main__":
    main(sys.argv[1:])
