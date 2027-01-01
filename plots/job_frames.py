#!/usr/bin/env python3
"""All the outputs of one job, across its remeshes, or of a run made of several jobs (restarts): every run directory
of the job(s) (runs/*_job<JOB>_*: one per mesh with `ess run --remesh-auto`) packed with plots/vtu_frames.py into
OUTBASE_seg001.npz, OUTBASE_seg002.npz, .. in time order, each with its true model time. plots/plot_state_3d.py takes
them all at once (one page, the mesh changing where the run remeshed):

    python3 plots/job_frames.py WORKDIR JOB[,JOB2,..] OUTBASE [--every N | --every-yr Y | --last N] [--t0 T0]
        [--from T1] [--to T2] [--phase P] [--first]   (with --every-yr: only the times P + k Y from T1 to T2, model time;
        without it, --from / --to: every output in T1..T2, the run directories outside it not read;
        --first: and the run's first step)
                                [vtu_frames options]
    python3 plots/plot_state_3d.py OUTBASE_seg*.npz ...

Times: each run directory's start time is read from its parameters.lua (ess_sl_off / ess_acc_off: the model time the
run started at, with --sea-level / --accumulation, also after restarts with TIME_OFFSET); without them the times the
earlier segments ran (their logs' last "MAIN: Time") plus T0 (--t0, default 0).
Several jobs (a run restarted from a checkpoint): in the order given; a job's frames after the next job's start are
left out (the restart replaced them).
--every N: every N-th regular output, counted across all segments (and the very last); each segment's first step on
its new mesh (basestart, see ess/elmer.py) is always kept. Default 1: every output. --every-yr Y instead: for each
multiple of Y yr of model time (e.g. 1000: 1000, 2000, ..) the output nearest it (within Y/2; restarted runs write
off the multiples), whatever the segments, and nothing else (no first steps on new meshes, not the last output). --last N: only the
last N outputs (and the first step of a mesh only when its segment holds one of them).
The new segments are written under temporary names and replace the old OUTBASE_seg*.npz (all of them, also another
job's) only at the end, so a glob never mixes sets and a download during packing still gets the old, complete set.
"""
import glob
import shutil
import json
import os
import re
import subprocess
import sys

import numpy as np


def start_time(d):
    """the model time a run directory started at (its parameters.lua's ess_sl_off / ess_acc_off), or None"""
    try:
        lua = open(os.path.join(d, "parameters.lua")).read()
    except OSError:
        return None
    m = re.search(r"^ess_t_start\s*=\s*(\S+)", lua, re.M) or re.search(r"^ess_(?:sl|acc)_off\s*=\s*(\S+)", lua, re.M)
    return float(m.group(1)) if m else None


def log_starts(job):
    """the start times of a job's Elmer runs from its ess logs (slurms/scaling_<job>_*.log: each run's
    "run: until t = .. yr: N steps of .. yr from t = T" line, in order), for runs made before parameters.lua carried
    ess_t_start"""
    out = []
    for lg in sorted(glob.glob(os.path.join("slurms", f"scaling_{job}_*.log")), key=os.path.getmtime):
        if lg.endswith("_setup.log"):
            continue
        for ln in open(lg, errors="replace"):
            m = re.search(r"run: until t = \S+ yr: \d+ steps of \S+ yr from t = (\S+)", ln)
            if m:
                out.append(float(m.group(1)))
    return out


def run_length(d):
    """the model time a run directory covered (its log's last MAIN: Time): read from the end of the log (the logs run to
    gigabytes: scanning them whole took most of the packing time); the whole log only if the end holds no Time line"""
    log = os.path.join(d, "elmer.log")
    if not os.path.exists(log):
        return 0.0
    pat = re.compile(rb"^\s*MAIN: Time: \d+/\d+:\s+(\S+)", re.M)
    size = os.path.getsize(log)
    with open(log, "rb") as f:
        for back in (4 << 20, 64 << 20, size):
            f.seek(max(0, size - back))
            hits = pat.findall(f.read())
            if hits:
                return float(hits[-1])
            if back >= size:
                break
    return 0.0


def main():
    a = sys.argv[1:]
    if len(a) < 3:
        raise SystemExit(__doc__)
    work, jobs, outbase = a[0], [j for j in a[1].split(",") if j], a[2]
    rest = a[3:]
    t0 = 0.0
    if "--t0" in rest:
        k = rest.index("--t0")
        t0 = float(rest[k + 1])
        del rest[k:k + 2]
    first = "--first" in rest                      # --first (with --every-yr): the run's first step too (segment 1's
    if first:                                      # first step on its mesh, basestart)
        rest.remove("--first")
    every_yr = None                                # --every-yr Y: the outputs at multiples of Y yr (model time)
    if "--every-yr" in rest:
        k = rest.index("--every-yr")
        every_yr = float(rest[k + 1])
        del rest[k:k + 2]
    last = None                                    # --last N: only the last N outputs (across all segments)
    if "--last" in rest:
        k = rest.index("--last")
        last = max(1, int(rest[k + 1]))
        del rest[k:k + 2]
    phase = 0.0                                    # --phase P (with --every-yr Y): the times P + k Y instead of k Y
    if "--phase" in rest:
        k = rest.index("--phase")
        phase = float(rest[k + 1])
        del rest[k:k + 2]
    tlo, thi = -np.inf, np.inf                     # --from T1 --to T2 (with --every-yr): only those model times
    for nm in ("--from", "--to"):
        if nm in rest:
            k = rest.index(nm)
            v = float(rest[k + 1])
            del rest[k:k + 2]
            if nm == "--from":
                tlo = v
            else:
                thi = v
    every = 1
    if "--every" in rest:
        k = rest.index("--every")
        every = max(1, int(rest[k + 1]))
        del rest[k:k + 2]
    segs = []                                      # (job index, run dir, start time, length)
    off = t0
    for ji, job in enumerate(jobs):
        dirs = sorted(glob.glob(os.path.join(work, "runs", f"*_job{job}_*")))
        if not dirs:
            raise SystemExit(f"no run directories of job {job} in {work}/runs")
        ls_ = log_starts(job)                      # older runs: the start times from the job's own log, one per run
        if ls_ and len(ls_) != len(dirs):
            print(f"  job {job}: {len(dirs)} run directories but {len(ls_)} start lines in its log: not used")
            ls_ = []
        for q, d in enumerate(dirs):
            ts = start_time(d)
            if ls_ and (ts is None or (ts == 0.0 and ls_[q] != 0.0)):
                # the job log's start line: parameters.lua's ess_t_start was 0 for runs whose model had no
                # sea-level / accumulation schedule (ess/cli.py set model.time_offset only for those; fixed 21 Dec)
                ts = ls_[q]
            off = ts if ts is not None else off
            ln = run_length(d)
            segs.append((ji, d, off, ln))
            print(f"  job {job} run {os.path.basename(d)}: t {off:g} .. {off + ln:g} yr"
                  + ("" if ts is not None else " (start time from the run lengths before it)"))
            off += ln
    # a job's segments end where the next job starts (a restart from a checkpoint replaced the rest)
    cut = {}
    for ji in range(len(jobs) - 1):
        nxt = [s for s in segs if s[0] == ji + 1]
        if nxt:
            cut[ji] = nxt[0][2]
    here = os.path.dirname(os.path.abspath(__file__))
    counts = [len(glob.glob(os.path.join(d, "base_t*.pvtu"))) for _, d, _, _ in segs]
    total = sum(counts)
    pick = {}                                      # --every-yr: (segment, output) -> kept
    if every_yr:
        # every output's model time (ts + its step x dt); for each multiple m of Y the output nearest m (within Y/2;
        # one output never stands for two multiples): runs restarted at odd times (step-check dt changes, remeshes)
        # write at times off the multiples, e.g. 27631 for 27500. Not the very last output, nor a mesh's first step.
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from vtu_frames import output_steps, run_timing
        cand = []                                  # (time, segment index, output index)
        for k, ((ji, d, ts, ln), nv) in enumerate(zip(segs, counts)):
            tmax = cut.get(ji)
            if tmax is not None and ts >= tmax - 1e-9:
                continue
            ev, dt_, of_ = run_timing(d)
            sched = output_steps(d)
            stp = (lambda q: sched[q - 1]) if sched else (lambda q: of_ + 1 + (q - 1) * ev)
            for n in range(nv):
                tn = ts + stp(n + 1) * dt_
                if tmax is None or tn <= tmax + 1e-6:
                    cand.append((tn, k, n))
        if cand:
            tc = np.array([c[0] for c in cand])
            for m in phase + np.arange(np.ceil((tc.min() - phase) / every_yr),
                                       np.floor((tc.max() - phase) / every_yr) + 1) * every_yr:
                i = int(np.argmin(np.abs(tc - m)))
                if abs(tc[i] - m) <= every_yr / 2 and (cand[i][1], cand[i][2]) not in pick:
                    pick[(cand[i][1], cand[i][2])] = (m, tc[i])
        pick = {kn: v for kn, v in pick.items() if tlo - 1e-6 <= v[0] <= thi + 1e-6}
        for (k, n), (m, tn) in sorted(pick.items()):
            print(f"  {m:g} yr: segment {k + 1} output {n + 1} (t {tn:g} yr)")
    g0, made = 0, []
    ipath = f"{outbase}_index.json"                # which run / command / outputs each pack of the last call came from
    try:
        prev_index = json.load(open(ipath))
    except (OSError, ValueError):
        prev_index = {}
    new_index = {}
    for k, ((ji, d, ts, ln), nv) in enumerate(zip(segs, counts), 1):
        if every_yr:
            keep = [n for n in range(nv) if (k - 1, n) in pick]
        else:
            keep = [n for n in range(nv) if (g0 + n) % every == 0 or g0 + n == total - 1]
        if last is not None:
            keep = [n for n in range(nv) if g0 + n >= total - last]
        g0 += nv
        in_range = True
        if not every_yr and (np.isfinite(tlo) or np.isfinite(thi)):
            # --from / --to without --every-yr: only the outputs in that model-time range; segments wholly outside it
            # are not read at all (their start step too)
            if ts + ln < tlo - 1e-6 or ts > thi + 1e-6:
                print(f"segment {k}: {os.path.basename(d)}: t {ts:g} .. {ts + ln:g} yr, outside --from/--to: skipped")
                continue
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from vtu_frames import output_steps, run_timing
            ev, dt_, of_ = run_timing(d)
            sched = output_steps(d)
            stp = (lambda q: sched[q - 1]) if sched else (lambda q: of_ + 1 + (q - 1) * ev)
            keep = [n for n in keep if tlo - 1e-6 <= ts + stp(n + 1) * dt_ <= thi + 1e-6]
            in_range = tlo - 1e-6 <= ts <= thi + 1e-6        # the segment's first step (basestart) inside the range
        tmax = cut.get(ji)
        if tmax is not None and ts >= tmax - 1e-9:
            print(f"segment {k}: {os.path.basename(d)}: t {ts:g} yr, after job {jobs[ji + 1]}'s start: left out")
            continue
        print(f"segment {k}: {os.path.basename(d)}: {nv} outputs ({len(keep)} kept), t {ts:g} .. {ts + ln:g} yr")
        has_start = bool(glob.glob(os.path.join(d, "basestart_t*.pvtu")))   # the first step on its mesh (always packed)
        first_here = first and every_yr and k == 1 and has_start      # --first: the run's very first step
        if keep or first_here or (has_start and in_range and last is None and not every_yr):   # --last / --every-yr: segments without kept
            #                                                           outputs left out
            out = f"{outbase}_seg{len(made) + 1:03d}.npz.part.npz"   # renamed when all are done (a download
                                                                      # meanwhile still finds the old set)
            # up to and including the next job's start: that job continues from this output (its own first frame
            # is a step later), so the output at the restart time is this job's
            extra = ["--tmax", repr(tmax + 1e-6)] if tmax is not None else []
            cmd = ([sys.executable, os.path.join(here, "vtu_frames.py"), d, out, "--t0", repr(ts),
                    "--keep", ",".join(map(str, keep))] + (["--no-start"] if (every_yr and not first_here) or not in_range
                                                         else []) + extra + rest)
            # reuse: a pack of the previous call made with the same command from the same, unchanged outputs (the run
            # directory's newest output file) is linked in, not packed again (a running job adds outputs only to
            # its newest run: every other segment is unchanged)
            vt = glob.glob(os.path.join(d, "base_t*.pvtu")) + glob.glob(os.path.join(d, "surface_t*.pvtu"))
            rkey = json.dumps([os.path.abspath(d), cmd[4:], max((os.path.getmtime(v) for v in vt), default=0.0)])
            hit = next((old for old, k_ in prev_index.items() if k_ == rkey and os.path.exists(old)), None)
            if hit is not None:
                if os.path.exists(out):
                    os.remove(out)
                try:
                    os.link(hit, out)
                except OSError:
                    shutil.copyfile(hit, out)
                print(f"  unchanged since the last pack: {os.path.basename(hit)} reused")
                made.append(out)
                new_index[out[:-len(".part.npz")]] = rkey
                continue
            r = subprocess.run(cmd)
            if r.returncode == 0:
                made.append(out)
                new_index[out[:-len(".part.npz")]] = rkey
    final = [m[:-len(".part.npz")] for m in made]
    for old in glob.glob(f"{outbase}_seg*.npz"):     # the old set (also another job's), then the new one in place
        if old not in made:
            os.remove(old)
    for m, f in zip(made, final):
        os.replace(m, f)
    json.dump(new_index, open(ipath, "w"))
    print("packed: " + " ".join(final))


if __name__ == "__main__":
    main()
