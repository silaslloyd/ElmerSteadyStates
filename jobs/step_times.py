#!/usr/bin/env python3
"""Wall-clock time of each sweep step, per job: the time between consecutive 'converged' / 'FAILED' lines of a slurm log
(the first step of a job: from the first timed line of the log, which includes the set-up). Logs: slurms/gl_sweep_*, gl_bisect_*, gl_extrap_newton_*.
Log lines carry a time of day only: a time smaller than the line before is a midnight rollover.
    cd <the repo> && python3 jobs/step_times.py            # every job, every step, then one summary line per job
    python3 jobs/step_times.py 32483 32484                  # only these jobs
"""
import glob
import os
import re
import sys

XGL = 548.93
TIME = re.compile(r"^(\d\d):(\d\d):(\d\d)\s")
STEP = re.compile(r"sweep: (bisect )?d = ([0-9.]+) km: (converged|FAILED)(.*)")
RES = re.compile(r"RESULT head ([0-9.]+) km")
want = set(sys.argv[1:])


def hms(s):
    return f"{int(s // 3600)}h{int(s % 3600 // 60):02d}m"


rows = []
for f in sorted(glob.glob("slurms/gl_sweep_*.out") + glob.glob("slurms/gl_bisect_*.out") + glob.glob("slurms/gl_extrap_newton_*.out"),
                key=lambda p: int(re.search(r"(\d+)\.out$", p).group(1))):
    job = re.search(r"(\d+)\.out$", f).group(1)
    if want and job not in want:
        continue
    kind = os.path.basename(f).split("_")[1]
    t0 = None
    day = 0.0
    last = None
    prev_t = None
    steps = []
    for line in open(f, errors="replace"):
        m = TIME.match(line)
        if m:
            t = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
            if last is not None and t < last:
                day += 86400.0
            last = t
            if t0 is None:
                t0 = t + day
                prev_t = t0
        if last is None:
            continue
        now = last + day
        s = STEP.search(line)
        r = RES.search(line)
        if s:
            d = float(s[2])
            steps.append((XGL - d, now - prev_t, ("bisect " if s[1] else "") + s[3], s[4].strip()[:60]))
            prev_t = now
        elif r:
            steps.append((float(r[1]), now - prev_t, "result", ""))
            prev_t = now
    if steps:
        rows.append((job, kind, steps))

for job, kind, steps in rows:
    print(f"== job {job} ({kind})")
    for x, dt, what, extra in steps:
        print(f"   x = {x:7.2f} km  {hms(dt):>7}  {what} {extra}")
    dts = [s[1] for s in steps[1:]] or [steps[0][1]]          # without the first step (set-up included)
    print(f"   {len(steps)} steps; per step (first excluded): mean {hms(sum(dts) / len(dts))}, min {hms(min(dts))}, max {hms(max(dts))}")
