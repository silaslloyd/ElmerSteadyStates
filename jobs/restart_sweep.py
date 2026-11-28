#!/usr/bin/env python3
"""Print (do not run) the commands that replace a running sweep job by one with other steps, carried on from its newest converged point.
The settings (branch, band widths, head band, map steps, Newton limits) are read from the old job's log; the output goes to a new folder.
    cd <the repo> && python3 jobs/restart_sweep.py 32479 25        # old job id, new step in km
"""
import glob
import os
import re
import sys

job, step = sys.argv[1], sys.argv[2]
log = f"slurms/gl_sweep_{job}.out"
text = open(log, errors="replace").read()
m = re.search(r"sweep on (\S+) from (\S+): grounding line ([\d.]+) km, d ([\d.]+) -> (\S+) km in ([\d.]+) km steps; 125 m band (\S+) km below / (\S+) km above"
              r" the grounding line \(graded (\S+) km\); head band (\S+) m, segments of (\S+) km \(\+ (\S+) km\); map (\d+) steps; steps halved above (\d+) Newton its "
              r"\(floor (\S+) km\); bisect to (\S+) km", text)
c = re.search(r"base config (\S+?)sweep_(\S+)\.toml", text)
if not m or not c:
    sys.exit(f"{log}: no 'sweep on' / 'base config' lines found")
tag, start, glkm, d0, dend, oldstep, below, above, grade, fine, span, pad, maps, itsmax, floor, bisect = m.groups()
out = c.group(2)
pts = []
for f in glob.glob(f"work/gl_ssa_gl549/sweep_{out}/seg_*/points/state_*.npz"):
    pts.append((int(re.search(r"state_(\d+)\.npz", f).group(1)), f))
if not pts:
    sys.exit(f"no points under work/gl_ssa_gl549/sweep_{out}/")
n, f = min(pts)                                   # the sweep goes towards the grounding line: the smallest d is the newest
new = out + "x" if not out.endswith("x") else out + "2"
print(f"# old job {job}: {tag}, folder sweep_{out}, steps {oldstep} km; newest point {f} (d = {n / 10:g} km, head x = {float(glkm) - n / 10:g} km)")
print(f"# new: steps {step} km, folder sweep_{new}")
print(f"scancel {job}")
print(f"cd {os.getcwd()} && git pull -q && TAG={tag} OUT={new} TAGP=w STEP={step} FROM_POINT={f} BELOW={below} ABOVE={above} GRADE={grade} FINE={fine} PAD={pad} "
      f"MAP_STEPS={maps} ITS_MAX={itsmax} FLOOR={floor} BISECT={bisect} sbatch --job-name=glsw-{tag[-1]}-{step} jobs/gl_sweep.cmd")
