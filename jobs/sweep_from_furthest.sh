#!/bin/bash
# Continue a surface-temperature offset's sweep from its FURTHEST converged point (the largest head x, consistent or not) in big steps to the end
# (the head at the grounding line, d = 0): jobs/gl_sweep.cmd with FROM_POINT = that point, no bisection (every point is wanted as it comes).
# Finds the point itself in the offset's sweep.csv / bisect.csv files (its own sweeps, bisections, extrapolation checks, continuations; never the
# output of an earlier run of this script, so a resubmission starts from the same point and resumes).
#   cd /SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates && git pull -q && K=r bash jobs/sweep_from_furthest.sh      # picks the point and submits
#   DRY=1 K=r bash jobs/sweep_from_furthest.sh        # only print the point and the sbatch line
# K: the offset's letter (p +1 K, q +2, r +3, t +4, m -1, n -2; default r), STEP (km, default 50), D_END (km, default 0), OUT (default gl549s100<K>_f<STEP>),
# TAGP (segment prefix, default f<K>: never one another sweep used; the script refuses a used one), SPAN (km of head range per segment, default 2 steps).
set -e
cd "$(dirname "$0")/.."
K=${K:-r}
STEP=${STEP:-50}
W=work/gl_ssa_gl549
B=gl549s100$K
OUT=${OUT:-${B}_f$STEP}
TAGP=${TAGP:-f$K}
if ls -d $W/${TAGP}[0-9][0-9][0-9][0-9] > /dev/null 2>&1 && [ ! -d $W/sweep_$OUT ]; then
    echo "segment prefix $TAGP is in use in $W by another sweep (set TAGP=...)"; exit 1
fi
PICK=$(python3 - <<PY
import csv, glob, os
W, B = "$W", "$B"
pats = [f"{W}/sweep_{B}/seg_*/sweep.csv", f"{W}/sweep_{B}/seg_*/bisect.csv", f"{W}/sweep_{B}/seg_*/bisect_*/bisect.csv",
        f"{W}/extrap_sweep_{B}*_h*/newton/sweep.csv"]
pats += [f"{W}/sweep_{B}{s}/seg_*/{n}" for s in ("_x", "_c", "_cx", "_c*") for n in ("sweep.csv", "bisect.csv", "bisect_*/bisect.csv")]
best = None
for p in pats:
    for f in sorted(glob.glob(p)):
        if "_f" in f.split(f"sweep_{B}")[-1].split("/")[0]:
            continue
        for r in csv.DictReader(open(f)):
            try:
                if int(float(r["converged"])) != 1:
                    continue
                st = os.path.join(os.path.dirname(f), "points", f"state_{int(round(float(r['d_km']) * 10)):05d}.npz")
                if not os.path.exists(st):
                    continue
                h = float(r["x_head_km"])
                if best is None or h > best[0]:
                    best = (h, float(r["d_km"]), r.get("consistent", "?"), st)
            except (KeyError, ValueError):
                continue
if best is None:
    raise SystemExit("no converged point found")
print(f"{best[0]:.2f} {best[1]:g} {best[2]} {best[3]}")
PY
)
read HEAD DST CONS STATE <<< "$PICK"
echo "$B: the furthest converged point: head x = $HEAD km (d = $DST km), $([ "$CONS" = 1 ] && echo consistent || echo inconsistent): $STATE"
echo "sweep to d = ${D_END:-0} km in ${STEP} km steps; output $W/sweep_$OUT, segment prefix $TAGP"
CMD="TAG=$B OUT=$OUT TAGP=$TAGP STEP=$STEP D_END=${D_END:-0} FROM_POINT=$STATE BISECT=0 BISECT_SPAWN=0 ${SPAN:+SPAN=$SPAN} sbatch --job-name=glsw-$K-$STEP jobs/gl_sweep.cmd"
echo "$CMD"
[ -n "$DRY" ] || eval "$CMD"
