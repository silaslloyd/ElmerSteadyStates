#!/bin/bash
# Per-step statistics of a running 3D job from its Elmer log alone (no outputs needed):
#   bash jobs/step_stats.sh [JOB] [N] [WORKDIR]
# JOB: default your newest job; N: the last N complete steps (default 20); WORKDIR: default work/coarse_rect_gl549_w130.
# Per step: the model time, the bed nodes previously temperate and the switches this step (cold -> temperate, temperate
# -> cold; ColdTempMask diag, all ranks), the running total of the switches since the run started, the water-sheet
# iterations, the largest surface change |dZs| (step check) and the whole step's solver time. A bed that is warming
# towards melting shows up as C->T switches (the stagnant bed turning temperate), before any output is written.
exec < /dev/null
cd /SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates || exit 1
J=${1:-$(squeue -u $USER -h -o %i | sort -n | tail -1)}
N=${2:-20}
W=${3:-work/coarse_rect_gl549_w130}
D=$(ls -td $W/runs/*_job${J}_*/ 2>/dev/null | head -1)
[ -n "$D" ] || { echo "no run directory of job $J in $W/runs"; exit 1; }
# a run that has only just started (after a remesh or a dt change) has no finished step yet: show the one before it
if [ "$(grep -c 'MAIN: Time:' ${D}elmer.log 2>/dev/null)" -lt 2 ]; then
    P=$(ls -td $W/runs/*_job${J}_*/ | sed -n 2p)
    [ -n "$P" ] && { echo "($(basename $D) has just started: showing the run before it)"; D=$P; }
fi
L=${D}elmer.log
echo "job $J  run $(basename $D)  $(grep 'MAIN: Time:' $L 2>/dev/null | tail -1 | sed 's/MAIN: //')"
[ -f ${D}hydro_overrides_applied ] && echo "applied: $(tr '\n' ';' < ${D}hydro_overrides_applied)"
awk -v N=$N '
  function flush() {
    if (!have) return
    tc += t2c; ct += c2t
    line[++k] = sprintf("%6d %10.1f %9s %7s %7s %8d %8d %6s %8s %7.0f", step, tm, prev, c2t, t2c, ct, tc, sh, dz, st)
  }
  /MAIN: Time:/ { flush(); split($0, a, "Time:"); split(a[2], b, "/"); step = b[1] + 0; have = 1; c2t = t2c = 0; prev = "-"; sh = "-"; dz = "-"; st = 0; next }
  /ColdTempMask diag:/ { n = split($0, f, " "); prev = f[n-5]; t2c += f[n-2]; c2t += f[n-1] }
  /Sheet solver iteration:/ { sh = $NF }
  /step check t.*max \|dZs\|/ { s = $0; sub(/.*step check t */, "", s); tm = s + 0; sub(/.*max \|dZs\| */, "", s); split(s, q, " "); dz = q[1] }
  /Solver time/ { st += $(NF-1) }
  END { printf "%6s %10s %9s %7s %7s %8s %8s %6s %8s %7s\n", "step", "t (yr)", "prev temp", "C->T", "T->C", "sum C->T", "sum T->C", "sheet", "|dZs| m", "step s"
        for (i = (k > N ? k - N + 1 : 1); i <= k; i++) print line[i]
        print "(the last step shown is complete; the one running now is not listed)" }
' $L
