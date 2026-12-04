#!/bin/bash
# On the Mac: the line plots of the running transients (Tb(x), Zs(x) coloured by model time, a column per run; built on tethys by plots/plot_transient_lines.py,
# one small html). RMS=1 also plots the rms change per chunk against time from the slurm logs (plots/plot_transient_progress.py).
#   cd ~/Desktop/ElmerSteadyStates && git pull -q && bash plots/transient_progress.sh
#   JOBS="32663 32664 32697" RUNS="transient_R0352dt1 transient_R0450dt1+transient_R0450dt5" EVERY=5 EVERY_LATE=1 bash plots/transient_progress.sh   (A+B: B continues A in one column)
D=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
SSH="ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de"
JOBS=${JOBS:-"32663 32664 32697"}
RUNS=${RUNS:-"transient_R0352dt1 transient_R0450dt1+transient_R0450dt5"}
mkdir -p /tmp/transients
LOGS=""; for j in $JOBS; do LOGS="$LOGS slurms/gl_transient_$j.out"; done
RP=""; for r in $RUNS; do RP="$RP work/gl_ssa_gl549/${r//+/+work/gl_ssa_gl549/}"; done
$SSH slloyd@tethys-3g "bash -lc 'cd $D && git pull -q && EVERY=${EVERY:-5} EVERY_LATE=${EVERY_LATE:-1} ${T_OFFSET:+T_OFFSET=$T_OFFSET} python3 plots/plot_transient_lines.py $RP transient_lines.html'" || exit 1
rsync -av -e "$SSH" "slloyd@tethys-3g:$D/transient_lines.html" /tmp/transients/ || exit 1
[ -n "$RMS" ] && for j in $JOBS; do rsync -q -e "$SSH" "slloyd@tethys-3g:$D/slurms/gl_transient_$j.out" /tmp/transients/ || exit 1; done
open /tmp/transients/transient_lines.html
[ -n "$RMS" ] && python3 plots/plot_transient_progress.py $(for j in $JOBS; do echo /tmp/transients/gl_transient_$j.out; done) /tmp/transients/transient_progress.html
