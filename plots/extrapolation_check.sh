#!/bin/bash
# On the Mac: the extrapolation check (plots/extrapolation_check.py) on a finished sweep, built on tethys over ssh, fetched, opened.
# SWEEP: the sweep's letter (default q = +2 K, 270.15 K; p +1, r +3, t +4, m n o -1 -2 -3) or base (268.15 K).
#   cd ~/Desktop/ElmerSteadyStates && git pull && bash plots/extrapolation_check.sh
#   SWEEP=r ORDERS="1 2" bash plots/extrapolation_check.sh
#   NEXT=6 STEP=25 bash plots/extrapolation_check.sh   # only 6 profiles, 25 km apart (default: every 12.5 km down to the grounding line)
#   HEAD=350 bash plots/extrapolation_check.sh   # a single extrapolation: the head at 350 km
#   HEAD="275 325 375" bash plots/extrapolation_check.sh   # several, on one page
#   EXTRA="work/gl_ssa_gl549/extrap_sweep_gl549s100q_h350/newton/points/state_01989.npz" HEAD=500 bash plots/extrapolation_check.sh   # more solved states (e.g. an extrapolation check's)
#   RETRO=1 bash plots/extrapolation_check.sh   # instead: each solved point predicted from the ones before it
#   REMOTE=0 bash plots/extrapolation_check.sh     # only fetch and open
D=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
W=work/gl_ssa_gl549
SSH="ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de"
SWEEP=${SWEEP:-q}
ORDERS=${ORDERS:-"2"}
OUT=$W/extrapolation_check_$SWEEP.html
if [ $SWEEP = base ]; then
    S="$W/sweep_gl549s100/seg_s*/points/state_*.npz $W/sweep_gl549s100_25/seg_u*/points/state_*.npz"
else
    S="$W/sweep_gl549s100$SWEEP/seg_*/points/state_*.npz"
fi
S="$S $EXTRA"
HEADS=""; for h in $HEAD; do HEADS="$HEADS --head $h"; done        # HEAD may list several: HEAD="275 325 375"
if [ "${REMOTE:-1}" = 1 ]; then
    $SSH slloyd@tethys-3g "bash -lc 'cd $D && git pull -q; python3 plots/extrapolation_check.py $S --orders $ORDERS --margin ${MARGIN:-2} --zs-min ${ZSMIN:-4} $HEADS ${NEXT:+--next $NEXT} --step ${STEP:-12.5} ${RETRO:+--retro} --out $OUT'" || exit 1
fi
rsync -av -e "$SSH" "slloyd@tethys-3g:$D/$OUT" ~/Downloads/ || exit 1
open ~/Downloads/extrapolation_check_$SWEEP.html
