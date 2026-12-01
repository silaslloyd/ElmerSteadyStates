#!/bin/bash
# On the Mac: ONE plotly page of the leading modes of a finished `ess stability` (Arnoldi) result: for each mode the temperature over the ice
# section, and its Zs and Zb parts along x (slider picks the mode). Built on tethys over ssh (plots/plot_modes_2d.py), fetched and opened.
# A finished Arnoldi has work/gl_ssa_gl549/stability/state_NNNNN/stability.npz (NNNNN = d in 100 m; x = 548.93 - d).
#   cd ~/Desktop/ElmerSteadyStates && git pull -q && bash plots/stability_modes.sh
#   N=02739 bash plots/stability_modes.sh        # another state (default 05239: +3 K, x = 25 km)
#   MODES=10 ROCK=1 bash plots/stability_modes.sh   # more modes (default 6); ROCK=1 adds the bedrock
#   IMAG=1 bash plots/stability_modes.sh         # the imaginary part in the top panel (only for oscillating modes)
#   STATE=work/gl_ssa_gl549/remesh_R0500p/seg_R0500p/points/state_00489.npz N=00489 ALL=1 bash plots/stability_modes.sh   # a run still going (no stability.npz yet): the state it linearised at
#   ALL=1 bash plots/stability_modes.sh          # every Ritz pair of the Arnoldi checkpoint (20, not only the 10 stability.npz keeps); MODES=n for fewer
D=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
W=work/gl_ssa_gl549
SSH="ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de"
N=${N:-05239}
if [ -n "$ALL" ]; then
    # ALL=1: plots/stability_all_modes.py first (stability_all.npz: the first MODES (20) Ritz pairs of arnoldi.npz, vectors included)
    PRE="python3 plots/stability_all_modes.py $W/stability/state_$N --modes ${MODES:-20} ${STATE:+--state $STATE} &&"
    FILE=stability_all.npz; PAGE=modes_all_$N.html
else
    PRE=""; FILE=stability.npz; PAGE=modes_$N.html
fi
OUT=$W/stability/state_$N/$PAGE
NM=${MODES:-$([ -n "$ALL" ] && echo 20 || echo 6)}        # the number of modes: 6, or 20 with ALL=1
if [ "${REMOTE:-1}" = 1 ]; then
    $SSH slloyd@tethys-3g "bash -lc 'cd $D && git pull -q && $PRE python3 plots/plot_modes_2d.py $W/stability/state_$N/$FILE --modes $NM ${ROCK:+--rock} ${IMAG:+--imag} --out $OUT'" || exit 1
fi
rsync -av -e "$SSH" "slloyd@tethys-3g:$D/$OUT" ~/Downloads/ || exit 1
open ~/Downloads/$PAGE
