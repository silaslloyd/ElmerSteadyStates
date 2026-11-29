#!/bin/bash
# On the Mac: ONE plotly page of the leading modes of a finished `ess stability` (Arnoldi) result: for each mode the temperature over the ice
# section, and its Zs and Zb parts along x (slider picks the mode). Built on tethys over ssh (plots/plot_modes_2d.py), fetched and opened.
# A finished Arnoldi has work/gl_ssa_gl549/stability/state_NNNNN/stability.npz (NNNNN = d in 100 m; x = 548.93 - d).
#   cd ~/Desktop/ElmerSteadyStates && git pull -q && bash plots/stability_modes.sh
#   N=02739 bash plots/stability_modes.sh        # another state (default 05239: +3 K, x = 25 km)
#   MODES=10 ROCK=1 bash plots/stability_modes.sh   # more modes (default 6); ROCK=1 adds the bedrock
#   IMAG=1 bash plots/stability_modes.sh        # the imaginary part in the top panel (only for oscillating modes)
D=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
W=work/gl_ssa_gl549
SSH="ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de"
N=${N:-05239}
OUT=$W/stability/state_$N/modes_$N.html
if [ "${REMOTE:-1}" = 1 ]; then
    $SSH slloyd@tethys-3g "bash -lc 'cd $D && git pull -q && python3 plots/plot_modes_2d.py $W/stability/state_$N/stability.npz --modes ${MODES:-6} ${ROCK:+--rock} ${IMAG:+--imag} --out $OUT'" || exit 1
fi
rsync -av -e "$SSH" "slloyd@tethys-3g:$D/$OUT" ~/Downloads/ || exit 1
open ~/Downloads/modes_$N.html
