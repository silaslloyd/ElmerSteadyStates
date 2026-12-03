#!/bin/bash
# On the Mac: the surface profile and basal temperature of one or more steady states (plots/plot_state_lines.py, built on tethys, only the small html comes over).
#   cd ~/Desktop/ElmerSteadyStates && git pull -q && bash plots/state_lines.sh
#   STATES="work/gl_ssa_gl549/sweep_gl549s100p_g500/seg_sm0500/points/state_00449.npz work/gl_ssa_gl549/sweep_gl549s100p_g500/seg_sm0500/points/state_00469.npz" bash plots/state_lines.sh
#   X_MIN=480 X_MAX=560 bash plots/state_lines.sh        # zoom (km)
# Default: the Tsurf 269.15 K, head 503.94 km state (d = 44.93 km), the end of the 269.15 K sweep's first segment.
D=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
SSH="ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de"
STATES=${STATES:-work/gl_ssa_gl549/sweep_gl549s100p_g500/seg_sm0500/points/state_00449.npz}
NAME=${NAME:-state_lines}
$SSH slloyd@tethys-3g "bash -lc 'cd $D && git pull -q; X_MIN=$X_MIN X_MAX=$X_MAX python3 plots/plot_state_lines.py $STATES /tmp/$NAME.html && cp /tmp/$NAME.html $D/$NAME.html'" || exit 1
rsync -av -e "$SSH" "slloyd@tethys-3g:$D/$NAME.html" ~/Downloads/ || exit 1
open ~/Downloads/$NAME.html
