#!/bin/bash
# On the Mac: the full section page (plots/plot_section.py: temperature, velocities, slider over the states) of a remeshed sweep point,
# with the sweep's original point before it for comparison. Built on tethys over ssh, fetched, opened.
#   cd ~/Desktop/ElmerSteadyStates && git pull -q && bash plots/remesh_page.sh
#   TAG=R0025 SWEEP=sweep_gl549s100r N=05239 bash plots/remesh_page.sh
#   XR="0 100" bash plots/remesh_page.sh      # only x = 0..100 km (the refined band is at the head)
# TAG: the remesh's tag (default R0025); SWEEP: the original point's sweep folder (default sweep_gl549s100r, +3 K = 271.15 K);
# N: the state number, d in units of 100 m (default 05239); XR: "xmin xmax" in km (default: whole section). REMOTE=0: only fetch and open.
TAG=${TAG:-R0025}
SWEEP=${SWEEP:-sweep_gl549s100r}
N=${N:-05239}
R=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
W=work/gl_ssa_gl549
SSH="ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de"
OUT=$W/remesh_$TAG/remesh_$TAG.html
if [ "${REMOTE:-1}" = 1 ]; then
    $SSH slloyd@tethys-3g "bash -lc 'cd $R && git pull -q && python3 plots/plot_section.py \$(ls $W/$SWEEP/seg_*/points/state_$N.npz | head -1) $W/remesh_$TAG/seg_$TAG/points/state_$N.npz ${XR:+--x $XR} --out $OUT'" || exit 1
fi
rsync -av -e "$SSH" "slloyd@tethys-3g:$R/$OUT" ~/Downloads/ || exit 1
open ~/Downloads/remesh_$TAG.html
