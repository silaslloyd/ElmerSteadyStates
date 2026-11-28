#!/bin/bash
# On the Mac: ONE plotly page, the surface elevation and the bed temperature of the +3 K (271.15 K) point before and after its remeshing
# (original mesh black, remeshed red; a third panel zooms on the temperate head so the mesh resolution shows). Built on tethys over ssh
# (plots/remesh_profiles.py), fetched and opened.
#   cd ~/Desktop/ElmerSteadyStates && git pull -q && bash plots/remesh_profiles.sh
#   ZOOM=5 bash plots/remesh_profiles.sh      # the zoom window's half-width in km (default 2)
# TAG (default R0025: the remesh), SWEEP (the original point's sweep folder, default sweep_gl549s100r), N (the state number, d in 100 m, default 05239).
# ORIG (a path under work/gl_ssa_gl549): the original point's file itself, e.g. an extrapolation check's newton/points/state_02254.npz (instead of SWEEP).
D=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
W=work/gl_ssa_gl549
SSH="ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de"
TAG=${TAG:-R0025}
SWEEP=${SWEEP:-sweep_gl549s100r}
N=${N:-05239}
OUT=$W/remesh_$TAG/remesh_profiles_$TAG.html
ORIGF=${ORIG:+$W/$ORIG}; ORIGF=${ORIGF:-$W/$SWEEP/seg_*/points/state_$N.npz}      # the original point: ORIG, else the sweep's
if [ "${REMOTE:-1}" = 1 ]; then
    $SSH slloyd@tethys-3g "bash -lc 'cd $D && git pull -q && python3 plots/remesh_profiles.py \$(ls $ORIGF | head -1) $W/remesh_$TAG/seg_$TAG/points/state_$N.npz --zoom ${ZOOM:-2} --out $OUT'" || exit 1
fi
rsync -av -e "$SSH" "slloyd@tethys-3g:$D/$OUT" ~/Downloads/ || exit 1
open ~/Downloads/remesh_profiles_$TAG.html
