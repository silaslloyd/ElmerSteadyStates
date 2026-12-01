#!/bin/bash
# On the Mac: ONE plotly page of a remeshed point (surface elevation, bed temperature, basal melt rate, and the last two zoomed on the temperate
# head so the 20 m mesh shows), the original mesh black, the remeshed red. Nothing runs on tethys but a short ls: the state files are copied
# to /tmp/remesh_<TAG>/ and plotted here (plots/remesh_profiles.py).
#   cd ~/Desktop/ElmerSteadyStates && git pull -q && bash plots/remesh_profiles.sh
#   TAG=R0352 N=01974 NOORIG=1 bash plots/remesh_profiles.sh    # only the remeshed state (no original to compare)
#   ZOOM=5 bash plots/remesh_profiles.sh      # the zoom window's half-width in km (default 2)
#   ALL=1 bash plots/remesh_profiles.sh       # every remeshed state (R0025 R0275 R0323 R0352 R0371 R0450 R0480 R0500p), one page each, only the remeshed state
#   REMOTE=0 ...                              # reuse the files already copied
# TAG (default R0025: the remesh), SWEEP (the original point's sweep folder, default sweep_gl549s100r), N (the state number, d in 100 m, default 05239).
# ORIG (a path under work/gl_ssa_gl549): the original point's file itself, e.g. an extrapolation check's newton/points/state_02254.npz (instead of SWEEP).
D=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
W=work/gl_ssa_gl549
SSH="ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de"
if [ -n "$ALL" ]; then
    PAGES=""
    for tn in ${TAGS:-R0025:05239 R0275:02739 R0323:02254 R0352:01974 R0450:00989 R0480:00689 R0500p:00489 R0371:01776}; do
        t=${tn%%:*}; n=${tn##*:}
        L=/tmp/remesh_$t; mkdir -p $L
        if [ "${REMOTE:-1}" = 1 ]; then
            rsync -a -e "$SSH" "slloyd@tethys-3g:$D/$W/remesh_$t/seg_$t/points/state_$n.npz" $L/remesh.npz || { echo "$t: no state, skipped"; continue; }
        fi
        python3 plots/remesh_profiles.py $L/remesh.npz --zoom ${ZOOM:-2} --out ~/Downloads/remesh_profiles_$t.html && PAGES="$PAGES $HOME/Downloads/remesh_profiles_$t.html"
    done
    [ -n "$PAGES" ] && open $PAGES
    exit 0
fi
TAG=${TAG:-R0025}
SWEEP=${SWEEP:-sweep_gl549s100r}
N=${N:-05239}
LOC=/tmp/remesh_$TAG
ORIGF=${ORIG:+$W/$ORIG}; ORIGF=${ORIGF:-$W/$SWEEP/seg_*/points/state_$N.npz}      # the original point: ORIG, else the sweep's
mkdir -p $LOC
if [ "${REMOTE:-1}" = 1 ]; then
    rsync -a -e "$SSH" "slloyd@tethys-3g:$D/$W/remesh_$TAG/seg_$TAG/points/state_$N.npz" $LOC/remesh.npz || exit 1
    if [ -z "$NOORIG" ]; then
        P=$($SSH slloyd@tethys-3g "ls $D/$ORIGF | head -1")
        [ -n "$P" ] || { echo "no original state matches $ORIGF (NOORIG=1: only the remeshed state)"; exit 1; }
        rsync -a -e "$SSH" "slloyd@tethys-3g:$P" $LOC/orig.npz || exit 1
    fi
fi
F=$LOC/remesh.npz
[ -z "$NOORIG" ] && F="$LOC/orig.npz $F"
python3 plots/remesh_profiles.py $F --zoom ${ZOOM:-2} --out ~/Downloads/remesh_profiles_$TAG.html && open ~/Downloads/remesh_profiles_$TAG.html
