#!/bin/bash
# On the Mac: the two sweep states either side of the consistency border nearest patch length D (default 68.9 km) at TSURF (default 270.15),
# picked on tethys (jobs/neighbour_state.py), copied to /tmp/neighbour_<T>_<D>/, and their sheets re-solved HERE with the melt singularity
# fitted and extrapolated (m = a + b/sqrt(x - x_h) over FIT km, the sheet at DXF m there) by plots/mask_slider.py
# (sheet at DXF m near the head, default 0.2), both on one slider page.
#   cd ~/Desktop/ElmerSteadyStates && git pull -q origin ssa-profile && bash plots/neighbour_hydro.sh
#   D=273.9 ...  MELTN=30 ...  FIT=2 DXF=0.2 FIT_SKIP=0.05 ...  D0=1e7 ...  EPS=0 ...  KH=0.01 ...  REMOTE=0 ...
D_=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
T=${TSURF:-270.15}
DK=${D:-68.9}
D0=${D0:-1e7}
MELTN=${MELTN:-1}
DX=${DX:-250}
EPS=${EPS:-0}
FIT=${FIT-2}
L=/tmp/neighbour_${T}_$DK
mkdir -p $L
if [ "${REMOTE:-1}" = 1 ]; then
    ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de slloyd@tethys-3g "bash -lc 'cd $D_ && git pull -q origin ssa-profile && python3 jobs/neighbour_state.py --d $DK --tsurf $T'" | tee $L/pick.txt || exit 1
    grep -q '^PICK' $L/pick.txt || { echo "no border picked"; exit 1; }
    grep '^PICK' $L/pick.txt | while read -r _ lab path _rest; do
        echo "copying $lab ($path)"; rsync -a --progress -e "ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de" "slloyd@tethys-3g:$D_/$path" "$L/$lab.npz" < /dev/null || echo "$lab: copy failed"
    done
fi
MOPT=""; [ "$MELTN" = 1 ] && MOPT="--melt-N"; [ "$MELTN" != 0 ] && [ "$MELTN" != 1 ] && MOPT="--melt-N $MELTN"
OUT=$HOME/Downloads/neighbour_${T}_d${DK}_Cm${MELTN}_fit${FIT:-0}_dxf${DXF:-0.2}.html
echo "re-solving the sheets (fit over ${FIT:-0} km, ${DXF:-0.2} m steps there)"; python3 -u plots/mask_slider.py $(ls $L/below.npz $L/above.npz 2>/dev/null) --D0 $D0 $MOPT --dx $DX --eps $EPS ${KH:+--kh $KH} $([ "${FIT:-0}" != 0 ] && echo --melt-fit $FIT --dx-fine ${DXF:-0.2} --fit-skip ${FIT_SKIP:-0.05}) --out $OUT && open $OUT
