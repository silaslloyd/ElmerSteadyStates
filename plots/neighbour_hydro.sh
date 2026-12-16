#!/bin/bash
# On the Mac: the sweep state just over the consistency border next to patch length D (default 68.9 km) at TSURF (default 270.15),
# picked on tethys (jobs/neighbour_state.py), copied to /tmp/neighbour_<T>_<D>/, and its sheet re-solved HERE with the melt singularity
# fitted and extrapolated (m = a + b/sqrt(x - x_h) over FIT km, the sheet at DXF m there) by plots/mask_slider.py; the 20 m state of D
# (from tsurf_example_hydro.sh's /tmp/tsurf_examples_<T>/, if copied) on the same page for comparison.
#   cd ~/Desktop/ElmerSteadyStates && git pull -q origin ssa-profile && bash plots/neighbour_hydro.sh
#   D=273.9 ...  MELTN=30 ...  FIT=2 DXF=1 FIT_SKIP=0.05 ...  D0=1e7 ...  EPS=0 ...  KH=0.01 ...  REMOTE=0 ...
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
    P=$(grep '^PICK' $L/pick.txt | awk '{print $3}')
    [ -n "$P" ] || { echo "no neighbour picked"; exit 1; }
    rsync -a -e "ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de" "slloyd@tethys-3g:$D_/$P" "$L/neighbour.npz" || exit 1
fi
MOPT=""; [ "$MELTN" = 1 ] && MOPT="--melt-N"; [ "$MELTN" != 0 ] && [ "$MELTN" != 1 ] && MOPT="--melt-N $MELTN"
REF=$(for f in /tmp/tsurf_examples_$T/*.npz; do python3 -c "import numpy as np,sys; z=np.load(sys.argv[1]); print(sys.argv[1]) if 'meta::sweep_d' in z.files and abs(float(z['meta::sweep_d'])/1e3-$DK)<0.06 else None" $f 2>/dev/null; done | head -1)
OUT=$HOME/Downloads/neighbour_${T}_d${DK}_Cm${MELTN}_fit${FIT:-0}.html
python3 plots/mask_slider.py $L/neighbour.npz $REF --D0 $D0 $MOPT --dx $DX --eps $EPS ${KH:+--kh $KH} $([ "${FIT:-0}" != 0 ] && echo --melt-fit $FIT --dx-fine ${DXF:-1} --fit-skip ${FIT_SKIP:-0.05}) --out $OUT && open $OUT
