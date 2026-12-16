#!/bin/bash
# On the Mac: the three CONSISTENT 20 m head-remeshed states at one Tsurf (jobs/tsurf_examples.py on tethys: next to the hydrological edge,
# inside the window, next to the thermal edge), copied to /tmp/tsurf_examples_<T>/ and their sheets re-solved HERE (plots/mask_slider.py):
# a slider over the three; surface, bed temperature, melt rate, re-solved sheet (D0, melt term in N), the stored sheet dashed.
#   cd ~/Desktop/ElmerSteadyStates && git pull -q origin ssa-profile && bash plots/tsurf_example_hydro.sh
#   TSURF=269.15 ...     # another surface temperature (default 270.15)
#   D0=1e5 ...           # the sheet's D0 (default 1e7)
#   MELTN=200 ...        # Cm of the melt term in N (MPa yr; default 1 = the ice viscosity; 0 = no melt term)
#   DX=50 ...            # the sheet's bins (m, default 250)
#   REMOTE=0 ...         # reuse the files already copied
D=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
W=work/gl_ssa_gl549
T=${TSURF:-270.15}
D0=${D0:-1e7}
MELTN=${MELTN:-1}
DX=${DX:-250}
L=/tmp/tsurf_examples_$T
mkdir -p $L
if [ "${REMOTE:-1}" = 1 ]; then
    ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de slloyd@tethys-3g "bash -lc 'cd $D && git pull -q origin ssa-profile && python3 jobs/tsurf_examples.py --tsurf $T --only cons_hydro,cons_mid,cons_thermal'" | tee $L/picks_cons.txt || exit 1
    grep '^PICK' $L/picks_cons.txt | while read -r _ lab path _rest; do
        rsync -a -e "ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de" "slloyd@tethys-3g:$D/$path" "$L/$lab.npz" < /dev/null || echo "$lab: copy failed"
    done
fi
MOPT=""; [ "$MELTN" = 1 ] && MOPT="--melt-N"; [ "$MELTN" != 0 ] && [ "$MELTN" != 1 ] && MOPT="--melt-N $MELTN"
OUT=$HOME/Downloads/tsurf${T}_20m_hydro_D0${D0}$([ "$MELTN" != 0 ] && echo _Cm$MELTN)_dx$DX.html
python3 plots/mask_slider.py $(ls $L/cons_hydro.npz $L/cons_mid.npz $L/cons_thermal.npz 2>/dev/null) --D0 $D0 $MOPT --dx $DX --out $OUT && open $OUT
