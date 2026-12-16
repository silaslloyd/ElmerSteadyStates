#!/bin/bash
# On the Mac: the states the Arnoldi runs at one Tsurf were started from (the 20 m head-remeshed states; jobs/arnoldi_states.py on tethys), copied to /tmp/tsurf_examples_<T>/ and their sheets re-solved HERE (plots/mask_slider.py):
# a slider over the three; surface, bed temperature, melt rate, re-solved sheet (D0, melt term in N), the stored sheet dashed.
#   cd ~/Desktop/ElmerSteadyStates && git pull -q origin ssa-profile && bash plots/tsurf_example_hydro.sh
#   TSURF=269.15 ...     # another surface temperature (default 270.15)
#   D0=1e5 ...           # the sheet's D0 (default 1e7)
#   MELTN=200 ...        # Cm of the melt term in N (MPa yr; default 1 = the ice viscosity; 0 = no melt term)
#   DX=50 ...            # the sheet's bins (m, default 250)
#   FIT=0 ...  # no melt fit (default FIT=2: fit the melt singularity m = a + b/sqrt(x - x_h) over 2 km from the head, sheet solved at 1 m there (DXF, FIT_SKIP)
#   KH=0.01 ...  # conductivity a function of h: q = -kh h^ALPHA |Phi'|^(BETA-2) Phi' (default ALPHA 1.25, BETA 1.5)
#   EPS=1e-3 ...  # the old regularisation of N (default 0: none)
#   REMOTE=0 ...         # reuse the files already copied
D=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
W=work/gl_ssa_gl549
T=${TSURF:-270.15}
D0=${D0:-1e7}
MELTN=${MELTN:-1}
KH=${KH:-}                         # the conductivity kh h^alpha (SI, e.g. 0.01: GlaDS turbulent, ALPHA 1.25 BETA 1.5); empty: K(N) with D0
FIT=${FIT-2}                        # the melt fit m = a + b/sqrt(x - x_h) over FIT km from the head (sheet at DXF m there, default 1; FIT_SKIP km left out, default 0.05)
EPS=${EPS:-0}                      # the regularisation of N (m); 0: none (N = num / h)
DX=${DX:-250}
L=/tmp/tsurf_examples_$T
mkdir -p $L
if [ "${REMOTE:-1}" = 1 ]; then
    ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de slloyd@tethys-3g "bash -lc 'cd $D && git pull -q origin ssa-profile && python3 jobs/arnoldi_states.py --tsurf $T'" | tee $L/picks_cons.txt || exit 1
    grep '^PICK' $L/picks_cons.txt | while read -r _ lab path _rest; do
        rsync -a -e "ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de" "slloyd@tethys-3g:$D/$path" "$L/$lab.npz" < /dev/null || echo "$lab: copy failed"
    done
fi
MOPT=""; [ "$MELTN" = 1 ] && MOPT="--melt-N"; [ "$MELTN" != 0 ] && [ "$MELTN" != 1 ] && MOPT="--melt-N $MELTN"
OUT=$HOME/Downloads/tsurf${T}_20m_hydro_D0${D0}$([ "$MELTN" != 0 ] && echo _Cm$MELTN)_dx${DX}_eps$EPS${KH:+_kh$KH}${FIT:+_fit$FIT}.html
python3 plots/mask_slider.py $(grep '^PICK' $L/picks_cons.txt | while read -r _ lab _rest; do ls $L/$lab.npz 2>/dev/null; done) --D0 $D0 $MOPT --dx $DX --eps $EPS ${KH:+--kh $KH} ${ALPHA:+--alpha $ALPHA} ${BETA:+--beta $BETA} $([ "${FIT:-0}" != 0 ] && echo --melt-fit $FIT --dx-fine ${DXF:-1} --fit-skip ${FIT_SKIP:-0.05}) --out $OUT && open $OUT
