#!/bin/bash
# On the Mac: the steady states of one sweep (default q = Tsurf 270.15 K), a slider over the mask length d: surface profile, bed temperature,
# melt rate, water sheet thickness (re-solved with D0 and the melt-opening term in N). Built on tethys (plots/mask_slider.py), fetched, opened.
#   cd ~/Desktop/ElmerSteadyStates && git pull -q origin ssa-profile && bash plots/mask_slider.sh
#   SWEEP=p bash plots/mask_slider.sh      # another sweep (base 268.15, p 269.15, q 270.15, n, r, t)
#   D0=1e5 bash plots/mask_slider.sh       # the sheet's D0 (default 1e7)
#   MELTN=0 bash plots/mask_slider.sh      # without the melt term in N (MELTN=<Cm in MPa yr>: that Cm; default 1 = the ice viscosity)
#   FIT=0 ...  # no melt fit (default FIT=2: fit the melt singularity m = a + b/sqrt(x - x_h) over 2 km from the head, sheet solved at 1 m there (DXF, FIT_SKIP)
#   KH=0.01 ...  # conductivity a function of h: q = -kh h^ALPHA |Phi'|^(BETA-2) Phi' (default ALPHA 1.25, BETA 1.5)
#   EPS=1e-3 ...  # the old regularisation of N (default 0: none)
#   REMOTE=0 bash plots/mask_slider.sh     # only fetch and open
D=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
W=work/gl_ssa_gl549
k=${SWEEP:-q}
D0=${D0:-1e7}
MELTN=${MELTN:-1}
KH=${KH:-}                         # the conductivity kh h^alpha (SI, e.g. 0.01: GlaDS turbulent, ALPHA 1.25 BETA 1.5); empty: K(N) with D0
FIT=${FIT-2}                        # the melt fit m = a + b/sqrt(x - x_h) over FIT km from the head (sheet at DXF m there, default 1; FIT_SKIP km left out, default 0.05)
EPS=${EPS:-0}                      # the regularisation of N (m); 0: none (N = num / h)
MOPT=""; [ "$MELTN" = 1 ] && MOPT="--melt-N"; [ "$MELTN" != 0 ] && [ "$MELTN" != 1 ] && MOPT="--melt-N $MELTN"
NAME=mask_slider_${k}_D0${D0}$([ "$MELTN" != 0 ] && echo _meltN)_eps$EPS${KH:+_kh$KH}${FIT:+_fit$FIT}
if [ $k = base ]; then S="$W/sweep_gl549s100/seg_s*/points/state_*.npz $W/sweep_gl549s100_25/seg_u*/points/state_*.npz $W/sweep_gl549s100/seg_*/bisect_*/points/state_*.npz $W/sweep_gl549s100_25/seg_*/bisect_*/points/state_*.npz $W/extrap_sweep_gl549s100_h*/newton/points/state_*.npz $W/extrap_sweep_gl549s100_25_h*/newton/points/state_*.npz"
else S="$W/sweep_gl549s100$k/seg_*/points/state_*.npz $W/sweep_gl549s100$k/seg_*/bisect_*/points/state_*.npz $W/extrap_sweep_gl549s100${k}*_h*/newton/points/state_*.npz $W/sweep_gl549s100${k}_x/seg_*/points/state_*.npz $W/sweep_gl549s100${k}_x/seg_*/bisect_*/points/state_*.npz"
    [ $k = q ] && S="$S $W/sweep_gl549s100q480/seg_*/points/state_*.npz $W/sweep_gl549s100q480/seg_*/bisect_*/points/state_*.npz $W/sweep_gl549s100q482/seg_*/points/state_*.npz"
fi
if [ "${REMOTE:-1}" = 1 ]; then
    ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de slloyd@tethys-3g "bash -lc 'cd $D && git pull -q origin ssa-profile; shopt -s nullglob; python3 -u plots/mask_slider.py $S --D0 $D0 $MOPT --eps $EPS ${KH:+--kh $KH} ${ALPHA:+--alpha $ALPHA} ${BETA:+--beta $BETA} $([ "${FIT:-0}" != 0 ] && echo --melt-fit $FIT --dx-fine ${DXF:-1} --fit-skip ${FIT_SKIP:-0.05}) --out $W/$NAME.html'" || exit 1
fi
rsync -av -e "ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de" "slloyd@tethys-3g:$D/$W/$NAME.html" ~/Downloads/ || exit 1
open ~/Downloads/$NAME.html
