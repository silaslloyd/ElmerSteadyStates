#!/bin/bash
# On the Mac: the publication figure of the temperature part of the oscillating stability mode, one panel per run (plots/mode_temperature_fig.py).
# Each mode is extracted on tethys (a small npz: the mode on the column grid), fetched, and the figure drawn here.
#   cd ~/Desktop/ElmerSteadyStates && git pull -q && bash plots/mode_temperature_fig.sh
#   RUNS="01489 00989" (default: 270.15 K x = 400 km, 269.15 K x = 450 km; the stability folders state_<N>)
#   MODES="10 -" (per run; - = the default: the converged complex mode of largest |mu|)   XWIN="300 549" (x range, km)   IMAG=1 (a quarter period on)   ROCK_M=200 (m of bedrock shown; 0 = none)   ZS_AMP=80 (m: the largest displacement of the drawn z_s + eps dz_s; 0 = none)   ARROWS=60 (displacement arrows; 0 = none)
#   NAME=mode_temperature (-> ~/Downloads/mode_figs/NAME.pdf, .png, and the spectra NAME_spectrum.pdf, .png: every Ritz value of each run
#   in the complex sigma plane, one panel per run; MAX_RES=1: pairs with residual / |mu| above it, spurious, left out)
D=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
W=work/gl_ssa_gl549
SSH="ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de"
RUNS=${RUNS:-"01489 00989"}
OUTD=~/Downloads/mode_figs
mkdir -p $OUTD /tmp/mode_figs
set -- $MODES
FILES=""
for N in $RUNS; do
    M=$1; shift 2>/dev/null
    F=$W/stability/state_$N
    $SSH slloyd@tethys-3g "bash -lc 'cd $D && git pull -q && ( [ -f $F/stability_all.npz ] || { ST=\$(python3 plots/find_stability_state.py $F) || exit 1; python3 plots/stability_all_modes.py $F --modes 40 \${ST:+--state \$ST} >/dev/null; } ) && python3 plots/mode_temperature_fig.py --extract $F $([ -n "$M" ] && [ "$M" != - ] && echo "--mode $M") ${ROCK_M:+--rock-m $ROCK_M} --out $F/mode_T_extract.npz'" || exit 1
    rsync -a -e "$SSH" "slloyd@tethys-3g:$D/$F/mode_T_extract.npz" /tmp/mode_figs/$N.npz || exit 1
    FILES="$FILES /tmp/mode_figs/$N.npz"
done
python3 plots/mode_temperature_fig.py $FILES ${XWIN:+--x $XWIN} ${IMAG:+--imag} ${ZS_AMP:+--zs-amp $ZS_AMP} ${ARROWS:+--arrows $ARROWS} --out-dir $OUTD --name ${NAME:-mode_temperature} || exit 1
python3 plots/mode_temperature_fig.py --spectrum $FILES ${MAX_RES:+--max-res $MAX_RES} --out-dir $OUTD --name ${NAME:-mode_temperature}_spectrum || exit 1
open $OUTD/${NAME:-mode_temperature}.pdf $OUTD/${NAME:-mode_temperature}_spectrum.pdf
