#!/bin/bash
# On the Mac: ONE plotly page of the leading modes of a finished `ess stability` (Arnoldi) result: for each mode the temperature over the ice
# section, and its Zs and Zb parts along x (slider picks the mode). Built on tethys over ssh (plots/plot_modes_2d.py), fetched and opened.
# A finished Arnoldi has work/gl_ssa_gl549/stability/state_NNNNN/stability.npz (NNNNN = d in 100 m; x = 548.93 - d).
#   cd ~/Desktop/ElmerSteadyStates && git pull -q && bash plots/stability_modes.sh
#   N=02739 bash plots/stability_modes.sh        # another state (default 05239: +3 K, x = 25 km); a tagged folder: N=00989_T268p4
#   for N in 01489 00989 00989_T268p4; do N=$N bash plots/stability_modes.sh; done     # several
#   MODES=10 ROCK=1 bash plots/stability_modes.sh   # more modes (default 6); ROCK=1 adds the bedrock
#   IMAG=1 bash plots/stability_modes.sh         # the imaginary part in the top panel (only for oscillating modes)
#   STATE=work/gl_ssa_gl549/remesh_R0500p/seg_R0500p/points/state_00489.npz N=00489 ALL=1 bash plots/stability_modes.sh   # a run still going (no stability.npz yet): the state it linearised at
#   ALL=1 bash plots/stability_modes.sh          # every Ritz pair of the Arnoldi checkpoint (20, not only the 10 stability.npz keeps); MODES=n for fewer
#   D3=1 bash plots/stability_modes.sh    # the 3D strip's (jobs/flowline_stability_spanwise.cmd) Ritz modes, also while it runs: the temperature at the bed and the
#       surface perturbation over x and y, the across-flow spectrum, growth rate against wavelength (plots/plot_mode_3d.py, plotted HERE). MODES=n pairs (default 6);
#       NO_K0=1: without the kx = 0 (2D flowline) modes; CONV_ONLY=1: only the converged modes (the map, the 3D map and the line plot)
#       BRANCH=1 MAP=1: instead a colour map of the growth rate only (nodes along the flow against k, the lower panel of the 3D viewer, from the eigenvalue table only; plots/plot_mode_map.py); MODES=n pairs (default 30)
#       BRANCH=1: the modes of the 2D flowline Arnoldi the strip is based on (D2=state_01489, work/gl_ssa_gl549/stability/state_01489, MODES2D pairs) are added as the kx = 0 modes (2D0, 2D1 ... in the plots); D2= leaves them out
#       BRANCH=1 (no MAP): the line plot also takes the 300 km strip (S3B=Z0400w300n100s5h1g1_d01489; S3B= leaves it out), each run with its own fit and maximum
#       BRANCH=1 MAP=3: the same as a 3D plot (x nodes, y k, z sigma) with an error bar on every mode from its Arnoldi residual (plots/plot_mode_map3d.py; ERRSCALE=n enlarges the bars)
#       BRANCH=1: instead the lowest flowline mode only, growth rate against the spanwise wavenumber with a cubic fit (plots/plot_mode_branch.py; NODES=k another family, DEG=n)
#       SPN=1 D3=1: the sector Arnoldi of that n (SPAN_N, folder <S3>_spanwise_n<N>), e.g. the walls strip S3=Z0400w300n100Ws5h1g1_d01489
#       FAM=1 D3=1: the projected (family) Arnoldi of that run instead (folder <S3>_spanwise_family; its vectors are the Ritz vectors of the restricted problem)
#       S3F=<label> BRANCH=1 (no MAP): the projected (family) Arnoldi of that run is added to the line plot as its own dataset (folder <label>_spanwise_family)
#       S3 (default Z0400n100s5h1g1_d01489) the run's label, STATE3 the state it linearised at.
D=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
W=work/gl_ssa_gl549
SSH="ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de"
N=${N:-05239}
if [ -n "$D3" ]; then
    S3=${S3:-Z0400n100s5h1g1_d01489}
    ST3=${STATE3:-$W/stability_spanwise/${S3%_d*}/$S3.npz}
    mkdir -p /tmp/modes3d
    if [ -n "$BRANCH" ]; then
        D2=${D2-state_01489}      # the 2D flowline Arnoldi the strip is based on (work/gl_ssa_gl549/stability/<D2>, jobs/flowline_stability.cmd on the strip's FROM_STATE): its modes are added as kx = 0; D2=<strip label> its own unprojected Arnoldi instead (n = 0 modes); D2= (empty) leaves them out
        # BRANCH=1: the eigenvectors stay on tethys (30 modes x the whole 3D strip = GBs); only the table (mode, n, wavelength, sigma, nodes) comes over (a few kB)
        # the runs on the line plot: S3 and, unless MAP is set (the colour maps take it as part of the same dataset), the 300 km strip S3B (S3B= leaves it out); each fit on its own
        S3B=${S3B-Z0400w300n100s5h1g1_d01489}
        CSVS=""
        for R in $S3 $S3B ${S3F:+${S3F}_family}; do
            case $R in *_family) RB=${R%_family}; FOLD=${RB}_spanwise_family; D2L=;; *) RB=$R; FOLD=${R}_spanwise; D2L=$D2;; esac
            ST=$W/stability_spanwise/${RB%_d*}/$RB.npz; [ "$R" = "$S3" ] && ST=$ST3
            CSVS="$CSVS /tmp/modes3d/$R.csv"
            if [ "${REMOTE:-1}" = 1 ]; then
    $SSH slloyd@tethys-3g "bash -lc 'cd $D && git pull -q && python3 plots/stability_all_modes.py $W/stability/$FOLD --modes ${MODES:-30} --state $ST --spanwise && T2D= ${D2L:+&& if [ -d $W/stability/$D2 ]; then if ( case $D2 in state_*) [ -f $W/stability/$D2/stability.npz ] && [ -f $W/stability/$D2/stability_all.npz ] || python3 plots/stability_all_modes.py $W/stability/$D2 --modes ${MODES2D:-30} --state ${STATE2D:-work/gl_ssa_gl549/extrap_sweep_gl549s100q_h400/newton/points/$D2.npz};; *) python3 plots/stability_all_modes.py $W/stability/$D2 --modes ${MODES2D:-30} --state $ST --spanwise;; esac ); then T2D=$W/stability/$D2; else echo COULD NOT make the kx = 0 modes from $W/stability/$D2: left out; fi; else echo NO folder $W/stability/$D2: no kx = 0 modes, set D2=its folder name; fi} && TABLE=$W/stability/$FOLD/modes_table.csv TABLE2D=\$T2D NOPLOT=1 python3 plots/plot_mode_branch.py $W/stability/$FOLD/stability_all.npz'" || { echo "the tethys step failed (see above)"; exit 1; }
    rsync -av -e "$SSH" "slloyd@tethys-3g:$D/$W/stability/$FOLD/modes_table.csv" /tmp/modes3d/$R.csv || exit 1
            fi
        done
        python3 plots/plot_mode_$([ -n "$MAP" ] && echo map$([ "$MAP" = 3 ] && echo 3d) || echo branch).py $CSVS
        exit
    fi
    if [ "${REMOTE:-1}" = 1 ]; then
        $SSH slloyd@tethys-3g "bash -lc 'cd $D && git pull -q && python3 plots/stability_all_modes.py $W/stability/${S3}_spanwise${SPN:+_n$SPN}${FAM:+_family} --modes ${MODES:-6} --state $ST3 --spanwise'" || exit 1
        rsync -av -e "$SSH" "slloyd@tethys-3g:$D/$W/stability/${S3}_spanwise${SPN:+_n$SPN}${FAM:+_family}/stability_all.npz" /tmp/modes3d/$S3${SPN:+_n$SPN}${FAM:+_family}.npz || exit 1
    fi
    python3 plots/plot_mode_3d.py /tmp/modes3d/$S3${SPN:+_n$SPN}${FAM:+_family}.npz ${MODE:-0}
    exit
fi
# the folder: state_$N (N = 01489, or a tagged one: 00989_T268p4). Every Ritz pair is read from the Arnoldi checkpoint (stability_all.npz,
# plots/stability_all_modes.py: all of them, not only the 10 stability.npz keeps; a run still going: at the state it linearised at, STATE,
# else found by plots/find_stability_state.py). The page: the leading MODES (6; ALL=1: 20) and every complex-conjugate pair beyond them
# (the first pair always, and every converged one: plot_modes_2d.py --pairs), the slider labelled by the mode numbers. Page modes_$N.html.
NM=${MODES:-$([ -n "$ALL" ] && echo 20 || echo 6)}
F=$W/stability/state_$N
OUT=$F/modes_$N.html
PAGE=modes_$N.html
if [ "${REMOTE:-1}" = 1 ]; then
    $SSH slloyd@tethys-3g "bash -lc 'cd $D && git pull -q && ST=${STATE:-\$(python3 plots/find_stability_state.py $F)} || exit 1; python3 plots/stability_all_modes.py $F --modes ${KEEP:-40} \${ST:+--state \$ST} || exit 1; python3 plots/plot_modes_2d.py $F/stability_all.npz --modes $NM --pairs ${ROCK:+--rock} ${IMAG:+--imag} --out $OUT'" || exit 1
fi
rsync -av -e "$SSH" "slloyd@tethys-3g:$D/$OUT" ~/Downloads/ || exit 1
open ~/Downloads/$PAGE
