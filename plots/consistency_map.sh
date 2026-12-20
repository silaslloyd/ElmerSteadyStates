#!/bin/bash
# On the Mac: ONE plotly scatter page, Tsurf on y, the temperate head position x (km) on x, every converged sweep / bisection point
# coloured green (consistent), red (thermally forbidden), orange (hydrologically forbidden). Built on tethys over ssh (plots/consistency_map.py),
# fetched and opened.
#   cd ~/Desktop/ElmerSteadyStates && git pull -q && bash plots/consistency_map.sh
#   ONLY="q r" bash plots/consistency_map.sh     # only these sweeps (base p m q n r t; tscan = the Tsurf scans at fixed d (jobs/gl_tscan.cmd); tchain = the fixed-patch Tsurf chain (jobs/gl_tsurf_chain.cmd); margin = the margin trackers, each point at its own Tsurf; temperate = the fully temperate check, 271.2-272.2 K)
#   (default: the x axis = the fraction of the grounded bed that is temperate, consistency_map_frac.html; FRAC=0: head position in km)
#   TRACKERS=0 bash plots/consistency_map.sh     # without the arrows for the running margin trackers
#   ORDER=2 bash plots/consistency_map.sh        # force the degree of the edge polynomial fits (default: by AIC; the file gets _o2)
#   MAXDEG=5 bash plots/consistency_map.sh      # the highest degree the automatic edge fit tries (default 7, by AICc; 4 was the old limit)
#   LOCAL=1 bash plots/consistency_map.sh        # no cluster: build from the sweep csv files already on this machine (work/gl_ssa_gl549/...), no tracker arrows
#   REMOTE=0 bash plots/consistency_map.sh       # only fetch and open (needs the cluster)
#   VOL=area bash plots/consistency_map.sh       # x = the ice cross-section (km^2, divide to grounding line) instead of the head position (the whole map, every layer, converted: consistency_map_area.html)
#   VOL=tb   bash plots/consistency_map.sh       # x = the mean basal temperature of the grounded bed (K) (consistency_map_tb.html). The states are read once on tethys, then cached
#   VOL=theta bash plots/consistency_map.sh      # x = the thermal index: mean of (Tb - Tsurf) / (Tm - Tsurf) over the grounded bed (1 = all temperate); VOL=deficit: the mean undercooling Tm - Tb (K)
#   RING=state_01489,state_00989 bash plots/consistency_map.sh   # those Arnoldi points (stability folder names) circled (file _ring)
#   GREEN=1 LABELS=1 bash plots/consistency_map.sh  # the consistent window plain green (no stability shading) and the two "why inconsistent" labels
#   HYDRO_D0="1e4 1e5" HYDRO_MELTN=1 bash plots/consistency_map.sh   # ... with the melt-opening term in N: N = (N0 hr + Cm m)/sqrt(h^2+eps^2),
#   HYDRO_TS="270.15": re-solve only the points at these Tsurf (K)
#                                    Cm = the ice viscosity (HYDRO_MELTN=1) or HYDRO_MELTN=<Cm in MPa yr> (the file gets _meltN)
#   JSON=1 bash plots/consistency_map.sh          # the figure also as work/gl_ssa_gl549/<name>.json on tethys (plots/sweep_profiles.py --map)
#   SING=1 bash plots/consistency_map.sh          # no page: per Tsurf, the head singularity b (m = a + b/sqrt(s)) and the cold side's C next to the
#                                    thermal edge, and whether b's sign change brackets that edge (SING=<km>: how far from it, default 40;
#                                    HYDRO_TS limits the Tsurf)
#   HYDRO_D0="1e3" bash plots/consistency_map.sh  # re-solve every point's steady water sheet with these D0 (space-separated) and add the hydrological edge each gives (dashed; the file gets _hD0...)
#   VOL=phi bash plots/consistency_map.sh        # x = the temperate fraction where a patch exists, continued past 0 by the warmest bed point's (Tb - Tm)/PHI_K (K; default 1) for the fully subtemperate states
D=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
W=work/gl_ssa_gl549
SSH="ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de"
[ "${FRAC:-1}" = 0 ] && FRAC="" || FRAC=1                  # fraction space by default; FRAC=0 for the head position in km
NAME=consistency_map${FRAC:+_frac}${ORDER:+_o$ORDER}
[ -n "$VOL" ] && { FRAC=""; NAME=consistency_map_$VOL; }
[ -n "$GREEN" ] && NAME=${NAME}_green
[ -n "$RING" ] && NAME=${NAME}_ring
[ -n "$HYDRO_D0" ] && NAME=${NAME}_hD0$(echo $HYDRO_D0 | tr ' ' '_')
[ -n "$HYDRO_MELTN" ] && NAME=${NAME}_meltN
[ -n "$HYDRO_TS" ] && NAME=${NAME}_T$(echo $HYDRO_TS | tr ' ' '_')
ONLY=${ONLY:-"base p m q n r t margin temperate tchain tscan"}
if [ "${REMOTE:-1}" = 1 ]; then
    S=""
    for k in $ONLY; do
        [ -n "$S" ] && S="$S --"
        case $k in
            base) S="$S Tsurf_268.15_K $W/branch_gl549s100/check.csv $W/sweep_gl549s100/seg_s*/sweep.csv $W/sweep_gl549s100_25/seg_u*/sweep.csv $W/sweep_gl549s100/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100/seg_*/bisect.csv $W/sweep_gl549s100_25/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100_25/seg_*/bisect.csv $W/extrap_sweep_gl549s100_h*/newton/sweep.csv $W/extrap_sweep_gl549s100_25_h*/newton/sweep.csv";;
            p) S="$S Tsurf_269.15_K $W/branch_gl549s100p/check.csv $W/sweep_gl549s100p/seg_*/sweep.csv $W/sweep_gl549s100p/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100p/seg_*/bisect.csv $W/extrap_sweep_gl549s100p*_h*/newton/sweep.csv $W/sweep_gl549s100p_x/seg_*/sweep.csv $W/sweep_gl549s100p_x/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100p_x/seg_*/bisect.csv $W/sweep_gl549s100p_g*/seg_*/sweep.csv $W/sweep_gl549s100p_g*/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100p_g*/seg_*/bisect.csv $W/sweep_gl549s100p_c*/seg_*/sweep.csv $W/sweep_gl549s100p_c*/seg_*/bisect_*/bisect.csv";;
            m) S="$S Tsurf_267.15_K $W/branch_gl549s100m/check.csv $W/sweep_gl549s100m/seg_*/sweep.csv $W/sweep_gl549s100m/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100m/seg_*/bisect.csv $W/extrap_sweep_gl549s100m*_h*/newton/sweep.csv $W/sweep_gl549s100m_x/seg_*/sweep.csv $W/sweep_gl549s100m_x/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100m_x/seg_*/bisect.csv";;
            q) S="$S Tsurf_270.15_K $W/branch_gl549s100q/check.csv $W/sweep_gl549s100q/seg_*/sweep.csv $W/sweep_gl549s100q/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100q/seg_*/bisect.csv $W/extrap_sweep_gl549s100q*_h*/newton/sweep.csv $W/sweep_gl549s100q_x/seg_*/sweep.csv $W/sweep_gl549s100q_x/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100q_x/seg_*/bisect.csv $W/sweep_gl549s100q480/seg_*/sweep.csv $W/sweep_gl549s100q480/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100q480/seg_*/bisect.csv $W/sweep_gl549s100q482/seg_*/sweep.csv";;
            n) S="$S Tsurf_266.15_K $W/branch_gl549s100n/check.csv $W/sweep_gl549s100n/seg_*/sweep.csv $W/sweep_gl549s100n/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100n/seg_*/bisect.csv $W/extrap_sweep_gl549s100n*_h*/newton/sweep.csv $W/sweep_gl549s100n_x/seg_*/sweep.csv $W/sweep_gl549s100n_x/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100n_x/seg_*/bisect.csv";;
            r) S="$S Tsurf_271.15_K $W/branch_gl549s100r/check.csv $W/sweep_gl549s100r/seg_*/sweep.csv $W/sweep_gl549s100r/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100r/seg_*/bisect.csv $W/extrap_sweep_gl549s100r*_h*/newton/sweep.csv $W/sweep_gl549s100r_x/seg_*/sweep.csv $W/sweep_gl549s100r_x/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100r_x/seg_*/bisect.csv $W/sweep_gl549s100r_c/seg_*/sweep.csv $W/sweep_gl549s100r_c/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100r_c/seg_*/bisect.csv $W/sweep_gl549s100r_cx/seg_*/sweep.csv $W/sweep_gl549s100r_cx/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100r_cx/seg_*/bisect.csv $W/sweep_gl549s100r_f*/seg_*/sweep.csv $W/sweep_gl549s100r_f*/seg_*/bisect.csv $W/sweep_gl549s100r_f*/seg_*/bisect_*/bisect.csv";;
            margin) S="$S Tsurf_auto $W/sweep_*_t[0-9][0-9]*/seg_*/sweep.csv $W/sweep_*_t[0-9][0-9]*/seg_*/bisect.csv $W/sweep_*_t[0-9][0-9]*/seg_*/bisect_*/bisect.csv";;
            tscan) S="$S Tsurf_auto $W/tscan_*/T*/sweep.csv";;      # jobs/gl_tscan.cmd: Newton at a fixed d for a list of Tsurf, one point per converged T (p in each row)
            tchain) S="$S Tsurf_auto $W/tsurf_*/T*/sweep.csv";;      # jobs/gl_tsurf_chain.cmd: each Tsurf step at the fixed patch, one point per step (its own p)
            temperate) S="$S Tsurf_auto $W/temperate_check/hydro.csv";;      # jobs/gl_temperate_check.cmd: fully temperate, Tsurf 271.2 .. 272.2 (p in each row)
            t) S="$S Tsurf_272.15_K $W/branch_gl549s100t/check.csv $W/sweep_gl549s100t/seg_*/sweep.csv $W/sweep_gl549s100t/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100t/seg_*/bisect.csv $W/extrap_sweep_gl549s100t*_h*/newton/sweep.csv $W/sweep_gl549s100t_x/seg_*/sweep.csv $W/sweep_gl549s100t_x/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100t_x/seg_*/bisect.csv $W/sweep_gl549s100tx/seg_*/sweep.csv $W/sweep_gl549s100tx/seg_*/bisect_*/bisect.csv $W/sweep_gl549s100tx/seg_*/bisect.csv";;
        esac
    done
    if [ -n "$SING" ]; then                                  # SING=1 (or SING=<km>): the head-singularity check against the thermal edge, printed (no page)
        CMD="python3 plots/consistency_map.py $S --singularity $([ "$SING" != 1 ] && echo $SING) ${HYDRO_TS:+--hydro-tsurf $HYDRO_TS} --out $W/$NAME.html"
        if [ "${LOCAL:-0}" = 1 ]; then $CMD; else $SSH slloyd@tethys-3g "bash -lc 'cd $D && git pull -q; $CMD'"; fi
        exit $?
    fi
    if [ "${LOCAL:-0}" = 1 ]; then                           # no cluster: build from the csv files that are already on this machine (the same work/ paths), no trackers, no temperate_check
        python3 plots/consistency_map.py $S ${FRAC:+--frac} ${ORDER:+--deg $ORDER} ${MAXDEG:+--maxdeg $MAXDEG} ${VOL:+--xvar $VOL --cache $W/consistency_volume_cache_tm.json ${PHI_K:+--phi-k $PHI_K}} ${GREEN:+--green} ${LABELS:+--labels} ${RING:+--ring $RING} ${HYDRO_D0:+--hydro-D0 $HYDRO_D0} ${HYDRO_MELTN:+--hydro-melt-N $([ "$HYDRO_MELTN" != 1 ] && echo $HYDRO_MELTN)} ${HYDRO_TS:+--hydro-tsurf $HYDRO_TS} ${JSON:+--json $W/$NAME.json} --out $W/$NAME.html || exit 1
        mkdir -p ~/Downloads && cp $W/$NAME.html ~/Downloads/ && { [ "${OPEN:-1}" = 0 ] || open ~/Downloads/$NAME.html; }
        exit 0
    fi
    $SSH slloyd@tethys-3g "bash -lc 'cd $D && git pull -q; python3 jobs/temperate_check.py; python3 plots/consistency_map.py $S ${FRAC:+--frac} $([ "${TRACKERS:-1}" != 0 ] && echo --trackers) ${ORDER:+--deg $ORDER} ${MAXDEG:+--maxdeg $MAXDEG} ${VOL:+--xvar $VOL --cache $W/consistency_volume_cache_tm.json ${PHI_K:+--phi-k $PHI_K}} ${GREEN:+--green} ${LABELS:+--labels} ${RING:+--ring $RING} ${HYDRO_D0:+--hydro-D0 $HYDRO_D0} ${HYDRO_MELTN:+--hydro-melt-N $([ "$HYDRO_MELTN" != 1 ] && echo $HYDRO_MELTN)} ${HYDRO_TS:+--hydro-tsurf $HYDRO_TS} ${JSON:+--json $W/$NAME.json} --out $W/$NAME.html'" || exit 1
fi
rsync -av -e "$SSH" "slloyd@tethys-3g:$D/$W/$NAME.html" ~/Downloads/ || exit 1
[ "${OPEN:-1}" = 0 ] || open ~/Downloads/$NAME.html
