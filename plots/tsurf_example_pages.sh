#!/bin/bash
# On the Mac: five single-state profile pages at one surface temperature (plots/remesh_profiles.py: surface, bed temperature, melt rate,
# friction heating, and zooms on the temperate head): three CONSISTENT states with 20 m head meshes (next to the hydrological edge, inside
# the window, next to the thermal edge) and one of each INCONSISTENT kind (hydrologically forbidden, thermally forbidden), picked on tethys
# by jobs/tsurf_examples.py; the states are copied to /tmp/tsurf_examples_<T>/ and plotted here.
#   cd ~/Desktop/ElmerSteadyStates && git pull -q && bash plots/tsurf_example_pages.sh
#   TSURF=269.15 bash plots/tsurf_example_pages.sh     # another surface temperature (default 270.15)
#   MIDX=450 ...                                       # the interior example at this head x (km): its 20 m state if there is one, else the sweep point
#   HFRAC=0.7 ...                                      # the hydrologically inconsistent example at this temperate fraction d / x_gl
#   ONLY=cons_mid,inc_hydro,inc_thermal ...            # only these picks (cons_hydro cons_mid cons_thermal inc_hydro inc_thermal)
#   ZOOM=5 ...                                         # the head zoom's half-width (km, default 2)
#   REMOTE=0 ...                                       # reuse the files already copied
#   PAGES=0 ...                                        # only the matplotlib figures (plots/tsurf_example_figs.py: all the states' surfaces on one
#                                                      # figure, all their bed temperatures on another; PDF + PNG in ~/Downloads/tsurf_examples_<T>/)
D=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
W=work/gl_ssa_gl549
SSH="ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de"
T=${TSURF:-270.15}
L=/tmp/tsurf_examples_$T
mkdir -p $L
if [ "${REMOTE:-1}" = 1 ]; then
    $SSH slloyd@tethys-3g "bash -lc 'cd $D && git pull -q && python3 jobs/tsurf_examples.py --tsurf $T ${MIDX:+--mid-x $MIDX} ${HFRAC:+--hydro-frac $HFRAC} ${ONLY:+--only $ONLY}'" | tee $L/picks.txt || exit 1
    grep '^PICK' $L/picks.txt | while read -r _ lab path _rest; do
        rsync -a -e "$SSH" "slloyd@tethys-3g:$D/$path" "$L/$lab.npz" < /dev/null || echo "$lab: copy failed"
    done
fi
FIGARGS=""
while read -r _ lab _rest; do [ -f "$L/$lab.npz" ] && FIGARGS="$FIGARGS $lab=$L/$lab.npz"; done < <(grep '^PICK' $L/picks.txt)
FD=$HOME/Downloads/tsurf_examples_$T
python3 plots/tsurf_example_figs.py $FIGARGS --out-dir $FD && open $FD/tsurf${T}_surface.pdf $FD/tsurf${T}_bed_temperature.pdf $(ls $FD/tsurf${T}_water_sheet.pdf $FD/tsurf${T}_melt_rate.pdf $FD/tsurf${T}_water_flux.pdf 2>/dev/null)
[ "${PAGES:-1}" = 0 ] && exit 0
PAGES=""
while read -r _ lab path _hk head _dk d note; do
    [ -f "$L/$lab.npz" ] || continue
    case $lab in
        cons_hydro) col="#1a9a2a"; name="consistent, next to the hydrological edge (20 m head mesh)";;
        cons_mid) col="#1a9a2a"; name="consistent, inside the window (20 m head mesh)";;
        cons_thermal) col="#1a9a2a"; name="consistent, next to the thermal edge (20 m head mesh)";;
        inc_hydro) col="#e08a00"; name="hydrologically forbidden";;
        inc_thermal) col="#d02020"; name="thermally forbidden";;
        *) col=black; name=$lab;;
    esac
    out=$HOME/Downloads/tsurf${T}_$lab.html
    python3 plots/remesh_profiles.py "$L/$lab.npz" --label "$name" --colour "$col" --zoom ${ZOOM:-2} --out "$out" && PAGES="$PAGES $out"
done < <(grep '^PICK' $L/picks.txt)
[ -n "$PAGES" ] && open $PAGES
