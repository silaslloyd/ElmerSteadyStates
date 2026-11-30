#!/bin/bash
# On tethys: where things are. Newton / Arnoldi progress of the newest 3D spanwise job, every running job, and the NEW points for the consistency map
# (margin trackers' margin.csv rows, the fully temperate check's hydro.csv) written since the last time you ran this.
#   cd /SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates && git pull -q && bash jobs/status.sh
#   J=slurms/flowline_stability_spanwise_32537.out bash jobs/status.sh     # a particular 3D log (default: the newest)
#   KEEP=1 bash jobs/status.sh                                             # do not move the "since" marker (default: it moves to now)
cd "$(dirname "$0")/.." || exit 1
W=work/gl_ssa_gl549
STAMP=$W/.status_stamp
echo "=== $(date '+%a %H:%M:%S')   queue"
squeue -u "$USER" -o "%.8i %.10j %.9M %.3t %R" | sed 's/^/  /'
echo
J=${J:-$(ls -t slurms/flowline_stability_spanwise_*.out 2>/dev/null | head -1)}
if [ -n "$J" ] && [ -f "$J" ]; then
    ID=$(echo "$J" | grep -o '[0-9]*\.out' | tr -d '.out')
    echo "=== 3D case: $J   (last written $(date -r "$J" '+%H:%M:%S'), $(( ($(date +%s) - $(date -r "$J" +%s)) / 60 )) min ago)"
    echo "  Newton:"
    grep "rms(F)\|gmres\|rejected\|converged\|not converge\|ERROR" "$J" | tail -6 | cut -c1-175 | sed 's/^/    /'
    echo "  Arnoldi / stages:"
    grep -i "arnoldi\|== stage\|wrote\|ritz\|step .* of\|finished\|grounding line" "$J" | tail -3 | cut -c1-175 | sed 's/^/    /'
    [ -n "$ID" ] && sacct -j "$ID" --format=JobID,State,Elapsed -n 2>/dev/null | tail -3 | sed 's/^/  sacct /'
else
    echo "=== 3D case: no slurms/flowline_stability_spanwise_*.out"
fi
echo
echo "=== new consistency-map points since $( [ -f $STAMP ] && date -r $STAMP '+%a %H:%M' || echo 'the beginning' )"
[ -f $STAMP ] && NEW="-newer $STAMP" || NEW=""
n=0
for f in $(find $W -maxdepth 3 \( -name margin.csv -o -name hydro.csv -o -name check.csv -o -name bisect.csv -o -name sweep.csv \) $NEW 2>/dev/null | sort); do
    n=$((n + 1))
    echo "  $f   ($(date -r "$f" '+%H:%M'), $(( $(wc -l < "$f") - 1 )) rows)"
    tail -2 "$f" | cut -c1-110 | sed 's/^/      /'
done
[ $n = 0 ] && echo "  none"
[ "$n" -gt 0 ] && echo "  -> rebuild the map on the Mac:  bash plots/consistency_map.sh"
[ "${KEEP:-0}" = 1 ] || touch $STAMP
