#!/bin/bash
# The sweep points that CONVERGED since a time today (HH:MM:SS), from the slurm logs of the sweeps, bisections and extrapolation checks.
# Only today's lines (the logs have no dates: each log is read from its last midnight rollover). One line each: time, job, iterations, grounding line, head x (km), checks, CONSISTENT / inconsistent. Also the jobs that have ended.
#   cd <the repo> && bash jobs/new_points.sh          # the points since the last run
#   bash jobs/new_points.sh 14:26:53                   # since a given time instead
cd "$(dirname "$0")/.." || exit 1
# SINCE: the time of the last run of this script (kept in ~/.new_points_last); today's 00:00:00 the first time / on a new day. An argument
# (HH:MM:SS) overrides it. The time of THIS run is stored when it ends.
STAMP=$HOME/.new_points_last
NOW=$(date +%T)
if [ -n "$1" ]; then S=$1
elif [ -f "$STAMP" ] && [ "$(cut -d' ' -f1 "$STAMP")" = "$(date +%F)" ]; then S=$(cut -d' ' -f2 "$STAMP")
else S=00:00:00; fi
echo "-- since $S (now $NOW)"
for f in slurms/gl_sweep_*.out slurms/gl_bisect_*.out slurms/gl_extrap_newton_*.out; do
    [ -f "$f" ] || continue
    [ -n "$(find "$f" -newermt "$(date +%F) 00:00" 2>/dev/null)" ] || continue      # only logs written today
    J=$(basename "$f" .out | grep -o '[0-9]*$')
    # the log lines carry a time of day only: today's part of the log starts after its last midnight rollover (a time smaller than the line before)
    # a line without a time of its own (e.g. "extrap-newton: RESULT ...") takes the time of the last line before it that has one
    awk -v s="$S" -v j="$J" -v now="$NOW" '
        /^[0-9][0-9]:[0-9][0-9]:[0-9][0-9]/ { if (prev != "" && $1 < prev) start = n + 1; prev = $1 }
        { L[++n] = $0 }
        END { if (prev > now) exit          # the last timed line is later than the clock: nothing was logged since midnight, the whole log is yesterday
              for (i = (start ? start : 1); i <= n; i++) {
                timed = (L[i] ~ /^[0-9][0-9]:[0-9][0-9]:[0-9][0-9]/)
                if (timed) { split(L[i], a, " "); lt = a[1] }
                if (lt != "" && lt >= s && L[i] ~ /sweep: (bisect )?d = [0-9.]+ km: (converged|FAILED)|RESULT|did not converge|boundary of the consistent|bisection: Newton failed/) {
                    l = L[i]; t = (L[i] ~ /sweep: bisect d = /) ? "bisect " : ""
                    sub(/sweep: (bisect )?d = [0-9.]+ km: /, t, l); print lt, j ":", (timed ? substr(l, 10, 230) : substr(l, 1, 230)) } } }' "$f"
done | sort
echo "-- ended since the last check (jobs no longer in the queue):"
squeue -u "$USER" -h -o "%i" | sort > /tmp/q_now.$$
ls slurms/gl_sweep_*.out slurms/gl_bisect_*.out slurms/gl_extrap_newton_*.out 2>/dev/null | grep -o '[0-9]*\.out' | sed 's/\.out//' | sort > /tmp/q_all.$$
find slurms -name 'gl_*.out' -newermt "$(date +%F) $S" 2>/dev/null | grep -o '[0-9]*\.out' | sed 's/\.out//' | sort | comm -23 - /tmp/q_now.$$
rm -f /tmp/q_now.$$ /tmp/q_all.$$
echo "$(date +%F) $NOW" > "$STAMP"
