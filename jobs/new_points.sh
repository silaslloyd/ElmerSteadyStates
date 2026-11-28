#!/bin/bash
# The sweep points that CONVERGED since a time today (HH:MM:SS), from the slurm logs of the sweeps, bisections and extrapolation checks.
# Only today's lines (the logs have no dates: each log is read from its last midnight rollover). One line each: time, job, iterations, grounding line, head x (km), checks, CONSISTENT / inconsistent. Also the jobs that have ended.
#   cd <the repo> && bash jobs/new_points.sh 14:26:53
cd "$(dirname "$0")/.." || exit 1
S=${1:?give the time of the last check, e.g. 14:26:53}
for f in slurms/gl_sweep_*.out slurms/gl_bisect_*.out slurms/gl_extrap_newton_*.out; do
    [ -f "$f" ] || continue
    [ -n "$(find "$f" -newermt "$(date +%F) 00:00" 2>/dev/null)" ] || continue      # only logs written today
    J=$(basename "$f" .out | grep -o '[0-9]*$')
    # the log lines carry a time of day only: today's part of the log starts after its last midnight rollover (a time smaller than the line before)
    awk -v s="$S" -v j="$J" '
        /^[0-9][0-9]:[0-9][0-9]:[0-9][0-9]/ { if (prev != "" && $1 < prev) start = n + 1; prev = $1 }
        { L[++n] = $0 }
        END { for (i = (start ? start : 1); i <= n; i++) {
                split(L[i], a, " ")
                if (a[1] >= s && L[i] ~ /sweep: d = .*: converged|RESULT|did not converge/) {
                    l = L[i]; sub(/sweep: d = [0-9.]+ km: /, "", l); print a[1], j ":", substr(l, 10, 230) } } }' "$f"
done | sort
echo "-- ended since the last check (jobs no longer in the queue):"
squeue -u "$USER" -h -o "%i" | sort > /tmp/q_now.$$
ls slurms/gl_sweep_*.out slurms/gl_bisect_*.out slurms/gl_extrap_newton_*.out 2>/dev/null | grep -o '[0-9]*\.out' | sed 's/\.out//' | sort > /tmp/q_all.$$
find slurms -name 'gl_*.out' -newermt "$(date +%F) $S" 2>/dev/null | grep -o '[0-9]*\.out' | sed 's/\.out//' | sort | comm -23 - /tmp/q_now.$$
rm -f /tmp/q_now.$$ /tmp/q_all.$$
