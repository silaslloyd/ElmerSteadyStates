#!/bin/bash
# Progress of a running scaling/benchmark job, for `watch`:
#   watch -n 20 bash jobs/watch_run.sh [JOBID]        (default: your first running job)
# chunk (long runs), the step of the current Elmer run, the last Stokes / heat times per step, the GCR iterations of
# the last solves, and the job's last output line.
exec < /dev/null   # never read the terminal: with no log yet (a pending job) grep/awk/tail get no file and would wait on stdin
j=${1:-$(squeue -u $USER -h -t R -o %i | head -1)}
[ -n "$j" ] || { echo "no running job"; squeue -u $USER; exit 0; }
echo "job $j  $(squeue -h -j $j -o '%T %M (limit %l) on %D nodes' 2>/dev/null)"
# remeshing right now (ess run --remesh-auto): the driver's last remesh line is after its last start on a mesh
RL=$(ls -t slurms/scaling_${j}_*.log 2>/dev/null | grep -v "_setup\|_partition\|_cutprep\|_avgprep\|_checked" | head -1)
if [ -n "$RL" ]; then
    lr=$(grep -n "run: remesh [0-9]* at t\|remesh to .* first" $RL | tail -1 | cut -d: -f1)
    lc=$(grep -n "run: continuing on\|run: starting on" $RL | tail -1 | cut -d: -f1)
    if [ -n "$lr" ] && [ "${lr:-0}" -gt "${lc:-0}" ]; then
        echo
        echo "  ##################################################"
        echo "  ###                                            ###"
        echo "  ###              R E M E S H I N G             ###"
        echo "  ###                                            ###"
        echo "  ##################################################"
        sed -n "${lr}p" $RL | sed 's/.*run: /  /' | cut -c1-200
        tail -1 $RL | sed 's/^[0-9:]* //; s/^/  now: /' | cut -c1-200
        echo
    fi
fi
f=slurms/scaling_$j.out
w=$(grep -o "runs continue from [^:]*" $f 2>/dev/null | head -1 | sed 's|runs continue from ||; s|/[^/]*\.npz$||; s|/scaling_.*$||')
if [ ! -f "$f" ]; then      # another job script (e.g. flowline_remesh_transient / gl_transient_point): its log, the work dir from its config
    f=$(ls slurms/*_$j.out 2>/dev/null | head -1)
    c=$(grep -o "transient on [^:]*" $f 2>/dev/null | tail -1 | sed 's/transient on //')
    [ -n "$c" ] && w=$(python3 -c "import sys; sys.path.insert(0, '.'); from ess.config import load_config; print(load_config('$c')['_work'])" 2>/dev/null)
fi
[ -n "$w" ] || w=work
# this job's newest run directory: by its label (_job<id>_), else by the job id in its sif, else the newest of all
# by NAME (its creation time), not by modification time: packing outputs for plots touches older run directories
D=$(ls -d $w/runs/*_job${j}_*/ 2>/dev/null | sort | tail -1)
[ -n "$D" ] || D=$(ls -d work/*/runs/*_job${j}_*/ 2>/dev/null | sort -t/ -k4 | tail -1)     # any work dir (e.g. a warm-up)
[ -n "$D" ] || D=$(for r in $(ls -td $w/runs/*/ 2>/dev/null | head -30); do grep -q "ESS scaling .* $j\b" ${r}run.sif 2>/dev/null && { echo $r; break; }; done)
[ -n "$D" ] || D=$(ls -td $w/runs/*/ 2>/dev/null | head -1)
L=${D}elmer.log
grep -h "run: chunk" slurms/scaling_${j}_*.log $f 2>/dev/null | tail -1 | sed 's/.*run: /  /'
echo "  Elmer run $(basename $(dirname $L)): $(grep 'MAIN: Time:' $L 2>/dev/null | tail -1 | sed 's/MAIN: //')"
echo "  Stokes per step (s), last 10: $(grep 'Solver time.*stokes-vec' $L 2>/dev/null | tail -10 | awk '{printf "%.0f ", $(NF-1)}')"
# the whole step: every solver's time (Solver Timing, TIMING=1) summed between the MAIN: Time lines (complete steps only)
echo "  whole step (s, all solvers), last 10: $(awk '/MAIN: Time:/ {if (n) print t; n = 1; t = 0} /Solver time/ {t += $(NF-1)}' $L 2>/dev/null | tail -10 | awk '{printf "%.0f ", $1}')"
# the most expensive solvers of the last complete step (TIMING=1): name and seconds, the five largest
top=$(awk '/MAIN: Time:/ {if (n) {delete last; for (k in cur) last[k] = cur[k]}; delete cur; n = 1}
           /Solver time \(CPU,REAL\) for/ {s = $0; sub(/.* for /, "", s); sub(/: .*/, "", s); cur[s] += $(NF-1)}
           END {for (k in last) printf "%.1f|%s\n", last[k], k}' $L 2>/dev/null | sort -t'|' -k1,1 -rn | head -5 |
      awk -F'|' '{printf "%s %s s; ", $2, $1}')
[ -n "$top" ] && echo "  slowest solvers, last step: $top"
# the water sheet (THERMAL=elmerstreams): its time per step (TIMING=1) and its nonlinear iterations per step (complete
# steps; 200 = the cap, not converged)
if grep -q 'Sheet solver iteration:' $L 2>/dev/null; then
    echo "  sheet per step (s), last 5:   $(grep 'Solver time.*sheet solver' $L 2>/dev/null | tail -5 | awk '{printf "%.1f ", $(NF-1)}')"
    echo "  sheet iterations, last 10 steps: $(awk '/MAIN: Time:/ {if (n) print n; n = 0} /Sheet solver iteration:/ {n = $NF}' $L | tail -10 | tr '\n' ' ')"
else
    echo "  heat per step (s), last 5:    $(grep 'Solver time.*homologous' $L 2>/dev/null | tail -5 | awk '{printf "%.1f ", $(NF-1)}')"
fi
# the Stokes solves only (the heat and other GCR solves print gcr: lines too): from a flow nonlinear iteration to the
# flow solution's linear system time, as plots/switch_analysis.py log_switches
echo "  Stokes GCR iterations, last 10 solves (the current one last, still counting): $(awk '/IncompressibleNSSolver: Nonlinear iteration/ {ns=1; k=0; next} ns && $1 == "gcr:" {k=$2} ns && /Linear system time/ && /flow solution/ {print k; ns=0} END {if (ns) print k}' $L 2>/dev/null | tail -10 | tr '\n' ' ')"
m=$(grep 'NoWaterSheet.*bed nodes' $L 2>/dev/null | tail -1 | sed 's/.*bed nodes: //')
[ -n "$m" ] && echo "  mask (THERMAL=nowater): $m"
grep 'step check t' $L 2>/dev/null | tail -2 | sed 's/.*step check /  step check /' | cut -c1-230
a=$(grep 'adaptive preconditioning' $L 2>/dev/null | grep -v CheckKeyword | tail -1 | sed 's/.*adaptive preconditioning: //')
[ -n "$a" ] && echo "  preconditioner (last change): $a"
grep -q 'periodic limiter' $L 2>/dev/null && echo "  free surface: $(grep -m1 'periodic limiter' $L | sed 's/.*periodic limiter: //')"
grep -m1 -i "segmentation\|nan\b\|error termination" $L 2>/dev/null | head -1 | sed 's/^/  PROBLEM: /'
echo "  last output: $(tail -1 $f 2>/dev/null | cut -c1-100)"
