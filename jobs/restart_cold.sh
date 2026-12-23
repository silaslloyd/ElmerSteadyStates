#!/bin/bash
# Restart the -3 K branch from the latest checkpoint of its newest Elmer run (23 Dec 2026):
#   bash jobs/restart_cold.sh JOB [DT]
# JOB: the job whose newest run directory holds the checkpoint (e.g. 32875); DT: the time step (default 20). Builds
# the library first (elmer/GLDistance.so), finds the run's mesh (its run.sif's Mesh DB) and that mesh's start state
# (work/coarse_rect_gl549/<mesh>_start.npz), turns the checkpoint into work/coarse_rect_gl549/cold_restart_<t>.npz
# (model time t from the run's start time and the checkpoint step), checks t and Tsurf, then submits
# jobs/submit_cold_branch.sh with DT (outputs and checkpoints every 1000 yr: 1000/DT steps). Stops on any mismatch.
# Does NOT scancel anything: the job must have ended.
cd /SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates || exit 1
J=${1:?job number}
DT=${2:-20}
W=work/coarse_rect_gl549
squeue -h -j $J 2>/dev/null | grep -q . && { echo "job $J is still in the queue: not restarting"; exit 1; }
PATH=/SCRATCH/slloyd/elmer/install6/bin:$PATH make -C elmer GLDistance.so RemeshTrigger.so || { echo "library build failed"; exit 1; }
# VALGRIND_RANK=N: that rank under valgrind (jobs/valgrind_rank.sh, report valgrind_rankN.log in the run directory);
# not with CHECKED (valgrind brings its own allocator; the debug allocator and the wrapper's place in mpirun clash)
if [ -n "$VALGRIND_RANK" ]; then
  [ "$CHECKED" = 1 ] && { echo "VALGRIND_RANK and CHECKED=1 together: not supported"; exit 1; }
  command -v valgrind > /dev/null || { echo "no valgrind"; exit 1; }
  echo "rank $VALGRIND_RANK will run under valgrind"
fi
# CHECKED=1: every ESS library with bounds checks and glibc's debug allocator (jobs/scaling_tests.cmd), and every rank
# printing all messages from the remesh exit to the end (ESS_VERBOSE_FINISH): built here first, so a build error stops
# before the submit
if [ "$CHECKED" = 1 ]; then
  PATH=/SCRATCH/slloyd/elmer/install6/bin:$PATH make -C elmer checked > slurms/checked_build.log 2>&1 \
    || { echo "checked build failed:"; tail -20 slurms/checked_build.log; exit 1; }
  ls elmer/checked/*.so | wc -l
  export ESS_VERBOSE_FINISH=1
  ls /lib/x86_64-linux-gnu/libc_malloc_debug.so.0 || { echo "no glibc debug allocator"; exit 1; }
fi
R=$(ls -td $W/runs/*_job${J}_*/ | head -1); R=${R%/}
MESH=$(grep -m1 -i "Mesh DB" $R/run.sif | grep -o '"[^"]*"' | tail -1 | tr -d '"')
S=$W/${MESH}_start.npz
echo "run $R, mesh $MESH, start state $S"
[ -n "$MESH" ] && [ -f "$S" ] && [ -d $W/case/$MESH ] || { echo "mesh / start state not found"; exit 1; }
OUT=$(python3 - "$R" "$S" "$W" <<'EOF'
import sys
sys.path.insert(0, ".")
from ess.checkpoint import checkpoint_state
from ess.statefile import load_state
r, s, w = sys.argv[1:]
import contextlib
with contextlib.redirect_stdout(sys.stderr):     # its messages to the terminal, only t to the capture
    ck = checkpoint_state(r, s, f"{w}/cold_restart_tmp.npz")
if ck is None:
    raise SystemExit("no checkpoint")
st = load_state(ck[0])
print(f"{ck[1]:.6g} {st.p}", file=sys.stderr)
print(f"{ck[1]:.6g}")
EOF
) || exit 1
T0=$(echo "$OUT" | tail -1)
mv $W/cold_restart_tmp.npz $W/cold_restart_${T0}.npz
echo "checkpoint at model time $T0 yr -> $W/cold_restart_${T0}.npz"
awk -v t=$T0 'BEGIN{exit !(t > 63000 && t < 163000)}' || { echo "t = $T0 is outside the branch (63000 .. 163000)"; exit 1; }
EVERY=$(awk -v d=$DT 'BEGIN{e = 1000 / d; if (e != int(e)) exit 1; print e}') || { echo "1000 / DT is not whole"; exit 1; }
echo "DT $DT: outputs and checkpoints every $EVERY steps (1000 yr)"
DT=$DT EVERY=$EVERY bash jobs/submit_cold_branch.sh $W/cold_restart_${T0}.npz $T0 $MESH
