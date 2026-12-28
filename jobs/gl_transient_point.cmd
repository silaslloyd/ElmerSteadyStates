#!/bin/bash
#SBATCH --output=./slurms/gl_transient_%j.out
#SBATCH --job-name=gltrans
#SBATCH --ntasks=128
#SBATCH --time=3-00:00:00
#
# A full transient from a converged steady point (e.g. a 20 m remesh state): Stokes, free surface, heat with strain heating and the Stokes-loads
# friction heating, the contact grounding line every step, and the thermal chain of [elmer] thermal = elmerstreams: the cold/temperate mask
# moved by Elmer every time step and the water sheet (SheetSolverhw; SHEET=cs: the CS sheet solver) evolving, starting from the point's steady
# sheet (jobs/transient_start.py puts it among the frozen fields). DT (default 0.1 yr) x STEPS per chunk x CHUNKS chunks (default 10 x 10 = 100
# steps = 10 yr); the state is saved after every chunk (SAVE_EVERY): STEPS=1 CHUNKS=100 saves every step (each chunk is a fresh Elmer run).
#   CFG=work/gl_ssa_gl549/refined/R0352.toml STATE=work/gl_ssa_gl549/remesh_R0352/seg_R0352/points/state_01974.npz TAG=R0352 sbatch jobs/gl_transient_point.cmd
# CFG, STATE (required); TAG (default: the state's name); DT, STEPS, CHUNKS, SAVE_EVERY; SHEET (cs | elmerstreams, default cs). Other sheet / heat
# settings: the ESS_SHEET_* / ESS_HEAT_* environment (jobs/scaling_tests.cmd lists them), exported before sbatch.
# Output: work/gl_ssa_gl549/transient_<TAG>/ (start.npz, transient.npz = the last chunk, transient_chunks/points/state_XXXX.npz).
# Resume an interrupted run: STATE = its last chunk's state, CHUNK_OFFSET = that chunk's number (the state already carries the mask and the sheet),
# CHUNKS = those left, and the same TAG.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p slurms
export ELMER_MODULE=${ELMER_MODULE:-elmerfem/2026-10-28} ELMER_PREFIX=${ELMER_PREFIX:-/SCRATCH/$USER/elmer/install2}
[ -n "$SKIP_BUILD" ] || bash periodic_test/run_gl_ess.cmd build    # SKIP_BUILD=1: already built (e.g. two runs started together)
if command -v module >/dev/null 2>&1; then module load "$ELMER_MODULE"; fi   # (a machine without modules: Elmer from ELMER_PREFIX alone)
export PATH=$ELMER_PREFIX/bin:$PATH ELMER_HOME=$ELMER_PREFIX
export ELMER_LIB=$ELMER_PREFIX/share/elmersolver/lib ELMER_SOLVER_HOME=$ELMER_PREFIX/share/elmersolver
export LD_LIBRARY_PATH=$ELMER_PREFIX/lib:$ELMER_PREFIX/lib/elmersolver:$ELMER_PREFIX/share/elmersolver/lib:$LD_LIBRARY_PATH
export LIBRARY_PATH=$ELMER_PREFIX/lib/elmersolver:$ELMER_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
export ESS_MPIRUN=${ESS_MPIRUN:-"mpirun -np {n} --bind-to none${MPI_HOSTFILE:+ --hostfile $MPI_HOSTFILE}"}
unset ESS_SLIDING ESS_HEAT_LIMITER ESS_SEA_SPRING_DT ESS_STRAIN_HEAT_POSITIVE ESS_NO_CONVECTION
export ESS_CONTACT_FUNCTION=elmerstreams
# per-step output as the 3D runs (jobs/watch_run.sh JOBID): run directories named by job, every solver timed, the step check
export ESS_RUN_LABEL=${ESS_RUN_LABEL:-job${SLURM_JOB_ID:-local}} ESS_SOLVER_TIMING=${ESS_SOLVER_TIMING:-1} ESS_STEP_CHECK=${ESS_STEP_CHECK:-1}
# SHEET_MELT_K=<mc m/yr>: refreezing seals the sheet (as jobs/flowline_remesh_transient.cmd)
[ -n "$SHEET_MELT_K" ] && export ESS_SHEET_MELT_K=$SHEET_MELT_K && echo "water sheet K sealed by refreezing: mc $SHEET_MELT_K m/yr"
export ESS_THERMAL=elmerstreams ESS_SHEET_SOLVER=${SHEET:-cs}
[ -n "$CFG" ] && [ -f "$CFG" ] || { echo "CFG not set or no such file: $CFG"; exit 1; }
[ -n "$STATE" ] && [ -f "$STATE" ] || { echo "STATE not set or no such file: $STATE"; exit 1; }
TAG=${TAG:-$(basename "$STATE" .npz)}
OUTDIR=$(dirname "$CFG")/../transient_$TAG
mkdir -p "$OUTDIR"
START=$OUTDIR/start.npz
if [ -n "$START_READY" ]; then
    START=$STATE      # START_READY=1: STATE already carries the sheet among its frozen fields (e.g. a transferred transient start)
    echo "$(date +%T) start state $STATE as it is (START_READY)"
elif [ "${CHUNK_OFFSET:-0}" = 0 ]; then
    echo "$(date +%T) start state from $STATE: the steady water sheet made a complete bed field"
    python3 -u jobs/transient_start.py "$STATE" "$START"
else
    START=$STATE
    echo "$(date +%T) resuming from $STATE (chunk ${CHUNK_OFFSET})"
fi
echo "$(date +%T) transient on $CFG: dt ${DT:-0.1} yr x ${STEPS:-10} steps x ${CHUNKS:-10} chunks, thermal elmerstreams, sheet solver ${SHEET:-cs}; output $OUTDIR"
python3 -u -m ess run "$CFG" --state "$START" --dt ${DT:-0.1} --steps ${STEPS:-10} --chunks ${CHUNKS:-10} --friction-heat ${FRICTION:-loads} ${SAVE_LOADS:+--save-loads} \
    --save-every ${SAVE_EVERY:-1} --hydro-diag --chunk-offset ${CHUNK_OFFSET:-0} --out "$OUTDIR/transient.npz"
echo "$(date +%T) done"
