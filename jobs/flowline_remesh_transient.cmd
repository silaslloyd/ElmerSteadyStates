#!/bin/bash
#SBATCH --output=./slurms/flremtr_%j.out
#SBATCH --job-name=flremtr
#SBATCH --ntasks=256
#SBATCH --time=3-00:00:00
#
# One submit: a converged flowline point remeshed (jobs/gl_remesh_point.py: BASE m everywhere, FINE m over the cold/temperate head +- BAND km
# and over the grounding line +- GLBAND km, graded over GRADE km), solved again at the same d (Newton, both masks frozen; SOLVE=0: skip, start
# from the transferred state), then the full transient from it (jobs/gl_transient_point.cmd: DT x STEPS x CHUNKS, a state every chunk).
#   CFG=work/gl_ssa_gl549/refined/i0250.toml STATE=work/gl_ssa_gl549/extrap_sweep_gl549s100q_h400/newton/points/state_01489.npz TAG=U01489 \
#     BASE=500 FINE=100 BAND=10 GLBAND=10 GRADE=5 DT=10 STEPS=10 CHUNKS=1000 sbatch jobs/flowline_remesh_transient.cmd
# Dry run on the login node (the res_points and the element count only, no Elmer):
#   python3 jobs/gl_remesh_point.py CFG STATE --tag TAG --base-res 500 --fine 100 --up-km 10 --down-km 10 --gl-band-km 10 --grade-km 5 --dry-run
# Outputs: <work>/<TAG>/ (mesh, start.npz), <work>/refined/<TAG>.toml, <work>/remesh_<TAG>/seg_<TAG>/points/ (the re-solved point),
# <work>/transient_<TAG>_dt<DT>/ (the transient). Resume the transient alone with jobs/gl_transient_point.cmd (its header).
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p slurms
export ELMER_MODULE=${ELMER_MODULE:-elmerfem/2026-10-28} ELMER_PREFIX=${ELMER_PREFIX:-/SCRATCH/$USER/elmer/install6}   # the 3D runs' build: run_gl_ess.cmd rebuilds the shared elmer/*.so whenever the ElmerSolver path changes
bash periodic_test/run_gl_ess.cmd build
module load "$ELMER_MODULE"
export PATH=$ELMER_PREFIX/bin:$PATH ELMER_HOME=$ELMER_PREFIX
export ELMER_LIB=$ELMER_PREFIX/share/elmersolver/lib ELMER_SOLVER_HOME=$ELMER_PREFIX/share/elmersolver
export LD_LIBRARY_PATH=$ELMER_PREFIX/lib:$ELMER_PREFIX/lib/elmersolver:$ELMER_PREFIX/share/elmersolver/lib:$LD_LIBRARY_PATH
export LIBRARY_PATH=$ELMER_PREFIX/lib/elmersolver:$ELMER_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
export ESS_MPIRUN="mpirun -np {n} --bind-to none"
unset ESS_SLIDING ESS_HEAT_LIMITER ESS_SEA_SPRING_DT ESS_STRAIN_HEAT_POSITIVE ESS_NO_CONVECTION
export ESS_CONTACT_FUNCTION=elmerstreams ESS_NEWTON_TOL=${NEWTON_TOL:-5e-5}
# per-step output as the 3D runs (jobs/watch_run.sh JOBID): run directories named by job, every solver timed, the step check (CFL etc.)
export ESS_RUN_LABEL=job${SLURM_JOB_ID:-local} ESS_SOLVER_TIMING=1 ESS_STEP_CHECK=${STEP_CHECK:-1}
# the sheet's melt dependence, as jobs/scaling_tests.cmd: SHEET_MELT_N=1|<Cm MPa yr> (N = (N0 hr + Cm m)/sqrt(h^2+eps^2); 1: Cm = the ice
# viscosity), SHEET_MELT_K=<mc m/yr> (refreezing seals the sheet)
[ -n "$SHEET_MELT_N" ] && export ESS_SHEET_MELT_N=$SHEET_MELT_N && echo "water sheet N with the melt-opening term: Cm $SHEET_MELT_N"
[ -n "$SHEET_MELT_K" ] && export ESS_SHEET_MELT_K=$SHEET_MELT_K && echo "water sheet K sealed by refreezing: mc $SHEET_MELT_K m/yr"
[ -n "$CFG" ] && [ -f "$CFG" ] || { echo "CFG not set or no such file: $CFG"; exit 1; }
[ -n "$STATE" ] && [ -f "$STATE" ] || { echo "STATE not set or no such file: $STATE"; exit 1; }
[ -n "$TAG" ] || { echo "set TAG (the new mesh / config name)"; exit 1; }
W=$(dirname "$(dirname "$CFG")")
echo "$(date +%T) remesh $STATE: ${BASE:-500} m base, ${FINE:-100} m over the head +- ${BAND:-10} km and the grounding line +- ${GLBAND:-10} km, graded over ${GRADE:-5} km; tag $TAG"
python3 -u jobs/gl_remesh_point.py "$CFG" "$STATE" --tag "$TAG" --base-res ${BASE:-500} --fine ${FINE:-100} --up-km ${BAND:-10} \
    --down-km ${BAND:-10} --gl-band-km ${GLBAND:-10} --grade-km ${GRADE:-5} $( [ "${SOLVE:-1}" = 0 ] && echo --no-solve )
if [ "${SOLVE:-1}" = 0 ]; then
    # the transferred start has no steady sheet (transfer keeps only the frozen fields): make the transient start on the source's
    # mesh first (jobs/transient_start.py: its steady sheet into the frozen fields), carry that over (ess transfer takes the frozen
    # sheet, nearest bed node in x), and the same shelf break as jobs/gl_remesh_point.py
    D=$W/$TAG
    python3 -u jobs/transient_start.py "$STATE" $D/src_tstart.npz
    python3 -u -m ess transfer $W/refined/$TAG.toml --state $D/state0.npz --from $D/src_tstart.npz --out $D/tstart0.npz
    python3 -u jobs/shelf_break.py $D/tstart0.npz $D/tstart.npz --strip-divide-r-km 1520.8 --r-break-km 450 --factor 30 --width-km 10 --force
    NST=$D/tstart.npz
    export START_READY=1
else
    NST=$(ls -t $W/remesh_$TAG/seg_$TAG/points/state_*.npz | head -1)
fi
echo "$(date +%T) transient from $NST"
CFG=$W/refined/$TAG.toml STATE=$NST TAG=${TAG}_dt${DT:-10} DT=${DT:-10} SKIP_BUILD=1 bash jobs/gl_transient_point.cmd
