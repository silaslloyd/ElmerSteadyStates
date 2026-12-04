#!/bin/bash
#SBATCH --output=./slurms/gl_margin_track_%j.out
#SBATCH --job-name=glmargin
#SBATCH --ntasks=128
#SBATCH --time=3-00:00:00
#
# Track a consistency boundary in the surface temperature (jobs/gl_margin_track.py): from a bracket (a consistent and an inconsistent state) at the
# known Tsurf, step Tsurf by DT (0.1 K) and find the new boundary by Newton at the old consistent state, a short sweep with bisection beyond it, and
# repeat. One job; nothing submitted from inside. About 4-7 h per T step (6 steps by default); resubmitting with the same LABEL continues.
#   C_STATE=work/gl_ssa_gl549/<consistent state>.npz I_STATE=<inconsistent state>.npz LABEL=p375 PFX=y sbatch jobs/gl_margin_track.cmd
#   DRY=1 C_STATE=... I_STATE=... bash jobs/gl_margin_track.cmd      # print the stages only
# MAP_STEPS=5 (a shorter Newton horizon, 250 yr instead of the default 500; every Newton of the track and its sweeps; the tolerance scales with it): ... MAP_STEPS=5 sbatch jobs/gl_margin_track.cmd
# Output: work/gl_ssa_gl549/margin_<LABEL>/margin.csv (T, the bracket's d and head x (km), width, state), the steps' folders. All settings: jobs/gl_margin_track.py.
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p slurms
export ELMER_MODULE=${ELMER_MODULE:-elmerfem/2026-10-28} ELMER_PREFIX=${ELMER_PREFIX:-/SCRATCH/$USER/elmer/install2}
bash periodic_test/run_gl_ess.cmd build
module load "$ELMER_MODULE"
export PATH=$ELMER_PREFIX/bin:$PATH ELMER_HOME=$ELMER_PREFIX
export ELMER_LIB=$ELMER_PREFIX/share/elmersolver/lib ELMER_SOLVER_HOME=$ELMER_PREFIX/share/elmersolver
export LD_LIBRARY_PATH=$ELMER_PREFIX/lib:$ELMER_PREFIX/lib/elmersolver:$ELMER_PREFIX/share/elmersolver/lib:$LD_LIBRARY_PATH
export LIBRARY_PATH=$ELMER_PREFIX/lib/elmersolver:$ELMER_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
export ESS_MPIRUN="mpirun -np {n} --bind-to none"
unset ESS_SLIDING ESS_HEAT_LIMITER ESS_SEA_SPRING_DT ESS_STRAIN_HEAT_POSITIVE ESS_NO_CONVECTION
export ESS_CONTACT_FUNCTION=elmerstreams
if [ -n "$MAP_STEPS" ] && [ "$MAP_STEPS" -gt 0 ] && [ -z "$NEWTON_TOL" ] && [ -z "$ESS_NEWTON_TOL" ]; then
    NEWTON_TOL=$(awk -v n="$MAP_STEPS" 'BEGIN { printf "%.3g", 5e-5 * n * 50 / 500 }')
    echo "$(date +%T) Newton horizon $MAP_STEPS steps = $((MAP_STEPS * 50)) yr: tolerance scaled to $NEWTON_TOL (F = map(x) - x grows with the horizon)"
fi
export NEWTON_TOL
export ESS_NEWTON_TOL=${ESS_NEWTON_TOL:-${NEWTON_TOL:-5e-5}}
exec python3 -u jobs/gl_margin_track.py
