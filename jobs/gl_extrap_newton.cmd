#!/bin/bash
#SBATCH --output=./slurms/gl_extrap_newton_%j.out
#SBATCH --job-name=glextrap
#SBATCH --ntasks=128
#SBATCH --time=3-00:00:00
#
# Newton check of an EXTRAPOLATED start (jobs/gl_extrap_newton.py, plots/extrapolation_check.py): for the temperate head at HEAD km, the
# surface and the bed temperature extrapolated from the sweep's points; the steady heat equation on that geometry with the extrapolated bed
# temperature as the Dirichlet condition; then Newton on the fixed-mask problem at that patch length (patch mask, grounded mask frozen).
# One job per head. Does not touch the running sweep (own output folder; the segment config of the newest point, its mesh).
#   SWEEP=sweep_gl549s100q HEAD=350 LAST_D=248.9 sbatch jobs/gl_extrap_newton.cmd
#   SWEEP=sweep_gl549s100q HEAD=400 LAST_D=248.9 sbatch jobs/gl_extrap_newton.cmd
# EXTRA (optional): more solved states for the extrapolation only (files, space separated: e.g. earlier checks' newton/points/state_*.npz with nearer heads).
# SWEEP (the sweep's folder under work/gl_ssa_gl<GL>), HEAD (km: the temperate head to extrapolate to, beyond the newest point's head; d = x_gl - HEAD), LAST_D (km, optional:
# only the points with d >= it, e.g. the newest point of the page you looked at), GL (default 549), NEWTON_TOL (default 5e-5, the sweep's),
# FINE (m, default 100: the new mesh's band at the head, over HEAD +- PAD km, PAD default 10; FINE=0: the newest point's mesh), ORDER (default 2), OUT (default work/gl_ssa_gl<GL>/extrap_<SWEEP>_h<HEAD>). PREPARE_ONLY=1: only the start state and the bed table (no Elmer).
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
unset ESS_SLIDING ESS_HEAT_LIMITER ESS_SEA_SPRING_DT ESS_STRAIN_HEAT_POSITIVE ESS_NO_CONVECTION   # (the heat step sets its own sea spring dt)
export ESS_CONTACT_FUNCTION=elmerstreams
export ESS_NEWTON_TOL=${NEWTON_TOL:-5e-5}
GL=${GL:-549}
W=work/gl_ssa_gl$GL
[ -n "$SWEEP" ] && [ -n "$HEAD" ] || { echo "set SWEEP (e.g. sweep_gl549s100q) and HEAD (km)"; exit 1; }
[ -d "$W/$SWEEP" ] || { echo "no $W/$SWEEP"; exit 1; }
echo "$(date +%T) extrapolated Newton check: $W/$SWEEP, head $HEAD km${LAST_D:+, points with d >= $LAST_D km}; newton tol $ESS_NEWTON_TOL; 128 tasks"
python3 -u jobs/gl_extrap_newton.py $W/$SWEEP --head-km $HEAD --order ${ORDER:-2} --fine ${FINE:-100} --pad-km ${PAD:-10} ${LAST_D:+--last-d-km $LAST_D} ${EXTRA:+--extra $EXTRA} ${OUT:+--out-dir $OUT} \
    $( [ "$PREPARE_ONLY" = 1 ] && echo --prepare-only )
echo "$(date +%T) done"
