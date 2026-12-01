#!/bin/bash
#SBATCH --output=./slurms/gl_tsurf_chain_%j.out
#SBATCH --job-name=gltchain
#SBATCH --ntasks=128
#SBATCH --time=3-00:00:00
#
# A Tsurf sweep at a FIXED temperate patch (jobs/gl_tsurf_chain.py): from a converged sweep point step Tsurf by DT (default -0.25 K) to TEND (266.15 K), each
# step a Newton at the same patch length d on the same mesh. One job; nothing submitted from inside. Resubmitting with the same LABEL continues.
#   C_STATE=work/gl_ssa_gl549/sweep_gl549s100p_c450/seg_bn0425/points/state_00989.npz LABEL=c450 sbatch jobs/gl_tsurf_chain.cmd
#   DRY=1 C_STATE=... bash jobs/gl_tsurf_chain.cmd      # print the stages only
# Output: work/gl_ssa_gl549/tsurf_<LABEL>/tsurf.csv (T, d, head x, grounding line, consistent, state) and a folder per Tsurf (sweep.csv + points/).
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
export ESS_NEWTON_TOL=${ESS_NEWTON_TOL:-${NEWTON_TOL:-5e-5}}
exec python3 -u jobs/gl_tsurf_chain.py
