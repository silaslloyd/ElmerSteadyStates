#!/bin/bash
#SBATCH --output=./slurms/gl_tscan_%j.out
#SBATCH --job-name=gltscan
#SBATCH --ntasks=128
#SBATCH --time=2-00:00:00
#
# A Tsurf scan at a fixed d (jobs/gl_tscan.py): Newton at d for a list of Tsurf values, each from the previous result; the Newton and GMRES
# iterations per T tell a fold (they grow without bound toward a limit T) from a residual that only stalls (they stay as they were).
#   STATE=work/gl_ssa_gl549/sweep_q490c_t06a/seg_g06a0510/points/state_00352.npz CFG=work/gl_ssa_gl549/refined/g06a0510.toml D_KM=35.2 \
#   LABEL=q490c PS="269.54 269.52 269.50 269.48 269.46" sbatch jobs/gl_tscan.cmd
# Output: work/gl_ssa_gl549/tscan_<LABEL>/tscan.csv and a sweep folder per T.
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p slurms
: "${STATE:?STATE}" "${CFG:?CFG}" "${D_KM:?D_KM}" "${LABEL:?LABEL}" "${PS:?PS (the Tsurf values, in order)}"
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
exec python3 -u jobs/gl_tscan.py --state "$STATE" --cfg "$CFG" --d-km "$D_KM" --label "$LABEL" --p $PS
