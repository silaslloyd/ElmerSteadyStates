#!/bin/bash
#SBATCH --output=./slurms/gl_temperate_check_%j.out
#SBATCH --job-name=gltcheck
#SBATCH --ntasks=128
#SBATCH --time=1-00:00:00
#
# The consistency (cold bed above melting, the patch's water sheet from the CS hydrology) of the FULLY TEMPERATE steady state of every
# Tsurf: the sweep's own check, one point at d = the grounding line's position (head x = 0), from each branch's steady_temperate.npz on its own
# mesh/config (refined/branch_<TAG>.toml). One Newton check per Tsurf (the state is converged: the first residual should already be small),
# then the sweep's hydrology and consistency rows. Output work/gl_ssa_gl<GL>/temperate_check/<letter>/sweep.csv (base = 268.15 K), for plots/consistency_map.py.
#   sbatch jobs/gl_temperate_check.cmd
# GL (default 549), SHELF (default 100), LETTERS (default "base p m q n r t"; one: LETTERS=q), NEWTON_TOL (default 5e-5).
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
export ESS_NEWTON_TOL=${NEWTON_TOL:-5e-5}
GL=${GL:-549}
SHELF=${SHELF:-100}
W=work/gl_ssa_gl$GL
for L in ${LETTERS:-base p m q n r t}; do
    if [ "$L" = base ]; then TAG=gl${GL}s${SHELF}; else TAG=gl${GL}s${SHELF}$L; fi
    CFG=$W/refined/branch_$TAG.toml
    STATE=$W/branch_$TAG/steady_temperate.npz
    [ -f "$CFG" ] && [ -f "$STATE" ] || { echo "$(date +%T) $L: no $CFG or $STATE, skipped"; continue; }
    # the grounding line's position of the state = the whole grounded bed = d (head x = 0)
    DKM=$(python3 -c "
import sys; sys.path.insert(0, '.')
from ess.statefile import load_state
from ess.spectrum import patch_mask
s = load_state('$STATE')
print(round(patch_mask(s.frozen, s.diag, 1e12)[2] / 1e3, 4))") || { echo "$(date +%T) $L: grounding line not read, skipped"; continue; }
    echo "$(date +%T) $L ($TAG): fully temperate state, d = $DKM km"
    python3 -u -m ess sweep "$CFG" --state "$STATE" --d-start-km $DKM --d-end-km $DKM --gl-rounds 1 --out $W/temperate_check/$L \
        || echo "$(date +%T) $L: the check failed"
done
echo "$(date +%T) done"
