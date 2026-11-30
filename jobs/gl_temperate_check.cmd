#!/bin/bash
#SBATCH --output=./slurms/gl_temperate_check_%j.out
#SBATCH --job-name=gltemp
#SBATCH --ntasks=64
#SBATCH --time=1-00:00:00
#
# FULLY TEMPERATE state at several surface temperatures: the steady temperature, then the consistency check (hydrology).
# With the whole bed temperate (T = T0), a constant viscosity and sliding that depends on the basal temperature only, the flow and the
# geometry do not depend on Tsurf (ess temperate-sweep says the same), so for each Tsurf in PLIST, in order, each starting from the
# previous one's result:
#   1. the steady temperature on the frozen geometry (as jobs/gl_heat_steady.cmd: ess run --heat-only --bed temperate, chunks of 2 steps
#      of 1e6 yr until the rms change is below TOL), --p Tsurf;
#   2. ess sweep at ONE patch length D_KM (the whole bed, head 1 km from the divide) from that state, --gl-rounds 1: Newton from an
#      almost steady state, then the same consistency row as the map's points (sweep.csv: n_cold_above_Tm, hydro_ok, hydro_status,
#      h_min ...). No cold bed, so the thermal check is empty: the hydrology (water sheet >= 0) is what can fail.
# The summary at the end prints one line per Tsurf. One job, one slot (the account's submit cap is 10).
#
#   GL=549 sbatch jobs/gl_temperate_check.cmd
#   GL=549 PLIST="271.2 271.45 271.7 271.95 272.2" FROM=<fully temperate state> CFG=<its config> sbatch jobs/gl_temperate_check.cmd
# GL (549), TAG (gl<GL>), CFG (default work/gl_ssa_gl<GL>/refined/branch_<TAG>.toml), FROM (default the newest transient_chunks state of
# that branch), PLIST (Tsurf, K, default 271.2 271.45 271.7 271.95 272.2), OUTD (default work/gl_ssa_gl<GL>/temperate_check), TOL, CHUNKS,
# D_KM (the patch length of the check; default x_gl - 1 km).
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
unset ESS_SLIDING                              # the config's subtemperate sliding
export ESS_CONTACT_FUNCTION=elmerstreams
# the sea-pressure spring at the map's dt, not the 1e6 yr of these steps (jobs/flowline_heat_steady.cmd: with the step's dt it
# is 20000x stiffer and pins the floating base next to the grounding line)
export ESS_SEA_SPRING_DT=${ESS_SEA_SPRING_DT:-50}
GL=${GL:-549}
TAG=${TAG:-gl$GL}
W=work/gl_ssa_gl$GL
CFG=${CFG:-$W/refined/branch_$TAG.toml}
[ -f "$CFG" ] || { echo "no $CFG"; exit 1; }
FROM=${FROM:-$(ls -v $W/branch_$TAG/transient_chunks/points/state_*.npz | tail -1)}
[ -f "$FROM" ] || { echo "no state to start from ($FROM)"; exit 1; }
PLIST=${PLIST:-"271.2 271.45 271.7 271.95 272.2"}
OUTD=${OUTD:-$W/temperate_check}
mkdir -p "$OUTD"
D_KM=${D_KM:-$(python3 - <<PY
import sys
sys.path.insert(0, ".")
from ess.statefile import load_state
from ess.spectrum import gl_position
s = load_state("$FROM")
print(f"{gl_position(s.frozen, s.diag) / 1e3 - 1.0:.2f}")
PY
)}
echo "$(date +%T) fully temperate check: start $FROM (config $CFG), Tsurf $PLIST, patch length d = $D_KM km, out $OUTD"
prev=$FROM
for T in $PLIST; do
  d=$OUTD/T$T
  mkdir -p "$d"
  echo "$(date +%T) == Tsurf $T: steady heat"
  python3 -u -m ess run $CFG --state $prev --heat-only --gl frozen --bed temperate --no-remask --chunks ${CHUNKS:-20} --steps 2 \
      --dt 1e6 --until-tol ${TOL:-1e-4} --save-every 1 --p $T --out $d/heat.npz
  echo "$(date +%T) == Tsurf $T: consistency check at d = $D_KM km"
  python3 -u -m ess sweep $CFG --state $d/heat.npz --d-start-km $D_KM --d-end-km $D_KM --gl-rounds 1 --out $d/check
  prev=$d/heat.npz
done
echo "$(date +%T) summary"
python3 - <<PY
import csv, os
cols = ["p", "d_km", "x_head_km", "converged", "newton_its", "rms_F", "n_cold_above_Tm", "hydro_ok", "hydro_status", "h_min", "note"]
print("  ".join(cols))
for T in "$PLIST".split():
    f = f"$OUTD/T{T}/check/sweep.csv"
    if not os.path.exists(f):
        print(f"{T}: no {f}")
        continue
    for r in csv.DictReader(open(f)):
        print(f"T={T}: " + "  ".join(str(r.get(c, "")) for c in cols))
PY
echo "$(date +%T) done"
