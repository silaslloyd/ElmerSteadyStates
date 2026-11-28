#!/bin/bash
#SBATCH --output=./slurms/gl_q480_chain_%j.out
#SBATCH --job-name=glq480chain
#SBATCH --ntasks=128
#SBATCH --time=3-00:00:00
#
# ONE job, three stages one after the other on this node (no job submits another, so none can be refused by the submit limit):
#   1. the +2 K (270.15 K) sweep step from the converged x = 480 km point to x = 482 km (DX km, default 2; no bisection)
#   2. the 20 m head remesh of the x = 480 km point (jobs/gl_remesh_point.cmd, run here, not submitted)
#   3. the Arnoldi stability (M = 20, jobs/gl_stability.cmd, run here) on the remeshed state
# A stage that fails does not stop the next ones. Expect: stage 1 ~2 h, stage 2 ~1 h, stage 3 ~35 min base + ~41 min per Arnoldi step (~14 h).
#   sbatch jobs/gl_q480_chain.cmd
# DRY=1 (run with bash, not sbatch): only print what each stage would run. DX, M (default 20), FINE (default 20), BASE_OUT (default gl549s100q480),
# N (the x = 480 km state's number, d in 100 m: default 00689).
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}" || exit 1
mkdir -p slurms
W=work/gl_ssa_gl549
BASE_OUT=${BASE_OUT:-gl549s100q480}
N=${N:-00689}
S480=$(ls $W/sweep_$BASE_OUT/seg_*/points/state_$N.npz 2>/dev/null | head -1)
[ -n "$S480" ] || { echo "no $W/sweep_$BASE_OUT/seg_*/points/state_$N.npz"; exit 1; }
SEG=$(basename "$(dirname "$(dirname "$S480")")")
C480=$W/refined/${SEG#seg_}.toml
[ -f "$C480" ] || { echo "no $C480"; exit 1; }
D_END=$(python3 -c "import numpy as np; print(round(float(np.load('$S480')['meta::sweep_d']) / 1e3 - ${DX:-2}, 4))") || exit 1
run() { echo "$(date +%T) == $*"; if [ "${DRY:-0}" = 1 ]; then return 0; fi; "$@"; echo "$(date +%T) == exit $?"; }
echo "$(date +%T) chain on $S480 (config $C480): step to d = $D_END km; remesh; Arnoldi"

# 1. the step to x = 482 km
( TAG=gl549s100q OUT=gl549s100q482 TAGP=z STEP=${DX:-2} D_END=$D_END FROM_POINT=$S480 BISECT=0 BISECT_SPAWN=0 run bash jobs/gl_sweep.cmd )

# 2. the 20 m remesh of the x = 480 km point
( CFG=$C480 STATE=$S480 TAG=R0480 FINE=${FINE:-20} run bash jobs/gl_remesh_point.cmd )

# 3. the Arnoldi on the remeshed state
RS=$W/remesh_R0480/seg_R0480/points/state_$N.npz
if [ -f "$RS" ] || [ "${DRY:-0}" = 1 ]; then
    ( CFG=$W/refined/R0480.toml STATE=$RS M=${M:-20} run bash jobs/gl_stability.cmd )
else
    echo "$(date +%T) no remeshed state $RS: the stability stage is skipped"
fi
echo "$(date +%T) chain done"
