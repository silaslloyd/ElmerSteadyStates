#!/bin/bash
# Two flowline transients side by side on a machine without a scheduler (overflow): the gl549 flowline from two steady
# states either side of the stability boundary of the consistency map (plots/consistency_map.sh), dt 10 yr, a state saved
# every 100 yr (STEPS x CHUNKS: each chunk a fresh Elmer run), 50 kyr. Each run: jobs/gl_transient_point.cmd under nohup,
# NP processes; output work/gl_ssa_gl549/transient_<TAG>/ (transient_chunks/points/state_XXXX.npz), log slurms/overflow_<TAG>.log.
#   NP=128 bash jobs/overflow_transients.sh          (both at once, 128 processes each)
#   ONLY=T270p15_x480 bash jobs/overflow_transients.sh  (just one of them)
# ELMER_PREFIX / ELMER_MODULE as on tethys unless set; MPI_HOSTFILE=FILE: mpirun --hostfile FILE (several machines).
# Stop a run: kill the pid printed (and its mpirun children: pkill -f "transient_<TAG>").
# Resume one: as jobs/gl_transient_point.cmd says (STATE = its last chunk's state, CHUNK_OFFSET, CHUNKS = those left).
cd "$(dirname "$0")/.." || exit 1
NP=${NP:-128}
export DT=${DT:-10} STEPS=${STEPS:-10} CHUNKS=${CHUNKS:-500} SAVE_EVERY=1 ESS_NPROCS=$NP SLURM_NTASKS=$NP
export ELMER_MODULE=${ELMER_MODULE:-elmerfem/2026-10-28} ELMER_PREFIX=${ELMER_PREFIX:-/SCRATCH/$USER/elmer/install2}
mkdir -p slurms
echo "$(date +%T) building the Elmer libraries once (log slurms/overflow_build.log)"
bash periodic_test/run_gl_ess.cmd build > slurms/overflow_build.log 2>&1 || { echo "build failed:"; tail -20 slurms/overflow_build.log; exit 1; }
W=work/gl_ssa_gl549
run() {   # TAG CFG STATE
    [ -z "$ONLY" ] || [ "$ONLY" = "$1" ] || return 0
    [ -f "$2" ] && [ -f "$3" ] || { echo "$1: missing $2 or $3"; return 1; }
    TAG=$1 CFG=$2 STATE=$3 SKIP_BUILD=1 nohup bash jobs/gl_transient_point.cmd > slurms/overflow_$1.log 2>&1 &
    echo "$1: pid $!, $NP processes, dt $DT yr, $((STEPS * CHUNKS * ${DT%.*})) yr, log slurms/overflow_$1.log, output $W/transient_$1"
}
run T270p15_x480 $W/refined/R0480.toml $W/remesh_R0480/seg_R0480/points/state_00689.npz
run T269p35_x518 $W/refined/g08a0514.toml $W/sweep_q490c_t08a/seg_g08a0514/points/state_00302.npz
