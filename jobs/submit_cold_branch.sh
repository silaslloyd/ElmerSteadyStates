#!/bin/bash
# The -3 K branch of the half-res gl549 strip run (23 Dec 2026): job 32864's settings exactly (slurms/scaling_32864.env),
# from its checkpoint at model time 63000 yr (work/coarse_rect_gl549/branch_cold_start.npz, mesh 32864m008), with the
# surface temperature 270.15 -> 267.15 K (TSURF) for 100000 yr: to 163000.
#   bash jobs/submit_cold_branch.sh                     (the start: 63000 yr on 32864m008)
#   DT=10 EVERY=100 bash jobs/submit_cold_branch.sh ...   (another time step: EVERY = 1000 / DT keeps outputs and checkpoints every 1000 yr; SPRING_DT stays 20)
#   UNTIL=78000 bash jobs/submit_cold_branch.sh ...       (stop earlier than 163000, e.g. to switch the time step there)
#   REMESH_FIRST=0 bash jobs/submit_cold_branch.sh STATE T0 MESH   (start on MESH as it is, STATE already on it: no remesh first)
#   VTU=10 ...   (boundary outputs every 10 steps instead of every EVERY: a close look; checkpoints stay every EVERY)
#   bash jobs/submit_cold_branch.sh STATE.npz T0 MESH   (a restart of the branch, e.g. from its checkpoint)
cd /SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates || exit 1
S=${1:-work/coarse_rect_gl549/branch_cold_start.npz}
T0=${2:-63000}
MESH=${3:-32864m008}
[ -f $S ] || { echo "no $S"; exit 1; }
echo "cold branch from $S at t = $T0 on $MESH, to ${UNTIL:-163000}, DT ${DT:-20}, outputs every ${EVERY:-50} steps"
KEEP=$(awk -v d=${DT:-20} 'BEGIN{e = 5000 / d; if (e != int(e)) exit 1; print e}') || { echo "5000 / DT is not whole"; exit 1; }
echo "states kept every $KEEP steps (5000 yr)"
export ELMER_MODULE=elmerfem/2026-10-28 ELMER_PREFIX=/SCRATCH/slloyd/elmer/install6 \
  BED=none BIND=core CHECKPOINT_EVERY=${EVERY:-50} CHECKPOINT_KEEP_EVERY=$KEEP DIAGNOSTICS=3 DT=${DT:-20} \
  ESS_REMESH_CT_FRACTION=0.01 ESS_RESIDUAL_MAP=1 \
  FRICTION_HEAT=loads FS_LINTOL=1e-9 FS_SSA=10 FS_SSA_SHELF=ssa FS_SSA_UPDATE=1 GLMODE=contact \
  HEAT=1 HEAT_FOLD=1 HEAT_SOLVER=GCR:ILUT:1e-3 HEAT_TOL=5e-9 ILU_ORDER_SELECT=1 \
  MAR_REBUILD_PREC=same MAR_SET=P NL=2 NO_ABORT=1 NOWARMUP=1 PARTITION_SEAM=7 PARTITION_WORK=1 RECOMPUTE=200 \
  REMESH_AUTO=1 REMESH_FIRST=${REMESH_FIRST:-1} REMESH_MIN_STEPS=20 \
  REMESH_ARGS="--max-triangles 500000 --grade 0.05 --directional --band-max-km 8 --fine 200 --fine-margin 200 --gl-band-km 10 --ct-band-km 5 --shelf-h 10000 --h-max 10000 --h-max-bg 2000 --far-h 5000" \
  SHEET=cs SHEET_CONV=norm SHEET_GL_OPEN=1 SHEET_IMPLICIT=1 SHEET_MELT_K=5e-4 SHEET_RELAX=1 SHEET_TOL=1e-4 \
  SLIDING=subtemperate SPRING_DT=20 STEP_CHECK=1 STEPS=20 STRAIN_HEAT=1 THERMAL=elmerstreams TIMING=1 TOL=1e-5 \
  VTU_EVERY=${VTU:-${EVERY:-50}} WARMUP_ILU=0 TL=3-00:00:00 \
  MESH_DB=$MESH START_STATE=$S WARMUP_STATE=$S TIME_OFFSET=$T0 UNTIL=${UNTIL:-163000} TSURF=267.15
bash jobs/scaling_sweep.sh g1024
