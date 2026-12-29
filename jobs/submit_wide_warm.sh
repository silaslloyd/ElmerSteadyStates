#!/bin/bash
# The gl549 strip twice as wide (130 km, configs/coarse_rect_gl549_w130.toml; 26 Dec 2026), warm (Tsurf 270.15): the
# warm half-res run's settings (job 32864, as jobs/submit_cold_branch.sh without TSURF), dt 20, 200 m finest, the
# triangle budget doubled with the area (1 M). The start (default): the laterally uniform gl549 flowline steady state
# (the 65 km strip's own start, sweep point g: work/gl_ssa_gl549/extrap_sweep_gl549s100q_h400/newton/points/
# state_01489.npz) carried across y (ess transfer, column by column along x) onto the new config's start mesh (ess setup
# in the job) at t = 0, then remeshed before the first step (REMESH_FIRST): streams form by themselves, as in the 65 km run.
# ROT=1 (default): the Stokes initial guess rotated to the normal-tangential frame before each solve, as the 65 km runs
# (FS SSA Rotate Guess in their sif, e.g. job 32887: ~15 GCR iterations per solve; job 32900 without it: ~342).
# TILE=1: instead the 65 km warm state at 63000 yr (branch_cold_start.npz, mesh 32864m008) tiled twice across.
# Own work dirs: work/coarse_rect_gl549_w130u (uniform start), work/coarse_rect_gl549_w130 (TILE=1, job 32900):
# remesh_now, elmer_overrides.txt and remesh_overrides.txt go THERE.
#   bash jobs/submit_wide_warm.sh                      (1024 processes, as far as the 3-day limit gets)
#   RANKS=2048 bash jobs/submit_wide_warm.sh           (another process count)
#   FROM=work/gl_ssa_gl549/remesh_R0480/seg_R0480/points/state_00689.npz bash jobs/submit_wide_warm.sh   (the uniform start from another flowline state)
#   restarts from a checkpoint: jobs/restart_wide.sh (STATE, T0, MESH, TSURF: no remesh first)
cd /SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates || exit 1
if [ -n "$STATE" ]; then
    # a restart (jobs/restart_wide.sh): STATE on mesh MESH (case dir) at model time T0, no remesh first, TSURF optional
    : "${T0:?T0 (the model time of STATE) not set}" "${MESH:?MESH (the mesh STATE is on) not set}"
    S=$STATE TA=""
elif [ -n "$TILE" ]; then
    S=work/coarse_rect_gl549/branch_cold_start.npz T0=63000
    TA="--tile-mesh work/coarse_rect_gl549/case/32864m008 --tile-width 65000"
    [ -d work/coarse_rect_gl549/case/32864m008 ] || { echo "no work/coarse_rect_gl549/case/32864m008"; exit 1; }
else
    S=${FROM:-work/gl_ssa_gl549/extrap_sweep_gl549s100q_h400/newton/points/state_01489.npz} T0=0 TA=""   # FROM=<flowline state>: another uniform start
fi
[ -f $S ] || { echo "no $S"; exit 1; }
if [ -n "$TILE" ]; then W=work/coarse_rect_gl549_w130 PT=W; else W=work/coarse_rect_gl549_w130u PT=U; fi   # separate work dirs
# RESTART=1: start again from the existing $W/start.npz (the same tiled / transferred start, set up already)
[ -f $W/start.npz ] && [ -z "$RESTART" ] && [ -z "$STATE" ] && { echo "$W/start.npz exists: the job would start from it (not a new tiled start; RESTART=1 to do that)"; exit 1; }
for f in remesh_now elmer_overrides.txt remesh_overrides.txt; do [ -e $W/$f ] && echo "note: $W/$f exists and will be used"; done
DT=${DT:-20}
KEEP=$(awk -v d=$DT 'BEGIN{e = 5000 / d; if (e != int(e)) exit 1; print e}') || { echo "5000 / DT is not whole"; exit 1; }
echo "130 km warm strip from $S (t = $T0${TILE:+, tiled}), DT $DT, outputs and checkpoints every ${EVERY:-50} steps, kept every $KEEP, ${RANKS:-1024} processes"
export ELMER_MODULE=elmerfem/2026-10-28 ELMER_PREFIX=/SCRATCH/slloyd/elmer/install6 \
  ROT=${ROT:-1} BED=none BIND=core CHECKPOINT_EVERY=${EVERY:-50} CHECKPOINT_KEEP_EVERY=$KEEP DIAGNOSTICS=3 DT=$DT \
  ESS_REMESH_CT_FRACTION=0.01 ESS_RESIDUAL_MAP=1 \
  FRICTION_HEAT=loads FS_LINTOL=1e-9 FS_SSA=10 FS_SSA_SHELF=ssa FS_SSA_UPDATE=1 GLMODE=contact \
  HEAT=1 HEAT_FOLD=1 HEAT_SOLVER=GCR:ILUT:1e-3 HEAT_TOL=5e-9 ILU_ORDER_SELECT=1 \
  MAR_REBUILD_PREC=same MAR_SET=P NL=2 NO_ABORT=1 NOWARMUP=1 PARTITION_SEAM=7 PARTITION_WORK=1 RECOMPUTE=200 \
  REMESH_AUTO=1 REMESH_FIRST=$([ -n "$STATE" ] && echo 0 || echo 1) REMESH_MIN_STEPS=20 \
  REMESH_ARGS="--max-triangles 1000000 --grade 0.05 --directional --band-max-km 8 --fine 200 --fine-margin 200 --gl-band-km 10 --ct-band-km 5 --shelf-h 10000 --h-max 10000 --h-max-bg 2000 --far-h 5000" \
  SHEET=cs SHEET_CONV=norm SHEET_GL_OPEN=1 SHEET_IMPLICIT=1 SHEET_MELT_K=5e-4 SHEET_RELAX=1 SHEET_TOL=1e-4 \
  SLIDING=subtemperate SPRING_DT=20 STEP_CHECK=1 STEPS=20 STRAIN_HEAT=1 THERMAL=elmerstreams TIMING=1 TOL=1e-5 \
  VTU_EVERY=${VTU:-${EVERY:-50}} WARMUP_ILU=0 TL=3-00:00:00 \
  TIME_OFFSET=$T0 UNTIL=${UNTIL:-200000}
if [ -n "$STATE" ]; then
    export MESH_DB=$MESH START_STATE=$S          # scaling_sweep: START_STATE -> WARMUP_STATE (warm start, rotated guess)
    unset FROM TRANSFER_ARGS
    [ -n "$TSURF" ] && export TSURF && echo "surface temperature $TSURF K (ess run --p)"
    echo "restart from $S on $MESH at t = $T0, no remesh first"
else
    export FROM=$S TRANSFER_ARGS="$TA"
fi
bash jobs/scaling_sweep.sh $PT${RANKS:-1024}
