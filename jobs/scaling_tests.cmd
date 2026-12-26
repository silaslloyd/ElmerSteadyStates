#!/bin/bash
#SBATCH --output=./slurms/scaling_%j.out
#SBATCH --job-name=scaling
#SBATCH --ntasks=128
#SBATCH --exclusive
#SBATCH --time=08:00:00
#
# Stokes solvers that might keep working on many partitions, at a given number of ranks (RANKS, default 32). Run
# it at two partition counts and compare the outer iterations per Stokes solve: a method that scales keeps them
# about the same when the ranks go up. Short runs (2 time steps, frozen grounding line) on the linear-bed test's
# mesh and start state (configs/test_gl_bed.toml, work dir work/test_gl_bed; GL_CONFIG / START for others):
#   R  GCR + ILU8 on the whole Stokes system (the current setup; the reference)
#   F  GCR + ILU0 (fails with a long shelf?)
#   S  block preconditioner, velocity block = Hypre BiCGStab + ParaSails (sparse approximate inverse: one operator
#      for the whole parallel matrix, not per partition)
#   T  the same with Hypre FSAI (factorised sparse approximate inverse)
#   U  block, velocity block = Hypre BiCGStab + BoomerAMG built on the uncoupled velocity components (HYPRE Block
#      Diagonal), the I tuning of jobs/amg_tests.cmd
#   C  GCR + ILU8 with the shelf CUT DIST km (default 30) downstream of the grounding line: a shorter mesh (same
#      nodes upstream, [case] front_km) whose calving front, with sea pressure, is at the cut. For an unbuttressed
#      shelf that front transmits the same force to the grounded ice as the whole shelf (FS-SSA coupling with the
#      SSA shelf solved exactly). The first job makes the mesh (work/test_gl_bed_cut<km>) and carries the start
#      state onto it (ess transfer).
#   D  the cut with GCR + ILU0      E  the cut with GCR + ILU1
#   G  F without Elmer's bandwidth optimisation (another elimination order: ILU0 pivots?)
#   H  F with row equilibration
#   K, L  ILU0 with Elmer's diagonal relaxation (Linear System ILU Factor 0.1, 1.0: the diagonal is multiplied by
#      1.1, 2 before factorising, the standard cure for ILU breakdown)
#   M, N  ILU0 with ILU Factor 0.01, 0.001     O  ILU1 with ILU Factor 0.01
#   P, Q, W, X  GCR + ILU2, ILU3, ILU4, ILU6 (the lowest fill that avoids the breakdown?)
#   Y, Z  Hypre FlexGMRES + Hypre ILU(0) coupling the partitions: RAS (overlapping, type 30), GMRES-ILU (Schur
#      complement on the interfaces, type 10)     V, I  the same with ILUT (types 31, 11; Hypre's default threshold)
#   A  GCR preconditioned by Elmer's own cluster (aggregation) multigrid on the whole system
#   B  the block preconditioner with the velocity block solved by Elmer's cluster multigrid
#   J  GCR with only the diagonal (Jacobi) as preconditioner: if it reduces the residual where ILU0 does not at
#      all, the ILU0 factors are broken somewhere (not merely weak)
# From the repository root, one job per partition count. No node limit: give --ntasks (default 128) and Slurm takes
# as many nodes as that needs; with --ntasks=RANKS the runs go one after another (more tasks than RANKS: several at
# once, but keep that within one node, as each mpirun starts on the first node). E.g. 512 ranks:
#   sbatch --ntasks=512 --export=ALL,ELMER_MODULE=elmerfem/2026-10-28,RANKS=512 jobs/scaling_tests.cmd
#   sbatch --export=ALL,ELMER_MODULE=elmerfem/2026-10-28,RANKS=32 jobs/scaling_tests.cmd
#   sbatch --export=ALL,ELMER_MODULE=elmerfem/2026-10-28,RANKS=128 jobs/scaling_tests.cmd
# 3D sheet: GL_CONFIG=configs/test_periodic_gl_50km.toml (its work dir's start.npz, START= for another state);
# periodic sides are partitioned in boxes RANKS/4 x 4 (as the production 64 x 4). More ranks than a node:
#   sbatch --nodes=2 --ntasks=256 --export=ALL,...,GL_CONFIG=configs/test_periodic_gl_50km.toml,RANKS=256 ...
# With y_elements > 1 the cut's start state is laterally averaged (ess transfer works on columns along x), so
# the whole-shelf runs (R, F, S, T, U) start from the same average, carried onto the full mesh.
# SET=CDE (any letters): only those runs (C, D, E also run R for their velocity comparison if R is not in SET).
# Plain GCR + ILUn on the whole Stokes system: F ILU0, 1 ILU1, P ILU2, Q ILU3, W ILU4, X ILU6 (every letter is
# taken: check a new one is not already a case below before adding it).
# Run the two jobs one after the other or at the same time (the mesh steps are locked).
# Summary at the end of slurms/scaling_<job>.out; per-run logs slurms/scaling_<job>_<letter>.log.
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p slurms
# the job's whole environment (the settings it was submitted with: a restart can repeat them exactly)
[ -n "$SLURM_JOB_ID" ] && env | sort > slurms/scaling_${SLURM_JOB_ID}.env || true
export ELMER_MODULE=${ELMER_MODULE:?ELMER_MODULE not set}
export GL_CONFIG=${GL_CONFIG:-configs/test_gl_bed.toml}
WORK=$(python3 -c "import sys, os; sys.path.insert(0, '.'); from ess.config import load_config; print(os.path.relpath(load_config('$GL_CONFIG')['_work']))" | tail -1)
CNAME=$(basename $GL_CONFIG .toml)
if [ -z "$START" ]; then
    if [ "$CNAME" = test_gl_bed ]; then START=$(ls $WORK/ref_iterative/spinup_chunks/points/state_*.npz 2>/dev/null | tail -1)
    else      # the newest saved chunk of any run in the work dir (spun up), else <work dir>/start.npz
        START=$(ls -t $WORK/*/*_chunks/points/state_*.npz 2>/dev/null | head -1)
        [ -n "$START" ] || START=$WORK/start.npz
    fi
fi
# FROM=STATE: a config whose mesh does not exist yet (e.g. configs/test_wall_gl_50km.toml) is set up first and
# STATE carried onto it (ess setup, init, transfer -> <work dir>/start.npz)
if [ ! -f "$START" ] && [ -z "$FROM" ]; then
    echo "no start state in $WORK (START=..., or FROM=... to build the mesh): $(ls $WORK 2>&1 | head -20 | tr '\n' ' ')"; exit 1
fi
RANKS=${RANKS:-32}
SET=${SET:-RFSTUCDE}
DIST=${DIST:-30}
case $SET in *[CDE]*) case $SET in *R*) ;; *) SET="R$SET";; esac;; esac
L=slurms/scaling_${SLURM_JOB_ID:-local}

bash periodic_test/run_gl_ess.cmd build
module load "$ELMER_MODULE"
if [ -n "$ELMER_PREFIX" ]; then        # a self-built Elmer (jobs/build_elmer.cmd) in front of the module's
    export PATH=$ELMER_PREFIX/bin:$PATH ELMER_HOME=$ELMER_PREFIX
    # the solver modules from the same build (Elmer's search after the bare name)
    export ELMER_LIB=$ELMER_PREFIX/share/elmersolver/lib ELMER_SOLVER_HOME=$ELMER_PREFIX/share/elmersolver
    # share/elmersolver/lib too: Elmer dlopens a solver by its bare name first (LD_LIBRARY_PATH), and the module puts its
    # own solver directory there (the heat run got the module's HeatSolveVec/HeatSolve.so and crashed)
    export LD_LIBRARY_PATH=$ELMER_PREFIX/lib:$ELMER_PREFIX/lib/elmersolver:$ELMER_PREFIX/share/elmersolver/lib:$LD_LIBRARY_PATH
    # link time too: this build's elmerf90 passes -L share/elmersolver/lib, libelmersolver is in lib/elmersolver
    export LIBRARY_PATH=$ELMER_PREFIX/lib/elmersolver:$ELMER_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
fi
if [ ! -f "$START" ]; then
    echo "$(date +%T) setting up $GL_CONFIG for $RANKS ranks, start from $FROM (log ${L}_setup.log)"
    { ESS_NPROCS=$RANKS ESS_MPIRUN="mpirun -np {n} --bind-to ${BIND:-none}" python3 -u -m ess setup $GL_CONFIG && \
      ESS_NPROCS=$RANKS ESS_MPIRUN="mpirun -np {n} --bind-to ${BIND:-none}" python3 -u -m ess init $GL_CONFIG --out $WORK/state0.npz && \
      if [ "$FROM" = none ]; then cp $WORK/state0.npz $WORK/start.npz      # FROM=none: the config's own initial state
      else python3 -u -m ess transfer $GL_CONFIG --state $WORK/state0.npz --from $FROM --out $WORK/start.npz $TRANSFER_ARGS; fi; } \
        > ${L}_setup.log 2>&1 || { echo "setup failed:"; tail -30 ${L}_setup.log; exit 1; }
    START=$WORK/start.npz
fi
# SETUP_ONLY=1: stop after the set-up (mesh, partitioning, <work>/start.npz), e.g. to edit the start state
if [ "$SETUP_ONLY" = 1 ]; then echo "$(date +%T) SETUP_ONLY: $START written, stopping"; exit 0; fi
echo "Elmer: $ELMER_MODULE -> $(command -v ElmerSolver); $RANKS ranks per run; runs $SET; start $START"
echo "solver libraries linked to ElmerSolver: $(ldd $(command -v ElmerSolver) 2>/dev/null | grep -io 'lib[a-z_]*\(hypre\|trilinos\|epetra\|ml\|ifpack\|mumps\|petsc\)[a-z_]*' | sort -u | tr '\n' ' ')"
partition() {   # $1 case dir (with footprint.msh), $2 config: add footprint/partitioning.$RANKS, converted from
    # footprint.msh exactly as `ess setup` does (same node numbering; the mesh dir only holds partitioned copies).
    # The 2D footprint: Elmer extrudes it, so every rank gets whole columns.
    if [ "$RANKS" = 1 ]; then          # serial: the unpartitioned mesh files next to the partitionings
        [ -f $1/footprint/mesh.header ] && return 0
        local per1=""; grep -q "^periodic_sides *= *true" $2 && per1="-periodic 0 1 0"
        grep -q '^geometry *= *"slab"' $2 && per1="-periodic 1 1 0"
        rm -rf $1/fp_serial
        ( cd $1 && ElmerGrid 14 2 footprint.msh -autoclean -out fp_serial $per1 ) > ${L}_partition.log 2>&1 \
            && cp $1/fp_serial/mesh.* $1/footprint/ && rm -rf $1/fp_serial && return 0
        cat ${L}_partition.log; return 1
    fi
    [ -d $1/footprint/partitioning.$RANKS ] && return 0
    echo "$(date +%T) partitioning $1/footprint for $RANKS ranks"
    if grep -q "^strip_cut_seed *=" $2; then    # a strip with jagged periodic sides: as ess setup does it (ess/case.py
        # sector_partition on the map that straightens the sides; ElmerGrid -periodic alone pairs only straight sides:
        # job 32770 died on it, "Allocation impossible in imatrix", 0 periodic mappings)
        python3 -c "import sys, os; sys.path.insert(0, '.'); from ess.config import load_config as L; from ess.case import sector_partition as P
c = L('$2')['case']; P('$1', 'footprint', $RANKS, 0.0, float(c['front_km']) * 1e3, c.get('elmergrid', 'ElmerGrid'), metisper=c.get('partitioner') == 'metisper', side_file=os.path.join('$1', 'strip_side1_footprint.txt'), strip_width=float(c['width']))" \
            > ${L}_partition.log 2>&1 || { cat ${L}_partition.log; return 1; }
        return 0
    fi
    if grep -q "^sector_angle *=\|^sector_copies *=" $2; then    # a sector: ess/case.py sector_partition (pairs kept together)
        python3 -c "import sys; sys.path.insert(0, '.'); from ess.config import load_config as L; from ess.case import sector_partition as P
c = L('$2')['case']; P('$1', 'footprint', $RANKS, float(c['sector_angle']), float(c['front_km']) * 1e3, metisper=c.get('partitioner') == 'metisper')" \
            > ${L}_partition.log 2>&1 || { cat ${L}_partition.log; return 1; }
        return 0
    fi
    local per="" part="-metiskway $RANKS"
    grep -q "^periodic_sides *= *true" $2 && per="-periodic 0 1 0"
    grep -q '^geometry *= *"slab"' $2 && per="-periodic 1 1 0"      # the slab: periodic in x as well
    # box partitions RANKS/PY x PY for periodic sides, or with BOXES=1 (else METIS); PART=metisper or the config's
    # partitioner = "metisper": Metis on the element graph with periodic partners kept together (ElmerGrid with
    # elmer/patches/03-elmergrid-metisper.patch: bash jobs/build_elmer.cmd elmergrid), periodic or not
    if [ -n "$per" ] || [ "$BOXES" = 1 ]; then part="-partition $PX $PY 1"; fi
    if [ "$PART" = metisper ] || grep -q '^partitioner *= *"metisper"' $2; then
        part="-metisper $RANKS"
        ElmerGrid 2>&1 | grep -q metisper || { echo "ElmerGrid $(command -v ElmerGrid) has no -metisper: bash jobs/build_elmer.cmd elmergrid"; return 1; }
    fi
    rm -rf $1/fp_part$RANKS
    ( cd $1 && ElmerGrid 14 2 footprint.msh -autoclean -out fp_part$RANKS $per $part ) \
        > ${L}_partition.log 2>&1 || { cat ${L}_partition.log; return 1; }
    [ -d $1/fp_part$RANKS/partitioning.$RANKS ] || { echo "ElmerGrid made no partitioning.$RANKS:"; tail -20 ${L}_partition.log; return 1; }
    mv $1/fp_part$RANKS/partitioning.$RANKS $1/footprint/ && rm -rf $1/fp_part$RANKS
}
# box partitions for periodic sides: RANKS/PY x PY (PY default 4, as the production 64 x 4; PY=1: strips across the
# whole width, so every periodic node pair is in one partition). Partitionings are kept per rank count, so a
# different PY for a rank count already partitioned needs its partitioning.<ranks> directories removed first.
if [ -z "$PY" ]; then PY=1; [ $((RANKS % 4)) = 0 ] && PY=4; fi; PX=$((RANKS / PY))
YEL=$(grep -o "^y_elements *= *[0-9]*" $GL_CONFIG | grep -o "[0-9]*$" || echo 1)
( flock 9; partition $WORK/case $GL_CONFIG ) 9> $WORK/case/.lock
case $SET in *[CDE]*)        # the shelf cut needs a grounding line (marine)
    GL=$(python3 periodic_test/run_gl_ess.py glpos $START | tail -1)
    CUT=$(python3 -c "print($GL + $DIST)")
    echo "start grounding line $GL km; shelf cut (C, D, E) at $CUT km";;
esac
export ESS_NPROCS=$RANKS ESS_MPIRUN="mpirun -np {n} --bind-to ${BIND:-none}"
# MPI_EXTRA="...": extra mpirun options for every run, e.g. "--mca pml ucx -x UCX_NET_DEVICES=ibp1s0:1" (MPI on the
# InfiniBand adapter only: tethys nodes have an InfiniBand and a RoCE/Ethernet adapter; 32726 after the 9 Dec reboot ran
# its Stokes GCR ~20x slower than 31845 with nothing else different)
[ -n "$MPI_EXTRA" ] && export ESS_MPIRUN="$ESS_MPIRUN $MPI_EXTRA" && echo "  mpirun extra options: $MPI_EXTRA"
# VALGRIND_RANK=N: that rank under valgrind memcheck (jobs/valgrind_rank.sh; the report valgrind_rankN.log in each run
# directory), the others as usual: for a heap corruption that hits one rank deterministically
[ -n "$VALGRIND_RANK" ] && export ESS_MPIRUN="$ESS_MPIRUN -x VG_RANK=$VALGRIND_RANK $PWD/jobs/valgrind_rank.sh" \
    && echo "  rank $VALGRIND_RANK under valgrind (jobs/valgrind_rank.sh)"
case $SET in *[CDE]*)
    CW=work/${CNAME}_c$(python3 -c "print(round($CUT))")     # short: Elmer cuts mesh paths at 128 characters
    CUTCFG=$CW/cut.toml
    mkdir -p $CW
    (
    flock 9
    if [ ! -f $CW/start.npz ]; then
        echo "$(date +%T) the cut mesh: front at $CUT km ($CW, log ${L}_cutprep.log)"
        python3 - "$GL_CONFIG" "$CUTCFG" "$CW" "$CUT" "$PX" "$PY" <<'PYEND'
import re, sys
src, dst, work, cut, px, py = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5], sys.argv[6]
s = open(src).read()
s, n1 = re.subn(r'^work_dir = .*$', f'work_dir = "{work}"', s, flags=re.M)
s, n2 = re.subn(r'^\[case\]\s*$', f'[case]\nfront_km = {cut}', s, flags=re.M)
if n1 != 1 or n2 != 1:
    sys.exit("cut config: work_dir / [case] lines not found in " + src)
# a fine band given directly ends just before the front; box partitions for this rank count
s = re.sub(r'^fine_band_km = \[\s*([0-9.]+)\s*,\s*[0-9.]+\s*\]',
           lambda m: f'fine_band_km = [{m.group(1)}, {cut - 2.5}]', s, flags=re.M)
s = re.sub(r'^partition = \[.*?\]', f'partition = [{px}, {py}]', s, flags=re.M)
# ess init solves Stokes once (not used): ILU0, as ILU8 on few large 3D partitions overflows Elmer's integers
s, n3 = re.subn(r'^stokes_preconditioner = .*$', 'stokes_preconditioner = "ILU0"', s, flags=re.M)
if n3 == 0:
    s = s.replace("[elmer]\n", '[elmer]\nstokes_preconditioner = "ILU0"\n', 1)
open(dst, "w").write(s)
PYEND
        { python3 -u -m ess setup $CUTCFG && python3 -u -m ess init $CUTCFG --out $CW/state0.npz && \
          python3 -u -m ess transfer $CUTCFG --state $CW/state0.npz --from $START --out $CW/start.npz; } \
            > ${L}_cutprep.log 2>&1 || { echo "cut mesh preparation failed:"; tail -30 ${L}_cutprep.log; exit 1; }
    fi
    partition $CW/case $CUTCFG
    ) 9> $CW.lock || exit 1
    echo "cut mesh $CW, start $CW/start.npz"
;; esac
RSTART=$START
# (not with R0_OUT, jobs/scaling_sweep.sh WARMUP_FROM: the warm-up starts from START itself; the averaged state is the
# config's own start on the original mesh)
if [ "${YEL:-1}" -gt 1 ] && [ -z "$R0_OUT" ]; then          # 3D: the whole-shelf runs from the same laterally averaged state as the cut
    RSTART=$WORK/scaling_start_avg.npz
    ( flock 9
      [ -f $RSTART ] || python3 -u -m ess transfer $GL_CONFIG --state $START --from $START --out $RSTART \
          > ${L}_avgprep.log 2>&1 || { echo "averaged start failed:"; tail -30 ${L}_avgprep.log; exit 1; }
    ) 9> $WORK/case/.lock || exit 1
    echo "whole-shelf runs start from $RSTART (laterally averaged, as the cut's)"
fi
# CHECKED=1: ESS's own Elmer libraries built with bounds checks (make -C elmer checked) and glibc's heap checks on
# (MALLOC_CHECK_=3): memory corruption stops the run where it happens (file and line in the Elmer log)
if [ "$CHECKED" = 1 ]; then
    make -C elmer checked > ${L}_checked_build.log 2>&1 || { echo "checked build failed:"; tail -20 ${L}_checked_build.log; exit 1; }
    export ESS_ELMER_LIBDIR=$PWD/elmer/checked
    # glibc >= 2.34 reads MALLOC_CHECK_ only with its debug allocator preloaded (libc_malloc_debug.so.0): without it
    # the heap checks were silently off. With it a bad free stops the rank at that free, not later
    MDBG=$(ls /lib/x86_64-linux-gnu/libc_malloc_debug.so.0 /usr/lib64/libc_malloc_debug.so.0 2>/dev/null | head -1)
    export ESS_MPIRUN="$ESS_MPIRUN -x MALLOC_CHECK_=3 -x MALLOC_PERTURB_=165${MDBG:+ -x LD_PRELOAD=$MDBG}"
    echo "CHECKED: ESS libraries from elmer/checked (bounds checks), glibc heap checks on (debug allocator: ${MDBG:-NOT FOUND})"
fi
SLOTS=${SLOTS:-$(( ${SLURM_NTASKS:-128} / RANKS ))}; [ $SLOTS -ge 1 ] || SLOTS=1   # runs at a time (SLOTS=1: one by one)
# BIND=core: each MPI rank pinned to its own core (mpirun --bind-to core; default none). On the full nodes of tethys-3g
# after the 9 Dec 2026 kernel/security updates, unpinned ranks made every MPI_Allreduce ~5x slower (ms for the first
# seconds): jobs/mpi_allreduce_repro.sh, job 32738. Only with one run at a time: parallel runs would share cores.
if [ "${BIND:-none}" != none ]; then
    [ $SLOTS -gt 1 ] && { echo "BIND=$BIND needs one run at a time (SLOTS=$SLOTS): pinned runs side by side would share cores"; exit 1; }
    echo "  MPI ranks pinned: --bind-to $BIND"
fi
# GLMODE=contact: the grounding line by contact every step (Elmer/Ice's SlidCoef_Contact: the sliding coefficient
# depends on the normal stress, so the Stokes problem is nonlinear; ElmerStreams' marine production, with NL=2);
# default frozen (not GL: that is the grounding-line position of the cut runs)
# CHUNKS=N: N Elmer runs of STEPS steps each (a long run), the state after every chunk saved (SAVE_EVERY, default 1)
# to <run output>_chunks/points/state_XXXX.npz; the summary then covers the last chunk only
opts="--stokes-only --chunks ${CHUNKS:-1} --steps ${STEPS:-2} --no-remask --gl ${GLMODE:-frozen} --linear-stokes block --output-level 4"
# HEAT=1: heat and strain heating on (no --stokes-only): friction heating from the Stokes loads, the config's
# [elmer] thermal; T is not capped (no limiter; with BED=cold the grounded bed has the flux condition everywhere, so it
# may go above T0, where subtemperate sliding saturates at the temperate value); T0 under the shelf
[ -n "$HEAT" ] && opts="${opts/--stokes-only /}" && echo "heat and strain heating on"
# REMESH_AUTO=1: remesh when needed (ess run --remesh-auto: elmer/RemeshTrigger ends the run when the grounding line
# or the cold/temperate transition comes near coarse mesh, ess remesh makes m001, m002, .. in the case dir and the run
# goes on there with the steps left). REMESH_ARGS: ess remesh's size options, e.g. "--max-triangles 400000 --fine 500";
# REMESH_GL_SAFETY / REMESH_CT_SAFETY (m, default 5000 / 1000), REMESH_CT_FRACTION (default 0.05): the trigger.
# Needs make -C elmer RemeshTrigger.so, and gmsh + ElmerGrid in the job (as ess setup)
# FS_LINTOL=1e-9: the iterative free-surface solves' tolerance (linear_free_surface = "iterative"; default 1e-12)
[ -n "$FS_LINTOL" ] && export ESS_FS_LINTOL=$FS_LINTOL && echo "  free-surface linear tolerance $FS_LINTOL"
# SEA_LEVEL="-500@0,-500@15000,0@30000": sea level (m) @ time (yr since the run's start), piecewise linear, a function
# of time in Elmer (every step; one long run): growing a marine sheet from a land one (jobs/thin_start.py)
[ -n "$SEA_LEVEL" ] && opts="$opts --sea-level=$SEA_LEVEL" && echo "  sea level schedule $SEA_LEVEL"
# DT_ADAPT="MIN:MAX[:CFL target[:calm steps]]": adaptive time step (DT the first one): StepCheck ends the run when
# the step should change (the CFL target, default 1, within MIN .. MAX yr; up only after that many calm steps, default
# 50) and ess run carries on with the new step to the same end time (STEPS x DT); needs STEP_CHECK (set here)
if [ -n "$DT_ADAPT" ]; then export ESS_DT_ADAPT=$DT_ADAPT ESS_STEP_CHECK=1; STEP_CHECK=1; echo "  adaptive time step $DT_ADAPT (yr; CFL target)"; fi
# DT_ADAPT_CFL=base|surface|max: which CFL the adaptive step follows (default max of the surface and the floating base;
# base: the shelf only)
[ -n "$DT_ADAPT_CFL" ] && export ESS_DT_ADAPT_CFL=$DT_ADAPT_CFL && echo "  adaptive time step by the $DT_ADAPT_CFL CFL"
# UNTIL=T: run to model time T (yr) instead of STEPS steps (ess run --until)
[ -n "$UNTIL" ] && opts="$opts --until $UNTIL" && echo "  run to model time $UNTIL yr"
# DT_ADAPT_HEAT="MAX:MIN" (s): with DT_ADAPT, the step by the heat solve's time instead of the CFL: halved after 2
# heat solves slower than MAX in a row, doubled after the calm steps (DT_ADAPT's 4th field, default 50) faster than MIN
[ -n "$DT_ADAPT_HEAT" ] && export ESS_DT_ADAPT_HEAT=$DT_ADAPT_HEAT && echo "  time step by the heat solve's time: $DT_ADAPT_HEAT s"
# TIME_OFFSET=T: the run starts at model time T (yr), e.g. a restart from a checkpoint of a longer run (SEA_LEVEL and
# ACCUM keep the whole run's times)
[ -n "$TIME_OFFSET" ] && opts="$opts --time-offset $TIME_OFFSET" && echo "  model time at the start: $TIME_OFFSET yr"
# TSURF=T: the parameter (Tsurf, K: [parameter] of the config) from this job on, e.g. a step change of the surface
# temperature at a restart (ess run --p; carried into every state the run writes, so later restarts keep it)
[ -n "$TSURF" ] && opts="$opts --p $TSURF" && echo "  parameter (Tsurf) = $TSURF"
# ACCUM="10@0,10@9000,1@10000": the accumulation times a factor @ time (yr since the run's start), piecewise linear
# (ess run --accumulation; carried across remeshes with the true time, like SEA_LEVEL)
[ -n "$ACCUM" ] && opts="$opts --accumulation=$ACCUM" && echo "  accumulation factor schedule $ACCUM"
[ "$REMESH_AUTO" = 1 ] && opts="$opts --remesh-auto $REMESH_ARGS" && echo "  remesh when needed ($REMESH_ARGS)"
# REMESH_FIRST=1 (with REMESH_AUTO=1): remesh the start state before the first step even on a fitted mesh (a restart
# with other remesh settings, e.g. a smaller --max-triangles)
[ "$REMESH_FIRST" = 1 ] && opts="$opts --remesh-first" && echo "  remesh the start state first"
[ -n "$REMESH_GL_SAFETY" ] && export ESS_REMESH_GL_SAFETY=$REMESH_GL_SAFETY
[ -n "$REMESH_CT_SAFETY" ] && export ESS_REMESH_CT_SAFETY=$REMESH_CT_SAFETY
[ -n "$REMESH_CT_FRACTION" ] && export ESS_REMESH_CT_FRACTION=$REMESH_CT_FRACTION
# REMESH_MIN_STEPS=N: at least N steps on a mesh before the next remesh (each Elmer run counts from its start; default 100)
[ -n "$REMESH_MIN_STEPS" ] && export ESS_REMESH_MIN_STEPS=$REMESH_MIN_STEPS
# STOKES_ITER_REMESH=N (with REMESH_AUTO=1): stop a run whose first Stokes solve passes N GCR iterations and remesh its
# start state (at most STOKES_ITER_REMESH_MAX, default 2, in a row; then it carries on without the check)
[ -n "$STOKES_ITER_REMESH" ] && export ESS_STOKES_ITER_REMESH=$STOKES_ITER_REMESH && echo "  remesh if the first Stokes solve passes $STOKES_ITER_REMESH GCR iterations"
[ -n "$STOKES_ITER_REMESH_MAX" ] && export ESS_STOKES_ITER_REMESH_MAX=$STOKES_ITER_REMESH_MAX
[ "${CHUNKS:-1}" -gt 1 ] && opts="$opts --save-every ${SAVE_EVERY:-1} --add-diag Pressure" && echo "long run: $CHUNKS chunks of ${STEPS:-2} steps, states every ${SAVE_EVERY:-1} chunk(s)"
# HEAT_LEGACY=1: the heat solver's legacy assembly (HeatSolveLegacy.so) instead of the vectorised HeatSolve
[ -n "$HEAT_LEGACY" ] && export ESS_HEAT_LEGACY=1 && echo "  heat: legacy assembly"
# STRAIN_HEAT=0|1: strain heating off / on (default the config's [elmer] strain_heat)
[ -n "$STRAIN_HEAT" ] && export ESS_STRAIN_HEAT=$STRAIN_HEAT && echo "  strain heating: $STRAIN_HEAT"
# FRICTION_HEAT=flux|loads|none: the frictional heating at the bed (default the config's [elmer] friction_heat)
[ -n "$FRICTION_HEAT" ] && export ESS_FRICTION_HEAT=$FRICTION_HEAT && echo "  friction heating: $FRICTION_HEAT"
# SHEET=cs|elmerstreams: which water-sheet solver THERMAL=elmerstreams uses (cs: elmer/SheetSolverhwCS)
[ -n "$SHEET" ] && export ESS_SHEET_SOLVER=$SHEET && echo "  water sheet solver: $SHEET"
# SHEET_HMIN=h: the CS sheet solver's floor on the sheet after every linear solve (unset: off; 0 is a floor at 0)
# SHEET_DCAP=0|1: the CS sheet solver's diffusion coefficient capped at 0 (default 1)
[ -n "$SHEET_DCAP" ] && export ESS_SHEET_DCAP=$SHEET_DCAP && echo "  water sheet diffusion capped at 0: $SHEET_DCAP"
[ -n "$SHEET_HMIN" ] && export ESS_SHEET_HMIN=$SHEET_HMIN && echo "  water sheet floor: $SHEET_HMIN m"
# SHEET_IMPLICIT=1: the CS sheet solver's potential-gradient flux implicit in h (K/h from the last iteration)
[ -n "$SHEET_IMPLICIT" ] && export ESS_SHEET_IMPLICIT=$SHEET_IMPLICIT && echo "  water sheet implicit advection: $SHEET_IMPLICIT"
# SHEET_UPWIND=1: streamline upwinding of that flux (with SHEET_IMPLICIT=1; default off)
[ -n "$SHEET_UPWIND" ] && export ESS_SHEET_UPWIND=$SHEET_UPWIND && echo "  water sheet advection upwinding: $SHEET_UPWIND"
# SHEET_GL_OPEN=1: the CS sheet solver's flux carried into floating nodes (the grounding line an outlet, not a wall)
[ -n "$SHEET_GL_OPEN" ] && export ESS_SHEET_GL_OPEN=$SHEET_GL_OPEN && echo "  water sheet open at the grounding line: $SHEET_GL_OPEN"
# SHEET_PREC=P: the sheet solver's linear preconditioner (default ILU8; e.g. ILU0, ILU1)
[ -n "$SHEET_PREC" ] && export ESS_SHEET_PREC=$SHEET_PREC && echo "  water sheet preconditioner: $SHEET_PREC"
# SHEET_BACKOFF=N: halve the sheet's relaxation every N Picard iterations without convergence (default 25 with
# SHEET_RELAX=1, else 0: off)
[ -n "$SHEET_BACKOFF" ] && export ESS_SHEET_BACKOFF=$SHEET_BACKOFF && echo "  water sheet relaxation back-off: $SHEET_BACKOFF"
# SHEET_CONV=norm: the sheet's convergence test on the change of its norm instead of the solution (default solution)
[ -n "$SHEET_CONV" ] && export ESS_SHEET_CONV=$SHEET_CONV && echo "  water sheet convergence measure: $SHEET_CONV"
# SHEET_NEWTON=1: Newton for the sheet once Picard has its change below 1e-2 (with SHEET_IMPLICIT=1; default 0)
[ -n "$SHEET_NEWTON" ] && export ESS_SHEET_NEWTON=$SHEET_NEWTON && echo "  water sheet Newton: $SHEET_NEWTON"
# SHEET_KH_FLOOR=1e-3: the floor of h in the sheet's advection speed K / max(h, floor) (default 0: K/h exactly; the
# runs before 2026-11-14 had 1e-3)
[ -n "$SHEET_KH_FLOOR" ] && export ESS_SHEET_KH_FLOOR=$SHEET_KH_FLOOR && echo "  water sheet K/h floor: $SHEET_KH_FLOOR"
# MESH_DB=m001: run on another footprint in the case dir (made by `ess remesh`, partitioned for the rank count there),
# with START_STATE the state on it (ess remesh --out)
[ -n "$MESH_DB" ] && export ESS_MESH_DB=$MESH_DB && echo "  mesh: $MESH_DB (case dir)"
# SHEET_TOL=1e-4: the sheet's Picard tolerance (default 1e-6)
[ -n "$SHEET_TOL" ] && export ESS_SHEET_TOL=$SHEET_TOL && echo "  water sheet Picard tolerance: $SHEET_TOL"
# SHEET_RELAX=f: the sheet solver's nonlinear relaxation factor (default 0.5; 1 = no relaxation)
[ -n "$SHEET_RELAX" ] && export ESS_SHEET_RELAX=$SHEET_RELAX && echo "  water sheet relaxation: $SHEET_RELAX"
# SHEET_N=hr_over_h|marine_term: the sheet's effective pressure (default hr_over_h with SHEET=cs)
[ -n "$SHEET_N" ] && export ESS_SHEET_N=$SHEET_N && echo "  water sheet effective pressure: $SHEET_N"
# SHEET_MELT_N=1|<Cm MPa yr>: the melt-opening term of N, N = (N0 hr + Cm m)/sqrt(h^2 + eps^2) (1: Cm = the ice viscosity)
[ -n "$SHEET_MELT_N" ] && export ESS_SHEET_MELT_N=$SHEET_MELT_N && echo "  water sheet N with the melt-opening term: Cm $SHEET_MELT_N"
# SHEET_MELT_K=mc (m/yr): refreezing seals the sheet, K = K(N)/(1 + (m-/mc)^2)
[ -n "$SHEET_MELT_K" ] && export ESS_SHEET_MELT_K=$SHEET_MELT_K && echo "  water sheet K sealed by refreezing: mc $SHEET_MELT_K m/yr"
# SHEET_MELT_N_FLOOR=f: its numerator at least f N0 hr (default 1e-6: N > 0, K bounded)
[ -n "$SHEET_MELT_N_FLOOR" ] && export ESS_SHEET_MELT_N_FLOOR=$SHEET_MELT_N_FLOOR && echo "  ... floored at $SHEET_MELT_N_FLOOR N0 hr"
# HEAT_SOLVER=METHOD:PREC or direct: the heat solve's linear solver (default BiCGStabL:ILU1), e.g. GCR:ILU0, GCR:ILU0:0.1 (ILU factor: diagonal shift), direct (MUMPS), hypre (BiCGStab + BoomerAMG)
[ -n "$HEAT_SOLVER" ] && export ESS_HEAT_SOLVER=$HEAT_SOLVER && echo "  heat linear solver: $HEAT_SOLVER"
# NO_ABORT=1: no solver ends the run when its linear system does not converge (it carries on unconverged)
[ "$NO_ABORT" = 1 ] && export ESS_NO_ABORT=1 && echo "  no abort on unconverged linear solves"
# HEAT_TOL=1e-7: the heat (and strain heating) linear solves' tolerance (default [elmer] iterative_tol, 1e-10)
[ -n "$HEAT_TOL" ] && export ESS_HEAT_TOL=$HEAT_TOL && echo "  heat linear tolerance: $HEAT_TOL"
# HEAT_RESIDUAL=1: the heat (and strain-heating) solves for the change from the previous temperature (Elmer's
# Linear System Residual Mode), so HEAT_TOL is relative to the step's change: with HEAT_TOL=1e-7 on the whole
# temperature the solve accepted the old temperature for hundreds of steps (job 32744); 1e-10 was too slow
[ "$HEAT_RESIDUAL" = 1 ] && export ESS_HEAT_RESIDUAL_MODE=1 && echo "  heat solves for the change (residual mode)"
# THERMAL=loads|nowater: [elmer] thermal; nowater: the cold/temperate mask moved every step (ColdTempMaskSolver) with the
# no-water sheet hw = sign(melt) (elmer/NoWaterSheet.F90); needs HEAT=1
[ -n "$THERMAL" ] && export ESS_THERMAL=$THERMAL && echo "  thermal: $THERMAL"
# SLIDE_YBUMP=A: the sliding coefficient times 1 + A sin(2 pi y / width) ([case] slide_ybump; states spun up with 0.8
# need it: switching it off at once leaves Stokes far from the new flow, GCR at the iteration cap)
[ -n "$SLIDE_YBUMP" ] && export ESS_SLIDE_YBUMP=$SLIDE_YBUMP && echo "  sliding y bump: $SLIDE_YBUMP"
# FNOISE=A (FNOISE_KM, FNOISE_SEED): coherent noise in the sliding coefficient, times 1 + A n(x, y), n in -1..1, periodic
# across ([elmer] friction_noise: ess/elmer.py)
[ -n "$FNOISE" ] && export ESS_FRICTION_NOISE=$FNOISE ${FNOISE_KM:+ESS_FRICTION_NOISE_KM=$FNOISE_KM} \
    ${FNOISE_SEED:+ESS_FRICTION_NOISE_SEED=$FNOISE_SEED} && echo "  friction noise: +-$FNOISE (wavelength ${FNOISE_KM:-20} km, seed ${FNOISE_SEED:-1})"
# CHECKPOINT_EVERY=N: a long single run (CHUNKS=1, many STEPS; output by VTU_EVERY) writes its state every N steps to
# checkpoint.bin.* in the run directory (periodic_test/checkpoint_state.py RUNDIR START OUT: a state to continue from)
# default: with VTU output, a checkpoint at every output step (CHECKPOINT_EVERY=0: none)
[ -z "$CHECKPOINT_EVERY" ] && [ -n "$VTU_EVERY" ] && CHECKPOINT_EVERY=$VTU_EVERY
[ "$CHECKPOINT_EVERY" = 0 ] && CHECKPOINT_EVERY=
[ -n "$CHECKPOINT_EVERY" ] && export ESS_CHECKPOINT_EVERY=$CHECKPOINT_EVERY && opts="$opts --add-diag Pressure" \
    && echo "  checkpoint every $CHECKPOINT_EVERY steps"
# CHECKPOINT_KEEP_EVERY=N: also every N steps a state that is never overwritten (keep.bin_t<step>.* in the run directory;
# jobs/restart_cold.sh JOB DT T restarts from the one at model time T)
[ -n "$CHECKPOINT_KEEP_EVERY" ] && [ "$CHECKPOINT_KEEP_EVERY" != 0 ] && export ESS_CHECKPOINT_KEEP_EVERY=$CHECKPOINT_KEEP_EVERY \
    && echo "  states kept every $CHECKPOINT_KEEP_EVERY steps (keep.bin_t*)"
# the Elmer run itself has no time limit of its own here (the config's timeout, 6 h, would stop a long single run):
# the job's wall-time limit (TL) is the limit
export ESS_ELMER_TIMEOUT=${ELMER_TIMEOUT:-604800}
# ADAPTIVE_PREC=ILU0:ILU1:ILU2: the Stokes ILU level adapted to the last solve (one up after a slow or unconverged
# solve, back to the first after ADAPTIVE_PREC_CALM (default 200) easy ones; FSSSALinsolve, marine FS-SSA runs); ADAPTIVE_PREC_FACTOR (default 5):
# "slow" = that many times the mean time of the easy solves
# MATRIX_STATS=K: every rank prints its Stokes matrix's size and longest row on the first K solves (MatrixStats: lines);
# MATRIX_STATS=stall: once at each stall (the solve after ADAPTIVE_PREC stepped up), for production runs
[ -n "$MATRIX_STATS" ] && export ESS_MATRIX_STATS=$MATRIX_STATS
# ILU_ORDER_SELECT=1: each rank's Stokes ILU(n) in Elmer's order, and where its pivots break down (a sign flip, or
# |u_ii| > 1e3 |a_ii|) also in the reversed order, the better one kept ("Linear System ILU Order Select", Elmer patch
# 05: needs ELMER_PREFIX of an Elmer built with it). One fixed order for all ranks is not enough: Elmer's broke ILU2
# on ranks 990/34 (32833), the reversed one on 962-976 (32840). Log: grep CRS_IncompleteLUSelect elmer.log
[ "$ILU_ORDER_SELECT" = 1 ] && export ESS_ILU_ORDER_SELECT=1 && echo "  Stokes ILU: order chosen per rank (Linear System ILU Order Select)"
# REVERSE_ORDER=1: the Stokes solver's node order (Elmer's reverse Cuthill-McKee) reversed ("Optimize Bandwidth
# Reverse", Elmer patch 04: needs an Elmer built with it, ELMER_PREFIX). Partition-local ILU2 broke down in Elmer's
# order on the seam partitions (rank 990 of 32837) and converged in the reversed one (plots/rank_matrix.py)
[ "$REVERSE_ORDER" = 1 ] && export ESS_REVERSE_ORDER=1 && echo "  Stokes: node order reversed (Optimize Bandwidth Reverse)"
# HEAT_FOLD=1: the periodic slave columns folded out of the heat matrix before each solve (GLDistance
# ESSFoldLinsolve): the seam's master rows get their diagonal back; block-Jacobi ILUT 201 -> 23 iterations offline
[ "$HEAT_FOLD" = 1 ] && export ESS_HEAT_FOLD=1 && echo "  heat: periodic slave columns folded (ESSFoldLinsolve)"
# PARTITION_WORK=1: remeshes partition with ElmerGrid -metisper -metisperwork (elements weighted by their matrix work:
# the periodic seam's rows carry both sides' neighbours; needs ElmerGrid with elmer/patches/06; ess/case.py)
[ "$PARTITION_WORK" = 1 ] && export ESS_PARTITION_WORK=1 && echo "  partitions weighted by matrix work (ElmerGrid -metisperwork)"
# PARTITION_SEAM=F: with PARTITION_WORK=1, the seam coupling's weight (ElmerGrid -metisperseam; fitted to a run's
# MatrixStats by jobs/partition_test.sh)
[ -n "$PARTITION_SEAM" ] && export ESS_PARTITION_SEAM=$PARTITION_SEAM && echo "  seam coupling weight $PARTITION_SEAM"
# HEAT_DUMP=K[:R1:R2..] (with RESIDUAL_MAP / ESS_RESIDUAL_MAP=1): at heat solve K the rank holding the largest share
# of the heat residual, and ranks R1.., write their local heat systems (heat_rank<R>_<K>.bin; plots/rank_matrix.py)
[ -n "$HEAT_DUMP" ] && export ESS_HEAT_DUMP="$HEAT_DUMP" && echo "  heat solve ${HEAT_DUMP%%:*}: the worst rank's heat system dumped"
# DUMP_RANKS=990:34:500 (with DIAGNOSTICS; separators : , or space): those ranks write their local Stokes system at the 2nd diagnostics solve and
# at the first stall (stokes_rank<R>_<k>.bin in the run directory; plots/rank_matrix.py)
[ -n "$DUMP_RANKS" ] && export ESS_DUMP_RANKS="$DUMP_RANKS" && echo "  dump the Stokes systems of ranks $DUMP_RANKS"
# ILU_PIVOT_FIX=1: an ILU pivot whose sign differs from its row's diagonal replaced by that diagonal (FSSSALinsolve)
[ "$ILU_PIVOT_FIX" = 1 ] && export ESS_ILU_PIVOT_FIX=1 && echo "  ILU pivot fix: sign-flipped pivots replaced by the diagonal"
# DIAGNOSTICS=K: every rank's matrix size, diagonals, ILU pivots and element shapes on the first K Stokes solves of
# each run and after each stalled solve (MatrixStats: / Diagnostics: lines in elmer.log)
[ -n "$DIAGNOSTICS" ] && export ESS_DIAGNOSTICS=$DIAGNOSTICS && echo "  diagnostics: first $DIAGNOSTICS solves and every stall"
# SEAM_PREC=ILU3: the ranks holding a stretch of the periodic seam factorise with ILU3, the rest with the set's own
[ -n "$SEAM_PREC" ] && export ESS_SEAM_PREC=$SEAM_PREC && echo "  seam ranks' preconditioner: $SEAM_PREC"
# FOLD_PERIODIC=1: the periodic slave unknowns' columns folded into their masters before each Stokes solve (FSSSALinsolve)
[ "$FOLD_PERIODIC" = 1 ] && export ESS_FOLD_PERIODIC=1 && echo "  periodic slave columns folded into their masters"
[ -n "$ADAPTIVE_PREC" ] && export ESS_ADAPTIVE_PREC=$ADAPTIVE_PREC && echo "  adaptive Stokes preconditioner: $ADAPTIVE_PREC"
[ -n "$ADAPTIVE_PREC_FACTOR" ] && export ESS_ADAPTIVE_PREC_FACTOR=$ADAPTIVE_PREC_FACTOR
export ESS_RUN_LABEL=${ESS_RUN_LABEL:-job${SLURM_JOB_ID:-local}}   # run directories named by job (jobs/watch_run.sh)
[ -n "$ADAPTIVE_PREC_CALM" ] && export ESS_ADAPTIVE_PREC_CALM=$ADAPTIVE_PREC_CALM   # easy solves before back to the first (default 200)
# implicit free surface: FSSA=adapted (elmer/ESSIncompressibleNS: the FSSA term of the previous coupled iteration
# subtracted, Ahlkrona et al. 2026) with FS_COUPLED=1 (mesh mapping and both free surfaces in the coupled loop with
# Stokes) and COUPLED_ITERS (default 3 with FS_COUPLED); FSSA=full|normal|transposed|none otherwise ([elmer] fssa)
[ -n "$FSSA" ] && export ESS_FSSA=$FSSA && echo "  FSSA: $FSSA"
if [ "$FS_COUPLED" = 1 ]; then
    export ESS_FS_COUPLED=1 ESS_COUPLED_ITERS=${COUPLED_ITERS:-3}
    echo "  free surfaces in the coupled loop, up to $ESS_COUPLED_ITERS iterations per step"
elif [ -n "$COUPLED_ITERS" ]; then export ESS_COUPLED_ITERS=$COUPLED_ITERS; fi
[ "$FSSA_PREV_TIMESTEP" = 1 ] && export ESS_FSSA_PREV_TIMESTEP=1
# MASK_IN_LOOP=1 (THERMAL=nowater with FS_COUPLED=1): the cold/temperate mask and the water sheet in the coupled loop,
# from the latest iteration (a node heated past melting turns temperate within the step, not a step later)
if [ "$MASK_IN_LOOP" = 1 ]; then export ESS_MASK_IN_LOOP=1; echo "  cold/temperate mask and water sheet in the coupled loop"; fi
# the SSA shelf (re-floating, plug flow, interface strain rate) every coupled iteration: the default with FS_COUPLED=1;
# SSA_IN_LOOP=0 runs it once before the step instead (the old way)
if [ -n "$SSA_IN_LOOP" ]; then export ESS_SSA_IN_LOOP=$SSA_IN_LOOP; fi
if [ "$FS_COUPLED" = 1 ]; then
    if [ "$SSA_IN_LOOP" = 0 ]; then echo "  SSA shelf once before the step (SSA_IN_LOOP=0)"; else echo "  SSA shelf in the coupled loop"; fi
fi
# SSA_STRESS=0: the FS/SSA interface keeps the free-floating stress instead of the SSA shelf's (a test)
if [ "$SSA_STRESS" = 0 ]; then export ESS_FS_SSA_STRESS=0; echo "  FS/SSA interface: free-floating stress (not the SSA's)"; fi
# SSA_RELAX=w: the relaxation of the interface strain rate per call (default 0.25)
if [ -n "$SSA_RELAX" ]; then export ESS_FS_SSA_RELAX=$SSA_RELAX; echo "  FS/SSA interface strain-rate relaxation $SSA_RELAX"; fi
# STEP_CHECK=1: elmer/StepCheck.F90 after every step ([elmer] step_check): the advective CFL of the surface and the
# floating base, the largest change per step, the free-surface relaxation number, in the Elmer log ("step check")
[ "$STEP_CHECK" = 1 ] && export ESS_STEP_CHECK=1 && echo "  step check on"
# YBUMP_RAMP=A:N: the y bump from A to 0 linearly over the first N chunks (ess run --ybump-ramp; long runs): a state spun
# up with the bump taken to uniform friction without a jump
[ -n "$YBUMP_RAMP" ] && opts="$opts --ybump-ramp $YBUMP_RAMP" && echo "  sliding y bump ramp: $YBUMP_RAMP"
# BED=cold (default) | temperate (sliding everywhere) | none (the start state's own bed temperatures: the land
# benchmark's temperature-dependent sliding)
[ "${BED:-cold}" != none ] && opts="$opts --bed ${BED:-cold}"
# DT=years: the time step of every run (default the config's [map] dt, 5 yr for the 50 km tests); small steps as a
# production start (e.g. DT=1e-2) make the warm-started later solves representative
[ -n "$DT" ] && opts="$opts --dt $DT" && echo "time step $DT yr"
# DT_RAMP="1e-4:1e-2:0.1*3" (colons: sbatch --export splits at commas): a sequence of time steps (years, dt*n = n steps), as a production start; sets STEPS
if [ -n "$DT_RAMP" ]; then
    export ESS_DT_RAMP=$DT_RAMP
    STEPS=$(python3 -c "import re; print(sum(int(i.partition('*')[2] or 1) for i in re.split(r'[,:;\s]+', '$DT_RAMP') if i))")
    opts=$(echo "$opts" | sed "s/--steps [0-9]*/--steps $STEPS/")
    echo "time steps $DT_RAMP yr ($STEPS steps)"
fi
# SPRING_DT=years: the sea-pressure spring's time step fixed ([elmer] sea_spring_dt; default the run's dt, which makes
# the spring ~0 at tiny steps and Stokes nearly singular under the shelf)
[ -n "$SPRING_DT" ] && export ESS_SEA_SPRING_DT=$SPRING_DT && echo "sea spring time step fixed at $SPRING_DT yr"
# SLIDING=subtemperate|temperate: the sliding law for every run ([elmer] sliding; with BED=none the start state's
# bed temperatures decide where the bed slides)
[ -n "$SLIDING" ] && export ESS_SLIDING=$SLIDING && echo "sliding: $SLIDING"
# NL=n: Stokes nonlinear iterations per time step (ElmerStreams' marine production: 2, nonlinear tolerance 1e-5;
# default the template's 1)
[ -n "$NL" ] && export ESS_STOKES_NL_ITERS=$NL && echo "Stokes nonlinear iterations per step: up to $NL"
# KEEP_WARM=1: every run also saves its pressure, so its output can warm-start later runs (WARMUP_STATE=<its .npz>)
[ "$KEEP_WARM" = 1 ] && opts="$opts --add-diag Pressure"
# FS_SSA=km: the moving full-Stokes region ([elmer] fs_ssa_km): ice more than this beyond the current grounding line
# is passive for Stokes, its face carries the free-floating shelf's stress
if [ "$FS_SSA" = none ] || [ "$FS_SSA" = 0 ]; then echo "no SSA: the whole shelf in full Stokes"
elif [ -n "$FS_SSA" ]; then export ESS_FS_SSA_KM=$FS_SSA && echo "moving full-Stokes region: up to $FS_SSA km beyond the grounding line"; fi
# FS_SSA_TARGET=loads (default: the shelf force added to the Stokes right-hand side) | elmer (Elmer's Passive Target
# boundary) | 0 (none: the interface stress free; tests)
[ -n "$FS_SSA_TARGET" ] && export ESS_FS_SSA_TARGET=$FS_SSA_TARGET && echo "  interface shelf stress: $FS_SSA_TARGET"
# FS_SSA_SHELF=frozen (default) | ssa: the passive shelf by the shallow-shelf approximation every step ([elmer]
# fs_ssa_shelf: floated, moved with the SSA velocity, the interface stress from its strain rate)
[ -n "$FS_SSA_SHELF" ] && export ESS_FS_SSA_SHELF=$FS_SSA_SHELF && echo "  passive shelf: $FS_SSA_SHELF"
# FS_SSA_UPDATE=km (default 1, [elmer] fs_ssa_update_km; 0: every step): the full-Stokes region renewed only when the
# grounding line has moved this far from where it was last set (fewer ILU rebuilds on unstructured meshes)
[ -n "$FS_SSA_UPDATE" ] && export ESS_FS_SSA_UPDATE=$FS_SSA_UPDATE && echo "  full-Stokes region renewed when the grounding line moved $FS_SSA_UPDATE km"
# REBUILD=elements:grounding: per-rank thresholds of the ILU rebuild after the active set / grounded mask changed
# (FSSSALinsolve; default 1:1, any change)
# MESHUPDATE=once: the bedrock/filler mesh update ("partial update") only at the first step of each Elmer run (the
# bedrock is frozen, so later solves repeat the same displacement; 7 s per step at 768 ranks)
# (default for marine; MESHUPDATE=every: every step)
[ "$MESHUPDATE" = once ] && export ESS_PARTIAL_UPDATE_ONCE=1 && echo "  bedrock/filler mesh update only at the first step"
[ "$MESHUPDATE" = every ] && export ESS_PARTIAL_UPDATE_ONCE=0 && echo "  bedrock/filler mesh update every step"
# TIMING=1: every Elmer solver timed in the log (Solver Timing); the summary lists the time per solver per step
[ -n "$TIMING" ] && export ESS_SOLVER_TIMING=1 && echo "  every solver timed"
# VTU_EVERY=N: a VTU of the boundaries (base, surface: velocity, grounded mask, distance to the grounding line) every N
# steps in each run's directory (work/<config>/runs/<run>/steps_t*.pvtu), to watch it in ParaView
[ -n "$VTU_EVERY" ] && export ESS_VTU_EVERY=$VTU_EVERY && echo "  boundary VTU every $VTU_EVERY step(s) in the run directories"
# VTU_FIRST=F:N0: every F steps over the first N0 steps of the main run, then every VTU_EVERY (e.g. 10:50)
[ -n "$VTU_FIRST" ] && export ESS_VTU_FIRST=$VTU_FIRST && echo "  boundary VTU every ${VTU_FIRST%%:*} step(s) for the first ${VTU_FIRST#*:}"
# REBUILD_PREC=ILU1 (or ILU0, ILU2): a rank whose active set / grounded mask changed rebuilds with this cheaper
# preconditioner instead of the solver's (ILU4); every rank waits for the slowest factorisation
[ -n "$REBUILD_PREC" ] && export ESS_FS_SSA_REBUILD_PREC=$REBUILD_PREC && echo "  forced ILU rebuilds with $REBUILD_PREC"
[ -n "$REBUILD" ] && export ESS_FS_SSA_REBUILD=$REBUILD && echo "  ILU rebuild thresholds per rank (elements:grounding changes): $REBUILD"
# TAG=name: the whole-shelf runs write <work>/scaling_<ranks><TAG>_<letter>.npz (keeps runs apart, e.g. TAG=_fsssa10)
# TOL: the GCR runs' convergence tolerance (default 1e-8)
[ -n "$TOL" ] && echo "GCR tolerance $TOL"
# STOKES_ELEMENT=Stabilized|Bubbles|P2/P1: the element for every run (default the config's). Low ILU needs
# Stabilized? (the flowline tests, where ILU0/ILU1 converged, were Stabilized; the 50 km config is Bubbles, where
# they did not reduce the residual at all)
[ -n "$STOKES_ELEMENT" ] && opts="$opts --stokes-element $STOKES_ELEMENT"
# ROT=1: the Stokes initial guess rotated to the normal-tangential frame before each solve (elmer/RotateGuess.F90;
# Elmer passes it unrotated, so warm starts begin far worse than zero at the bed nodes)
[ "$ROT" = 1 ] && opts="$opts --rotate-guess"
# CART=1: the bed condition in x/y/z components (marine template: ess run --cartesian-bed; no normal-tangential
# rotation of the bed unknowns)
[ "$CART" = 1 ] && opts="$opts --cartesian-bed"
# STOKES_SOLVER=flowsolve|ins: Elmer's older Stokes modules instead of IncompressibleNSVec
[ -n "$STOKES_SOLVER" ] && opts="$opts --stokes-solver $STOKES_SOLVER" && echo "Stokes module: $STOKES_SOLVER"
# MAXIT: the GCR iteration cap of the GCR runs (default 2000)
# FRIC=F: the sliding coefficient fcoeff times F (the periodic GL runs used 10, run_gl_ess.py --fbase; plain ess
# run, as here by default: 1)
if [ -n "$FRIC" ]; then
    FC=$(python3 -c "import sys; sys.path.insert(0, '.'); from ess.case import eval_lua_parameters as e; print(repr($FRIC * e('case/parameters.lua')['fcoeff']))" | tail -1)
    opts="$opts --lua fcoeff=$FC"; echo "sliding coefficient fcoeff x $FRIC = $FC"
fi
# LUA=name=value: a parameters.lua assignment overridden for every run (ess run --lua), e.g. LUA=Tsurf=263.15 (one
# assignment, no commas: sbatch --export splits at commas)
if [ -n "$LUA" ]; then
    opts="$opts --lua $LUA"; echo "parameters.lua override (every run): $LUA"
fi
CFG_ELEMENT=$(grep -o '^stokes_element *= *"[^"]*"' $GL_CONFIG | cut -d'"' -f2)
echo "Stokes element: ${STOKES_ELEMENT:-$CFG_ELEMENT, from the config}"

V=$WORK/scaling_files_${SLURM_JOB_ID:-local}; mkdir -p $V
mkGCR() {   # $1 file, $2 ILU level: GCR + ILU on the whole Stokes system, every iteration printed (counts)
    printf '%s\n' "  Linear System Solver = Iterative" "  Linear System Iterative Method = GCR" \
        "  Linear System GCR Restart = Integer 250" "  Linear System Max Iterations = ${MAXIT:-2000}" \
        "  Linear System Preconditioning = ILU$2" "  Linear System Convergence Tolerance = ${TOL:-1.0e-8}" \
        "  Linear System Abort Not Converged = Logical False" "  Linear System Residual Output = 1" > $1
}
mkHILU() {   # $1 file, $2 Hypre ILU type: Hypre FlexGMRES + Hypre ILU on the whole Stokes system (fill level and drop
    # threshold at Hypre's defaults: Elmer's SolveHypre.c does not pass them)
    printf '%s\n' "  Linear System Solver = Iterative" "  Linear System Use Hypre = Logical True" \
        "  Linear System Iterative Method = FlexGMRES" "  Linear System Preconditioning = ILU$2" \
        "  Hypre GMRES Dimension = Integer 250" "  Linear System Max Iterations = ${MAXIT:-2000}" \
        "  Linear System Convergence Tolerance = 1.0e-8" "  Linear System Abort Not Converged = Logical False" > $1
}
MGKEYS=("MG Method = String cluster" "MG Levels = Integer 10" "MG Smoother = String sgs"
        "MG Pre Smoothing Iterations(1) = 1" "MG Post Smoothing Iterations(1) = 1" "MG Cluster Size = Integer 0"
        "MG Cluster Alpha = Real 1.8" "MG Strong Connection Limit = Real 0.01" "MG Max Iterations = Integer 1")
mkMG() {   # $1 file: GCR preconditioned by one cycle of Elmer's own cluster (aggregation) multigrid, whole system
    mkGCR $1 0
    sed -i 's/Linear System Preconditioning = ILU0/Linear System Preconditioning = Multigrid/' $1
    for k in "${MGKEYS[@]}"; do echo "  $k" >> $1; done
}
mkBlockMG() {   # $1 file: the block preconditioner, velocity block solved by Elmer's cluster multigrid (as Elmer's
    # BlockLinElast3b test), pressure block as before
    grep -v "block 11:" elmer/stokes_block_amg.sif.in > $1
    printf '%s\n' "  block 11: Linear System Solver = Multigrid" "  block 11: Linear System Convergence Tolerance = 1.0e-2" \
        "  block 11: Linear System Max Iterations = 20" "  block 11: Linear System Abort Not Converged = Logical False" >> $1
    for k in "${MGKEYS[@]}"; do echo "  block 11: $k" >> $1; done
    sed -i 's/block 11: MG Max Iterations = Integer 1/block 11: MG Max Iterations = Integer 20/' $1
}
# Narrowing the BoomerAMG-as-solver crash (lowercase runs): a = the MLB block setup as it is (elmer/stokes_block_amg.sif.in,
# the crashing one); c = a without Stokes-Vec's block preconditioner (no pressure Schur solver); b = a with scalar
# blocks (Block Structure 1 2 3 4: u, v, w each BoomerAMG, pressure as before, no block preconditioner);
# g = a without "BoomerAMG Smooth Type" (6: Schwarz smoothers); h = a with all BoomerAMG parameters at Hypre's
# defaults (only HYPRE Block Diagonal kept); d = a with "block 11: Linear System Preconditioning = None" given; e = a with
# the pressure block solved by MUMPS
mkAMGvar() {   # $1 file, $2 variant letter
    cp elmer/stokes_block_amg.sif.in $1
    case $2 in
        c) sed -i 's/Block Preconditioner = Logical True/Block Preconditioner = Logical False/' $1;;
        b) sed -i 's/Block Preconditioner = Logical True/Block Preconditioner = Logical False/; s/Block Structure(4) = Integer 1 1 1 2/Block Structure(4) = Integer 1 2 3 4/; s/block 22:/block 44:/' $1
           for k in 22 33; do grep "block 11:" elmer/stokes_block_amg.sif.in | grep -v "Num Functions\|Block Diagonal" | sed "s/block 11:/block $k:/" >> $1; done
           sed -i '/block 11: HYPRE Block Diagonal/d; /BoomerAMG Num Functions/d' $1;;
        g) sed -i '/BoomerAMG Smooth Type/d' $1;;
        h) sed -i '/^ *BoomerAMG /d; /^ *Boomeramg /d' $1;;
        d) echo "  block 11: Linear System Preconditioning = None" >> $1;;
        f) sed -i 's/Block Matrix Reuse = Logical False/Block Matrix Reuse = Logical True/' $1;;
        e) sed -i '/block 22:/d' $1
           printf '%s\n' "  block 22: Linear System Solver = Direct" "  block 22: Linear System Direct Method = MUMPS" >> $1;;
    esac
}
# With the patched Elmer (elmer/patches/01-hypre-options.patch, ELMER_PREFIX): n = block, velocity block Hypre
# BiCGStab + NODAL BoomerAMG (all three components of a node coarsened together; HMIS, extended interpolation,
# P max 4, threshold 0.5, inner 30 its / 1e-2); o = the same with BoomerAMG as the velocity SOLVER (the crash fix);
# p = n with nodal 1 and threshold 0.8; q, r = Hypre FlexGMRES + RAS-ILU(2) / GMRES-ILU(2) on the whole system
mkNodal() {   # $1 file, $2 nodal norm, $3 strong threshold, $4 "solver" for BoomerAMG as the solver
    grep -v "block 11:\|^ *BoomerAMG \|^ *Boomeramg " elmer/stokes_block_amg.sif.in > $1
    if [ "$4" = solver ]; then
        printf '%s\n' "  block 11: Linear System Solver = Iterative" "  block 11: Linear System Use Hypre = Logical True" \
            "  block 11: Linear System Iterative Method = BoomerAMG" >> $1
    else
        printf '%s\n' "  block 11: Linear System Solver = Iterative" "  block 11: Linear System Use Hypre = Logical True" \
            "  block 11: Linear System Iterative Method = BiCGStab" "  block 11: Linear System Preconditioning = BoomerAMG" >> $1
    fi
    printf '%s\n' "  block 11: Linear System Max Iterations = 30" "  block 11: Linear System Convergence Tolerance = 1.0e-2" \
        "  block 11: Linear System Abort Not Converged = Logical False" \
        "  BoomerAMG Num Functions = Integer 3" "  BoomerAMG Nodal = Integer $2" "  BoomerAMG Coarsen Type = Integer 10" \
        "  BoomerAMG Interpolation Type = Integer 6" "  BoomerAMG P Max Elmts = Integer 4" \
        "  BoomerAMG Relax Type = Integer 6" "  BoomerAMG Strong Threshold = Real $3" >> $1
}
mkHILUk() {   # $1 file, $2 Hypre ILU type, $3 fill level
    mkHILU $1 $2; echo "  ILU Fill Level = Integer $3" >> $1
}
# With the patched Elmer (elmer/patches/02-column-coarse.patch, ELMER_PREFIX): GCR with the two-level preconditioner
# "Linear System Column Coarse": a coarse level of column modes per mesh column (default order 1: u, v, w each
# uniform and linear in the relative height, plus a uniform pressure: plug flow that satisfies incompressibility,
# and vertical shear), solved by MUMPS on rank 0, then the usual partition-local ILU/diagonal on the remaining
# residual. j = l with pre-smoothing (ILU, coarse, ILU: a V(1,1) cycle); CC_ORDER=0: the first version's uniform
# u, v (+p) only. x = ILU0 + coarse; y = x without the pressure mode; z = Diagonal + coarse; l = ILU4 + coarse;
# m = ILU0 + ILU Factor 0.01 + coarse; i = the coarse level alone (no local preconditioner: tests the coarse
# step by itself). The Elmer log reports for the first 3 applications per solve what fraction of the residual the
# coarse step leaves (|r - A x1|/|r|) and the sizes of the coarse and local corrections. CC_RANKS: MUMPS ranks for the coarse problem (default 1)
mkCC() {   # $1 file, $2 preconditioner (ILU0, Diagonal, ...), $3 pressure mode True/False
    mkGCR $1 0
    sed -i "s/Linear System Preconditioning = ILU0/Linear System Preconditioning = $2/" $1
    printf '%s\n' "  Linear System Column Coarse = Logical True" "  Linear System Column Coarse Pressure = Logical $3" \
        "  Linear System Column Coarse Ranks = Integer ${CC_RANKS:-1}" \
        "  Linear System Column Coarse Order = Integer ${CC_ORDER:-1}" >> $1
    # CC_RECOMPUTE=n: the coarse operator and its factors rebuilt every n-th solve (default 1)
    [ -n "$CC_RECOMPUTE" ] && echo "  Linear System Column Coarse Recompute = Integer $CC_RECOMPUTE" >> $1
    # CC_SELECT=1: coarse modes only in floating/grounding-line columns (GroundedMask < 0.5) and over a temperate bed
    # (ColdTempMask > 0), grown by CC_GROW (default 2) rings of neighbouring columns
    if [ "$CC_SELECT" = 1 ]; then
        printf '%s\n' "  Linear System Column Coarse Below Variable = String GroundedMask" \
            "  Linear System Column Coarse Below Value = Real 0.5" \
            "  Linear System Column Coarse Above Variable = String ColdTempMask" \
            "  Linear System Column Coarse Above Value = Real 0.0" \
            "  Linear System Column Coarse Grow = Integer ${CC_GROW:-2}" >> $1
    fi
}
mkBlock() {   # $1 file, $2 velocity-block preconditioner: block solver, velocity block Hypre BiCGStab + $2 capped
    grep -v "block 11: Linear System Iterative Method\|block 11: HYPRE Block Diagonal\|block 11: Linear System Preconditioning\|block 11: Linear System Max Iterations\|block 11: Linear System Convergence Tolerance" \
        elmer/stokes_block_amg.sif.in > $1
    printf '%s\n' "  block 11: Linear System Solver = Iterative" "  block 11: Linear System Iterative Method = BiCGStab" \
        "  block 11: Linear System Preconditioning = $2" "  block 11: Linear System Max Iterations = 50" \
        "  block 11: Linear System Convergence Tolerance = 1.0e-2" >> $1
}
for t in $(echo $SET | fold -w1); do
    case $t in
        R) mkGCR $V/R.sif.in 8;;  F) mkGCR $V/F.sif.in 0;;
        G) mkGCR $V/G.sif.in 0; echo "  Optimize Bandwidth = Logical False" >> $V/G.sif.in;;
        H) mkGCR $V/H.sif.in 0; echo "  Linear System Row Equilibration = Logical True" >> $V/H.sif.in;;
        K) mkGCR $V/K.sif.in 0; echo "  Linear System ILU Factor = Real 0.1" >> $V/K.sif.in;;
        L) mkGCR $V/L.sif.in 0; echo "  Linear System ILU Factor = Real 1.0" >> $V/L.sif.in;;
        M) mkGCR $V/M.sif.in 0; echo "  Linear System ILU Factor = Real 0.01" >> $V/M.sif.in;;
        N) mkGCR $V/N.sif.in 0; echo "  Linear System ILU Factor = Real 0.001" >> $V/N.sif.in;;
        O) mkGCR $V/O.sif.in 1; echo "  Linear System ILU Factor = Real 0.01" >> $V/O.sif.in;;
        a|b|c|d|e|f|g|h) mkAMGvar $V/$t.sif.in $t;;
        k) grep -v "^#" elmer/stokes_block.sif.in > $V/k.sif.in;;
        n) mkNodal $V/n.sif.in 4 0.5;;  o) mkNodal $V/o.sif.in 4 0.5 solver;;  p) mkNodal $V/p.sif.in 1 0.8;;
        q) mkHILUk $V/q.sif.in 30 2;;  r) mkHILUk $V/r.sif.in 10 2;;
        s|t|u|v|w) mkNodal $V/$t.sif.in 1 0.8
           case $t in
             s) sed -i 's/BoomerAMG Strong Threshold = Real 0.8/BoomerAMG Strong Threshold = Real 0.9/' $V/s.sif.in;;
             t) sed -i 's/BoomerAMG Relax Type = Integer 6/BoomerAMG Relax Type = Integer 8/' $V/t.sif.in
                echo "  BoomerAMG Num Sweeps = Integer 2" >> $V/t.sif.in;;
             u) sed -i 's/block 11: Linear System Max Iterations = 30/block 11: Linear System Max Iterations = 100/; s/block 11: Linear System Convergence Tolerance = 1.0e-2/block 11: Linear System Convergence Tolerance = 1.0e-4/' $V/u.sif.in;;
             v) sed -i 's/block 11: Linear System Max Iterations = 30/block 11: Linear System Max Iterations = 300/; s/block 11: Linear System Convergence Tolerance = 1.0e-2/block 11: Linear System Convergence Tolerance = 1.0e-6/' $V/v.sif.in;;
             w) sed -i 's/BoomerAMG Strong Threshold = Real 0.8/BoomerAMG Strong Threshold = Real 0.9/; s/block 11: Linear System Max Iterations = 30/block 11: Linear System Max Iterations = 100/; s/block 11: Linear System Convergence Tolerance = 1.0e-2/block 11: Linear System Convergence Tolerance = 1.0e-4/' $V/w.sif.in;;
           esac;;
        A) mkMG $V/A.sif.in;;  B) mkBlockMG $V/B.sif.in;;
        x) mkCC $V/x.sif.in ILU0 True;;  y) mkCC $V/y.sif.in ILU0 False;;  z) mkCC $V/z.sif.in Diagonal True;;
        l) mkCC $V/l.sif.in ILU4 True;;  i) mkCC $V/i.sif.in None True;;
        j) mkCC $V/j.sif.in ILU4 True; echo "  Linear System Column Coarse Pre Smoothing = Logical True" >> $V/j.sif.in;;
        m) mkCC $V/m.sif.in ILU0 True; echo "  Linear System ILU Factor = Real 0.01" >> $V/m.sif.in;;
        Y) mkHILU $V/Y.sif.in 30;;  Z) mkHILU $V/Z.sif.in 10;;  V) mkHILU $V/V.sif.in 31;;  I) mkHILU $V/I.sif.in 11;;
        1) mkGCR $V/1.sif.in 1;;
        P) mkGCR $V/P.sif.in 2;;  Q) mkGCR $V/Q.sif.in 3;;  W) mkGCR $V/W.sif.in 4;;  X) mkGCR $V/X.sif.in 6;;
        J) mkGCR $V/J.sif.in 0; sed -i 's/Linear System Preconditioning = ILU0/Linear System Preconditioning = Diagonal/' $V/J.sif.in;;
        C) mkGCR $V/C.sif.in 8;;  D) mkGCR $V/D.sif.in 0;;  E) mkGCR $V/E.sif.in 1;;
        S) mkBlock $V/S.sif.in ParaSails;;
        T) mkBlock $V/T.sif.in FSAI;;
        U) mkBlock $V/U.sif.in BoomerAMG
           printf '%s\n' "  block 11: HYPRE Block Diagonal = Logical True" "  block 11: BoomerAMG Coarsen Type = Integer 10" \
               "  block 11: BoomerAMG Interpolation Type = Integer 6" "  block 11: BoomerAMG Strong Threshold = Real 0.5" >> $V/U.sif.in;;
        *) echo "unknown run $t"; exit 1;;
    esac
    # Elmer times the Stokes solver in every time step (assembly + linear solves) and each linear solve, so the
    # summary can give the cost per step without Elmer's start-up (needs output level 4)
    printf '%s\n' "  Linear System Timing = Logical True" "  Solver Timing = Logical True" >> $V/$t.sif.in
    # RECOMPUTE=n: the ILU factors rebuilt only every n-th linear solve (Elmer's Linear System Precondition
    # Recompute), reused in between: the factorisation is ~6 s of a ~10 s land step
    [ -n "$RECOMPUTE" ] && echo "  Linear System Precondition Recompute = Integer $RECOMPUTE" >> $V/$t.sif.in
    echo "! ESS scaling $t ${SLURM_JOB_ID:-local}" >> $V/$t.sif.in
done

export ESS_KEEP_RUNS=1 ESS_NO_CACHE=1     # every run really runs, and its Elmer log stays (iteration counts)
# WARM=1: a cold GCR + ILU8 run (R0) first, then every whole-shelf run starts its Stokes solves from R0's final
# velocity and pressure (ess run --warm-start), like a later time step of a long run (the cut runs C, D, E: cold,
# their mesh differs)
WARMOPT=""
if [ "$WARM" = 1 ]; then
    mkGCR $V/R0.sif.in 8; printf '%s\n' "  Linear System Timing = Logical True" "  Solver Timing = Logical True" "! ESS scaling R0 ${SLURM_JOB_ID:-local}" >> $V/R0.sif.in
    echo "$(date +%T) start R0 (cold, the warm start for the others)"
    python3 -u -m ess run $GL_CONFIG --state $RSTART $opts --add-diag Pressure --out $WORK/scaling_${RANKS}_R0.npz \
        --stokes-block-file $PWD/$V/R0.sif.in > ${L}_R0.log 2>&1 || { echo "R0 failed: ${L}_R0.log"; exit 1; }
    WARMOPT="--warm-start $WORK/scaling_${RANKS}_R0.npz"
fi
# WARMUP="1e-4:1e-2:0.1*3:1*2" (time steps, years): a production-like continuation. First a ramp-up run R0 (GCR +
# ILU4, the rotated guess, these steps; it also saves the final velocity and pressure), then every run CONTINUES
# from R0's end: its geometry and temperature (--state) and its velocity and pressure as the Stokes initial guess
# (--warm-start, with the rotated guess), with STEPS (default 5) steps of DT (default 1) years. The summary's
# per-step Stokes times are then those of a long run's ordinary steps. WARMUP_STATE=FILE: reuse an R0 state
# (a WARMUP job's work/<config>/scaling_<ranks>_R0.npz) instead of running the ramp again.
if [ -n "$WARMUP" ] || [ -n "$WARMUP_STATE" ]; then
    R0S=${WARMUP_STATE:-${R0_OUT:-$WORK/scaling_${RANKS}_R0.npz}}     # R0_OUT: jobs/scaling_sweep.sh WARMUP_FROM
    if [ -z "$WARMUP_STATE" ]; then
        # WARMUP_ILU (default 4): the warm-up's ILU level. ILU4 on few large 3D partitions (e.g. 96 ranks for the
        # 50 km mesh) overflows Elmer's integers or the memory; the sweep uses 0 (ILU0 converges here)
        mkGCR $V/R0.sif.in ${WARMUP_ILU:-4}
        printf '%s\n' "  Linear System Timing = Logical True" "  Solver Timing = Logical True" "! ESS scaling R0 ${SLURM_JOB_ID:-local}" >> $V/R0.sif.in
        n0=$(python3 -c "import re; print(sum(int(i.partition('*')[2] or 1) for i in re.split(r'[,:;\s]+', '$WARMUP') if i))")
        # one chunk: the ramp once (CHUNKS / --save-every / --ybump-ramp are for the long run after it)
        # (and its own steps: no --until, which would set the steps to reach model time UNTIL)
        o0=$(echo "$opts" | sed "s/--steps [0-9]*/--steps $n0/; s/--chunks [0-9]*/--chunks 1/; s/--save-every [0-9]*//; s/--ybump-ramp [^ ]*//; s/--until [^ ]*//")
        echo "$(date +%T) start R0: the ramp-up $WARMUP yr ($n0 steps), GCR + ILU${WARMUP_ILU:-4} (log ${L}_R0.log)"
        ESS_DT_RAMP=$WARMUP python3 -u -m ess run $GL_CONFIG --state $RSTART $o0 --rotate-guess --add-diag Pressure \
            --out $R0S --stokes-block-file $PWD/$V/R0.sif.in > ${L}_R0.log 2>&1 || { echo "R0 failed: ${L}_R0.log"; exit 1; }
    fi
    [ -f "$R0S" ] || { echo "no warm-up state $R0S"; exit 1; }
    unset ESS_DT_RAMP
    opts=$(echo "$opts" | sed "s/--steps [0-9]*/--steps ${STEPS:-5}/; s/--dt [^ ]*//") 
    opts="$opts --dt ${DT:-1} --rotate-guess"
    RSTART=$R0S
    WARMOPT="--warm-start $R0S"
    echo "runs continue from $R0S: ${STEPS:-5} steps of ${DT:-1} yr, warm-started (velocity, pressure; rotated guess)"
fi
running=0
for t in $(echo $SET | fold -w1); do
    c="run $GL_CONFIG --state $RSTART $opts $WARMOPT"; o=$WORK/scaling_${RANKS}${TAG}_$t.npz
    case $t in C|D|E) c="run $CUTCFG --state $CW/start.npz $opts"; o=$CW/scaling_${RANKS}_$t.npz;; esac
    case $t in Y|Z|V|I|q|r) c="$c --output-level 6";; esac          # Hypre reports its iterations from level 6
    if [ $running -ge $SLOTS ]; then wait -n || true; running=$((running - 1)); fi
    echo "$(date +%T) start $t"
    python3 -u -m ess $c --out $o --stokes-block-file $PWD/$V/$t.sif.in > ${L}_$t.log 2>&1 &
    running=$((running + 1))
done
wait || true

echo
echo "===== $RANKS ranks, $(date +%T)$([ "$WARM" = 1 ] && echo ', WARM START from R0 (whole-shelf runs)')$([ -n "$WARMUP$WARMUP_STATE" ] && echo ", runs CONTINUE from the ramp-up R0 (${STEPS:-5} x ${DT:-1} yr)") ====="
for t in $([ "$WARM" = 1 ] || [ -n "$WARMUP" ] && echo R0) $(echo $SET | fold -w1); do
    case $t in R0) what="the warm-up run ($([ -n "$WARMUP" ] && echo "ramp $WARMUP, ILU4" || echo "GCR + ILU8, cold"))";; R) what="GCR + ILU8, whole shelf (reference)";; F) what="GCR + ILU0, whole shelf";;
               G) what="GCR + ILU0, whole shelf, no bandwidth optimisation (another elimination order)";;
               H) what="GCR + ILU0, whole shelf, row equilibration";;
               K) what="GCR + ILU0, diagonal x 1.1 before factorising (ILU Factor 0.1)";;
               L) what="GCR + ILU0, diagonal x 2 before factorising (ILU Factor 1.0)";;
               M) what="GCR + ILU0, ILU Factor 0.01";; N) what="GCR + ILU0, ILU Factor 0.001";;
               O) what="GCR + ILU1, ILU Factor 0.01";;
               k) what="block preconditioner, ILU inner solves (elmer/stokes_block.sif.in)";;
               n) what="block, velocity BiCGStab + NODAL BoomerAMG (patched Elmer)";;
               o) what="block, NODAL BoomerAMG as the velocity solver (patched Elmer: the crash fix)";;
               p) what="n with nodal 1, strong threshold 0.8";;
               q) what="Hypre FlexGMRES + RAS-ILU(2) (patched Elmer: fill level)";;
               r) what="Hypre FlexGMRES + GMRES-ILU(2) (patched Elmer: fill level)";;
               s) what="p with strong threshold 0.9";;
               t) what="p with l1-symmetric Gauss-Seidel (relax 8), 2 sweeps";;
               u) what="p with the velocity solves to 1e-4 (100 its)";;
               v) what="p with the velocity solves to 1e-6 (300 its): is the outer stall from the inexact inner solve?";;
               w) what="p with threshold 0.9 and velocity solves to 1e-4";;
               a) what="MLB block + BoomerAMG as the velocity block's solver, as is (crashed)";;
               b) what="a with scalar velocity blocks (1 2 3 4), no block preconditioner";;
               c) what="a without the block preconditioner (no pressure Schur solver)";;
               d) what="a with block 11 preconditioning explicitly None";;
               e) what="a with the pressure block (22) solved directly by MUMPS";;
               f) what="a with Block Matrix Reuse = True (as Elmer's passing BoomerAMG test)";;
               g) what="a without BoomerAMG Smooth Type (Schwarz smoothers)";;
               h) what="a with all BoomerAMG parameters at Hypre's defaults";;
               x) what="GCR + column coarse level + ILU0 (patched Elmer)";;
               y) what="x without the coarse pressure mode (velocity only)";;
               z) what="GCR + column coarse level + Diagonal";;
               l) what="GCR + column coarse level + ILU4";;
               i) what="GCR + column coarse level alone (no local preconditioner)";;
               j) what="l with pre-smoothing (ILU4, coarse, ILU4)";;
               m) what="x with ILU Factor 0.01";;
               A) what="GCR + Elmer's cluster multigrid (one cycle, SGS smoothing) on the whole system";;
               B) what="block, velocity block by Elmer's cluster multigrid";;
               Y) what="Hypre FlexGMRES + RAS-ILU(0) (overlapping partitions)";;
               Z) what="Hypre FlexGMRES + GMRES-ILU(0) (partitions coupled through a Schur complement)";;
               V) what="Hypre FlexGMRES + RAS-ILUT";; I) what="Hypre FlexGMRES + GMRES-ILUT";;
               1) what="GCR + ILU1";;
               P) what="GCR + ILU2";; Q) what="GCR + ILU3";; W) what="GCR + ILU4";; X) what="GCR + ILU6";;
               J) what="GCR + Jacobi (diagonal), whole shelf: progress where ILU0 makes none = ILU0 broken";;
               S) what="block, velocity block BiCGStab + ParaSails";; T) what="block, velocity block BiCGStab + FSAI";;
               U) what="block, velocity block BiCGStab + BoomerAMG on uncoupled components";;
               C) what="GCR + ILU8, mesh ends at $CUT km";; D) what="GCR + ILU0, shelf cut";;
               E) what="GCR + ILU1, shelf cut";; esac
    W=$WORK; case $t in C|D|E) W=$CW;; esac
    OUTN=scaling_${RANKS}${TAG}_$t.npz; case $t in C|D|E) OUTN=scaling_${RANKS}_$t.npz;; esac
    if grep -q "wrote $W/$OUTN" ${L}_$t.log; then
        echo "$t ($what): RAN   $(grep -o "Elmer [0-9]* s for .*" ${L}_$t.log | tail -1)"
        f=$(grep -l "ESS scaling $t ${SLURM_JOB_ID:-local}\$" $W/runs/*/run.sif 2>/dev/null | tail -1)
        if [ -n "$f" ]; then
            el=$(dirname $f)/elmer.log
            # outer iterations per Stokes solve (the counter restarts at every solve) and the final residual
            grep "gcr:" $el | awk '$2 < prev {n++; printf "      solve %d: %4d iterations, residual %s\n", n, prev, res}
                                  {prev=$2; res=$3} END {n++; printf "      solve %d: %4d iterations, residual %s\n", n, prev, res}'
            hc=$(grep -c "did not converge" $el || true); [ "$hc" -gt 0 ] && echo "      Hypre 'did not converge' messages: $hc"
            grep "SolveHypre: Required iterations" $el | head -4 | sed 's/^/      /'
            # Stokes cost per time step (Elmer's own timers, start-up excluded): the whole solver (assembly, nonlinear
            # iterations, linear solves) and the linear solves alone, wall-clock seconds
            # (the Stokes solver only: with TIMING=1 every solver prints such a line, "... for <equation>: cpu real (s)")
            st=$(grep "Solver time (CPU,REAL)" $el | grep -iv " for " ; grep -i "Solver time (CPU,REAL) for .*stokes" $el || true)
            st=$(echo "$st" | grep . | awk '{print $NF == "(s)" ? $(NF-1) : $NF}' | tr '\n' ' ')
            if [ -n "$TIMING" ]; then     # every solver: mean wall time per step (steps 2+), largest first
                echo "      time per step by solver (s, steps 2+):"
                grep "Solver time (CPU,REAL) for" $el | sed 's/.* for \(.*\): *[0-9.]* *\([0-9.]*\) (s)/\1|\2/' | \
                    awk -F'|' '{n[$1]++; if (n[$1] > 1) {s[$1] += $2; c[$1]++}} END {for (k in s) printf "        %8.2f  %s\n", s[k]/c[k], k}' | sort -rn | head -12
            fi
            ls=$(grep "Linear system time (CPU,REAL)" $el | awk '{print $(NF-1)}' | tr '\n' ' ')
            [ -n "$st" ] && echo "      Stokes solver per step (s): $st"
            [ -n "$ls" ] && echo "      linear solves (s):           $ls"
            [ -n "$st" ] && echo "$st" | awk '{if (NF > 1) {s = 0; for (i = 2; i <= NF; i++) s += $i; printf "      mean Stokes time of steps 2-%d (warm): %.1f s\n", NF, s/(NF-1)}}'
            grep "ColumnCoarse:" $el | grep -v "apply [0-9]" | head -3 | sed 's/^/      /'
        fi
        case $t in C|D|E) [ -f $WORK/scaling_${RANKS}_R.npz ] && \
            python3 periodic_test/run_gl_ess.py cutcheck $WORK/scaling_${RANKS}_R.npz $CW/scaling_${RANKS}_$t.npz $CUT $GL | tail -1;; esac
    else
        log=$(grep -o "see [^ ]*elmer.log" ${L}_$t.log | tail -1 | cut -c5-)
        echo "$t ($what): FAILED   $log"
        [ -n "$log" ] && grep -m3 -i "double free\|corruption\|error\|signal\|fatal" $log | sed 's/^/      /'
    fi
done
