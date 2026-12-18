#!/bin/bash
#SBATCH --output=./slurms/pgless_%j.out
#SBATCH --job-name="pgless"
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --time=12:00:00
#
# One step of the periodic grounding-line test on the ElmerStreams setup (periodic_test/README_gl_ess.md):
#   sbatch --ntasks=1 --time=00:20:00 periodic_test/run_gl_ess.cmd build   (the Elmer libraries only)
#   sbatch periodic_test/run_gl_ess.cmd prep [--from STATE]
#   sbatch periodic_test/run_gl_ess.cmd run fix|elmerstreams|none [--chunks N]   (prints its table at the end)
#   sbatch --ntasks=1 --time=00:30:00 periodic_test/run_gl_ess.cmd analyse [MODE ...]
# Normally submitted by periodic_test/run_gl_ess.sh.
set -e
ARGS=("$@")
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p slurms
module load ${ELMER_MODULE:-elmerfem/2026-07-13}   # ELMER_MODULE=elmerfem sbatch ...: another build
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
echo "Elmer: ${ELMER_MODULE:-elmerfem/2026-07-13} -> $(command -v ElmerSolver)"
build_libs() {
    local cur; cur=$(command -v ElmerSolver)
    # any solver source newer than its library (one .F90 per .so; ResidualMap.F90 goes into GLDistance.so): the
    # list below missed SheetSolverhwCS, ColdTempMask, SheetSolverhw (job 32797 ran the 11 Dec SheetSolverhwCS.so)
    local stale; stale=$(for f in elmer/*.F90; do s_=${f%.F90}.so; if [ -f "$s_" ] && [ "$f" -nt "$s_" ]; then echo "$f"; fi; done; \
                         if [ elmer/ResidualMap.F90 -nt elmer/GLDistance.so ]; then echo elmer/ResidualMap.F90; fi; true)
    if [ -n "$stale" ]; then echo "rebuilding: sources newer than their libraries: $(echo $stale)"; fi
    if [ -n "$stale" ] || [ ! -f elmer/SteadyStateIO.so ] || [ ! -f elmer/Buoyancy.so ] || [ elmer/SteadyStateIO.F90 -nt elmer/SteadyStateIO.so ] \
       || [ ! -f elmer/RotateGuess.so ] || [ elmer/RotateGuess.F90 -nt elmer/RotateGuess.so ] \
       || [ ! -f elmer/GLDistance.so ] || [ elmer/GLDistance.F90 -nt elmer/GLDistance.so ] \
       || [ ! -f elmer/PeriodicGL.so ] || [ -n "$(find elmer -maxdepth 1 -name '*Periodic*.F90' -newer elmer/PeriodicGL.so)" ] \
       || [ ! -f elmer/ColdTempMask.so ] || [ ! -f elmer/SheetSolverhw.so ] \
       || [ ! -f elmer/NoWaterSheet.so ] || [ elmer/NoWaterSheet.F90 -nt elmer/NoWaterSheet.so ] \
       || [ ! -f elmer/ESSFreeSurface.so ] || [ elmer/ESSFreeSurface.F90 -nt elmer/ESSFreeSurface.so ] \
       || [ ! -f elmer/StepCheck.so ] || [ elmer/StepCheck.F90 -nt elmer/StepCheck.so ] \
       || [ ! -f elmer/RemeshTrigger.so ] || [ elmer/RemeshTrigger.F90 -nt elmer/RemeshTrigger.so ] \
       || [ ! -f elmer/ESSIncompressibleNS.so ] || [ elmer/ESSIncompressibleNS.F90 -nt elmer/ESSIncompressibleNS.so ] \
       || [ "$(cat elmer/.built_with 2>/dev/null)" != "$cur" ]; then
        make -C elmer clean && make -C elmer && make -C elmer PeriodicGL.so ESSFreeSurface.so StepCheck.so RemeshTrigger.so ESSIncompressibleNS.so thermal && echo "$cur" > elmer/.built_with
    fi
}
# run_gl_ess.sh builds once in its own job ("build") before the others: jobs on several nodes building at the
# same time remove each other's module files (flock does not hold across nodes on /SCRATCH)
( flock 9; build_libs ) 9> elmer/.build.lock
[ "${ARGS[0]}" = build ] && exit 0
python3 -u periodic_test/run_gl_ess.py "${ARGS[@]}"
