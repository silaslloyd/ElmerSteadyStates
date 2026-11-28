#!/bin/bash
#SBATCH --output=./slurms/gl_boundary_chain_%j.out
#SBATCH --job-name=glboundary
#SBATCH --ntasks=128
#SBATCH --time=3-00:00:00
#
# One job: sweep from a consistent point in STEP km steps; at the first inconsistent point stop the sweep and bisect that interval; then the
# 20 m head remesh of the consistent side of the boundary and the Arnoldi on it (jobs/gl_boundary_chain.py; no job submits another).
# Default: from the +1 K (269.15 K) x = 375 km check's converged state, 25 km steps.
#   sbatch jobs/gl_boundary_chain.cmd
#   DRY=1 bash jobs/gl_boundary_chain.cmd         # only print the stages
# START, CFG0, HEAD0, TAG, PREFIX, STEP (25), BISECT (2), FINE (20), M (20): see jobs/gl_boundary_chain.py
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}" || exit 1
mkdir -p slurms
exec python3 -u jobs/gl_boundary_chain.py
