#!/bin/bash
#SBATCH --output=./slurms/gl_fill_chain_%j.out
#SBATCH --job-name=glfill
#SBATCH --ntasks=128
#SBATCH --time=3-00:00:00
#
# One job (jobs/gl_fill_chain.py; no job submits another): the +1 K (269.15 K) sweep's heads x = 275, 300, 325, 350, 375 km filled in by
# EXTRAPOLATED-start checks (extrapolate, heat solve, Newton), the first change of consistency bisected by the same kind of checks down to 2 km,
# then the 20 m head remesh of the consistent side and the Arnoldi on it. Expect ~1.5 h per check, ~1 h remesh, ~14 h Arnoldi.
#   sbatch jobs/gl_fill_chain.cmd
#   DRY=1 bash jobs/gl_fill_chain.cmd      # only print the stages
# SWEEP, HEADS, BISECT, FINE, M: see jobs/gl_fill_chain.py
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}" || exit 1
mkdir -p slurms
exec python3 -u jobs/gl_fill_chain.py
