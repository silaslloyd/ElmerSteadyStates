#!/bin/bash
#SBATCH --output=./slurms/mpi_check_%j.out
#SBATCH --job-name=mpicheck
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=128
#SBATCH --exclusive
#SBATCH --time=00:10:00
# Which transport MPI uses between nodes, and how long a global sum (MPI_Allreduce) and one message take: the
# operations GCR waits on. Only reads and reports (verbose output, timings): it changes no MPI choice.
#   sbatch jobs/mpi_check.cmd          (2 nodes; output slurms/mpi_check_<job>.out)
# Expect on InfiniBand: one message ~1-3 us, an allreduce over 256 ranks ~10-50 us. Milliseconds: a slow path.
cd ${SLURM_SUBMIT_DIR:-.}
module load ${ELMER_MODULE:-elmerfem/2026-10-28} 2>/dev/null
echo "nodes: $SLURM_JOB_NODELIST; mpirun: $(command -v mpirun); mpicc: $(command -v mpicc)"
mkdir -p jobs/bin
mpicc -O2 -o jobs/bin/allreduce_test jobs/allreduce_test.c || { echo "mpicc failed"; exit 1; }

echo
echo "=== 1. which PML and which UCX transports (2 ranks, one per node; verbose) ==="
mpirun -np 2 --map-by node --bind-to core --mca pml_base_verbose 10 --mca pml_ucx_verbose 3 \
       -x UCX_LOG_LEVEL=info -x UCX_PROTO_INFO=y jobs/bin/allreduce_test 2>&1 \
    | grep -i "select\|pml\|transport\|rc_\|ud_\|dc_\|tcp\|rdmacm\|ib\b\|mlx\|roce\|ibp1s0\|rocep\|inter-node\|allreduce\|message" \
    | grep -v "^\s*$" | sort | uniq -c | sort -rn | head -60

echo
echo "=== 2. timings with the defaults (as the Elmer jobs run): 2 nodes x 128 ranks ==="
mpirun -np $SLURM_NTASKS --bind-to none jobs/bin/allreduce_test

echo
echo "=== 3. timings within one node only (128 ranks, shared memory) ==="
mpirun -np 128 --map-by ppr:128:node --bind-to none -H $(scontrol show hostnames $SLURM_JOB_NODELIST | head -1):128 jobs/bin/allreduce_test
