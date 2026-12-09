#!/bin/bash
#SBATCH --job-name=allreduce
#SBATCH --output=allreduce_%j.out
#SBATCH --ntasks-per-node=128
#SBATCH --exclusive
#SBATCH --time=00:15:00
#
# MPI_Allreduce / point-to-point timing test, no Elmer needed (self-contained: the C program is below).
# Our Elmer runs on tethys-3g became 7-8x slower per solver iteration after the 9 Dec 2026 updates; the time goes
# into MPI_Allreduce of single doubles across nodes (point-to-point latency and single-node allreduce look normal).
#
#   sbatch -N 2 -w <node1>,<node2> mpi_allreduce_repro.sh      (the case that shows the slowdown)
#   sbatch -N 1 -w <node>          mpi_allreduce_repro.sh      (single node: for comparison)
#
# Run it on nodes with the old kernel and on nodes with the new one; compare the "us each" columns.
# Output: allreduce_<jobid>.out in the submit directory. Runs in about 1-3 minutes.
#
# Measured 9 Dec 2026 (new kernel, tethys-3g-09/10, Open MPI 4.1.4 + UCX 1.17, pml ucx, rc_mlx5/dc_mlx5 on ibp1s0):
#   8-byte message between nodes                2 us      (normal)
#   allreduce, 128 ranks on 1 node             28 us      (after warm-up)
#   allreduce, 256 ranks on 2 nodes           416 us      (after 6000 calls; first 100 calls 18 ms each)
# and (job 32737): only FULL nodes are slow, on one node too: 128 ranks on 1 node 21.6 ms per call for the first
# 100, 5.7 ms for the next 1000, then ~100 us; 64 ranks per node on 2 nodes 27-36 us with no slow start.
set -u
W=${SLURM_SUBMIT_DIR:-$PWD}/allreduce_build_${SLURM_JOB_ID:-local}
mkdir -p $W
cat > $W/allreduce_test.c <<'EOF'
#include <mpi.h>
#include <stdio.h>
#include <string.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int nrank, leader, nnodes;
    MPI_Comm_rank(node, &nrank);
    leader = (nrank == 0);
    MPI_Allreduce(&leader, &nnodes, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    double x = rank, y;
    int reps[4] = {100, 1000, 5000, 20000};
    for (int r = 0; r < 4; r++) {
        int n = reps[r];
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        for (int i = 0; i < n; i++) MPI_Allreduce(&x, &y, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        double t = (MPI_Wtime() - t0) / n * 1e6, tmin, tmax, tsum;
        MPI_Reduce(&t, &tmin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&t, &tsum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if (rank == 0)
            printf("  allreduce 1 double, %4d ranks on %d node(s), next %5d calls: %10.1f us each (min %.1f, max %.1f)\n",
                   size, nnodes, n, tsum / size, tmin, tmax);
    }
    /* one 8-byte message, rank 0 <-> the first rank on another node (if any) */
    char name[MPI_MAX_PROCESSOR_NAME], name0[MPI_MAX_PROCESSOR_NAME];
    int len, other;
    MPI_Get_processor_name(name, &len);
    if (rank == 0) strcpy(name0, name);
    MPI_Bcast(name0, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);
    int cand = strcmp(name, name0) == 0 ? size : rank;
    MPI_Allreduce(&cand, &other, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (other < size) {
        int n = 10000;
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        if (rank == 0 || rank == other) {
            int peer = rank == 0 ? other : 0;
            for (int i = 0; i < n; i++) {
                if (rank == 0) { MPI_Send(&x, 1, MPI_DOUBLE, peer, 0, MPI_COMM_WORLD);
                                 MPI_Recv(&y, 1, MPI_DOUBLE, peer, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE); }
                else { MPI_Recv(&y, 1, MPI_DOUBLE, peer, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                       MPI_Send(&x, 1, MPI_DOUBLE, peer, 0, MPI_COMM_WORLD); }
            }
        }
        double t = (MPI_Wtime() - t0) / n / 2 * 1e6;
        if (rank == 0) printf("  one 8-byte message between nodes: %.2f us\n", t);
    }
    MPI_Finalize();
    return 0;
}
EOF

echo "=== system ==="
echo "job ${SLURM_JOB_ID:-local}, nodes ${SLURM_JOB_NODELIST:-?} (${SLURM_NNODES:-1}), $(date)"
srun -N ${SLURM_NNODES:-1} -n ${SLURM_NNODES:-1} --ntasks-per-node=1 bash -c 'echo "  $(hostname): kernel $(uname -r), debian $(cat /etc/debian_version)"' 2>/dev/null | sort
echo "  mpirun: $(command -v mpirun), $(mpirun --version 2>&1 | head -1)"
echo "  UCX: $(ucx_info -v 2>/dev/null | head -1 | sed 's/# //')"
mpicc -O2 -o $W/allreduce_test $W/allreduce_test.c || { echo "mpicc failed"; exit 1; }
N=${SLURM_NNODES:-1}

run() {   # run <ranks per node> <nodes> [binding]: the test (binding default none, as our Elmer jobs run)
    echo "--- $1 rank(s) per node on $2 node(s), --bind-to ${3:-none} ---"
    mpirun -np $(( $1 * $2 )) --map-by ppr:$1:node --bind-to ${3:-none} $W/allreduce_test 2>&1 | grep -v "^$"
}

echo
echo "=== single node ==="
run 2 1
run 64 1
run 120 1
run 128 1
run 128 1 core
if [ "$N" -ge 2 ]; then
    echo
    echo "=== $N nodes ==="
    run 1 $N
    run 16 $N
    run 64 $N
    run 120 $N
    run 128 $N
    run 128 $N core
fi

echo
echo "=== transport chosen between nodes (UCX), first rank pair ==="
if [ "$N" -ge 2 ]; then
    mpirun -np 2 --map-by ppr:1:node -x UCX_LOG_LEVEL=info $W/allreduce_test 2>&1 | grep -o "inter-node cfg#[0-9]* [^ ]*" | sort -u
else
    echo "  (one node: no inter-node transport)"
fi
rm -rf $W
