/* allreduce_test.c: the time of one MPI_Allreduce of a single double (the global sums of GCR's orthogonalisation)
   and of a neighbour exchange, over all ranks of the job. Built and run by jobs/mpi_check.cmd.
   Prints from rank 0: ranks, nodes, the mean / min / max time per allreduce (microseconds). */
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
    int reps[3] = {100, 1000, 5000};
    for (int r = 0; r < 3; r++) {
        int n = reps[r];
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        for (int i = 0; i < n; i++) MPI_Allreduce(&x, &y, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        double t = (MPI_Wtime() - t0) / n * 1e6, tmin, tmax, tsum;
        MPI_Reduce(&t, &tmin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&t, &tsum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if (rank == 0)
            printf("allreduce of 1 double, %d ranks on %d nodes, %5d repeats: %10.1f us each (ranks: min %.1f, max %.1f)\n",
                   size, nnodes, n, tsum / size, tmin, tmax);
    }
    /* a ping-pong between rank 0 and the first rank on another node (8 bytes, the latency of one message) */
    int other = -1, me_node0 = 0;
    char name[MPI_MAX_PROCESSOR_NAME], name0[MPI_MAX_PROCESSOR_NAME];
    int len;
    MPI_Get_processor_name(name, &len);
    if (rank == 0) strcpy(name0, name);
    MPI_Bcast(name0, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);
    me_node0 = (strcmp(name, name0) == 0);
    int cand = me_node0 ? size : rank;
    MPI_Allreduce(&cand, &other, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (other < size) {
        int n = 10000;
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        if (rank == 0 || rank == other) {
            int peer = rank == 0 ? other : 0;
            for (int i = 0; i < n; i++) {
                if (rank == 0) { MPI_Send(&x, 1, MPI_DOUBLE, peer, 0, MPI_COMM_WORLD); MPI_Recv(&y, 1, MPI_DOUBLE, peer, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE); }
                else { MPI_Recv(&y, 1, MPI_DOUBLE, peer, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE); MPI_Send(&x, 1, MPI_DOUBLE, peer, 0, MPI_COMM_WORLD); }
            }
        }
        double t = (MPI_Wtime() - t0) / n / 2 * 1e6;
        if (rank == 0) printf("one 8-byte message between nodes (%s -> rank %d): %.2f us\n", name0, other, t);
    }
    MPI_Finalize();
    return 0;
}
