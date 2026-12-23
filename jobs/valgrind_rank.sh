#!/bin/bash
# mpirun ... jobs/valgrind_rank.sh ElmerSolver run.sif: rank VG_RANK runs under valgrind (memcheck), every other rank
# runs the program as it is. For a rank that corrupts the heap deterministically (jobs/scaling_tests.cmd
# VALGRIND_RANK=N): valgrind reports the first invalid write / free on it with the function stack (Elmer's libraries
# keep their symbols). Uninitialised-value checks off (MPI is full of them; they are not what is hunted here).
# The report: valgrind_rank<N>.log in the run directory.
r=${OMPI_COMM_WORLD_RANK:-${PMIX_RANK:-${PMI_RANK:--1}}}
if [ "$r" = "$VG_RANK" ]; then
  exec valgrind --tool=memcheck --undef-value-errors=no --error-limit=no --num-callers=40 \
       --log-file="$PWD/valgrind_rank${VG_RANK}.log" "$@"
fi
exec "$@"
