Patches applied by jobs/build_elmer.cmd to Elmer's source (revision dd6aef5e2, elmerfem/2026-10-28) before building.

01-hypre-options.patch (fem/src/SolveHypre.c, fem/src/SParIterSolver.F90): Elmer's interface to Hypre
  1. BoomerAMG as a SOLVER is set up with the system matrix it solves with. With a separate preconditioning
     matrix (block preconditioning of a multi-component block, e.g. the Stokes velocity) it was set up with that
     matrix and then solved with the other, and crashed ("double free or corruption").
  2. BoomerAMG options for systems of PDEs and for the coarse levels, as new keywords (0 = Hypre's default):
       BoomerAMG Nodal = Integer n          HYPRE_BoomerAMGSetNodal (nodal coarsening: all components of a node
                                            together; 1 Frobenius, 4 row sum, 6 ... see the Hypre manual)
       BoomerAMG Nodal Diag = Integer n     HYPRE_BoomerAMGSetNodalDiag
       BoomerAMG Agg Num Levels = Integer n HYPRE_BoomerAMGSetAggNumLevels (aggressive coarsening, less memory)
       BoomerAMG P Max Elmts = Integer n    HYPRE_BoomerAMGSetPMaxElmts (interpolation entries per row)
       BoomerAMG Trunc Factor = Real r      HYPRE_BoomerAMGSetTruncFactor
  3. Hypre ILU: the options Elmer already reads are passed on (they were in an #if 0 block), plus the fill level:
       ILU Fill Level = Integer k (ILU(k) types), ILU Reordering, ILU Max Nonzeros Per Row, ILU Schur Max
       Iterations, ILU Drop Threshold (ILUT types)
Without the new keywords Elmer behaves as unpatched.

02-column-coarse.patch (fem/src/SParIterSolver.F90, fem/src/IterSolve.F90): a two-level preconditioner for
extruded meshes, for Elmer's own parallel Krylov solvers (GCR, BiCGStab, ... with Linear System Solver = Iterative)
  Partition-local ILU (block Jacobi) cannot see modes that span many partitions; on sliding or floating ice the
  vertically uniform (plug-flow) modes are nearly free and stall ILU0 on compact partitions. The patch adds a coarse
  level of those modes: per mesh column (the nodes above one node of the 2D footprint) u, v and w, each uniform and
  linear in the relative height (Order 1, the default; Order 0: uniform u, v only, which made the full residual 8x
  larger at each coarse step: w and incompressibility were left out), and a uniform pressure. Its Galerkin operator C = P^T A P (about the SSA operator of the current
  linearisation) is gathered to rank 0 and factorised by MUMPS once per linear solve; every application is
      x1 = P C^-1 P^T r,   z = x1 + M^-1 (r - A x1)      (M: the Linear System Preconditioning, ILUn/ILUT/diagonal/none)
  Columns from the node numbering of Elmer's internal extrusion (checked on every node; a Fatal error otherwise);
  in the normal-tangential frame the modes are rotated per node; Dirichlet dofs carry no coarse component.
       Linear System Column Coarse = Logical True
       Linear System Column Coarse Pressure = Logical     (default True; False: velocity modes only)
       Linear System Column Coarse Levels = Integer       (node layers; default the Simulation's Extruded Mesh Levels)
       Linear System Column Coarse Ranks = Integer        (ranks of the MUMPS coarse solve; default 1)
       Linear System Column Coarse Order = Integer        (degree in height of the velocity modes; default 1)
       Linear System Column Coarse Pre Smoothing = Logical (ILU before and after the coarse step; default False)
       Linear System Column Coarse Recompute = Integer    (rebuild C and its factors every n-th solve; default 1)
       Linear System Column Coarse Below Variable / Below Value, Above Variable / Above Value, Grow: coarse modes
         only in the columns where a variable is below / above a value (e.g. GroundedMask < 0.5: floating and
         grounding line; ColdTempMask > 0: temperate bed), plus Grow rings of neighbours; compact numbering
  The log reports per solve the coarse size, setup time and the time in the coarse corrections ("ColumnCoarse:").
  Hook: IterSolve's public IterSolverPrecWrap (an address) replaces the preconditioner IterSolver has just set up,
  once. Without the keyword Elmer behaves as unpatched.
  Every dof takes the coarse weights of its owning partition (sharing partitions may differ in Dirichlet flags or
  rotation), so C is exactly P^T A P. Diagnostics for the first 3 applications per solve ("Linear System Column
  Coarse Diagnostics" = n): |P^T (r - A x1)| / |P^T r| (Galerkin consistency, ~1e-12), |r - A x1|/|r|, and the
  sizes of the coarse and local corrections.

04-reverse-order.patch (fem/src/ElementUtils.F90, CreateMatrix): a new solver keyword
       Optimize Bandwidth Reverse = Logical True
  reverses the node order Elmer chose (its reverse Cuthill-McKee order, or the original one if that was rejected), for
  that solver's matrix. Needs Optimize Bandwidth (the default). Partition-local ILU(k) depends on the elimination
  order: on the seam partitions of the periodic gl549 strip (rank 990 of job 32837, dumped with DUMP_RANKS and tested
  with plots/rank_matrix.py) ILU2 broke down in Elmer's order (pivot growth 1e16, 944 sign flips; GMRES no progress)
  and converged in the reversed one (no sign flips, 29 iterations; ILU3 in Elmer's order: 221). jobs: REVERSE_ORDER=1.
Without the keyword Elmer behaves as unpatched.

05-ilu-order-select.patch (fem/src/Types.F90, fem/src/CRSMatrix.F90, fem/src/IterSolve.F90): a new solver keyword
       Linear System ILU Order Select = Logical True
  for ILUn preconditioning (Elmer's own Krylov solvers, also partition-local in parallel): ILU(n) is computed in the
  matrix's order; if its pivots show a breakdown (a pivot of the other sign than its diagonal, or |u_ii| > 1e3 |a_ii|)
  it is computed again in other orders (the factors of P A P^T): reversed, and for a solver of several unknowns per node
  (Stokes, pressure the last one) velocity first with the pressure rows last, in the matrix's order and reversed. It stops
  at the first order with clean pivots; otherwise the one with the fewest sign flips, then the smallest growth, is kept.
  Matrix_t gets a last component ILUPerm (P when those factors are kept); CRS_LUSolve applies it. Every rank that tried
  more than one order prints a line of its own (WRITE to stdout, not rank 0's Info only): each order's flips and growth
  and the one kept. Why: with patch 04's reversed order for all ranks ILU2 broke down on other partitions (962-976 of
  job 32840) than in Elmer's (990, 34 of 32833); in job 32854 rank 684 broke down in both. Offline (ranks 990 and 34 of
  32837) the pressure-last orders gave 0 sign flips. Checked against Elmer's own CRS_IncompleteLU on P A P^T (ILU0-2,
  all four orders, bit-identical preconditioner) with bounds checking.
  Each process remembers the order it kept last; when that was not the matrix order, it is tried first at the next
  factorisation and kept if its pivots are clean (one factorisation instead of two to four); otherwise the full search
  from the matrix order. Why: in 32857 rank 339 broke down in Elmer's order at every rebuild (its grounding line moving
  every solve) and factorised twice each time; every rank waited (Stokes 8 -> 14-35 s per solve at equal iterations).
  Note: ESS's FSSSALinsolve diagnostics compare pivots with the matrix's own diagonal: on a rank that keeps the reversed
  factors those pivot statistics are not meaningful (the CRS_IncompleteLUSelect line is).
Without the keyword Elmer behaves as unpatched.

06-elmergrid-work-weights.patch (elmergrid/src/egnative.c, egparallel.c, egtypes.h; on top of 03): ElmerGrid
       -metisperwork   (with -metisper)
  each element of the periodic dual graph weighted by its share of the matrix entries: a raw node's row carries the
  merged (both-side) stencil of its periodic pair, c = the distinct merged neighbours, shared out over the node's
  elements (weight = 10 x the sum over its nodes, integer; -metisperseam F: the seam part, merged minus own
  neighbours, times F, fitted by jobs/partition_test.sh). Partitions on the seam then get fewer elements. Why: with
  unweighted -metisper the seam ranks of job 32856 (1024 ranks) had ~2x the entries per row and ~1.5x the rows of the
  others, ~3x the work of every Krylov iteration (MatrixStats: rank 554 3.13M entries, mean 1.06M), and all ranks wait
  for them. ESS: PARTITION_WORK=1 (ESS_PARTITION_WORK, ess/case.py). Check a mesh's balance before a run:
  jobs/partition_test.sh (plots/partition_balance.py), on the login node.
Without the flag ElmerGrid behaves as with 03 alone.
