!------------------------------------------------------------------------------
! ResidualMap: WHERE a linear solve left its error. An "After Linsolve" procedure (any solver):
!
!   After Linsolve = File "ResidualMap" "ResidualMap"
!   Residual Map Variable = String "Stokes Residual"     ! optional: a nodal field to fill (declare it as an
!                                                        ! exported variable of the solver, -dofs 1), for the VTU
!   Residual Map Rank Lines Above = Real 1e-4             ! optional: print the worst ranks when |r|/|b| is above
!                                                        ! this (default 10 x the solver's linear tolerance)
!
! After each linear solve: r = b - A x on the system as solved (x rotated back into the normal-tangential frame
! of the bed where the system is: SolveLinearSystem has already rotated the solution back), with Elmer's own
! parallel residual (LinearSystemResidual: the parallel matrix-vector product). Per node |r| over the momentum
! rows (DOFs-1 of a flow solver; the one row of a scalar solver), on the nodes a rank owns. Printed per solve
! (rank 0): the global |r|/|b| and the largest share of |r|^2 on one rank. When |r|/|b| is above the limit:
! every rank holding at least half the largest share prints its share, the centre of its nodes and the node
! with its largest |r| (x, y, z). The field (if given): |r| at every node of the rank (also its shared nodes).
!
! Built with: make -C elmer ResidualMap.so
!------------------------------------------------------------------------------
INTEGER FUNCTION ResidualMap( Model, Solver, A, b, x, n, DOFs, Norm )
  USE DefUtils
  USE ParallelUtils, ONLY : ParallelReduction
  IMPLICIT NONE
  TYPE(Model_t) :: Model
  TYPE(Solver_t), TARGET :: Solver
  TYPE(Matrix_t), POINTER :: A
  INTEGER :: n, DOFs
  REAL(KIND=dp) :: b(n), x(n), Norm

  TYPE(Mesh_t), POINTER :: Mesh
  TYPE(Variable_t), POINTER :: rVar
  INTEGER, POINTER :: Perm(:)
  REAL(KIND=dp), POINTER :: r(:)
  REAL(KIND=dp), ALLOCATABLE :: xc(:)
  INTEGER :: j, k, d, nm, nown, jmax
  REAL(KIND=dp) :: rn, rsq, bsq, rtot, btot, rel, share, smax, lim, tol, cx, cy, rmax
  CHARACTER(LEN=MAX_NAME_LEN) :: fld, vname
  LOGICAL :: Found, own, par
  INTEGER, SAVE :: ncall = 0

  ResidualMap = 0
  ncall = ncall + 1
  Mesh => Solver % Mesh
  Perm => Solver % Variable % Perm
  vname = Solver % Variable % Name
  par = ParEnv % PEs > 1
  IF ( .NOT. ASSOCIATED(Perm) ) RETURN

  ! the solution in the frame of the system (A, b): the normal-tangential rotation at the bed undone again
  ALLOCATE( xc(n), r(n) )
  xc = x
  CALL RotateNTSystemAll( xc, Perm, DOFs )
  CALL LinearSystemResidual( A, b, xc, r )

  nm = DOFs
  IF ( DOFs > 1 ) nm = DOFs - 1            ! a flow solver: the momentum rows (not the continuity row)

  fld = ListGetString( Solver % Values, 'Residual Map Variable', Found )
  rVar => NULL()
  IF ( Found ) rVar => VariableGet( Mesh % Variables, TRIM(fld) )

  rsq = 0.0_dp; bsq = 0.0_dp; cx = 0.0_dp; cy = 0.0_dp; nown = 0; rmax = -1.0_dp; jmax = 0
  DO j = 1, Mesh % NumberOfNodes
    k = Perm(j)
    IF ( k <= 0 ) CYCLE
    rn = 0.0_dp
    DO d = 1, nm
      rn = rn + r((k-1)*DOFs + d)**2
    END DO
    IF ( ASSOCIATED(rVar) ) THEN
      IF ( rVar % Perm(j) > 0 ) rVar % Values( rVar % Perm(j) ) = SQRT(rn)
    END IF
    own = .TRUE.
    IF ( par ) own = ( Mesh % ParallelInfo % NeighbourList(j) % Neighbours(1) == ParEnv % MyPE )
    IF ( .NOT. own ) CYCLE
    rsq = rsq + rn
    DO d = 1, nm
      bsq = bsq + b((k-1)*DOFs + d)**2
    END DO
    cx = cx + Mesh % Nodes % x(j); cy = cy + Mesh % Nodes % y(j); nown = nown + 1
    IF ( rn > rmax ) THEN
      rmax = rn; jmax = j
    END IF
  END DO

  rtot = ParallelReduction( rsq )
  btot = ParallelReduction( bsq )
  rel = SQRT( rtot / MAX(btot, TINY(1.0_dp)) )
  share = rsq / MAX(rtot, TINY(1.0_dp))
  smax = ParallelReduction( share, 2 )

  tol = ListGetConstReal( Solver % Values, 'Linear System Convergence Tolerance', Found )
  IF ( .NOT. Found ) tol = 1.0e-8_dp
  lim = ListGetConstReal( Solver % Values, 'Residual Map Rank Lines Above', Found )
  IF ( .NOT. Found ) lim = 10.0_dp * tol

  WRITE( Message, '(A,A,A,I0,A,ES10.3,A,F6.2,A,ES9.2,A)' ) 'ResidualMap: ', TRIM(vname), ' solve ', ncall, &
      ': |r|/|b| ', rel, ', largest rank share ', 100.0_dp * smax, ' % (rank lines above ', lim, ')'
  CALL Info( 'ResidualMap', Message, Level=3 )

  ! the worst ranks (their own lines, from each rank): always the worst one, the others above half its share when
  ! the solve is far from converged
  IF ( nown > 0 .AND. jmax > 0 ) THEN
    IF ( share >= smax * (1.0_dp - 1.0e-12_dp) .OR. ( rel > lim .AND. share >= 0.5_dp * smax ) ) THEN
      WRITE( *, '(A,A,A,I0,A,I0,A,F6.2,A,2F10.2,A,3F10.2,A,ES10.3)' ) 'ResidualMap: ', TRIM(vname), &
          ' solve ', ncall, ' rank ', ParEnv % MyPE, ' share ', 100.0_dp * share, ' %, centre (km) ', &
          cx / nown / 1.0e3_dp, cy / nown / 1.0e3_dp, ', largest |r| at (km, km, m) ', &
          Mesh % Nodes % x(jmax) / 1.0e3_dp, Mesh % Nodes % y(jmax) / 1.0e3_dp, Mesh % Nodes % z(jmax), &
          ' : ', SQRT(rmax)
    END IF
  END IF

  DEALLOCATE( xc, r )
END FUNCTION ResidualMap
