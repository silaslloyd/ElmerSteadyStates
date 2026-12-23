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
  USE FSSSAShared, ONLY : essDumpNow, essDumpAny, essDumpTag, essFacAge, essFacNow, essFacForced, essRebuildMe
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
  ! the same residual as the solver's convergence test sees it: Elmer solves the diagonally scaled system (Linear
  ! System Scaling, default on: rows and columns by 1/sqrt|a_ii|), so a row with a large diagonal counts for less;
  ! and a check of the parallel residual against this rank's own rows (unshared nodes only: a shared node's row is
  ! split between ranks)
  INTEGER :: rmL, rmKK, rmNsh
  REAL(KIND=dp) :: rsS, bsS, rnS, rtotS, btotS, relS, shareS, smaxS, rmMis, rmAbs, rmDk, rmAxv, rmRl
  REAL(KIND=dp) :: lgSum, lgMin, lgMax, lgN, lgJ, rmMisG
  ! "Residual Map Dump Solve = Integer K" (jobs HEAT_DUMP=K[:R1:R2..]): at that solver's K-th solve the rank holding the largest
  ! share of |r|^2, and the ranks of "Residual Map Dump Ranks" (String "500 34"), write their local system (CRS
  ! matrix, b, x, each row's node position, shared flags) to <Residual Map Dump Name>_rank<R>_<K>.bin in the run
  ! directory, the layout of FSSSALinsolve's dumps (plots/rank_matrix.py)
  INTEGER :: rmDumpK, dpI0, dpI1, dpR
  INTEGER, SAVE :: rmDumpCall = 0           ! this solver's own calls (ncall counts every solver's: Stokes and heat)
  LOGICAL :: rmDo, gotDp
  REAL(KIND=dp) :: wrThr
  CHARACTER(:), ALLOCATABLE :: dpStr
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
  rsS = 0.0_dp; bsS = 0.0_dp; rmMis = 0.0_dp; rmAbs = 0.0_dp
  lgSum = 0.0_dp; lgN = 0.0_dp; lgMin = HUGE(1.0_dp); lgMax = -HUGE(1.0_dp)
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
    rmNsh = 1
    IF ( par ) rmNsh = SIZE( Mesh % ParallelInfo % NeighbourList(j) % Neighbours )
    rnS = 0.0_dp
    DO d = 1, nm
      rmKK = (k-1)*DOFs + d
      rmDk = ABS( A % Values( A % Diag(rmKK) ) )
      IF ( rmDk > 0.0_dp ) THEN
        rnS = rnS + r(rmKK)**2 / rmDk
        bsS = bsS + b(rmKK)**2 / rmDk
        lgSum = lgSum + LOG10(rmDk); lgN = lgN + 1.0_dp
        lgMin = MIN( lgMin, LOG10(rmDk) ); lgMax = MAX( lgMax, LOG10(rmDk) )
      END IF
      IF ( rmNsh == 1 ) THEN                 ! this rank's own row: b - A x by hand against the parallel residual
        rmAxv = 0.0_dp
        DO rmL = A % Rows(rmKK), A % Rows(rmKK+1) - 1
          rmAxv = rmAxv + A % Values(rmL) * xc( A % Cols(rmL) )
        END DO
        rmRl = b(rmKK) - rmAxv
        rmMis = MAX( rmMis, ABS( rmRl - r(rmKK) ) )
        rmAbs = MAX( rmAbs, ABS( r(rmKK) ) )
      END IF
    END DO
    rsS = rsS + rnS
    cx = cx + Mesh % Nodes % x(j); cy = cy + Mesh % Nodes % y(j); nown = nown + 1
    IF ( rn > rmax ) THEN
      rmax = rn; jmax = j
    END IF
  END DO

  rtotS = ParallelReduction( rsS )
  btotS = ParallelReduction( bsS )
  relS = SQRT( rtotS / MAX(btotS, TINY(1.0_dp)) )
  shareS = rsS / MAX(rtotS, TINY(1.0_dp))
  smaxS = ParallelReduction( shareS, 2 )
  rmMisG = ParallelReduction( rmMis, 2 )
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
  WRITE( Message, '(A,A,A,I0,A,ES10.3,A,F6.2,A,ES10.3)' ) 'ResidualMap: ', TRIM(vname), ' solve ', ncall, &
      ': scaled (as the solver sees it) |r|/|b| ', relS, ', largest rank share ', 100.0_dp * smaxS, &
      ' %; largest |own row b - Ax - parallel r| ', rmMisG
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
      lgJ = 0.0_dp
      k = Perm(jmax)
      DO d = 1, nm
        rmDk = ABS( A % Values( A % Diag( (k-1)*DOFs + d ) ) )
        IF ( rmDk > 0.0_dp ) lgJ = MAX( lgJ, LOG10(rmDk) )
      END DO
      WRITE( *, '(A,A,A,I0,A,I0,A,F6.2,A,F6.2,A,3F7.2,A,2ES10.3)' ) 'ResidualMap: ', TRIM(vname), ' solve ', ncall, &
          ' rank ', ParEnv % MyPE, ' scaled share ', 100.0_dp * shareS, ' %; log10 |diag| at its largest |r| ', lgJ, &
          ', of the rank (mean min max) ', lgSum / MAX(lgN, 1.0_dp), lgMin, lgMax, &
          '; own rows |b - Ax - r| max, |r| max ', rmMis, rmAbs
    END IF
  END IF

  ! the rank with the largest share of the SCALED residual (what the solver converges on) and the age of its ILU
  ! factors (FSSSALinsolve; flow solvers only): is the rank that holds the solve back working with old factors?
  IF ( DOFs > 1 .AND. nown > 0 .AND. smaxS > 0.0_dp .AND. shareS >= smaxS * (1.0_dp - 1.0e-12_dp) ) THEN
    WRITE( *, '(A,A,A,I0,A,I0,A,F6.2,A,2F10.2,A,I0,A,L1,A,L1)' ) 'ResidualMap: ', TRIM(vname), ' solve ', ncall, &
        ' rank ', ParEnv % MyPE, ' holds the largest scaled share ', 100.0_dp * shareS, ' %, centre (km) ', &
        cx / nown / 1.0e3_dp, cy / nown / 1.0e3_dp, '; its ILU factors: age ', essFacAge, &
        ' solves, computed for this solve ', essFacNow, ', forced rebuild ', essFacForced
    wrThr = ListGetConstReal( Solver % Values, 'FS SSA Rebuild Worst Share', Found )
    IF ( .NOT. Found ) wrThr = 0.0_dp          ! off unless set (ESS_FS_SSA_REBUILD_WORST=0.25)
    IF ( wrThr > 0.0_dp .AND. shareS > wrThr .AND. .NOT. essFacNow ) essRebuildMe = .TRUE.
  END IF

  rmDumpK = ListGetInteger( Solver % Values, 'Residual Map Dump Solve', Found )
  IF ( Found ) rmDumpCall = rmDumpCall + 1
  IF ( Found .AND. rmDumpCall == rmDumpK ) THEN
    rmDo = ( nown > 0 .AND. share >= smax * (1.0_dp - 1.0e-12_dp) )
    dpStr = ListGetString( Solver % Values, 'Residual Map Dump Ranks', gotDp )
    IF ( gotDp ) THEN
      dpI0 = 1
      DO WHILE ( dpI0 <= LEN_TRIM( dpStr ) )
        IF ( dpStr(dpI0:dpI0) == ' ' ) THEN
          dpI0 = dpI0 + 1
          CYCLE
        END IF
        dpI1 = INDEX( dpStr(dpI0:), ' ' )
        IF ( dpI1 == 0 ) THEN
          dpI1 = LEN_TRIM( dpStr )
        ELSE
          dpI1 = dpI0 + dpI1 - 2
        END IF
        IF ( dpStr(dpI0:dpI1) == 'all' ) THEN      ! every rank (the whole system, put together offline by
          rmDo = .TRUE.                            ! plots/global_system.py from the global node numbers)
        ELSE
          READ( dpStr(dpI0:dpI1), * ) dpR
          IF ( dpR == ParEnv % MyPE ) rmDo = .TRUE.
        END IF
        dpI0 = dpI1 + 1
      END DO
    END IF
    IF ( rmDo ) CALL rmDump()
  END IF
  ! the Stokes solve right after a switch of the full-Stokes region (FSSSALinsolve sets the flags): the ranks near
  ! the switched elements and the largest-share rank write it, as switch<K>_rank<R>_<call>.bin
  IF ( essDumpAny ) THEN
    rmDo = essDumpNow .OR. ( nown > 0 .AND. share >= smax * (1.0_dp - 1.0e-12_dp) )
    IF ( rmDo ) CALL rmDump( essDumpTag )
    essDumpAny = .FALSE.; essDumpNow = .FALSE.
  END IF

  DEALLOCATE( xc, r )

CONTAINS

  SUBROUTINE rmDump( tag )
    INTEGER, OPTIONAL :: tag
    REAL(KIND=dp), ALLOCATABLE :: dX(:), dY(:), dZ(:)
    INTEGER, ALLOCATABLE :: dSl(:), dSh(:), dG(:), dOw(:)
    INTEGER :: dU, dJ, dD, dRow
    CHARACTER(LEN=MAX_NAME_LEN) :: dName, dBase
    LOGICAL :: gotName
    ALLOCATE( dX(n), dY(n), dZ(n), dSl(n), dSh(n), dG(n), dOw(n) )
    dX = 0.0_dp; dY = 0.0_dp; dZ = 0.0_dp; dSl = 0; dSh = 0; dG = 0; dOw = ParEnv % MyPE
    DO dJ = 1, MIN( SIZE( Perm ), Mesh % NumberOfNodes )
      IF ( Perm(dJ) <= 0 ) CYCLE
      DO dD = 1, DOFs
        dRow = DOFs * (Perm(dJ) - 1) + dD
        IF ( dRow > n ) CYCLE
        dX(dRow) = Mesh % Nodes % x(dJ); dY(dRow) = Mesh % Nodes % y(dJ); dZ(dRow) = Mesh % Nodes % z(dJ)
        IF ( par ) THEN
          IF ( SIZE( Mesh % ParallelInfo % NeighbourList(dJ) % Neighbours ) > 1 ) dSh(dRow) = 1
          dG(dRow) = DOFs * ( Mesh % ParallelInfo % GlobalDOFs(dJ) - 1 ) + dD     ! the global row number
          dOw(dRow) = Mesh % ParallelInfo % NeighbourList(dJ) % Neighbours(1)    ! the row's owner rank
        ELSE
          dG(dRow) = dRow
        END IF
      END DO
    END DO
    dBase = ListGetString( Solver % Values, 'Residual Map Dump Name', gotName )
    IF ( .NOT. gotName ) dBase = 'system'
    IF ( PRESENT( tag ) ) WRITE( dBase, '(A,I0)' ) 'switch', tag
    WRITE( dName, '(A,A,I0,A,I0,A)' ) TRIM(dBase), '_rank', ParEnv % MyPE, '_', rmDumpCall, '.bin'
    OPEN( NEWUNIT=dU, FILE=TRIM(dName), ACCESS='STREAM', FORM='UNFORMATTED', STATUS='REPLACE' )
    WRITE( dU ) n, A % Rows(n+1) - 1, DOFs, ncall
    WRITE( dU ) A % Rows(1:n+1), A % Cols(1:A % Rows(n+1)-1), A % Values(1:A % Rows(n+1)-1)
    WRITE( dU ) b(1:n), xc(1:n), dX, dY, dZ, dSl, dSh
    WRITE( dU ) dG, dOw                                        ! global row numbers, owner ranks (newer dumps)
    CLOSE( dU )
    WRITE( *, '(A,I0,A,F6.2,A,A)' ) 'ResidualMap: rank ', ParEnv % MyPE, ' (share ', 100.0_dp * share, &
        ' %) wrote its system to ', TRIM(dName)
    DEALLOCATE( dX, dY, dZ, dSl, dSh, dG, dOw )
  END SUBROUTINE rmDump

END FUNCTION ResidualMap
