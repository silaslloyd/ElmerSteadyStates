!------------------------------------------------------------------------------
! Shared between FSSSAShelf (fills it) and FSSSAAfterLinsolve (applies it): the passive columns' plug flow, as
! (index in the Flow Solution vector, value) pairs.
!------------------------------------------------------------------------------
MODULE FSSSAShared
  USE Types, ONLY : dp
  IMPLICIT NONE
  INTEGER, ALLOCATABLE :: plugIdx(:)
  REAL(KIND=dp), ALLOCATABLE :: plugVal(:)
  INTEGER :: nplug = 0
  ! FSSSALinsolve -> ResidualMap: at the solve right after a switch of the full-Stokes region (the first few of each
  ! run) the ranks with nodes within 5 km of the switched elements (essDumpNow), and the rank with the largest share
  ! of the residual, write that solve's Stokes system with global row numbers (plots/global_system.py --ranks),
  ! named switch<essDumpTag>; essDumpAny: on every rank, that this solve is one
  LOGICAL :: essDumpNow = .FALSE., essDumpAny = .FALSE.
  INTEGER :: essDumpTag = 0
  ! FSSSALinsolve -> ResidualMap: this rank's Stokes ILU factors at this solve: how many solves since they were last
  ! computed (0: computed for this solve), and whether that was a forced rebuild (active set / grounded mask /
  ! pivot ratio) rather than the scheduled recompute; ResidualMap prints them for the rank holding the largest share
  ! of the scaled residual (job 32864: after a harmful switch one seam rank holds 30-60 % of it)
  INTEGER :: essFacAge = -1
  LOGICAL :: essFacNow = .FALSE., essFacForced = .FALSE.
  ! ResidualMap -> FSSSALinsolve: this rank held more than "FS SSA Rebuild Worst Share" (default 0: off; e.g. 0.25) of the
  ! scaled Stokes residual with factors not computed for that solve: rebuild them at the next solve (at most once
  ! every 10 solves per rank). The test and the cure in one: the log shows the iterations before and after.
  LOGICAL :: essRebuildMe = .FALSE.
END MODULE FSSSAShared


!------------------------------------------------------------------------------
! GLDistance: the horizontal distance of every node to the grounding line, for ESS's moving FS-SSA region
! ([elmer] fs_ssa_km). Run before every time step, active on the ice body: its variable ("GL Distance") is 0 in
! grounded columns and, in floating columns, the distance in (x, y) to the nearest grounding-line node.
!
! The grounding line: the grounded nodes (GroundedMask >= 0) of elements that also have a floating node
! (GroundedMask < 0), from the mask on the ice base. A column's mask is the value at any of its nodes where the
! mask is defined (the mesh comes from Elmer's internal extrusion: nodes numbered layer by layer, so node i is in
! column mod(i-1, nodes per layer)+1; checked). All ranks' grounding-line nodes are gathered on every rank (they
! are few: about two per footprint node across the width), so the distance is exact across partitions. Cost: one
! pass over the elements and one over the floating nodes times the grounding-line nodes.
!
! Solver section:
!   Procedure = File "GLDistance" "GLDistance"
!   Variable = -nooutput "GL Distance"
!   Mask Variable = String "GroundedMask"            (default)
!   Extruded Mesh Levels = Integer                   (default: the Simulation's)
!   FS SSA Update Distance = Real (m)                (default 0: the distance from the current grounding line every
!                                                     step; > 0: from a reference one, renewed when it moved this far)
!------------------------------------------------------------------------------
SUBROUTINE GLDistance( Model, Solver, dt, Transient )
  USE DefUtils
  USE SParIterComm      ! MPI (Elmer's own module, built with MPI; elmerf90 has no MPI module path)
  USE MeshBasics, ONLY : CommunicateParallelSystemTag
  IMPLICIT NONE
  TYPE(Model_t) :: Model
  TYPE(Solver_t) :: Solver
  REAL(KIND=dp) :: dt
  LOGICAL :: Transient

  TYPE(Mesh_t), POINTER :: Mesh
  TYPE(Variable_t), POINTER :: gmVar
  TYPE(Element_t), POINTER :: El
  TYPE(ValueList_t), POINTER :: Params
  INTEGER, POINTER :: dPerm(:)
  REAL(KIND=dp), POINTER :: dVal(:)
  INTEGER :: nn, nlev, nbl, i, j, k, t, n, q, lc, ngl, ntot, ierr, nranks, comm
  INTEGER, ALLOCATABLE :: cnts(:), displs(:)
  REAL(KIND=dp), ALLOCATABLE :: colgm(:), glx(:), gly(:), allx(:), ally(:)
  LOGICAL, ALLOCATABLE :: isgl(:)
  INTEGER, ALLOCATABLE :: seamEl(:)
  TYPE(ParallelInfo_t), POINTER :: parInfo
  LOGICAL :: Found, hasg, hasf
  REAL(KIND=dp) :: d2, dmin, m, dmax, dy, pw, pa, srows, dupd, moved, thr
  LOGICAL :: per, hasThr
  REAL(KIND=dp), ALLOCATABLE, SAVE :: refx(:), refy(:)   ! the grounding line the distance is measured from
  INTEGER, SAVE :: nref = -1, nupd = 0, nkept = 0
  LOGICAL :: upd
  CHARACTER(:), ALLOCATABLE :: mname
  CHARACTER(*), PARAMETER :: Caller = 'GLDistance'
!------------------------------------------------------------------------------
  Mesh => Solver % Mesh
  Params => GetSolverParams()
  dPerm => Solver % Variable % Perm
  dVal => Solver % Variable % Values
  nn = Mesh % NumberOfNodes

  mname = ListGetString( Params, 'Mask Variable', Found )
  IF ( .NOT. Found ) mname = 'GroundedMask'
  gmVar => VariableGet( Mesh % Variables, mname )
  IF ( .NOT. ASSOCIATED( gmVar ) ) CALL Fatal( Caller, 'no variable '//TRIM(mname) )

  ! "Periodic Width" (m): periodic sides, y and y + width the same column; the distance wraps across the seam, so a
  ! node and its periodic image get the same distance and the same active/passive state (without it they could
  ! differ under a wavy grounding line, and the periodic constraint then tied an active node to a passive one)
  pw = ListGetConstReal( Params, 'Periodic Width', Found )
  IF ( .NOT. Found ) pw = 0.0_dp
  ! "Periodic Angle" (radians): a sector -pa/2 .. +pa/2 about the x-axis (rotational periodic sides, about the
  ! vertical axis through the origin): the distance wraps by the rotation, the mirror point is (x, -y)
  pa = ListGetConstReal( Params, 'Periodic Angle', Found )
  IF ( .NOT. Found ) pa = 0.0_dp
  per = ( pw > 0.0_dp .OR. pa > 0.0_dp )
  srows = ListGetConstReal( Params, 'Periodic Seam Rows', Found )
  IF ( .NOT. Found ) srows = 0.0_dp
  ! "Periodic Seam Threshold" (m: the FS SSA distance, the passive threshold of the ice's "Flow Solution Passive"):
  ! a mesh NOT mirror-symmetric across its seams (a cut sector, ess/case.py sector_geo cut_seed): instead of the
  ! mirror rule below, every periodic pair (Elmer's projector) is made active or passive together: a pair that
  ! differs is made passive (both members' columns just above the threshold), until no pair differs
  thr = ListGetConstReal( Params, 'Periodic Seam Threshold', hasThr )
  ! "FS SSA Update Distance" (m, default 0: every step): the distance is measured from a REFERENCE grounding line,
  ! replaced by the current one only when the two differ by more than this (Hausdorff distance: some current
  ! grounding-line node this far from every reference node, or the other way round). In between, the floating
  ! columns keep their distances and the active/passive set stays fixed, so the Stokes ILU factors are not rebuilt
  ! for a boundary that creeps by a few metres per step: on an unstructured mesh some nodes cross any fixed distance
  ! every step, however slowly the grounding line moves (on a structured one only when it crosses a row). The
  ! full-Stokes region then reaches between FS SSA Distance - this and FS SSA Distance + this beyond the grounding
  ! line. Grounded columns are 0 from the current mask as before. The reference is per Elmer run (one chunk).
  dupd = ListGetConstReal( Params, 'FS SSA Update Distance', Found )
  IF ( .NOT. Found ) dupd = 0.0_dp
  nlev = ListGetInteger( Params, 'Extruded Mesh Levels', Found )
  IF ( .NOT. Found ) nlev = ListGetInteger( Model % Simulation, 'Extruded Mesh Levels', Found )
  IF ( .NOT. Found .OR. nlev < 2 ) CALL Fatal( Caller, 'Extruded Mesh Levels unknown' )
  IF ( MOD(nn, nlev) /= 0 ) CALL Fatal( Caller, 'node count not a multiple of the extruded levels' )
  nbl = nn / nlev

  ! the mask per column (huge: undefined)
  ALLOCATE( colgm(nbl) )
  colgm = HUGE(1.0_dp)
  DO i = 1, nn
    q = 0
    IF ( ASSOCIATED( gmVar % Perm ) ) THEN
      IF ( i <= SIZE( gmVar % Perm ) ) q = gmVar % Perm(i)
    ELSE
      q = i
    END IF
    IF ( q <= 0 ) CYCLE
    colgm( MOD(i-1, nbl) + 1 ) = gmVar % Values(q)
  END DO

  ! the grounding-line nodes: grounded nodes of elements with grounded and floating nodes
  ALLOCATE( isgl(nn) )
  isgl = .FALSE.
  DO t = 1, Mesh % NumberOfBulkElements
    El => Mesh % Elements(t)
    n = El % TYPE % NumberOfNodes
    hasg = .FALSE.; hasf = .FALSE.
    DO j = 1, n
      m = colgm( MOD(El % NodeIndexes(j)-1, nbl) + 1 )
      IF ( m == HUGE(1.0_dp) ) CYCLE
      IF ( m >= -0.5_dp ) hasg = .TRUE.
      IF ( m < -0.5_dp ) hasf = .TRUE.
    END DO
    IF ( .NOT. (hasg .AND. hasf) ) CYCLE
    DO j = 1, n
      k = El % NodeIndexes(j)
      m = colgm( MOD(k-1, nbl) + 1 )
      IF ( m /= HUGE(1.0_dp) .AND. m >= -0.5_dp ) isgl( MOD(k-1, nbl) + 1 ) = .TRUE.   ! by column
    END DO
  END DO
  ngl = COUNT( isgl(1:nbl) )
  ALLOCATE( glx(MAX(ngl,1)), gly(MAX(ngl,1)) )
  k = 0
  DO lc = 1, nbl
    IF ( .NOT. isgl(lc) ) CYCLE
    k = k + 1
    glx(k) = Mesh % Nodes % x(lc)
    gly(k) = Mesh % Nodes % y(lc)
  END DO

  ! gather them on every rank
  IF ( ParEnv % PEs > 1 ) THEN
    comm = ParEnv % ActiveComm
    CALL MPI_Comm_size( comm, nranks, ierr )
    ALLOCATE( cnts(nranks), displs(nranks) )
    CALL MPI_Allgather( ngl, 1, MPI_INTEGER, cnts, 1, MPI_INTEGER, comm, ierr )
    displs(1) = 0
    DO i = 2, nranks
      displs(i) = displs(i-1) + cnts(i-1)
    END DO
    ntot = displs(nranks) + cnts(nranks)
    ALLOCATE( allx(MAX(ntot,1)), ally(MAX(ntot,1)) )
    CALL MPI_Allgatherv( glx, ngl, MPI_DOUBLE_PRECISION, allx, cnts, displs, MPI_DOUBLE_PRECISION, comm, ierr )
    CALL MPI_Allgatherv( gly, ngl, MPI_DOUBLE_PRECISION, ally, cnts, displs, MPI_DOUBLE_PRECISION, comm, ierr )
  ELSE
    ntot = ngl
    ALLOCATE( allx(MAX(ntot,1)), ally(MAX(ntot,1)) )
    allx(1:ntot) = glx(1:ntot); ally(1:ntot) = gly(1:ntot)
  END IF

  ! the reference grounding line: kept while the current one is within dupd of it (the same decision on every rank:
  ! all have the same gathered points)
  upd = ( dupd <= 0.0_dp .OR. nref < 0 )
  moved = 0.0_dp
  IF ( .NOT. upd ) THEN
    IF ( ntot == 0 .OR. nref == 0 ) THEN
      upd = ( ntot /= nref )
    ELSE
      DO k = 1, ntot
        moved = MAX( moved, glNear( allx(k), ally(k), refx, refy, nref ) )
        IF ( moved > dupd ) EXIT
      END DO
      IF ( moved <= dupd ) THEN
        DO k = 1, nref
          moved = MAX( moved, glNear( refx(k), refy(k), allx, ally, ntot ) )
          IF ( moved > dupd ) EXIT
        END DO
      END IF
      upd = ( moved > dupd )
    END IF
  END IF
  IF ( upd ) THEN
    IF ( ALLOCATED( refx ) ) DEALLOCATE( refx, refy )
    ALLOCATE( refx(MAX(ntot,1)), refy(MAX(ntot,1)) )
    refx(1:ntot) = allx(1:ntot); refy(1:ntot) = ally(1:ntot)
    IF ( nref >= 0 .AND. dupd > 0.0_dp ) nupd = nupd + 1
    nref = ntot
  ELSE
    nkept = nkept + 1
    DEALLOCATE( allx, ally )
    ALLOCATE( allx(MAX(nref,1)), ally(MAX(nref,1)) )
    allx(1:nref) = refx(1:nref); ally(1:nref) = refy(1:nref)
    ntot = nref
  END IF
  IF ( dupd > 0.0_dp ) THEN
    IF ( upd ) THEN
      WRITE( Message, '(A,ES9.2,A,I0,A,I0,A)' ) 'reference grounding line UPDATED (moved ', moved, &
          ' m; updates ', nupd, ', steps kept ', nkept, ')'
    ELSE
      WRITE( Message, '(A,ES9.2,A,ES9.2,A,I0,A,I0,A)' ) 'reference grounding line kept (moved ', moved, &
          ' m <= ', dupd, ' m; updates ', nupd, ', steps kept ', nkept, ')'
    END IF
    CALL Info( Caller, Message, Level=3 )
  END IF

  ! periodic sides: the nodes of elements that touch the seam (a node at y = 0 or y = width), exchanged between ranks.
  ! They take the smaller of their own and their mirror point's distance (below). The meshes are mirror-symmetric
  ! about y = width/2 (ElmerStreams' template.geo: Periodic Surface with a reflection; the structured test meshes
  ! too), so the elements touching the seam on its two sides are mirror images, with the same distances.
  ALLOCATE( seamEl(nn) )
  seamEl = 0
  IF ( per .AND. .NOT. hasThr ) THEN
    DO t = 1, Mesh % NumberOfBulkElements
      El => Mesh % Elements(t)
      n = El % TYPE % NumberOfNodes
      hasg = .FALSE.
      DO j = 1, n
        k = El % NodeIndexes(j)
        IF ( onSeam( Mesh % Nodes % x(k), Mesh % Nodes % y(k) ) ) hasg = .TRUE.
      END DO
      IF ( hasg ) seamEl( El % NodeIndexes(1:n) ) = 1
    END DO
    IF ( ParEnv % PEs > 1 ) THEN
      parInfo => Mesh % ParallelInfo
      CALL CommunicateParallelSystemTag( parInfo, Itag=seamEl, ParOper=2 )
    END IF
  END IF

  ! the distance: 0 in grounded (and undefined) columns, to the nearest grounding-line node in floating ones
  dmax = 0.0_dp
  DO i = 1, nn
    IF ( i > SIZE(dPerm) ) EXIT
    q = dPerm(i)
    IF ( q <= 0 ) CYCLE
    m = colgm( MOD(i-1, nbl) + 1 )
    IF ( m == HUGE(1.0_dp) .OR. m >= -0.5_dp .OR. ntot == 0 ) THEN
      dVal(q) = 0.0_dp
      CYCLE
    END IF
    dVal(q) = glDist( Mesh % Nodes % x(i), Mesh % Nodes % y(i) )
    ! next to the periodic seam (within "Periodic Seam Rows" of it): the smaller of the distance here and at the
    ! mirror point (x, width - y). Elmer decides whether a node is passive-only from the elements on its own side,
    ! so a seam node and its periodic image could differ (one pinned at its old value, which the periodic constraint
    ! then imposed on the other); with the rows next to the seam symmetric (the mesh is structured across y), the
    ! seam elements on both sides are active or passive together
    IF ( per .AND. .NOT. hasThr ) THEN
      IF ( seamEl(i) > 0 .OR. ( srows > 0.0_dp .AND. seamDist( Mesh % Nodes % x(i), Mesh % Nodes % y(i) ) <= srows ) ) &
          dVal(q) = MIN( dVal(q), glDist( Mesh % Nodes % x(i), mirrorY( Mesh % Nodes % y(i) ) ) )
    END IF
    dmax = MAX( dmax, dVal(q) )
  END DO
  IF ( hasThr ) CALL seamConsistent()
  IF ( ParEnv % PEs > 1 ) THEN
    CALL MPI_Allreduce( MPI_IN_PLACE, dmax, 1, MPI_DOUBLE_PRECISION, MPI_MAX, ParEnv % ActiveComm, ierr )
  END IF
  WRITE( Message, '(A,I0,A,ES10.3,A)' ) 'grounding-line nodes: ', ntot, ', largest distance ', dmax, ' m'
  CALL Info( Caller, Message, Level=3 )

CONTAINS

  ! "Periodic Seam Threshold": Elmer makes an element passive when one of its nodes is (GL Distance > thr), and a node
  ! is passive-only when all its elements are. A seam node and its periodic image have the same distance but
  ! different elements around them (the mesh is not mirrored across the seam), so one can be active and the other
  ! passive, and the periodic tie then pins the active one at the passive one's frozen value. Here: per round, every
  ! node's state from the elements of this solver (ice), OR over the ranks; every periodic pair (the projectors of
  ! the BCs with "Periodic BC", master and slave on one rank: the partitioning keeps pairs together) compared; the
  ! pair made passive on both sides by raising its two columns' distance just above thr (every level alike).
  ! Activating the passive member instead cascaded along the seam (its seam neighbour then became active on one side
  ! only: the region crept ~20 elements along the seam); deactivating does not, as upstream of the region's edge a
  ! seam node keeps active elements that do not contain the deactivated one. Ends in a round or two.
  SUBROUTINE seamConsistent()
    INTEGER, ALLOCATABLE :: act(:), low(:), colLow(:), sm(:)
    TYPE(Matrix_t), POINTER :: Pm
    INTEGER :: it, ib, ii, ks, km, l, nmis, nfix, tt, jj, nq, gsum, nlw
    LOGICAL :: actEl, hasS, allIn
    ALLOCATE( act(nn), low(nn), colLow(nbl), sm(nn) )
    parInfo => Mesh % ParallelInfo
    ! (1) by construction: the seam nodes (both members of every periodic pair, every rank sharing them); in every
    ! element with a seam node whose seam nodes are all within thr, the other nodes' columns lowered to thr. Then an
    ! element at the seam is active exactly when its seam nodes are, on both sides alike (a seam node and its image
    ! have the same distance and, on each side, elements along the same seam edges), and nothing cascades: only
    ! non-seam distances change, and only downwards to thr where the seam already is within it.
    sm = 0
    DO ib = 1, Model % NumberOfBCs
      IF ( .NOT. ListCheckPresent( Model % BCs(ib) % Values, 'Periodic BC' ) ) CYCLE
      Pm => Model % BCs(ib) % PMatrix
      IF ( .NOT. ASSOCIATED( Pm ) ) CYCLE
      DO ii = 1, Pm % NumberOfRows
        ks = Pm % InvPerm(ii)
        IF ( ks <= 0 .OR. ks > nn ) CYCLE
        km = masterOf( Pm, ii )
        IF ( km < 1 .OR. km > nn ) CYCLE
        sm(ks) = 1; sm(km) = 1
      END DO
    END DO
    IF ( ParEnv % PEs > 1 ) CALL CommunicateParallelSystemTag( parInfo, Itag=sm, ParOper=2 )
    colLow = 0
    DO tt = 1, Solver % NumberOfActiveElements
      El => Mesh % Elements( Solver % ActiveElements(tt) )
      n = El % TYPE % NumberOfNodes
      hasS = .FALSE.; allIn = .TRUE.
      DO jj = 1, n
        IF ( sm( El % NodeIndexes(jj) ) /= 1 ) CYCLE
        hasS = .TRUE.
        IF ( nodeD( El % NodeIndexes(jj) ) > thr ) allIn = .FALSE.
      END DO
      IF ( .NOT. ( hasS .AND. allIn ) ) CYCLE
      DO jj = 1, n
        IF ( sm( El % NodeIndexes(jj) ) /= 1 ) colLow( MOD( El % NodeIndexes(jj) - 1, nbl ) + 1 ) = 1
      END DO
    END DO
    DO i = 1, nn
      low(i) = colLow( MOD(i-1, nbl) + 1 )
    END DO
    IF ( ParEnv % PEs > 1 ) CALL CommunicateParallelSystemTag( parInfo, Itag=low, ParOper=2 )
    nlw = 0
    DO i = 1, nn
      IF ( low(i) == 1 ) colLow( MOD(i-1, nbl) + 1 ) = 1
    END DO
    DO i = 1, nn
      IF ( colLow( MOD(i-1, nbl) + 1 ) /= 1 .OR. sm(i) == 1 ) CYCLE
      nq = nodeQ(i)
      IF ( nq <= 0 ) CYCLE
      IF ( dVal(nq) > thr ) nlw = nlw + 1
      dVal(nq) = MIN( dVal(nq), thr )
    END DO
    gsum = nlw
    IF ( ParEnv % PEs > 1 ) CALL MPI_Allreduce( nlw, gsum, 1, MPI_INTEGER, MPI_SUM, ParEnv % ActiveComm, ierr )
    nlw = gsum
    ! (2) a fallback for what (1) leaves (an isolated seam node within thr between two beyond it, with an element of
    ! its own on one side only; or distances of a pair differing by round-off at thr): the pair made passive
    nfix = 0
    DO it = 1, 30
      act = 0
      DO tt = 1, Solver % NumberOfActiveElements
        El => Mesh % Elements( Solver % ActiveElements(tt) )
        n = El % TYPE % NumberOfNodes
        actEl = .TRUE.
        DO jj = 1, n
          IF ( nodeD( El % NodeIndexes(jj) ) > thr ) actEl = .FALSE.
        END DO
        IF ( actEl ) act( El % NodeIndexes(1:n) ) = 1
      END DO
      IF ( ParEnv % PEs > 1 ) CALL CommunicateParallelSystemTag( parInfo, Itag=act, ParOper=2 )
      low = 0; nmis = 0
      DO ib = 1, Model % NumberOfBCs
        IF ( .NOT. ListCheckPresent( Model % BCs(ib) % Values, 'Periodic BC' ) ) CYCLE
        Pm => Model % BCs(ib) % PMatrix
        IF ( .NOT. ASSOCIATED( Pm ) ) CYCLE
        DO ii = 1, Pm % NumberOfRows
          ks = Pm % InvPerm(ii)
          IF ( ks <= 0 .OR. ks > nn ) CYCLE
          IF ( nodeQ(ks) <= 0 ) CYCLE
          km = masterOf( Pm, ii )
          IF ( km <= 0 .OR. km > nn ) CYCLE
          IF ( nodeQ(km) <= 0 ) CYCLE
          IF ( act(ks) == act(km) ) CYCLE
          nmis = nmis + 1
          low(ks) = 1; low(km) = 1
        END DO
      END DO
      gsum = nmis
      IF ( ParEnv % PEs > 1 ) CALL MPI_Allreduce( nmis, gsum, 1, MPI_INTEGER, MPI_SUM, ParEnv % ActiveComm, ierr )
      IF ( gsum == 0 ) EXIT
      nfix = nfix + gsum
      ! both members passive: their columns' distance raised just above the threshold (every level, every rank)
      colLow = 0
      DO i = 1, nn
        IF ( low(i) == 1 ) colLow( MOD(i-1, nbl) + 1 ) = 1
      END DO
      DO i = 1, nn
        low(i) = colLow( MOD(i-1, nbl) + 1 )
      END DO
      IF ( ParEnv % PEs > 1 ) CALL CommunicateParallelSystemTag( parInfo, Itag=low, ParOper=2 )
      DO i = 1, nn
        IF ( low(i) == 1 ) colLow( MOD(i-1, nbl) + 1 ) = 1
      END DO
      DO i = 1, nn
        IF ( colLow( MOD(i-1, nbl) + 1 ) /= 1 ) CYCLE
        IF ( colgm( MOD(i-1, nbl) + 1 ) >= -0.5_dp ) CYCLE      ! never a grounded column (distance 0: always active)
        nq = nodeQ(i)
        IF ( nq > 0 ) dVal(nq) = MAX( dVal(nq), thr + 1.0_dp )
      END DO
    END DO
    WRITE( Message, '(A,I0,A,I0,A,I0,A)' ) 'periodic seam: ', nlw, ' node distances lowered next to the seam; ', &
        nfix, ' pair mismatches left, made passive (', MIN(it, 30), ' rounds)'
    CALL Info( Caller, Message, Level=3 )
    IF ( it > 30 ) CALL Warn( Caller, 'periodic seam: pairs still differ after 30 rounds' )
    DEALLOCATE( act, low, colLow, sm )
  END SUBROUTINE seamConsistent

  ! the master of projector row ii: the column with the largest weight (conforming sides: weight 1; the other
  ! columns of a row are round-off, ~1e-16, on the master's neighbours: they are NOT periodic partners), 0 if none
  ! reaches 1/2
  FUNCTION masterOf( Pm, ii ) RESULT( km )
    TYPE(Matrix_t), POINTER :: Pm
    INTEGER :: ii, km, l
    REAL(KIND=dp) :: wmax
    km = 0; wmax = 0.5_dp
    DO l = Pm % Rows(ii), Pm % Rows(ii+1) - 1
      IF ( Pm % Cols(l) <= 0 ) CYCLE
      IF ( ABS( Pm % Values(l) ) > wmax ) THEN
        wmax = ABS( Pm % Values(l) ); km = Pm % Cols(l)
      END IF
    END DO
  END FUNCTION masterOf

  ! the GL Distance index of mesh node i (0: none)
  FUNCTION nodeQ( i ) RESULT( qq )
    INTEGER :: i, qq
    qq = 0
    IF ( i <= SIZE(dPerm) ) qq = dPerm(i)
  END FUNCTION nodeQ

  ! the GL Distance at mesh node i (0 where it has none: Elmer's Lua sees 0 there too)
  FUNCTION nodeD( i ) RESULT( dd )
    INTEGER :: i, qq
    REAL(KIND=dp) :: dd
    qq = nodeQ(i)
    dd = 0.0_dp
    IF ( qq > 0 ) dd = dVal(qq)
  END FUNCTION nodeD

  ! the distance from (xp, yp) to the nearest of the points (px, py)(1:np) (periodic in y when pw > 0)
  FUNCTION glNear( xp, yp, px, py, np ) RESULT( dd )
    REAL(KIND=dp) :: xp, yp, px(:), py(:), dd, ddy, dd2
    INTEGER :: np, kk
    dd2 = HUGE(1.0_dp)
    DO kk = 1, np
      dd2 = MIN( dd2, pairD2( xp, yp, px(kk), py(kk) ) )
    END DO
    dd = SQRT( dd2 )
  END FUNCTION glNear

  ! the distance from (x, y) to the nearest grounding-line node (periodic in y when pw > 0)
  FUNCTION glDist( xp, yp ) RESULT( dd )
    REAL(KIND=dp) :: xp, yp, dd, ddy, dd2
    INTEGER :: kk
    dd2 = HUGE(1.0_dp)
    DO kk = 1, ntot
      dd2 = MIN( dd2, pairD2( xp, yp, allx(kk), ally(kk) ) )
    END DO
    dd = SQRT( dd2 )
  END FUNCTION glDist

  ! squared distance from (xp, yp) to (qx, qy), across the periodic seam: strip (pw > 0) wrapped in y; sector
  ! (pa > 0) also to the point rotated by +-pa
  FUNCTION pairD2( xp, yp, qx, qy ) RESULT( d2r )
    REAL(KIND=dp) :: xp, yp, qx, qy, d2r, ddy, cr, sr
    IF ( pa > 0.0_dp ) THEN
      cr = COS( pa ); sr = SIN( pa )
      d2r = MIN( (xp - qx)**2 + (yp - qy)**2, &
                 (xp - (cr*qx - sr*qy))**2 + (yp - (sr*qx + cr*qy))**2, &
                 (xp - (cr*qx + sr*qy))**2 + (yp - (-sr*qx + cr*qy))**2 )
    ELSE
      ddy = ABS( yp - qy )
      IF ( pw > 0.0_dp ) ddy = MIN( ddy, ABS( pw - ddy ) )
      d2r = (xp - qx)**2 + ddy**2
    END IF
  END FUNCTION pairD2

  ! a node on a periodic side (strip: y = 0 or y = pw; sector: angle -pa/2 or +pa/2)
  FUNCTION onSeam( xp, yp ) RESULT( on )
    REAL(KIND=dp) :: xp, yp
    LOGICAL :: on
    IF ( pa > 0.0_dp ) THEN
      on = ABS( ABS( ATAN2( yp, xp ) ) - 0.5_dp * pa ) < 1.0e-7_dp
    ELSE
      on = MIN( ABS( yp ), ABS( pw - yp ) ) < 1.0e-6_dp * pw
    END IF
  END FUNCTION onSeam

  ! the distance from the nearer periodic side (sector: along the arc)
  FUNCTION seamDist( xp, yp ) RESULT( dd )
    REAL(KIND=dp) :: xp, yp, dd
    IF ( pa > 0.0_dp ) THEN
      dd = SQRT( xp**2 + yp**2 ) * ( 0.5_dp * pa - ABS( ATAN2( yp, xp ) ) )
    ELSE
      dd = MIN( yp, pw - yp )
    END IF
  END FUNCTION seamDist

  ! the mirror image's y (the meshes are mirror-symmetric: strip about y = pw/2, sector about the x-axis)
  FUNCTION mirrorY( yp ) RESULT( ym )
    REAL(KIND=dp) :: yp, ym
    IF ( pa > 0.0_dp ) THEN
      ym = -yp
    ELSE
      ym = pw - yp
    END IF
  END FUNCTION mirrorY
!------------------------------------------------------------------------------
END SUBROUTINE GLDistance
!------------------------------------------------------------------------------


!------------------------------------------------------------------------------
! FSSSALinsolve: "Before Linsolve" of the Stokes solver with ESS's moving full-Stokes region ([elmer] fs_ssa_km).
! Adds to the right-hand side the force of the free-floating shelf beyond the region on its interface, instead of
! Elmer's "Passive Target" boundary (GetPassiveBoundary reallocates the mesh's elements and leaves 3D edge pointers
! dangling: the Stokes solve diverged at once). The interface: the vertical faces of active Stokes elements whose
! nodes all also belong to passive elements (an element is passive when any of its nodes is more than
! "FS SSA Distance" from the grounding line: "GL Distance" > FS SSA Distance, as Passive Element Min Nodes = 1).
! The traction is sigma_nn n (n out of the active region), sigma_nn = -rho_i g d + rho_i g H (1 - rho_i/rho_w)/2
! at depth d below the surface of the interface column of thickness H (both from the node coordinates): the normal
! stress of a laterally uniform shelf in free flotation, whose depth
! integral balances the sea water on the shelf front (exact for an unbuttressed shelf). Nodal forces: face area/4 per
! node (quadrilateral faces of the extruded hexahedra or wedges), rotated to the normal-tangential frame where the
! system is, and not on constrained (Dirichlet) rows. Passive-element membership of nodes on partition boundaries is
! exchanged between ranks. The rows get the force before scaling (Before Linsolve runs before it).
! Also rotates the initial guess to the normal-tangential frame ("FS SSA Rotate Guess", as RotateGuess.F90), since
! a solver has only one Before Linsolve procedure.
! Solver (Stokes) section:
!   Before Linsolve = File "GLDistance" "FSSSALinsolve"
!   FS SSA Distance = Real (m)          FS SSA Rotate Guess = Logical
!------------------------------------------------------------------------------
INTEGER FUNCTION FSSSALinsolve( Model, Solver, A, b, x, n, DOFs, Norm )
  USE DefUtils
  USE FSSSAShared, ONLY : essDumpNow, essDumpAny, essDumpTag, essFacAge, essFacNow, essFacForced, essRebuildMe
  USE MeshBasics, ONLY : CommunicateParallelSystemTag
  USE ParallelUtils, ONLY : ParallelReduction
  IMPLICIT NONE
  TYPE(Model_t) :: Model
  TYPE(Solver_t), TARGET :: Solver
  TYPE(Matrix_t), POINTER :: A
  INTEGER :: n, DOFs
  REAL(KIND=dp) :: b(n), x(n), Norm

  TYPE(Mesh_t), POINTER :: Mesh
  TYPE(Element_t), POINTER :: El
  TYPE(Variable_t), POINTER :: dVar
  TYPE(ParallelInfo_t), POINTER :: parInfo
  TYPE(NormalTangential_t), POINTER :: NT
  INTEGER, POINTER :: Perm(:)
  INTEGER, ALLOCATABLE :: tagP(:), lst(:)
  INTEGER :: nn, t, j, k, f, nf, q, c, r, nd, code, nfaces, pass, ni, i, ia, ib
  INTEGER :: fn(4,6)
  REAL(KIND=dp) :: Dcut, rhoi, rhow, g, pts(3,4), av(3), cen(3), fc(3), sig, dep, hei, Fxyz(3), Fr(3), ftot, fsum, dg(8)
  LOGICAL :: Found, passive, inface
  LOGICAL, ALLOCATABLE :: onIF(:)
  REAL(KIND=dp), ALLOCATABLE :: zTop(:), zBot(:)
  LOGICAL, SAVE :: Reported = .FALSE.
  LOGICAL, ALLOCATABLE, SAVE :: prevP(:)       ! passive state of each active element at the previous solve
  INTEGER, SAVE :: ncall = 0
  REAL(KIND=dp) :: npas, nchg, nchgLoc, ngm, nreb
  INTEGER :: faNrec
  INTEGER, SAVE :: wrLast = -100
  ! where the active/passive switches are (each solve with any): elements to passive / to active, their x range,
  ! footprint size, the GL distance at their nodes, their z range; the active region's x extent
  REAL(KIND=dp) :: swToP, swToA, swX0, swX1, swH0, swH1, swHs, swD0, swD1, swZ0, swZ1, acX0, acX1, swXc, swHh, swE
  INTEGER :: swJ, swK
  ! the side boundaries (y = ymin, y = ymax: walls, or the periodic seam): a face lying on them is never an interface
  ! face, though on an unstructured mesh all its nodes can belong to passive elements too (an active element at the
  ! wall whose wall edge has both ends on the active/passive boundary); it got the shelf stress, on the wall
  REAL(KIND=dp), SAVE :: ysMin = 0.0_dp, ysMax = -1.0_dp
  REAL(KIND=dp) :: ytol, nside, nwall, pa, phs, crs, srs, Fs(3)
  LOGICAL :: onSide, wallsLS
  ! "FS SSA Side Faces By BC" (a cut sector: jagged sides, not at one angle): a face is on a side when its nodes are
  ! those of a boundary element of a periodic pair's BCs (sorted node lists of those elements, built once)
  LOGICAL :: sideBC
  INTEGER, ALLOCATABLE, SAVE :: sfNodes(:,:)
  LOGICAL, ALLOCATABLE, SAVE :: sfNode(:)
  INTEGER, SAVE :: nsf = -1
  ! periodic sides: Elmer has already folded each slave node's row into its master rows and replaced it by the
  ! periodic constraint (SetPeriodicBoundariesPass1/2), so a slave node's force goes to its masters, by the
  ! projector weights (pStart/pCnt/pNode/pW: per slave node, its masters)
  INTEGER, ALLOCATABLE, SAVE :: pStart(:), pCnt(:), pNode(:)
  REAL(KIND=dp), ALLOCATABLE, SAVE :: pW(:)
  LOGICAL, SAVE :: pDone = .FALSE.
  TYPE(Matrix_t), POINTER :: Proj
  INTEGER :: bc, ii, l, np, mnode, kk
  REAL(KIND=dp) :: nmiss, wsl
  INTEGER :: thrEl, thrGm
  LOGICAL :: rebuild
  ! "FS SSA Rebuild Preconditioning" (e.g. "ILU1"): the preconditioner of a FORCED rebuild (this rank's active set or
  ! grounded mask changed), cheaper to factorise than the solver's own (ILU4: every rank waits for the slowest
  ! factorisation); the solver's own one again at the next scheduled recompute. Per rank (the ILU is partition-local).
  CHARACTER(LEN=MAX_NAME_LEN), SAVE :: precOwn = ''
  CHARACTER(:), ALLOCATABLE :: precReb
  LOGICAL :: gotReb
  LOGICAL, SAVE :: lowFill = .FALSE.     ! this rank's factors have the low (rebuild) fill pattern
  INTEGER :: nrec
  ! "FS SSA Adaptive Preconditioning" = String "ILU0 ILU1 ILU2": the preconditioner by how hard the last solve was
  ! (its real time, "Linear System Timing", and whether it converged; the same decision on every rank): one level
  ! up after a solve that did not converge or took more than "FS SSA Adaptive Slow Factor" (default 5) times the
  ! running mean of the easy solves at the first level, back to the first level after "FS SSA Adaptive Calm Solves"
  ! (default 20) easy solves in a row. A level change frees the ILU factors and their fill pattern on every rank
  ! (refactorised at the new level for this solve).
  CHARACTER(:), ALLOCATABLE :: adaStr
  LOGICAL :: gotAda, adaSlow, adaChange
  CHARACTER(LEN=16), SAVE :: adaLev(8)
  INTEGER, SAVE :: adaN = 0, adaK = 1, adaCalm = 0
  REAL(KIND=dp), SAVE :: adaRef = -1.0_dp
  LOGICAL, SAVE :: adaFirst = .TRUE.
  REAL(KIND=dp) :: adaT, adaConv, adaFac
  INTEGER :: adaCalmN, ia0, ia1
  TYPE(Matrix_t), POINTER :: Mloc
  TYPE(Variable_t), POINTER :: gmVar
  INTEGER, ALLOCATABLE, SAVE :: prevGM(:)      ! grounded (1) / floating (-1) at the previous solve
  LOGICAL, SAVE :: gmFirst = .TRUE.
  INTEGER, ALLOCATABLE, SAVE :: prevCT(:)      ! ColdTempMask temperate (1) / cold (-1) at the previous solve
  LOGICAL, SAVE :: ctFirst = .TRUE.
  TYPE(Variable_t), POINTER :: ctVar
  REAL(KIND=dp) :: nct, nctAll
  ! drift rebuild: this rank's diagonal at its last factorisation, and how far the current one has moved from it
  REAL(KIND=dp), ALLOCATABLE, SAVE :: drDiag(:)
  LOGICAL, ALLOCATABLE, SAVE :: drDec(:)        ! each row decoupled (a passive node) at the last factorisation
  REAL(KIND=dp) :: drThr, drMax, drRef, drN, drNall, drA
  INTEGER :: drI, drL
  LOGICAL :: raOn
  INTEGER :: thrCt
  ! the SSA shelf's stress on the interface (fs_ssa_shelf = "ssa"): its strain rate at the column's base node
  TYPE(Variable_t), POINTER :: eVar, zbVar
  LOGICAL :: ssaStress
  INTEGER :: nlev, nbl, Lb, ibase, qe, nssa
  REAL(KIND=dp) :: mu, exx, eyy, exy, fssa, funi
  ! "FS SSA Matrix Stats" = Integer K (ESS_MATRIX_STATS): on the first K solves every rank prints one line about its
  ! matrix (rows, nonzeros, the longest row and where its node is, rows longer than 4x the mean): the local block
  ! and, once it exists, the partition's inside matrix (the one its ILU factorises)
  INTEGER, SAVE :: msCall = 0
  ! "FS SSA Matrix Stats On Stall" = Logical True (ESS_MATRIX_STATS=stall): the same lines once, at the solve after the
  ! adaptive preconditioning stepped up (a stalled solve on this mesh), so a production run reports its stalls
  LOGICAL, SAVE :: msStall = .FALSE.
  LOGICAL :: msNow
  ! "FS SSA Diagnostics" = Integer K (ESS_DIAGNOSTICS): everything at once, printed by every rank on the first K solves
  ! of each Elmer run and at the solve after each stalled one (its real time over 4x the fastest so far; at most 4
  ! times per run): the MatrixStats lines above, and one 'Diagnostics:' line per rank with its periodic slave nodes;
  ! its rows' diagonals (zero, negative; the weakest diagonal dominance |a_ii| / sum |a_ij| and where); the ILU
  ! factors it solved with (pivots |u_ii| / |a_ii|: the smallest, how many below 1e-3 and 1e-6, sign flips, how many
  ! factor nonzeros); its elements (the thinnest layer, the largest horizontal/vertical aspect, and where)
  INTEGER :: dgN, dgK, dgI, dgL, dgNeg, dgZero, dgP3, dgP6, dgFlip, dgNd, dgT
  INTEGER, SAVE :: dgStalls = 0
  REAL(KIND=dp), SAVE :: dgFast = -1.0_dp
  ! a JUMP counts as a stall too: the last solve over 1.6x the mean of the 8 before it (job 32857, 22 Dec: the Stokes
  ! iterations doubled from one solve to the next, ~85 -> ~180, and stayed there, with no breakdown reported and the
  ! grounding-line flips unchanged; 2x never reached the 4x-the-fastest rule, so no rank reported its factors)
  REAL(KIND=dp), SAVE :: dgHist(8) = 0.0_dp
  INTEGER, SAVE :: dgNh = 0
  LOGICAL, SAVE :: dgPrevReb = .FALSE.       ! this rank rebuilt its ILU factors at the previous solve
  REAL(KIND=dp) :: dgMean, dgPivMax
  ! a rank whose ILU factors no longer fit its matrix (a pivot over "FS SSA Rebuild Pivot Ratio" x the current
  ! diagonal, default 1e3; 0: off) rebuilds them: 32857, after some full-Stokes switches one rank on the seam kept
  ! factors with a pivot 2e4-5e5 x its diagonal until the next remesh (no other rank above 15) and every Stokes
  ! solve took ~2x the iterations. Logged when any rank does it.
  REAL(KIND=dp) :: prRatio, prThr, prN, prMax
  ! at most once every 10 solves per rank (a fresh factorisation can itself be over the ratio: then it is not
  ! rebuilt every solve; the log shows the ratio before and, at the next diagnostics, after)
  INTEGER, SAVE :: prLast = -1000
  INTEGER, SAVE :: swDumps = 0                ! switches dumped in this run (at most 3)
  ! the whole-system capture (every rank's Stokes system, plots/global_system.py) at a full-Stokes switch: armed by the
  ! file ess_capture in the work directory (../../ from the run directory; rank 0 looks, all ranks agree), at the
  ! solve two after a switch (the next step's first solve, the plateau's level): one capture of a switch whose own
  ! solve took over 1.6x the solve two before it (harmful: tag 102) and one of a switch that did not (harmless: tag
  ! 101), as switch101/102_rank<R>_<call>.bin in the run directory; the file is removed after the harmful capture
  REAL(KIND=dp), SAVE :: cpT(0:3) = 0.0_dp     ! the last four Stokes solves' real times (max over the ranks)
  INTEGER, SAVE :: cpSw = -100                 ! the solve of the last switch
  LOGICAL, SAVE :: cpDone(2) = .FALSE.         ! harmless, harmful captured in this run
  REAL(KIND=dp) :: cpTl, cpOn
  LOGICAL :: cpHarm, cpEx
  INTEGER :: cpK, cpU
  INTEGER :: dgImax                          ! the factor row with the largest pivot/diag
  REAL(KIND=dp) :: dgT1, dgDom, dgDomMin, dgOff, dgPiv, dgPivMin, dgA, dgDz, dgDzMin, dgH, dgAsp, dgAspMax
  REAL(KIND=dp) :: dgXd(3), dgXz(3), dgXa(3)
  LOGICAL :: dgOn, dgStall
  INTEGER(KIND=8) :: dgIluNnz
  TYPE(Matrix_t), POINTER :: dgM
  INTEGER :: dgSl, dgRep
  ! "FS SSA ILU Pivot Fix" (ESS_ILU_PIVOT_FIX): an ILU pivot whose sign differs from its row's diagonal (the factor
  ! turned indefinite there: 38 such pivots in the rank where ILU2 stalled, 0 in the median rank) gets the row's sign,
  ! keeping its own size, every solve, in this rank's factors (the preconditioner only; the system is untouched).
  ! Replacing it by the whole diagonal (up to 1e6 times the pivot's size: pivots are mostly far below their
  ! diagonals) made rank 990 worse (job 32834)
  INTEGER :: pvI
  ! "FS SSA Dump Ranks" = String "990 500" (ESS_DUMP_RANKS): these ranks write their whole local Stokes system (CRS
  ! matrix, b, x, each row's node position, slave and shared flags) to stokes_rank<R>_<k>.bin in the run directory,
  ! at the second diagnostics solve and at the first stall (plots/rank_matrix.py reads them)
  CHARACTER(:), ALLOCATABLE :: dpStr
  INTEGER :: dpU, dpR, dpJ, dpD, dpRow, dpI0, dpI1
  INTEGER, SAVE :: dpCount = 0
  LOGICAL :: dpMe, gotDp
  REAL(KIND=dp), ALLOCATABLE :: dpX(:), dpY(:), dpZ(:)
  INTEGER, ALLOCATABLE :: dpSl(:), dpSh(:)
  CHARACTER(LEN=64) :: dpName
  REAL(KIND=dp) :: pvA, pvP, pvN, pvNall
  INTEGER :: msN, msRows, msMax, msLong, msNode, msImax, msK, msJ
  INTEGER(KIND=8) :: msNnz
  REAL(KIND=dp) :: msMean
  TYPE(Matrix_t), POINTER :: msM
  CHARACTER(LEN=8) :: msWhat
  ! "FS SSA Fold Periodic Columns" (ESS_FOLD_PERIODIC): Elmer writes each periodic slave unknown's row as the
  ! constraint -u_s + sum_m w_m u_m = 0 with coefficients of size 1 (SetPeriodicBoundariesPass2), among Stokes rows
  ! many orders of magnitude larger, while the rows around the slave still couple to u_s with their full Stokes
  ! entries. A partition-local ILU eliminating u_s divides by that unit pivot and drops the huge fill it makes:
  ! a poor preconditioner exactly in the partitions holding the seam. Folding substitutes u_s = sum_m w_m u_m into
  ! every other row (each entry in a slave column moved to the master columns of the same row, by the constraint
  ! row's own coefficients), an exact rewrite of the same system: no row but the constraint itself refers to u_s.
  LOGICAL, ALLOCATABLE :: isCon(:)
  LOGICAL :: cOk, cAny, fAll
  INTEGER :: pfR, pfL, pfL2, pfK, pfM, pfPos, pfQ
  REAL(KIND=dp) :: pfC, pfAkk, nFold, nFoldMiss, nCon
  LOGICAL, SAVE :: foldReported = .FALSE.
  ! "FS SSA Seam Preconditioning" = String "ILU3" (ESS_SEAM_PREC): the ranks holding periodic slave nodes (a stretch
  ! of the seam, both sides) factorise with this instead of the solver's preconditioner; the others keep it. Every
  ! ILU2 stall so far sat in such a partition (6 of 6, against ~8% of partitions), and ILU3 cleared it there.
  CHARACTER(:), ALLOCATABLE :: seamPrec
  LOGICAL :: gotSeam
  LOGICAL, SAVE :: seamSet = .FALSE.
  REAL(KIND=dp) :: nSeam, nSeamAll
!------------------------------------------------------------------------------
  FSSSALinsolve = 0
  Mesh => Solver % Mesh
  Perm => Solver % Variable % Perm
  NT => Solver % NormalTangential

  msN = ListGetInteger( Solver % Values, 'FS SSA Matrix Stats', Found )
  msNow = Found .AND. msCall < msN
  IF ( msStall ) THEN
    msNow = .TRUE.; msStall = .FALSE.
  END IF
  dgN = ListGetInteger( Solver % Values, 'FS SSA Diagnostics', dgOn )
  dgStall = .FALSE.
  IF ( dgOn ) THEN
    dgT1 = ListGetConstReal( Model % Simulation, 'res: linsys real time '//TRIM( GetVarName( Solver % Variable ) ), Found )
    IF ( .NOT. Found ) dgT1 = 0.0_dp
    IF ( ParEnv % PEs > 1 ) dgT1 = ParallelReduction( dgT1, 2 )
    IF ( dgT1 > 0.0_dp ) THEN
      dgMean = 0.0_dp
      IF ( dgNh >= 8 ) dgMean = SUM( dgHist ) / 8.0_dp
      IF ( dgFast > 0.0_dp .AND. dgT1 > 4.0_dp * dgFast .AND. dgStalls < 4 ) THEN
        dgStall = .TRUE.; dgStalls = dgStalls + 1
        WRITE( Message, '(A,F9.1,A,F9.1,A)' ) 'Diagnostics: the last solve took ', dgT1, ' s (fastest so far ', dgFast, &
            ' s): a stall, every rank reports'
        CALL Info( 'FSSSALinsolve', Message, Level=3 )
      ELSE IF ( dgMean > 0.0_dp .AND. dgT1 > 1.6_dp * dgMean .AND. dgStalls < 4 ) THEN
        dgStall = .TRUE.; dgStalls = dgStalls + 1
        WRITE( Message, '(A,F9.1,A,F9.1,A)' ) 'Diagnostics: the last solve took ', dgT1, ' s (mean of the 8 before ', &
            dgMean, ' s): a jump, every rank reports'
        CALL Info( 'FSSSALinsolve', Message, Level=3 )
      END IF
      IF ( dgFast < 0.0_dp .OR. dgT1 < dgFast ) dgFast = dgT1
      dgHist( MOD( dgNh, 8 ) + 1 ) = dgT1
      dgNh = dgNh + 1
    END IF
    IF ( msCall < dgN .OR. dgStall ) msNow = .TRUE.
  END IF
  IF ( msNow ) THEN
    msCall = msCall + 1
    DO msK = 1, 2
      NULLIFY( msM )
      IF ( msK == 1 ) THEN
        msM => A; msWhat = 'local'
      ELSE IF ( ASSOCIATED( A % ParMatrix ) ) THEN
        IF ( ASSOCIATED( A % ParMatrix % SplittedMatrix ) ) THEN
          IF ( ASSOCIATED( A % ParMatrix % SplittedMatrix % InsideMatrix ) ) &
              msM => A % ParMatrix % SplittedMatrix % InsideMatrix
        END IF
        msWhat = 'inside'
      END IF
      IF ( .NOT. ASSOCIATED( msM ) ) CYCLE
      msRows = msM % NumberOfRows
      IF ( msRows <= 0 ) CYCLE
      msNnz = INT( msM % Rows(msRows+1) - 1, 8 )
      msMean = REAL( msNnz, dp ) / msRows
      msMax = 0; msImax = 1; msLong = 0
      DO msJ = 1, msRows
        k = msM % Rows(msJ+1) - msM % Rows(msJ)
        IF ( k > msMax ) THEN; msMax = k; msImax = msJ; END IF
        IF ( k > 4.0_dp * msMean ) msLong = msLong + 1
      END DO
      msNode = 0                               ! the node of the longest row (local block: rows by Perm)
      IF ( msK == 1 ) THEN
        DO msJ = 1, SIZE( Perm )
          IF ( Perm(msJ) > 0 ) THEN
            IF ( (Perm(msJ)-1)*DOFs < msImax .AND. msImax <= Perm(msJ)*DOFs ) THEN
              msNode = msJ; EXIT
            END IF
          END IF
        END DO
      END IF
      IF ( msNode > 0 .AND. msNode <= Mesh % NumberOfNodes ) THEN
        WRITE( *, '(A,I0,A,I0,1X,A,A,I0,A,I0,A,F7.1,A,I0,A,I0,A,3F11.1)' ) 'MatrixStats: solve ', msCall, ' rank ', &
            ParEnv % MyPE, TRIM(msWhat), ': rows ', msRows, ' nnz ', msNnz, ' mean row ', msMean, ' longest row ', msMax, &
            ' rows > 4x mean ', msLong, ' longest at (m) ', Mesh % Nodes % x(msNode), Mesh % Nodes % y(msNode), &
            Mesh % Nodes % z(msNode)
      ELSE
        WRITE( *, '(A,I0,A,I0,1X,A,A,I0,A,I0,A,F7.1,A,I0,A,I0)' ) 'MatrixStats: solve ', msCall, ' rank ', &
            ParEnv % MyPE, TRIM(msWhat), ': rows ', msRows, ' nnz ', msNnz, ' mean row ', msMean, ' longest row ', msMax, &
            ' rows > 4x mean ', msLong
      END IF
    END DO
    IF ( dgOn ) CALL essDiagnostics()
    dpStr = ListGetString( Solver % Values, 'FS SSA Dump Ranks', gotDp )
    IF ( gotDp .AND. dpCount < 2 .AND. ( msCall == 2 .OR. dgStall ) ) THEN
      dpCount = dpCount + 1
      dpMe = .FALSE.                           ! is this rank in the list
      dpI0 = 1
      DO WHILE ( dpI0 <= LEN_TRIM( dpStr ) )
        IF ( dpStr(dpI0:dpI0) == ' ' ) THEN
          dpI0 = dpI0 + 1; CYCLE
        END IF
        dpI1 = INDEX( dpStr(dpI0:), ' ' )
        dpI1 = MERGE( LEN_TRIM( dpStr ), dpI0 + dpI1 - 2, dpI1 == 0 )
        READ( dpStr(dpI0:dpI1), * ) dpR
        IF ( dpR == ParEnv % MyPE ) dpMe = .TRUE.
        dpI0 = dpI1 + 1
      END DO
      IF ( dpMe ) CALL essDumpSystem()
    END IF
  END IF

  IF ( ListGetLogical( Solver % Values, 'FS SSA Rotate Guess', Found ) ) THEN
    IF ( NT % NormalTangentialNOFNodes > 0 ) CALL RotateNTSystemAll( x, Perm, DOFs )
  END IF

  Dcut = ListGetConstReal( Solver % Values, 'FS SSA Distance', Found )
  IF ( .NOT. Found ) RETURN
  dVar => VariableGet( Mesh % Variables, 'GL Distance' )
  IF ( .NOT. ASSOCIATED(dVar) ) CALL Fatal( 'FSSSALinsolve', 'needs the variable GL Distance' )
  rhoi = ListGetConstReal( Model % Constants, 'Ice Density' )
  rhow = ListGetConstReal( Model % Constants, 'Water Density' )
  g = ListGetConstReal( Model % Constants, 'Gravity Norm' )
  ssaStress = ListGetLogical( Solver % Values, 'FS SSA Shelf Stress', Found )
  Lb = 0; nbl = 1; mu = 0.0_dp
  IF ( ssaStress ) THEN
    mu = ListGetConstReal( Solver % Values, 'FS SSA Viscosity', UnFoundFatal=.TRUE. )
    eVar => VariableGet( Mesh % Variables, 'SSA Strain' )
    zbVar => VariableGet( Mesh % Variables, 'Zb' )
    nlev = ListGetInteger( Model % Simulation, 'Extruded Mesh Levels', Found )
    IF ( .NOT. ( ASSOCIATED(eVar) .AND. ASSOCIATED(zbVar) ) .OR. nlev < 2 ) THEN
      ssaStress = .FALSE.
    ELSE
      nbl = Mesh % NumberOfNodes / nlev
      DO i = 1, Mesh % NumberOfNodes
        IF ( i > SIZE( zbVar % Perm ) ) EXIT
        IF ( zbVar % Perm(i) > 0 ) THEN
          Lb = (i-1) / nbl + 1
          EXIT
        END IF
      END DO
    END IF
  END IF
  fssa = 0.0_dp; funi = 0.0_dp; nssa = 0

  ! nodes of passive elements (Elmer's rule with Passive Element Min Nodes = 1), exchanged between ranks
  nn = Mesh % NumberOfNodes
  ALLOCATE( tagP(nn) )
  tagP = 0
  IF ( .NOT. pDone ) THEN
    pDone = .TRUE.
    ALLOCATE( pStart(nn), pCnt(nn) )
    pStart = 0; pCnt = 0
    np = 0
    DO pass = 1, 2
      DO bc = 1, Model % NumberOfBCs
        IF ( .NOT. ListGetLogical( Model % BCs(bc) % Values, 'Periodic BC Velocity 1', Found ) ) CYCLE
        Proj => Model % BCs(bc) % PMatrix
        IF ( .NOT. ASSOCIATED( Proj ) ) CYCLE
        DO i = 1, Proj % NumberOfRows
          ii = Proj % InvPerm(i)
          IF ( ii <= 0 .OR. ii > nn ) CYCLE
          DO l = Proj % Rows(i), Proj % Rows(i+1) - 1
            IF ( Proj % Cols(l) <= 0 .OR. Proj % Values(l) == 0.0_dp ) CYCLE
            IF ( pass == 1 ) THEN
              pCnt(ii) = pCnt(ii) + 1
            ELSE
              np = np + 1
              pNode( pStart(ii) + np - 1 ) = Proj % Cols(l)
              pW( pStart(ii) + np - 1 ) = Proj % Values(l)
            END IF
          END DO
          IF ( pass == 2 ) np = 0
        END DO
      END DO
      IF ( pass == 1 ) THEN
        k = 1
        DO i = 1, nn
          pStart(i) = k
          k = k + pCnt(i)
        END DO
        ALLOCATE( pNode( MAX(k-1,1) ), pW( MAX(k-1,1) ) )
      END IF
    END DO
    WRITE( Message, '(A,I0,A)' ) 'periodic slave nodes on this partition: ', COUNT( pCnt > 0 ), &
        ' (interface forces there go to their masters)'
    CALL Info( 'FSSSALinsolve', Message, Level=5 )
  END IF
  nmiss = 0.0_dp
  DO t = 1, Solver % NumberOfActiveElements
    El => Mesh % Elements( Solver % ActiveElements(t) )
    passive = .FALSE.
    DO j = 1, El % TYPE % NumberOfNodes
      IF ( essNodeVal( dVar, El % NodeIndexes(j) ) > Dcut ) passive = .TRUE.
    END DO
    IF ( passive ) tagP( El % NodeIndexes(1:El % TYPE % NumberOfNodes) ) = 1
  END DO
  ! diagnostics: elements that changed between active and passive since the previous solve (a moving interface)
  IF ( .NOT. ALLOCATED( prevP ) ) THEN
    ALLOCATE( prevP( Solver % NumberOfActiveElements ) )
    prevP = .FALSE.
  END IF
  npas = 0.0_dp; nchg = 0.0_dp
  swToP = 0.0_dp; swToA = 0.0_dp; swX0 = HUGE(1.0_dp); swX1 = -HUGE(1.0_dp); swH0 = HUGE(1.0_dp); swH1 = 0.0_dp
  swHs = 0.0_dp; swD0 = HUGE(1.0_dp); swD1 = -HUGE(1.0_dp); swZ0 = HUGE(1.0_dp); swZ1 = -HUGE(1.0_dp)
  acX0 = HUGE(1.0_dp); acX1 = -HUGE(1.0_dp)
  DO t = 1, MIN( Solver % NumberOfActiveElements, SIZE(prevP) )
    El => Mesh % Elements( Solver % ActiveElements(t) )
    passive = .FALSE.
    DO j = 1, El % TYPE % NumberOfNodes
      IF ( essNodeVal( dVar, El % NodeIndexes(j) ) > Dcut ) passive = .TRUE.
    END DO
    IF ( passive ) npas = npas + 1.0_dp
    swXc = SUM( Mesh % Nodes % x( El % NodeIndexes ) ) / El % TYPE % NumberOfNodes
    IF ( .NOT. passive ) THEN
      acX0 = MIN( acX0, swXc ); acX1 = MAX( acX1, swXc )
    END IF
    IF ( ncall > 0 .AND. ( passive .NEQV. prevP(t) ) ) THEN
      nchg = nchg + 1.0_dp
      IF ( passive ) THEN
        swToP = swToP + 1.0_dp
      ELSE
        swToA = swToA + 1.0_dp
      END IF
      swX0 = MIN( swX0, swXc ); swX1 = MAX( swX1, swXc )
      swHh = 0.0_dp                             ! the footprint size: the longest horizontal edge of its first 3 nodes
      DO swJ = 1, MIN( 3, El % TYPE % NumberOfNodes )
        swK = MOD( swJ, MIN( 3, El % TYPE % NumberOfNodes ) ) + 1
        swE = SQRT( ( Mesh % Nodes % x( El % NodeIndexes(swJ) ) - Mesh % Nodes % x( El % NodeIndexes(swK) ) )**2 + &
                    ( Mesh % Nodes % y( El % NodeIndexes(swJ) ) - Mesh % Nodes % y( El % NodeIndexes(swK) ) )**2 )
        swHh = MAX( swHh, swE )
      END DO
      swH0 = MIN( swH0, swHh ); swH1 = MAX( swH1, swHh ); swHs = swHs + swHh
      DO j = 1, El % TYPE % NumberOfNodes
        swE = essNodeVal( dVar, El % NodeIndexes(j) )
        swD0 = MIN( swD0, swE ); swD1 = MAX( swD1, swE )
        swZ0 = MIN( swZ0, Mesh % Nodes % z( El % NodeIndexes(j) ) ); swZ1 = MAX( swZ1, Mesh % Nodes % z( El % NodeIndexes(j) ) )
      END DO
    END IF
    prevP(t) = passive
  END DO
  nchgLoc = nchg
  IF ( ParEnv % PEs > 1 ) THEN
    swToP = ParallelReduction( swToP ); swToA = ParallelReduction( swToA ); swHs = ParallelReduction( swHs )
    swX0 = ParallelReduction( swX0, 1 ); swX1 = ParallelReduction( swX1, 2 )
    swH0 = ParallelReduction( swH0, 1 ); swH1 = ParallelReduction( swH1, 2 )
    swD0 = ParallelReduction( swD0, 1 ); swD1 = ParallelReduction( swD1, 2 )
    swZ0 = ParallelReduction( swZ0, 1 ); swZ1 = ParallelReduction( swZ1, 2 )
    acX0 = ParallelReduction( acX0, 1 ); acX1 = ParallelReduction( acX1, 2 )
  END IF
  IF ( swToP + swToA > 0.0_dp .AND. swDumps < 3 ) THEN   ! dump this solve's system around the switch
    swDumps = swDumps + 1
    essDumpAny = .TRUE.; essDumpTag = swDumps
    essDumpNow = ANY( Mesh % Nodes % x(1:Mesh % NumberOfNodes) >= swX0 - 5.0e3_dp .AND. &
                      Mesh % Nodes % x(1:Mesh % NumberOfNodes) <= swX1 + 5.0e3_dp )
  END IF
  IF ( swToP + swToA > 0.0_dp ) THEN
    WRITE( Message, '(A,I0,A,I0,A,I0,A,2F9.2,A,3F8.2,A,2F8.2,A,F7.2,A,2F9.1,A,2F9.2,A)' ) 'switch at solve ', ncall + 1, &
        ': ', NINT(swToP), ' elements to passive, ', NINT(swToA), ' to active; their x (km) ', swX0/1e3, swX1/1e3, &
        '; footprint size (km) min/mean/max ', swH0/1e3, swHs/MAX(swToP+swToA,1.0_dp)/1e3, swH1/1e3, &
        '; GL distance at their nodes (km) ', swD0/1e3, swD1/1e3, ' (cut ', Dcut/1e3, '); z (m) ', swZ0, swZ1, &
        '; active region now x (km) ', acX0/1e3, acX1/1e3, ''
    CALL Info( 'FSSSALinsolve', Message, Level=3 )
  END IF
  ! the whole-system capture (see the declarations): the time of the last solve (solve ncall) into the ring
  cpTl = ListGetConstReal( Model % Simulation, 'res: linsys real time '//TRIM( GetVarName( Solver % Variable ) ), Found )
  IF ( .NOT. Found ) cpTl = 0.0_dp
  IF ( ParEnv % PEs > 1 ) cpTl = ParallelReduction( cpTl, 2 )
  IF ( ncall > 0 ) cpT( MOD( ncall, 4 ) ) = cpTl
  IF ( swToP + swToA > 0.0_dp ) cpSw = ncall + 1
  IF ( ncall + 1 == cpSw + 2 .AND. cpSw > 2 ) THEN
    cpOn = 0.0_dp
    IF ( ParEnv % MyPE == 0 ) THEN
      INQUIRE( FILE='../../ess_capture', EXIST=cpEx )
      IF ( cpEx ) cpOn = 1.0_dp
    END IF
    IF ( ParEnv % PEs > 1 ) cpOn = ParallelReduction( cpOn, 2 )
    cpHarm = cpT( MOD( cpSw, 4 ) ) > 1.6_dp * cpT( MOD( cpSw - 2, 4 ) )
    cpK = MERGE( 2, 1, cpHarm )
    IF ( cpOn > 0.5_dp .AND. .NOT. cpDone(cpK) ) THEN
      cpDone(cpK) = .TRUE.
      essDumpAny = .TRUE.; essDumpNow = .TRUE.; essDumpTag = 100 + cpK
      WRITE( Message, '(A,I0,A,I0,A,F8.2,A,F8.2,A,I0,A)' ) 'capture: solve ', ncall + 1, ' (switch at ', cpSw, &
          ': its solve ', cpT( MOD( cpSw, 4 ) ), ' s, two before ', cpT( MOD( cpSw - 2, 4 ) ), ' s): every rank writes switch', &
          100 + cpK, MERGE( '_rank*.bin (harmful) ', '_rank*.bin (harmless)', cpHarm )
      CALL Info( 'FSSSALinsolve', Message, Level=3 )
      IF ( cpHarm .AND. ParEnv % MyPE == 0 ) THEN   ! one harmful capture is enough: disarm
        OPEN( NEWUNIT=cpU, FILE='../../ess_capture', STATUS='OLD', IOSTAT=cpK )
        IF ( cpK == 0 ) CLOSE( cpU, STATUS='DELETE' )
      END IF
    END IF
  END IF
  ! the grounded mask's changes too (contact grounding line: a node that grounds or floats changes its rows a lot,
  ! sliding against free flotation): counted like the active-set changes, ILU rebuilt where any happened
  ngm = 0.0_dp
  gmVar => VariableGet( Mesh % Variables, 'GroundedMask' )
  IF ( ASSOCIATED( gmVar ) ) THEN
    IF ( .NOT. ALLOCATED( prevGM ) ) THEN
      ALLOCATE( prevGM(nn) )
      prevGM = 0
      gmFirst = .TRUE.
    END IF
    DO i = 1, MIN( nn, SIZE(prevGM) )
      k = 0
      IF ( ASSOCIATED( gmVar % Perm ) ) THEN
        IF ( i <= SIZE( gmVar % Perm ) ) k = gmVar % Perm(i)
      ELSE
        k = i
      END IF
      IF ( k <= 0 ) CYCLE
      j = MERGE( 1, -1, gmVar % Values(k) >= -0.5_dp )
      IF ( .NOT. gmFirst .AND. j /= prevGM(i) ) ngm = ngm + 1.0_dp
      prevGM(i) = j
    END DO
    gmFirst = .FALSE.
  END IF
  ! the cold/temperate mask's changes too: a bed node switching between temperate and cold changes its sliding (the
  ! subtemperate friction) by orders of magnitude, so its rows; the factors were built for the old one (job 32873,
  ! the -3 K branch: the bed near the grounding line turning cold, Stokes GCR 40 -> 450 iterations with only the
  ! grounded/active-set ranks rebuilt). Counted per node like the grounded mask, rebuilt where any happened.
  nct = 0.0_dp
  ctVar => VariableGet( Mesh % Variables, 'ColdTempMask' )
  IF ( ASSOCIATED( ctVar ) ) THEN
    IF ( .NOT. ALLOCATED( prevCT ) ) THEN
      ALLOCATE( prevCT(nn) )
      prevCT = 0
      ctFirst = .TRUE.
    END IF
    DO i = 1, MIN( nn, SIZE(prevCT) )
      k = 0
      IF ( ASSOCIATED( ctVar % Perm ) ) THEN
        IF ( i <= SIZE( ctVar % Perm ) ) k = ctVar % Perm(i)
      ELSE
        k = i
      END IF
      IF ( k <= 0 .OR. k > SIZE( ctVar % Values ) ) CYCLE
      j = MERGE( 1, -1, ctVar % Values(k) > 0.0_dp )
      IF ( .NOT. ctFirst .AND. j /= prevCT(i) ) nct = nct + 1.0_dp
      prevCT(i) = j
    END DO
    ctFirst = .FALSE.
  END IF
  ! rebuild on this rank only above the thresholds ("FS SSA Rebuild Min Elements", "FS SSA Rebuild Min Grounding
  ! Changes", default 1 each: any change): every rank waits for the slowest, so one rank's rebuild costs all of
  ! them its time; a few changed columns cost fewer extra iterations than an ILU4 factorisation
  thrEl = ListGetInteger( Solver % Values, 'FS SSA Rebuild Min Elements', Found )
  IF ( .NOT. Found ) thrEl = 1
  thrGm = ListGetInteger( Solver % Values, 'FS SSA Rebuild Min Grounding Changes', Found )
  IF ( .NOT. Found ) thrGm = 1
  rebuild = ( nchgLoc > 0.0_dp .AND. nchgLoc >= REAL(thrEl, dp) ) .OR. ( ngm > 0.0_dp .AND. ngm >= REAL(thrGm, dp) )
  ! "FS SSA Rebuild Min Cold Temperate Changes" (default 1: any; 0: off)
  thrCt = ListGetInteger( Solver % Values, 'FS SSA Rebuild Min Cold Temperate Changes', Found )
  IF ( .NOT. Found ) thrCt = 1
  IF ( thrCt > 0 .AND. nct >= REAL(thrCt, dp) ) rebuild = .TRUE.
  ! "FS SSA Rebuild All On Switch" (default True): at a switch of the full-Stokes region every rank refactorises, not
  ! only the ranks whose own elements switched. A rank owning nodes next to elements that switched on a NEIGHBOUR rank
  ! keeps its local matrix (its own elements unchanged) while the rows its factors are built from change (the shared
  ! rows summed over the ranks): no local test sees it. Job 32875, switch at solve 123 (GCR 61/18 -> 150/73 per step
  ! until a remesh): the 46-rank region around the switch, from the switch dumps (plots/stale_region_test.py), needs
  ! 166 iterations with fresh factors and does not converge in 600 (residual stuck at 8e-2) with the factors of the
  ! solve before (switch 1); the residual spread over many ranks. One factorisation per rank per switch.
  raOn = ListGetLogical( Solver % Values, 'FS SSA Rebuild All On Switch', Found )
  IF ( .NOT. Found ) raOn = .TRUE.
  IF ( raOn .AND. swToP + swToA > 0.0_dp ) rebuild = .TRUE.
  ! "FS SSA Rebuild Drift" (default 0.05; 0: off): rebuild this rank's ILU factors when any of its coupled rows'
  ! diagonals has moved by more than this fraction since the factors were computed (the change relative to the
  ! larger of the old |a_ii| and 1e-3 x the rank's largest |a_ii|). Whatever changes the matrix (sliding as the bed
  ! cools, viscosity, masks, switches), a rank whose matrix no longer matches its factors refactorises: job 32874
  ! (the -3 K branch), the friction drifting under the grounding zone, the first Stokes solve of each step 60 -> 330
  ! GCR iterations with factors up to 200 solves old (Linear System Precondition Recompute) on the ranks without a
  ! mask change. Measured on this solve's assembled local matrix A (the inside matrix still holds the last solve's).
  drThr = ListGetConstReal( Solver % Values, 'FS SSA Rebuild Drift', Found )
  IF ( .NOT. Found ) drThr = 0.05_dp
  drN = 0.0_dp; drMax = 0.0_dp
  IF ( drThr > 0.0_dp .AND. .NOT. rebuild .AND. ALLOCATED( drDiag ) ) THEN
    IF ( SIZE( drDiag ) /= A % NumberOfRows ) THEN
      rebuild = .TRUE.; drN = 1.0_dp
    ELSE
      drRef = 0.0_dp
      DO drI = 1, A % NumberOfRows
        IF ( A % Diag(drI) > 0 ) drRef = MAX( drRef, ABS( A % Values( A % Diag(drI) ) ) )
      END DO
      drRef = 1.0e-3_dp * drRef
      DO drI = 1, A % NumberOfRows
        drL = A % Diag(drI)
        IF ( drL <= 0 ) CYCLE
        ! a row that became decoupled (its node went passive: a full-Stokes switch on a NEIGHBOUR rank's elements makes
        ! this rank's shared nodes passive without any of its own elements changing) or coupled again: its factors
        ! still hold the old row. Job 32875, solve 123: after a switch the rank holding the scaled residual (267, at the
        ! switched strip's edge) had factors 60 solves old: GCR 61/18 -> 150/73 per step until a remesh
        IF ( ALLOCATED( drDec ) ) THEN
          IF ( essDecoupled( A, drI ) .NEQV. drDec(drI) ) THEN
            drMax = HUGE(1.0_dp); EXIT
          END IF
        END IF
        IF ( essDecoupled( A, drI ) ) CYCLE        ! a passive node's lone diagonal: no coupling to precondition
        drA = A % Values(drL)
        drMax = MAX( drMax, ABS( drA - drDiag(drI) ) / MAX( ABS( drDiag(drI) ), drRef, TINY(1.0_dp) ) )
      END DO
      IF ( drMax > drThr ) THEN
        rebuild = .TRUE.; drN = 1.0_dp
      END IF
    END IF
  END IF
  nctAll = nct
  drNall = drN
  prThr = ListGetConstReal( Solver % Values, 'FS SSA Rebuild Pivot Ratio', Found )
  IF ( .NOT. Found ) prThr = 1.0e3_dp
  prN = 0.0_dp; prMax = 0.0_dp
  IF ( prThr > 0.0_dp .AND. .NOT. rebuild ) THEN
    prRatio = essPivotRatio()
    prMax = prRatio
    IF ( prRatio > prThr .AND. ncall - prLast >= 10 ) THEN
      rebuild = .TRUE.; prN = 1.0_dp; prLast = ncall
      WRITE( *, '(A,I0,A,I0,A,ES9.2)' ) 'FSSSALinsolve: rank ', ParEnv % MyPE, ' solve ', ncall + 1, &
          ': ILU factors rebuilt, largest pivot/diag ', prRatio
    END IF
  END IF
  IF ( ParEnv % PEs > 1 ) THEN
    prN = ParallelReduction( prN ); prMax = ParallelReduction( prMax, 2 )
  END IF
  IF ( prN > 0.0_dp ) THEN
    WRITE( Message, '(A,I0,A,I0,A,ES9.2,A,ES9.2,A)' ) 'solve ', ncall + 1, ': ILU factors rebuilt on ', NINT(prN), &
        ' rank(s) whose factors no longer fit the matrix (largest pivot/diag ', prMax, ' > ', prThr, ')'
    CALL Info( 'FSSSALinsolve', Message, Level=3 )
  END IF
  IF ( essRebuildMe ) THEN
    essRebuildMe = .FALSE.
    IF ( .NOT. rebuild .AND. ncall - wrLast >= 10 ) THEN
      rebuild = .TRUE.; wrLast = ncall
      WRITE( *, '(A,I0,A,I0,A,I0,A)' ) 'FSSSALinsolve: rank ', ParEnv % MyPE, ' solve ', ncall + 1, &
          ': ILU factors rebuilt: at the last solve it held the largest share of the scaled residual, with factors ', &
          essFacAge, ' solves old'
    END IF
  END IF
  nreb = MERGE( 1.0_dp, 0.0_dp, rebuild )
  dgPrevReb = rebuild                         ! for the next solve's diagnostics (they see these factors)
  IF ( ParEnv % PEs > 1 ) THEN
    npas = ParallelReduction( npas ); nchg = ParallelReduction( nchg ); ngm = ParallelReduction( ngm )
    nreb = ParallelReduction( nreb )
    nctAll = ParallelReduction( nct )
    drNall = ParallelReduction( drN )
  END IF
  ! the active set changed on this rank: its ILU factors (kept over "Linear System Precondition Recompute"
  ! solves) were built for the old one, with the then-passive rows fixed; rebuild them for this solve (the
  ! partition-local ILU needs no other rank). Elmer refactorises when the matrix's solve count is a multiple of
  ! the recompute interval: in parallel the counter of the partition's inside matrix, which carries the factors.
  ! the matrix carrying this rank's ILU factors (the partition's inside matrix in parallel)
  Mloc => A
  IF ( ASSOCIATED( A % ParMatrix ) ) THEN
    IF ( ASSOCIATED( A % ParMatrix % SplittedMatrix ) ) THEN
      IF ( ASSOCIATED( A % ParMatrix % SplittedMatrix % InsideMatrix ) ) Mloc => A % ParMatrix % SplittedMatrix % InsideMatrix
    END IF
  END IF
  IF ( ListGetLogical( Solver % Values, 'FS SSA ILU Pivot Fix', Found ) ) THEN
    pvN = 0.0_dp
    IF ( ASSOCIATED( Mloc % ILUValues ) .AND. ASSOCIATED( Mloc % ILUDiag ) ) THEN
      DO pvI = 1, MIN( Mloc % NumberOfRows, SIZE( Mloc % ILUDiag ) )
        IF ( Mloc % ILUDiag(pvI) <= 0 .OR. Mloc % Diag(pvI) <= 0 ) CYCLE
        pvA = Mloc % Values( Mloc % Diag(pvI) )
        pvP = Mloc % ILUValues( Mloc % ILUDiag(pvI) )        ! Elmer keeps the inverted pivot
        IF ( pvA /= 0.0_dp .AND. pvP /= 0.0_dp .AND. pvA * pvP < 0.0_dp ) THEN
          Mloc % ILUValues( Mloc % ILUDiag(pvI) ) = -pvP     ! the sign corrected, the pivot's own size kept
          pvN = pvN + 1.0_dp
        END IF
      END DO
    END IF
    pvNall = pvN
    IF ( ParEnv % PEs > 1 ) pvNall = ParallelReduction( pvN )
    IF ( pvNall > 0.0_dp ) THEN
      WRITE( Message, '(A,I0,A)' ) 'ILU pivot fix: ', NINT( pvNall ), &
          ' sign-flipped pivots given their rows'' sign, size kept (all ranks)'
      CALL Info( 'FSSSALinsolve', Message, Level=3 )
    END IF
  END IF
  adaStr = ListGetString( Solver % Values, 'FS SSA Adaptive Preconditioning', gotAda )
  IF ( gotAda ) THEN
    IF ( adaN == 0 ) THEN                     ! the levels, blank separated
      ia0 = 1
      DO WHILE ( ia0 <= LEN_TRIM( adaStr ) .AND. adaN < 8 )
        IF ( adaStr(ia0:ia0) == ' ' ) THEN; ia0 = ia0 + 1; CYCLE; END IF
        ia1 = INDEX( adaStr(ia0:), ' ' )
        ia1 = MERGE( LEN_TRIM( adaStr ), ia0 + ia1 - 2, ia1 == 0 )
        adaN = adaN + 1
        adaLev(adaN) = adaStr(ia0:ia1)
        ia0 = ia1 + 1
      END DO
      IF ( adaN == 0 ) CALL Fatal( 'FSSSALinsolve', 'FS SSA Adaptive Preconditioning: no levels' )
      CALL ListAddString( Solver % Values, 'Linear System Preconditioning', TRIM( adaLev(1) ) )
    END IF
    adaFac = ListGetConstReal( Solver % Values, 'FS SSA Adaptive Slow Factor', Found )
    IF ( .NOT. Found ) adaFac = 5.0_dp
    adaCalmN = ListGetInteger( Solver % Values, 'FS SSA Adaptive Calm Solves', Found )
    IF ( .NOT. Found ) adaCalmN = 20
    adaChange = .FALSE.
    IF ( .NOT. adaFirst ) THEN                ! the previous solve of this solver
      adaT = ListGetConstReal( Model % Simulation, 'res: linsys real time '//TRIM( GetVarName( Solver % Variable ) ), Found )
      IF ( .NOT. Found ) adaT = 0.0_dp
      adaConv = REAL( Solver % Variable % LinConverged, dp )
      IF ( ParEnv % PEs > 1 ) THEN
        adaT = ParallelReduction( adaT, 2 ); adaConv = ParallelReduction( adaConv, 1 )
      END IF
      ! the reference: the running mean of the EASY first-level solves only (within 1.5x of it; it was within the slow
      ! factor, so a mesh that slowed down gradually dragged the mean up with it and never counted as slow: job 32828,
      ! 80 -> 520 s per step without a switch); the fastest first solve starts it
      IF ( adaK == 1 .AND. adaConv > 0.5_dp .AND. ( adaRef < 0.0_dp .OR. adaT <= 1.5_dp * adaRef ) ) &
          adaRef = MERGE( adaT, 0.8_dp * adaRef + 0.2_dp * adaT, adaRef < 0.0_dp )
      IF ( adaK == 1 .AND. adaConv > 0.5_dp .AND. adaRef > 0.0_dp .AND. adaT < adaRef ) adaRef = adaT
      adaSlow = adaConv < 0.5_dp .OR. ( adaRef > 0.0_dp .AND. adaT > adaFac * adaRef )
      IF ( adaSlow .AND. adaK < adaN ) THEN
        WRITE( Message, '(A,A,A,A,A,F8.2,A,F8.2,A,L1,A)' ) 'adaptive preconditioning: ', TRIM(adaLev(adaK)), ' -> ', &
            TRIM(adaLev(adaK+1)), ' (last solve ', adaT, ' s, easy-solve mean ', adaRef, ' s, converged ', &
            adaConv > 0.5_dp, ')'
        CALL Info( 'FSSSALinsolve', Message, Level=3 )
        adaK = adaK + 1; adaCalm = 0; adaChange = .TRUE.
        IF ( ListGetLogical( Solver % Values, 'FS SSA Matrix Stats On Stall', Found ) ) msStall = .TRUE.
      ELSE IF ( adaK > 1 ) THEN
        IF ( adaSlow ) THEN
          adaCalm = 0
        ELSE
          adaCalm = adaCalm + 1
          IF ( adaCalm >= adaCalmN ) THEN
            WRITE( Message, '(A,A,A,A,A,I0,A)' ) 'adaptive preconditioning: ', TRIM(adaLev(adaK)), ' -> ', &
                TRIM(adaLev(1)), ' (', adaCalm, ' easy solves)'
            CALL Info( 'FSSSALinsolve', Message, Level=3 )
            adaK = 1; adaCalm = 0; adaChange = .TRUE.
          END IF
        END IF
      END IF
    END IF
    adaFirst = .FALSE.
    IF ( adaChange ) THEN
      CALL ListAddString( Solver % Values, 'Linear System Preconditioning', TRIM( adaLev(adaK) ) )
      CALL FreeILU( Mloc )
      rebuild = .TRUE.
    END IF
    gotReb = .FALSE.                          ! the adaptive levels replace the forced-rebuild preconditioner
  ELSE
    precReb = ListGetString( Solver % Values, 'FS SSA Rebuild Preconditioning', gotReb )
  END IF
  seamPrec = ListGetString( Solver % Values, 'FS SSA Seam Preconditioning', gotSeam )
  IF ( gotSeam .AND. .NOT. seamSet ) THEN
    seamSet = .TRUE.
    nSeam = 0.0_dp
    IF ( COUNT( pCnt > 0 ) > 0 ) THEN
      CALL ListAddString( Solver % Values, 'Linear System Preconditioning', TRIM( seamPrec ) )
      CALL FreeILU( Mloc )
      rebuild = .TRUE.
      nSeam = 1.0_dp
    END IF
    nSeamAll = nSeam
    IF ( ParEnv % PEs > 1 ) nSeamAll = ParallelReduction( nSeam )
    WRITE( Message, '(A,A,A,I0,A)' ) 'seam preconditioning: ', TRIM( seamPrec ), ' on the ', NINT( nSeamAll ), &
        ' ranks holding periodic slave nodes'
    CALL Info( 'FSSSALinsolve', Message, Level=3 )
  END IF
  IF ( gotReb ) THEN
    IF ( LEN_TRIM( precOwn ) == 0 ) precOwn = ListGetString( Solver % Values, 'Linear System Preconditioning', Found )
    nrec = ListGetInteger( Solver % Values, 'Linear System Precondition Recompute', Found )
    IF ( nrec <= 0 ) nrec = 1
    ! Elmer computes the ILU fill pattern only at the first factorisation (CRS_IncompleteLU: while ILUValues is not
    ! allocated) and refactorises on it ever after, so a lower level takes effect only after freeing the pattern:
    ! here at this rank's first forced rebuild; the rank keeps the low fill from then on (its scheduled recomputes
    ! refactorise on it), unless "FS SSA Rebuild Restore" = True: the solver's own fill again at the next scheduled
    ! recompute (a full symbolic + numeric ILU4 on that rank, which the others wait for)
    IF ( rebuild .AND. .NOT. lowFill ) THEN
      CALL ListAddString( Solver % Values, 'Linear System Preconditioning', precReb )
      CALL FreeILU( Mloc )
      lowFill = .TRUE.
    ELSE IF ( lowFill .AND. .NOT. rebuild .AND. MOD( Mloc % SolveCount, nrec ) == 0 .AND. &
        ListGetLogical( Solver % Values, 'FS SSA Rebuild Restore', Found ) ) THEN
      CALL ListAddString( Solver % Values, 'Linear System Preconditioning', TRIM(precOwn) )
      CALL FreeILU( Mloc )
      lowFill = .FALSE.
    END IF
  END IF
  IF ( rebuild ) THEN
    IF ( ASSOCIATED( A % ParMatrix ) ) THEN
      IF ( ASSOCIATED( A % ParMatrix % SplittedMatrix ) ) THEN
        IF ( ASSOCIATED( A % ParMatrix % SplittedMatrix % InsideMatrix ) ) &
            A % ParMatrix % SplittedMatrix % InsideMatrix % SolveCount = 0
      END IF
    ELSE
      A % SolveCount = 0
    END IF
  END IF
  ! the age of this rank's factors as Elmer will use them in this solve (IterSolve: it refactorises when the factors
  ! are missing or the inside matrix's SolveCount, before its increment, is a multiple of the recompute interval)
  faNrec = ListGetInteger( Solver % Values, 'Linear System Precondition Recompute', Found )
  IF ( faNrec <= 0 ) faNrec = 1
  essFacNow = .NOT. ASSOCIATED( Mloc % ILUValues )
  IF ( .NOT. essFacNow ) essFacNow = ( MOD( Mloc % SolveCount, faNrec ) == 0 )
  essFacForced = rebuild
  IF ( essFacNow ) THEN
    essFacAge = 0
    ! the diagonal these factors are computed from (this solve's A): the drift rebuild's reference
    IF ( ALLOCATED( drDiag ) ) THEN
      IF ( SIZE( drDiag ) /= A % NumberOfRows ) DEALLOCATE( drDiag )
    END IF
    IF ( .NOT. ALLOCATED( drDiag ) ) ALLOCATE( drDiag( A % NumberOfRows ) )
    IF ( ALLOCATED( drDec ) ) THEN
      IF ( SIZE( drDec ) /= A % NumberOfRows ) DEALLOCATE( drDec )
    END IF
    IF ( .NOT. ALLOCATED( drDec ) ) ALLOCATE( drDec( A % NumberOfRows ) )
    drDiag = 0.0_dp; drDec = .FALSE.
    DO drI = 1, A % NumberOfRows
      IF ( A % Diag(drI) > 0 ) THEN
        drDiag(drI) = A % Values( A % Diag(drI) )
        drDec(drI) = essDecoupled( A, drI )
      END IF
    END DO
  ELSE
    essFacAge = essFacAge + 1
  END IF
  ncall = ncall + 1
  WRITE( Message, '(A,I0,A,I0,A,I0,A,I0,A,I0,A,I0,A,I0)' ) 'solve ', ncall, ': passive elements ', NINT(npas), &
      ', changed active/passive since the previous solve ', NINT(nchg), ', grounded/floating ', NINT(ngm), &
      '; ILU factors rebuilt on ranks: ', NINT(nreb), '; cold/temperate changes ', NINT(nctAll), &
      '; drift rebuilds ', NINT(drNall)
  CALL Info( 'FSSSALinsolve', Message, Level=3 )
  IF ( ParEnv % PEs > 1 ) THEN
    parInfo => Mesh % ParallelInfo
    CALL CommunicateParallelSystemTag( parInfo, Itag=tagP, ParOper=2 )
  END IF

  ! pass 1: the interface nodes; then the top and base of each interface column (from the node coordinates: the
  ! "height" variable is ambiguous in the template, the Zs solver exports one too); pass 2: the loads
  ALLOCATE( onIF(nn), zTop(nn), zBot(nn) )
  onIF = .FALSE.; zTop = 0.0_dp; zBot = 0.0_dp
  IF ( ysMax < ysMin ) THEN
    ysMin = MINVAL( Mesh % Nodes % y ); ysMax = MAXVAL( Mesh % Nodes % y )
    IF ( ParEnv % PEs > 1 ) THEN
      ysMin = ParallelReduction( ysMin, 1 ); ysMax = ParallelReduction( ysMax, 2 )
    END IF
  END IF
  ytol = 1.0e-6_dp * MAX( ysMax - ysMin, 1.0_dp )
  nside = 0.0_dp; nwall = 0.0_dp
  wallsLS = ListGetLogical( Solver % Values, 'FS SSA Walls', Found )
  ! "FS SSA Periodic Angle" (radians): a sector -pa/2 .. +pa/2 about the x-axis with rotational periodic sides: the
  ! side faces found by angle, and a slave's interface force rotated into its master's orientation (R^T F: the slave
  ! rows were assembled in frames R times the master's, elmer/ESSIncompressibleNS.F90 ESSRotPeriodicFrames)
  pa = ListGetConstReal( Solver % Values, 'FS SSA Periodic Angle', Found )
  IF ( .NOT. Found ) pa = 0.0_dp
  sideBC = ListGetLogical( Solver % Values, 'FS SSA Side Faces By BC', Found )
  IF ( sideBC .AND. nsf < 0 ) CALL sideFaces()
  DO pass = 1, 2
  nfaces = 0; ftot = 0.0_dp
  ! diagnostics: sum of face x-areas, area-weighted H, expected force, min/max H, x range of face centres
  dg = 0.0_dp; dg(4) = HUGE(1.0_dp); dg(5) = -HUGE(1.0_dp); dg(6) = HUGE(1.0_dp); dg(7) = -HUGE(1.0_dp)
  DO t = 1, Solver % NumberOfActiveElements
    El => Mesh % Elements( Solver % ActiveElements(t) )
    code = El % TYPE % ElementCode
    passive = .FALSE.
    DO j = 1, El % TYPE % NumberOfNodes
      IF ( essNodeVal( dVar, El % NodeIndexes(j) ) > Dcut ) passive = .TRUE.
    END DO
    IF ( passive ) CYCLE
    SELECT CASE( code / 100 )
    CASE( 8 )      ! hexahedron: its six faces
      nf = 6
      fn(:,1) = (/1,2,3,4/); fn(:,2) = (/5,6,7,8/); fn(:,3) = (/1,2,6,5/)
      fn(:,4) = (/2,3,7,6/); fn(:,5) = (/3,4,8,7/); fn(:,6) = (/4,1,5,8/)
    CASE( 7 )      ! wedge: its three quadrilateral (vertical) faces
      nf = 3
      fn(:,1) = (/1,2,5,4/); fn(:,2) = (/2,3,6,5/); fn(:,3) = (/3,1,4,6/)
    CASE DEFAULT
      CYCLE
    END SELECT
    cen(1) = SUM( Mesh % Nodes % x( El % NodeIndexes(1:El % TYPE % NumberOfNodes) ) ) / El % TYPE % NumberOfNodes
    cen(2) = SUM( Mesh % Nodes % y( El % NodeIndexes(1:El % TYPE % NumberOfNodes) ) ) / El % TYPE % NumberOfNodes
    cen(3) = SUM( Mesh % Nodes % z( El % NodeIndexes(1:El % TYPE % NumberOfNodes) ) ) / El % TYPE % NumberOfNodes
    DO f = 1, nf
      inface = .TRUE.
      DO j = 1, 4
        IF ( tagP( El % NodeIndexes( fn(j,f) ) ) == 0 ) inface = .FALSE.
      END DO
      IF ( .NOT. inface ) CYCLE
      DO j = 1, 4
        nd = El % NodeIndexes( fn(j,f) )
        pts(1,j) = Mesh % Nodes % x(nd); pts(2,j) = Mesh % Nodes % y(nd); pts(3,j) = Mesh % Nodes % z(nd)
      END DO
      ! area vector of the quadrilateral: half the cross product of its diagonals
      av = 0.5_dp * essCross( pts(:,3) - pts(:,1), pts(:,4) - pts(:,2) )
      IF ( ABS(av(3)) > 0.5_dp * SQRT( SUM(av**2) ) ) CYCLE        ! a horizontal face (top/base): not the interface
      IF ( sideBC ) THEN
        onSide = onSideFace( El % NodeIndexes( fn(:,f) ) )
      ELSE IF ( pa > 0.0_dp ) THEN
        onSide = ALL( ABS( ATAN2( pts(2,:), pts(1,:) ) + 0.5_dp * pa ) < 1.0e-7_dp ) .OR. &
                 ALL( ABS( ATAN2( pts(2,:), pts(1,:) ) - 0.5_dp * pa ) < 1.0e-7_dp )
      ELSE
        onSide = ALL( ABS( pts(2,:) - ysMin ) < ytol ) .OR. ALL( ABS( pts(2,:) - ysMax ) < ytol )
      END IF
      IF ( onSide ) THEN                                             ! a face on a wall / the seam: not the interface
        IF ( pass == 2 ) nside = nside + 1.0_dp
        CYCLE
      END IF
      IF ( pass == 1 ) THEN
        onIF( El % NodeIndexes( fn(:,f) ) ) = .TRUE.
        CYCLE
      END IF
      fc = SUM( pts, DIM=2 ) / 4.0_dp
      IF ( DOT_PRODUCT( av, fc - cen ) < 0.0_dp ) av = -av          ! out of the active element
      nfaces = nfaces + 1
      dg(1) = dg(1) + av(1)
      dg(6) = MIN( dg(6), fc(1) ); dg(7) = MAX( dg(7), fc(1) )
      DO j = 1, 4
        nd = El % NodeIndexes( fn(j,f) )
        IF ( nd > SIZE(Perm) ) CYCLE
        q = Perm(nd)
        IF ( q <= 0 ) CYCLE
        hei = zTop(nd) - zBot(nd)                     ! ice thickness of the interface column
        dep = zTop(nd) - Mesh % Nodes % z(nd)         ! depth below its surface
        sig = -rhoi * g * dep + 0.5_dp * rhoi * g * hei * (1.0_dp - rhoi / rhow)
        dg(2) = dg(2) + hei * av(1) / 4.0_dp
        dg(3) = dg(3) - 0.5_dp * rhoi**2 / rhow * g * hei * av(1) / 4.0_dp
        dg(4) = MIN( dg(4), hei ); dg(5) = MAX( dg(5), hei )
        dg(8) = dg(8) + 1.0_dp
        Fxyz = sig * av / 4.0_dp
        funi = funi + Fxyz(1)
        IF ( ssaStress ) THEN
          ! the SSA shelf's stress: deviatoric from its strain rate (depth-uniform, sigma_xz = sigma_yz = 0) plus
          ! the cryostatic -rho_i g d, on the face's area vector
          ibase = (Lb-1)*nbl + MOD( nd-1, nbl ) + 1
          qe = 0
          IF ( Lb > 0 .AND. ibase >= 1 .AND. ibase <= SIZE( eVar % Perm ) ) qe = eVar % Perm(ibase)
          IF ( qe > 0 ) THEN
            IF ( eVar % Values( eVar % DOFs*(qe-1)+4 ) > 0.5_dp ) THEN
              exx = eVar % Values( eVar % DOFs*(qe-1)+1 )
              eyy = eVar % Values( eVar % DOFs*(qe-1)+2 )
              exy = eVar % Values( eVar % DOFs*(qe-1)+3 )
              Fxyz(1) = ( 2.0_dp*mu*( (2.0_dp*exx + eyy)*av(1) + exy*av(2) ) - rhoi*g*dep*av(1) ) / 4.0_dp
              Fxyz(2) = ( 2.0_dp*mu*( exy*av(1) + (exx + 2.0_dp*eyy)*av(2) ) - rhoi*g*dep*av(2) ) / 4.0_dp
              Fxyz(3) = -rhoi*g*dep*av(3) / 4.0_dp
              nssa = nssa + 1
            END IF
          END IF
        END IF
        ! walls (free slip, v = 0): the wall takes the y component, so it is left out. Added and rotated into the
        ! normal-tangential frame of a base node on the wall, whose wall condition (Velocity 2 = 0) then holds a
        ! tangent of the sloping base, not exactly y, a fraction of it went into the normal (vertical) component:
        ! the base node where the active/passive boundary meets the wall (the boundary leaves the wall obliquely on a
        ! triangle mesh) rose ever faster and the run blew up
        IF ( wallsLS ) THEN
          IF ( ABS( Mesh % Nodes % y(nd) - ysMin ) < ytol .OR. ABS( Mesh % Nodes % y(nd) - ysMax ) < ytol ) THEN
            Fxyz(2) = 0.0_dp
            nwall = nwall + 1.0_dp
          END IF
        END IF
        Fr = Fxyz
        k = 0
        IF ( NT % NormalTangentialNOFNodes > 0 .AND. ASSOCIATED( NT % BoundaryReorder ) ) THEN
          IF ( nd <= SIZE( NT % BoundaryReorder ) ) k = NT % BoundaryReorder(nd)
        END IF
        IF ( k > 0 ) THEN
          Fr(1) = DOT_PRODUCT( NT % BoundaryNormals(k,:), Fxyz )
          Fr(2) = DOT_PRODUCT( NT % BoundaryTangent1(k,:), Fxyz )
          Fr(3) = DOT_PRODUCT( NT % BoundaryTangent2(k,:), Fxyz )
        END IF
        IF ( pCnt(nd) > 0 ) THEN
          ! a periodic slave: to its masters (rotated to the master's frame)
          DO l = pStart(nd), pStart(nd) + pCnt(nd) - 1
            mnode = pNode(l); wsl = pW(l)
            IF ( mnode > SIZE(Perm) ) THEN
              nmiss = nmiss + 1.0_dp
              CYCLE
            END IF
            IF ( Perm(mnode) <= 0 ) THEN
              nmiss = nmiss + 1.0_dp
              CYCLE
            END IF
            Fs = Fxyz
            IF ( pa > 0.0_dp ) THEN       ! sector: the slave's force in the master's orientation, R^T F
              phs = ATAN2( Mesh % Nodes % y(nd), Mesh % Nodes % x(nd) ) &
                  - ATAN2( Mesh % Nodes % y(mnode), Mesh % Nodes % x(mnode) )
              crs = COS( phs ); srs = SIN( phs )
              Fs(1) = crs * Fxyz(1) + srs * Fxyz(2)
              Fs(2) = -srs * Fxyz(1) + crs * Fxyz(2)
            END IF
            Fr = Fs
            kk = 0
            IF ( NT % NormalTangentialNOFNodes > 0 .AND. ASSOCIATED( NT % BoundaryReorder ) ) THEN
              IF ( mnode <= SIZE( NT % BoundaryReorder ) ) kk = NT % BoundaryReorder(mnode)
            END IF
            IF ( kk > 0 ) THEN
              Fr(1) = DOT_PRODUCT( NT % BoundaryNormals(kk,:), Fs )
              Fr(2) = DOT_PRODUCT( NT % BoundaryTangent1(kk,:), Fs )
              Fr(3) = DOT_PRODUCT( NT % BoundaryTangent2(kk,:), Fs )
            END IF
            DO c = 1, 3
              r = DOFs * (Perm(mnode)-1) + c
              IF ( ALLOCATED( A % ConstrainedDOF ) ) THEN
                IF ( A % ConstrainedDOF(r) ) CYCLE
              END IF
              b(r) = b(r) + wsl * Fr(c)
            END DO
          END DO
        ELSE
          DO c = 1, 3
            r = DOFs * (q-1) + c
            IF ( ALLOCATED( A % ConstrainedDOF ) ) THEN
              IF ( A % ConstrainedDOF(r) ) CYCLE
            END IF
            b(r) = b(r) + Fr(c)
          END DO
        END IF
        ftot = ftot + Fxyz(1)
      END DO
    END DO
  END DO
  IF ( pass == 1 ) THEN
    ! top and base of each interface column: the extreme z of the interface nodes at the same (x,y) (whole columns are
    ! on one rank: the mesh is extruded after partitioning)
    ni = COUNT( onIF )
    ALLOCATE( lst(ni) )
    ni = 0
    DO i = 1, nn
      IF ( onIF(i) ) THEN
        ni = ni + 1; lst(ni) = i
      END IF
    END DO
    DO ia = 1, ni
      i = lst(ia)
      zTop(i) = Mesh % Nodes % z(i); zBot(i) = zTop(i)
      DO ib = 1, ni
        k = lst(ib)
        IF ( ABS( Mesh % Nodes % x(k) - Mesh % Nodes % x(i) ) < 1.0e-3_dp .AND. &
             ABS( Mesh % Nodes % y(k) - Mesh % Nodes % y(i) ) < 1.0e-3_dp ) THEN
          zTop(i) = MAX( zTop(i), Mesh % Nodes % z(k) ); zBot(i) = MIN( zBot(i), Mesh % Nodes % z(k) )
        END IF
      END DO
    END DO
    DEALLOCATE( lst )
  END IF
  END DO
  IF ( ParEnv % PEs > 1 ) nmiss = ParallelReduction( nmiss )
  IF ( nmiss > 0.0_dp ) THEN
    WRITE( Message, '(A,I0,A)' ) 'WARNING: ', NINT(nmiss), ' interface force contributions at periodic slave nodes '// &
        'whose master is on another partition were dropped'
    CALL Info( 'FSSSALinsolve', Message, Level=3 )
  END IF
  IF ( ssaStress ) THEN
    fssa = ftot
    npas = REAL( nssa, dp )
    IF ( ParEnv % PEs > 1 ) THEN
      fssa = ParallelReduction( fssa ); funi = ParallelReduction( funi ); npas = ParallelReduction( npas )
    END IF
    WRITE( Message, '(A,ES12.4,A,ES12.4,A,I0,A)' ) 'interface force x: SSA shelf ', fssa, &
        '  (free-floating shelf formula ', funi, '; ', NINT(npas), ' node contributions from the SSA)'
    CALL Info( 'FSSSALinsolve', Message, Level=3 )
  END IF
  IF ( ParEnv % PEs > 1 ) THEN
    nside = ParallelReduction( nside ); nwall = ParallelReduction( nwall )
  END IF
  IF ( nwall > 0.0_dp ) THEN
    WRITE( Message, '(A,I0,A)' ) 'interface force: y component left to the walls at ', NINT(nwall), ' node contributions'
    CALL Info( 'FSSSALinsolve', Message, Level=3 )
  END IF
  IF ( nside > 0.0_dp ) THEN
    WRITE( Message, '(A,I0,A)' ) 'faces on the sides with all nodes on the active/passive boundary, skipped: ', &
        NINT(nside), ' (wall or seam faces, not the interface)'
    CALL Info( 'FSSSALinsolve', Message, Level=3 )
  END IF
  IF ( ListGetLogical( Solver % Values, 'FS SSA Fold Periodic Columns', Found ) ) THEN
    pfR = A % NumberOfRows
    ALLOCATE( isCon(pfR) )
    isCon = .FALSE.
    DO i = 1, MIN( nn, SIZE( Perm ) )          ! the periodic slave nodes' constraint rows (coefficients of size <= 1)
      IF ( pCnt(i) <= 0 .OR. Perm(i) <= 0 ) CYCLE
      DO j = 1, DOFs
        pfK = DOFs * (Perm(i) - 1) + j
        IF ( pfK > pfR ) CYCLE
        cOk = .TRUE.; cAny = .FALSE.
        DO pfL = A % Rows(pfK), A % Rows(pfK+1) - 1
          IF ( ABS( A % Values(pfL) ) > 1.0_dp + 1.0e-9_dp ) cOk = .FALSE.
          IF ( A % Cols(pfL) /= pfK .AND. A % Values(pfL) /= 0.0_dp ) cAny = .TRUE.
        END DO
        IF ( cOk .AND. cAny .AND. A % Values( A % Diag(pfK) ) /= 0.0_dp ) isCon(pfK) = .TRUE.
      END DO
    END DO
    nFold = 0.0_dp; nFoldMiss = 0.0_dp; nCon = REAL( COUNT( isCon ), dp )
    DO pfQ = 1, pfR
      IF ( isCon(pfQ) ) CYCLE
      DO pfL = A % Rows(pfQ), A % Rows(pfQ+1) - 1
        pfK = A % Cols(pfL)
        IF ( pfK <= 0 .OR. pfK > pfR ) CYCLE
        IF ( .NOT. isCon(pfK) ) CYCLE
        pfC = A % Values(pfL)
        IF ( pfC == 0.0_dp ) CYCLE
        fAll = .TRUE.                          ! every master column of u_s present in this row's pattern
        DO pfL2 = A % Rows(pfK), A % Rows(pfK+1) - 1
          pfM = A % Cols(pfL2)
          IF ( pfM == pfK .OR. A % Values(pfL2) == 0.0_dp ) CYCLE
          IF ( rowPos( pfQ, pfM ) == 0 ) fAll = .FALSE.
        END DO
        IF ( .NOT. fAll ) THEN
          nFoldMiss = nFoldMiss + 1.0_dp
          CYCLE
        END IF
        pfAkk = A % Values( A % Diag(pfK) )
        DO pfL2 = A % Rows(pfK), A % Rows(pfK+1) - 1
          pfM = A % Cols(pfL2)
          IF ( pfM == pfK .OR. A % Values(pfL2) == 0.0_dp ) CYCLE
          pfPos = rowPos( pfQ, pfM )
          A % Values(pfPos) = A % Values(pfPos) - pfC * A % Values(pfL2) / pfAkk
        END DO
        A % Values(pfL) = 0.0_dp
        nFold = nFold + 1.0_dp
      END DO
    END DO
    DEALLOCATE( isCon )
    IF ( .NOT. foldReported ) THEN
      IF ( ParEnv % PEs > 1 ) THEN
        nFold = ParallelReduction( nFold ); nFoldMiss = ParallelReduction( nFoldMiss ); nCon = ParallelReduction( nCon )
      END IF
      WRITE( Message, '(A,I0,A,I0,A,I0,A)' ) 'periodic columns folded: ', NINT(nFold), &
          ' slave-column entries moved to their masters (', NINT(nCon), ' constraint rows, all ranks); ', &
          NINT(nFoldMiss), ' not folded (a master missing from the row)'
      CALL Info( 'FSSSALinsolve', Message, Level=3 )
      foldReported = .TRUE.
    END IF
  END IF

  IF ( .NOT. Reported ) THEN
    ! totals over all ranks (the interface usually lies on a few ranks only)
    fsum = REAL( nfaces, dp )
    IF ( ParEnv % PEs > 1 ) THEN
      fsum = ParallelReduction( fsum )
      ftot = ParallelReduction( ftot )
      DO j = 1, 3
        dg(j) = ParallelReduction( dg(j) )
      END DO
      dg(8) = ParallelReduction( dg(8) )
      dg(4) = ParallelReduction( dg(4), 1 ); dg(6) = ParallelReduction( dg(6), 1 )
      dg(5) = ParallelReduction( dg(5), 2 ); dg(7) = ParallelReduction( dg(7), 2 )
    END IF
    WRITE( Message, '(A,I0,A,ES12.4,A,ES12.4)' ) 'shelf force on ', NINT(fsum), ' interface faces (all ranks), x component ', &
        ftot, '  (expected -rho_w g D^2/2 integrated: ', dg(3)
    CALL Info( 'FSSSALinsolve', Message, Level=3 )
    WRITE( Message, '(A,ES12.4,A,ES12.4,A,ES12.4,A,ES12.4,A,ES12.4,A,ES12.4)' ) 'interface x-area ', dg(1), &
        '  area-weighted H ', dg(2) / MAX( dg(1), 1.0_dp ), '  H min ', dg(4), '  max ', dg(5), '  at x ', dg(6), ' to ', dg(7)
    CALL Info( 'FSSSALinsolve', Message, Level=3 )
    Reported = .TRUE.
  END IF

CONTAINS

  ! the boundary elements of the periodic sides (the BCs with "Periodic BC" and their masters), node lists sorted
  SUBROUTINE sideFaces()
    INTEGER :: ib2, mb, tg, ne, kk, l2, nb, tags(2*Model % NumberOfBCs), ntg, srt(4)
    TYPE(Element_t), POINTER :: Be
    ntg = 0
    DO ib2 = 1, Model % NumberOfBCs
      IF ( .NOT. ListCheckPresent( Model % BCs(ib2) % Values, 'Periodic BC' ) ) CYCLE
      mb = ListGetInteger( Model % BCs(ib2) % Values, 'Periodic BC', Found )
      ntg = ntg + 1; tags(ntg) = Model % BCs(ib2) % Tag
      IF ( mb >= 1 .AND. mb <= Model % NumberOfBCs ) THEN
        ntg = ntg + 1; tags(ntg) = Model % BCs(mb) % Tag
      END IF
    END DO
    nb = Mesh % NumberOfBulkElements
    ALLOCATE( sfNode( Mesh % NumberOfNodes ) )
    sfNode = .FALSE.
    DO l2 = 1, 2
      nsf = 0
      DO kk = nb + 1, nb + Mesh % NumberOfBoundaryElements
        Be => Mesh % Elements(kk)
        IF ( .NOT. ASSOCIATED( Be % BoundaryInfo ) ) CYCLE
        tg = Be % BoundaryInfo % Constraint
        IF ( .NOT. ANY( tags(1:ntg) == tg ) ) CYCLE
        ne = Be % TYPE % NumberOfNodes
        IF ( ne < 3 .OR. ne > 4 ) CYCLE
        nsf = nsf + 1
        IF ( l2 == 2 ) THEN
          srt = 0
          srt(1:ne) = Be % NodeIndexes(1:ne)
          CALL isort4( srt )
          sfNodes(:, nsf) = srt
          sfNode( Be % NodeIndexes(1:ne) ) = .TRUE.
        END IF
      END DO
      IF ( l2 == 1 ) ALLOCATE( sfNodes(4, MAX(nsf, 1)) )
    END DO
    ne = nsf
    IF ( ParEnv % PEs > 1 ) ne = NINT( ParallelReduction( REAL( nsf, dp ) ) )
    WRITE( Message, '(A,I0,A,I0,A)' ) 'side faces by BC (all ranks): ', ne, ' boundary faces of ', ntg, &
        ' periodic side BCs'
    CALL Info( 'FSSSALinsolve', Message, Level=4 )
  END SUBROUTINE sideFaces

  ! a face (4 nodes; a triangle's 4th repeats) that is a side boundary element
  FUNCTION onSideFace( fnodes ) RESULT( on )
    INTEGER :: fnodes(4), srt(4), kk
    LOGICAL :: on
    on = .FALSE.
    IF ( .NOT. ALL( sfNode( fnodes ) ) ) RETURN
    srt = fnodes
    CALL isort4( srt )
    ! a repeated node (a degenerate quadrilateral: a triangle) -> 0, as the triangles' lists
    DO kk = 4, 2, -1
      IF ( srt(kk) == srt(kk-1) ) srt(kk) = 0
    END DO
    CALL isort4( srt )
    DO kk = 1, nsf
      IF ( ALL( sfNodes(:, kk) == srt ) ) THEN
        on = .TRUE.
        RETURN
      END IF
    END DO
  END FUNCTION onSideFace

  ! sort 4 integers, descending (zeros last)
  SUBROUTINE isort4( v )
    INTEGER :: v(4), a, b, tmp
    DO a = 1, 3
      DO b = a + 1, 4
        IF ( v(b) > v(a) ) THEN
          tmp = v(a); v(a) = v(b); v(b) = tmp
        END IF
      END DO
    END DO
  END SUBROUTINE isort4

  FUNCTION essNodeVal( v, i ) RESULT( val )
    TYPE(Variable_t), POINTER :: v
    INTEGER :: i
    REAL(KIND=dp) :: val
    INTEGER :: p
    val = 0.0_dp
    p = i
    IF ( ASSOCIATED( v % Perm ) ) THEN
      IF ( i > SIZE( v % Perm ) ) RETURN
      p = v % Perm(i)
    END IF
    IF ( p <= 0 .OR. p > SIZE( v % Values ) ) RETURN
    val = v % Values(p)
  END FUNCTION essNodeVal

  FUNCTION essCross( a1, a2 ) RESULT( cr )
    REAL(KIND=dp) :: a1(3), a2(3), cr(3)
    cr(1) = a1(2)*a2(3) - a1(3)*a2(2)
    cr(2) = a1(3)*a2(1) - a1(1)*a2(3)
    cr(3) = a1(1)*a2(2) - a1(2)*a2(1)
  END FUNCTION essCross
!------------------------------------------------------------------------------

  SUBROUTINE essDumpSystem()
    ALLOCATE( dpX(n), dpY(n), dpZ(n), dpSl(n), dpSh(n) )
    dpX = 0.0_dp; dpY = 0.0_dp; dpZ = 0.0_dp; dpSl = 0; dpSh = 0
    DO dpJ = 1, MIN( SIZE( Perm ), Mesh % NumberOfNodes )
      IF ( Perm(dpJ) <= 0 ) CYCLE
      DO dpD = 1, DOFs
        dpRow = DOFs * (Perm(dpJ) - 1) + dpD
        IF ( dpRow > n ) CYCLE
        dpX(dpRow) = Mesh % Nodes % x(dpJ); dpY(dpRow) = Mesh % Nodes % y(dpJ); dpZ(dpRow) = Mesh % Nodes % z(dpJ)
        IF ( ALLOCATED( pCnt ) ) THEN
          IF ( dpJ <= SIZE( pCnt ) ) THEN
            IF ( pCnt(dpJ) > 0 ) dpSl(dpRow) = 1
          END IF
        END IF
        IF ( ParEnv % PEs > 1 .AND. ASSOCIATED( Mesh % ParallelInfo % NeighbourList ) ) THEN
          IF ( ASSOCIATED( Mesh % ParallelInfo % NeighbourList(dpJ) % Neighbours ) ) THEN
            IF ( SIZE( Mesh % ParallelInfo % NeighbourList(dpJ) % Neighbours ) > 1 ) dpSh(dpRow) = 1
          END IF
        END IF
      END DO
    END DO
    WRITE( dpName, '(A,I0,A,I0,A)' ) 'stokes_rank', ParEnv % MyPE, '_', dpCount, '.bin'
    OPEN( NEWUNIT=dpU, FILE=TRIM(dpName), ACCESS='STREAM', FORM='UNFORMATTED', STATUS='REPLACE' )
    WRITE( dpU ) n, A % Rows(n+1) - 1, DOFs, msCall
    WRITE( dpU ) A % Rows(1:n+1), A % Cols(1:A % Rows(n+1)-1), A % Values(1:A % Rows(n+1)-1)
    WRITE( dpU ) b(1:n), x(1:n), dpX, dpY, dpZ, dpSl, dpSh
    CLOSE( dpU )
    WRITE( *, '(A,I0,A,A)' ) 'FSSSALinsolve: rank ', ParEnv % MyPE, ' wrote its Stokes system to ', TRIM(dpName)
    DEALLOCATE( dpX, dpY, dpZ, dpSl, dpSh )
  END SUBROUTINE essDumpSystem

  SUBROUTINE essDiagnostics()
    ! the rows' diagonals (local block; rows of nodes, momentum and continuity alike)
    dgNeg = 0; dgZero = 0; dgDomMin = HUGE(1.0_dp); dgXd = 0.0_dp
    DO dgI = 1, SIZE( Perm )
      IF ( Perm(dgI) <= 0 .OR. dgI > Mesh % NumberOfNodes ) CYCLE
      DO dgK = 1, DOFs
        dgL = DOFs * (Perm(dgI) - 1) + dgK
        IF ( dgL > A % NumberOfRows ) CYCLE
        dgA = A % Values( A % Diag(dgL) )
        IF ( dgA == 0.0_dp ) THEN
          dgZero = dgZero + 1; CYCLE
        END IF
        IF ( dgA < 0.0_dp ) dgNeg = dgNeg + 1
        dgOff = 0.0_dp
        DO dgT = A % Rows(dgL), A % Rows(dgL+1) - 1
          IF ( A % Cols(dgT) /= dgL ) dgOff = dgOff + ABS( A % Values(dgT) )
        END DO
        IF ( dgOff > 0.0_dp .AND. dgK < DOFs ) THEN       ! the momentum rows (the continuity row has no dominance)
          dgDom = ABS(dgA) / dgOff
          IF ( dgDom < dgDomMin ) THEN
            dgDomMin = dgDom
            dgXd = (/ Mesh % Nodes % x(dgI), Mesh % Nodes % y(dgI), Mesh % Nodes % z(dgI) /)
          END IF
        END IF
      END DO
    END DO
    ! the ILU factors this rank solved with (Elmer keeps the inverted pivot on the factor's diagonal)
    dgNd = 0; dgP3 = 0; dgP6 = 0; dgFlip = 0; dgPivMin = HUGE(1.0_dp); dgPivMax = 0.0_dp; dgIluNnz = 0; dgRep = 0
    dgImax = 0
    dgM => A                                   ! the matrix carrying this rank's factors (the inside matrix in parallel)
    IF ( ASSOCIATED( A % ParMatrix ) ) THEN
      IF ( ASSOCIATED( A % ParMatrix % SplittedMatrix ) ) THEN
        IF ( ASSOCIATED( A % ParMatrix % SplittedMatrix % InsideMatrix ) ) dgM => A % ParMatrix % SplittedMatrix % InsideMatrix
      END IF
    END IF
    IF ( ASSOCIATED( dgM ) ) THEN
      IF ( ASSOCIATED( dgM % ILUValues ) .AND. ASSOCIATED( dgM % ILUDiag ) ) THEN
        dgIluNnz = INT( SIZE( dgM % ILUValues ), 8 )
        DO dgI = 1, MIN( dgM % NumberOfRows, SIZE( dgM % ILUDiag ) )
          IF ( dgM % ILUDiag(dgI) <= 0 .OR. dgM % Diag(dgI) <= 0 ) CYCLE
          dgA = dgM % Values( dgM % Diag(dgI) )
          dgPiv = dgM % ILUValues( dgM % ILUDiag(dgI) )
          IF ( dgA == 0.0_dp .OR. dgPiv == 0.0_dp ) CYCLE
          IF ( dgPiv == 1.0_dp .AND. ABS(dgA) /= 1.0_dp ) dgRep = dgRep + 1   ! a near-zero pivot Elmer replaced by 1
          dgPiv = 1.0_dp / dgPiv
          dgNd = dgNd + 1
          IF ( dgPiv * dgA < 0.0_dp ) dgFlip = dgFlip + 1
          dgPiv = ABS(dgPiv) / ABS(dgA)
          dgPivMin = MIN( dgPivMin, dgPiv )
          IF ( dgPiv > dgPivMax ) THEN
            IF ( .NOT. essDecoupled( dgM, dgI ) ) THEN   ! decoupled rows (passive nodes) left out
              dgPivMax = dgPiv; dgImax = dgI
            END IF
          END IF
          IF ( dgPiv < 1.0e-3_dp ) dgP3 = dgP3 + 1
          IF ( dgPiv < 1.0e-6_dp ) dgP6 = dgP6 + 1
        END DO
      END IF
    END IF
    ! the elements: the thinnest layer and the flattest element (6-node wedges: nodes 1-3 below, 4-6 above)
    dgDzMin = HUGE(1.0_dp); dgAspMax = 0.0_dp; dgXz = 0.0_dp; dgXa = 0.0_dp
    DO dgT = 1, Solver % NumberOfActiveElements
      El => Mesh % Elements( Solver % ActiveElements(dgT) )
      IF ( El % TYPE % NumberOfNodes /= 6 ) CYCLE
      dgDz = ( SUM( Mesh % Nodes % z( El % NodeIndexes(4:6) ) ) - SUM( Mesh % Nodes % z( El % NodeIndexes(1:3) ) ) ) / 3.0_dp
      dgH = 0.0_dp
      DO dgK = 1, 3
        dgL = MOD( dgK, 3 ) + 1
        dgH = MAX( dgH, SQRT( ( Mesh % Nodes % x( El % NodeIndexes(dgK) ) - Mesh % Nodes % x( El % NodeIndexes(dgL) ) )**2 &
                            + ( Mesh % Nodes % y( El % NodeIndexes(dgK) ) - Mesh % Nodes % y( El % NodeIndexes(dgL) ) )**2 ) )
      END DO
      IF ( ABS(dgDz) < dgDzMin ) THEN
        dgDzMin = ABS(dgDz)
        dgXz = (/ SUM( Mesh % Nodes % x( El % NodeIndexes ) ), SUM( Mesh % Nodes % y( El % NodeIndexes ) ), &
                  SUM( Mesh % Nodes % z( El % NodeIndexes ) ) /) / 6.0_dp
      END IF
      dgAsp = dgH / MAX( ABS(dgDz), 1.0e-6_dp )
      IF ( dgAsp > dgAspMax ) THEN
        dgAspMax = dgAsp
        dgXa = (/ SUM( Mesh % Nodes % x( El % NodeIndexes ) ), SUM( Mesh % Nodes % y( El % NodeIndexes ) ), &
                  SUM( Mesh % Nodes % z( El % NodeIndexes ) ) /) / 6.0_dp
      END IF
    END DO
    dgSl = -1                                  ! the periodic slave nodes (known from the first solve on)
    IF ( ALLOCATED( pCnt ) ) dgSl = COUNT( pCnt > 0 )
    WRITE( *, '(A,I0,A,I0,A,I0,A,I0,A,I0,A,ES9.2,A,3F10.1,A,I0,A,ES9.2,A,I0,A,I0,A,I0,' // &
               'A,I0,A,I0,A,F8.2,A,3F10.1,A,ES9.2,A,3F10.1,A,ES9.2,A,I0)' ) &
        'Diagnostics: solve ', msCall, ' rank ', ParEnv % MyPE, ': slaves ', dgSl, &
        '; diagonals zero ', dgZero, ' negative ', dgNeg, '; weakest dominance ', dgDomMin, ' at ', dgXd, &
        '; ILU rows ', dgNd, ' smallest pivot/diag ', dgPivMin, ' below 1e-3 ', dgP3, ' below 1e-6 ', dgP6, &
        ' sign flips ', dgFlip, ' replaced ', dgRep, ' factor nnz ', dgIluNnz, '; thinnest layer (m) ', dgDzMin, ' at ', dgXz, &
        '; flattest element h/dz ', dgAspMax, ' at ', dgXa, &
        '; largest pivot/diag ', dgPivMax, '; rebuilt at the previous solve ', MERGE( 1, 0, dgPrevReb )
    IF ( dgPivMax > 1.0e3_dp .AND. dgImax > 0 ) CALL essWorstRow()
  END SUBROUTINE essDiagnostics

  ! a rank with a pivot over 1e3 x its diagonal: where that row is. The factor rows are those of the matrix the factors
  ! belong to (in parallel the inside matrix: this rank's owned rows, in order); mapped to the local row, its node and
  ! unknown. Printed: the unknown (1-3 velocity, 4 pressure), the node's x, y, z, whether it is a periodic slave, its
  ! GL Distance against the FS SSA cut, the local row's diagonal, entries and sum of |off-diagonals|, and how many
  ! of the node's elements (of this solver) are passive (a node beyond the cut) out of all.
  ! the largest |u_ii| / |a_ii| of this rank's current ILU factors against the matrix's current diagonal (Elmer keeps
  ! the inverted pivot on the factor's diagonal); 0 without factors. The matrix carrying the factors: in parallel
  ! the inside matrix
  ! a row whose only nonzero is its diagonal (32857: the worst rows were fully passive nodes, 1 entry, the factor's
  ! pivot 2e4-1e5 x the current diagonal: decoupled unknowns, harmless to the Krylov solve)
  LOGICAL FUNCTION essDecoupled( M, ii )
    TYPE(Matrix_t), POINTER :: M
    INTEGER :: ii, jj
    essDecoupled = .TRUE.
    DO jj = M % Rows(ii), M % Rows(ii+1) - 1
      IF ( M % Cols(jj) /= ii .AND. M % Values(jj) /= 0.0_dp ) THEN
        essDecoupled = .FALSE.; RETURN
      END IF
    END DO
  END FUNCTION essDecoupled

  FUNCTION essPivotRatio() RESULT( r )
    REAL(KIND=dp) :: r
    TYPE(Matrix_t), POINTER :: M
    INTEGER :: ii
    REAL(KIND=dp) :: aa, pp
    r = 0.0_dp
    M => A
    IF ( ASSOCIATED( A % ParMatrix ) ) THEN
      IF ( ASSOCIATED( A % ParMatrix % SplittedMatrix ) ) THEN
        IF ( ASSOCIATED( A % ParMatrix % SplittedMatrix % InsideMatrix ) ) M => A % ParMatrix % SplittedMatrix % InsideMatrix
      END IF
    END IF
    IF ( .NOT. ASSOCIATED( M ) ) RETURN
    IF ( .NOT. ( ASSOCIATED( M % ILUValues ) .AND. ASSOCIATED( M % ILUDiag ) .AND. ASSOCIATED( M % Diag ) ) ) RETURN
    DO ii = 1, MIN( M % NumberOfRows, SIZE( M % ILUDiag ), SIZE( M % Diag ) )
      IF ( M % ILUDiag(ii) <= 0 .OR. M % Diag(ii) <= 0 ) CYCLE
      IF ( M % ILUDiag(ii) > SIZE( M % ILUValues ) .OR. M % Diag(ii) > SIZE( M % Values ) ) CYCLE
      aa = M % Values( M % Diag(ii) )
      pp = M % ILUValues( M % ILUDiag(ii) )
      IF ( aa == 0.0_dp .OR. pp == 0.0_dp ) CYCLE
      IF ( essDecoupled( M, ii ) ) CYCLE         ! a row with only its diagonal (a passive node): no coupling to precondition
      r = MAX( r, ABS( 1.0_dp / pp ) / ABS( aa ) )
    END DO
  END FUNCTION essPivotRatio

  SUBROUTINE essWorstRow()
    INTEGER :: wr, wl, wo, wn, wk, wi, wsl, wel, wpa, wt, wj, wnz
    REAL(KIND=dp) :: wdg, woff, wd, wcut
    LOGICAL :: wFound, wPas
    TYPE(Variable_t), POINTER :: wdVar
    wl = 0
    IF ( ASSOCIATED( dgM, A ) ) THEN
      wl = dgImax
    ELSE IF ( ASSOCIATED( A % ParallelInfo ) ) THEN
      IF ( ASSOCIATED( A % ParallelInfo % NeighbourList ) ) THEN
        wo = 0
        DO wr = 1, A % NumberOfRows                     ! the dgImax-th row this rank owns
          IF ( .NOT. ASSOCIATED( A % ParallelInfo % NeighbourList(wr) % Neighbours ) ) CYCLE
          IF ( A % ParallelInfo % NeighbourList(wr) % Neighbours(1) /= ParEnv % MyPE ) CYCLE
          wo = wo + 1
          IF ( wo == dgImax ) THEN
            wl = wr; EXIT
          END IF
        END DO
      END IF
    END IF
    IF ( wl <= 0 ) THEN
      WRITE( *, '(A,I0,A,I0,A)' ) 'Diagnostics: worst row rank ', ParEnv % MyPE, ': factor row ', dgImax, &
          ' (not mapped to a local row)'
      RETURN
    END IF
    wk = MOD( wl - 1, DOFs ) + 1
    wn = 0
    DO wi = 1, MIN( SIZE( Perm ), Mesh % NumberOfNodes )
      IF ( Perm(wi) == ( wl - 1 ) / DOFs + 1 ) THEN
        wn = wi; EXIT
      END IF
    END DO
    wdg = A % Values( A % Diag(wl) ); woff = 0.0_dp; wnz = 0
    DO wr = A % Rows(wl), A % Rows(wl+1) - 1
      IF ( A % Values(wr) /= 0.0_dp ) wnz = wnz + 1
      IF ( A % Cols(wr) /= wl ) woff = woff + ABS( A % Values(wr) )
    END DO
    wsl = 0; wd = -1.0_dp; wel = 0; wpa = 0
    wcut = ListGetConstReal( Solver % Values, 'FS SSA Distance', wFound )
    IF ( .NOT. wFound ) wcut = -1.0_dp
    wdVar => VariableGet( Mesh % Variables, 'GL Distance' )
    IF ( wn > 0 ) THEN
      IF ( ALLOCATED( pCnt ) ) THEN
        IF ( wn <= SIZE( pCnt ) ) wsl = MERGE( 1, 0, pCnt(wn) > 0 )
      END IF
      IF ( ASSOCIATED( wdVar ) ) wd = essNodeVal( wdVar, wn )
      DO wt = 1, Solver % NumberOfActiveElements      ! the node's elements, and how many are passive
        El => Mesh % Elements( Solver % ActiveElements(wt) )
        IF ( .NOT. ANY( El % NodeIndexes(1:El % TYPE % NumberOfNodes) == wn ) ) CYCLE
        wel = wel + 1
        wPas = .FALSE.
        IF ( ASSOCIATED( wdVar ) .AND. wcut > 0.0_dp ) THEN
          DO wj = 1, El % TYPE % NumberOfNodes
            IF ( essNodeVal( wdVar, El % NodeIndexes(wj) ) > wcut ) wPas = .TRUE.
          END DO
        END IF
        IF ( wPas ) wpa = wpa + 1
      END DO
      WRITE( *, '(A,I0,A,ES9.2,A,I0,A,3F11.1,A,I0,A,F9.1,A,F9.1,A,ES10.3,A,I0,A,ES10.3,A,I0,A,I0)' ) &
          'Diagnostics: worst row rank ', ParEnv % MyPE, ': pivot/diag ', dgPivMax, ' unknown ', wk, ' at node (m) ', &
          Mesh % Nodes % x(wn), Mesh % Nodes % y(wn), Mesh % Nodes % z(wn), ' periodic slave ', wsl, &
          ' GL distance ', wd, ' (cut ', wcut, '); row diagonal ', wdg, ' entries ', wnz, ' sum |off| ', woff, &
          '; elements passive ', wpa, ' of ', wel
    ELSE
      WRITE( *, '(A,I0,A,I0,A,I0)' ) 'Diagnostics: worst row rank ', ParEnv % MyPE, ': local row ', wl, &
          ' unknown ', wk
    END IF
  END SUBROUTINE essWorstRow

  ! the position of column c in row r of A (0: not in the pattern)
  INTEGER FUNCTION rowPos( r, c )
    INTEGER :: r, c, q
    rowPos = 0
    DO q = A % Rows(r), A % Rows(r+1) - 1
      IF ( A % Cols(q) == c ) THEN
        rowPos = q
        RETURN
      END IF
    END DO
  END FUNCTION rowPos

  ! drop a matrix's ILU factors and fill pattern (the pattern arrays only where they are not the matrix's own)
  SUBROUTINE FreeILU( M )
    TYPE(Matrix_t), POINTER :: M
    IF ( ASSOCIATED( M % ILUValues ) ) DEALLOCATE( M % ILUValues )
    NULLIFY( M % ILUValues )
    IF ( ASSOCIATED( M % ILURows ) ) THEN
      IF ( .NOT. ASSOCIATED( M % ILURows, M % Rows ) ) DEALLOCATE( M % ILURows )
    END IF
    NULLIFY( M % ILURows )
    IF ( ASSOCIATED( M % ILUCols ) ) THEN
      IF ( .NOT. ASSOCIATED( M % ILUCols, M % Cols ) ) DEALLOCATE( M % ILUCols )
    END IF
    NULLIFY( M % ILUCols )
    IF ( ASSOCIATED( M % ILUDiag ) ) THEN
      IF ( .NOT. ASSOCIATED( M % ILUDiag, M % Diag ) ) DEALLOCATE( M % ILUDiag )
    END IF
    NULLIFY( M % ILUDiag )
  END SUBROUTINE FreeILU
END FUNCTION FSSSALinsolve
!------------------------------------------------------------------------------


!------------------------------------------------------------------------------
! FSSSAShelf: the shelf beyond ESS's moving full-Stokes region ([elmer] fs_ssa_km with fs_ssa_shelf = "ssa") by the
! shallow-shelf approximation, every time step before Stokes. Active on the base of the ice (the "interface" body:
! its boundary elements are the solver's elements), 2 DOFs ("SSA Velocity").
!
! The SSA domain: the base faces of the passive ice (a face with a node more than "FS SSA Distance" from the
! grounding line, as the passive Stokes elements). Its nodes that also belong to a face of the full-Stokes region
! (the interface) take the depth-averaged full-Stokes velocity of their column (Dirichlet; the last Stokes solution,
! so lagged by a time step); every other base node outside the domain too (unused). With walls ("FS SSA Walls",
! free-slip sides) v = 0 on the side nodes. Linear viscous ice (constant viscosity mu, "FS SSA Viscosity", as the
! templates' Newtonian ice), floating, no friction:
!     div( mu H [ 2 (2 u_x + v_y), u_y + v_x ; u_y + v_x, 2 (u_x + 2 v_y) ] ) = rho_i g H grad s,
! with the floating ice's driving stress written as grad P, P = rho_i g (1 - rho_i/rho_w) H^2 / 2, and integrated by
! parts: the calving front's sea-water condition is then natural (no front term), on any front shape.
!
! Before the solve the passive columns are put back in flotation (base -rho_i/rho_w H, surface (1 - rho_i/rho_w) H,
! thickness kept: nothing else holds them there, Stokes being passive). After it, the passive columns' nodes get
! the SSA velocity as plug flow in "Flow Solution", which Elmer keeps fixed on passive nodes: the free surfaces
! advect the passive shelf with it, and ice that becomes active again starts from it. The vertical velocity:
! w = w_b - (z - z_b) div(u) (incompressible; the thickness then changes as dH/dt = a - div(u H)) with
! w_b = u . grad(z_b) + (rho_i/rho_w) div(u H) (the base takes its floating share of the dynamic change), the
! pressure cryostatic plus the SSA's vertical normal stress, p = rho_i g (z_s - z) - 2 mu div(u).
! "SSA Strain" (exported, 4 DOFs on the base nodes: e_xx, e_yy, e_xy and 1 where defined) is the nodal average of
! the SSA strain rate over the domain's faces: FSSSALinsolve's interface stress ("FS SSA Shelf Stress").
!
! Columns: Elmer's internal extrusion numbers the nodes layer by layer (node i in column mod(i-1, nodes per layer)+1);
! the ice of a column runs from the layer of the Zb nodes to that of the Zs nodes; whole columns are on one rank.
! Solver section:
!   Procedure = File "GLDistance" "FSSSAShelf"     Variable = -dofs 2 "SSA Velocity"
!   Exported Variable 1 = -dofs 4 "SSA Strain"
!   FS SSA Distance = Real (m)    FS SSA Viscosity = Real    FS SSA Walls = Logical (default True)
!   Linear System Solver = Direct ...
!------------------------------------------------------------------------------
SUBROUTINE FSSSAShelf( Model, Solver, dt, Transient )
  USE DefUtils
  USE FSSSAShared
  USE MeshBasics, ONLY : CommunicateParallelSystemTag
  USE ParallelUtils, ONLY : ParallelReduction, ParallelSumNodalVector
  IMPLICIT NONE
  TYPE(Model_t) :: Model
  TYPE(Solver_t) :: Solver
  REAL(KIND=dp) :: dt
  LOGICAL :: Transient

  TYPE(Mesh_t), POINTER :: Mesh
  TYPE(Element_t), POINTER :: El
  TYPE(ValueList_t), POINTER :: Params
  TYPE(Variable_t), POINTER :: dVar, zbVar, zsVar, fVar, gmVar, eVar
  TYPE(Matrix_t), POINTER :: A
  TYPE(ParallelInfo_t), POINTER :: parInfo
  TYPE(Nodes_t), SAVE :: Nodes
  TYPE(GaussIntegrationPoints_t) :: IP
  INTEGER, POINTER :: sPerm(:), fPerm(:)
  INTEGER, POINTER, SAVE :: idPerm(:) => NULL()
  INTEGER :: nn, nlev, nbl, Lb, Lt, i, j, k, t, n, p, q, lc, L, ib, it, nd, ninner, ndir, nmax, fd
  INTEGER, ALLOCATABLE :: tagS(:), tagA(:)
  LOGICAL, ALLOCATABLE :: inner(:), elS(:)
  REAL(KIND=dp), ALLOCATABLE :: Hc(:), ubar(:), vbar(:), zbc(:), STIFF(:,:), FORCE(:), Basis(:), dBasisdx(:,:)
  REAL(KIND=dp), ALLOCATABLE :: nodal(:,:), wsum(:)
  REAL(KIND=dp) :: Dcut, mu, rhoi, rhow, g, r, detJ, Hg, Pg, ymin, ymax, tolw, wq, uq(2), dux(2), duy(2), &
      dzb(2), ar, zb, zs, H, divu, wb, su, sv, umax, Norm, relax, dhh(2), umaxL, xm, ym, zsl
  LOGICAL :: Found, walls, stat, ssaEl
  ! "SSA Periodic Angle" (radians): a sector -pa/2 .. +pa/2 about the x-axis with rotational periodic sides. Elmer
  ! ties the periodic SSA velocity component by component, so each slave node (side 2, +pa/2) is solved in its own
  ! frame rotated by pa (u = Q u~, Q the rotation by pa): the tie u~_slave = u_master is then u_slave = Q u_master
  REAL(KIND=dp) :: paS, cQ, sQ, t1, t2
  LOGICAL, ALLOCATABLE :: slv(:)
  INTEGER :: pr
  CHARACTER(*), PARAMETER :: Caller = 'FSSSAShelf'
!------------------------------------------------------------------------------
  Mesh => Solver % Mesh
  Params => GetSolverParams()
  sPerm => Solver % Variable % Perm
  nn = Mesh % NumberOfNodes
  fd = Solver % Variable % DOFs
  IF ( fd /= 2 ) CALL Fatal( Caller, 'the variable needs 2 DOFs (SSA Velocity 1, 2)' )

  Dcut = ListGetConstReal( Params, 'FS SSA Distance', UnFoundFatal=.TRUE. )
  mu = ListGetConstReal( Params, 'FS SSA Viscosity', UnFoundFatal=.TRUE. )
  walls = ListGetLogical( Params, 'FS SSA Walls', Found )
  IF ( .NOT. Found ) walls = .TRUE.
  rhoi = ListGetConstReal( Model % Constants, 'Ice Density' )
  rhow = ListGetConstReal( Model % Constants, 'Water Density' )
  g = ListGetConstReal( Model % Constants, 'Gravity Norm' )
  r = rhoi / rhow
  ! sea level (the constants' "Sea Level": ESS sea_level_param, possibly a function of time, so ListGetCReal): the
  ! passive columns are floated about it
  zsl = ListGetCReal( Model % Constants, 'Sea Level', Found )
  IF ( .NOT. Found ) zsl = 0.0_dp

  dVar => VariableGet( Mesh % Variables, 'GL Distance' )
  zbVar => VariableGet( Mesh % Variables, 'Zb' )
  zsVar => VariableGet( Mesh % Variables, 'Zs' )
  fVar => VariableGet( Mesh % Variables, 'Flow Solution' )
  gmVar => VariableGet( Mesh % Variables, 'GroundedMask' )
  eVar => VariableGet( Mesh % Variables, 'SSA Strain' )
  IF ( .NOT. ( ASSOCIATED(dVar) .AND. ASSOCIATED(zbVar) .AND. ASSOCIATED(zsVar) .AND. ASSOCIATED(fVar) ) ) &
      CALL Fatal( Caller, 'needs the variables GL Distance, Zb, Zs and Flow Solution' )
  fPerm => fVar % Perm

  nlev = ListGetInteger( Model % Simulation, 'Extruded Mesh Levels', Found )
  IF ( .NOT. Found .OR. nlev < 2 .OR. MOD(nn, MAX(nlev,1)) /= 0 ) CALL Fatal( Caller, 'Extruded Mesh Levels unknown' )
  nbl = nn / nlev
  ! the layers of the ice base and surface
  Lb = 0; Lt = 0
  DO i = 1, nn
    IF ( Lb == 0 .AND. essPerm( zbVar, i ) > 0 ) Lb = (i-1) / nbl + 1
    IF ( Lt == 0 .AND. essPerm( zsVar, i ) > 0 ) Lt = (i-1) / nbl + 1
    IF ( Lb > 0 .AND. Lt > 0 ) EXIT
  END DO
  IF ( Lb == 0 .OR. Lt <= Lb ) CALL Fatal( Caller, 'no ice columns (Zb / Zs layers) on this partition' )

  IF ( .NOT. ASSOCIATED( idPerm ) ) THEN
    ALLOCATE( idPerm(nn) )
    DO i = 1, nn
      idPerm(i) = i
    END DO
  END IF

  ! the SSA faces (a node beyond the distance) and the nodes of full-Stokes faces, exchanged between ranks
  ALLOCATE( tagS(nn), tagA(nn), elS(Solver % NumberOfActiveElements) )
  tagS = 0; tagA = 0
  DO t = 1, Solver % NumberOfActiveElements
    El => Mesh % Elements( Solver % ActiveElements(t) )
    n = El % TYPE % NumberOfNodes
    ssaEl = .FALSE.
    DO j = 1, n
      IF ( essVal( dVar, El % NodeIndexes(j) ) > Dcut ) ssaEl = .TRUE.
    END DO
    elS(t) = ssaEl
    IF ( ssaEl ) THEN
      tagS( El % NodeIndexes(1:n) ) = 1
    ELSE
      tagA( El % NodeIndexes(1:n) ) = 1
    END IF
  END DO
  IF ( ParEnv % PEs > 1 ) THEN
    parInfo => Mesh % ParallelInfo
    CALL CommunicateParallelSystemTag( parInfo, Itag=tagS, ParOper=2 )
    CALL CommunicateParallelSystemTag( parInfo, Itag=tagA, ParOper=2 )
  END IF

  ! per column: interior of the SSA domain; thickness (passive columns floated first); depth-averaged Stokes velocity
  ALLOCATE( inner(nbl), Hc(nbl), ubar(nbl), vbar(nbl), zbc(nbl) )
  inner = .FALSE.; Hc = 0.0_dp; ubar = 0.0_dp; vbar = 0.0_dp; zbc = 0.0_dp
  ninner = 0
  DO lc = 1, nbl
    ib = (Lb-1)*nbl + lc
    it = (Lt-1)*nbl + lc
    IF ( essPerm( zbVar, ib ) <= 0 .OR. essPerm( zsVar, it ) <= 0 ) CYCLE
    zb = zbVar % Values( essPerm( zbVar, ib ) )
    zs = zsVar % Values( essPerm( zsVar, it ) )
    H = zs - zb
    inner(lc) = ( tagS(ib) > 0 .AND. tagA(ib) == 0 )
    IF ( inner(lc) .AND. ASSOCIATED( gmVar ) ) THEN
      IF ( essVal( gmVar, ib ) >= -0.5_dp ) inner(lc) = .FALSE.     ! grounded: never (distance 0)
    END IF
    IF ( inner(lc) ) THEN
      zb = zsl - r * H
      zbVar % Values( essPerm( zbVar, ib ) ) = zb
      zsVar % Values( essPerm( zsVar, it ) ) = zsl + (1.0_dp - r) * H
      ! the free-surface solvers step from their PrevValues, which Elmer copied from Values at the start of the time
      ! step, before this (a Before Timestep solver) ran: floated in Values only, the float was undone by the next
      ! free-surface solve, and the shelf drifted off flotation by (r a - dsl/dt) per year of age since it left the
      ! full-Stokes strip (65 m at the front after 500 yr with 10x accumulation)
      IF ( ASSOCIATED( zbVar % PrevValues ) ) zbVar % PrevValues( essPerm( zbVar, ib ), 1 ) = zb
      IF ( ASSOCIATED( zsVar % PrevValues ) ) zsVar % PrevValues( essPerm( zsVar, it ), 1 ) = zsl + (1.0_dp - r) * H
      ninner = ninner + 1
    END IF
    Hc(lc) = H
    zbc(lc) = zb
    ! depth average of the full-Stokes velocity (layers equally spaced: the trapezoidal rule)
    su = 0.0_dp; sv = 0.0_dp
    DO L = Lb, Lt
      i = (L-1)*nbl + lc
      q = 0
      IF ( i <= SIZE(fPerm) ) q = fPerm(i)
      IF ( q <= 0 ) CYCLE
      wq = 1.0_dp
      IF ( L == Lb .OR. L == Lt ) wq = 0.5_dp
      su = su + wq * fVar % Values( fVar % DOFs*(q-1) + 1 )
      sv = sv + wq * fVar % Values( fVar % DOFs*(q-1) + 2 )
    END DO
    ubar(lc) = su / REAL( Lt - Lb, dp )
    vbar(lc) = sv / REAL( Lt - Lb, dp )
  END DO

  ! the sides (walls: v = 0 there)
  ymin = MINVAL( Mesh % Nodes % y(1:nn) ); ymax = MAXVAL( Mesh % Nodes % y(1:nn) )
  IF ( ParEnv % PEs > 1 ) THEN
    ymin = ParallelReduction( ymin, 1 ); ymax = ParallelReduction( ymax, 2 )
  END IF
  tolw = 1.0e-6_dp * MAX( ymax - ymin, 1.0_dp )

  paS = ListGetConstReal( Params, 'SSA Periodic Angle', Found )
  IF ( .NOT. Found ) paS = 0.0_dp
  cQ = COS( paS ); sQ = SIN( paS )
  ALLOCATE( slv(nn) )
  slv = .FALSE.
  IF ( paS > 0.0_dp .AND. ListGetLogical( Params, 'SSA Side Nodes By Projector', Found ) ) THEN
    ! a cut sector (jagged sides, not at one angle): the slaves of Elmer's periodic projector of the SSA velocity
    DO ib = 1, Model % NumberOfBCs
      IF ( .NOT. ListGetLogical( Model % BCs(ib) % Values, 'Periodic BC SSA Velocity 1', Found ) ) CYCLE
      A => Model % BCs(ib) % PMatrix
      IF ( .NOT. ASSOCIATED( A ) ) CYCLE
      DO i = 1, A % NumberOfRows
        k = A % InvPerm(i)
        IF ( k >= 1 .AND. k <= nn ) slv(k) = .TRUE.
      END DO
    END DO
  ELSE IF ( paS > 0.0_dp ) THEN
    DO i = 1, nn
      slv(i) = ABS( ATAN2( Mesh % Nodes % y(i), Mesh % Nodes % x(i) ) - 0.5_dp * paS ) < 1.0e-7_dp
    END DO
  END IF

  ! assembly over the SSA faces (the face projected onto the horizontal plane)
  nmax = Model % MaxElementNodes
  ALLOCATE( STIFF(2*nmax,2*nmax), FORCE(2*nmax), Basis(nmax), dBasisdx(nmax,3) )
  IF ( .NOT. ASSOCIATED( Nodes % x ) ) ALLOCATE( Nodes % x(nmax), Nodes % y(nmax), Nodes % z(nmax) )
  CALL DefaultInitialize()
  DO t = 1, Solver % NumberOfActiveElements
    IF ( .NOT. elS(t) ) CYCLE
    El => GetActiveElement(t)
    n = GetElementNOFNodes()
    Nodes % x(1:n) = Mesh % Nodes % x( El % NodeIndexes(1:n) )
    Nodes % y(1:n) = Mesh % Nodes % y( El % NodeIndexes(1:n) )
    Nodes % z(1:n) = 0.0_dp
    STIFF = 0.0_dp; FORCE = 0.0_dp
    IP = GaussPoints( El )
    DO k = 1, IP % n
      stat = ElementInfo( El, Nodes, IP % U(k), IP % V(k), IP % W(k), detJ, Basis, dBasisdx )
      Hg = 0.0_dp
      DO p = 1, n
        Hg = Hg + Basis(p) * Hc( MOD( El % NodeIndexes(p)-1, nbl ) + 1 )
      END DO
      Hg = MAX( Hg, 1.0_dp )
      Pg = 0.5_dp * rhoi * g * (1.0_dp - r) * Hg**2
      wq = IP % s(k) * detJ
      DO p = 1, n
        DO q = 1, n
          STIFF(2*p-1,2*q-1) = STIFF(2*p-1,2*q-1) + wq * mu * Hg * &
              ( 4.0_dp*dBasisdx(p,1)*dBasisdx(q,1) + dBasisdx(p,2)*dBasisdx(q,2) )
          STIFF(2*p-1,2*q) = STIFF(2*p-1,2*q) + wq * mu * Hg * &
              ( 2.0_dp*dBasisdx(p,1)*dBasisdx(q,2) + dBasisdx(p,2)*dBasisdx(q,1) )
          STIFF(2*p,2*q-1) = STIFF(2*p,2*q-1) + wq * mu * Hg * &
              ( dBasisdx(p,1)*dBasisdx(q,2) + 2.0_dp*dBasisdx(p,2)*dBasisdx(q,1) )
          STIFF(2*p,2*q) = STIFF(2*p,2*q) + wq * mu * Hg * &
              ( dBasisdx(p,1)*dBasisdx(q,1) + 4.0_dp*dBasisdx(p,2)*dBasisdx(q,2) )
        END DO
        FORCE(2*p-1) = FORCE(2*p-1) + wq * Pg * dBasisdx(p,1)
        FORCE(2*p) = FORCE(2*p) + wq * Pg * dBasisdx(p,2)
      END DO
    END DO
    DO p = 1, n                       ! slave nodes in their rotated frames: K <- T^T K T, F <- T^T F
      IF ( .NOT. slv( El % NodeIndexes(p) ) ) CYCLE
      pr = 2*p - 1
      DO k = 1, 2*n
        t1 = STIFF(k,pr); t2 = STIFF(k,pr+1)
        STIFF(k,pr) = cQ * t1 + sQ * t2; STIFF(k,pr+1) = -sQ * t1 + cQ * t2
      END DO
      DO k = 1, 2*n
        t1 = STIFF(pr,k); t2 = STIFF(pr+1,k)
        STIFF(pr,k) = cQ * t1 + sQ * t2; STIFF(pr+1,k) = -sQ * t1 + cQ * t2
      END DO
      t1 = FORCE(pr); t2 = FORCE(pr+1)
      FORCE(pr) = cQ * t1 + sQ * t2; FORCE(pr+1) = -sQ * t1 + cQ * t2
    END DO
    CALL DefaultUpdateEquations( STIFF(1:2*n,1:2*n), FORCE(1:2*n) )
  END DO
  CALL DefaultFinishBulkAssembly()
  CALL DefaultFinishAssembly()

  ! Dirichlet: the depth-averaged Stokes velocity outside the SSA interior, v = 0 on the walls
  A => Solver % Matrix
  ndir = 0
  DO i = 1, MIN( nn, SIZE(sPerm) )
    q = sPerm(i)
    IF ( q <= 0 ) CYCLE
    lc = MOD( i-1, nbl ) + 1
    IF ( .NOT. inner(lc) ) THEN
      IF ( slv(i) ) THEN              ! in the slave's rotated frame: u~ = Q^T u
        CALL UpdateDirichletDof( A, 2*(q-1)+1, cQ * ubar(lc) + sQ * vbar(lc) )
        CALL UpdateDirichletDof( A, 2*(q-1)+2, -sQ * ubar(lc) + cQ * vbar(lc) )
      ELSE
        CALL UpdateDirichletDof( A, 2*(q-1)+1, ubar(lc) )
        CALL UpdateDirichletDof( A, 2*(q-1)+2, vbar(lc) )
      END IF
      ndir = ndir + 1
    ELSE IF ( walls .AND. ( ABS( Mesh % Nodes % y(i) - ymin ) < tolw .OR. ABS( Mesh % Nodes % y(i) - ymax ) < tolw ) ) THEN
      CALL UpdateDirichletDof( A, 2*(q-1)+2, 0.0_dp )
    END IF
  END DO
  CALL DefaultDirichletBCs()
  Norm = DefaultSolve()
  IF ( paS > 0.0_dp ) THEN          ! the slaves back to x, y: u = Q u~
    DO i = 1, MIN( nn, SIZE(sPerm) )
      q = sPerm(i)
      IF ( q <= 0 .OR. .NOT. slv(i) ) CYCLE
      t1 = Solver % Variable % Values( 2*(q-1)+1 ); t2 = Solver % Variable % Values( 2*(q-1)+2 )
      Solver % Variable % Values( 2*(q-1)+1 ) = cQ * t1 - sQ * t2
      Solver % Variable % Values( 2*(q-1)+2 ) = sQ * t1 + cQ * t2
    END DO
  END IF

  ! nodal averages over the SSA faces: the strain rate, div(u) and grad(z_b) (area weighted), summed over ranks
  ALLOCATE( nodal(nn,9) )
  nodal = 0.0_dp
  DO t = 1, Solver % NumberOfActiveElements
    IF ( .NOT. elS(t) ) CYCLE
    El => Mesh % Elements( Solver % ActiveElements(t) )
    n = El % TYPE % NumberOfNodes
    Nodes % x(1:n) = Mesh % Nodes % x( El % NodeIndexes(1:n) )
    Nodes % y(1:n) = Mesh % Nodes % y( El % NodeIndexes(1:n) )
    Nodes % z(1:n) = 0.0_dp
    IP = GaussPoints( El )
    ar = 0.0_dp; dux = 0.0_dp; duy = 0.0_dp; dzb = 0.0_dp; dhh = 0.0_dp
    DO k = 1, IP % n
      stat = ElementInfo( El, Nodes, IP % U(k), IP % V(k), IP % W(k), detJ, Basis, dBasisdx )
      wq = IP % s(k) * detJ
      ar = ar + wq
      DO p = 1, n
        nd = El % NodeIndexes(p)
        q = sPerm(nd)
        IF ( q <= 0 ) CYCLE
        uq(1) = Solver % Variable % Values( 2*(q-1)+1 )
        uq(2) = Solver % Variable % Values( 2*(q-1)+2 )
        dux = dux + wq * uq * dBasisdx(p,1)        ! (u_x, v_x)
        duy = duy + wq * uq * dBasisdx(p,2)        ! (u_y, v_y)
        dzb(1) = dzb(1) + wq * zbc( MOD(nd-1, nbl) + 1 ) * dBasisdx(p,1)
        dzb(2) = dzb(2) + wq * zbc( MOD(nd-1, nbl) + 1 ) * dBasisdx(p,2)
        dhh(1) = dhh(1) + wq * Hc( MOD(nd-1, nbl) + 1 ) * dBasisdx(p,1)
        dhh(2) = dhh(2) + wq * Hc( MOD(nd-1, nbl) + 1 ) * dBasisdx(p,2)
      END DO
    END DO
    IF ( ar <= 0.0_dp ) CYCLE
    DO p = 1, n
      nd = El % NodeIndexes(p)
      nodal(nd,1) = nodal(nd,1) + dux(1)                       ! e_xx * area
      nodal(nd,2) = nodal(nd,2) + duy(2)                       ! e_yy * area
      nodal(nd,3) = nodal(nd,3) + 0.5_dp * ( duy(1) + dux(2) ) ! e_xy * area
      nodal(nd,4) = nodal(nd,4) + dux(1) + duy(2)              ! div u * area
      nodal(nd,5) = nodal(nd,5) + dzb(1)
      nodal(nd,6) = nodal(nd,6) + dzb(2)
      nodal(nd,7) = nodal(nd,7) + ar
      nodal(nd,8) = nodal(nd,8) + dhh(1)
      nodal(nd,9) = nodal(nd,9) + dhh(2)
    END DO
  END DO
  IF ( ParEnv % PEs > 1 ) THEN
    DO k = 1, 9
      CALL ParallelSumNodalVector( Mesh, nodal(:,k), idPerm, Solver % Matrix )
    END DO
  END IF
  DO i = 1, nn
    IF ( nodal(i,7) > 0.0_dp ) THEN
      nodal(i,1:6) = nodal(i,1:6) / nodal(i,7)
      nodal(i,8:9) = nodal(i,8:9) / nodal(i,7)
    END IF
  END DO
  ! the strain rate for the interface stress, relaxed in time ("FS SSA Stress Relaxation" w, default 0.25:
  ! e = e_previous + w (e_SSA - e_previous) where the node had one). The coupling is explicit (the SSA's inflow is the
  ! last Stokes velocity, Stokes' interface stress the SSA's strain rate) with about equally stiff ice on both sides,
  ! so unrelaxed an error is carried over undamped: over decades it grew from the interface (ice piling up there,
  ! then a blow-up after 20-40 yr). With w = 0.25 it is halved every step (100 yr periodic wavy test: stable).
  relax = ListGetConstReal( Params, 'FS SSA Stress Relaxation', Found )
  IF ( .NOT. Found ) relax = 0.25_dp
  IF ( ASSOCIATED( eVar ) ) THEN
    DO i = 1, MIN( nn, SIZE(eVar % Perm) )
      q = eVar % Perm(i)
      IF ( q <= 0 ) CYCLE
      j = eVar % DOFs*(q-1)
      IF ( eVar % DOFs >= 4 .AND. eVar % Values(j+4) > 0.5_dp .AND. nodal(i,7) > 0.0_dp ) THEN
        eVar % Values(j+1:j+3) = eVar % Values(j+1:j+3) + relax * ( nodal(i,1:3) - eVar % Values(j+1:j+3) )
      ELSE
        eVar % Values(j+1:j+3) = nodal(i,1:3)
      END IF
      IF ( eVar % DOFs >= 4 ) eVar % Values(j+4) = MERGE( 1.0_dp, 0.0_dp, nodal(i,7) > 0.0_dp )
    END DO
  END IF

  ! the passive columns: plug flow from the SSA solution in Flow Solution (Elmer keeps it on passive nodes, but in
  ! the normal-tangential frame on the base nodes: FSSSAAfterLinsolve writes it back after every Stokes solve)
  umax = 0.0_dp
  xm = -HUGE(1.0_dp); ym = -HUGE(1.0_dp)
  IF ( ALLOCATED( plugIdx ) ) DEALLOCATE( plugIdx, plugVal )
  ALLOCATE( plugIdx( MAX( 1, COUNT(inner) * (Lt-Lb+1) * fVar % DOFs ) ) )
  ALLOCATE( plugVal( SIZE(plugIdx) ) )
  nplug = 0
  DO lc = 1, nbl
    IF ( .NOT. inner(lc) ) CYCLE
    ib = (Lb-1)*nbl + lc
    it = (Lt-1)*nbl + lc
    q = sPerm(ib)
    IF ( q <= 0 ) CYCLE
    uq(1) = Solver % Variable % Values( 2*(q-1)+1 )
    uq(2) = Solver % Variable % Values( 2*(q-1)+2 )
    IF ( SQRT( SUM( uq**2 ) ) > umax ) THEN       ! where (for the log: a spike's position)
      xm = Mesh % Nodes % x(ib); ym = Mesh % Nodes % y(ib)
    END IF
    umax = MAX( umax, SQRT( SUM( uq**2 ) ) )
    divu = nodal(ib,4)
    ! the base takes its floating share of the dynamic thickness change: dz_b/dt = r div(u H) (the surface the rest
    ! and the accumulation). With w_b = u . grad(z_b) alone the surface took all of it, thin ice near the interface
    ! reached the Min Zs limit within a step and the clamp added ice (4 m too thick 15 km out after 80 yr)
    wb = uq(1) * nodal(ib,5) + uq(2) * nodal(ib,6) &
        + r * ( Hc(lc) * divu + uq(1) * nodal(ib,8) + uq(2) * nodal(ib,9) )
    DO L = Lb, Lt
      i = (L-1)*nbl + lc
      k = 0
      IF ( i <= SIZE(fPerm) ) k = fPerm(i)
      IF ( k <= 0 ) CYCLE
      j = fVar % DOFs * (k-1)
      fVar % Values( j+1 ) = uq(1)
      fVar % Values( j+2 ) = uq(2)
      fVar % Values( j+3 ) = wb - ( Mesh % Nodes % z(i) - Mesh % Nodes % z(ib) ) * divu
      IF ( fVar % DOFs >= 4 ) fVar % Values( j+4 ) = rhoi * g * ( Mesh % Nodes % z(it) - Mesh % Nodes % z(i) ) &
          - 2.0_dp * mu * divu
      DO p = 1, fVar % DOFs
        nplug = nplug + 1
        plugIdx(nplug) = j + p
        plugVal(nplug) = fVar % Values( j+p )
      END DO
    END DO
  END DO
  IF ( ParEnv % PEs > 1 ) THEN
    su = ParallelReduction( REAL( ninner, dp ) )
    umaxL = umax
    umax = ParallelReduction( umax, 2 )
    IF ( umaxL < umax ) THEN
      xm = -HUGE(1.0_dp); ym = -HUGE(1.0_dp)
    END IF
    xm = ParallelReduction( xm, 2 ); ym = ParallelReduction( ym, 2 )
  ELSE
    su = REAL( ninner, dp )
  END IF
  WRITE( Message, '(A,I0,A,ES11.4,A,F9.2,A,F7.2,A)' ) 'shelf columns by SSA (floated, plug flow): ', NINT(su), &
      ', largest SSA speed ', umax, ' m/a at x ', xm / 1.0e3_dp, ' km, y ', ym / 1.0e3_dp, ' km'
  CALL Info( Caller, Message, Level=3 )

CONTAINS

  FUNCTION essPerm( v, i ) RESULT( p )
    TYPE(Variable_t), POINTER :: v
    INTEGER :: i, p
    p = i
    IF ( ASSOCIATED( v % Perm ) ) THEN
      p = 0
      IF ( i <= SIZE( v % Perm ) ) p = v % Perm(i)
    END IF
  END FUNCTION essPerm

  FUNCTION essVal( v, i ) RESULT( val )
    TYPE(Variable_t), POINTER :: v
    INTEGER :: i
    REAL(KIND=dp) :: val
    INTEGER :: p
    val = 0.0_dp
    p = essPerm( v, i )
    IF ( p <= 0 .OR. p > SIZE( v % Values ) ) RETURN
    val = v % Values(p)
  END FUNCTION essVal
!------------------------------------------------------------------------------
END SUBROUTINE FSSSAShelf
!------------------------------------------------------------------------------


!------------------------------------------------------------------------------
! FSSSAAfterLinsolve: "After Linsolve" of the Stokes solver with the SSA shelf (fs_ssa_shelf = "ssa"): the passive
! columns get back FSSSAShelf's plug flow. Elmer fixes passive-only nodes at their values but, on the base, applies
! them in the normal-tangential frame and rotates back, which would scramble them; those nodes are decoupled from
! the active ones, so this changes nothing else. Runs after Elmer's back-rotation (Cartesian x).
!------------------------------------------------------------------------------
INTEGER FUNCTION FSSSAAfterLinsolve( Model, Solver, A, b, x, n, DOFs, Norm )
  USE DefUtils
  USE FSSSAShared
  IMPLICIT NONE
  TYPE(Model_t) :: Model
  TYPE(Solver_t) :: Solver
  TYPE(Matrix_t), POINTER :: A
  INTEGER :: n, DOFs
  REAL(KIND=dp) :: b(n), x(n), Norm
  INTEGER :: k
  LOGICAL :: Found
  ! an explicit interface: A is a POINTER dummy of ResidualMap, so it must be passed as the pointer itself (with an
  ! implicit interface the matrix was passed in its place and ResidualMap read garbage: job 32784, signal 11)
  INTERFACE
    INTEGER FUNCTION ResidualMap( Model, Solver, A, b, x, n, DOFs, Norm )
      USE Types
      TYPE(Model_t) :: Model
      TYPE(Solver_t), TARGET :: Solver
      TYPE(Matrix_t), POINTER :: A
      INTEGER :: n, DOFs
      REAL(KIND=dp) :: b(n), x(n), Norm
    END FUNCTION ResidualMap
  END INTERFACE
!------------------------------------------------------------------------------
  FSSSAAfterLinsolve = 0
  ! ESS_RESIDUAL_MAP: where the solve left its error (ResidualMap.F90, in this library), before the passive
  ! shelf's plug flow overwrites x there
  IF ( ListGetLogical( Solver % Values, 'Residual Map', Found ) ) k = ResidualMap( Model, Solver, A, b, x, n, DOFs, Norm )
  DO k = 1, nplug
    IF ( plugIdx(k) >= 1 .AND. plugIdx(k) <= n ) x( plugIdx(k) ) = plugVal(k)
  END DO
!------------------------------------------------------------------------------
END FUNCTION FSSSAAfterLinsolve
!------------------------------------------------------------------------------


!------------------------------------------------------------------------------
! ESSFoldLinsolve: "Before Linsolve" of the heat solver (ESS_HEAT_FOLD=1, jobs HEAT_FOLD=1). Elmer writes a periodic
! slave's equation as a constraint row (a negative diagonal, the slave and its few masters) and folds the slave's
! physics into its master's row, leaving the slave's diagonal weight in the slave's COLUMN: the master rows on the
! seam are left with a small or even negative diagonal (101,286 constraint rows and 186 negative master diagonals
! on the dt = 20 strip, job 32851), and a partition-local ILUT stalls there (93 % of the heat residual on the seam;
! GCR at its 2000-iteration cap, ~1.5e-7). Folding substitutes u_s = -sum_m a_sm u_m / a_ss into every other row:
! each entry in a constraint column moved to that row's master columns, within the row's stored pattern (entries
! whose masters are not all in it are left: 0.4 % in the test), b likewise; an exact rewrite of the same system.
! Tested offline on the dumped system (plots/global_system.py --fold-local): block-Jacobi ILUT 201 -> 23 iterations.
! Constraint rows: the rows of the periodic slave nodes (the projectors of the BCs with "Periodic BC Temperature",
! or "ESS Fold Periodic Variable" if given) that are constraints locally (a negative diagonal, at most 12 nonzero
! entries), and not shared with another rank (its local row could be only a part of the global one: the offline
! cross-check left 1e-8 with shared slaves folded, 1e-12 without). Job 32853 chose by the row's shape alone: 132,297 rows of ~101,000 slaves, the rest shared rows whose
! local part only looked like one; folding with a partial row is not exact and the temperature blew up.
!------------------------------------------------------------------------------
INTEGER FUNCTION ESSFoldLinsolve( Model, Solver, A, b, x, n, DOFs, Norm )
  USE DefUtils
  USE ParallelUtils, ONLY : ParallelReduction
  IMPLICIT NONE
  TYPE(Model_t) :: Model
  TYPE(Solver_t) :: Solver
  TYPE(Matrix_t), POINTER :: A
  INTEGER :: n, DOFs
  REAL(KIND=dp) :: b(n), x(n), Norm
  LOGICAL, ALLOCATABLE :: con(:), slaveNode(:)
  TYPE(Matrix_t), POINTER :: Proj
  INTEGER, POINTER :: vPerm(:)
  CHARACTER(:), ALLOCATABLE :: fvar
  LOGICAL :: gotVar, isPer
  INTEGER :: q, L, L2, k, m, nz, p, bc, i, ii, dd
  REAL(KIND=dp) :: c, akk, nMoved, nLeft, nCon
  LOGICAL :: allIn
  LOGICAL, SAVE :: reported = .FALSE.
  ESSFoldLinsolve = 0
  IF ( n <= 0 ) RETURN
  vPerm => Solver % Variable % Perm
  IF ( .NOT. ASSOCIATED( vPerm ) ) RETURN
  fvar = ListGetString( Solver % Values, 'ESS Fold Periodic Variable', gotVar )
  IF ( .NOT. gotVar ) fvar = 'Temperature'
  ALLOCATE( slaveNode( Solver % Mesh % NumberOfNodes ) )
  slaveNode = .FALSE.
  DO bc = 1, Model % NumberOfBCs
    isPer = ListGetLogical( Model % BCs(bc) % Values, 'Periodic BC ' // TRIM(fvar), gotVar )
    IF ( .NOT. isPer ) CYCLE
    Proj => Model % BCs(bc) % PMatrix
    IF ( .NOT. ASSOCIATED( Proj ) ) CYCLE
    DO i = 1, Proj % NumberOfRows
      ii = Proj % InvPerm(i)
      IF ( ii <= 0 .OR. ii > SIZE( slaveNode ) ) CYCLE
      DO L = Proj % Rows(i), Proj % Rows(i+1) - 1
        IF ( Proj % Cols(L) > 0 .AND. Proj % Values(L) /= 0.0_dp ) slaveNode(ii) = .TRUE.
      END DO
    END DO
  END DO
  ALLOCATE( con(n) )
  con = .FALSE.
  DO i = 1, MIN( SIZE( slaveNode ), SIZE( vPerm ) )
   IF ( .NOT. slaveNode(i) .OR. vPerm(i) <= 0 ) CYCLE
   IF ( ParEnv % PEs > 1 ) THEN               ! a slave shared with another rank: this rank's row may be only a part
     IF ( SIZE( Solver % Mesh % ParallelInfo % NeighbourList(i) % Neighbours ) > 1 ) CYCLE   ! (left: exact)
   END IF
   DO dd = 1, DOFs
    q = DOFs * ( vPerm(i) - 1 ) + dd
    IF ( q > n ) CYCLE
    IF ( A % Diag(q) <= 0 ) CYCLE
    IF ( A % Values( A % Diag(q) ) >= 0.0_dp ) CYCLE
    nz = 0
    DO L = A % Rows(q), A % Rows(q+1) - 1
      IF ( A % Values(L) /= 0.0_dp ) nz = nz + 1
    END DO
    IF ( nz > 1 .AND. nz <= 12 ) con(q) = .TRUE.
   END DO
  END DO
  DEALLOCATE( slaveNode )
  nMoved = 0.0_dp; nLeft = 0.0_dp; nCon = REAL( COUNT( con ), dp )
  DO q = 1, n
    IF ( con(q) ) CYCLE
    DO L = A % Rows(q), A % Rows(q+1) - 1
      k = A % Cols(L)
      IF ( k <= 0 .OR. k > n ) CYCLE
      IF ( .NOT. con(k) ) CYCLE
      c = A % Values(L)
      IF ( c == 0.0_dp ) CYCLE
      allIn = .TRUE.                         ! every master column of u_k in row q's pattern
      DO L2 = A % Rows(k), A % Rows(k+1) - 1
        m = A % Cols(L2)
        IF ( m == k .OR. A % Values(L2) == 0.0_dp ) CYCLE
        IF ( posIn( q, m ) == 0 ) allIn = .FALSE.
      END DO
      IF ( .NOT. allIn ) THEN
        nLeft = nLeft + 1.0_dp
        CYCLE
      END IF
      akk = A % Values( A % Diag(k) )
      DO L2 = A % Rows(k), A % Rows(k+1) - 1
        m = A % Cols(L2)
        IF ( m == k .OR. A % Values(L2) == 0.0_dp ) CYCLE
        p = posIn( q, m )
        A % Values(p) = A % Values(p) - c * A % Values(L2) / akk
      END DO
      b(q) = b(q) - c * b(k) / akk
      A % Values(L) = 0.0_dp
      nMoved = nMoved + 1.0_dp
    END DO
  END DO
  DEALLOCATE( con )
  IF ( .NOT. reported ) THEN
    IF ( ParEnv % PEs > 1 ) THEN
      nMoved = ParallelReduction( nMoved ); nLeft = ParallelReduction( nLeft ); nCon = ParallelReduction( nCon )
    END IF
    WRITE( Message, '(A,I0,A,I0,A,I0,A)' ) 'periodic slave columns folded: ', NINT(nMoved), ' entries moved to their masters (', &
        NINT(nCon), ' constraint rows, all ranks); ', NINT(nLeft), ' left (a master not in the row''s pattern)'
    CALL Info( 'ESSFoldLinsolve', Message, Level=3 )
    reported = .TRUE.
  END IF

CONTAINS

  INTEGER FUNCTION posIn( row, col )        ! the position of column col in row row's stored pattern, or 0
    INTEGER, INTENT(IN) :: row, col
    INTEGER :: t
    posIn = 0
    DO t = A % Rows(row), A % Rows(row+1) - 1
      IF ( A % Cols(t) == col ) THEN
        posIn = t
        RETURN
      END IF
    END DO
  END FUNCTION posIn

END FUNCTION ESSFoldLinsolve
!------------------------------------------------------------------------------
