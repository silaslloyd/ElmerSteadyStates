!------------------------------------------------------------------------------
!> RemeshTrigger: ends the simulation when the mesh no longer resolves where the grounding line and the cold/temperate
!> transition are (`ess run --remesh-auto`: the driver then remeshes from the final state and carries on).
!> After Timestep, active on the ice base ("interface equations").
!>
!> "Remesh Distance" (exported, read from the state: written by `ess remesh` for the mesh it made) is, at every base
!> node, the distance (m) to the nearest element coarser than the fine size (1.3 x --fine), i.e. how far a curve can
!> move from that node before it runs into coarse mesh. Each step:
!>   grounding line   the nodes with |GroundedMask| < 0.5: remesh when any has Remesh Distance < "GL Safety Distance"
!>   transition       the grounded base nodes in a boundary element holding both a cold (ColdTempMask <= 0) and a
!>                    temperate node: remesh when more than "Transition Fraction" of them have Remesh Distance <
!>                    "Transition Safety Distance" (a few close ones: new temperate patches inland, not a margin
!>                    leaving its band)
!> Then (all ranks agree, by reductions) the Simulation keyword "Exit Condition" is set to 1, so ElmerSolver leaves
!> (also forced by a file "remesh_now" in the work directory or the run directory: see below)
!> the time loop after this step (the After All state write still runs), and rank 0 writes the file "remesh_needed"
!> (time, step, the counts) in the run directory for the driver. Not before "Minimum Steps" steps of this run.
!>
!> Keywords (Solver section): Exported Variable 1 = -dofs 1 "Remesh Distance"
!>   GL Safety Distance = Real (m, default 5000), Transition Safety Distance = Real (m, default 1000),
!>   Transition Fraction = Real (default 0.05; ess passes ESS_REMESH_CT_FRACTION, default 0.05), Minimum Steps = Integer (default 1)
!------------------------------------------------------------------------------
SUBROUTINE RemeshTrigger( Model, Solver, dt, Transient )
!------------------------------------------------------------------------------
  USE DefUtils
  USE ParallelUtils, ONLY : ParallelReduction
  IMPLICIT NONE
  TYPE(Model_t) :: Model
  TYPE(Solver_t) :: Solver
  REAL(KIND=dp) :: dt
  LOGICAL :: Transient
!------------------------------------------------------------------------------
  TYPE(Mesh_t), POINTER :: Mesh
  TYPE(ValueList_t), POINTER :: Params
  TYPE(Element_t), POINTER :: Element
  TYPE(Variable_t), POINTER :: dVar, gmVar, ctVar, tVar
  LOGICAL, ALLOCATABLE :: isTr(:), seen(:)
  REAL(KIND=dp) :: dGL, dTr, frac, nGL, nGLc, nTr, nTrc, dminGL, dminTr, tnow, gm, ct
  REAL(KIND=dp) :: forced, dtReq
  INTEGER :: ios
  LOGICAL :: fexW, fexR
  INTEGER :: t, i, k, n, nn, minSteps, nCold, nTemp
  INTEGER, SAVE :: nCalls = 0
  ! diagnostics: where the grounding-line nodes are (25 km bins of x) and how many lie within 2.5 km of a side
  INTEGER, PARAMETER :: NB = 60
  REAL(KIND=dp) :: hist(NB), nSeam, ysLo, ysHi
  INTEGER :: ib
  CHARACTER(LEN=400) :: hline, htmp
  LOGICAL :: Found, trigger
  CHARACTER(*), PARAMETER :: Caller = 'RemeshTrigger'
!------------------------------------------------------------------------------
  Params => GetSolverParams()
  Mesh => GetMesh()
  nn = Mesh % NumberOfNodes
  nCalls = nCalls + 1
  ! ESS overrides: at the first call of each Elmer run (i.e. after every remesh), the file elmer_overrides.txt in the
  ! work directory (../../ from the run directory) is read and its keywords set (see ApplyOverrides)
  IF ( nCalls == 1 ) CALL ApplyOverrides( Model )
  dVar => VariableGet( Mesh % Variables, 'Remesh Distance', ThisOnly = .TRUE. )
  gmVar => VariableGet( Mesh % Variables, 'GroundedMask' )
  ctVar => VariableGet( Mesh % Variables, 'ColdTempMask' )
  IF ( .NOT. ( ASSOCIATED(dVar) .AND. ASSOCIATED(gmVar) ) ) &
      CALL Fatal( Caller, 'needs Remesh Distance and GroundedMask' )
  ! a mesh made with remesh overrides (jobs/gmsh_override.py): its Remesh Distance from the design it was made with
  IF ( nCalls == 1 ) CALL RemeshDistanceOverride( Mesh, dVar )
  dGL = ListGetConstReal( Params, 'GL Safety Distance', Found )
  IF ( .NOT. Found ) dGL = 5000.0_dp
  dTr = ListGetConstReal( Params, 'Transition Safety Distance', Found )
  IF ( .NOT. Found ) dTr = 1000.0_dp
  frac = ListGetConstReal( Params, 'Transition Fraction', Found )
  IF ( .NOT. Found ) frac = 0.05_dp
  minSteps = ListGetInteger( Params, 'Minimum Steps', Found )
  IF ( .NOT. Found ) minSteps = 1

  ALLOCATE( isTr(nn), seen(nn) )
  isTr = .FALSE.; seen = .FALSE.
  ! the transition: base elements with both a cold and a temperate grounded node
  IF ( ASSOCIATED( ctVar ) ) THEN
    DO t = 1, Solver % NumberOfActiveElements
      Element => GetActiveElement(t)
      n = GetElementNOFNodes( Element )
      nCold = 0; nTemp = 0
      DO k = 1, n
        i = Element % NodeIndexes(k)
        IF ( pval( gmVar, i ) <= 0 .OR. pval( ctVar, i ) <= 0 ) CYCLE
        IF ( nval( gmVar, i ) < -0.5_dp ) CYCLE
        IF ( nval( ctVar, i ) > 0.0_dp ) THEN; nTemp = nTemp + 1; ELSE; nCold = nCold + 1; END IF
      END DO
      IF ( nCold > 0 .AND. nTemp > 0 ) THEN
        DO k = 1, n
          i = Element % NodeIndexes(k)
          IF ( pval( gmVar, i ) > 0 .AND. pval( ctVar, i ) > 0 ) THEN
            IF ( nval( gmVar, i ) > -0.5_dp ) isTr(i) = .TRUE.
          END IF
        END DO
      END IF
    END DO
  END IF
  nGL = 0; nGLc = 0; nTr = 0; nTrc = 0; dminGL = HUGE(1.0_dp); dminTr = HUGE(1.0_dp)
  hist = 0.0_dp; nSeam = 0.0_dp
  ysLo = MINVAL( Mesh % Nodes % y(1:nn) ); ysHi = MAXVAL( Mesh % Nodes % y(1:nn) )
  IF ( ParEnv % PEs > 1 ) THEN
    ysLo = ParallelReduction( ysLo, 1 ); ysHi = ParallelReduction( ysHi, 2 )
  END IF
  DO t = 1, Solver % NumberOfActiveElements
    Element => GetActiveElement(t)
    n = GetElementNOFNodes( Element )
    DO k = 1, n
      i = Element % NodeIndexes(k)
      IF ( seen(i) ) CYCLE
      seen(i) = .TRUE.
      IF ( .NOT. own(i) ) CYCLE                  ! shared nodes counted once (by their owner)
      IF ( pval( dVar, i ) <= 0 .OR. pval( gmVar, i ) <= 0 ) CYCLE
      gm = nval( gmVar, i )
      IF ( ABS( gm ) < 0.5_dp ) THEN
        nGL = nGL + 1
        ib = MIN( MAX( INT( Mesh % Nodes % x(i) / 25000.0_dp ) + 1, 1 ), NB )
        hist(ib) = hist(ib) + 1.0_dp
        IF ( Mesh % Nodes % y(i) - ysLo < 2500.0_dp .OR. ysHi - Mesh % Nodes % y(i) < 2500.0_dp ) nSeam = nSeam + 1.0_dp
        dminGL = MIN( dminGL, nval( dVar, i ) )
        IF ( nval( dVar, i ) < dGL ) nGLc = nGLc + 1
      END IF
      IF ( isTr(i) ) THEN
        nTr = nTr + 1
        dminTr = MIN( dminTr, nval( dVar, i ) )
        IF ( nval( dVar, i ) < dTr ) nTrc = nTrc + 1
      END IF
    END DO
  END DO
  IF ( ParEnv % PEs > 1 ) THEN
    nGL = ParallelReduction( nGL ); nGLc = ParallelReduction( nGLc )
    nTr = ParallelReduction( nTr ); nTrc = ParallelReduction( nTrc )
    dminGL = ParallelReduction( dminGL, 1 ); dminTr = ParallelReduction( dminTr, 1 )
  END IF
  trigger = ( nGLc > 0.5_dp ) .OR. ( nTr > 0.5_dp .AND. nTrc > frac * nTr )
  tnow = 0.0_dp
  tVar => VariableGet( Mesh % Variables, 'Time' )
  IF ( ASSOCIATED( tVar ) ) tnow = tVar % Values(1)
  WRITE( Message, '(A,F10.3,A,I0,A,I0,A,ES9.2,A,I0,A,I0,A,ES9.2,A)' ) 'remesh check t', tnow, ': grounding line ', &
      NINT(nGLc), ' of ', NINT(nGL), ' nodes within the safety distance (closest to coarse mesh ', dminGL, &
      ' m), transition ', NINT(nTrc), ' of ', NINT(nTr), ' (closest ', dminTr, ' m)'
  CALL Info( Caller, Message, Level=3 )
  ! where the grounding-line nodes are: nonzero 25 km bins of x (km at the bin's start: count), and those near a side
  IF ( ParEnv % PEs > 1 ) THEN
    DO ib = 1, NB
      hist(ib) = ParallelReduction( hist(ib) )
    END DO
    nSeam = ParallelReduction( nSeam )
  END IF
  hline = ''
  DO ib = 1, NB
    IF ( hist(ib) > 0.5_dp .AND. LEN_TRIM(hline) < 380 ) THEN
      WRITE( htmp, '(A,1X,I0,A,I0)' ) TRIM(hline), 25 * (ib - 1), ':', NINT(hist(ib))
      hline = htmp
    END IF
  END DO
  WRITE( Message, '(A,F10.3,A,I0,A,A)' ) 'remesh check GL nodes t', tnow, ': within 2.5 km of a side ', NINT(nSeam), &
      '; by x (km: count)', TRIM(hline)
  CALL Info( Caller, Message, Level=3 )
  ! ESS manual trigger: the file "remesh_now" in the work directory (two levels up from the run directory, e.g.
  ! work/coarse_rect_gl549/remesh_now) or in the run directory: remesh after this step, whatever the checks and the
  ! minimum steps say; rank 0 deletes the file (one remesh per file)
  forced = 0.0_dp
  IF ( ParEnv % MyPe == 0 ) THEN
    INQUIRE( FILE='../../remesh_now', EXIST=fexW )
    INQUIRE( FILE='remesh_now', EXIST=fexR )
    IF ( fexW .OR. fexR ) THEN
      forced = 1.0_dp
      IF ( fexW ) THEN
        OPEN( 32, FILE='../../remesh_now' )
        CLOSE( 32, STATUS='DELETE' )
      END IF
      IF ( fexR ) THEN
        OPEN( 32, FILE='remesh_now' )
        CLOSE( 32, STATUS='DELETE' )
      END IF
    END IF
  END IF
  IF ( ParEnv % PEs > 1 ) forced = ParallelReduction( forced )
  IF ( forced > 0.5_dp ) THEN
    trigger = .TRUE.
    CALL Info( Caller, 'remesh_now found: remesh forced (manual trigger)', Level=1 )
  END IF
  ! ESS manual time step: the file "dt_now" in the work directory (two levels up, e.g. work/coarse_rect_gl549_w130/dt_now)
  ! holding the new dt in years: the run ends after this step (Exit Condition) and the file dt_change is written as
  ! StepCheck's time step control writes it (time, step of this run, new dt, CFL = 0); ess run carries on from this
  ! step with that dt to the same end time (cli._dt_change; with a remesh at the same step, the remesh takes it along).
  ! Rank 0 reads and deletes the file (one change per file); an unreadable or non-positive value is ignored.
  dtReq = 0.0_dp
  IF ( ParEnv % MyPe == 0 ) THEN
    INQUIRE( FILE='../../dt_now', EXIST=fexW )
    IF ( fexW ) THEN
      OPEN( 33, FILE='../../dt_now', STATUS='OLD', IOSTAT=ios )
      IF ( ios == 0 ) THEN
        READ( 33, *, IOSTAT=ios ) dtReq
        IF ( ios /= 0 ) dtReq = 0.0_dp
        CLOSE( 33, STATUS='DELETE' )
      END IF
      IF ( dtReq <= 0.0_dp ) CALL Info( Caller, 'dt_now found but no positive number in it: ignored (deleted)', Level=1 )
    END IF
  END IF
  IF ( ParEnv % PEs > 1 ) dtReq = ParallelReduction( dtReq )
  IF ( dtReq > 0.0_dp .AND. ABS( dtReq - dt ) > 1.0e-6_dp * dt ) THEN
    WRITE( Message, '(A,F10.3,A,I0,A,ES12.5,A,ES12.5,A)' ) 'dt_now found at t', tnow, ', step ', nCalls, &
        ': time step ', dt, ' -> ', dtReq, ' yr (manual): this run ends after this step'
    CALL Info( Caller, Message, Level=1 )
    CALL ListAddConstReal( Model % Simulation, 'Exit Condition', 1.0_dp )
    IF ( ParEnv % MyPe == 0 ) THEN
      OPEN( 33, FILE='dt_change', STATUS='REPLACE' )
      WRITE( 33, '(ES24.16,1X,I0,2(1X,ES24.16))' ) tnow, nCalls, dtReq, 0.0_dp
      CLOSE( 33 )
    END IF
  ELSE IF ( dtReq > 0.0_dp ) THEN
    CALL Info( Caller, 'dt_now: already this time step, nothing to do', Level=1 )
  END IF
  IF ( trigger .AND. ( nCalls >= minSteps .OR. forced > 0.5_dp ) ) THEN
    WRITE( Message, '(A,F10.3,A,I0)' ) 'REMESH NEEDED at t', tnow, ', step ', nCalls
    CALL Info( Caller, Message, Level=1 )
    CALL ListAddConstReal( Model % Simulation, 'Exit Condition', 1.0_dp )
    ! "Verbose Finish" (ESS_VERBOSE_FINISH): from here on every rank prints every message Elmer writes, prefixed
    ! "PartN:", up to the end of the program: the freeing of the model after "ALL DONE" (FreeModel: meshes, each
    ! variable released, each solver and its matrix) then shows on the rank that crashes which object it was freeing
    IF ( ListGetLogical( Solver % Values, 'Verbose Finish', Found ) ) THEN
      OutputPE = ParEnv % MyPe
      MaxOutputPE = MAX( 1, ParEnv % PEs - 1 )
      MaxOutputLevel = 32
      OutputLevelMask = .TRUE.
    END IF
    IF ( ParEnv % MyPe == 0 ) THEN
      OPEN( 31, FILE='remesh_needed', STATUS='REPLACE' )
      WRITE( 31, '(ES24.16,1X,I0,4(1X,I0))' ) tnow, nCalls, NINT(nGLc), NINT(nGL), NINT(nTrc), NINT(nTr)
      CLOSE( 31 )
    END IF
  END IF
  DEALLOCATE( isTr, seen )

CONTAINS

  !> ESS overrides of a running job's sif, applied at the first step of every Elmer run (after every remesh). The file
  !> ../../elmer_overrides.txt (the work directory, e.g. work/coarse_rect_gl549/elmer_overrides.txt), one per line:
  !>     SECTION : Keyword Name = Type value
  !> SECTION: "simulation", or a solver, matched (any case) against its Equation name or its variable's name, e.g.
  !> "sheet solver water sheet thickness"; Type: Integer, Real, Logical, String. Lines starting with ! or # and empty
  !> lines are skipped. Every rank reads the file (once per run); rank 0 logs each line applied or refused. The
  !> keyword then is as if in the sif from this point on (a solver reads most keywords every call; a few it keeps
  !> from its first call). Not the driver's own settings (dt, output / checkpoint cadence, end time).
  SUBROUTINE ApplyOverrides( Model )
    TYPE(Model_t) :: Model
    CHARACTER(LEN=1024) :: line, sec, kw, rhs, typ, val, nm
    INTEGER :: u, ios, ic, ie, is, k, ival, nok, nbad, na
    INTEGER :: iarr(100), nmatch
    LOGICAL :: setok
    CHARACTER(LEN=100) :: why
    REAL(KIND=dp) :: rval
    LOGICAL :: ex, lval, done
    TYPE(ValueList_t), POINTER :: L
    CHARACTER(LEN=*), PARAMETER :: fn = '../../elmer_overrides.txt'
    INQUIRE( FILE=fn, EXIST=ex )
    IF ( .NOT. ex ) RETURN
    nok = 0; nbad = 0
    OPEN( NEWUNIT=u, FILE=fn, STATUS='OLD', ACTION='READ', IOSTAT=ios )
    IF ( ios /= 0 ) RETURN
    DO
      READ( u, '(A)', IOSTAT=ios ) line
      IF ( ios /= 0 ) EXIT
      line = ADJUSTL( line )
      IF ( LEN_TRIM( line ) == 0 ) CYCLE
      IF ( line(1:1) == '!' .OR. line(1:1) == '#' ) CYCLE
      ic = INDEX( line, ':' ); ie = INDEX( line, '=' )
      IF ( ic < 2 .OR. ie < ic + 2 ) THEN
        CALL Report( 'not SECTION : Keyword = Type value: '//TRIM(line), .FALSE., nok, nbad ); CYCLE
      END IF
      sec = ADJUSTL( ess_lower( line(1:ic-1) ) )
      kw = ADJUSTL( line(ic+1:ie-1) )
      rhs = ADJUSTL( line(ie+1:) )
      is = INDEX( TRIM(rhs), ' ' )
      IF ( is < 2 ) THEN
        CALL Report( 'no type and value: '//TRIM(line), .FALSE., nok, nbad ); CYCLE
      END IF
      typ = ess_lower( rhs(1:is-1) ); val = ADJUSTL( rhs(is+1:) )
      NULLIFY( L )
      IF ( TRIM(sec) == 'simulation' ) THEN
        L => Model % Simulation
      ELSE IF ( TRIM(sec) == 'sliding' .OR. INDEX( TRIM(sec), 'boundary condition' ) == 1 ) THEN
        ! "sliding": every boundary condition with a Sliding Law; "boundary condition N": that one
        nmatch = 0; setok = .TRUE.; why = ''

        DO k = 1, Model % NumberOfBCs
          IF ( TRIM(sec) == 'sliding' ) THEN
            IF ( .NOT. ListCheckPresent( Model % BCs(k) % Values, 'Sliding Law' ) ) CYCLE
          ELSE
            READ( sec(19:), *, IOSTAT=ios ) ival
            IF ( ios /= 0 ) EXIT
            IF ( Model % BCs(k) % Tag /= ival ) CYCLE
          END IF
          CALL SetTyped( Model % BCs(k) % Values, kw, typ, val, setok, why )
          IF ( .NOT. setok ) EXIT
          nmatch = nmatch + 1
        END DO
        IF ( .NOT. setok .AND. nmatch == 0 .AND. LEN_TRIM(why) > 0 ) THEN
          CALL Report( TRIM(why)//': '//TRIM(line), .FALSE., nok, nbad )
        ELSE IF ( nmatch == 0 ) THEN
          CALL Report( 'no such boundary condition: '//TRIM(line), .FALSE., nok, nbad )
        ELSE
          WRITE( Message, '(I0)' ) nmatch
          CALL Report( 'applied ('//TRIM(Message)//' boundary conditions): '//TRIM(line), .TRUE., nok, nbad )
        END IF
        CYCLE
      ELSE
        DO k = 1, Model % NumberOfSolvers
          nm = ess_lower( ListGetString( Model % Solvers(k) % Values, 'Equation', done ) )
          IF ( done .AND. TRIM(nm) == TRIM(sec) ) THEN
            L => Model % Solvers(k) % Values; EXIT
          END IF
          IF ( ASSOCIATED( Model % Solvers(k) % Variable ) ) THEN
            IF ( TRIM( ess_lower( Model % Solvers(k) % Variable % Name ) ) == TRIM(sec) ) THEN
              L => Model % Solvers(k) % Values; EXIT
            END IF
          END IF
        END DO
      END IF
      IF ( .NOT. ASSOCIATED( L ) ) THEN
        CALL Report( 'no such section (Equation or variable name): '//TRIM(line), .FALSE., nok, nbad ); CYCLE
      END IF
      CALL SetTyped( L, kw, typ, val, setok, why )
      IF ( setok ) THEN
        CALL Report( 'applied: '//TRIM(line), .TRUE., nok, nbad )
      ELSE
        CALL Report( TRIM(why)//': '//TRIM(line), .FALSE., nok, nbad )
      END IF
    END DO
    CLOSE( u )
    WRITE( Message, '(A,I0,A,I0,A)' ) 'elmer_overrides.txt: ', nok, ' applied, ', nbad, ' refused'
    CALL Info( 'ESS overrides', Message, Level=1 )
  END SUBROUTINE ApplyOverrides

  !> one override: keyword kw of type typ (Integer, IntegerArray, Real, Logical, String) and value val into the list L
  SUBROUTINE SetTyped( L, kw, typ, val, ok, why )
    TYPE(ValueList_t), POINTER :: L
    CHARACTER(*) :: kw, typ, val
    LOGICAL :: ok
    CHARACTER(*) :: why
    INTEGER :: ival, ios, na, iarr(100)
    REAL(KIND=dp) :: rval
    CHARACTER(LEN=LEN(val)) :: v
    ok = .FALSE.; why = ''
    SELECT CASE ( TRIM(typ) )
    CASE ( 'integer' )
      READ( val, *, IOSTAT=ios ) ival
      IF ( ios /= 0 ) THEN; why = 'bad integer'; RETURN; END IF
      CALL ListAddInteger( L, TRIM(kw), ival )
    CASE ( 'real' )
      READ( val, *, IOSTAT=ios ) rval
      IF ( ios /= 0 ) THEN; why = 'bad real'; RETURN; END IF
      CALL ListAddConstReal( L, TRIM(kw), rval )
    CASE ( 'integerarray' )                            ! e.g. Exec Intervals (one per Timestep Interval)
      na = 0
      DO
        READ( val, *, IOSTAT=ios ) iarr(1:na+1)
        IF ( ios /= 0 .OR. na >= 99 ) EXIT
        na = na + 1
      END DO
      IF ( na == 0 ) THEN; why = 'bad integer array'; RETURN; END IF
      READ( val, * ) iarr(1:na)
      CALL ListAddIntegerArray( L, TRIM(kw), na, iarr(1:na) )
    CASE ( 'logical' )
      v = ess_lower( val )
      CALL ListAddLogical( L, TRIM(kw), ( v(1:1) == 't' .OR. v(1:2) == '.t' ) )
    CASE ( 'string' )
      CALL ListAddString( L, TRIM(kw), TRIM(val) )
    CASE DEFAULT
      why = 'type must be Integer, IntegerArray, Real, Logical or String'; RETURN
    END SELECT
    ok = .TRUE.
  END SUBROUTINE SetTyped

  SUBROUTINE Report( txt, ok, nok, nbad )
    CHARACTER(*) :: txt
    LOGICAL :: ok
    INTEGER :: nok, nbad
    IF ( ok ) THEN; nok = nok + 1; ELSE; nbad = nbad + 1; END IF
    CALL Info( 'ESS overrides', txt(1:MIN(LEN(txt), 500)), Level=1 )
  END SUBROUTINE Report

  FUNCTION ess_lower( a ) RESULT( b )
    CHARACTER(*) :: a
    CHARACTER(LEN=LEN(a)) :: b
    INTEGER :: q
    b = a
    DO q = 1, LEN(a)
      IF ( b(q:q) >= 'A' .AND. b(q:q) <= 'Z' ) b(q:q) = ACHAR( IACHAR( b(q:q) ) + 32 )
    END DO
  END FUNCTION ess_lower

  !> "Remesh Distance" of a mesh made with remesh overrides of a running job (jobs/gmsh_wrapper.sh,
  !> jobs/gmsh_override.py): the driver computed it from its own (old) design; the file ../../remesh_distance_override.dat
  !> (the work directory: header "N fine mesh", then "x y d" per footprint node of the new design) has it for the design
  !> the mesh was made with. Used only when EVERY base node of every rank finds its (x, y) in the file (0.5 m): a file
  !> from another mesh (jittered sizes: other nodes) is ignored.
  SUBROUTINE RemeshDistanceOverride( Mesh, dVar )
    TYPE(Mesh_t), POINTER :: Mesh
    TYPE(Variable_t), POINTER :: dVar
    CHARACTER(LEN=*), PARAMETER :: fn = '../../remesh_distance_override.dat'
    CHARACTER(LEN=256) :: hdr
    REAL(KIND=dp), ALLOCATABLE :: fx(:), fy(:), fd(:), sx(:), newv(:)
    INTEGER, ALLOCATABLE :: idx(:)
    INTEGER :: u, ios, nf, i, j, lo, hi, mid, jj, nmine, nhit
    REAL(KIND=dp) :: x, y, tot(2)
    LOGICAL :: ex, hit
    INQUIRE( FILE=fn, EXIST=ex )
    IF ( .NOT. ex ) THEN
      nf = 0
    ELSE
      OPEN( NEWUNIT=u, FILE=fn, STATUS='OLD', ACTION='READ', IOSTAT=ios )
      IF ( ios /= 0 ) THEN
        nf = 0
      ELSE
        READ( u, '(A)', IOSTAT=ios ) hdr
        READ( hdr, *, IOSTAT=ios ) nf
        IF ( ios /= 0 ) nf = 0
        ALLOCATE( fx(MAX(nf,1)), fy(MAX(nf,1)), fd(MAX(nf,1)), idx(MAX(nf,1)), sx(MAX(nf,1)) )
        DO i = 1, nf
          READ( u, *, IOSTAT=ios ) fx(i), fy(i), fd(i)
          IF ( ios /= 0 ) THEN
            nf = 0; EXIT
          END IF
        END DO
        CLOSE( u )
      END IF
    END IF
    ! every rank takes part in the reductions below, also one without the file or without base nodes
    nmine = 0; nhit = 0
    ALLOCATE( newv( MAX( SIZE(dVar % Values), 1 ) ) )
    newv = 0.0_dp
    IF ( nf > 0 ) THEN
      DO i = 1, nf
        idx(i) = i
      END DO
      sx(1:nf) = fx(1:nf)
      CALL SortD( nf, sx, idx )                      ! sx ascending, idx: the file row of each
    END IF
    DO i = 1, Mesh % NumberOfNodes
      IF ( dVar % Perm(i) <= 0 ) CYCLE
      nmine = nmine + 1
      IF ( nf == 0 ) CYCLE
      x = Mesh % Nodes % x(i); y = Mesh % Nodes % y(i)
      lo = 1; hi = nf                                ! the first sorted x >= x - 0.5
      DO WHILE ( lo < hi )
        mid = ( lo + hi ) / 2
        IF ( sx(mid) < x - 0.5_dp ) THEN; lo = mid + 1; ELSE; hi = mid; END IF
      END DO
      hit = .FALSE.
      DO j = lo, nf
        IF ( sx(j) > x + 0.5_dp ) EXIT
        jj = idx(j)
        IF ( ABS( fy(jj) - y ) <= 0.5_dp ) THEN
          newv( dVar % Perm(i) ) = fd(jj); hit = .TRUE.; EXIT
        END IF
      END DO
      IF ( hit ) nhit = nhit + 1
    END DO
    tot(1) = nmine; tot(2) = nhit
    IF ( ParEnv % PEs > 1 ) THEN
      tot(1) = ParallelReduction( tot(1) ); tot(2) = ParallelReduction( tot(2) )
    END IF
    IF ( tot(2) < 0.5_dp ) THEN
      IF ( ex ) CALL Info( 'RemeshTrigger', 'remesh_distance_override.dat: no node of this mesh in it (another '// &
          'mesh): the driver''s Remesh Distance used', Level=1 )
    ELSE IF ( tot(2) < tot(1) - 0.5_dp ) THEN
      WRITE( Message, '(A,I0,A,I0,A)' ) 'remesh_distance_override.dat: only ', NINT(tot(2)), ' of ', NINT(tot(1)), &
          ' base nodes found: NOT used (the driver''s Remesh Distance)'
      CALL Info( 'RemeshTrigger', Message, Level=1 )
    ELSE
      DO i = 1, Mesh % NumberOfNodes
        IF ( dVar % Perm(i) > 0 ) dVar % Values( dVar % Perm(i) ) = newv( dVar % Perm(i) )
      END DO
      WRITE( Message, '(A,I0,A)' ) 'remesh_distance_override.dat: Remesh Distance of the override design at all ', &
          NINT(tot(1)), ' base nodes'
      CALL Info( 'RemeshTrigger', Message, Level=1 )
    END IF
    IF ( ALLOCATED( fx ) ) DEALLOCATE( fx, fy, fd, idx, sx )
    DEALLOCATE( newv )
  END SUBROUTINE RemeshDistanceOverride

  FUNCTION own( m ) RESULT( o )
    INTEGER :: m
    LOGICAL :: o
    o = .TRUE.
    IF ( ParEnv % PEs > 1 ) o = ( Mesh % ParallelInfo % NeighbourList(m) % Neighbours(1) == ParEnv % MyPe )
  END FUNCTION own

  FUNCTION pval( v, m ) RESULT( q )
    TYPE(Variable_t), POINTER :: v
    INTEGER :: m, q
    q = 0
    IF ( .NOT. ASSOCIATED( v ) ) RETURN
    q = m
    IF ( ASSOCIATED( v % Perm ) ) THEN
      q = 0
      IF ( m <= SIZE( v % Perm ) ) q = v % Perm(m)
    END IF
  END FUNCTION pval

  FUNCTION nval( v, m ) RESULT( val )
    TYPE(Variable_t), POINTER :: v
    INTEGER :: m
    REAL(KIND=dp) :: val
    INTEGER :: q
    val = 0.0_dp
    q = pval( v, m )
    IF ( q <= 0 .OR. q > SIZE( v % Values ) ) RETURN
    val = v % Values(q)
  END FUNCTION nval
!------------------------------------------------------------------------------
END SUBROUTINE RemeshTrigger
!------------------------------------------------------------------------------
