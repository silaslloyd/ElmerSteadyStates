!------------------------------------------------------------------------------
! SlidCoef_ContactPeriodic: ElmerStreams' SRC/contact.f90 (Elmer/Ice SlidCoef_Contact, reading the
! hydrostatic loads from "Fw2", plus the "Tiny shelf drag" add-on) made periodic. Unchanged except:
!
!  * the grounding-line test (water force + Stokes reaction along the bed normal) uses periodic copies of its
!    three inputs (PeriodicUtils): the Stokes loads ("folded": Elmer folds the image row into the master's,
!    so the raw master holds the pair total and the image a one-sided load with the force across the seam),
!    the hydrostatic loads ("split": GetHydrostaticLoads gives each node its own share) and the bed normals
!    ("mean", renormalised: ComputeNormalSolver averages the faces on one side only). Master and image then
!    take the same decision. The variables themselves are not changed.
!  * after the test (and the grounded -> grounding-line pass, also one-sided), the grounded mask is made
!    periodic: every copy gets the minimum over the copies (floating / grounding line if any copy is).
!  * the hydrostatic-loads variable is a keyword (default "Fw", the GetHydrostaticLoads variable): with the
!    periodic test there is no need for ElmerStreams' Fw2 (Fw doubled on the master side).
!
! BC keywords added:
!   Periodic Contact = Logical True                 (default True; False: the original behaviour)
!   Hydrostatic Loads Variable = String "Fw"        (default "Fw"; ElmerStreams' old setup: "Fw2")
! Needs both nodes of each periodic pair on the same partition (ElmerGrid -periodic).
! Built with elmer/PeriodicUtils.F90 into elmer/PeriodicGL.so (make -C elmer PeriodicGL.so).
!------------------------------------------------------------------------------
!/*****************************************************************************/
! *
! *  Elmer/Ice, a glaciological add-on to Elmer
! *  http://elmerice.elmerfem.org
! *
! * 
! *  This program is free software; you can redistribute it and/or
! *  modify it under the terms of the GNU General Public License
! *  as published by the Free Software Foundation; either version 2
! *  of the License, or (at your option) any later version.
! * 
! *  This program is distributed in the hope that it will be useful,
! *  but WITHOUT ANY WARRANTY; without even the implied warranty of
! *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
! *  GNU General Public License for more details.
! *
! *  You should have received a copy of the GNU General Public License
! *  along with this program (in file fem/GPL-2); if not, write to the 
! *  Free Software Foundation, Inc., 51 Franklin Street, Fifth Floor, 
! *  Boston, MA 02110-1301, USA.
! *
! *****************************************************************************/
! ******************************************************************************
! *
! *  Authors: 
! *  Email:   
! *  Web:     http://elmerice.elmerfem.org
! *
! *  Original Date: 
! *  Date Modifications:2007/10/25. Gael Durand
! * 
! *****************************************************************************
!>  tests if resting ice becomes floating ice (GroundedMask from 0 or 1 to -1)
!>  
!>  Return a friction coefficient
!>  -from sliding weertman for resting ice (GroundedMask = 0 or 1)
!>  -of 0 for floating ice (GroundedMask = -1)
!>  2014 : Introduce 3 different ways of defining the grounding line (Mask = 0)
!>  Last Grounded ; First Floating ; Discontinuous

FUNCTION SlidCoef_ContactPeriodic ( Model, nodenumber, y) RESULT(Bdrag)

  USE ElementDescription
  USE DefUtils
  USE PeriodicUtils

  IMPLICIT NONE

  TYPE(Model_t) :: Model
  TYPE(Solver_t) :: Solver
  TYPE(variable_t), POINTER :: TimeVar, NormalVar, VarSurfResidual, GroundedMaskVar, HydroVar, DistanceVar, FrictionVar
  TYPE(ValueList_t), POINTER :: BC, ElemBC
  TYPE(Element_t), POINTER :: Element, CurElement, BoundaryElement
  TYPE(Nodes_t), SAVE :: Nodes

  REAL(KIND=dp), POINTER :: NormalValues(:), ResidValues(:), GroundedMask(:), Hydro(:), &
       Distance(:), FrictionValues(:)
  REAL(KIND=dp) :: Bdrag, t, told, thresh, FrictionValue
  REAL(KIND=dp), ALLOCATABLE :: Normal(:), Fwater(:), Fbase(:)

  INTEGER, POINTER :: NormalPerm(:), ResidPerm(:), GroundedMaskPerm(:), HydroPerm(:), &
       DistancePerm(:), FrictionPerm(:)
  INTEGER :: nodenumber, ii, DIM, GL_retreat, n, tt, Nn, jj, MSum, ZSum

  LOGICAL :: FirstTime = .TRUE., GotIt, Yeschange, GLmoves, Friction, UnFoundFatal=.TRUE.
  LOGICAL :: ApplyFrontFriction = .FALSE.
  LOGICAL, ALLOCATABLE :: IceFrontNode(:)

  REAL (KIND=dp) ::  y, relChange, relChangeOld, Sliding_Budd, Sliding_Weertman, Friction_Coulomb

  REAL(KIND=dp) :: comp, cond, TestContact

  ! ESS water-dependent sliding (base BC 'Water Sliding C' > 0): see the end of the function
  REAL(KIND=dp) :: wsC, wsPhi, wsTol, wsTm, wsN, wsU, wsT, wsR
  TYPE(Variable_t), POINTER :: wsTVar, wsNVar, wsVVar
  CHARACTER(LEN=MAX_NAME_LEN) :: wsNName
  INTEGER :: wsk, wsdofs
  LOGICAL :: wsLogged = .FALSE.
  SAVE wsLogged
  CHARACTER(LEN=MAX_NAME_LEN) :: USF_Name='SlidCoef_ContactPeriodic', Sl_Law, GLtype, FrictionVarName
  CHARACTER(LEN=MAX_NAME_LEN) :: FlowLoadsName, FlowSolutionName

  SAVE FirstTime, yeschange, told, GLmoves, thresh, GLtype, TestContact
  SAVE DIM, USF_Name, Normal, Fwater, Fbase, relChangeOld, Sl_Law
  SAVE FrictionVar, FrictionValues, FrictionValue, FrictionPerm, BC, FlowLoadsName
  SAVE FlowSolutionName
  SAVE ApplyFrontFriction, IceFrontNode

  ! periodic grounding-line test
  REAL(KIND=dp), ALLOCATABLE, TARGET :: PLoads(:), PHydro(:), PNormal(:)
  LOGICAL :: PeriodicContact
  CHARACTER(LEN=MAX_NAME_LEN) :: HydroName
  INTEGER :: npairs, kk, nd
  REAL(KIND=dp) :: nrm
  SAVE PeriodicContact, HydroName, PLoads, PHydro, PNormal

!----------------------------------------------------------------------------

! Real time import
  Timevar => VariableGet( Model % Variables,'Time')
  t = TimeVar % Values(1)

! GroundedMask import
  GroundedMaskVar => VariableGet( Model % Mesh % Variables, 'GroundedMask',UnFoundFatal=UnFoundFatal)
  GroundedMask => GroundedMaskVar % Values
  GroundedMaskPerm => GroundedMaskVar % Perm
  
  relchange = Model % Solver % Variable % NonLinChange

  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
  ! First time step for the First time
  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

  IF (FirstTime) THEN
     DIM = CoordinateSystemDimension()
     FirstTime = .FALSE.
     n = Model % MaxElementNodes
     told = t
     
! means have the possibility to change
     yesChange = .TRUE.
     ALLOCATE( Normal(DIM), Fwater(DIM), Fbase(DIM) )
     
     relChangeOld = relChange
    
     ! choice of the Sliding Law
     BoundaryElement => Model % CurrentElement
     BC => GetBC(BoundaryElement)
     
     FlowSolutionName = GetString( BC, 'Flow Solution Name', GotIt )
     IF (.NOT.Gotit) THEN
        FlowSolutionName = 'Flow Solution'
        CALL Info(USF_Name, 'Using default name >Flow Solution<', Level=4)
     END IF
     WRITE(FlowLoadsName,'(A)') TRIM(FlowSolutionName)//' Loads'

     PeriodicContact = GetLogical( BC, 'Periodic Contact', GotIt )
     IF (.NOT. GotIt) PeriodicContact = .TRUE.
     HydroName = GetString( BC, 'Hydrostatic Loads Variable', GotIt )
     IF (.NOT. GotIt) HydroName = 'Fw'
     IF (PeriodicContact) THEN
        CALL Info(USF_Name, 'Periodic grounding-line test (periodic loads, normals, mask); hydrostatic loads: '&
             //TRIM(HydroName), Level=3)
     ELSE
        CALL Info(USF_Name, 'Original (non-periodic) grounding-line test; hydrostatic loads: '//TRIM(HydroName), Level=3)
     END IF

     Sl_Law = GetString( BC, 'Sliding Law', GotIt )
     IF (.NOT.Gotit) THEN
        CALL FATAL(USF_Name,'No "Sliding law" Name given')
     END IF

     GLtype = GetString( BC, 'Grounding Line Definition', GotIt )
     IF (.NOT.Gotit) THEN
        GLtype = 'last grounded'
        CALL Info(USF_Name, 'Grounded Line Defined as the last Grounded point', Level=3)
     ELSE
        WRITE(Message, '(A,A)') 'Grounding Line Defined as ', GLtype
        CALL Info(USF_Name, Message, Level=3)
     END IF
     
     ! Possibility to fix the grounding line, default is a moving Grounding Line
     GLmoves = GetLogical( BC, 'Grounding line moves', GotIt )
     IF (.NOT.GotIt) THEN
        GLmoves = .TRUE.
     END IF
     IF (GLmoves) THEN
        CALL Info(USF_Name, 'GL may move by default', Level=3)
        CALL Info(USF_Name, 'If you want to fix the Grounding Line, put the keyword "Grounding line moves" to False', Level=3)
     ELSE
        CALL Info(USF_Name, 'GL will be fixed', Level=3)
     END IF
     
     TestContact = GetConstReal( BC, 'Test Contact Tolerance', GotIt )
     IF (.NOT.Gotit) THEN
        TestContact = 1.0e-3     
        CALL Info(USF_Name, 'Contact will be tested for a tolerance of 1.0e-3', Level=3)
     ELSE
        WRITE(Message, '(A,e14.8)') 'Contact tested for a tolerance of ', TestContact
        CALL Info(USF_Name, Message, Level=3)
     END IF
     
     ! Possibility to avoid detachement from nodes that are too far inland from the Grounding line
     ! Uses the DistanceSolver
     ! Default is non possible detachment
     thresh = GetConstReal( BC, 'non detachment inland distance', GotIt )
     IF (.NOT.GotIt) THEN
        thresh = -10000.0_dp
        CALL INFO( USF_Name, 'far inland nodes have the possibility to detach by default', Level=3)
        CALL INFO( USF_Name, 'to avoid detachment (when bedrock is well below sea level),', Level=3)
        CALL INFO( USF_Name, 'use the keyword "non detachment inland distance" to the distance you wish', Level=3)
        CALL INFO( USF_Name, 'This works with the DistanceSolver', Level=3)
     ELSE
        CALL INFO( USF_Name, 'far inland nodes will not detach', level=3)
     END IF

     ! Add-on to the "discontinuous" GL definition:
     ! optionally re-apply basal friction under elements whose only floating
     ! (GroundedMask = -1) nodes lie on the ice front. These are typically
     ! one-element-wide numerical shelves (the grounding line a single element
     ! behind the calving front) that otherwise run away through the Glen
     ! shear-thinning feedback (strain rate explodes, viscosity collapses).
     ! The ice-front nodes are flagged once, here.
     ! Requires "Ice Front = Logical True" on the calving-front BC.
     ApplyFrontFriction = GetLogical( BC, 'Tiny shelf drag', GotIt )
     IF (.NOT. GotIt) ApplyFrontFriction = .FALSE.
     IF (ApplyFrontFriction) THEN
        IF (TRIM(GLtype) /= 'discontinuous') THEN
           CALL Warn(USF_Name, '"Tiny shelf drag" only active with &
                &"Grounding Line Definition = discontinuous"; switching it off')
           ApplyFrontFriction = .FALSE.
        ELSE
           CALL Info(USF_Name, 'Applying friction under ice-front slivers &
                &(discontinuous add-on)', Level=3)
           ALLOCATE( IceFrontNode( Model % Mesh % NumberOfNodes ) )
           IceFrontNode = .FALSE.
           CurElement => Model % CurrentElement
           DO tt = 1, Model % NumberOfBoundaryElements
              Element => GetBoundaryElement(tt)
              IF (ParEnv % myPe .NE. Element % partIndex) CYCLE
              ElemBC => GetBC(Element)
              IF (.NOT. ASSOCIATED(ElemBC)) CYCLE
              IF (GetLogical(ElemBC, 'Ice Front', GotIt)) THEN
                 n = GetElementNOFNodes(Element)
                 IceFrontNode( Element % NodeIndexes(1:n) ) = .TRUE.
              END IF
           END DO
           Model % CurrentElement => CurElement
        END IF
     END IF
  ENDIF
  
  IF(Sl_Law(1:10) == 'prescribed') THEN
    IF(Sl_Law(1:16) == 'prescribed value') THEN
      FrictionValue = ListGetConstReal(BC, 'Friction Value', UnfoundFatal=.TRUE.)
    ELSE
      FrictionVarName = GetString( BC, 'Friction Variable Name', GotIt )
      IF(.NOT. GotIt) CALL Fatal(USF_Name, 'Prescribed friction requested but no &
           "Friction Variable Name" found!')
      FrictionVar => VariableGet(Model % Mesh % Variables, FrictionVarName)
      IF(ASSOCIATED(FrictionVar)) THEN
        FrictionValues => FrictionVar % Values
        FrictionPerm => FrictionVar % Perm
      ELSE
        WRITE(Message, '(A,A)') 'Unable to find variable: ',FrictionVarName
        CALL Fatal(USF_Name, Message)
      END IF
    END IF
  END IF


  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
  ! First time step for a New time
  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
  
  IF ( t > told ) THEN
     told = t
     yesChange = .TRUE.
     relChangeOld = relChange
  END IF
  
  ! to use the non detachment possibility when a grounded node is too far from the grounding line
  ! and positioned on a well below sea level bedrock
  IF (thresh.GT.0.0) THEN
     DistanceVar => VariableGet( Model % Mesh % Variables, 'Distance',UnFoundFatal=UnFoundFatal)
     Distance => DistanceVar % Values
     DistancePerm => DistanceVar % Perm
  END IF
  
  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
  ! Look at the convergence of the FlowSolver.
  ! If relative change < TestContact, test if traction occurs. To apply one time
  !
  ! Only to release contact between bed and ice as hydrostatic pressure is higher than normal stress
  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

  Normal = 0.0_dp
  Fwater = 0.0_dp
  Fbase = 0.0_dp

  IF ( (relChange.NE.relChangeOld) .AND. (relchange.GT.0.0_dp) .AND. & 
       &   (yesChange) .AND. GLmoves ) THEN
     ! Change the basal condition just once per timestep
     yesChange = .FALSE.

     CALL Info(USF_name,'FLOW SOLVER HAS SLIGHTLY CONVERGED: look for new basal conditions', Level=3)

     VarSurfResidual => VariableGet( Model % Mesh % Variables, FlowLoadsName, UnFoundFatal=UnFoundFatal)
     ResidPerm => VarSurfResidual  % Perm
     ResidValues => VarSurfResidual % Values

     NormalVar => VariableGet(Model % Variables,'Normal Vector',UnFoundFatal=UnFoundFatal)
     NormalPerm => NormalVar % Perm
     NormalValues => NormalVar % Values
     
     !Force exerted by the water, computed for each good boundary nodes (whatever on the bed or floating)
     !From GetHydrostaticLoads
     
     HydroVar => VariableGet( Model % Mesh % Variables, TRIM(HydroName),UnFoundFatal=UnFoundFatal)
     Hydro => HydroVar % Values
     HydroPerm => HydroVar % Perm

     ! periodic copies of the three inputs of the test (the variables are not changed)
     IF (PeriodicContact) THEN
        IF (ALLOCATED(PLoads)) DEALLOCATE(PLoads)
        ALLOCATE(PLoads(SIZE(VarSurfResidual % Values)))
        PLoads = VarSurfResidual % Values
        CALL PeriodicSymmetrize(Model, PLoads, ResidPerm, VarSurfResidual % DOFs, 'folded', npairs)
        IF (npairs > 0) THEN
           ResidValues => PLoads

           IF (ALLOCATED(PHydro)) DEALLOCATE(PHydro)
           ALLOCATE(PHydro(SIZE(HydroVar % Values)))
           PHydro = HydroVar % Values
           CALL PeriodicSymmetrize(Model, PHydro, HydroPerm, HydroVar % DOFs, 'split', npairs)
           Hydro => PHydro

           IF (ALLOCATED(PNormal)) DEALLOCATE(PNormal)
           ALLOCATE(PNormal(SIZE(NormalVar % Values)))
           PNormal = NormalVar % Values
           nd = NormalVar % DOFs
           CALL PeriodicSymmetrize(Model, PNormal, NormalPerm, nd, 'mean', npairs)
           DO kk = 1, SIZE(PNormal) / nd
              nrm = SQRT(SUM(PNormal(nd*(kk-1)+1 : nd*kk)**2))
              IF (nrm > 0.0_dp) PNormal(nd*(kk-1)+1 : nd*kk) = PNormal(nd*(kk-1)+1 : nd*kk) / nrm
           END DO
           NormalValues => PNormal
           CALL Info(USF_Name, 'Periodic test: '//I2S(npairs)//' periodic pairs', Level=4)
        END IF
     END IF
     
     ! Retreat of the Grounding line if Hydro loads higher than residual values
     GL_retreat = 0

     CurElement => Model % CurrentElement
     DO tt = 1, Model % NumberOfBoundaryElements

        Element => GetBoundaryElement(tt)
        IF (ParEnv % myPe .NE. Element % partIndex) CYCLE
        n = GetElementNOFNodes(Element)

        CALL GetElementNodes(Nodes, Element)

        IF (ANY(GroundedMaskPerm(Element % NodeIndexes(1:n))==0)) CYCLE
        DO ii = 1,n

           Nn = GroundedMaskPerm(Element % NodeIndexes(ii))
           ! the grounded mask is not defined here
           IF (Nn==0) CYCLE
           IF (GroundedMask(Nn) < -0.5_dp) CYCLE
           
           jj = Element % NodeIndexes(ii)
           
           ! comparison between water load and reaction
           
           Normal = NormalValues(DIM*(NormalPerm(jj)-1)+1 : DIM*NormalPerm(jj))
           Fwater = Hydro(DIM*(HydroPerm(jj)-1)+1 : DIM*HydroPerm(jj))
           Fbase = ResidValues((DIM+1)*(ResidPerm(jj)-1)+1 : (DIM+1)*ResidPerm(jj)-1)

           ! comparison between water pressure and bed action
           comp =  SUM( Fwater * Normal ) + SUM( Fbase * Normal )
           
           IF (comp .GE. 0.0_dp) THEN
              IF (thresh.LE.0.0_dp) THEN
                 GroundedMask(Nn) = -1.0_dp
                 GL_retreat = GL_retreat + 1
                 WRITE(Message,*)'Retreat of the Grounding Line : ', Nodes % x(ii), Nodes % y(ii)
                 CALL INFO(USF_Name, Message, Level=4)
              ELSE
                 IF ( Distance(DistancePerm(Element % NodeIndexes(ii))).LE.thresh ) THEN
                    GroundedMask(Nn) = -1.0_dp
                    GL_retreat = GL_retreat + 1
                    WRITE(message,*)'Retreat of the Grounding Line : ', Nodes % x(ii), Nodes % y(ii)
                    CALL INFO(USF_Name, Message, Level=4)
                 END IF
              END IF
           END IF
        END DO
        
     END DO
     Model % CurrentElement => CurElement
     
     ! with the previous step
     ! Some 0 (Grounding line) may have been replaced by -1 (floating nodes)
     ! here replacement of some 1 by 0's
     
     IF (GL_retreat.GT.0) THEN
        CurElement => Model % CurrentElement
        DO tt = 1, Model % NumberOfBoundaryElements
           
           Element => GetBoundaryElement(tt)
           IF (ParEnv % myPe .NE. Element % partIndex) CYCLE
           n = GetElementNOFNodes(Element)
           
           CALL GetElementNodes(Nodes, Element)
           MSum = 0
           ZSum = 0
           
           IF (ANY(GroundedMaskPerm(Element % NodeIndexes(1:n))==0)) CYCLE
           DO ii = 1,n
              
              Nn = GroundedMaskPerm(Element % NodeIndexes(ii))
              ! the grounded mask is not defined here
              IF (Nn==0) CYCLE
              MSum = MSum + INT(GroundedMask(Nn))
              IF (GroundedMask(Nn)==0.0_dp) ZSum = ZSum + 1
              
           END DO
           
           IF (MSum+ZSum .LT. n) THEN
              DO ii=1,n
                 Nn = GroundedMaskPerm(Element % NodeIndexes(ii))
                 IF (Nn==0) CYCLE
                 
                 IF (GroundedMask(Nn)==1.0_dp) THEN
                    GroundedMask(Nn)=0.0_dp
                 END IF

              END DO
           END IF
           
        END DO
        Model % CurrentElement => CurElement
     END IF

     ! the grounded mask the same on all periodic copies (floating / grounding line if any copy is)
     IF (PeriodicContact) THEN
        CALL PeriodicSymmetrize(Model, GroundedMaskVar % Values, GroundedMaskPerm, 1, 'min', npairs)
     END IF
  END IF
  
  relChangeOld = relChange  
  
  
  IF (GroundedMaskPerm(nodenumber) > 0) THEN
  ! for the bottom surface, where the GroundedMask is defined
     cond = GroundedMask(GroundedMaskPerm(nodenumber))
     
  ! Definition of the Grounding line in term of friction 
  ! If GLtype = Last Grounded -> Bdrag = 0 if Nodal Mask < 0
  ! If GLtype = First Floating -> Bdrag = 0 if Nodal Mask <=0
  ! If GLtype = Discontinuous -> Bdrag = 0 if at one node of the element Mask<=0

     Friction = .FALSE.
     SELECT CASE(GLtype)
     CASE('last grounded')
        IF (cond > -0.5) Friction = .TRUE.  
     CASE('first floating')
        IF (cond > 0.5) Friction = .TRUE. 
     CASE('discontinuous')
        BoundaryElement => Model % CurrentElement
        IF (ALL(GroundedMask(GroundedMaskPerm(BoundaryElement % NodeIndexes))>-0.5)) THEN
           Friction = .TRUE.
        ELSE IF (ApplyFrontFriction) THEN
           ! sliver add-on: keep friction if every floating node of this
           ! element sits on the ice front, otherwise leave it free-slip
           Friction = .TRUE.
           DO ii = 1, GetElementNOFNodes(BoundaryElement)
              jj = BoundaryElement % NodeIndexes(ii)
              Nn = GroundedMaskPerm(jj)
              IF (Nn == 0) CYCLE
              IF (GroundedMask(Nn) < -0.5_dp) THEN
                 IF (.NOT. IceFrontNode(jj)) THEN
                    Friction = .FALSE.
                    EXIT
                 END IF
              END IF
           END DO
        END IF
     CASE DEFAULT
        WRITE(Message, '(A,A)') 'GL type not recognised ', GLtype 
        CALL FATAL( USF_Name, Message)
     END SELECT

     IF (Friction) THEN
        ! grounded node
        SELECT CASE(Sl_law)
        CASE ('weertman')
           Bdrag = Sliding_weertman(Model, nodenumber, y)
        CASE ('budd')
           Bdrag = Sliding_Budd(Model, nodenumber, y)
        CASE ('coulomb')
           Bdrag = Friction_Coulomb(Model, nodenumber, y)
        CASE('prescribed beta2')
           Bdrag = FrictionValues(FrictionPerm(nodenumber))**2.0_dp
        CASE('prescribed power')
           Bdrag = 10.0_dp**FrictionValues(FrictionPerm(nodenumber))
        CASE('prescribed variable')
           Bdrag = FrictionValues(FrictionPerm(nodenumber))
        CASE('prescribed value')
           Bdrag = FrictionValue
        CASE DEFAULT
           WRITE(Message, '(A,A)') 'Sliding law not recognised ',Sl_law
           CALL FATAL( USF_Name, Message)
        END SELECT
        ! ESS water-dependent sliding: on a melting bed (T >= Tm - tol) the Weertman coefficient beta times
        !   f = phi + (1 - phi) / (1 + r),  r = beta |u| / (C N)
        ! N the sheet's effective pressure ('Water Sliding N Variable', default "Effective Pressure Output"), C ('Water
        ! Sliding C', > 0 switches it on) where the water starts to matter, phi ('Water Sliding Floor', default 0.5) the
        ! least f: at most 1/phi times faster at a given stress. f -> 1 for N -> infinity; below melting f = 1 (today's law).
        ! The phi = 0 limit is the regularised Coulomb law (tau_b -> C N). Read at every call: elmer_overrides.txt can
        ! change it in a running job (from the next run).
        IF ( TRIM(Sl_law) == 'weertman' ) THEN
           wsC = ListGetConstReal( BC, 'Water Sliding C', GotIt )
           IF ( GotIt .AND. wsC > 0.0_dp ) THEN
              wsPhi = ListGetConstReal( BC, 'Water Sliding Floor', GotIt )
              IF ( .NOT. GotIt ) wsPhi = 0.5_dp
              wsPhi = MIN( MAX( wsPhi, 0.0_dp ), 1.0_dp )
              wsTol = ListGetConstReal( BC, 'Water Sliding Melting Tolerance', GotIt )
              IF ( .NOT. GotIt ) wsTol = 1.0e-3_dp
              wsTm = ListGetConstReal( BC, 'Water Sliding Melting Temperature', GotIt )
              IF ( .NOT. GotIt ) wsTm = 273.15_dp
              wsNName = ListGetString( BC, 'Water Sliding N Variable', GotIt )
              IF ( .NOT. GotIt ) wsNName = 'Effective Pressure Output'
              IF ( .NOT. wsLogged ) THEN
                 WRITE( Message, '(A,ES10.3,A,F6.3,A,A,A,F8.3,A)' ) 'water sliding: C ', wsC, ', floor ', wsPhi, &
                      ', N from "', TRIM(wsNName), '", on T >= ', wsTm - wsTol, ' K'
                 CALL Info( USF_Name, Message, Level=1 )
                 wsLogged = .TRUE.
              END IF
              wsTVar => VariableGet( Model % Mesh % Variables, 'Temperature' )
              wsNVar => VariableGet( Model % Mesh % Variables, TRIM(wsNName) )
              wsVVar => VariableGet( Model % Mesh % Variables, TRIM(FlowSolutionName) )
              IF ( ASSOCIATED(wsTVar) .AND. ASSOCIATED(wsNVar) .AND. ASSOCIATED(wsVVar) ) THEN
                 IF ( wsTVar % Perm(nodenumber) > 0 .AND. wsNVar % Perm(nodenumber) > 0 .AND. &
                      wsVVar % Perm(nodenumber) > 0 ) THEN
                    wsT = wsTVar % Values( wsTVar % Perm(nodenumber) )
                    IF ( wsT >= wsTm - wsTol ) THEN
                       wsN = wsNVar % Values( wsNVar % Perm(nodenumber) )
                       wsdofs = wsVVar % DOFs
                       wsU = 0.0_dp
                       DO wsk = 1, MIN( DIM, wsdofs - 1 )
                          wsU = wsU + wsVVar % Values( wsdofs * ( wsVVar % Perm(nodenumber) - 1 ) + wsk )**2
                       END DO
                       wsU = SQRT( wsU )
                       IF ( wsN > 0.0_dp ) THEN
                          wsR = Bdrag * wsU / ( wsC * wsN )
                          Bdrag = Bdrag * ( wsPhi + ( 1.0_dp - wsPhi ) / ( 1.0_dp + wsR ) )
                       ELSE
                          Bdrag = Bdrag * wsPhi
                       END IF
                    END IF
                 END IF
              END IF
           END IF
        END IF
     ELSE
        ! floating node
        Bdrag = 0.0_dp
     END IF
  ELSE
     ! for other surfaces, typically for lateral surfaces within buttressing experiments
     Bdrag = Sliding_weertman(Model, nodenumber, y)
  END IF
END FUNCTION SlidCoef_ContactPeriodic


