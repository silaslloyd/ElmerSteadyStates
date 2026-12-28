"""
The Elmer time-step map: x -> Phi(x) by one `mpirun ElmerSolver` run of elmer/steady_template.sif.

Each evaluation gets its own run directory under <work>/runs/. The driver writes
    parameters.lua   the case's parameters.lua with the continuation parameter overridden
    state_in.bin     the state (Temperature, Zs) and the frozen fields, merged, sorted by global node
    run.sif          the template with the placeholders filled in
runs Elmer there, and reads state_out.bin.<partition> back. Completed evaluations are cached by a
hash of (state, parameter, map settings, inputs), so a restarted job repeats no Elmer runs.
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import shlex
import shutil
import subprocess
import time
import uuid

import numpy as np

from .model import IluTooLarge, MapSpec, Model, ModelFailure, SlowStokes
from .statefile import (Records, StateLayout, find_name, merge_partitions, partition_files,
                        write_state_file)

log = logging.getLogger("ess")

PLACEHOLDER = re.compile(r"__[A-Z0-9_]+__")


def override_lua_assignment(text: str, name: str, value) -> str:
    """Replace the right-hand side of the first top-level `name = ...` in a Lua parameter file.
    Later lines that use `name` (derived quantities) then see the new value."""
    pat = re.compile(rf"^(\s*){re.escape(name)}(\s*)=(?!=)[^\n]*$", re.M)
    m = pat.search(text)
    if not m:
        raise KeyError(f"parameter '{name}' is not assigned in parameters.lua")
    line = f"{m.group(1)}{name} = {float(value)!r}   -- set by ElmerSteadyStates"
    return text[:m.start()] + line + text[m.end():]


class ElmerModel(Model):
    def __init__(self, cfg, layout: StateLayout | None = None, frozen: Records | None = None):
        self.cfg = cfg
        e = cfg["elmer"]
        self.repo = cfg["_repo"]
        self.work = cfg["_work"]
        self.case_dir = cfg["paths"]["case_dir"]
        # marine flowline ([case] geometry = "marine"): ice shelf, sea pressure, frozen grounded mask
        self.marine = cfg.get("case", {}).get("geometry", "land") == "marine"
        # [case] geometry = "slab": a parallel-sided slab, periodic in x and y (ess/case.py slab_geometry, slab_geo),
        # run on the marine template with the whole bed grounded: the front (x = L) the periodic image of the inflow
        # (x = 0) as side 2 of side 1, no sea pressure, no accumulation, gravity tilted by [case] slab_slope_deg in
        # the x-z plane (the bed flat in the model frame), sea level far below the bed (nothing floats). See _slab.
        self.slab = cfg.get("case", {}).get("geometry", "land") == "slab"
        if self.slab:
            self.marine = True
        self.template = cfg["_path"](e.get("template", "elmer/steady_template_marine.sif" if self.marine
                                           else "elmer/steady_template.sif"))
        self.buoyancy_lib = cfg["_path"](e.get("buoyancy_lib", "elmer/Buoyancy"))
        # marine: Min Zb = bedrock (the floating base stops on the bed; without it, ice piling up at the
        # frozen grounding line pushed the base hundreds of metres through the bed in a spin-up)
        self.zb_limiter = bool(e.get("zb_limiter", True))
        # grounding line: "frozen" (mask from the state, smooth map: Newton, continuation) or "contact"
        # (ElmerStreams: moves every step; `ess run` uses it for spin-ups unless --gl frozen)
        self.gl_mode = str(e.get("gl_mode", "frozen"))
        # Stokes nonlinear iterations with the contact grounding line: SlidCoef_Contact ungrounds a node during the
        # Stokes solve (mask -1), and only a second iteration solves again without the zero normal velocity there.
        # With one iteration the base never leaves the bed and the grounding line cannot retreat (it still
        # advances: grounding is geometric). ElmerStreams Marine_Term: Nonlinear System Max Iterations = 2.
        self.contact_stokes_iters = int(e.get("contact_stokes_iterations", 2))
        # DEFAULT "elmerstreams" (was "elmerice" until Nov 2026): Elmer/Ice's stock SlidCoef_Contact only tests for
        # ungrounding when relChange < Test Contact Tolerance, and with the linear Stokes problem of the flowline runs
        # that test may stay silent (cause not confirmed): the 50 kyr temperate spin-up of the extended strip stopped at a grounding line of
        # 1039.25 km whose last grounded column was thinner than flotation (H/H_f 0.989, N/ref 0.52 against 0.93 and
        # H/H_f 1.000 with the ElmerStreams test, which retreated). ElmerStreams' test runs after the first iteration.
        # the contact sliding function without periodic sides: "elmerice" (Elmer/Ice's SlidCoef_Contact: the
        # ungrounding test only once Stokes has converged to Test Contact Tolerance) or "elmerstreams" (ElmerStreams'
        # contact.f90, here elmer/ContactPeriodic.F90 with Periodic Contact = False: the test after the first
        # iteration; needs PeriodicGL.so). Either tests from the second Stokes iteration of a step only.
        self.contact_function = str(os.environ.get("ESS_CONTACT_FUNCTION") or e.get("contact_function", "elmerstreams"))   # env: tests
        # [elmer] sea_level_param = true: sea level is the Lua parameter ess_sl (m, default 0; e.g. --lua ess_sl=50)
        # in the constants (hydrostatic loads of the contact) and every material (sea pressure), not a fixed 0
        self.sea_level_param = bool(e.get("sea_level_param", False)) or os.environ.get("ESS_SEA_LEVEL_PARAM") == "1"
        if self.slab:              # the sea far below the flat bed (Lua ess_sl, set below): nothing floats
            self.sea_level_param = True
        # [elmer] vertical_refine = k (integer, default 1): k times the template's extruded layers, every layer split
        # in k (Extruded Mesh Levels 50 k + 1, the bedrock/filler and filler/ice BC layers 27 k + 1 and 28 k + 1, so
        # the old levels stay where they were); states of different k do not carry over node for node
        self.vertical_refine = int(e.get("vertical_refine", 1))
        # sea_level_schedule ([(t, sl), ..], ess run --sea-level): sea level a piecewise-linear function of time in
        # the run (Lua ess_sl_t(Time + time_offset): Sea Level = Variable Time in the constants and materials), read
        # each time step by the sea pressure (Buoyancy SeaPressure) and the SSA shelf's flotation (FSSSAShelf)
        self.sea_level_schedule = None
        self.time_offset = 0.0
        # accum_schedule ([(t, f), ..], ess run --accumulation): the accumulation aDIM times a piecewise-linear factor
        # of time (Lua ess_acc_t(Time + time_offset), the same offset as the sea level): every "= Real #aDIM" of the
        # template becomes "= Variable Time, Real Lua aDIM*ess_acc_t(t)" (e.g. a boosted accumulation while growing
        # a sheet from thin ice)
        self.accum_schedule = None
        # ESS_MESH_DB (jobs MESH_DB): another footprint in the case dir, e.g. one made by `ess remesh`
        self.mesh_db = os.environ.get("ESS_MESH_DB") or e.get("mesh_db", "footprint")
        self.ess_lib = cfg["_path"](e.get("ess_lib", "elmer/SteadyStateIO"))
        # ESS_ELMER_LIBDIR=DIR: ESS's own Elmer libraries from DIR instead (e.g. elmer/checked: built with bounds checks)
        self._libdir = os.environ.get("ESS_ELMER_LIBDIR")
        if self._libdir:
            self.ess_lib = os.path.join(self._libdir, os.path.basename(self.ess_lib))
        # [elmer] stokes_rotate_guess: rotate the Stokes initial guess to the normal-tangential frame before every
        # (monolithic) linear solve (elmer/RotateGuess.F90: Elmer passes it unrotated, so warm starts - the previous
        # time step - begin far worse than a zero guess at every normal-tangential bed node)
        self.stokes_rotate_guess = bool(e.get("stokes_rotate_guess", False))
        self.ess_utils = cfg["_path"](e.get("ess_utils", "elmer/ess_utils.lua"))
        self.params_file = cfg["_path"](cfg.get("case", {}).get("parameters", "case/parameters.lua"))
        # ESS_NPROCS / ESS_MPIRUN (environment) override [elmer] n_procs / mpirun: several drivers in one batch
        # job, each with its own share of the cores (jobs/stokes_tests_*.cmd)
        self.n_procs = (int(os.environ.get("ESS_NPROCS", 0)) or int(e.get("n_procs", 0))
                        or int(os.environ.get("SLURM_NTASKS", "1")))
        self.mpirun = os.environ.get("ESS_MPIRUN") or e.get("mpirun", "mpirun -np {n}")
        self.solver = e.get("solver", "ElmerSolver")
        # seconds per Elmer run; env ESS_ELMER_TIMEOUT (long single runs with VTU output instead of chunks)
        self.timeout = float(os.environ.get("ESS_ELMER_TIMEOUT") or e.get("timeout", 6 * 3600))
        self.keep_runs = bool(e.get("keep_runs", False)) or os.environ.get("ESS_KEEP_RUNS") == "1"
        self.use_cache = bool(e.get("cache", True)) and os.environ.get("ESS_NO_CACHE") != "1"
        # free-surface time stepping (env overrides for tests):
        # [elmer] fssa (ESS_FSSA): the FSSA flag on the surface and the base: "full" (default), "normal",
        #   "transposed", "none" (no stabilisation: FSSA Theta 0), or "adapted" (a collaborator's implicit variant:
        #   elmer/ESSIncompressibleNS.F90 instead of IncompressibleNSVec; from the second coupled iteration of a step
        #   on, the accumulation term replaced by - theta dt (u_prev . n) rho g)
        # [elmer] fs_coupled (ESS_FS_COUPLED=1): the mesh mapping (StructuredMeshMapper) and both free surfaces in the
        #   coupled loop with Stokes (Exec Always instead of Before / After Timestep), iterated up to [map]
        #   coupled_iters times per step (env ESS_COUPLED_ITERS) until the Steady State tolerances are met: an
        #   implicit free surface, kept stable by the FSSA
        self.fssa = str(os.environ.get("ESS_FSSA") or e.get("fssa", "full")).lower()
        if self.fssa not in ("full", "normal", "transposed", "none", "adapted"):
            raise ValueError(f"[elmer] fssa must be full, normal, transposed, none or adapted, not {self.fssa!r}")
        self.fs_coupled = (os.environ.get("ESS_FS_COUPLED") or str(e.get("fs_coupled", ""))).lower() in ("1", "true")
        # warm start (ess run --warm-start): records (e.g. Velocity 1..3, Pressure) set by StateRead at the start
        # of the run, so the first Stokes solve starts from them instead of zero
        self.warm_records = {}
        self.diagnostics = list(e.get("diagnostics", []))
        self.extra_subs = dict(e.get("substitutions", {}))
        self.vtu = bool(e.get("vtu", False))
        # env ESS_FRICTION_HEAT (jobs FRICTION_HEAT): loads | flux | none (no frictional heating at the bed)
        self.friction_heat = str(os.environ.get("ESS_FRICTION_HEAT") or e.get("friction_heat", "flux"))
        self.strain_heat = bool(e.get("strain_heat", False))
        if os.environ.get("ESS_STRAIN_HEAT") is not None:     # env (tests): 0 / 1 overrides [elmer] strain_heat
            self.strain_heat = os.environ["ESS_STRAIN_HEAT"] not in ("0", "", "false", "False")
        # [elmer] strain_heat_positive (env ESS_STRAIN_HEAT_POSITIVE=1): the strain heating as a heat source only where it
        # is positive. DeformationalHeatSolver projects 2 eta e:e onto the nodes with the consistent mass matrix, which
        # overshoots below zero next to sharp gradients (the grounding line): negative "strain heating" cools the ice
        # there. Off by default (runs and caches unchanged).
        self.strain_heat_positive = (os.environ.get("ESS_STRAIN_HEAT_POSITIVE") or
                                     str(e.get("strain_heat_positive", ""))).lower() in ("1", "true")
        # [elmer] heat_limiter (env ESS_HEAT_LIMITER=1): the ice temperature capped at melting, T <= T0, by Elmer's
        # soft limiter in the heat solve (the excess heat then shows in the heat loads: what would melt), with the
        # limiter's active set iterated within each step (up to heat_limiter_iterations, default 50). Off by
        # default: the cap is not smooth, the Newton map must be (steady states with ice above melting are then
        # rejected by the mask checks instead). For steady heat solves on a fixed geometry.
        self.heat_limiter = (os.environ.get("ESS_HEAT_LIMITER") or str(e.get("heat_limiter", ""))).lower() in ("1", "true")
        self.heat_limiter_iters = int(e.get("heat_limiter_iterations", 50))
        # [elmer] convection = false (env ESS_NO_CONVECTION=1): the ice's heat equation without advection (Convection =
        # "None"), e.g. to see what advection does to a steady temperature. Default: advection on ("Computed")
        self.no_convection = (os.environ.get("ESS_NO_CONVECTION") == "1" or e.get("convection", True) is False)
        # heat-only runs (`ess temperate-sweep --heat-only`): the free surface is not solved, so the geometry
        # stays as in the input state; Stokes still runs (same velocity every step on a frozen geometry
        # when nothing in the flow depends on temperature)
        self.heat_only = False
        # [elmer] cartesian_bed (test): the bed condition in x/y/z instead of normal-tangential (N-T) components:
        # vertical velocity 0 where grounded, Weertman sliding on u and v, the sea spring on w. For nearly flat beds
        # only (it takes the bed normal as vertical); for testing linear solvers whose N-T handling is in doubt
        # (Elmer's block solver before 2026-10-14). Frozen grounding line only (the contact one needs N-T).
        self.cartesian_bed = bool(e.get("cartesian_bed", False))
        # Elmer's output level ([elmer] output_level, default 3); e.g. 7 shows the block solver and its iterations
        self.output_level = int(e.get("output_level", 3))
        # Stokes-only runs (`ess run --stokes-only`): no heat solve and no strain heating, so the temperature
        # stays as in the input state; Stokes and the free surface run (the geometry with the flow, for a bed
        # whose sliding does not depend on temperature: fully temperate, or cold enough that the factor is capped)
        self.stokes_only = False
        # [elmer] min_zs (m above sea level): the surface limiter Min Zs = max(bed + 5, min_zs), so over a bed
        # below sea level the ice is at least as thick as the water is deep (a marine-like thickness);
        # unset: Min Zs = bed + 5 (the run inputs, and so the cached runs, are unchanged)
        mz = e.get("min_zs")
        self.min_zs_expr = "tx[0] + 5" if mz is None else f"max(tx[0] + 5, {float(mz)!r})"
        # surface temperature: "constant" (Tsurf everywhere) or "snout" (Tsurf where the ice is thicker
        # than snout_thickness, linear to T0 at zero thickness: ElmerStreams' warm snout)
        self.surface_temp = str(e.get("surface_temp", "constant"))
        # surface Robin condition k dT/dn = h (T_ext - T): h ("Heat transfer coefficient", ElmerStreams: 1)
        self.surface_transfer = float(e.get("surface_transfer", 1.0))
        # the kind of surface condition: "dirichlet" (T = the surface temperature) or "robin" (the transfer
        # condition above). Default: dirichlet on the marine template, robin on the land one
        self.surface_bc = str(e.get("surface_bc", "dirichlet" if self.marine else "robin"))
        if self.surface_bc not in ("dirichlet", "robin"):
            raise ValueError(f"[elmer] surface_bc must be 'dirichlet' or 'robin', not {self.surface_bc!r}")
        # bed under the unglaciated 30 m layer beyond the margin (GroundedMask 0): "flux" (geothermal +
        # friction, like the glaciated bed) or "melting" (T = T0, as ElmerStreams' tempbc)
        self.unglaciated_bed = str(e.get("unglaciated_bed", "flux"))
        if self.unglaciated_bed not in ("flux", "melting"):
            raise ValueError(f"[elmer] unglaciated_bed must be 'flux' or 'melting', not {self.unglaciated_bed!r}")
        if self.surface_temp not in ("constant", "snout"):
            raise ValueError(f"[elmer] surface_temp must be 'constant' or 'snout', not {self.surface_temp!r}")
        # linear solvers: "direct" (MUMPS) or "iterative" (Krylov + ILU, tolerance iterative_tol)
        self.linear_stokes = os.environ.get("ESS_LINEAR_STOKES") or str(e.get("linear_stokes", "direct"))
        # "block": the keywords of this file go into the Stokes solver section verbatim (block preconditioning)
        self.stokes_block_file = os.environ.get("ESS_STOKES_BLOCK_FILE") or str(e.get("stokes_block_file", "elmer/stokes_block.sif.in"))
        self.linear_heat = str(e.get("linear_heat", "direct"))
        # [elmer] mumps_workspace (percent): extra MUMPS workspace for the Stokes solve (Mumps Percentage Increase
        # Working Space); MUMPS stops with INFO(1) = -9 when its estimate is too small, e.g. as the grounding line
        # moves and the pivoting changes. Unset: MUMPS' default (the run inputs, and so the caches, unchanged)
        self.mumps_workspace = int(e.get("mumps_workspace", 0))
        # [elmer] linear_free_surface: "direct" (the template, default) or "iterative" (BiCGStab + ILU1)
        self.linear_free_surface = str(e.get("linear_free_surface", "direct"))
        self.iterative_tol = float(e.get("iterative_tol", 1e-10))
        # ESS_STOKES_PREC / ESS_STOKES_ELEMENT / ESS_LINEAR_STOKES: override the config's (e.g. a cheaper 3D test)
        self.stokes_precond = os.environ.get("ESS_STOKES_PREC") or str(e.get("stokes_preconditioner", "ILU2"))
        self.ilut_tol = float(e.get("ilut_tolerance", 1e-4))     # drop tolerance for ILUT
        # "P2/P1" (default) or "Stabilized" (P1/P1 with stabilisation: far easier for ILU-preconditioned
        # Krylov solvers, but a different discretisation, so slightly different steady states)
        self.stokes_element = os.environ.get("ESS_STOKES_ELEMENT") or str(e.get("stokes_element", "P2/P1"))
        # [elmer] stokes_solver: Elmer's Stokes module: "nsvec" (IncompressibleNSVec, the default), "flowsolve" (the
        # classic FlowSolve that Elmer/Ice has long used) or "ins" (IncompressibleNS, NSVec's non-vectorised
        # predecessor). Same variable (Flow Solution[Velocity:3 Pressure:1]), boundary conditions and loads.
        self.stokes_solver = str(e.get("stokes_solver", "nsvec"))
        # [elmer] sea_spring_dt (years, marine): the time step in the sea-pressure spring at the shelf base and front
        # (Buoyancy SeaSpring, rho_w g dt n; Elmer/Ice's "Sea Spring Timestep Size"), fixed instead of the run's dt.
        # Tiny steps (e.g. 1e-4 yr at a run's start) make that spring ~0 and Stokes nearly singular under floating
        # ice; a fixed spring keeps them well-posed but damps the free surface more in those steps. Env
        # ESS_SEA_SPRING_DT overrides (tests). Unset: the run's dt (as before)
        ssd = os.environ.get("ESS_SEA_SPRING_DT") or e.get("sea_spring_dt")
        self.sea_spring_dt = None if ssd in (None, "") else float(ssd)
        # EXPERIMENTAL [elmer] shelf_cut_km (marine): Elmer's passive elements (as Elmer/Ice FS-SSA coupling): the ice
        # elements beyond x = shelf_cut_km are passive for Stokes; shelf_cut_target (default true): the face between
        # active and passive elements is a "Passive Target" boundary with a free-floating shelf's stress (see
        # _shelf_cut). Crashed in the first tests (jobs/passive_tests.cmd diagnoses it); jobs/scaling_tests.cmd cuts
        # the mesh instead ([case] front_km).
        sc = e.get("shelf_cut_km")
        self.shelf_cut_x = None if sc is None else float(sc) * 1e3
        self.shelf_cut_target = bool(e.get("shelf_cut_target", True))
        # [elmer] fs_ssa_km (marine; env ESS_FS_SSA_KM overrides): a MOVING full-Stokes region. Every time step the
        # horizontal distance of every node to the current grounding line is computed (elmer/GLDistance.F90, from
        # GroundedMask); ice more than fs_ssa_km beyond it is passive for Stokes, and the face between active and
        # passive ice carries the normal stress of a free-floating, laterally uniform shelf (as shelf_cut_target:
        # exact for an unbuttressed shelf, e.g. between free-slip walls). STAGE 1: the passive shelf keeps its last
        # velocities (no SSA solve yet), so its geometry evolves with them.
        fs = os.environ.get("ESS_FS_SSA_KM") or e.get("fs_ssa_km")
        self.fs_ssa_x = None if fs in (None, "") else float(fs) * 1e3
        # [elmer] fs_ssa_update_km (env ESS_FS_SSA_UPDATE, default 1; 0: every step): the full-Stokes region is measured
        # from a reference grounding line, renewed only when the grounding line has moved this far from it (anywhere).
        # In between the active/passive set stays fixed, so the Stokes ILU factors are not rebuilt every step for a
        # boundary creeping by metres (on an unstructured mesh some nodes cross any fixed distance every step). The
        # region then reaches fs_ssa_km -+ this beyond the grounding line.
        up = os.environ.get("ESS_FS_SSA_UPDATE")
        if up in (None, ""):
            up = e.get("fs_ssa_update_km", 1.0)
        self.fs_ssa_update = float(up) * 1e3
        # [elmer] fs_ssa_shelf (env ESS_FS_SSA_SHELF): "frozen" (default: stage 1 above) or "ssa": the passive shelf
        # solved by the shallow-shelf approximation every step (GLDistance.F90 FSSSAShelf: inflow from the
        # depth-averaged Stokes velocity on the interface, natural calving front, linear viscous ice), kept in
        # flotation and moved with that velocity, and the interface stress taken from the SSA strain rate instead of
        # the free-floating formula (FSSSALinsolve, "FS SSA Shelf Stress"). Side walls: v = 0 unless periodic_sides.
        self.fs_ssa_shelf = (os.environ.get("ESS_FS_SSA_SHELF") or e.get("fs_ssa_shelf") or "frozen").lower()
        if self.fs_ssa_shelf not in ("frozen", "ssa"):
            raise ValueError(f"[elmer] fs_ssa_shelf must be frozen or ssa, not {self.fs_ssa_shelf!r}")
        # iterative Stokes ([elmer] linear_stokes = "iterative"): tolerance (default iterative_tol) and whether to
        # stop when GCR does not converge (default yes; ElmerStreams' linsys/gcr.sif: 1e-8 and no)
        self.stokes_iterative_tol = os.environ.get("ESS_STOKES_TOL") or e.get("stokes_iterative_tol")   # env: tests
        self.stokes_abort = (os.environ["ESS_STOKES_ABORT"].lower() in ("1", "true", "yes")) if os.environ.get("ESS_STOKES_ABORT") else bool(e.get("stokes_abort_not_converged", True))   # env: tests
        # [lua]: extra global assignments, appended to parameters.lua (they override ess_utils.lua
        # defaults such as ess_Hs / ess_Hmin, which is loaded first)
        self.lua_overrides = {k: repr(float(v)) for k, v in cfg.get("lua", {}).items()}
        # fixed-margin mode: the domain ends at x_end * L (the steady margin, 0.8 L), Zs clamped
        # to bed + edge_thickness there, plain mass balance (no thickness factor)
        c = cfg.get("case", {})
        self.x_end = float(c.get("x_end", 1.0))
        if self.x_end < 1.0:
            self.lua_overrides = {"ess_xend": f"{self.x_end!r} * L",
                                  "ess_Hedge": repr(float(c.get("edge_thickness", 30.0))),
                                  "ess_Hs": "0.0", **self.lua_overrides}
        if self.marine:
            self.lua_overrides = {"ess_marine": "1.0", **self.lua_overrides}
        if self.slab:
            self.slab_alpha = math.radians(float(c.get("slab_slope_deg", 0.1)))
            self.slab_length = float(c["slab_length_km"]) * 1e3
            self.lua_overrides = {"ess_slab_alpha": repr(self.slab_alpha), "ess_sl": "-1.0e5", **self.lua_overrides}
        # [case] sector_angle (degrees): the footprint an annular sector about the vertical axis through the origin
        # (ess/case.py sector_geo), the sides rotational periodic, every x (distance from the divide) in the Lua
        # expressions the radius; [case] accumulation_factor: aDIM times this (sector: 2, see configs/coarse_sector.toml)
        self.sector_angle = float(c["sector_angle"]) if c.get("sector_angle") else None
        # [case] sector_divide_km: an INVERTED sector (the divide the outer arc at this radius, the front inside it):
        # the distance from the divide is divide - r instead of r
        self.sector_divide = float(c["sector_divide_km"]) * 1e3 if c.get("sector_divide_km") else None
        # [case] sector_cut_seed: a CUT sector (jagged sides, not mirrored: ess/case.py sector_geo): the sides found by
        # their BCs / Elmer's projectors instead of by angle, and the seam pairs made active/passive together
        self.sector_cut = self.sector_angle is not None and c.get("sector_cut_seed") is not None
        # jagged periodic sides, on a sector OR a strip ([case] strip_cut_seed): the seam found by Elmer's periodic
        # projectors / the side BCs, never by y = 0 / y = W (the jagged sides' nodes are not there)
        self.cut_sides = self.sector_cut or (c.get("strip_cut_seed") is not None and bool(c.get("periodic_sides")))
        if self.sector_angle and not bool(c.get("periodic_sides", False)):
            raise ValueError("[case] sector_angle: needs periodic_sides = true (rotational periodic sides)")
        acc = float(os.environ.get("ESS_ACCUMULATION_FACTOR") or c.get("accumulation_factor", 1.0))   # env: a test
        if acc != 1.0:
            self.lua_overrides = {"aDIM": f"{acc!r} * aND*ascale", **self.lua_overrides}
        if self.unglaciated_bed == "melting":
            self.lua_overrides = {"ess_ungl_melt": "1.0", **self.lua_overrides}
        if self.surface_temp == "snout":
            self.lua_overrides = {"ess_snoutH": repr(float(e.get("snout_thickness", 100.0))),
                                  "ess_snoutW": repr(float(e.get("snout_smooth", 0.0))),
                                  **self.lua_overrides}
        self.state_vars = list(cfg["state"]["variables"])
        self.frozen_vars = list(cfg["state"].get("frozen", []))
        self.param_name = cfg["parameter"]["name"]
        self.layout = layout
        self.frozen = frozen or {}
        self.nrun = 0
        os.makedirs(os.path.join(self.work, "runs"), exist_ok=True)
        os.makedirs(os.path.join(self.work, "cache"), exist_ok=True)
        with open(self.template) as f:
            self._template_text = f.read()
        with open(self.params_file) as f:
            self._params_text = f.read()
        from .case import eval_lua_parameters
        P = eval_lua_parameters(self.params_file)
        self.rho_ratio = float(P["rhoi"] / P["rhow"]) if "rhoi" in P and "rhow" in P else 920 / 1003.27
        # [case] periodic_sides (marine template): side 2 the periodic image of side 1 for the bedrock, filler and
        # ice (as ElmerStreams' periodic template), no Velocity 2 = 0 on the ice sides; translation [case] width
        # (else parameters.lua Wmesh). The mesh needs ElmerGrid -periodic 0 1 0 (`ess setup` adds it).
        self.periodic_sides = bool(c.get("periodic_sides", False))
        # [elmer] step_check (env ESS_STEP_CHECK=1): elmer/StepCheck.F90 after every time step: the advective CFL
        # number of the surface and the floating base, the largest surface / base change per step, and the
        # free-surface relaxation number (logged with positions; nodal "CFL" and "Step Change" in the states)
        self.step_check = (os.environ.get("ESS_STEP_CHECK") or str(e.get("step_check", ""))).lower() in ("1", "true")
        if self.step_check:
            for nm in ("CFL", "Step Change"):
                if nm not in self.diagnostics:
                    self.diagnostics.append(nm)
        # ESS_REMESH_AUTO=1 (ess run --remesh-auto): elmer/RemeshTrigger.F90 after every step ends the run when the
        # grounding line or the cold/temperate transition comes too close to coarse mesh ("Remesh Distance", a frozen
        # field written by ess remesh); safety distances ESS_REMESH_GL_SAFETY, ESS_REMESH_CT_SAFETY (m),
        # ESS_REMESH_CT_FRACTION
        self.remesh_auto = os.environ.get("ESS_REMESH_AUTO") == "1"
        self.last_remesh = None
        self.width = float(c.get("width", P.get("Wmesh", 1000.0)))
        self.y_elements = int(c.get("y_elements", 1))
        # [case] slide_ybump: the sliding coefficient times 1 + slide_ybump sin(2 pi y / width) (periodic), so the
        # grounding line is not straight across the flow (tests of the periodic sides); 0: off
        self.slide_ybump = float(os.environ.get("ESS_SLIDE_YBUMP") or c.get("slide_ybump", 0.0))   # env: runs continuing
        # [case] slide_ydip (env ESS_SLIDE_YDIP) and slide_ydip_width (km, env ESS_SLIDE_YDIP_WIDTH, the half width e-folding):
        # the sliding coefficient times 1 - slide_ydip exp(-((y - width/2) / w)^2): a dip in the friction in the middle
        # of the width (a stream strip; free-slip walls, e.g. fssa3d/make_config.py). Also in the flux friction heating.
        self.slide_ydip = float(os.environ.get("ESS_SLIDE_YDIP") or c.get("slide_ydip", 0.0))
        self.slide_ydip_width = float(os.environ.get("ESS_SLIDE_YDIP_WIDTH") or c.get("slide_ydip_width", 2.0)) * 1e3
        # [case] slide_ymid / slide_yside (env ESS_SLIDE_YMID / ESS_SLIDE_YSIDE): the sliding coefficient times a cosine across
        # the width, slide_ymid in the middle of the width (y = width/2) and slide_yside at the sides (y = 0, width):
        # (side + mid) / 2 + (side - mid) / 2 cos(2 pi y / width). E.g. 0.5 and 2: half the friction in the middle, double
        # at the sides. Also in the flux friction heating. Both must be given (None: off).
        _ym = os.environ.get("ESS_SLIDE_YMID") or c.get("slide_ymid")
        _ys = os.environ.get("ESS_SLIDE_YSIDE") or c.get("slide_yside")
        if (_ym is None) != (_ys is None):
            raise ValueError("slide_ymid and slide_yside (ESS_SLIDE_YMID / ESS_SLIDE_YSIDE) must be given together")
        self.slide_ymid = float(_ym) if _ym is not None else None
        self.slide_yside = float(_ys) if _ys is not None else None
        # slide_ylog (env ESS_SLIDE_YLOG=1): the cosine in log space, ln f = (ln side + ln mid)/2 + (ln side - ln mid)/2 cos(2 pi y / width):
        # 0.1 and 10 give f from 1/10 to 10, the geometric mean 1 (half the width below 1)
        self.slide_ylog = (os.environ.get("ESS_SLIDE_YLOG") or str(c.get("slide_ylog", ""))) not in ("", "0", "False", "false")
        if self.slide_ylog and (self.slide_ymid is None or self.slide_ymid <= 0 or self.slide_yside <= 0):
            raise ValueError("slide_ylog needs slide_ymid and slide_yside (> 0)")
        # [elmer] friction_noise (env ESS_FRICTION_NOISE): coherent noise in the sliding coefficient, C (1 + a n(x, y))
        # with n in -1..1 (a = 0.1: +-10 %), fixed in time; also in the flux friction heating. n: a sum of cosines
        # (fractal: octaves of wavelength lambda, lambda/2, lambda/4 at amplitudes 1, 1/2, 1/4, random directions and
        # phases, seeded), periodic across the domain: strips in y / width, sectors in the angle / sector angle, so the
        # same at a seam node and its image (rotated). friction_noise_km (ESS_FRICTION_NOISE_KM, default 20): lambda;
        # friction_noise_seed (ESS_FRICTION_NOISE_SEED, default 1). Lua ess_fnoise(x, y) in parameters.lua.
        self.fnoise = float(os.environ.get("ESS_FRICTION_NOISE") or e.get("friction_noise", 0.0))
        self.fnoise_lua = self._friction_noise_lua(c) if self.fnoise else ""
        # from a state spun up with another value (the sliding coefficient changed at once breaks Stokes)
        # [elmer] periodic_gl (contact grounding line with periodic sides; `ess run --periodic-gl`):
        #   "none"          Elmer/Ice SlidCoef_Contact (hydrostatic loads Fw)
        #   "elmerstreams"  ElmerStreams' contact.f90: the original test on the raw Stokes loads, with the
        #                   hydrostatic loads doubled on the master side (Fw2, FixFw)
        #   "fix"           SlidCoef_ContactPeriodic: periodic loads, hydrostatic loads, normals and grounded mask
        #                   in the test, and the grounded mask made periodic after GroundedSolver
        # (elmer/PeriodicGL.so: make -C elmer PeriodicGL.so)
        self.periodic_gl = str(e.get("periodic_gl", "none"))
        # [elmer] thermal = "elmerstreams" (marine template, contact grounding line): ElmerStreams Marine_Term's
        # thermal chain in place of the frozen cold/temperate mask: the mask set every time step by its
        # ColdTempMaskSolver (cold -> temperate above the melting point, temperate -> cold when the water sheet
        # is gone), the SheetSolverhw water sheet fed by the melt from the heat solver's loads (getmeltrate,
        # effective pressure from Stress 3: ComputeDevStress), loads-based friction heating and strain heating.
        # With periodic_gl "fix" the loads are periodic copies (FixPeriodicLoads) and nothing is halved; with
        # "elmerstreams" the friction heating and melt are halved on the y < 1 side. Needs elmer/ColdTempMask
        # and elmer/SheetSolverhw (make -C elmer thermal), friction_heat = "loads", strain_heat = true, and
        # "Water Sheet Thickness" among the [state] frozen fields (carried from chunk to chunk).
        # [elmer] thermal = "nowater": the cold/temperate mask moved every step by ColdTempMaskSolver (as
        # "elmerstreams") with the no-water limit of the sheet instead of SheetSolverhw: hw = sign(melt) on grounded
        # temperate nodes (elmer/NoWaterSheet.F90: no storage, no transport), so a temperate node turns cold at the
        # next step as soon as its heat balance at T0 freezes, and a cold one turns temperate when T >= T0 + 1e-3.
        # Friction heating from the periodic Stokes loads as "loads"; strain heating optional. ColdTempMask and
        # Water Sheet Thickness are carried from chunk to chunk (the sheet made from the mask if the state has none).
        # Env ESS_THERMAL overrides (tests).
        self.thermal = str(os.environ.get("ESS_THERMAL") or e.get("thermal", "frozen"))
        # [elmer] sheet_solver (env ESS_SHEET_SOLVER, jobs SHEET): which SheetSolverhw thermal = "elmerstreams" uses:
        # "elmerstreams" (elmer/SheetSolverhw: ElmerStreams' as it was) or "cs" (elmer/SheetSolverhwCS: the user's
        # version of 2026-11-11, cold nodes held at dh/dt = 0, flux only between temperate nodes)
        sheet_solver = str(os.environ.get("ESS_SHEET_SOLVER") or e.get("sheet_solver", "elmerstreams")).lower()
        if sheet_solver not in ("elmerstreams", "cs"):
            raise ValueError(f"[elmer] sheet_solver must be 'elmerstreams' or 'cs', not {sheet_solver!r}")
        sheet_default = "elmer/SheetSolverhwCS" if sheet_solver == "cs" else "elmer/SheetSolverhw"
        # the CS solver: the sheet's diffusion coefficient capped at 0 (no backward diffusion; env ESS_SHEET_DCAP,
        # jobs SHEET_DCAP, default 1 with cs) and, optionally, a floor on the sheet after every linear solve (env
        # ESS_SHEET_HMIN, jobs SHEET_HMIN; unset: off, 0 included: a floor at 0)
        cs_ = sheet_solver == "cs"
        # the CS solver: the potential-gradient flux implicit in h, as w h (env ESS_SHEET_IMPLICIT, jobs SHEET_IMPLICIT;
        # default 0)
        self.sheet_implicit = cs_ and str(os.environ.get("ESS_SHEET_IMPLICIT") or e.get("sheet_implicit", "0")) \
            not in ("0", "false")
        # with it, streamline-upwind diffusion on that flux (env ESS_SHEET_UPWIND, jobs SHEET_UPWIND; default 0: not
        # needed with the grounding line open, cell Peclet ~0.5 there; jobs 31695 with, 31696 without: the same)
        self.sheet_upwind = self.sheet_implicit and str(os.environ.get("ESS_SHEET_UPWIND")
                                                        or e.get("sheet_upwind", "0")) not in ("0", "false")
        # with it, Newton for the sheet once Picard has the change below 1e-2 (env ESS_SHEET_NEWTON, jobs SHEET_NEWTON;
        # default 0); and the floor of h in the advection speed K / max(h, floor) (env ESS_SHEET_KH_FLOOR, jobs
        # SHEET_KH_FLOOR; default 0: K/h exactly, smooth as h -> 0 since K ~ h^2; the old runs had 1e-3 m)
        self.sheet_newton = self.sheet_implicit and str(os.environ.get("ESS_SHEET_NEWTON")
                                                        or e.get("sheet_newton", "0")) not in ("0", "false")
        self.sheet_kh_floor = float(os.environ.get("ESS_SHEET_KH_FLOOR") or e.get("sheet_kh_floor", 0.0))
        # the CS solver: floating nodes not cold for the sheet's flux (the grounding line an outlet, not a wall; env
        # ESS_SHEET_GL_OPEN, jobs SHEET_GL_OPEN; default 0)
        # the sheet solver's nonlinear relaxation factor (env ESS_SHEET_RELAX, jobs SHEET_RELAX; default 0.5, 1 = none)
        self.sheet_relax = float(os.environ.get("ESS_SHEET_RELAX") or e.get("sheet_relax", 0.5))
        # the sheet's convergence test (env ESS_SHEET_CONV, jobs SHEET_CONV): "solution" (the change at the nodes, the
        # default) or "norm" (the change of the sheet's norm: passes when the sheet as a whole has settled, even if a
        # few nodes still switch)
        self.sheet_conv = str(os.environ.get("ESS_SHEET_CONV") or e.get("sheet_conv", "solution"))
        # the sheet's Picard tolerance (env ESS_SHEET_TOL, jobs SHEET_TOL; default 1e-6). Job 31775: the norm's change
        # fell to 2e-5 in 4 iterations, then crept at ~8e-5 per iteration (drying nodes) and took ~50 to reach 1e-6
        self.sheet_tol = float(os.environ.get("ESS_SHEET_TOL") or e.get("sheet_tol", 1e-6))
        # halve the sheet's relaxation every N Picard iterations without convergence (env ESS_SHEET_BACKOFF, jobs
        # SHEET_BACKOFF; default 25 with relaxation 1, 0 (off) otherwise)
        self.sheet_backoff = int(os.environ.get("ESS_SHEET_BACKOFF") or e.get("sheet_backoff",
                                                                             25 if self.sheet_relax >= 1 else 0))
        # the sheet solver's linear preconditioner (env ESS_SHEET_PREC, jobs SHEET_PREC; default ILU8, as ElmerStreams)
        self.sheet_prec = str(os.environ.get("ESS_SHEET_PREC") or e.get("sheet_prec", "ILU8"))
        self.sheet_gl_open = cs_ and str(os.environ.get("ESS_SHEET_GL_OPEN") or e.get("sheet_gl_open", "0")) \
            not in ("0", "false")
        self.sheet_dcap = cs_ and str(os.environ.get("ESS_SHEET_DCAP") or e.get("sheet_dcap", "1")) not in ("0", "false")
        _hm = os.environ.get("ESS_SHEET_HMIN") or e.get("sheet_hmin")
        self.sheet_hmin = float(_hm) if cs_ and _hm not in (None, "", "off") else None
        # the effective pressure of the sheet (env ESS_SHEET_N, jobs SHEET_N): "hr_over_h" (N = N0 hr / h,
        # regularised: positive, never 0; the default with cs) or "marine_term" (ElmerStreams' N0 (hr - h)/h + 0.01)
        self.sheet_n = str(os.environ.get("ESS_SHEET_N") or e.get("sheet_n", "hr_over_h" if cs_ else "marine_term"))
        if self.sheet_n not in ("hr_over_h", "marine_term"):
            raise ValueError(f"[elmer] sheet_n must be 'hr_over_h' or 'marine_term', not {self.sheet_n!r}")
        # the melt-opening term of the CS sheet's N (env ESS_SHEET_MELT_N, jobs SHEET_MELT_N; [elmer] sheet_melt_n):
        # N = (N0 hr + Cm m)/sqrt(h+^2 + eps^2), as the steady flowline sheet's (ess/spectrum.py cs_N, sweep_hydrology
        # --melt-N). "1" / "eta": Cm = the ice viscosity of parameters.lua (MPa yr), a number: Cm itself, "0": off.
        _mn = str(os.environ.get("ESS_SHEET_MELT_N") or e.get("sheet_melt_n", "0")).strip()
        self.sheet_melt_cm = 0.0
        if cs_ and _mn not in ("", "0", "false", "off"):
            if self.sheet_n != "hr_over_h":
                raise ValueError("[elmer] sheet_melt_n needs sheet_n = 'hr_over_h'")
            if _mn in ("1", "eta", "true"):
                from .case import eval_lua_parameters
                self.sheet_melt_cm = float(eval_lua_parameters(cfg["_path"](cfg.get("case", {}).get(
                    "parameters", "case/parameters.lua")))["viscosity"])
            else:
                self.sheet_melt_cm = float(_mn)
        # refreezing seals the sheet (env ESS_SHEET_MELT_K, jobs SHEET_MELT_K; [elmer] sheet_melt_k = mc in m/yr, 0 = off):
        # K = K(N)/(1 + (m-/mc)^2), m- the refreezing rate (elmer/ess_hydro.lua ess_meltK)
        self.sheet_melt_mc = float(os.environ.get("ESS_SHEET_MELT_K") or e.get("sheet_melt_k", 0) or 0) if cs_ else 0.0
        # its floor (env ESS_SHEET_MELT_N_FLOOR, jobs SHEET_MELT_N_FLOOR): the numerator at least floor x N0 hr
        self.sheet_melt_floor = float(os.environ.get("ESS_SHEET_MELT_N_FLOOR") or e.get("sheet_melt_n_floor", 1e-6))
        self.thermal_libs = {k: cfg["_path"](e.get(f"{k}_lib", v)) for k, v in
                             (("coldtemp", "elmer/ColdTempMask"), ("sheet", sheet_default),
                              ("nowater", "elmer/NoWaterSheet"))}
        if self.thermal in ("nowater", "elmerstreams"):   # the mask and the sheet in the written state (carried
                                                          # between chunks, and from the warm-up into the run)
            for nm in ("ColdTempMask", "Water Sheet Thickness", "Melt Rate"):
                if nm not in self.diagnostics:
                    self.diagnostics.append(nm)
        self.hydro_lua = cfg["_path"](e.get("hydro_lua", "elmer/ess_hydro.lua"))
        # thermal = "loads": only the friction heating from the Stokes loads made periodic-aware (fix: from the
        # periodic copy, run by the heat solver first; elmerstreams: halved at y < 1; none: raw), the frozen
        # cold/temperate mask as it is (e.g. all cold: the grounded bed free, no temperature cap)
        # [elmer] sliding: "subtemperate" (TDepSliding, the default) or "temperate" (fcoeff everywhere, as at T0)
        self.sliding = str(os.environ.get("ESS_SLIDING") or e.get("sliding", "subtemperate"))   # env: tests
        self.periodic_lib = cfg["_path"](e.get("periodic_lib", "elmer/PeriodicGL"))
        if self._libdir:                     # ESS_ELMER_LIBDIR (see ess_lib): all of ESS's own libraries from there
            self.buoyancy_lib = os.path.join(self._libdir, os.path.basename(self.buoyancy_lib))
            self.periodic_lib = os.path.join(self._libdir, os.path.basename(self.periodic_lib))
            self.thermal_libs = {k: os.path.join(self._libdir, os.path.basename(v)) for k, v in self.thermal_libs.items()}
        self._check_inputs()

    # ---------------------------------------------------------------- set-up checks
    def _check_inputs(self):
        mesh = os.path.join(self.case_dir, self.mesh_db)
        if len(mesh) > 127:      # ElmerSolver truncates the mesh path and then crashes reading a partition
            raise ValueError(f"mesh path {mesh} is {len(mesh)} characters: Elmer only reads 128 (it cuts the rest "
                             f"off and fails to find the mesh). Use a shorter work_dir / case_dir.")
        if not os.path.isdir(mesh):
            log.warning(f"mesh directory not found: {mesh} (run `ess setup` first)")
        elif self.n_procs > 1 and not os.path.isdir(os.path.join(mesh, f"partitioning.{self.n_procs}")):
            log.warning(f"no {mesh}/partitioning.{self.n_procs}: partition the mesh for {self.n_procs} "
                        f"processes (ElmerGrid ... -metiskway {self.n_procs})")
        for l in [self.ess_lib] + ([self.buoyancy_lib] if self.marine else []):
            lib = l if l.endswith(".so") else l + ".so"
            if not os.path.exists(lib):
                log.warning(f"{lib} not found: build it with `make -C elmer` (needs elmerf90)")

    # ---------------------------------------------------------------- inputs of a run
    def params_lua(self, p) -> str:
        txt = self._params_text
        # [lua] overrides of parameters.lua assignments replace them in place, so derived quantities
        # (e.g. dT = delta*Tscale) follow; other names (ess_utils.lua globals) are appended
        extra = {}
        for k, v in self.lua_overrides.items():
            pat = re.compile(rf"^(\s*){re.escape(k)}(\s*)=(?!=)[^\n]*$", re.M)
            m = pat.search(txt)
            if m and k != self.param_name:
                txt = txt[:m.start()] + f"{m.group(1)}{k} = {v}   -- [lua] in the ess config" + txt[m.end():]
            else:
                extra[k] = v
        txt = override_lua_assignment(txt, self.param_name, p)
        sched = getattr(self, "sea_level_schedule", None)
        if getattr(self, "sea_level_param", False) and "ess_sl" not in self.lua_overrides:
            extra["ess_sl"] = "0.0"                     # sea level (m) of sea_level_param, unless overridden
        if sched:
            ts = ", ".join(repr(float(t_)) for t_, _ in sched)
            ss = ", ".join(repr(float(v_)) for _, v_ in sched)
            off = float(getattr(self, "time_offset", 0.0))
            extra["ess_sl_ts"] = "{" + ts + "}"
            extra["ess_sl_vs"] = "{" + ss + "}"
            extra["ess_sl_off"] = repr(off)
            extra["ess_sl_t"] = ("function(t) local x = t + ess_sl_off; local T, V = ess_sl_ts, ess_sl_vs; "
                                 "if x <= T[1] then return V[1] end; for i = 2, #T do if x <= T[i] then "
                                 "return V[i-1] + (V[i] - V[i-1]) * (x - T[i-1]) / (T[i] - T[i-1]) end end; "
                                 "return V[#T] end")
            extra.pop("ess_sl", None)
            extra["ess_sl"] = "ess_sl_t(0.0)"           # the value at the run's start (for the constant uses)
        # the model time this run starts at, always (plots/job_frames.py: the outputs' true times across restarts)
        extra["ess_t_start"] = repr(float(getattr(self, "time_offset", 0.0) or 0.0))
        acc = getattr(self, "accum_schedule", None)
        if acc:
            extra["ess_acc_ts"] = "{" + ", ".join(repr(float(t_)) for t_, _ in acc) + "}"
            extra["ess_acc_vs"] = "{" + ", ".join(repr(float(v_)) for _, v_ in acc) + "}"
            extra["ess_acc_off"] = repr(float(getattr(self, "time_offset", 0.0)))
            extra["ess_acc_t"] = ("function(t) local x = t + ess_acc_off; local T, V = ess_acc_ts, ess_acc_vs; "
                                  "if x <= T[1] then return V[1] end; for i = 2, #T do if x <= T[i] then "
                                  "return V[i-1] + (V[i] - V[i-1]) * (x - T[i-1]) / (T[i] - T[i-1]) end end; "
                                  "return V[#T] end")
        if extra:
            txt += "\n-- [lua] overrides from the ess config\n" + "".join(f"{k} = {v}\n" for k, v in extra.items())
        if getattr(self, "fnoise_lua", ""):
            txt += self.fnoise_lua
        if getattr(self, "thermal", "") == "elmerstreams" and getattr(self, "sheet_n", "") == "hr_over_h":
            txt += "\n-- [elmer] sheet_n = hr_over_h: the sheet's effective pressure N0 hr / h (elmer/ess_hydro.lua)\n" \
                   "ess_N_hr_over_h = 1\n"
            if getattr(self, "sheet_melt_mc", 0.0):
                txt += ("-- [elmer] sheet_melt_k: K = K(N)/(1 + (m-/mc)^2), mc (m/yr)\n"
                        f"ess_mc = {self.sheet_melt_mc!r}\n")
            if getattr(self, "sheet_melt_cm", 0.0):
                txt += ("-- [elmer] sheet_melt_n: N = max(N0 hr + Cm m, floor N0 hr)/sqrt(h^2 + eps^2), Cm (MPa yr)\n"
                        f"ess_Cm = {self.sheet_melt_cm!r}\ness_Cm_floor = {self.sheet_melt_floor!r}\n")
        return txt

    def _friction_heat_block(self) -> str:
        """Frictional heating at the bed (boundary condition 19).
        loads: the Stokes reaction loads times the velocity, as nodal heat loads (ElmerStreams). Nodal
               loads are integrated quantities shared out by the elements; on this mesh they come out
               uneven from node to node, which with the sharp temperature-dependent sliding law seeds
               a node-to-node oscillation of the basal temperature.
        flux:  a heat flux tau_b . u_b = C(T) |u_b|^2 from the same linear Weertman law (per unit area,
               smooth from node to node); the geothermal flux comes through the bedrock as before."""
        if self.friction_heat == "loads":
            return ('  Temperature Load = Variable Flow Solution Loads 1, Flow Solution Loads 2, '
                    'Flow Solution Loads 3, Velocity 1, Velocity 2, Velocity 3, Coordinate 2\n'
                    '    Real Lua "frictionloads(tx[0],tx[1],tx[2],tx[3],tx[4],tx[5], W, W)"\n'
                    '  Temperature Load Condition = Equals "GroundedMask"')
        if self.friction_heat == "flux":
            return ('  Heat Flux BC = Logical True\n'
                    '  Heat Flux = Variable Temperature, Velocity 1, Velocity 2, Velocity 3, Coordinate 1, GroundedMask\n'
                    '    Real Lua "TDepSliding(fcoeff, tx[0], dT, tx[4]) * ess_grounded(tx[5]) * (tx[1]*tx[1] + tx[2]*tx[2] + tx[3]*tx[3])"')
        if self.friction_heat == "none":        # no frictional heating (e.g. a thermal spin-up without it)
            return "  ! [elmer] friction_heat = none: no frictional heating at the bed"
        raise ValueError(f"[elmer] friction_heat must be 'loads', 'flux' or 'none', not {self.friction_heat!r}")

    @staticmethod
    def _dt_ramp(text: str, ramp: str, n_steps: int) -> str:
        """TESTING (solver benchmarks, jobs/scaling_tests.cmd DT_RAMP): replace the uniform time step by a sequence,
        env ESS_DT_RAMP = "1e-4:1e-2:0.1*3" (years; "dt*n" = n steps of dt) as Elmer timestep intervals. The steps
        must add up to the run's step count; ESS's own time bookkeeping still assumes the uniform dt."""
        sizes, counts = [], []
        for item in [i for i in re.split(r"[,:;\s]+", ramp) if i]:   # ":" for sbatch --export (splits at commas)
            dt, _, n = item.partition("*")
            sizes.append(float(dt)); counts.append(int(n) if n else 1)
        if sum(counts) != n_steps:
            raise ValueError(f"ESS_DT_RAMP {ramp!r} has {sum(counts)} steps, the run {n_steps}")
        k = len(sizes)
        new = (f"  Timestep Intervals({k}) = Integer {' '.join(map(str, counts))}\n"
               f"  Timestep Sizes({k}) = Real {' '.join(repr(x) for x in sizes)}\n"
               f"  Output Intervals({k}) = Integer {' '.join(map(str, counts))}   ! ESS_DT_RAMP")
        text, n = re.subn(r"^ *Timestep Intervals = .*\n *Timestep Sizes = .*\n *Output Intervals = .*$", new,
                          text, count=1, flags=re.M)
        if n != 1:
            raise ValueError("ESS_DT_RAMP: Timestep Intervals / Sizes / Output Intervals lines not found in the template")
        return text

    def _stokes_linear(self) -> str:
        """the Stokes linear-solver keywords, with the initial-guess rotation if asked (not for the block solver)"""
        txt = self._linear_block(self.linear_stokes, "stokes")
        if self.stokes_rotate_guess and not re.search(r'Linear System Solver\s*=\s*"?Block', txt, re.I):
            lib = os.path.join(os.path.dirname(self.ess_lib), "RotateGuess")
            txt += f'\n  Before Linsolve = File "{lib}" "RotateInitialGuess"   ! [elmer] stokes_rotate_guess'
        return txt

    @staticmethod
    def _residual_mode() -> str:
        """ESS_HEAT_RESIDUAL_MODE=1 (jobs HEAT_RESIDUAL=1): the heat and strain-heating solves for the CHANGE from the
        previous solution (Elmer's Linear System Residual Mode: A dx = b - A x0, from dx = 0), so the linear tolerance
        is relative to this step's imbalance, not to the whole temperature (~270 K). Without it, a relative tolerance of
        1e-7 let GCR accept the old temperature unchanged for hundreds of steps on the gl549 strip (changes ~4e-8 of T
        per 10 yr step: RELC exactly 0, job 32744), and 1e-10 makes the heat solve far slower."""
        if os.environ.get("ESS_HEAT_RESIDUAL_MODE") == "1":
            # NOT with the melt from the heat solver's loads (getmeltrate, the sheet): Elmer computes the nodal loads
            # inside SolveLinearSystem from the vector it solved for, dx, and only adds x0 afterwards (ComputeChange),
            # so "Temperature Loads" became A dx - b: a wrong melt and a struggling sheet (job 32786, SolveCore.F90 /
            # SolverBasics.F90). Refused until the loads are recomputed from x0 + dx.
            raise ValueError("ESS_HEAT_RESIDUAL_MODE (HEAT_RESIDUAL=1): Elmer computes the heat solver's nodal loads "
                             "from the correction dx in residual mode, and the melt rate is taken from those loads: "
                             "use a heat tolerance above the precision floor instead (e.g. HEAT_TOL=1e-9)")
        return ""

    def _linear_block(self, kind, which) -> str:
        """Linear-solver keywords for one solver. Iterative solves must converge far below the finite-
        difference perturbation (fd eps): their error is noise in the Jacobian products (check with
        `ess check`: the repeat difference rms(Phi_a - Phi_b) and the linearity plateau)."""
        if kind == "direct":
            ws = (f'\n  Mumps Percentage Increase Working Space = Integer {self.mumps_workspace}'
                  if self.mumps_workspace and which == "stokes" else "")
            return ('  Linear System Solver = Direct\n'
                    '  Linear System Direct Method = $directsolver\n'
                    '  Linear System Abort Not Converged = True\n'
                    '  Linear System Convergence Tolerance = 1.0e-12' + ws)
        if kind == "block" and which == "stokes":
            path = self.stokes_block_file
            if not os.path.isabs(path):
                path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path)
            with open(path) as f:
                lines = [l.rstrip() for l in f if l.strip() and not l.lstrip().startswith(("#", "//"))]
            return "\n".join("  " + l.lstrip() for l in lines)
        if kind != "iterative":
            raise ValueError(f"[elmer] linear solver must be 'direct', 'iterative' or 'block' (Stokes), not {kind!r}")
        tol = f"{self.iterative_tol:.1e}"
        # ESS_HEAT_TOL (jobs HEAT_TOL): the heat and strain-heating solves' tolerance in time-stepping runs (the default
        # iterative_tol, 1e-10, is for the Newton map's finite differences; GCR + ILU2 could not reach it in 2000
        # iterations on 1024 ranks at CFL 2.5, job 31809, and the heat solve aborts the run when it does not converge)
        if which in ("heat", "strain") and os.environ.get("ESS_HEAT_TOL"):
            tol = f"{float(os.environ['ESS_HEAT_TOL']):.1e}"
        if which == "stokes" and self.stokes_iterative_tol is not None:
            tol = f"{float(self.stokes_iterative_tol):.1e}"
        if which == "stokes":
            # saddle-point system: GCR with a long restart and a strong ILU
            return ('  Linear System Solver = Iterative\n'
                    '  Linear System Iterative Method = GCR\n'
                    '  Linear System GCR Restart = Integer 250\n'
                    '  Linear System Max Iterations = 5000\n'
                    f'  Linear System Preconditioning = {self.stokes_precond}\n'
                    + (f'  Linear System ILUT Tolerance = Real {self.ilut_tol:.1e}\n'
                       if self.stokes_precond.upper() == "ILUT" else '') +
                    f'  Linear System Convergence Tolerance = {tol}\n'
                    f'  Linear System Abort Not Converged = {"True" if self.stokes_abort else "False"}\n'
                    '  Linear System Residual Output = 200')
        # heat (advection-diffusion, non-symmetric) and strain heating (mass matrix). ESS_HEAT_SOLVER=METHOD:PREC (e.g.
        # GCR:ILU2, GMRES:ILU1) for the heat solve only: BiCGStabL + ILU1 diverged (residual 1e21) in the first 5-yr step
        # of fast temperate sliding on the 50 km marine mesh, with Stokes converged
        hs = os.environ.get("ESS_HEAT_SOLVER") if which == "heat" else None
        if hs and hs.lower() == "direct":           # MUMPS (segfaulted on the periodic mesh with an older Elmer)
            return ('  Linear System Solver = Direct\n'
                    '  Linear System Direct Method = $directsolver\n'
                    '  Linear System Abort Not Converged = True\n'
                    '  Linear System Convergence Tolerance = 1.0e-12   ! ESS_HEAT_SOLVER=direct')
        if hs and hs.lower() == "hypre":            # Hypre BiCGStab + BoomerAMG (thin anisotropic columns)
            return ('  Linear System Solver = Iterative\n'
                    '  Linear System Use Hypre = Logical True\n'
                    '  Linear System Iterative Method = BiCGStab\n'
                    '  Linear System Preconditioning = BoomerAMG\n'
                    '  Linear System Max Iterations = 2000\n'
                    f'  Linear System Convergence Tolerance = {tol}\n'
                    '  Linear System Abort Not Converged = True\n'
                    '  Linear System Residual Output = 200   ! ESS_HEAT_SOLVER=hypre')
        if hs:
            parts = hs.split(":")                    # METHOD[:PREC[:ILU factor, a diagonal shift | ILUT: drop tolerance]]
            meth = parts[0]
            prec = parts[1] if len(parts) > 1 else "ILU1"
            fac = parts[2] if len(parts) > 2 else ""
            extra = {"GCR": "  Linear System GCR Restart = Integer 200\n",
                     "GMRES": "  Linear System GMRES Restart = Integer 200\n",
                     "BICGSTABL": "  Linear System BiCGStabL Polynomial Degree = Integer 4\n"}.get(meth.upper(), "")
            return ('  Linear System Solver = Iterative\n'
                    f'  Linear System Iterative Method = {meth}\n' + extra +
                    '  Linear System Max Iterations = 2000\n'
                    f'  Linear System Preconditioning = {prec}\n'
                    + (f'  Linear System ILUT Tolerance = Real {float(fac) if fac else 1e-3}\n' if prec.upper() == "ILUT"
                       else f'  Linear System ILU Factor = Real {float(fac)}\n' if fac else '') +
                    f'  Linear System Convergence Tolerance = {tol}\n'
                    '  Linear System Abort Not Converged = True\n'
                    '  Linear System Residual Output = 200   ! ESS_HEAT_SOLVER')
        return ('  Linear System Solver = Iterative\n'
                '  Linear System Iterative Method = BiCGStabL\n'
                '  Linear System BiCGStabL Polynomial Degree = Integer 4\n'
                '  Linear System Max Iterations = 2000\n'
                '  Linear System Preconditioning = ILU1\n'
                f'  Linear System Convergence Tolerance = {tol}\n'
                '  Linear System Abort Not Converged = True\n'
                '  Linear System Residual Output = 200')

    def _gl_blocks(self) -> dict:
        """marine template: the grounding-line treatment (frozen mask, or ElmerStreams contact)"""
        contact = self.gl_mode == "contact"
        if self.gl_mode not in ("frozen", "contact"):
            raise ValueError(f"[elmer] gl_mode must be 'frozen' or 'contact', not {self.gl_mode!r}")
        weert = ('  Slip Coefficient 2 = Variable Coordinate 1\n    Real Procedure "ElmerIceUSF" "{f}"\n'
                 '  Slip Coefficient 3 = Variable Coordinate 1\n    Real Procedure "ElmerIceUSF" "{f}"')
        if not contact:
            return {"__EQ4_SOLVERS__": "(2) = 8 12",
                    "__NOOP_EXPORTS__": '  Exported Variable 1 = -dofs 1 "GroundedMask"\n'
                                        '  Exported Variable 2 = -dofs 1 "ColdTempMask"',
                    "__GL_SOLVERS__": "",
                    "__GL_SLIDING__": weert.format(f="Sliding_Weertman")}
        if self.periodic_gl not in ("none", "elmerstreams", "fix"):
            raise ValueError(f"[elmer] periodic_gl must be 'none', 'elmerstreams' or 'fix', not {self.periodic_gl!r}")
        extra, eq4, sliding = "", "(4) = 8 12 15 16", weert.format(f="SlidCoef_Contact")
        if self.contact_function not in ("elmerice", "elmerstreams"):
            raise ValueError(f"[elmer] contact_function must be 'elmerice' or 'elmerstreams', not {self.contact_function!r}")
        if self.periodic_gl == "none" and self.contact_function == "elmerstreams":
            sliding = (weert.format(f="SlidCoef_ContactPeriodic").replace('"ElmerIceUSF"', f'"{self.periodic_lib}"')
                       + '\n  Periodic Contact = Logical False\n  Hydrostatic Loads Variable = String "Fw"')
        if self.periodic_gl != "none":
            lib = self.periodic_lib
            sliding = (weert.format(f="SlidCoef_ContactPeriodic").replace('"ElmerIceUSF"', f'"{lib}"')
                       + ("\n  Periodic Contact = Logical False\n  Hydrostatic Loads Variable = String \"Fw2\""
                          if self.periodic_gl == "elmerstreams" else
                          "\n  Periodic Contact = Logical True\n  Hydrostatic Loads Variable = String \"Fw\""))
            eq4 = "(5) = 8 12 15 16 17"
            if self.periodic_gl == "elmerstreams":
                extra = f"""
! ElmerStreams' FixFw: the hydrostatic loads doubled on the master side (the periodic root gets the pair sum)
Solver 17
  Exec Solver = "Before Timestep"
  Equation = "Fw2"
  Procedure = "{lib}" "FixPeriodicLoads"
  Source Variable = String "Fw"
  Target Variable = String "Fw2"
  Periodic Mode = String "fold"
End
"""
            else:
                extra = f"""
! the grounded mask the same on both periodic copies (GroundedSolver's grounding-line pass is one-sided)
Solver 17
  Exec Solver = "After Timestep"
  Equation = "Periodic GroundedMask"
  Procedure = "{lib}" "FixPeriodicLoads"
  Source Variable = String "GroundedMask"
  Target Variable = String "GroundedMask"
  Periodic Mode = String "min"
End
"""
        return {"__EQ4_SOLVERS__": eq4,
                "__NOOP_EXPORTS__": '  Exported Variable 1 = -dofs 1 "ColdTempMask"',
                "__GL_SOLVERS__": """! ElmerStreams grounding line (gl_mode = contact): hydrostatic loads for the contact test, and the
! grounded mask from Zb and the bed after every step (SlidCoef_Contact also ungrounds nodes in Stokes)
Solver 15
  Exec Solver = "Before Timestep"
  Equation = "Fw"
  Procedure = "ElmerIceSolvers" "GetHydrostaticLoads"
  Variable = Fw[Fwater:3]
  Variable DOFs = 3
End

Solver 16
  Exec Solver = "After Timestep"
  Equation = "GroundedMask"
  Procedure = "ElmerIceSolvers" "GroundedSolver"
  Variable = "GroundedMask"
  Variable DOFs = 1
  Toler = Real 1.0e-3
  Bedrock Variable = String "bedrock"
  Bubbles in global system = False
End
""" + extra,
                "__GL_SLIDING__": sliding + """
  Grounding Line Moves = Logical True
  Grounding Line Definition = String "Discontinuous"
  Test Contact Tolerance = Real """ + os.environ.get("ESS_CONTACT_TOL", "1.0E-3")}   # env: tests (Elmer/Ice's contact test only runs below it)

    def _write_vars(self, names) -> str:
        return "\n".join(f'  State Variable {i + 1} = String "{n}"' for i, n in enumerate(names))

    def build_sif(self, spec: MapSpec, *, state_in="state_in.bin", state_out="state_out.bin",
                  state_out0="none", write0=(), restart=None, restart_before_ics=True, runname="ess") -> str:
        out_vars = list(dict.fromkeys(self.state_vars + self.diagnostics))
        if self.thermal == "nowater" and self.stokes_only:   # no sheet solver without the heat solve
            out_vars = [v for v in out_vars if v not in ("Water Sheet Thickness", "Melt Rate")]
        rb = ""
        if restart:
            rb = (f'  Restart File = "{restart}"\n  Restart Position = 0\n'
                  f'  Restart Before Initial Conditions = Logical {"True" if restart_before_ics else "False"}\n'
                  f'  Restart Time Ignore = Logical True')
        pb = f'  Post File = "{runname}.vtu"' if self.vtu else ""
        subs = {
            "__RUNNAME__": runname,
            "__ESS_UTILS__": self.ess_utils,
            "__PARAMS__": "parameters.lua",
            "__MESH_DIR__": self.case_dir,
            "__MESH_NAME__": self.mesh_db,
            "__CASE_DIR__": self.case_dir,
            "__ESS_LIB__": self.ess_lib,
            "__BUOYANCY_LIB__": self.buoyancy_lib,
            **self._gl_blocks(),
            "__ZB_MIN__": ('  Min Zb = Equals "bedrock"' if self.zb_limiter
                           else "  ! no Min Zb ([elmer] zb_limiter = false)"),
            "__NSTEPS__": str(int(spec.n_steps)),
            "__DT__": repr(float(spec.dt)),
            "__COUPLED_ITERS__": str(int(os.environ.get("ESS_COUPLED_ITERS") or spec.coupled_iters)),
            "__BDF_ORDER__": str(int(os.environ.get("ESS_BDF_ORDER") or 1)),   # the time stepping's BDF order (1 or 2)
            "__ROCK_CAP__": repr(float(spec.rock_heat_capacity)),
            "__STATE_IN__": state_in,
            "__STATE_OUT__": state_out,
            "__STATE_OUT0__": state_out0,
            "__WRITE_VARS__": self._write_vars(out_vars),
            "__WRITE_VARS0__": self._write_vars(list(write0) or self.state_vars),
            "__RESTART_BLOCK__": rb,
            "__POST_BLOCK__": pb,
            "__FRICTION_HEAT__": self._friction_heat_block(),
            "__BED_T__": ('Variable Coordinate 1\n    Real Lua "ess_tbed(tx[0])"' if "ess_tbed" in self.lua_overrides
                          else "Real #T0"),
            "__FS_EXEC__": '"Never"' if self.heat_only else ('"Always"' if self.fs_coupled else '"after Timestep"'),
            "__OUTPUT_LEVEL__": str(self.output_level),
            "__MIN_ZS_EXPR__": self.min_zs_expr,
            "__LS_STOKES__": self._stokes_linear(),
            "__LS_HEAT__": self._linear_block(self.linear_heat, "heat") + self._residual_mode(),
            "__LS_STRAIN__": self._linear_block(self.linear_heat, "strain") + self._residual_mode(),
            # "Bubbles": ElmerStreams' P1 + bubbles (Stabilization Method = Bubbles with its Element line)
            "__STOKES_STAB__": ('"Bubbles"\n  Element = "p:1 -tri b:1 -quad b:3 -wedge b:1 -brick b:4"'
                                if self.stokes_element == "Bubbles" else f'"{self.stokes_element}"'),
            # strain heating (ElmerStreams: on): DeformationalHeatSolver + volumetric heat source
            "__STRAIN_EXEC__": '"Always"' if self.strain_heat and not self.stokes_only else '"Never"',
            "__HEAT_EXEC__": '\n  Exec Solver = "Never"   ! --stokes-only' if self.stokes_only else "",
            "__HEAT_SOURCE__": (('  Heat Source = Variable Strain Heating\n    Real Lua "math.max(tx[0], 0)/rhoi"'
                                 '   ! [elmer] strain_heat_positive' if self.strain_heat_positive else
                                 '  Heat Source = Variable Strain Heating\n    Real Lua "tx[0]/rhoi"')
                                if self.strain_heat else "  ! no Heat Source: strain heating off ([elmer] strain_heat)"),
            "__HTC__": f"{self.surface_transfer:g}",
            "__SURFACE_T__": ('  External Temperature = Variable height\n'
                              '    Real Lua "surfaceT(tx[0] - 10*zscale, Tsurf)"'
                              if self.surface_temp == "snout" else '  External Temperature = Real #Tsurf'),
            # fixed-margin mode: Zs = bed + edge thickness on the end of the domain (Dirichlet)
            "__FRONT_ZS__": ('  Zs = Variable "bedrock"\n    Real Lua "tx[0] + ess_Hedge"'
                             if self.x_end < 1.0 else ""),
        }
        subs.update({k if k.startswith("__") else f"__{k}__": str(v) for k, v in self.extra_subs.items()})
        text = self._template_text
        for k, v in subs.items():
            text = text.replace(k, v)
        # ESS patch 07 (elmer/patch_mapper.py, jobs/build_mapper.sh): Elmer's StructuredMeshMapper wrote dS(0) and read
        # OrigCoord(0) for nodes outside its extruded structure (heap corruption: jobs 32875-32883). Its patched build
        # replaces it whenever it exists (ESS_ELMER_LIBDIR: from there); ESS_STOCK_MAPPER=1: Elmer's own
        mlib = os.path.join(self._libdir or os.path.dirname(self.ess_lib), "ESSStructuredMeshMapper")
        if os.path.exists(mlib + ".so") and not os.environ.get("ESS_STOCK_MAPPER"):
            text = text.replace('Procedure = "StructuredMeshMapper" "StructuredMeshMapper"',
                                f'Procedure = "{mlib}" "StructuredMeshMapper"   ! ESS patch 07')
        if self.sea_spring_dt is not None:
            text, n = re.subn(r"^Constants *\n", "Constants\n  Sea Spring Timestep Size = Real "
                              f"{self.sea_spring_dt!r}   ! [elmer] sea_spring_dt\n", text, count=1, flags=re.M)
            if n != 1:
                raise ValueError("[elmer] sea_spring_dt: no Constants section in the template")
        nl = os.environ.get("ESS_STOKES_NL_ITERS")      # TESTING: Stokes nonlinear iterations per step (ElmerStreams
        if nl:                                          # marine: 2, tolerance 1e-5); the template has 1
            i0 = text.find('"IncompressibleNSVec"')
            i1 = text.find("\nEnd", i0)
            if i0 < 0 or i1 < 0:
                raise ValueError("ESS_STOKES_NL_ITERS: no IncompressibleNSVec section")
            sec, n = re.subn(r"Nonlinear System Max Iterations = \d+", f"Nonlinear System Max Iterations = {int(nl)}",
                             text[i0:i1], count=1)
            sec = re.sub(r"Nonlinear System Convergence Tolerance *= *[0-9.eE+-]+",
                         "Nonlinear System Convergence Tolerance = 1.0e-5", sec, count=1)
            if n != 1:
                raise ValueError("ESS_STOKES_NL_ITERS: no Nonlinear System Max Iterations in the Stokes section")
            text = text[:i0] + sec + text[i1:]
        sstol = os.environ.get("ESS_SS_TOL")            # coupled-loop tolerance: every "Steady State Convergence
        if sstol:                                       # Tolerance" tighter than this is loosened to it (the template's
            lim = float(sstol)                          # 1e-8 is never met: the loop ran to its cap every step)

            def _loosen(m):
                return m.group(0) if float(m.group(3)) >= lim else f"{m.group(1)}{m.group(2)}{sstol}"
            text = re.sub(r"(Steady State Convergence Tolerance *= *)((?:Real +)?)([0-9.]+(?:[eE][+-]?[0-9]+)?)", _loosen, text)
        ramp = os.environ.get("ESS_DT_RAMP")
        if ramp:
            text = self._dt_ramp(text, ramp, int(spec.n_steps))
        if self.cartesian_bed:
            text = self._cartesian_bed(text)
        if self.periodic_sides:
            text = self._periodic_sides(text)
            # Zs and Zb: ESS's copy of FreeSurfaceSolver whose limiter keeps the periodic tie (elmer/ESSFreeSurface.F90:
            # the stock one cut it when an image node hit Min Zs and the master ran away); ESS_STOCK_FREESURFACE=1: Elmer's
            if os.environ.get("ESS_STOCK_FREESURFACE") != "1":
                fs = '"FreeSurfaceSolver" "FreeSurfaceSolver"'
                if text.count(fs) != 2:
                    raise ValueError("periodic_sides: expected the two FreeSurfaceSolver instances (Zb, Zs) in the template")
                lib = os.path.join(os.path.dirname(self.periodic_lib), "ESSFreeSurface")
                text = text.replace(fs, f'"{lib}" "FreeSurfaceSolver"   ! periodic-aware limiter')
        if self.heat_limiter:
            text = self._heat_limiter(text)
        if self.no_convection:                  # the ice's heat equation without advection (a comparison)
            k = text.index('Name = "ice equations"')
            j = text.index("\nEnd", k)
            blk = text[k:j]
            if '  Convection = "Computed"' not in blk:
                raise ValueError("convection = false: no Convection line in the ice equation of the template")
            text = text[:k] + blk.replace('  Convection = "Computed"', '  Convection = "None"   ! [elmer] convection = false', 1) + text[j:]
        if self.slab:
            text = self._slab(text)
        if self.vertical_refine != 1:
            text = self._vertical_refine(text, self.vertical_refine)
        if self.step_check:
            text = self._step_check(text)
        if self.remesh_auto:
            text = self._remesh_trigger(text)
        text = self._fs_time_stepping(text)
        if self.linear_free_surface == "iterative":
            text = self._fs_iterative(text)
        if self.surface_bc == "dirichlet":
            text = self._surface_dirichlet(text)
        if self.marine and self.sea_level_param:
            text = self._sea_level_param(text)
        if getattr(self, "accum_schedule", None):
            text = self._accum_schedule(text)
        # (ESS_STOKES_NL_ITERS, set above, takes precedence: ElmerStreams' max n with a 1e-5 tolerance)
        if (self.marine and self.gl_mode == "contact" and self.contact_stokes_iters > 1
                and not os.environ.get("ESS_STOKES_NL_ITERS")):
            text = self._stokes_iterations(text, self.contact_stokes_iters)
        if self.shelf_cut_x is not None:
            text = self._shelf_cut(text)
        if self.fs_ssa_x is not None:
            text = self._fs_ssa(text)
        if self.stokes_solver != "nsvec":
            procs = {"flowsolve": '"FlowSolve" "FlowSolver"', "ins": '"IncompressibleNS" "IncompressibleNSSolver"'}
            if self.stokes_solver not in procs:
                raise ValueError(f"[elmer] stokes_solver must be nsvec, flowsolve or ins, not {self.stokes_solver!r}")
            old = 'Procedure = "IncompressibleNSVec" "IncompressibleNSSolver"'
            if text.count(old) != 1:
                raise ValueError("stokes_solver: the Stokes procedure line of the template changed")
            text = text.replace(old, f"Procedure = {procs[self.stokes_solver]}   ! [elmer] stokes_solver = {self.stokes_solver}")
        if self.slide_ybump or self.slide_ydip or self.slide_ymid is not None:
            text = self._slide_ybump(text)
        if self.thermal == "elmerstreams":
            text = self._thermal_elmerstreams(text)
        elif self.thermal == "loads":
            text = self._thermal_loads(text)
        elif self.thermal == "nowater":
            text = self._thermal_nowater(self._thermal_loads(text))
        elif self.thermal != "frozen":
            raise ValueError(f"[elmer] thermal must be 'frozen', 'loads', 'nowater' or 'elmerstreams', not {self.thermal!r}")
        if self.sliding == "temperate":
            text = self._sliding_temperate(text)
        elif self.sliding == "frozen":
            text = self._sliding_frozen(text)
        elif self.sliding != "subtemperate":
            raise ValueError(f"[elmer] sliding must be 'subtemperate', 'temperate' or 'frozen', not {self.sliding!r}")
        if os.environ.get("ESS_HEAT_LEGACY"):       # the heat solver's legacy (non-vectorised) assembly (HeatSolveLegacy.so)
            k = text.index('Procedure =  File "HeatSolveVec" "HeatSolver"')
            j = text.index('  Variable = String "Temperature"\n', k) + len('  Variable = String "Temperature"\n')
            text = text[:j] + "  Legacy Assembly = Logical True   ! ESS_HEAT_LEGACY\n" + text[j:]
        if os.environ.get("ESS_SOLVER_TIMING"):     # every solver's time per call in the log ("Solver time ... for")
            text = re.sub(r"^(Solver \d+\s*\n)", r"\1  Solver Timing = Logical True\n", text, flags=re.M)
        once = os.environ.get("ESS_PARTIAL_UPDATE_ONCE", "1") != "0"
        if once and "partial update" in text:
            # the bedrock/filler mesh update maps the filler layer's base to bed - minh; bedrock is frozen, so after
            # the first step every solve repeats the same displacement (7 s per step at 768 ranks): only at the
            # first time step of each Elmer run (Exec Intervals per Timestep Interval: ramps have several).
            # Default for both templates (land: the same frozen bed, 1.6 s per step at 288 ranks; ESS_PARTIAL_UPDATE_ONCE=0:
            # every step); marine checked against every step
            # over 20 yr: Zs/Zb within 9 cm, velocity within 0.04 (horizontal) / 0.12 (vertical) m/a
            k = text.index('Equation = "partial update"')
            j = text.index("\nEnd", k)
            text = (text[:j] + "\n  Exec Intervals(10) = Integer " + " ".join(["100000000"] * 10)
                    + "   ! ESS_PARTIAL_UPDATE_ONCE: only the first step (bedrock frozen)" + text[j:])
        if self.sector_angle:
            text = self._sector(text)
        if self.fnoise:
            text = self._friction_noise(text)
        if os.environ.get("ESS_HEAT_FOLD") == "1" and not self.stokes_only:
            # the periodic slave columns folded out of the heat matrix before each solve (GLDistance ESSFoldLinsolve)
            m = re.search(r'Equation = String "Homologous Temperature Equation"', text)
            if not m:
                log.warning("ESS_HEAT_FOLD: no heat solver in the sif")
            else:
                i0 = max(text.rfind("\nSolver ", 0, m.start()), 0)
                i1 = text.index("\nEnd", m.start())
                if re.search(r"\n *Before Linsolve *=", text[i0:i1]):
                    log.warning("ESS_HEAT_FOLD: the heat solver already has a Before Linsolve: not folded")
                else:
                    lib = os.path.join(os.path.dirname(self.ess_lib), "GLDistance")
                    text = (text[:i1] + f'\n  Before Linsolve = File "{lib}" "ESSFoldLinsolve"   ! ESS_HEAT_FOLD'
                            + text[i1:])
                    log.info("ESS_HEAT_FOLD: the periodic slave columns folded out of the heat matrix (ESSFoldLinsolve)")
        if os.environ.get("ESS_RESIDUAL_MAP") == "1":
            text = self._residual_map(text)
        every = os.environ.get("ESS_VTU_EVERY")
        if every and int(every) > 0:
            text = self._vtu_every(text, int(every))
        ck = os.environ.get("ESS_CHECKPOINT_EVERY")
        if ck and int(ck) > 0:
            text = self._checkpoint_every(text, int(ck))
        kk = os.environ.get("ESS_CHECKPOINT_KEEP_EVERY")
        if kk and int(kk) > 0:
            text = self._checkpoint_every(text, int(kk), keep=True)
        if os.environ.get("ESS_DT_ADAPT_HEAT"):   # the heat solve's time for the time step control
            m = re.search(r'^Solver \d+[ \t]*\n(?:(?!^End).)*?Equation = String "Homologous Temperature Equation".*?^End[ \t]*$',
                          text, re.M | re.S)
            if not m:
                raise ValueError("ESS_DT_ADAPT_HEAT: no heat solver section")
            blk = m.group(0)
            if not re.search(r"Linear System Timing", blk):
                blk = blk[:blk.rindex("End")] + "  Linear System Timing = Logical True   ! ESS_DT_ADAPT_HEAT\nEnd"
            text = text[:m.start()] + blk + text[m.end():]
        if os.environ.get("ESS_NO_ABORT") == "1":
            text = self._no_abort(text)
        left = sorted(set(PLACEHOLDER.findall(text)))
        if left:
            raise ValueError(f"unfilled placeholders in {self.template}: {', '.join(left)}")
        return text

    @staticmethod
    def _no_abort(text):
        """ESS_NO_ABORT=1 (jobs NO_ABORT=1): no solver ends the run when its linear system does not converge (Elmer's
        default for iterative solves is to abort): every "Linear System Abort Not Converged" False, and added to every
        Solver section that solves iteratively without one. The run then carries on with the unconverged solution;
        the log still has the "did not converge" lines."""
        text = re.sub(r"^(\s*Linear System Abort Not Converged\s*=\s*)(Logical\s+)?True", r"\1Logical False", text,
                      flags=re.M | re.I)
        out, k = [], 0
        for m in re.finditer(r"^Solver \d+[ \t]*\n.*?^End[ \t]*$", text, re.M | re.S):
            blk = m.group(0)
            if (re.search(r"Linear System Solver\s*=\s*\"?Iterative", blk, re.I)
                    and not re.search(r"^\s*Linear System Abort Not Converged", blk, re.M | re.I)):
                blk = blk[:blk.rindex("End")] + "  Linear System Abort Not Converged = Logical False   ! ESS_NO_ABORT\nEnd"
            out.append(text[k:m.start()] + blk)
            k = m.end()
        return "".join(out) + text[k:]

    def _sector(self, text):
        """[case] sector_angle: the Stokes solver ESS's IncompressibleNS (the rotated slave frames), and in every Lua
        expression of a "Variable" list with Coordinate 1 (the distance from the divide in the strip) that coordinate
        replaced by the radius: Coordinate 2 appended to the list and tx[i] -> sqrt(tx[i]^2 + tx[n]^2) (sliding front
        zone, friction heating, initial temperatures, ...). Tables over Coordinate 1 (the initial geometry of `ess
        init`) stay in x: `ess transfer` puts the start state on the sector by radius."""
        old = 'Procedure = "IncompressibleNSVec" "IncompressibleNSSolver"'
        if old in text:
            lib = os.path.join(os.path.dirname(self.periodic_lib), "ESSIncompressibleNS")
            text = text.replace(old, f'Procedure = "{lib}" "IncompressibleNSSolver"   ! sector: rotated slave frames')
        if "ESSIncompressibleNS" not in text:
            raise ValueError("sector: the Stokes solver must be ESSIncompressibleNS (stokes_solver nsvec)")
        if self.slide_ybump:
            raise ValueError("sector: slide_ybump (a pattern in y) is not defined on a sector")
        pat = re.compile(r'(=\s*Variable\s+)([^\n]*)(\n\s*Real\s+(?:Lua|LUA|lua)\s+")([^"]*)(")')
        nsub = 0

        def fix(m):
            nonlocal nsub
            names = [v.strip().strip('"') for v in m.group(2).split(",")]
            low = [v.lower() for v in names]
            if "coordinate 1" not in low:
                return m.group(0)
            i = low.index("coordinate 1")
            n = len(names)
            rad = f"math.sqrt(tx[{i}]*tx[{i}] + tx[{n}]*tx[{n}])"
            if self.sector_divide:                     # inverted: the distance from the divide (the outer arc)
                rad = f"({self.sector_divide!r} - {rad})"
            expr = re.sub(rf"tx\[{i}\]", rad, m.group(4))
            nsub += 1
            c2 = ', "Coordinate 2"' if '"' in m.group(2) else ", Coordinate 2"
            return m.group(1) + m.group(2).rstrip() + c2 + m.group(3) + expr + m.group(5)
        text = pat.sub(fix, text)
        log.info(f"sector: {nsub} Lua expressions of Coordinate 1 now of the radius")
        return text

    def _residual_map(self, text):
        """ESS_RESIDUAL_MAP=1 (jobs RESIDUAL_MAP=1): after every Stokes and heat linear solve, r = b - A x (elmer/
        ResidualMap.F90, built into GLDistance.so): the global |r|/|b| per solve, the ranks holding the most of it
        (their share, centre and the node with the largest |r|) when a solve is far from converged, and the fields
        "Stokes Residual" and "Heat Residual" (|r| per node, momentum rows) in the base VTU. The Stokes solver's After
        Linsolve is GLDistance's FSSSAAfterLinsolve when the passive shelf is SSA: it calls ResidualMap first."""
        lib = os.path.join(os.path.dirname(self.ess_lib), "GLDistance")

        def add(text, pat, var, label):
            m = re.search(pat, text)
            if not m:
                log.warning(f"ESS_RESIDUAL_MAP: no {label} solver in the sif")
                return text
            i0 = max(text.rfind("\nSolver ", 0, m.start()), 0)
            i1 = text.index("\nEnd", m.start())
            sec = text[i0:i1]
            ks = [int(k) for k in re.findall(r"Exported Variable (\d+)", sec)]
            k = max(ks) + 1 if ks else 1
            sec += (f'\n  Exported Variable {k} = -dofs 1 "{var}"   ! ESS_RESIDUAL_MAP'
                    f'\n  Residual Map Variable = String "{var}"')
            if re.search(r"\n *After Linsolve *=", sec):
                if "FSSSAAfterLinsolve" not in sec:
                    log.warning(f"ESS_RESIDUAL_MAP: the {label} solver has another After Linsolve: no residual map")
                    return text
                sec += "\n  Residual Map = Logical True   ! FSSSAAfterLinsolve calls ResidualMap first"
            else:
                sec += f'\n  After Linsolve = File "{lib}" "ResidualMap"   ! ESS_RESIDUAL_MAP'
            log.info(f"ESS_RESIDUAL_MAP: {label}: the residual map after each linear solve (field {var!r})")
            return text[:i0] + sec + text[i1:]
        # the Stokes section by its solver, the heat section by its equation; the Stokes After Linsolve (if any) is
        # added by _fs_ssa before this
        text = add(text, r'Procedure = [^\n]*"IncompressibleNSSolver"', "Stokes Residual", "Stokes")
        if not self.stokes_only:
            text = add(text, r'Equation = String "Homologous Temperature Equation"', "Heat Residual", "heat")
            hd = os.environ.get("ESS_HEAT_DUMP")      # K[:R1:R2..]: at heat solve K the worst rank (and R1, R2..)
            if hd:                                    # write their local heat systems (heat_rank<R>_<K>.bin)
                k_, *rs_ = [v for v in re.split(r"[ ,:;]+", hd.strip()) if v]
                m = re.search(r'Equation = String "Homologous Temperature Equation"', text)
                i1 = text.index("\nEnd", m.start())
                text = (text[:i1] + f"\n  Residual Map Dump Solve = Integer {int(k_)}   ! ESS_HEAT_DUMP"
                        + (f'\n  Residual Map Dump Ranks = String "{" ".join(rs_)}"' if rs_ else "")
                        + '\n  Residual Map Dump Name = String "heat"' + text[i1:])
                log.info(f"ESS_HEAT_DUMP: heat solve {k_}: the worst rank" + (f" and ranks {' '.join(rs_)}" if rs_ else "")
                         + " write their systems (heat_rank<R>_<K>.bin)")
        return text

    def _vtu_every(self, text, every):
        """ESS_VTU_EVERY=N (testing, e.g. jobs/scaling_tests.cmd VTU_EVERY=1): every N time steps a VTU of the ice
        base (base_t*.pvtu: velocity, grounded mask, bedrock, distance to the grounding line) and of the surface
        (surface_t*.pvtu: velocity) in the run directory, for plots/plot_state_3d.py RUNDIR (step slider)"""
        text = text.replace('Variable = -nooutput "GL Distance"', 'Variable = "GL Distance"')
        # the base (Boundary Condition "interface", the one after "bedrock - filler") and the surface ("free surface")
        for name, key in (('Name = "interface"\n', "ESS Save Base"), ('Name = "free surface"', "ESS Save Surface")):
            k = text.rindex(name) if key == "ESS Save Base" else text.index(name)
            text = text[:k] + f"{key} = Logical True\n  " + text[k:]
        n = max(int(v) for v in re.findall(r"^Solver (\d+)", text, re.M)) + 1
        base = ["GroundedMask", "bedrock"] + (["GL Distance"] if self.fs_ssa_x is not None else [])
        heat = [] if self.stokes_only else ["Temperature"]       # the temperature panel of plots/plot_state_3d.py
        if self.thermal in ("nowater", "elmerstreams") and not self.stokes_only:   # the mask and the sheet
            base += ["ColdTempMask", "Water Sheet Thickness", "Melt Rate"]
            if self.thermal == "elmerstreams":
                base += ["Effective Pressure Output", "Hydraulic Conductivity Output", "Phi0 Output", "Szz Output", "zb"]
        sc = ["CFL", "Step Change"] if self.step_check else []
        if os.environ.get("ESS_RESIDUAL_MAP") == "1":     # where the linear solves left their error (ResidualMap)
            base += ["Stokes Residual"] + ([] if self.stokes_only else ["Heat Residual"])
        # ESS_VTU_FIRST = "F:N0" (jobs VTU_FIRST): every F steps over the first N0 steps, then every `every`: the
        # run's single timestep interval split in two (same dt; Elmer's Exec Intervals are per timestep interval and
        # count the global step: Offset F-1 gives F, 2F, .., N0, then every-1 gives 2 every, 3 every, ..)
        # step_offset (a run continuing a longer one, e.g. after a remesh: the steps done before it): the outputs at
        # the multiples of `every` of the whole run's step count, not of this Elmer run's
        o0 = (every - 1 - int(getattr(self, "step_offset", 0)) % every) % every
        ex, off = [every] * 10, [o0] * 10
        first = os.environ.get("ESS_VTU_FIRST")
        if first:
            f_, _, n0 = first.partition(":")
            f_, n0 = int(f_), int(n0 or 0)
            m = re.search(r"^ *Timestep Intervals = (\d+)\n *Timestep Sizes = (\S+)\n *Output Intervals = .*$", text, re.M)
            if m and f_ > 0 and 0 < n0 < int(m.group(1)):
                nst = int(m.group(1))
                text = (text[:m.start()] + f"  Timestep Intervals(2) = Integer {n0} {nst - n0}\n"
                        f"  Timestep Sizes(2) = Real {m.group(2)} {m.group(2)}\n"
                        f"  Output Intervals(2) = Integer {n0} {nst - n0}   ! ESS_VTU_FIRST {first}" + text[m.end():])
                ex[0], off[0] = f_, f_ - 1
                log.info(f"VTU output every {f_} steps for the first {n0}, then every {every}")
            else:
                log.info(f"ESS_VTU_FIRST {first}: not applied (a run of several timestep intervals, or too short)")
        # a run on a new mesh (--remesh-auto, or any continuation of a longer run) also writes its FIRST step
        # (basestart_t0001.pvtu, surfacestart_t0001.pvtu) unless that step is a regular output anyway: every mesh shows
        # in the frames at once (plots/vtu_frames.py puts it first), not only once the next multiple of N comes
        sets = [("base", "ESS Save Base", base + heat + sc, ex, off, ""),
                ("surface", "ESS Save Surface", heat + sc, ex, off, "")]
        if (self.remesh_auto or int(getattr(self, "step_offset", 0)) > 0) and o0 != 0:
            big, zero = [1000000000] * 10, [0] * 10
            sets += [("basestart", "ESS Save Base", base + heat + sc, big, zero, " start"),
                     ("surfacestart", "ESS Save Surface", heat + sc, big, zero, " start")]
        out = ""
        for m, (fname, key, fields, ex_, off_, tag) in enumerate(sets):
            eq = "base" if fname.startswith("base") else "surface"
            out += (f"\nSolver {n + m}\n"
                    '  Exec Solver = "After Timestep"\n'
                    f"  Exec Intervals(10) = Integer {' '.join(map(str, ex_))}   ! per Timestep Interval (ramps)\n"
                    # at steps N, 2N, ... (Elmer: without the offset 1, N + 1, ...)
                    f"  Exec Intervals Offset(10) = Integer {' '.join(map(str, off_))}\n"
                    f'  Equation = "vtu {eq}{tag}"\n'
                    '  Procedure = "ResultOutputSolve" "ResultOutputSolver"\n'
                    f'  Output File Name = "{fname}"\n'
                    '  Output Directory = "."\n'   # the run directory (default: the mesh directory)
                    '  Output Format = String "vtu"\n'
                    "  Save Boundaries Only = Logical True\n"
                    f'  Mask Name = String "{key}"\n'
                    '  Vector Field 1 = String "Velocity"\n'
                    + "".join(f'  Scalar Field {k} = String "{f}"\n' for k, f in enumerate(fields, 1))
                    + "End\n")
        return text.rstrip() + "\n" + out

    def _checkpoint_every(self, text, every, keep=False):
        """ESS_CHECKPOINT_EVERY=N (jobs CHECKPOINT_EVERY): every N steps the state written to checkpoint.bin.* in the
        run directory (overwritten each time), as the run's final state_out.bin: a long single run that dies can be
        continued from it (periodic_test/checkpoint_state.py RUNDIR START.npz OUT.npz)"""
        k = text.index('Equation = "StateWrite"')
        i = text.rindex("\nSolver ", 0, k) + 1
        j = text.index("\nEnd", k) + len("\nEnd")
        blk = text[i:j]
        n = max(int(v) for v in re.findall(r"^Solver (\d+)", text, re.M)) + 1
        blk = re.sub(r"^Solver \d+", f"Solver {n}", blk)
        o0 = (every - 1 - int(getattr(self, "step_offset", 0)) % every) % every    # aligned with the whole run
        blk = blk.replace('Exec Solver = "After All"', 'Exec Solver = "After Timestep"\n'
                          f"  Exec Intervals(10) = Integer {' '.join([str(every)] * 10)}   ! per Timestep Interval\n"
                          f"  Exec Intervals Offset(10) = Integer {' '.join([str(o0)] * 10)}   ! at steps N, 2N, ... "
                          "of the whole run")
        # Elmer refuses two solvers with one Equation name: the kept-state writer is "StateWriteKeep"
        blk = blk.replace('Equation = "StateWrite"', 'Equation = "StateWriteKeep"' if keep else 'Equation = "StateWriteCheckpoint"')
        # keep (ESS_CHECKPOINT_KEEP_EVERY=N, jobs CHECKPOINT_KEEP_EVERY): a second writer every N steps whose files are
        # never overwritten: keep.bin_t<step of this run>.<partition> (StateIO's Timestep Suffix), states to go back to
        fn = "keep.bin" if keep else "checkpoint.bin"
        blk = re.sub(r'State File = File "[^"]*"', f'State File = File "{fn}"', blk)
        if keep:
            blk = blk.replace(f'State File = File "{fn}"', f'State File = File "{fn}"\n  Timestep Suffix = Logical True')
        if fn not in blk or "After Timestep" not in blk:
            raise ValueError("checkpoint: the StateWrite solver of the template changed")
        return text.rstrip() + "\n\n" + blk + "\n"

    def _periodic_sides(self, text):
        """marine template: side 2 the periodic image of side 1 (bedrock, filler, ice), free ice sides"""
        if not self.marine:
            raise ValueError("[case] periodic_sides: marine template only")
        if self.sector_angle:      # side 2 (+A/2) the image of side 1 (-A/2) rotated by A about the z-axis
            move = f"  Periodic BC Rotate(3) = Real 0.0 0.0 {self.sector_angle!r}\n"
        else:
            move = f"  Periodic BC Translate(3) = Real 0.0 {self.width!r} 0.0\n"
        per = lambda master, names: (f"  Periodic BC = {master}\n" + move
                                     + "".join(f"  Periodic BC {n} = Logical True\n" for n in names))
        ice = ["Velocity 1", "Velocity 2", "Velocity 3", "Pressure", "Temperature", "Zs", "Zb"]
        if self.thermal == "elmerstreams":
            ice.append("Water Sheet Thickness")
        rock = ["Temperature"]
        for name, master, names in (("side2 bedrock", 7, rock), ("side2 filler", 11, rock), ("side2 ice", 15, ice)):
            k = text.index(f'Name = "{name}"')
            j = text.index("\nEnd", k)
            text = text[:j + 1] + per(master, names) + text[j + 1:]
        for name in ("side1 ice", "side2 ice"):
            k = text.index(f'Name = "{name}"')
            j = text.index("\nEnd", k)
            block = text[k:j]
            if "  Velocity 2 = 0.0\n" not in block:
                raise ValueError(f"periodic_sides: no 'Velocity 2 = 0.0' in {name}")
            block = block.replace("  Velocity 2 = 0.0\n", "", 1)
            if self.sector_angle and name == "side2 ice":
                # the velocity tied in (v_r, v_theta, v_z): the slave nodes in frames rotated from their masters'
                # (elmer/ESSIncompressibleNS.F90 ESSRotPeriodicFrames; periodic_test/rotper)
                block = block.replace("  Normal-Tangential Velocity = Logical True\n", "").replace(
                    "  Normal-Tangential Velocity = True\n", "")
                block = (block.rstrip("\n") + "\n  Normal-Tangential Velocity = Logical True"
                         "\n  ESS Rotational Periodic Velocity = Logical True\n  Rotational Normals = Logical True")
            text = text[:k] + block + text[j:]
        if self.sector_angle:
            # the vector folds of the periodic loads, normals and hydrostatic loads rotated (elmer/PeriodicUtils.F90)
            text = self._insert_in(text, 'Simulation Type = "transient"',
                                  "  ESS Rotational Periodic = Logical True   ! [case] sector_angle")
        return text

    def _heat_limiter(self, text):
        """[elmer] heat_limiter: T <= T0 in the ice (Elmer's soft limiter), its active set iterated within each step"""
        k = text.index('Equation = String "Homologous Temperature Equation"')
        i = text.rindex("\nSolver ", 0, k)
        j = text.index("\nEnd", k)
        sec = text[i:j]
        a = "  ! no limiter: the map must be smooth for Newton\n  Apply Limiter = Logical False"
        b = "  Nonlinear System Max Iterations = 1\n  Nonlinear System Min Iterations = 1"
        if a not in sec or b not in sec:
            raise ValueError("heat_limiter: the heat solver's limiter / nonlinear lines of the template changed")
        sec = sec.replace(a, "  ! [elmer] heat_limiter: T <= T0 in the ice (the material's Temperature Upper Limit)\n"
                             "  Apply Limiter = Logical True\n  Save Limiter = Logical True\n"
                             "  Limiter Load Tolerance = Real 1.0e-6\n  Limiter Value Tolerance = Real 1.0e-6")
        sec = sec.replace(b, f"  Nonlinear System Max Iterations = {self.heat_limiter_iters}   ! the limiter's active set\n"
                             "  Nonlinear System Min Iterations = 2")
        sec = sec.replace("  Nonlinear System Convergence Tolerance = 1.0e-10",
                          "  Nonlinear System Convergence Tolerance = 1.0e-8")
        text = text[:i] + sec + text[j:]
        m = text.index('Name = "ice material"')
        e_ = text.index("\nEnd", m)
        if "  Tm = Real #T0" not in text[m:e_]:
            raise ValueError("heat_limiter: no Tm line in the ice material of the template")
        return text[:m] + text[m:e_].replace("  Tm = Real #T0", "  Tm = Real #T0\n  Temperature Upper Limit = Real #T0"
                                                             "   ! [elmer] heat_limiter", 1) + text[e_:]

    def _slab_periodic_names(self):
        ice = ["Velocity 1", "Velocity 2", "Velocity 3", "Pressure", "Temperature", "Zs", "Zb"]
        if self.thermal == "elmerstreams":
            ice.append("Water Sheet Thickness")
        return ice, ["Temperature"]

    def _slab(self, text):
        """[case] geometry = "slab" (after _periodic_sides): the front (x = L) the periodic image of the inflow (x = 0)
        for the bedrock, filler and ice, as side 2 of side 1; no inflow velocity, no sea pressure at the front; no
        accumulation; gravity tilted by alpha = [case] slab_slope_deg in the x-z plane, g (sin a, 0, -cos a) on the
        ice (the flow down x; the bed z = slab_bed and the surface parallel planes of the model frame). The
        constants' vertical gravity is only used by the sea pressure and the hydrostatic loads of the contact, both
        zero with the sea far below the bed (ess_sl)."""
        if self.accum_schedule:
            raise ValueError("[case] geometry = slab: no accumulation (ess run --accumulation)")
        if self.fs_ssa_x is not None or self.shelf_cut_x is not None:
            raise ValueError("[case] geometry = slab: no shelf (fs_ssa / shelf_cut)")
        if self.thermal == "elmerstreams":
            raise ValueError("[case] geometry = slab: thermal = elmerstreams (the water sheet's potential is not "
                             "periodic in the tilted frame); use nowater, loads or frozen")
        a = "  Flow BodyForce 1 = Real 0\n  Flow BodyForce 2 = Real 0\n  Flow BodyForce 3 = Real #-gravity\n"
        if text.count(a) != 1:
            raise ValueError("slab: the ice body force of the template changed")
        text = text.replace(a, "  ! [case] geometry = slab: gravity tilted by ess_slab_alpha (the slope) in the x-z plane\n"
                               "  Flow BodyForce 1 = Real #gravity*math.sin(ess_slab_alpha)\n"
                               "  Flow BodyForce 2 = Real 0\n"
                               "  Flow BodyForce 3 = Real #-gravity*math.cos(ess_slab_alpha)\n")
        n = len(re.findall(r"^\s*(Zs|Output|FSSA) Accumulation = Real #aDIM[ \t]*$", text, re.M))
        if n != 3:
            raise ValueError(f"slab: expected 3 accumulation lines (Zs, Output, FSSA) in the template, found {n}")
        text = re.sub(r"^(\s*(?:Zs|Output|FSSA) Accumulation = )Real #aDIM[ \t]*$",
                      r"\1Real 0.0   ! [case] geometry = slab: no accumulation", text, flags=re.M)
        move = f"  Periodic BC Translate(3) = Real {self.slab_length!r} 0.0 0.0\n"
        ice, rock = self._slab_periodic_names()
        per = lambda master, names: (f"  Periodic BC = {master}\n" + move
                                     + "".join(f"  Periodic BC {nm} = Logical True\n" for nm in names))
        for name, master, names in (("front bedrock", 5, rock), ("front filler", 9, rock), ("front ice", 13, ice)):
            k = text.index(f'Name = "{name}"')
            j = text.index("\nEnd", k)
            text = text[:j + 1] + per(master, names) + text[j + 1:]
        drops = {"inflow ice": ["  Velocity 1 = 0.0\n", "  Velocity 2 = 0.0\n"],
                 "front ice": ["  ! fixed calving front at x = L: sea pressure below sea level, stress free above (ElmerStreams)\n",
                               "  Velocity 2 = 0.0\n", "  Flow Force BC = Logical True\n",
                               '  External Pressure = Variable Coordinate 3\n    Real Procedure "'
                               + self.buoyancy_lib + '" "SeaPressure"\n',
                               "  Compute Sea Pressure = Logical True\n"]}
        for name, lines in drops.items():
            k = text.index(f'Name = "{name}"')
            j = text.index("\nEnd", k)
            block = text[k:j]
            for ln in lines:
                if ln not in block:
                    raise ValueError(f"slab: no {ln.strip()!r} in the {name} boundary condition of the template")
                block = block.replace(ln, "", 1)
            text = text[:k] + block + "\n  ! [case] geometry = slab: periodic in x (no inflow / calving front)" + text[j:]
        return text

    @staticmethod
    def _vertical_refine(text, k):
        """[elmer] vertical_refine = k: every extruded layer split in k (see __init__)"""
        a, b = "  Extruded Mesh Levels = Integer 51", "  Extruded BC Layers(2) = Integer 28 29"
        if text.count(a) != 1 or text.count(b) != 1:
            raise ValueError("vertical_refine: the extrusion lines of the template changed (51 levels, BC layers 28 29)")
        return (text.replace(a, f"  Extruded Mesh Levels = Integer {50 * k + 1}   ! [elmer] vertical_refine = {k}")
                    .replace(b, f"  Extruded BC Layers(2) = Integer {27 * k + 1} {28 * k + 1}"))

    def _fs_iterative(self, text):
        """the free-surface solvers (Zb, Zs) with BiCGStab + ILU1 instead of the direct solver"""
        a = ('  Linear System Solver = Direct\n'
             '  Linear System Direct Method = $directsolver\n'
             '  Linear System Abort Not Converged = True\n'
             '  Linear System Convergence Tolerance = 1.0e-12')
        # ESS_FS_LINTOL (jobs FS_LINTOL): the iterative solve's tolerance (default 1e-12). Thin ice with many nodes at
        # the Min Zs limit (a growing sheet, 100 m): BiCGStab stalled at a relative residual of 1.5e-9 and aborted
        tol = float(os.environ.get("ESS_FS_LINTOL") or 1e-12)
        b = ('  Linear System Solver = Iterative\n'
             '  Linear System Iterative Method = BiCGStab\n'
             '  Linear System Preconditioning = ILU1\n'
             '  Linear System Max Iterations = 2000\n'
             '  Linear System Abort Not Converged = True\n'
             f'  Linear System Convergence Tolerance = {tol!r}')
        for name in ('Equation = "Free Surface Sea/Shelf"', 'Equation = "Free Surface Top"'):
            k = text.find(name)
            if k < 0:
                continue
            j = text.index("\nEnd", k)
            block = text[k:j]
            if a not in block:
                raise ValueError(f"linear_free_surface: no direct-solver lines in {name}")
            text = text[:k] + block.replace(a, b) + text[j:]
        return text

    @staticmethod
    def _section_end(text, marker):
        """index of the "\nEnd" closing the section that contains marker"""
        k = text.index(marker)
        return text.index("\nEnd", k)

    def _insert_in(self, text, marker, lines):
        """lines (str) added at the end of the section containing marker"""
        j = self._section_end(text, marker)
        return text[:j] + "\n" + lines.rstrip("\n") + text[j:]

    @staticmethod
    def _add_active(text, eq_name, ids):
        """append solver numbers to the Active Solvers list of the equation named eq_name"""
        k = text.index(f'Name = "{eq_name}"')
        m = re.compile(r"Active Solvers\s*\((\d+)\)\s*=\s*([\d ]+)").search(text, k)
        old = m.group(2).split()
        new = old + [str(i) for i in ids]
        return text[:m.start()] + f"Active Solvers({len(new)}) = {' '.join(new)}" + text[m.end():]

    def _accum_schedule(self, text):
        """the accumulation a function of time: every "<keyword> = Real #aDIM" (Zs / Output / FSSA Accumulation)"""
        pat = re.compile(r"^(\s*)([A-Za-z][A-Za-z ]*?) = Real #aDIM[ \t]*$", re.M)
        n = len(pat.findall(text))
        if n == 0:
            raise ValueError("accum_schedule: no '= Real #aDIM' line in the template")
        return pat.sub(lambda m: f'{m.group(1)}{m.group(2)} = Variable Time\n{m.group(1)}  Real Lua '
                                 f'"aDIM * ess_acc_t(tx[0])"   ! ess run --accumulation', text)

    def _sea_level_param(self, text):
        """sea level = the Lua parameter ess_sl in the constants and in every material (see sea_level_param)"""
        a = "  Sea Level = Real 0.0"
        if text.count(a) != 2:
            raise ValueError("sea_level_param: the sea level lines of the template changed")
        line = "  Sea Level = Real #ess_sl"
        # the surface limiter: the template's Min Zs = 1 m assumes sea level 0 (the surface above the sea);
        # with sea level a parameter: Min Zs = max(bed, sea level) + 1 m (land ice where the bed is above the sea,
        # e.g. a sheet grown with sea level lowered)
        mz = ('  Min Zs = Variable "bedrock"\n'
              '    Real Lua "math.max(tx[0], ess_sl) + 1.0"   ! [elmer] sea_level_param: max(bed, sea level) + 1')
        if getattr(self, "sea_level_schedule", None):       # a function of time (ess run --sea-level)
            line = '  Sea Level = Variable Time\n    Real Lua "ess_sl_t(tx[0])"'
            mz = ('  Min Zs = Variable "bedrock", Time\n'
                  '    Real Lua "math.max(tx[0], ess_sl_t(tx[1])) + 1.0"   ! max(bed, sea level(t)) + 1')
        if text.count("  Min Zs = Real 1.0") != 1:
            raise ValueError("sea_level_param: the Min Zs line of the template changed")
        text = text.replace("  Min Zs = Real 1.0", mz)
        text = text.replace(a, line)
        for m in ("Material 1", "Material 2"):              # the parent material of a bed element may be either
            k = text.index("\n" + m + "\n") + len(m) + 2
            text = text[:k] + line + "\n" + text[k:]
        return text

    def _stokes_iterations(self, text, n):
        """the Stokes solver: exactly n nonlinear iterations (contact grounding line, see contact_stokes_iters)"""
        k = text.index('Equation = "Stokes-Vec"')
        i = text.rindex("\nSolver ", 0, k)
        j = text.index("\nEnd", k)
        sec = text[i:j]
        a = "  Nonlinear System Min Iterations = 1\n  Nonlinear System Max Iterations = 1"
        if a not in sec:
            raise ValueError("contact_stokes_iterations: the Stokes nonlinear iteration lines of the template changed")
        sec = sec.replace(a, f"  ! contact grounding line: a second iteration applies the nodes SlidCoef_Contact ungrounded\n"
                             f"  Nonlinear System Min Iterations = {n}\n  Nonlinear System Max Iterations = {n}")
        return text[:i] + sec + text[j:]

    def _shelf_cut(self, text):
        """EXPERIMENTAL (see shelf_cut_km): the ice elements with a node beyond x = shelf_cut_x are passive for the
        Stokes solver (Elmer fixes their velocities at the current values). With shelf_cut_target, the face between
        active and passive elements (Elmer's "Passive Target" boundary) carries the normal stress of a free-floating,
        laterally uniform shelf of the local thickness H: sigma_nn = -rho_i g depth + rho_i g H (1 - rho_i/rho_w) / 2
        (cryostatic plus the uniform tension that balances the sea water on the shelf; Elmer/Ice MISMIP_FS-SSA puts
        the cryostatic part plus the SSA loads there). Without it, the face is stress free (only to test Elmer's
        passive machinery)."""
        if not self.marine:
            raise ValueError("shelf_cut_km: marine template only")
        k = text.index('Name = "bodyforce ice"')
        j = text.index("\nEnd", k)
        text = (text[:j] + "\n  ! shelf cut (shelf_cut_km): the Stokes problem ends at the cut, the shelf beyond is passive"
                f"\n  Passive Element Min Nodes = Integer 1\n  Flow Solution Passive = Variable Coordinate 1\n"
                f'    Real Lua "tx[0] - {self.shelf_cut_x!r}"' + text[j:])
        if not self.shelf_cut_target:
            return text
        n = max(int(m) for m in re.findall(r"^Boundary Condition (\d+)\s*$", text, re.M))
        bc = (f"\nBoundary Condition {n + 1}\n"
              '  Name = "shelf cut"\n'
              "  ! the active/passive interface of the shelf cut: the normal stress of a free-floating shelf\n"
              "  Passive Target = Logical True\n"
              "  Flow Force BC = Logical True\n"
              "  External Pressure = Variable depth, height\n"
              '    Real Lua "-rhoi*gravity*tx[0] + 0.5*rhoi*gravity*(tx[0] + tx[1])*(1 - rhoi/rhow)"\n'
              "  ComputeNormal = Logical False\n"
              "End\n")
        m = list(re.finditer(r"^Boundary Condition \d+\s*$", text, re.M))[-1]
        e = text.index("\nEnd", m.start()) + len("\nEnd")
        return text[:e] + "\n" + bc + text[e:]

    def _fs_ssa(self, text):
        """the moving full-Stokes region (see fs_ssa_km): the grounding-line distance solver, the passive condition
        on the ice and the active/passive interface with the free-floating shelf stress"""
        if not self.marine:
            raise ValueError("fs_ssa_km: marine template only")
        if self.shelf_cut_x is not None:
            raise ValueError("fs_ssa_km and shelf_cut_km exclude each other")
        lib = os.path.join(os.path.dirname(self.ess_lib), "GLDistance")
        n = max(int(v) for v in re.findall(r"^Solver (\d+)", text, re.M)) + 1
        sol = (f"Solver {n}\n"
               '  Exec Solver = "Before Timestep"\n'
               '  Equation = "GL distance"\n'
               f'  Procedure = File "{lib}" "GLDistance"\n'
               '  Variable = -nooutput "GL Distance"\n'
               "  Variable DOFs = 1\n"
               "  No Matrix = Logical True\n"
               + (f"  FS SSA Update Distance = Real {self.fs_ssa_update!r}   ! the full-Stokes region renewed when the "
                  "grounding line moved this far (m)\n" if self.fs_ssa_update > 0 else "")
               + (f"  Periodic Width = Real {self.width!r}   ! periodic sides: the distance wraps across the seam\n"
                  if self.periodic_sides and not self.sector_angle else "")
               + (f"  Periodic Angle = Real {math.radians(self.sector_angle)!r}   ! sector: the distance wraps across "
                  "the seam by the rotation\n" if self.sector_angle else "")
               + (f"  Periodic Seam Threshold = Real {self.fs_ssa_x!r}   ! jagged sides: periodic pairs active/passive "
                  "together\n" if self.cut_sides else "")
               + (f"  Periodic Seam Rows = Real {1.01 * self.width / max(self.y_elements, 1)!r}   "
                  "! the node rows next to the seam take the smaller of their own and their mirror distance\n"
                  if self.periodic_sides else "")
               + "End\n")
        ssa = self.fs_ssa_shelf == "ssa"
        # TESTING knobs for the SSA shelf: ESS_FS_SSA_PERIODIC=0 (no periodic coupling of the SSA velocity even with
        # periodic sides), ESS_FS_SSA_WALLS=1/0 (v = 0 on the side nodes; default: not periodic), ESS_FS_SSA_STRESS=0
        # (the interface keeps the free-floating formula instead of the SSA stress)
        ssa_periodic = self.periodic_sides and os.environ.get("ESS_FS_SSA_PERIODIC", "1") != "0"
        walls = (os.environ["ESS_FS_SSA_WALLS"] != "0") if os.environ.get("ESS_FS_SSA_WALLS") else not ssa_periodic
        ssa_stress = os.environ.get("ESS_FS_SSA_STRESS", "1") != "0"
        # The SSA shelf (re-floating the passive columns, its plug flow written into the Stokes solution, the interface
        # strain rate) every coupled iteration instead of once before the step, so the shelf and the interface stress
        # follow the iterated full-Stokes strip: the DEFAULT with the coupled loop (fs_coupled, adapted FSSA; run
        # once before the step, the shelf beside the iterated strip blew up at dt50 on the coupled-loop runs of
        # 10 Nov 2026). ESS_SSA_IN_LOOP=0: once before the step (the old way); =1: in the loop.
        ssa_loop = os.environ.get("ESS_SSA_IN_LOOP", "1" if self.fs_coupled else "0") == "1"
        if ssa_loop and not (self.fs_coupled or int(os.environ.get("ESS_COUPLED_ITERS") or 1) > 1):
            raise ValueError("ESS_SSA_IN_LOOP needs coupled iterations (ESS_FS_COUPLED=1 / ESS_COUPLED_ITERS > 1)")
        if ssa:     # the SSA shelf (fs_ssa_shelf): right after the distance, before every time step, on the ice base
            sol += (f"\nSolver {n + 1}\n"
                    + ('  Exec Solver = "Always"   ! ESS_SSA_IN_LOOP: every coupled iteration\n' if ssa_loop else
                       '  Exec Solver = "Before Timestep"\n')
                    + '  Equation = "FS SSA shelf"\n'
                    f'  Procedure = File "{lib}" "FSSSAShelf"\n'
                    '  Variable = -dofs 2 "SSA Velocity"\n'
                    '  Exported Variable 1 = -dofs 4 "SSA Strain"\n'
                    f"  FS SSA Distance = Real {self.fs_ssa_x!r}\n"
                    + (f"  SSA Periodic Angle = Real {math.radians(self.sector_angle)!r}   ! sector: the SSA velocity "
                       "tied in (v_r, v_theta)\n" if self.sector_angle and ssa_periodic else "")
                    + ("  SSA Side Nodes By Projector = Logical True   ! cut sector: the slaves from Elmer's projector\n"
                       if self.sector_cut and ssa_periodic else "")
                    + "  FS SSA Viscosity = Real #viscosity\n"
                    f"  FS SSA Walls = Logical {walls}\n"
                    f"  FS SSA Stress Relaxation = Real {float(os.environ.get('ESS_FS_SSA_RELAX', '0.25'))!r}\n"
                    + (("  Linear System Solver = Direct\n"
                        "  Linear System Direct Method = $directsolver\n")
                       if os.environ.get("ESS_FS_SSA_LINSYS") == "direct" else
                       # iterative (default): a fresh parallel MUMPS factorisation of the whole base every step took
                       # 10 s per step at 768 ranks, more than Stokes; the SSA operator is a well-conditioned 2D one
                       ("  Linear System Solver = Iterative\n"
                        "  Linear System Iterative Method = BiCGStab\n"
                        "  Linear System Preconditioning = ILU0\n"
                        "  Linear System Max Iterations = 2000\n"
                        "  Linear System Residual Output = 0\n"))
                    + "  Linear System Abort Not Converged = Logical True\n"
                    "  Linear System Convergence Tolerance = 1.0e-10\n"
                    "  Nonlinear System Max Iterations = 1\n"
                    "  Steady State Convergence Tolerance = 1.0e-5\n"
                    "End\n")
        k = text.index("!---------------- BOUNDARY CONDITIONS")
        k = text.rindex("\n", 0, k - 1)
        text = (text[:k] + "\n! the horizontal distance to the grounding line, every time step ([elmer] fs_ssa_km)\n"
                + sol + text[k:])
        text = self._add_active(text, "ice equations", [n])
        if ssa:
            text = self._add_active(text, "interface equations", [n + 1])
        # passive beyond the region: the ice, and the boundary elements of its base and surface (bodies of their own:
        # otherwise the sea pressure and spring of the passive shelf's base would still act on the interface nodes,
        # as Elmer/Ice's MISMIP_FS-SSA test also makes its base body passive)
        for bf in ("bodyforce ice", "bodyforce interface", "bodyforce freesurface"):
            k = text.index(f'Name = "{bf}"')
            j = text.index("\nEnd", k)
            text = (text[:j] + "\n  ! the moving full-Stokes region ([elmer] fs_ssa_km): passive beyond it for Stokes"
                    "\n  Passive Element Min Nodes = Integer 1\n  Flow Solution Passive = Variable GL Distance\n"
                    f'    Real Lua "tx[0] - {self.fs_ssa_x!r}"' + text[j:])
        # the shelf's force on the interface: "loads" (default: added to the Stokes right-hand side by
        # GLDistance's FSSSALinsolve), "elmer" (Elmer's Passive Target boundary: crashes in 3D, see FSSSALinsolve),
        # "0" (none: the interface stress free; tests). Env ESS_FS_SSA_TARGET.
        target = os.environ.get("ESS_FS_SSA_TARGET", "loads")
        if target == "0":
            return text
        if target == "loads":
            # the Stokes section by its procedure (IncompressibleNSVec, or ESSIncompressibleNS with [elmer] fssa = adapted)
            i0 = re.search(r'Procedure = [^\n]*"IncompressibleNSSolver"', text).start()
            i1 = text.index("\nEnd", i0)
            sec = text[i0:i1]
            rot = "RotateInitialGuess" in sec
            sec = re.sub(r"\n *Before Linsolve = .*", "", sec)
            sec += (f'\n  Before Linsolve = File "{lib}" "FSSSALinsolve"   ! [elmer] fs_ssa_km: the shelf force on the interface'
                    f"\n  FS SSA Distance = Real {self.fs_ssa_x!r}"
                    + ("\n  FS SSA Rotate Guess = Logical True" if rot else "")
                    + ("" if self.periodic_sides else
                       "\n  FS SSA Walls = Logical True   ! the walls take the y component of the interface force"))
            # ESS_FS_SSA_REBUILD="elements:grounding" (TESTING): the per-rank thresholds of the ILU rebuild after the
            # active set or the grounded mask changed (default 1:1, any change)
            # ESS_FS_SSA_REBUILD_PREC (e.g. ILU1): the preconditioner of a forced rebuild on a rank whose active set or
            # grounded mask changed (cheaper to factorise than the solver's ILU4; that one again at the scheduled
            # recompute)
            # ESS_ADAPTIVE_PREC="ILU0:ILU1:ILU2" (jobs ADAPTIVE_PREC): the Stokes preconditioner one level up after a slow
            # or unconverged solve, back to the first after 200 easy ones (FSSSALinsolve; needs Linear System Timing)
            # ESS_MATRIX_STATS=K (jobs MATRIX_STATS): every rank prints its Stokes matrix's rows, nonzeros and longest row
            # on the first K solves ("MatrixStats:" lines in elmer.log; FSSSALinsolve)
            # ESS_FOLD_PERIODIC=1 (jobs FOLD_PERIODIC): the periodic slave columns folded into their masters before
            # each solve (FSSSALinsolve; an exact rewrite; the unit constraint rows no longer pivot the ILU)
            if os.environ.get("ESS_FOLD_PERIODIC") == "1":
                sec += "\n  FS SSA Fold Periodic Columns = Logical True"
            # ESS_SEAM_PREC=ILU3 (jobs SEAM_PREC): the ranks holding periodic slave nodes factorise with this
            sp_ = os.environ.get("ESS_SEAM_PREC")
            if sp_:
                sec += f'\n  FS SSA Seam Preconditioning = String "{sp_}"'
            # ESS_DIAGNOSTICS=K (jobs DIAGNOSTICS): every rank's matrix, diagonals, ILU pivots and elements on the
            # first K solves of each run and after each stalled solve ("MatrixStats:" / "Diagnostics:" lines)
            # ESS_ILU_PIVOT_FIX=1 (jobs ILU_PIVOT_FIX): sign-flipped ILU pivots replaced by their rows' diagonals
            if os.environ.get("ESS_ILU_PIVOT_FIX") == "1":
                sec += "\n  FS SSA ILU Pivot Fix = Logical True"
            if os.environ.get("ESS_ILU_ORDER_SELECT") == "1":   # jobs ILU_ORDER_SELECT=1; needs Elmer patch 05
                sec += "\n  Linear System ILU Order Select = Logical True"
            if os.environ.get("ESS_REVERSE_ORDER") == "1":   # jobs REVERSE_ORDER=1; needs Elmer patch 04
                sec += "\n  Optimize Bandwidth Reverse = Logical True"
            dpr = os.environ.get("ESS_DUMP_RANKS")       # ESS_DUMP_RANKS="990 500" (jobs DUMP_RANKS): those ranks' systems
            if dpr:
                sec += f'\n  FS SSA Dump Ranks = String "{" ".join(re.split(r"[ ,:;]+", dpr.strip()))}"'
            dgk = os.environ.get("ESS_DIAGNOSTICS")
            if dgk:
                sec += f"\n  FS SSA Diagnostics = Integer {int(dgk)}"
                if not re.search(r"\n *Linear System Timing *=", sec):
                    sec += "\n  Linear System Timing = Logical True"
            mst = os.environ.get("ESS_MATRIX_STATS")
            if mst == "stall":
                sec += "\n  FS SSA Matrix Stats On Stall = Logical True"
            elif mst:
                sec += f"\n  FS SSA Matrix Stats = Integer {int(mst)}"
            ada = os.environ.get("ESS_ADAPTIVE_PREC")
            if ada:
                sec += f'\n  FS SSA Adaptive Preconditioning = String "{" ".join(re.split(r"[:,; ]+", ada.strip()))}"'
                fac = os.environ.get("ESS_ADAPTIVE_PREC_FACTOR")
                if fac:
                    sec += f"\n  FS SSA Adaptive Slow Factor = Real {float(fac)!r}"
                # back to the first level after this many easy solves in a row (ESS_ADAPTIVE_PREC_CALM; default 200: at
                # 20 the coarse run kept dropping to an ILU0 that failed, ~45 s every 10 steps)
                calm = int(os.environ.get("ESS_ADAPTIVE_PREC_CALM") or 200)
                sec += f"\n  FS SSA Adaptive Calm Solves = Integer {calm}"
                if not re.search(r"\n *Linear System Timing *=", sec):
                    sec += "\n  Linear System Timing = Logical True"
            if self.sector_angle:
                sec += (f"\n  FS SSA Periodic Angle = Real {math.radians(self.sector_angle)!r}   ! sector: side faces by "
                        "angle, a slave's interface force rotated to its master")
            if self.cut_sides:
                sec += "\n  FS SSA Side Faces By BC = Logical True   ! jagged sides: the side faces by their BCs"
            rp = os.environ.get("ESS_FS_SSA_REBUILD_PREC")
            if rp:
                sec += f'\n  FS SSA Rebuild Preconditioning = String "{rp}"'
            # ESS_FS_SSA_REBUILD_WORST=0 (or a share, e.g. 0.4): FSSSALinsolve rebuilds the ILU factors of the rank holding
            # more than this share of the scaled Stokes residual with old factors (default off in the library)
            rw = os.environ.get("ESS_FS_SSA_REBUILD_WORST")
            if rw:
                sec += f"\n  FS SSA Rebuild Worst Share = Real {float(rw)!r}"
            rb = os.environ.get("ESS_FS_SSA_REBUILD")
            if rb:
                el, _, gm = rb.partition(":")
                sec += (f"\n  FS SSA Rebuild Min Elements = Integer {int(el)}"
                        f"\n  FS SSA Rebuild Min Grounding Changes = Integer {int(gm or el)}")
            if ssa:
                if re.search(r"\n *After Linsolve *=", sec):
                    raise ValueError("fs_ssa_shelf = ssa: the Stokes solver already has an After Linsolve procedure")
                sec += (f"\n  FS SSA Shelf Stress = Logical {ssa_stress}   ! the interface stress from the SSA shelf's strain rate"
                        "\n  FS SSA Viscosity = Real #viscosity"
                        f'\n  After Linsolve = File "{lib}" "FSSSAAfterLinsolve"   ! the passive shelf\'s plug flow back')
            text = text[:i0] + sec + text[i1:]
            if ssa and ssa_periodic:      # the SSA velocity periodic like Zb (on the same base faces)
                k = text.index('Name = "side2 ice"')
                j = text.index("\nEnd", k)
                if "Periodic BC = " not in text[k:j]:
                    raise ValueError("fs_ssa_shelf with periodic_sides: side2 ice is not periodic")
                text = (text[:j] + "\n  Periodic BC SSA Velocity 1 = Logical True"
                        "\n  Periodic BC SSA Velocity 2 = Logical True" + text[j:])
            return text
        if target != "elmer":
            raise ValueError(f"ESS_FS_SSA_TARGET must be loads, elmer or 0, not {target!r}")
        nb = max(int(m) for m in re.findall(r"^Boundary Condition (\d+)\s*$", text, re.M))
        bc = (f"\nBoundary Condition {nb + 1}\n"
              '  Name = "full-Stokes / shelf interface"\n'
              "  ! the active/passive interface ([elmer] fs_ssa_km): the normal stress of a free-floating shelf\n"
              "  Passive Target = Logical True\n"
              "  Flow Force BC = Logical True\n"
              "  External Pressure = Variable depth, height\n"
              '    Real Lua "-rhoi*gravity*tx[0] + 0.5*rhoi*gravity*(tx[0] + tx[1])*(1 - rhoi/rhow)"\n'
              "  ComputeNormal = Logical False\n"
              "End\n")
        m = list(re.finditer(r"^Boundary Condition \d+\s*$", text, re.M))[-1]
        e = text.index("\nEnd", m.start()) + len("\nEnd")
        return text[:e] + "\n" + bc + text[e:]

    def _surface_dirichlet(self, text):
        """the upper surface: T = the surface temperature (Tsurf, or the warm snout ramp) instead of the transfer
        condition"""
        a = (f'  Heat Flux BC = Logical True\n  Heat transfer coefficient = Real {self.surface_transfer:g}\n')
        k = text.find('Name = "free surface"')
        if k < 0 or a not in text[k:k + 1500]:
            raise ValueError("surface_bc = dirichlet: the surface heat condition of the template changed")
        i = text.index(a, k)
        j = text.index("External Temperature =", i)
        return text[:i] + text[i + len(a):j] + "Temperature =" + text[j + len("External Temperature ="):]

    def _sliding_frozen(self, text):
        """[elmer] sliding = "frozen" (env ESS_SLIDING=frozen): a fully cold bed frozen to its substrate, no sliding at
        all where grounded: the tangential velocities (Velocity 2, 3 of the normal-tangential frame) 0 on grounded bed
        nodes, as the normal one; floating ice as before. The frozen grounding line only (the contact sliding function
        decides grounding through the sliding). With the contact grounding line (gl_mode = contact: the grounding line
        moves every step, the contact test needs the bed free to slip in the sliding law), the bed is frozen by friction
        instead: the Weertman coefficient where grounded the subtemperate law's cold limit, fcoeff x ess_slide_maxfactor
        (1e6 if 0), the same "frozen for practical purposes" as a bed ~2 K below melting under subtemperate sliding;
        env ESS_FROZEN_FACTOR overrides the factor."""
        if self.gl_mode == "contact":
            a = "TDepSliding(fcoeff, tx[0], dT, tx[1]) * ess_grounded(tx[2])"
            if a not in text:
                raise ValueError("sliding = frozen: the Weertman Friction Coefficient expression of the template changed")
            fac = os.environ.get("ESS_FROZEN_FACTOR")      # e.g. 1e3: kinder to the iterative Stokes solver
            f = repr(float(fac)) if fac else "(ess_slide_maxfactor > 0 and ess_slide_maxfactor or 1.0e6)"
            return text.replace(a, f"fcoeff * {f} * ess_grounded(tx[2])")
        if self.gl_mode != "frozen":
            raise ValueError("sliding = frozen: gl_mode must be 'frozen' or 'contact'")
        a = ('  Velocity 1 = 0.0\n  Velocity 1 Condition = Variable GroundedMask\n    Real MATC "tx[0] + 0.5"\n')
        if text.count(a) != 1:
            raise ValueError("sliding = frozen: the bed's Velocity 1 condition of the template changed")
        b = "".join(f'  Velocity {c} = 0.0   ! sliding = frozen: no slip where grounded\n'
                    f'  Velocity {c} Condition = Variable GroundedMask\n    Real MATC "tx[0] + 0.5"\n' for c in (2, 3))
        return text.replace(a, a + b)

    def _sliding_temperate(self, text):
        """Weertman friction as at the melting point everywhere: TDepSliding(fcoeff, T, dT, x) -> fcoeff"""
        a = "TDepSliding(fcoeff, tx[0], dT, tx[1]) * ess_grounded(tx[2])"
        if a in text:                                   # marine template
            # (with slide_ybump / slide_ydip the expression has the y factor after it: _slide_ybump ran first; the prefix still matches)
            text = text.replace(a, "fcoeff * ess_grounded(tx[2])")
        else:                                           # land template: no grounded mask in the sliding coefficient
            a = "TDepSliding(fcoeff, tx[0], dT, tx[1])"
            if text.count(a) != 1:
                raise ValueError("sliding = temperate: the Weertman Friction Coefficient expression of the template changed")
            text = text.replace(a, "fcoeff")
        # flux friction heating: the same coefficient (C = fcoeff, the y bump, grounded) times |u_b|^2
        f = ('  Heat Flux = Variable Temperature, Velocity 1, Velocity 2, Velocity 3, Coordinate 1, GroundedMask\n'
             '    Real Lua "TDepSliding(fcoeff, tx[0], dT, tx[4]) * ess_grounded(tx[5]) * (tx[1]*tx[1] + tx[2]*tx[2] + tx[3]*tx[3])"')
        if f in text:
            bump = ((f" * (1 + {self.slide_ybump!r} * math.sin(2 * math.pi * tx[3] / {self.width!r}))"
                     if self.slide_ybump else "") + self._ydip_factor(3))
            text = text.replace(f, '  Heat Flux = Variable Velocity 1, Velocity 2, Velocity 3, Coordinate 2, GroundedMask\n'
                                   f'    Real Lua "fcoeff * ess_grounded(tx[4]){bump} * (tx[0]*tx[0] + tx[1]*tx[1] + tx[2]*tx[2])"')
        return text

    def _thermal_loads(self, text):
        """friction heating from the Stokes loads, periodic-aware (see [elmer] thermal = loads). With periodic sides
        a periodic copy of the loads ("Periodic Flow Solution Loads", FixPeriodicLoads folded) is always made (run
        by the heat solver first, so it holds this step's loads); periodic_gl = fix: the heat load and the Friction
        Loads export use it; elmerstreams: the raw loads halved at y < 1; none: the raw loads."""
        if self.stokes_only:
            return text
        if not self.marine or self.gl_mode != "contact":
            raise ValueError("[elmer] thermal = 'loads': marine template with the contact grounding line only")
        old = ('Variable Flow Solution Loads 1, Flow Solution Loads 2, '
               'Flow Solution Loads 3, Velocity 1, Velocity 2, Velocity 3, Coordinate 2\n'
               '    Real Lua "frictionloads(tx[0],tx[1],tx[2],tx[3],tx[4],tx[5], W, W)"')
        n_old = 2 if self.friction_heat == "loads" else 1           # the heat load (loads only) and the export
        if text.count(old) != n_old:
            raise ValueError("thermal = loads: the loads friction-heating lines of the template changed")
        if self.periodic_gl == "elmerstreams":
            text = text.replace(old, old.replace("tx[5], W, W)", "tx[5], tx[6], W)"))
        elif self.periodic_gl == "fix":
            text = text.replace(old, old.replace("Flow Solution Loads ", "Periodic Flow Solution Loads "))
        if not self.periodic_sides:
            return text
        n = max(int(v) for v in re.findall(r"^Solver (\d+)", text, re.M))
        a, b = n + 1, n + 2
        lib = self.periodic_lib
        fpl = lambda num, ex, eq: (f'Solver {num}\n  Exec Solver = "{ex}"\n  Equation = "{eq}"\n'
                               f'  Procedure = "{lib}" "FixPeriodicLoads"\n  Source Variable = String "Flow Solution Loads"\n'
                               f'  Target Variable = String "Periodic Flow Solution Loads"\n'
                               f'  Periodic Mode = String "folded"\nEnd\n')
        k = text.index("!---------------- BOUNDARY CONDITIONS")
        k = text.rindex("\n", 0, k - 1)
        text = (text[:k] + "\n! periodic copy of the Stokes loads (friction heating): created before all, then run by "
                "the heat solver first (Pre Solvers)\n" + fpl(a, "Before All", "Periodic Flow Solution Loads Init") + "\n" + fpl(b, "Never", "Periodic Flow Solution Loads") + text[k:])
        text = self._add_active(text, "ice equations", [a, b])
        return self._insert_in(text, 'Equation = String "Homologous Temperature Equation"', f"  Pre Solvers(1) = {b}")

    def _fs_time_stepping(self, text):
        """[elmer] fssa and fs_coupled (see __init__)"""
        if self.fssa != "full":
            a = '$fssaflag = "full"'
            if a not in text:
                raise ValueError("fssa: no $fssaflag line in the template")
            if self.fssa == "none":
                text = text.replace("  FSSA Theta = Real 1.0", "  FSSA Theta = Real 0.0   ! [elmer] fssa = none")
            else:
                text = text.replace(a, f'$fssaflag = "{self.fssa}"   ! [elmer] fssa')
        if self.fssa == "adapted" and os.environ.get("ESS_FSSA_PREV_TIMESTEP") == "1":
            # the collaborator's form: u_prev of the previous TIME step (default: the previous iteration, as the paper)
            text = text.replace("  FSSA Flag = String $fssaflag", "  FSSA Flag = String $fssaflag\n"
                                "  FSSA Adapted Previous Time Step = Logical True   ! ESS_FSSA_PREV_TIMESTEP")
        if self.fssa == "adapted":
            old = 'Procedure = "IncompressibleNSVec" "IncompressibleNSSolver"'
            if text.count(old) != 1:
                raise ValueError("fssa = adapted: the Stokes procedure line of the template changed (or stokes_solver set)")
            lib = os.path.join(os.path.dirname(self.periodic_lib), "ESSIncompressibleNS")
            text = text.replace(old, f'Procedure = "{lib}" "IncompressibleNSSolver"   ! [elmer] fssa = adapted')
        if self.fs_coupled:
            # the mesh mapped to the new Zs / Zb INSIDE the coupled loop, after the free surfaces (a second instance of
            # the mapper, numbered after them, so the next iteration's Stokes solve sees the new geometry). The
            # Before Timestep mapper stays: the step's other Before Timestep solvers (normals, grounding line,
            # sea pressure) need the mesh at the start of the step. (Moving the first mapper into the loop instead,
            # it ran after them on the previous step's geometry: unstable even with one iteration.)
            k = text.index('Equation = "MapCoordinate"')
            i = text.rindex("\nSolver ", 0, k) + 1
            j = text.index("\nEnd", k) + len("\nEnd")
            blk = text[i:j]
            if 'Exec Solver = "Before Timestep"' not in blk:
                raise ValueError("fs_coupled: the MapCoordinate solver of the template changed")
            n0 = int(re.match(r"Solver (\d+)", blk).group(1))
            n = max(int(v) for v in re.findall(r"^Solver (\d+)", text, re.M)) + 1
            loop = re.sub(r"^Solver \d+", f"Solver {n}", blk)
            loop = loop.replace('Exec Solver = "Before Timestep"', 'Exec Solver = "Always"   ! [elmer] fs_coupled: in the loop')
            loop = loop.replace('Equation = "MapCoordinate"', 'Equation = "MapCoordinateLoop"')
            loop = re.sub(r'\n *Variable = -nooutput DummyR', '\n  Variable = -nooutput DummyRLoop', loop)
            # only the coordinates: no mesh velocity / update variables of its own. (The mesh velocity is the
            # mappers' "Mesh Velocity 3", which HeatSolve subtracts from the flow (ALE); this loop copy leaves it
            # as the Before-Timestep mapper set it.)
            loop = re.sub(r'\n *(Mesh Velocity Variable|Mesh Update Variable|Mesh Velocity First Zero|Exported Variable \d+)'
                          r' *=[^\n]*', '', loop)
            text = text.rstrip() + "\n\n! [elmer] fs_coupled: the mesh mapping inside the coupled loop\n" + loop + "\n"
            for m in list(re.finditer(r"Active Solvers\s*\((\d+)\)\s*=\s*([\d ]+)", text))[::-1]:
                ids = m.group(2).split()
                if str(n0) in ids:
                    new = ids + [str(n)]
                    text = text[:m.start()] + f"Active Solvers({len(new)}) = {' '.join(new)}" + text[m.end():]
        return text

    def _step_check(self, text):
        """elmer/StepCheck.F90 after every time step on the surface and base (see [elmer] step_check)"""
        n = max(int(v) for v in re.findall(r"^Solver (\d+)", text, re.M)) + 1
        lib = os.path.join(os.path.dirname(self.periodic_lib), "StepCheck")
        blk = f"""
! ---- time-step check ([elmer] step_check): CFL, change per step, relaxation number
Solver {n}
  Exec Solver = "After Timestep"
  Equation = "Step check"
  Procedure = "{lib}" "StepCheck"
  Variable = "CFL"
  Variable DOFs = 1
  Exported Variable 1 = -dofs 1 "Step Change"
  Ice Density = Real #rhoi
  Gravity = Real #gravity
  Viscosity = Real #viscosity
{self._dt_adapt_keys()}End
"""
        k = text.index("!---------------- BOUNDARY CONDITIONS")
        k = text.rindex("\n", 0, k - 1)
        text = text[:k] + "\n" + blk + text[k:]
        for eq in ("freesurface equations", "interface equations"):
            if f'Name = "{eq}"' in text:
                text = self._add_active(text, eq, [n])
        return text

    def _dt_adapt_keys(self):
        """ESS_DT_ADAPT = "MIN:MAX[:CFL target[:steps]]" (jobs DT_ADAPT): StepCheck ends the run when the time step should
        change (the CFL target within MIN .. MAX yr; up only after `steps` calm steps, default 50) and ess run carries
        on with the new step (see elmer/StepCheck.F90)"""
        v = os.environ.get("ESS_DT_ADAPT")
        if not v:
            return ""
        f = v.split(":")
        lo, hi = float(f[0]), float(f[1])
        tgt = float(f[2]) if len(f) > 2 and f[2] else 1.0
        nup = int(f[3]) if len(f) > 3 and f[3] else 50
        keys = (f"  Step Check Dt Control = Logical True\n  Step Check Dt Min = Real {lo!r}\n"
                f"  Step Check Dt Max = Real {hi!r}\n  Step Check CFL Target = Real {tgt!r}\n"
                f"  Step Check Dt Min Steps = Integer {nup}\n")
        # ESS_DT_ADAPT_CFL = base | surface | max (jobs DT_ADAPT_CFL): which CFL the step follows (default max: the larger
        # of the surface and the floating base; base: the shelf only)
        src = os.environ.get("ESS_DT_ADAPT_CFL")
        if src:
            if src not in ("base", "surface", "max"):
                raise ValueError(f"ESS_DT_ADAPT_CFL must be base, surface or max, not {src!r}")
            keys += f'  Step Check CFL Source = String "{src}"\n'
        # ESS_DT_ADAPT_HEAT = "MAX:MIN" (s; jobs DT_ADAPT_HEAT): by the heat solve's time instead of the CFL (half the
        # step after 2 heat solves slower than MAX in a row, double it after the calm steps faster than MIN)
        ht = os.environ.get("ESS_DT_ADAPT_HEAT")
        if ht:
            f = ht.split(":")
            keys += (f'  Step Check Dt Mode = String "heat"\n  Step Check Heat Time Max = Real {float(f[0])!r}\n'
                     f"  Step Check Heat Time Min = Real {float(f[1]) if len(f) > 1 and f[1] else 3.0!r}\n")
        return keys

    def _remesh_trigger(self, text):
        """elmer/RemeshTrigger.F90 after every time step on the ice base (see remesh_auto)"""
        n = max(int(v) for v in re.findall(r"^Solver (\d+)", text, re.M)) + 1
        lib = os.path.join(os.path.dirname(self.periodic_lib), "RemeshTrigger")
        env = lambda k, d: float(os.environ.get(k) or d)
        # ESS_VERBOSE_FINISH: every rank prints all of Elmer's messages from the exit on (where the end crashes)
        vfin = "  Verbose Finish = Logical True" if os.environ.get("ESS_VERBOSE_FINISH") else ""
        blk = f"""
! ---- remesh trigger (ess run --remesh-auto): ends the run when the curves leave the fine mesh
Solver {n}
  Exec Solver = "After Timestep"
  Equation = "Remesh trigger"
  Procedure = "{lib}" "RemeshTrigger"
  ! a primary variable as StepCheck has (without one Elmer's AddEquationBasics divided by zero at start-up)
  Variable = "Remesh Flag"
  Variable DOFs = 1
  Exported Variable 1 = -dofs 1 "Remesh Distance"
  GL Safety Distance = Real {env("ESS_REMESH_GL_SAFETY", 5000.0)!r}
  Transition Safety Distance = Real {env("ESS_REMESH_CT_SAFETY", 1000.0)!r}
  Transition Fraction = Real {env("ESS_REMESH_CT_FRACTION", 0.05)!r}
  Minimum Steps = Integer {int(env("ESS_REMESH_MIN_STEPS", 100))}   ! steps on a mesh before it may trigger again
{vfin}
End
"""
        k = text.index("!---------------- BOUNDARY CONDITIONS")
        k = text.rindex("\n", 0, k - 1)
        text = text[:k] + "\n" + blk + text[k:]
        if 'Name = "interface equations"' not in text:
            raise ValueError("remesh_auto: no interface equations (the ice base) in the template")
        return self._add_active(text, "interface equations", [n])

    def _thermal_nowater(self, text):
        """the cold/temperate mask moved every step with the no-water sheet (see [elmer] thermal = "nowater"); after
        _thermal_loads (the periodic friction loads)"""
        if self.stokes_only:
            return text
        if not self.marine or self.gl_mode != "contact":
            raise ValueError("[elmer] thermal = 'nowater': marine template with the contact grounding line only")
        n = max(int(v) for v in re.findall(r"^Solver (\d+)", text, re.M))
        ct = n + 1
        fixL = fixW = None
        nxt = n + 2
        if self.periodic_sides:
            fixL, fixW, nxt = n + 2, n + 3, n + 4
        sheet = nxt
        lib = self.periodic_lib
        # ESS_MASK_IN_LOOP=1 (with the coupled loop, ESS_FS_COUPLED): the mask, the periodic loads and the sheet in
        # the coupled iterations of each step, after the heat solve, the mask from the latest iteration's values: a
        # cold node heated past melting during the step turns temperate within it (and slides in the next Stokes
        # solve of the step), not a whole step later
        inloop = os.environ.get("ESS_MASK_IN_LOOP") == "1"
        if inloop and not (self.fs_coupled or int(os.environ.get("ESS_COUPLED_ITERS") or 1) > 1):
            raise ValueError("ESS_MASK_IN_LOOP needs coupled iterations (ESS_FS_COUPLED=1 / ESS_COUPLED_ITERS > 1)")
        ex_ct = '"Always"   ! ESS_MASK_IN_LOOP' if inloop else '"Before Timestep"'
        ex_after = '"Always"   ! ESS_MASK_IN_LOOP' if inloop else '"After Timestep"'
        cur = "\n  Use Current Values = Logical True   ! ESS_MASK_IN_LOOP" if inloop else ""
        blocks = [f"""
! ---- cold/temperate mask with the no-water sheet ([elmer] thermal = "nowater")
Solver {ct}
  Exec Solver = {ex_ct}{cur}
  Equation = "ColdTempMask"
  Procedure = "{self.thermal_libs['coldtemp']}" "ColdTempMaskSolver"
  Variable = "ColdTempMask"
  Variable DOFs = 1
  Toler = Real 1e-3
End
"""]
        if self.periodic_sides:
            fpl = lambda num, src, mode: (
                f'Solver {num}\n  Exec Solver = {ex_after}\n  Equation = "Periodic {src}"\n'
                f'  Procedure = "{lib}" "FixPeriodicLoads"\n  Source Variable = String "{src}"\n'
                f'  Target Variable = String "Periodic {src}"\n  Periodic Mode = String "{mode}"\nEnd\n')
            blocks.append("\n! periodic copies of the heat loads and weights (the melt; after the heat solve, before the "
                          "sheet)\n" + fpl(fixL, "Temperature Loads", "folded") + "\n"
                          + fpl(fixW, "Temperature Boundary Weights", "split"))
        pre = "Periodic " if self.periodic_sides else ""
        blocks.append(f"""
Solver {sheet}
  Exec Solver = {ex_after}
  Equation = "No-water sheet"
  Procedure = "{self.thermal_libs['nowater']}" "NoWaterSheet"
  Variable = "Water Sheet Thickness"
  Variable DOFs = 1
  Loads Variable = String "{pre}Temperature Loads"
  Weights Variable = String "{pre}Temperature Boundary Weights"
  Ice Density = Real #rhoi
  Latent Heat = Real #Lw
  Exported Variable 1 = -dofs 1 "Melt Rate"
End
""")
        k = text.index("!---------------- BOUNDARY CONDITIONS")
        k = text.rindex("\n", 0, k - 1)
        text = text[:k] + "\n" + "".join(blocks) + text[k:]
        # the mask now belongs to its solver: not exported by the frozen-field owner any more
        j = self._section_end(text, '"ESSNoOp"')
        i = text.rindex("Solver ", 0, j)
        sec = text[i:j]
        if '"ColdTempMask"' not in sec:
            raise ValueError("thermal = nowater: ColdTempMask is not exported by the frozen-field owner (ESSNoOp)")
        sec = re.sub(r'\n  Exported Variable (\d+) = -dofs 1 "ColdTempMask"', "", sec)
        text = text[:i] + sec + text[j:]
        if self.periodic_sides:
            text = self._add_active(text, "ice equations", [fixL, fixW])
        return self._add_active(text, "interface equations", [ct, sheet])

    def _thermal_elmerstreams(self, text):
        """ElmerStreams Marine_Term's thermal chain (see [elmer] thermal)"""
        if not self.marine or self.gl_mode != "contact":
            raise ValueError("[elmer] thermal = 'elmerstreams': marine template with the contact grounding line only")
        # friction_heat: loads (as ElmerStreams), flux (C(T)|u_b|^2 as a heat flux BC, as the Newton runs; the melt
        # from the heat solver's Temperature Loads includes it, as in ess spectrum's hydrology) or none (a spin-up)
        if not self.strain_heat or self.stokes_only:
            raise ValueError("[elmer] thermal = 'elmerstreams' needs strain_heat = true and the heat solve")
        fix, halve = self.periodic_gl == "fix", self.periodic_gl == "elmerstreams"
        n = max(int(v) for v in re.findall(r"^Solver (\d+)", text, re.M))
        ids = iter(range(n + 1, n + 20))
        # numbers in execution order within a step: the periodic copies of the heat loads before the sheet solver
        ct, stress = next(ids), next(ids)
        fixT = fixW = fixU0 = fixU = None
        if fix:
            fixT, fixW = next(ids), next(ids)
        sheet = next(ids)
        if fix:
            fixU0, fixU = next(ids), next(ids)
        it = ('  Linear System Solver = "Iterative"\n  Linear System Iterative Method = "BiCGStab"\n'
              '  Linear System Max Iterations = 300\n  Linear System Convergence Tolerance = 1.0E-09\n'
              '  Linear System Abort Not Converged = False\n  Linear System Preconditioning = "ILU0"\n'
              '  Linear System Residual Output = 100\n')
        lib = self.periodic_lib
        blocks = [f"""
! ---- ElmerStreams thermal chain ([elmer] thermal = "elmerstreams")
Solver {ct}
  Exec Solver = "Before Timestep"
  Equation = "ColdTempMask"
  Procedure = "{self.thermal_libs['coldtemp']}" "ColdTempMaskSolver"
  Variable = "ColdTempMask"
  Variable DOFs = 1
  Toler = Real 1e-3
  Floating Nodes Temperate = Logical True   ! floating and grounding-line nodes temperate, their sheet not reset
End

Solver {stress}
  Equation = String "StressSolver"
  Exec Solver = "after timestep"
  Procedure = File "ElmerIceSolvers" "ComputeDevStress"
  Variable = -nooutput "Sij"
  Variable DOFs = 1
  Flow Solver Name = String "Flow Solution"
  Stress Variable Name = String "Stress"
  Exported Variable 1 = "Stress"
  Exported Variable 1 DOFs = 6
{it}End
"""]
        if fix:
            fpl = lambda num, ex, src, tgt, mode, sfx="": (
                f'Solver {num}\n  Exec Solver = "{ex}"\n  Equation = "Periodic {src}{sfx}"\n'
                f'  Procedure = "{lib}" "FixPeriodicLoads"\n  Source Variable = String "{src}"\n'
                f'  Target Variable = String "{tgt}"\n  Periodic Mode = String "{mode}"\nEnd\n')
            blocks.append("\n! periodic copies of the loads (FixPeriodicLoads): the melt (after the heat solve, before the "
                          "sheet)\n" + fpl(fixT, "After Timestep", "Temperature Loads", "Periodic Temperature Loads", "folded")
                          + "\n" + fpl(fixW, "After Timestep", "Strain Heating Boundary Weights",
                                        "Periodic Strain Heating Boundary Weights", "split")
                          + "\n! the friction heating: created before all, then run by the heat solver first (Pre Solvers)\n"
                          + fpl(fixU0, "Before All", "Flow Solution Loads", "Periodic Flow Solution Loads", "folded", " Init")
                          + "\n" + fpl(fixU, "Never", "Flow Solution Loads", "Periodic Flow Solution Loads", "folded"))
        hmin_line = ((f"\n  Minimum Water Sheet Thickness = Real {self.sheet_hmin!r}   ! the sheet floored after "
                      "every linear solve (SheetSolverhwCS)" if getattr(self, "sheet_hmin", None) is not None else "")
                     + ("\n  Nonnegative Sheet Diffusion = Logical True   ! -K dN/dh and K capped at 0 "
                        "(SheetSolverhwCS)" if getattr(self, "sheet_dcap", False) else "")
                     + ("\n  Implicit Sheet Advection = Logical True   ! q0 = -K grad Phi0 as (K/h) h, h implicit "
                        "(SheetSolverhwCS)" if getattr(self, "sheet_implicit", False) else "")
                     + ("\n  Sheet Advection Upwinding = Logical True   ! streamline-upwind diffusion on it "
                        "(SheetSolverhwCS)" if getattr(self, "sheet_upwind", False) else "")
                     + (f"\n  Sheet K Over H Floor = Real {self.sheet_kh_floor!r}   ! K / max(h, floor) in the "
                        "advection speed; 0: K/h (SheetSolverhwCS)" if getattr(self, "sheet_implicit", False) else "")
                     + ("\n  Sheet Newton = Logical True   ! Newton once the change < 1e-2 or after 3 Picard "
                        "iterations (SheetSolverhwCS)" if getattr(self, "sheet_newton", False) else "")
                     + ("\n  Sheet Open At Grounding Line = Logical True   ! floating nodes not cold for the flux "
                        "(SheetSolverhwCS)" if getattr(self, "sheet_gl_open", False) else "")
                     + (f"\n  Sheet Melt Opening Coefficient = Real {self.sheet_melt_cm!r}   ! N = (N0 hr + Cm m)/"
                        "sqrt(h^2 + eps^2), floored: the flux's -N_m grad m (SheetSolverhwCS)"
                        if getattr(self, "sheet_melt_cm", 0.0) else ""))
        blocks.append(f"""
Solver {sheet}
  Exec Solver = "After Timestep"
  Equation = String "Sheet solver water sheet thickness"
  Variable = String "Water Sheet Thickness"
  Procedure = "{self.thermal_libs['sheet']}" "SheetSolverhw"{hmin_line}
  Linear System Solver = "Iterative"
  Linear System Iterative Method = "GCR"
  Linear System GCR Restart = Integer 200
  Linear System Max Iterations = 1500
  Linear System Convergence Tolerance = 1.0e-8
  Linear System Abort Not Converged = False
  Linear System Preconditioning = "{getattr(self, "sheet_prec", "ILU8")}"
  Linear System Residual Output = 100
  Nonlinear System Convergence Tolerance = {getattr(self, "sheet_tol", 1e-6)!r}
  Nonlinear System Max Iterations = 200
  Nonlinear System Min Iterations = 1
  Nonlinear System Relaxation Factor = Real {getattr(self, "sheet_relax", 0.5)!r}
  Sheet Relaxation Back Off = Integer {getattr(self, "sheet_backoff", 0)}   ! halve the relaxation every N iterations without convergence (SheetSolverhwCS)
  Nonlinear System Convergence Measure = "{getattr(self, "sheet_conv", "solution")}"
  Nonlinear System Reset Newton = Logical True
  Nonlinear System Newton After Iterations = 20
  Nonlinear System Newton After Tolerance = 1.0e-2
  Steady State Convergence Tolerance = 1.0E-05
  Exported Variable 1 = -dofs 1 "Melt rate"
  Exported Variable 2 = -dofs 1 "Effective Pressure Output"
  Exported Variable 3 = -dofs 3 "Water Flux"
  Exported Variable 4 = -dofs 1 "Hydraulic Conductivity Output"
  Exported Variable 5 = -dofs 1 "Phi0 Output"
  Exported Variable 6 = -dofs 1 "Szz Output"
  Nonlinear Update Exported Variables = Logical True
  Update Exported Variables = Logical True
End
""")
        k = text.index("!---------------- BOUNDARY CONDITIONS")
        k = text.rindex("\n", 0, k - 1)
        text = text[:k] + "\n" + "".join(blocks) + text[k:]
        # the mask now belongs to its solver: not exported by the frozen-field owner any more
        j = self._section_end(text, '"ESSNoOp"')
        i = text.rindex("Solver ", 0, j)
        text = text[:i] + text[i:j].replace('  Exported Variable 1 = -dofs 1 "ColdTempMask"\n', "")\
            .replace('  Exported Variable 1 = -dofs 1 "ColdTempMask"', "") + text[j:]
        text = self._add_active(text, "ice equations", [stress] + ([fixT, fixW, fixU0, fixU] if fix else []))
        text = self._add_active(text, "interface equations", [ct, sheet])
        # heat solver: the nodal coordinates (sheet solver), and the periodic friction loads first
        heat = 'Equation = String "Homologous Temperature Equation"'
        text = self._insert_in(text, heat, '  Exported Variable 4 = -dofs 3 "NodalCoords"'
                               + (f"\n  Pre Solvers(1) = {fixU}" if fix else ""))
        for bf in ("bodyforce bedrock", "bodyforce filler", "bodyforce ice"):
            text = self._insert_in(text, f'Name = "{bf}"', "\n".join(f"  NodalCoords {c} = Equals Coordinate {c}"
                                                                     for c in (1, 2, 3)))
        loads = "Periodic Temperature Loads" if fix else "Temperature Loads"
        weights = "Periodic Strain Heating Boundary Weights" if fix else "Strain Heating Boundary Weights"
        yarg = "tx[5]" if halve else "W"
        melt = (f'Variable "{loads}", "{weights}", "Friction Loads", "GroundedMask", "Time", "Coordinate 2"\n'
                f'    Real LUA "getmeltrate(tx[0],tx[1],tx[2],tx[3],tx[4],{yarg}, W) + Source*tx[2]"')
        text = self._insert_in(text, 'Name = "bodyforce interface"', f"""  ! water sheet (ElmerStreams)
  Melt Source = {melt}
  Melt Rate = {melt}
  Effective Pressure Output = Variable "Water Sheet Thickness", "Stress 3"
    Real Lua "N(tx[0], tx[1], N0, hr)"
  Hydraulic Conductivity Output = Variable "Effective Pressure Output"
    Real LUA "conductivity(tx[0])"
  ! diagnostics (base VTU): the sheet's potential Phi0 = -sigma_zz + rhow g zb and the Stokes sigma_zz it uses
  Phi0 Output = Variable "Stress 3", "zb"
    Real LUA "-tx[0] + rhow*gravity*tx[1]"
  Szz Output = Equals "Stress 3"
  Basal Velocity 2 = Equals Velocity 2
  Basal Velocity 3 = Equals Velocity 3""")
        if getattr(self, "sheet_melt_cm", 0.0):
            # the melt-opening term: N, dN/dh, d2N/dh2 also of the melt rate m (as the Melt Source: getmeltrate)
            mv = f'"{loads}", "{weights}", "Friction Loads", "GroundedMask", "Time", "Coordinate 2"'
            mm = lambda k0: (f"getmeltrate(tx[{k0}],tx[{k0 + 1}],tx[{k0 + 2}],tx[{k0 + 3}],tx[{k0 + 4}],"
                             f"{f'tx[{k0 + 5}]' if halve else 'W'}, W)")
            n_kw = (f'  Effective Pressure = Variable "Water Sheet Thickness", "Stress 3", {mv}\n'
                    f'    Real Lua "N(tx[0], tx[1], N0, hr, {mm(2)})"\n'
                    '  Hydraulic Conductivity = Variable "Effective Pressure"\n'
                    '    Real LUA "conductivity(tx[0])"\n'
                    f'  Effective Pressure First Derivative = Variable "Water Sheet Thickness", "Stress 3", {mv}\n'
                    f'    Real LUA "dNdh(tx[0],tx[1], N0, hr, {mm(2)})"\n'
                    f'  Effective Pressure Second Derivative = Variable "Water Sheet Thickness", {mv}\n'
                    f'     Real LUA "d2Ndh2(tx[0], N0, hr, {mm(1)})"\n'
                    f'  Effective Pressure Melt Derivative = Variable "Water Sheet Thickness", {mv}\n'
                    f'     Real LUA "dNdm(tx[0], N0, hr, {mm(1)})"')
            n_out = (f'  Effective Pressure Output = Variable "Water Sheet Thickness", "Stress 3", {mv}\n'
                     f'    Real Lua "N(tx[0], tx[1], N0, hr, {mm(2)})"')
        else:
            n_kw = None
        text = self._insert_in(text, 'Name = "ice material"', """  ! Hydrology model (ElmerStreams)
  Density Water = Real #rhow
  Diffusion coefficient = Real #k
  Bedrock bump height = Real #hr
  Cavity spacing = Real #lr
  Phi0 = Variable "Stress 3", "zb"
    Real LUA "-tx[0] + rhow*gravity*tx[1]"
  Effective Pressure = Variable "Water Sheet Thickness", "Stress 3"
    Real Lua "N(tx[0], tx[1], N0, hr)"
  Hydraulic Conductivity = Variable "Effective Pressure"
    Real LUA "conductivity(tx[0])"
  Effective Pressure First Derivative = Variable "Water Sheet Thickness", "Stress 3"
    Real LUA "dNdh(tx[0],tx[1], N0, hr)"
  Effective Pressure Second Derivative = Variable "Water Sheet Thickness"
     Real LUA "d2Ndh2(tx[0], N0, hr)"
  Hydraulic Conductivity First Derivative = Variable "Effective Pressure"
    Real LUA "dkappadN(tx[0])"\n""")
        if n_kw:
            old_n = ('  Effective Pressure = Variable "Water Sheet Thickness", "Stress 3"\n'
                     '    Real Lua "N(tx[0], tx[1], N0, hr)"\n'
                     '  Hydraulic Conductivity = Variable "Effective Pressure"\n'
                     '    Real LUA "conductivity(tx[0])"\n'
                     '  Effective Pressure First Derivative = Variable "Water Sheet Thickness", "Stress 3"\n'
                     '    Real LUA "dNdh(tx[0],tx[1], N0, hr)"\n'
                     '  Effective Pressure Second Derivative = Variable "Water Sheet Thickness"\n'
                     '     Real LUA "d2Ndh2(tx[0], N0, hr)"')
            old_o = ('  Effective Pressure Output = Variable "Water Sheet Thickness", "Stress 3"\n'
                     '    Real Lua "N(tx[0], tx[1], N0, hr)"')
            if text.count(old_n) != 1 or text.count(old_o) != 1:
                raise ValueError("sheet_melt_n: the sheet's Effective Pressure keywords not found once in the sif")
            text = text.replace(old_n, n_kw).replace(old_o, n_out)
        if getattr(self, "sheet_melt_mc", 0.0):
            # the conductivity and its N-derivative also of the melt rate (refreezing seals the sheet)
            mvk = f'"{loads}", "{weights}", "Friction Loads", "GroundedMask", "Time", "Coordinate 2"'
            mk = f"getmeltrate(tx[1],tx[2],tx[3],tx[4],tx[5],{f'tx[6]' if halve else 'W'}, W)"
            for kw, fn, nv in (("Hydraulic Conductivity", "conductivity", "Effective Pressure"),
                               ("Hydraulic Conductivity First Derivative", "dkappadN", "Effective Pressure"),
                               ("Hydraulic Conductivity Output", "conductivity", "Effective Pressure Output")):
                old_k = f'  {kw} = Variable "{nv}"\n    Real LUA "{fn}(tx[0])"'
                if text.count(old_k) != 1:
                    raise ValueError(f"sheet_melt_k: {kw} not found once in the sif")
                text = text.replace(old_k, f'  {kw} = Variable "{nv}", {mvk}\n    Real LUA "{fn}(tx[0], {mk})"')
        text = self._insert_in(text, "Initial Condition 4", '  Water Sheet Thickness = Variable "Coordinate 1"\n'
                               '    Real Lua "InitialSheet(tx[0])"')
        # bed: the sheet at hr under floating ice; friction heating from the (periodic) loads
        text = self._insert_in(text, 'Name = "interface"\n  Body ID = 4',
                               '  Water Sheet Thickness = Real #hr\n'
                               '  Water Sheet Thickness Condition = Variable "Time","GroundedMask"\n'
                               '    Real LUA "IfThenElse(tx[0]>1E-5, -tx[1], -1)"')
        old = ('  Temperature Load = Variable Flow Solution Loads 1, Flow Solution Loads 2, '
               'Flow Solution Loads 3, Velocity 1, Velocity 2, Velocity 3, Coordinate 2\n'
               '    Real Lua "frictionloads(tx[0],tx[1],tx[2],tx[3],tx[4],tx[5], W, W)"')
        if self.friction_heat in ("none", "flux"):         # no friction heat load to make periodic (flux: the Heat Flux BC)
            old = None
        elif old not in text:
            raise ValueError("thermal: the loads friction-heating lines of the template changed")
        if old is not None:
            new = old
            if fix:
                new = old.replace("Flow Solution Loads ", "Periodic Flow Solution Loads ")
            elif halve:
                new = old.replace("tx[5], W, W)", "tx[5], tx[6], W)")
            text = text.replace(old, new)
        # Lua: the hydrology functions and parameters after parameters.lua
        k = text.index("Header")
        text = text[:k] + f"!---LUA BEGIN\n! assert(loadfile('{self.hydro_lua}'))()\n!---LUA END\n\n" + text[k:]
        return text

    def _friction_noise_lua(self, c) -> str:
        """the Lua of [elmer] friction_noise: mode tables and ess_fnoise(x, y) (see __init__)"""
        e = self.cfg.get("elmer", {})
        lam = float(os.environ.get("ESS_FRICTION_NOISE_KM") or e.get("friction_noise_km", 20.0)) * 1e3
        seed = int(os.environ.get("ESS_FRICTION_NOISE_SEED") or e.get("friction_noise_seed", 1))
        rng = np.random.default_rng(seed)
        L = float(c.get("front_km", 0.0)) * 1e3 or 1.0e6
        if self.sector_angle:
            A = math.radians(self.sector_angle)
            r0, r1 = ((self.sector_divide - L, self.sector_divide) if self.sector_divide
                      else (float(c.get("sector_r0_km", 15.0)) * 1e3, L))
            lat = A * 0.5 * (r0 + r1)          # the lateral period (m) at the mid radius
            xi_rng = (r0, r1)
        else:
            lat = self.width
            xi_rng = (0.0, L)
        K, M, Ph, Am = [], [], [], []
        for o, (fac, amp) in enumerate(((1.0, 1.0), (0.5, 0.5), (0.25, 0.25))):
            for _ in range(16):
                ln = lam * fac * rng.uniform(0.8, 1.25)
                al = rng.uniform(0.0, 2 * math.pi)
                m = int(round(math.sin(al) * lat / ln))          # whole periods across: periodic
                K.append(2 * math.pi * math.cos(al) / ln)
                M.append(m)
                Ph.append(rng.uniform(0.0, 2 * math.pi))
                Am.append(amp * rng.uniform(0.5, 1.0))
        K, M, Ph, Am = map(np.array, (K, M, Ph, Am))
        # normalised to max |n| = 1 over the domain (a 400 x 200 sample)
        xi = np.linspace(*xi_rng, 400)[:, None, None]
        u = np.linspace(0.0, 1.0, 200)[None, :, None]
        n = np.sum(Am * np.cos(2 * math.pi * M * u + K * xi + Ph), axis=-1)
        Am = Am / float(np.abs(n).max())
        f = lambda v, fmt: "{" + ", ".join(fmt.format(t) for t in v) + "}"
        geo = (f"ess_fn_sector = 1\ness_fn_A = {math.radians(self.sector_angle)!r}\n" if self.sector_angle
               else f"ess_fn_sector = 0\ness_fn_W = {float(self.width)!r}\n")
        log.info(f"friction noise: +-{self.fnoise:g} x n(x, y), {len(K)} modes, wavelength {lam / 1e3:g} km "
                 f"(octaves 1, 1/2, 1/4), seed {seed}, periodic across ({lat / 1e3:.0f} km at the mid radius)"
                 if self.sector_angle else
                 f"friction noise: +-{self.fnoise:g} x n(x, y), {len(K)} modes, wavelength {lam / 1e3:g} km, seed {seed}")
        return ("\n-- [elmer] friction_noise: the sliding coefficient times ess_fnoise(x, y) (ess/elmer.py)\n"
                + geo + f"ess_fn_amp = {self.fnoise!r}\n"
                + "ess_fn_k = " + f(K, "{:.10e}") + "\n" + "ess_fn_m = " + f(M, "{:d}") + "\n"
                + "ess_fn_p = " + f(Ph, "{:.10f}") + "\n" + "ess_fn_a = " + f(Am, "{:.10f}") + "\n"
                + "function ess_fnoise(x, y)\n"
                "  local xi, u\n"
                "  if ess_fn_sector > 0 then\n"
                "    xi = math.sqrt(x * x + y * y)\n"
                "    u = ((math.atan2 or math.atan)(y, x) + 0.5 * ess_fn_A) / ess_fn_A\n"
                "  else\n"
                "    xi = x\n"
                "    u = y / ess_fn_W\n"
                "  end\n"
                "  local s = 0.0\n"
                "  for k = 1, #ess_fn_a do\n"
                "    s = s + ess_fn_a[k] * math.cos(2 * math.pi * ess_fn_m[k] * u + ess_fn_k[k] * xi + ess_fn_p[k])\n"
                "  end\n"
                "  return 1.0 + ess_fn_amp * s\n"
                "end\n")

    def _friction_noise(self, text):
        """[elmer] friction_noise: the Weertman friction coefficient and the flux friction heating times
        ess_fnoise(x, y) (raw Cartesian coordinates appended to the variables: after _sector)"""
        pat = re.compile(r'(  (?:Weertman Friction Coefficient|Heat Flux) = Variable )([^\n]*)\n(\s*Real [Ll]ua ")([^"]*)"')
        n_done = 0

        def sub(m):
            nonlocal n_done
            name = m.group(0).split("=")[0].strip()
            expr = m.group(4)
            if name == "Heat Flux" and "fcoeff" not in expr and "TDepSliding" not in expr:
                return m.group(0)               # not the friction heating
            nv = len([v for v in m.group(2).split(",") if v.strip()])
            n_done += 1
            return (f"{m.group(1)}{m.group(2)}, Coordinate 1, Coordinate 2\n{m.group(3)}({expr}) * "
                    f'ess_fnoise(tx[{nv}], tx[{nv + 1}])"')
        text = pat.sub(sub, text)
        if n_done < 1 or "Weertman Friction Coefficient = Variable" not in text:
            raise ValueError("friction_noise: no Weertman Friction Coefficient Lua expression in the template")
        return text

    def _ydip_factor(self, yi):
        """Lua factor of the friction dip across the width, y = tx[yi] ('' without a dip)"""
        out = ""
        if self.slide_ydip:
            out += f" * (1 - {self.slide_ydip!r} * math.exp(-((tx[{yi}] - {self.width / 2!r}) / {self.slide_ydip_width!r})^2))"
        if self.slide_ymid is not None:
            m, sd = self.slide_ymid, self.slide_yside
            if self.slide_ylog:
                lm, ls = math.log(m), math.log(sd)
                out += f" * math.exp({(ls + lm) / 2!r} + {(ls - lm) / 2!r} * math.cos(2 * math.pi * tx[{yi}] / {self.width!r}))"
            else:
                out += f" * ({(sd + m) / 2!r} + {(sd - m) / 2!r} * math.cos(2 * math.pi * tx[{yi}] / {self.width!r}))"
        return out

    def _ybump_factor(self, yi, ti=None):
        """Lua factor of the sliding coefficient across the width: the bump 1 + slide_ybump sin(2 pi y / width) (its
        amplitude linear in the Elmer run's time, variable index ti, with --ybump-ramp) and the friction dip;
        y = tx[yi]"""
        end = getattr(self, "slide_ybump_end", None)
        if end is None or end == self.slide_ybump:
            amp = f"{self.slide_ybump!r}"
        else:
            H = float(self.slide_ybump_horizon)
            amp = f"({self.slide_ybump!r} + ({end - self.slide_ybump!r}) * math.min(tx[{ti}] / {H!r}, 1))"
        return f" * (1 + {amp} * math.sin(2 * math.pi * tx[{yi}] / {self.width!r})){self._ydip_factor(yi)}"

    def _slide_ybump(self, text):
        """the sliding coefficient times 1 + slide_ybump sin(2 pi y / width) (and the friction dip). Marine template:
        Variable Temperature, Coordinate 1, GroundedMask (ess_grounded); land template: Variable Temperature,
        Coordinate 1 (no grounded mask)"""
        marine_a = ('  Weertman Friction Coefficient = Variable Temperature, Coordinate 1, GroundedMask\n'
                    '    Real lua "TDepSliding(fcoeff, tx[0], dT, tx[1]) * ess_grounded(tx[2])"')
        land_a = ('  Weertman Friction Coefficient = Variable Temperature, Coordinate 1\n'
                  '    Real lua "TDepSliding(fcoeff, tx[0], dT, tx[1])"')
        if marine_a in text:
            a, vars_, base, yi = marine_a, "Temperature, Coordinate 1, GroundedMask", \
                "TDepSliding(fcoeff, tx[0], dT, tx[1]) * ess_grounded(tx[2])", 3
        elif land_a in text:
            a, vars_, base, yi = land_a, "Temperature, Coordinate 1", "TDepSliding(fcoeff, tx[0], dT, tx[1])", 2
        else:
            raise ValueError("slide_ybump: the Weertman Friction Coefficient lines of the template changed")
        end = getattr(self, "slide_ybump_end", None)
        ramp = not (end is None or end == self.slide_ybump)
        fac = self._ybump_factor(yi, yi + 1)
        b = (f'  Weertman Friction Coefficient = Variable {vars_}, Coordinate 2{", Time" if ramp else ""}\n'
             f'    Real lua "{base}{fac}"')
        text = text.replace(a, b)
        # flux friction heating: the same y factor as the sliding coefficient (tau_b . u_b = C |u_b|^2); its variables
        # Temperature, Velocity 1-3, Coordinate 1, GroundedMask, then Coordinate 2 (index 6) and Time (7)
        f = ('  Heat Flux = Variable Temperature, Velocity 1, Velocity 2, Velocity 3, Coordinate 1, GroundedMask\n'
             '    Real Lua "TDepSliding(fcoeff, tx[0], dT, tx[4]) * ess_grounded(tx[5]) * (tx[1]*tx[1] + tx[2]*tx[2] + tx[3]*tx[3])"')
        if f in text and self.sliding != "temperate":    # temperate: _sliding_temperate writes its own (with the bump)
            hfac = self._ybump_factor(6, 7)
            text = text.replace(f, '  Heat Flux = Variable Temperature, Velocity 1, Velocity 2, Velocity 3, Coordinate 1, GroundedMask, '
                                   'Coordinate 2' + (", Time" if ramp else "") + '\n'
                                   f'    Real Lua "TDepSliding(fcoeff, tx[0], dT, tx[4]) * ess_grounded(tx[5]){hfac} * '
                                   '(tx[1]*tx[1] + tx[2]*tx[2] + tx[3]*tx[3])"')
        return text

    def _cartesian_bed(self, text):
        """the bed boundary condition ("interface") in x/y/z components (see cartesian_bed)"""
        if self.marine and self.gl_mode == "contact":
            raise ValueError("cartesian_bed: the contact grounding line needs normal-tangential velocities; use the "
                             "frozen one (ess run --gl frozen)")
        k = text.index("Normal-Tangential Velocity = Logical True")      # the bed condition (the only N-T one)
        i = text.rindex("Boundary Condition", 0, k)
        j = text.index("\nEnd", k)
        bc = text[i:j]
        swaps = [("  Normal-Tangential Velocity = Logical True", "  Normal-Tangential Velocity = Logical False"),
                 ("  Velocity 1 = 0.0", "  Velocity 3 = 0.0"),                       # no flow through the bed
                 ("  Velocity 1 Condition", "  Velocity 3 Condition")]
        for a, b in swaps:
            if a in bc:
                bc = bc.replace(a, b)
        # slip coefficients: N-T (1 normal, 2/3 tangential) -> x/y/z (3 vertical, 1/2 horizontal), via markers
        bc = (bc.replace("  Slip Coefficient 1 =", "  @S3@ =").replace("  Slip Coefficient 2 =", "  @S1@ =")
                .replace("  Slip Coefficient 3 =", "  @S2@ ="))
        for k in "123":
            bc = bc.replace(f"  @S{k}@ =", f"  Slip Coefficient {k} =")
        if "Normal-Tangential Velocity = Logical False" not in bc:
            raise ValueError("cartesian_bed: no Normal-Tangential Velocity line in the interface condition")
        return text[:i] + bc + text[j:]

    def state_records(self, x) -> Records:
        rec = dict(self.layout.to_records(np.asarray(x, float)))
        rec.update(self.frozen)
        rec.update(self.warm_records)
        return rec

    # ---------------------------------------------------------------- running Elmer
    def _launch(self, run_dir, tag):
        cmd = shlex.split(self.mpirun.format(n=self.n_procs)) + [self.solver, "run.sif"]
        logf = os.path.join(run_dir, "elmer.log")
        retries = int(os.environ.get("ESS_LAUNCH_RETRIES", "2"))      # a rank that crashes at start-up (signal, in the first
        for attempt in range(retries + 1):                            # 2 min, no Elmer error message) is a node's problem: run again
            t0 = time.time()
            with open(logf, "w") as f:
                try:
                    ret = self._run_watched(cmd, run_dir, f, logf, tag)
                except subprocess.TimeoutExpired:
                    raise ModelFailure(f"{tag}: Elmer timed out after {self.timeout:.0f} s (log {logf})")
                except FileNotFoundError as e:
                    raise ModelFailure(f"{tag}: cannot launch {cmd[0]}: {e}")
            dt = time.time() - t0
            with open(logf, errors="replace") as f:
                logtxt = f.read()
            tail = logtxt[-20000:]
            # the whole log: per-rank warnings at the end (e.g. StateIO at 768 ranks) can push ALL DONE out of the tail
            if ret != 0 or not ("ALL DONE" in logtxt or "ELMER SOLVER FINISHED" in tail):
                err = [l for l in tail.splitlines() if "ERROR" in l or "Fatal" in l or "FATAL" in l][-3:]
                if (ret < 0 or ret > 128) and dt < 120 and not err and attempt < retries:
                    log.warning(f"{tag}: Elmer crashed at start-up (exit {ret}) after {dt:.0f} s; running it again "
                                f"({attempt + 1} of {retries}); log kept as {logf}.crash{attempt + 1}")
                    os.replace(logf, f"{logf}.crash{attempt + 1}")
                    continue
                if "Try some cheaper preconditioner" in tail or "larger than HUGE(Integer)" in tail:
                    raise IluTooLarge(f"{tag}: Elmer stopped: an ILU factorisation too large (CRS_IncompleteLU, "
                                      f"after {dt:.0f} s); see {logf}", run_dir=run_dir)
                raise ModelFailure(f"{tag}: Elmer failed (exit {ret}) after {dt:.0f} s; see {logf}"
                                   + ("\n  " + "\n  ".join(err) if err else ""))
            return dt

    def _run_watched(self, cmd, run_dir, f, logf, tag):
        """run Elmer (cmd, output to f); returns its exit code. With stokes_iter_limit > 0 (ess run --remesh-auto with
        ESS_STOKES_ITER_REMESH=N) the log is read every 10 s during the run's FIRST Stokes linear solve: its GCR
        iteration lines ("   gcr:  k ...", printed with Linear System Residual Output = 1) are the first GCR solve of
        the log (Stokes is the first time-step solver to use GCR; the mesh update before it uses BiCGStabl). When k
        passes N, Elmer is stopped (SIGTERM, then SIGKILL after 60 s) and SlowStokes raised: the driver remeshes the
        start state. The check ends when that solve ends (k starts again from 1, or the Stokes solver's time line)."""
        lim = int(getattr(self, "stokes_iter_limit", 0) or 0)
        if lim <= 0:
            return subprocess.run(cmd, cwd=run_dir, stdout=f, stderr=subprocess.STDOUT,
                                  timeout=self.timeout).returncode
        t0 = time.time()
        pr = subprocess.Popen(cmd, cwd=run_dir, stdout=f, stderr=subprocess.STDOUT)
        pos, kmax, rest, watching = 0, 0, "", True
        gcr = re.compile(r"^\s*gcr:\s*(\d+)")
        while True:
            try:
                return pr.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            if self.timeout and time.time() - t0 > self.timeout:
                pr.kill()
                pr.wait()
                raise subprocess.TimeoutExpired(cmd, self.timeout)
            if not watching:
                continue
            with open(logf, errors="replace") as g:
                g.seek(pos)
                chunk = g.read()
                pos = g.tell()
            lines = (rest + chunk).split("\n")
            rest = lines.pop()                                   # a line not finished yet
            for ln in lines:
                if "Solver time" in ln and "stokes-vec" in ln.lower():
                    watching = False
                    break
                m = gcr.match(ln)
                if not m:
                    continue
                k = int(m.group(1))
                if k < kmax:                                     # a new GCR solve started: the first one is done
                    watching = False
                    break
                kmax = k
                if k > lim:
                    log.warning(f"{tag}: the first Stokes solve passed {lim} GCR iterations ({k} after "
                                f"{time.time() - t0:.0f} s): stopping Elmer to remesh (ESS_STOKES_ITER_REMESH)")
                    pr.terminate()
                    try:
                        pr.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        pr.kill()
                        pr.wait()
                    raise SlowStokes(f"{tag}: first Stokes solve over {lim} GCR iterations (log {logf})")
            if not watching:
                log.info(f"{tag}: first Stokes solve {kmax} GCR iterations (limit {lim})")

    def _read_out(self, run_dir, base, tag) -> Records:
        files = partition_files(os.path.join(run_dir, base))
        if len(files) != self.n_procs:
            raise ModelFailure(f"{tag}: expected {self.n_procs} output files {base}.*, found {len(files)}")
        rec, mism = merge_partitions(files)
        bad = {k: v for k, v in mism.items() if v > 1e-8}
        if bad:
            log.warning(f"{tag}: shared-node values differ between partitions: " +
                        ", ".join(f"{k} {v:.1e}" for k, v in bad.items()))
        return rec

    def _key(self, x, p, spec):
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(x, "<f8").tobytes())
        h.update(repr((float(p), spec.dt, spec.n_steps, spec.coupled_iters, spec.rock_heat_capacity, self.n_procs)).encode())
        h.update(self.build_sif(spec).encode())
        h.update(self.params_lua(p).encode())
        with open(self.ess_utils, "rb") as f:     # its functions (SMB, sliding, ...) shape the map
            h.update(f.read())
        for k in sorted(self.frozen):
            h.update(k.encode())
            h.update(np.ascontiguousarray(self.frozen[k][1], "<f8").tobytes())
        for k in sorted(self.warm_records):
            h.update(k.encode())
            h.update(np.ascontiguousarray(self.warm_records[k][1], "<f8").tobytes())
        h.update(self._mesh_stamp().encode())
        return h.hexdigest()[:40]

    def _mesh_stamp(self) -> str:
        """size and mtime of the mesh files: a re-meshed case (`ess setup`) never reuses cached runs"""
        if getattr(self, "_mesh_stamp_v", None) is None:
            mdir = os.path.join(self.case_dir, self.mesh_db)
            items = []
            for root, _, files in os.walk(mdir):
                for f in sorted(files):
                    st = os.stat(os.path.join(root, f))
                    items.append(f"{os.path.relpath(os.path.join(root, f), mdir)}:{st.st_size}:{int(st.st_mtime)}")
            self._mesh_stamp_v = ";".join(sorted(items))
        return self._mesh_stamp_v

    def _new_run_dir(self, tag):
        self.nrun += 1
        lab = os.environ.get("ESS_RUN_LABEL")            # jobs: their run directories findable (e.g. fssa_<job>)
        d = os.path.join(self.work, "runs", f"{time.strftime('%Y%m%d-%H%M%S')}_{tag}{'_' + lab if lab else ''}_"
                                            f"{uuid.uuid4().hex[:6]}")
        os.makedirs(d)
        return d

    def run(self, x, p, spec: MapSpec, tag="run", want_diag=False):
        if self.layout is None:
            raise RuntimeError("ElmerModel.run needs a state layout (run `ess extract` first)")
        self.last_remesh = None
        self.last_dtchange = None
        key = self._key(x, p, spec)
        cache = os.path.join(self.work, "cache", key + ".npz")
        if self.use_cache and os.path.exists(cache):
            with np.load(cache) as z:
                xo = z["x"].copy()
                diag = {k[3:]: (z["g::" + k[3:]], z[k]) for k in z.files if k.startswith("v::")} if want_diag else {}
            log.debug(f"{tag}: cache hit {key[:10]}")
            return xo, diag

        run_dir = self._new_run_dir(tag)
        with open(os.path.join(run_dir, "parameters.lua"), "w") as f:
            f.write(self.params_lua(p))
        write_state_file(os.path.join(run_dir, "state_in.bin"), self.state_records(x))
        with open(os.path.join(run_dir, "run.sif"), "w") as f:
            f.write(self.build_sif(spec, runname=tag))
        secs = self._launch(run_dir, tag)
        self.last_remesh = None
        flag = os.path.join(run_dir, "remesh_needed")
        if os.path.exists(flag):                 # RemeshTrigger ended the run early (remesh_auto)
            f_ = open(flag).read().split()
            self.last_remesh = dict(time=float(f_[0]), step=int(f_[1]), gl=(int(f_[2]), int(f_[3])),
                                    transition=(int(f_[4]), int(f_[5])), run_dir=run_dir)
            log.info(f"{tag}: the remesh trigger ended the run after step {f_[1]} (t = {float(f_[0]):g}; grounding "
                     f"line {f_[2]} of {f_[3]} nodes close to coarse mesh, transition {f_[4]} of {f_[5]})")
        self.last_dtchange = None
        flag = os.path.join(run_dir, "dt_change")
        if os.path.exists(flag):                 # StepCheck ended the run to change the time step (ESS_DT_ADAPT)
            f_ = open(flag).read().split()
            self.last_dtchange = dict(time=float(f_[0]), step=int(f_[1]), dt=float(f_[2]), cfl=float(f_[3]),
                                      run_dir=run_dir)
            log.info(f"{tag}: the time step control ended the run after step {f_[1]} (t = {float(f_[0]):g}, CFL "
                     f"{float(f_[3]):.3g}): next dt {float(f_[2]):.3g} yr")
        rec = self._read_out(run_dir, "state_out.bin", tag)
        xo = self.layout.to_vector(rec)
        names = {find_name(rec, n) for n in self.state_vars}
        diag = {k: v for k, v in rec.items() if k not in names}
        log.debug(f"{tag}: Elmer {secs:.0f} s in {run_dir}")
        if self.use_cache and self.last_remesh is None and self.last_dtchange is None:   # an early end: not the map
            d = {"x": xo}
            for k, (g, v) in diag.items():
                d["g::" + k] = g
                d["v::" + k] = v
            np.savez(cache + ".tmp.npz", **d)
            os.replace(cache + ".tmp.npz", cache)
        if not self.keep_runs:
            shutil.rmtree(run_dir, ignore_errors=True)
        return xo, (diag if want_diag else {})

    # ---------------------------------------------------------------- first state
    def extract(self, restart_file: str | None = None, restart_before_ics: bool = False, p=None):
        """Run the template once (from the initial conditions of `ess setup`, or from a restart file)
        and write the state as it is at the start.
        Returns (records, layout, frozen)."""
        p = self.cfg["parameter"]["value"] if p is None else p
        run_dir = self._new_run_dir("extract")
        with open(os.path.join(run_dir, "parameters.lua"), "w") as f:
            f.write(self.params_lua(p))
        names0 = list(dict.fromkeys(self.state_vars + self.frozen_vars))
        sif = self.build_sif(MapSpec(1e-12, 1), state_in="none", state_out0="state0.bin", write0=names0,
                             restart=restart_file, restart_before_ics=restart_before_ics, runname="extract")
        with open(os.path.join(run_dir, "run.sif"), "w") as f:
            f.write(sif)
        self._launch(run_dir, "extract")
        rec = self._read_out(run_dir, "state0.bin", "extract")
        scales = dict(self.cfg["state"].get("scales", {}))
        layout = StateLayout.from_records(rec, self.state_vars, scales)
        frozen = {n: rec[find_name(rec, n)] for n in self.frozen_vars}
        log.info(f"extract: state of {layout.size} values (" +
                 ", ".join(f"{b.name} {len(b.gids)}" for b in layout.blocks) + "); frozen: " +
                 ", ".join(f"{k} {len(v[0])}" for k, v in frozen.items()))
        if not self.keep_runs:
            shutil.rmtree(run_dir, ignore_errors=True)
        return rec, layout, frozen


# -------------------------------------------------------------------- consistency of the frozen masks

def mask_report(layout: StateLayout, x, frozen: Records, diag: Records, T0=273.15, marine=False,
                rho_ratio=None) -> dict:
    """Where would the frozen masks be wrong at this state? (ess.masks.update_masks, nothing changed)
    cold_above_Tm:  cold-bed nodes with T > T0 (would switch to temperate)
    temp_freezing:  temperate nodes with basal refreezing (loads > 0), if loads are available
    marine: to_grounded / to_floating (grounding-line nodes that would switch), x_gl (m)"""
    from .masks import update_masks
    try:
        _, _, rep = update_masks(layout, x, frozen, diag, marine=marine, rho_ratio=rho_ratio, apply=False)
    except KeyError as e:
        log.debug(f"mask report: {e}")
        return {}
    rep["cold_above_Tm"] = rep.pop("to_temperate", 0)
    rep["temp_freezing"] = rep.pop("to_cold", 0)
    return rep
