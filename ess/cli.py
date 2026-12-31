"""
Command line driver. Run inside a batch job (it launches `mpirun ElmerSolver` itself):

    python3 -m ess setup      CONFIG                 mesh (gmsh, ElmerGrid) and initial conditions -> <work>/case
    python3 -m ess init       CONFIG                 first state from those initial conditions -> <work>/state0.npz
    python3 -m ess extract    CONFIG --restart F     first state from an Elmer restart file instead
    python3 -m ess check      CONFIG [--state F]     round trip, repeatability, linearity, residual
    python3 -m ess remask     CONFIG --state F       move the frozen masks (cold/temperate; marine: grounded) to fit a state
    python3 -m ess run        CONFIG [--state F] --chunks N      time integration (masks moved per chunk with [masks] auto)
    python3 -m ess newton     CONFIG [--state F] [--p P]         steady state at fixed parameter
    python3 -m ess transfer   CONFIG --from F [--out G]          carry a state onto this config's mesh
    python3 -m ess continue   CONFIG [--state F] [--name B]      pseudo-arclength branch (resumes)
    python3 -m ess spectrum   CONFIG --state F [--p P]           steady states with temperate beds growing from the terminus
    python3 -m ess stability  CONFIG (--state F | --name B --point K)
    python3 -m ess velocity   CONFIG (--state F [F ...] | --name B [--points K ...])   Stokes velocities
    python3 -m ess toy-demo   [WORKDIR]               whole pipeline on the stand-in model, no Elmer
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import sys

import numpy as np

from .config import (build_model, continuation_options, fd_settings, load_config, map_spec, newton_options,
                     setup_logging, stability_options)
from .continuation import BranchStore, continuation
from .model import FixedPointProblem, IluTooLarge, SlowStokes, rms
from .newton import newton_krylov
from .stability import stability
from .statefile import SavedState, find_name, load_state, save_state

log = logging.getLogger("ess")


# ---------------------------------------------------------------- helpers

def _saved(cfg, path):
    path = path or os.path.join(cfg["_work"], "state0.npz")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found (run `ess extract` first, or give --state)")
    return load_state(path)


def _toy_saved(model, cfg):
    """Initial state for the toy model: cold-branch steady state at the configured parameter (+ noise)."""
    from .toy import ToyColumn
    assert isinstance(model, ToyColumn)
    p = float(cfg["parameter"]["value"])
    x, _ = model.steady_state(model.steady_Tb(p, cfg["model"].get("start_branch", "cold")))
    x = x + 0.01 * np.sin(np.arange(len(x)))
    return SavedState(model.layout, x, p, {}, {}, {})


def _problem(cfg, model, section="map"):
    eps, scheme = fd_settings(cfg)
    return FixedPointProblem(model, map_spec(cfg, section), fd_eps=eps, fd_scheme=scheme,
                             p_scale=float(cfg["parameter"].get("scale", 1.0)))


def _setup(args, need_state=True):
    cfg = load_config(args.config)
    setup_logging(cfg, getattr(args, "verbose", False))
    log.info(f"config {cfg['_config']}; work dir {cfg['_work']}")
    if cfg["model"].get("type", "elmer") == "toy":
        model = build_model(cfg)
        saved = load_state(args.state) if getattr(args, "state", None) else _toy_saved(model, cfg)
        return cfg, model, saved
    saved = _saved(cfg, getattr(args, "state", None)) if need_state else None
    if saved is not None and saved.frozen:          # frozen fields the config no longer lists: Elmer's StateRead
        keep = {n.lower() for n in cfg["state"].get("frozen", [])}  # stops on fields the model does not have
        if os.environ.get("ESS_REMESH_AUTO") == "1":                 # RemeshTrigger exports it
            keep.add("remesh distance")
        if str(os.environ.get("ESS_THERMAL") or cfg.get("elmer", {}).get("thermal", "frozen")) in ("nowater", "elmerstreams"):
            keep.add("water sheet thickness")                        # these runs carry the sheet: the start state's own (run takes it up below)
        drop = [k for k in saved.frozen if k.lower() not in keep]
        if drop:
            log.info(f"state: frozen fields not in [state] frozen, dropped: {', '.join(drop)}")
            saved.frozen = {k: v for k, v in saved.frozen.items() if k.lower() in keep}
    return cfg, build_model(cfg, saved), saved


def _marine(model):
    return bool(getattr(model, "marine", False))


def _mask_cols(cfg, model, saved, x, diag, warn=True):
    if cfg["model"].get("type", "elmer") != "elmer":
        return {}
    from .elmer import mask_report
    rep = mask_report(saved.layout, x, saved.frozen, diag, marine=_marine(model),
                      rho_ratio=getattr(model, "rho_ratio", None))
    if warn and (rep.get("cold_above_Tm") or rep.get("temp_freezing") or rep.get("to_grounded")
                 or rep.get("to_floating")):
        log.warning(f"frozen mask inconsistent here: {rep}")
    return rep


def _masks_auto(cfg, model):
    """[masks] auto (default: on for the marine flowline): after Newton, move the frozen masks to fit
    the converged state and solve again, up to max_rounds times"""
    m = cfg.get("masks", {})
    on = bool(m.get("auto", _marine(model))) and cfg["model"].get("type", "elmer") == "elmer"
    return on, int(m.get("max_rounds", 6))


def _contact_mask(cfg, model, saved, x, p):
    """the grounded mask the CONTACT criterion gives at state x (the transient runs' grounding line: a node stays
    grounded while the bed pushes on it, floats when the sea pressure exceeds the basal normal stress, grounds when
    its base reaches the bed): a short mechanics-only run with the contact grounding line ([masks] gl_steps steps of
    gl_dt yr, default 2 x 1 yr) from x, its GroundedMask. Returns (x_after, mask record, report)."""
    from .masks import _on
    from .model import MapSpec
    m = cfg.get("masks", {})
    spec = MapSpec(dt=float(m.get("gl_dt", 1.0)), n_steps=int(m.get("gl_steps", 2)))
    keep = (model.gl_mode, model.stokes_only)
    model.gl_mode, model.stokes_only = "contact", True
    try:
        xo, diag = model.run(x, p, spec, tag="contact_mask", want_diag=True)
    finally:
        model.gl_mode, model.stokes_only = keep
    kg = find_name(saved.frozen, "GroundedMask")
    g, old = saved.frozen[kg]
    new = np.round(_on(*diag[find_name(diag, "GroundedMask")], g, fill=-1.0))
    cx = diag.get(next((k for k in diag if k.lower() == "coordinate 1"), ""), None)
    rep = {"to_grounded": int(((old < -0.5) & (new > -0.5)).sum()), "to_floating": int(((old > -0.5) & (new < -0.5)).sum())}
    if cx is not None:
        X = _on(*cx, g)
        for nm, v in (("x_gl", old), ("x_gl_new", new)):
            if (v > -0.5).any():
                rep[nm] = float(X[v > -0.5].max())
    return xo, (g, new), rep


def _remask_loop(cfg, model, saved, prob, y, p, solve, label):
    """y converged at p: while the masks do not fit, move them (saved.frozen is the model's frozen dict,
    changed in place) and re-solve with solve(y, p) -> result with .y, .converged. Returns (y, result).
    [masks] gl = "flotation" (default: the hydrostatic test, ess/masks.py) or "contact" (_contact_mask: the transient
    runs' criterion; the flotation test disagrees with it by about a column at a full-Stokes grounding line and
    ratchets the grounding line upstream, 2026-11-18); [masks] ct = false: the cold/temperate mask never moved."""
    from .masks import describe, n_changes, update_masks
    on, rounds = _masks_auto(cfg, model)
    r = None
    if not on:
        return y, r
    mopt = cfg.get("masks", {})
    gl_crit = str(mopt.get("gl", "flotation"))
    move_ct = bool(mopt.get("ct", True))
    if gl_crit not in ("flotation", "contact"):
        raise SystemExit(f"[masks] gl must be flotation or contact, not {gl_crit!r}")
    for k in range(rounds):
        x = prob.unscale(y)
        kct = find_name(saved.frozen, "ColdTempMask")
        ct_before = saved.frozen[kct]
        xn, frozen, rep = update_masks(saved.layout, x, saved.frozen, prob.last_diag, marine=_marine(model),
                                       rho_ratio=getattr(model, "rho_ratio", None),
                                       grounding=(gl_crit == "flotation"))
        if not move_ct:                     # the cold/temperate mask as it was
            frozen[find_name(frozen, "ColdTempMask")] = ct_before
            rep["to_temperate"] = rep["to_cold"] = 0
        if gl_crit == "contact" and _marine(model):
            frozen = dict(frozen)
            saved_ = type("S", (), {"frozen": frozen})()
            xc, gmrec, crep = _contact_mask(cfg, model, saved_, xn, p)
            for k_ in ("x_gl", "x_gl_new", "to_grounded", "to_floating"):
                rep.pop(k_, None)
            rep.update(crep)
            if crep["to_grounded"] or crep["to_floating"]:
                frozen[find_name(frozen, "GroundedMask")] = gmrec
                xn = xc                     # the geometry the contact run ended with (its base on / off the bed)
        if n_changes(rep) == 0:
            log.info(f"{label}: masks consistent" + (f" after {k} remask round(s)" if k else "")
                     + (f" (grounding line by contact: {describe(rep)})" if gl_crit == "contact" else ""))
            return y, r
        log.info(f"{label}: remask round {k + 1} ({'contact' if gl_crit == 'contact' else 'flotation'} grounding line"
                 f"{'' if move_ct else ', cold/temperate mask fixed'}): {describe(rep)}")
        saved.frozen.clear()
        saved.frozen.update(frozen)
        r = solve(prob.scale(xn), p)
        if not r.converged:
            log.warning(f"{label}: Newton did not converge after remask round {k + 1}")
            return r.y, r
        y = r.y
    log.warning(f"{label}: masks still changing after {rounds} rounds ({describe(rep)})")
    return y, r


# ---------------------------------------------------------------- commands

def cmd_setup(args):
    cfg = load_config(args.config)
    setup_logging(cfg, args.verbose)
    from .case import setup_case
    setup_case(cfg, mesh=not args.ics_only)


def cmd_extract(args):
    cfg = load_config(args.config)
    setup_logging(cfg, args.verbose)
    from .elmer import ElmerModel
    model = ElmerModel(cfg)
    ex = cfg.get("extract", {})
    restart = getattr(args, "restart", None) or (ex.get("restart_file") if args.cmd == "extract" else None)
    if args.cmd == "extract" and not restart:
        raise SystemExit("give the restart file ([extract] restart_file or --restart)")
    rec, layout, frozen = model.extract(restart, bool(ex.get("restart_before_ics", False)))
    model.layout = layout
    x = layout.to_vector(rec)
    if _marine(model):
        # grounded mask at the nodes from the base and the bed (the table interpolation smears the step)
        from .masks import _on
        kg = find_name(frozen, "GroundedMask")
        g_gm = frozen[kg][0]
        zb = _on(*rec[find_name(rec, "Zb")], g_gm)
        bed = _on(*frozen[find_name(frozen, "bedrock")], g_gm)
        gm = np.where(zb - bed < 0.5, 1.0, -1.0)
        frozen[kg] = (g_gm, gm)
        log.info(f"extract: grounded mask from Zb - bed: {int((gm > 0).sum())} grounded, "
                 f"{int((gm < 0).sum())} floating base nodes")
    coords = {k: v for k, v in rec.items() if k.startswith("coordinate")}
    out = args.out or os.path.join(cfg["_work"], "state0.npz")
    p = float(cfg["parameter"]["value"])
    save_state(out, layout, x, p, frozen, coords, source=restart or "initial conditions")
    log.info(f"wrote {out}")
    rep = _mask_cols(cfg, model, load_state(out), x, {})
    if rep:
        log.info(f"masks: {rep}")


def cmd_remask(args):
    """Move the frozen masks to fit a converged state (ess.masks.update_masks): the cold/temperate bed mask
    (cold -> temperate above T0, temperate -> cold where the bed refreezes) and, marine, the grounded mask
    (floating -> grounded where the base reaches the bed, grounded -> floating below flotation)."""
    cfg, model, s = _setup(args)
    from .masks import describe, update_masks
    frozen = dict(s.frozen)
    if args.all_cold:
        k = find_name(frozen, "ColdTempMask")
        g, ct = frozen[k]
        frozen[k] = (g, np.full_like(ct, -1.0))
        log.info(f"remask: all {len(ct)} bed nodes set cold (flux condition), {int((ct > 0).sum())} were temperate")
    if not any(k.lower() == "temperature loads" for k in s.diag):
        log.warning("remask: no Temperature Loads in this state, only cold -> temperate switches")
    x, frozen, rep = update_masks(s.layout, s.x, frozen, s.diag, marine=_marine(model),
                                  rho_ratio=getattr(model, "rho_ratio", None))
    out = args.out or os.path.splitext(args.state or os.path.join(cfg["_work"], "state0.npz"))[0] + "_remask.npz"
    save_state(out, s.layout, x, s.p, frozen, s.diag, **s.meta)
    log.info(f"remask: {describe(rep)}; wrote {out}")


def cmd_check(args):
    cfg, model, saved = _setup(args)
    prob = _problem(cfg, model)
    p = saved.p if args.p is None else args.p
    y = prob.scale(saved.x)
    T = prob.spec.horizon
    is_elmer = cfg["model"].get("type", "elmer") == "elmer"
    if is_elmer and not args.skip_roundtrip:
        from .model import MapSpec
        from .statefile import merge_partitions, partition_files, write_state_file
        import shutil
        run_dir = model._new_run_dir("roundtrip")
        with open(os.path.join(run_dir, "parameters.lua"), "w") as f:
            f.write(model.params_lua(p))
        write_state_file(os.path.join(run_dir, "state_in.bin"), model.state_records(saved.x))
        with open(os.path.join(run_dir, "run.sif"), "w") as f:
            f.write(model.build_sif(MapSpec(prob.spec.dt, 1), state_out0="state0.bin",
                                    write0=model.state_vars + model.frozen_vars, runname="roundtrip"))
        model._launch(run_dir, "roundtrip")
        rec, _ = merge_partitions(partition_files(os.path.join(run_dir, "state0.bin")))
        x0 = saved.layout.to_vector(rec)
        d = np.max(np.abs(x0 - saved.x))
        log.info(f"check roundtrip: max |x_read - x| = {d:.3e}  ({'OK, exact' if d == 0 else 'NOT EXACT'})")
        if not model.keep_runs:
            shutil.rmtree(run_dir, ignore_errors=True)
    cache0 = getattr(model, "use_cache", None)
    if cache0 is not None:
        model.use_cache = False
    p1 = prob.phi(y, p, tag="check_a", want_diag=True)
    p2 = prob.phi(y, p, tag="check_b")
    if cache0 is not None:
        model.use_cache = cache0
    rep = rms(p1 - p2)
    log.info(f"check repeat: rms(Phi_a - Phi_b) = {rep:.3e} (scaled units; FD perturbation {prob.fd_eps:.1e})")
    F = p1 - y
    log.info(f"check residual: rms(Phi(x) - x) = {rms(F):.3e} over T = {T:g}, rate {rms(F) / T:.3e} per unit time")
    for name, sl in saved.layout.slices().items():
        log.info(f"    block {name}: rms {rms(F[sl]):.3e}, max {np.max(np.abs(F[sl])):.3e} (scaled)")
    rng = np.random.default_rng(1)
    if args.vector == "residual":
        v = F.copy()       # the direction Newton/GMRES work in: a kink there shows up here, not in a random v
    elif args.vector == "bed":
        # temperature perturbation at the basal nodes only (where sliding and friction heating switch)
        v = np.zeros(prob.n)
        sl = next(s_ for n_, s_ in saved.layout.slices().items() if n_.lower() == "temperature")
        gT = next(b_.gids for b_ in saved.layout.blocks if b_.name.lower() == "temperature")
        ct = saved.frozen[next(k for k in saved.frozen if k.lower() == "coldtempmask")][0]
        idx = np.searchsorted(gT, ct)
        ok = idx < len(gT)
        idx = idx[ok][gT[idx[ok]] == ct[ok]]
        v[sl][idx] = rng.standard_normal(len(idx))
        log.info(f"check: perturbing the basal temperature at {len(idx)} bed nodes")
    else:
        v = rng.standard_normal(prob.n)
    prev = None
    log.info(f"check linearity ({args.vector} direction): J v for decreasing perturbation size "
             f"(look for a plateau)")
    for e in args.eps:
        prob.fd_eps = e
        jv = prob.dF(y, p, F, v, tag="check_jv")
        msg = f"    eps {e:.0e}: rms(Jv) {rms(jv):.6e}"
        if prev is not None:
            msg += f"   rel. change {rms(jv - prev) / max(rms(jv), 1e-300):.2e}"
        log.info(msg)
        prev = jv
    mc = _mask_cols(cfg, model, saved, saved.x, prob.last_diag)
    if mc:
        log.info(f"masks: {mc}")


def _remesh_opt(args):
    return dict(fine=args.fine, coarse=args.coarse, gl_band=args.gl_band_km * 1e3, margin_shear=args.margin_shear,
                fast_speed=args.fast_speed, low_strain=args.low_strain, grade=args.grade,
                max_triangles=args.max_triangles, h_max=args.h_max, h_max_bg=getattr(args, "h_max_bg", None), ct_band=args.ct_band_km * 1e3, mode=args.mode,
                jitter=args.jitter, far=args.far_km * 1e3, far_h=args.far_h, shelf_h=getattr(args, "shelf_h", None), fine_ct=args.fine_margin,
                prev=getattr(args, "prev", None), look=args.look, band_max=args.band_max_km * 1e3,
                band_min_ct=args.band_min_ct_km * 1e3, band_min_gl=args.band_min_gl_km * 1e3,
                ct_zoom=getattr(args, "ct_zoom", None), ct_zoom_grade=getattr(args, "ct_zoom_grade", 0.2),
                warm_band=getattr(args, "warm_band", None))


def _prev_for(args, cfg, mesh, keep_given=False):
    """--directional: the state the mesh `mesh` was made from (<work>/<mesh>_start.npz: the curves at that remesh);
    keep_given: an explicit --prev (ess remesh) wins"""
    if not getattr(args, "directional", False) or (keep_given and getattr(args, "prev", None)):
        return
    args.prev = None
    p = os.path.join(cfg["_work"], f"{mesh}_start.npz")
    if os.path.exists(p):
        args.prev = p
    else:
        log.info(f"remesh: --directional: no {p} (the first mesh): symmetric bands this time")


def _add_remesh_args(s):
    s.add_argument("--fine", type=float, default=250.0, help="element size at the grounding line (m)")
    s.add_argument("--ct-zoom", type=float, nargs=4, default=None, metavar=("XMIN_KM", "XMAX_KM", "H_M", "BAND_KM"),
                   help="curves (budget): the cold/temperate transition between XMIN and XMAX (km) also at H (m) within "
                        "+- BAND (km), graded at --ct-zoom-grade away from it; the rest as without it")
    s.add_argument("--ct-zoom-grade", type=float, default=0.2, help="--ct-zoom's growth rate away from its band (m/m)")
    s.add_argument("--warm-band", type=float, nargs=2, default=None, metavar=("DT_K", "H_M"),
                   help="curves: the grounded COLD bed within DT_K kelvin of melting (T_b > 273.15 - DT_K: the "
                        "subtemperate sliding zone, e.g. a stream head that is not quite temperate) at most H_M metres, "
                        "graded away at --grade")
    s.add_argument("--coarse", type=float, default=2000.0, help="at least this on a frozen bed (m)")
    s.add_argument("--gl-band-km", type=float, default=25.0, help="fine within this of the grounding line (km)")
    s.add_argument("--fine-margin", type=float, default=250.0,
                   help="curves: element size at the cold/temperate transition, the stream margins (m)")
    s.add_argument("--directional", action="store_true",
                   help="curves: bands by how each piece of the grounding line / transition moved since the mesh was "
                        "made (from <work>/<mesh>_start.npz, or --prev): wide ahead of moving pieces, narrow behind and "
                        "along still ones")
    s.add_argument("--prev", help="--directional: the earlier state on the same mesh to measure the motion from")
    s.add_argument("--look", type=float, default=2.5, help="--directional: band ahead = band min + LOOK x the distance moved")
    s.add_argument("--band-max-km", type=float, default=50.0, help="--directional: the widest band ahead (km); pieces "
                   "farther than this from the old curve count as new (the default band)")
    s.add_argument("--band-min-ct-km", type=float, default=2.0, help="--directional: the transition's band behind and "
                   "along still pieces (km)")
    s.add_argument("--band-min-gl-km", type=float, default=5.0, help="--directional: the grounding line's band behind "
                   "and along still pieces (km)")
    s.add_argument("--far-km", type=float, default=200.0,
                   help="curves: grounded ice farther than this from both curves (km) at least --far-h")
    s.add_argument("--far-h", type=float, default=5000.0, help="curves: the element size far from both curves (m)")
    s.add_argument("--ct-band-km", type=float, default=10.0, help="curves: fine within this of the cold/temperate "
                   "transition (km)")
    s.add_argument("--max-triangles", type=float, help="curves: the footprint's triangle budget (the background "
                   "scaled to it; without it res_points as they are)")
    s.add_argument("--h-max", type=float, default=5000.0, help="curves: the largest element size (m)")
    s.add_argument("--h-max-bg", type=float, help="curves: the largest size of the background and of the grounded bed "
                   "near the curves (m; default --h-max): with --h-max 5000 --h-max-bg 1000 only the far upstream "
                   "(--far-h) and the shelf (--shelf-h) coarsen to 5 km")
    s.add_argument("--shelf-h", type=float, help="curves: floating ice outside the grounding-line band at least this "
                   "size (m; the grading from the band still applies); default: the background res_points like any ice")
    s.add_argument("--grade", type=float, default=0.15, help="size growth per metre (h_i <= h_j + grade d)")
    s.add_argument("--jitter", type=float, default=0.15, help="a random factor exp(+-jitter) on the size (per old "
                   "node, then graded): no regular patches of triangles")
    s.add_argument("--mode", default="curves", choices=["curves", "thresholds"],
                   help="curves (default): --fine within --gl-band-km of the grounding line and --ct-band-km of the "
                        "cold/temperate transition, growing by --grade away from them, the background res_points "
                        "scaled to --max-triangles; thresholds: the strain-rate rules (--margin-shear, --fast-speed, "
                        "--low-strain)")
    s.add_argument("--margin-shear", type=float, default=0.01, help="thresholds: fine where |lateral shear| > this")
    s.add_argument("--fast-speed", type=float, default=50.0, help="thresholds: plug flow above this speed (m/yr)")
    s.add_argument("--low-strain", type=float, default=0.002, help="thresholds: plug flow below this strain rate")


def _next_mesh_name(case, prefix):
    k = 1
    while os.path.exists(os.path.join(case, f"{prefix}{k:03d}")):
        k += 1
    return f"{prefix}{k:03d}"


def _mesh_pngs(cfg, name, state, prev_mesh=None, prev_state=None):
    """<work>/meshes/<name>_full.png and _gl.png (plots/mesh_map.py): never stops the run"""
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plots"))
        from mesh_map import make_pngs
        case = cfg["paths"]["case_dir"]
        ps = make_pngs(os.path.join(case, name), state, os.path.join(cfg["_work"], "meshes"), name,
                       os.path.join(case, prev_mesh) if prev_mesh else None, prev_state)
        log.info("remesh: pictures " + " ".join(ps))
    except Exception as e:                       # matplotlib missing etc.
        log.warning(f"remesh: no mesh pictures ({e})")


def model_dt(cfg, args):
    """this run's time step (yr): --dt, else the config's"""
    return args.dt if args.dt is not None else float(cfg.get("map", {}).get("dt", 1.0))


def _dt_change(args, model, out, t_abs, dc):
    """the run ended by the time step control (StepCheck, ESS_DT_ADAPT): carry on from its final state (out) with the
    new time step, to the same end time"""
    import copy
    import math
    dtn = float(dc["dt"])
    left = int(math.ceil((args.t_end_abs - t_abs) / dtn - 1e-9))
    start = os.path.splitext(out)[0] + "_dtstart.npz"
    shutil.copy(out, start)
    log.info(f"run: time step {args.dt} -> {dtn:.4g} yr at t = {t_abs:g} (CFL {dc['cfl']:.3g}); {left} steps to "
             f"t = {args.t_end_abs:g}")
    if left <= 0:
        return
    a2 = copy.copy(args)
    a2.state, a2.warm_start, a2.steps, a2.dt = start, start, left, dtn
    a2.time_offset = t_abs
    return _Next(a2)


def _auto_remesh(args, cfg, model, out, t_abs, rm, dc=None):
    """the run ended by RemeshTrigger: remesh from its final state (out), then carry on (cmd_run again) on the new
    mesh with the steps left"""
    import copy
    from .remesh import remesh
    import math
    dtn = float(dc["dt"]) if dc else float(model_dt(cfg, args))   # a step change at the same step: taken along
    left = int(math.ceil((args.t_end_abs - t_abs) / dtn - 1e-9))
    nrem = getattr(args, "remesh_count", 0)
    if nrem > 0 and rm["step"] <= 1:
        raise SystemExit(f"remesh: the trigger fired again at the first step on the new mesh {model.mesh_db}: the "
                         f"new mesh does not resolve the curves (larger --gl-band-km / --ct-band-km or smaller "
                         f"safety distances)")
    src = load_state(out)
    name = _next_mesh_name(cfg["paths"]["case_dir"], args.remesh_prefix)
    log.info(f"run: remesh {nrem + 1} at t = {t_abs:g} ({rm['step']} steps into this run, {left} left): "
             f"{model.mesh_db} -> {name}")
    _prev_for(args, cfg, model.mesh_db)
    layout, x, frozen, diag, rep = remesh(cfg, src, name, model.mesh_db, model.n_procs, _remesh_opt(args))
    start = os.path.join(cfg["_work"], f"{name}_start.npz")
    save_state(start, layout, x, src.p, frozen, diag, mesh_db=name, source=out, time=t_abs, remesh="; ".join(rep))
    keep = os.path.splitext(out)[0] + f"_before_{name}.npz"
    shutil.copy(out, keep)
    _mesh_pngs(cfg, name, start, model.mesh_db, keep)
    if left <= 0:
        log.info(f"run: no steps left; the state on {name} in {start}")
        return
    os.environ["ESS_MESH_DB"] = name
    a2 = copy.copy(args)
    a2.state, a2.warm_start, a2.steps, a2.dt = start, start, left, dtn
    a2.time_offset = t_abs
    a2.remesh_count = nrem + 1
    a2.slow_remeshes = 0
    log.info(f"run: continuing on {name} from {start} (MESH_DB={name}), {left} steps")
    del src, layout, x, frozen, diag                 # the old and new states (GB each): not kept for the next run
    return _Next(a2)


def sea_level_schedule(spec):
    """'SL@T,SL@T,..' (m @ years, piecewise linear, constant outside): [(t, sl), ..] sorted by t"""
    pts = sorted((float(b), float(a)) for a, _, b in (k.strip().partition("@") for k in spec.split(",") if k.strip()))
    if not pts:
        raise SystemExit(f"--sea-level {spec!r}: give SL@T,SL@T,..")
    return pts


class _Next:
    """what a run hands on when it ends early (a remesh, a time step change): the arguments of the next run"""
    __slots__ = ("args",)

    def __init__(self, args):
        self.args = args


def cmd_run(args):
    """one run, then the runs it hands on to (remeshes, time step changes) one after another IN A LOOP: each run's
    states (several GB each on a 1M-element strip) are freed before the next starts. (It called itself before: every
    finished run's states stayed in memory, and job 32780's driver was killed, out of memory, at its sixth mesh.)"""
    import gc
    r = _cmd_run_once(args)
    while isinstance(r, _Next):
        gc.collect()
        r = _cmd_run_once(r.args)
    return r


def _cmd_run_once(args):
    if getattr(args, "sea_level", None):
        os.environ["ESS_SEA_LEVEL_PARAM"] = "1"
    if getattr(args, "remesh_auto", False):
        if args.chunks != 1:
            raise SystemExit("--remesh-auto: one long run (--chunks 1, many --steps); the trigger ends it early")
        os.environ["ESS_REMESH_AUTO"] = "1"
    t_off = float(getattr(args, "time_offset", 0.0) or 0.0)
    if getattr(args, "remesh_prefix", None) is None:   # each run's meshes numbered from 1 under its own label
        # short: Elmer reads at most 127 characters of the mesh path (<case dir>/<name>), so the job number only
        # ("job31802" -> 31802m001; job31802_m001 made it 129 in work/coarse_sector_inv38_cut_ext)
        m_ = re.search(r"\d+", os.environ.get("ESS_RUN_LABEL") or "")
        args.remesh_prefix = (m_.group(0) if m_ else "run") + "m"
    cfg, model, saved = _setup(args)
    if getattr(args, "p", None) is not None and args.p != saved.p:
        # --p (jobs TSURF): a step change of the parameter (Tsurf) from this run on. Carried into every state this run
        # writes (also the remesh-first start state and the checkpoints), so a restart from any of them keeps it
        log.info(f"run: {cfg['parameter']['name']} = {args.p:g} (the start state has {saved.p:g})")
        saved.p = float(args.p)
    first = getattr(args, "remesh_first", False)
    if first:
        args.remesh_first = False                 # once: the run on the new mesh must not remesh again at its start
    if getattr(args, "remesh_auto", False) and (first or not any(k.lower() == "remesh distance" for k in saved.frozen)):
        # a state not remeshed yet (the original mesh: no fine band anywhere): remesh it before the first step,
        # rather than run on the coarse mesh until the trigger may fire (REMESH_MIN_STEPS)
        import copy
        from .remesh import remesh
        name = _next_mesh_name(cfg["paths"]["case_dir"], args.remesh_prefix)
        log.info(f"run: the start state is on a mesh not fitted to it ({model.mesh_db}): remesh to {name} first")
        _prev_for(args, cfg, model.mesh_db)
        layout, x_, frozen_, diag_, rep = remesh(cfg, saved, name, model.mesh_db, model.n_procs, _remesh_opt(args))
        start = os.path.join(cfg["_work"], f"{name}_start.npz")
        save_state(start, layout, x_, saved.p, frozen_, diag_, mesh_db=name, source=args.state, time=t_off,
                   remesh="; ".join(rep))
        _mesh_pngs(cfg, name, start, model.mesh_db, args.state)
        os.environ["ESS_MESH_DB"] = name
        a2 = copy.copy(args)
        a2.state = start
        if getattr(args, "warm_start", None):
            a2.warm_start = start
        a2.time_offset = t_off
        a2.remesh_count = getattr(args, "remesh_count", 0)
        log.info(f"run: starting on {name} from {start} (MESH_DB={name})")
        del layout, x_, frozen_, diag_, saved
        return _Next(a2)
    # ESS_STOKES_ITER_REMESH=N (with --remesh-auto): stop the run when its first Stokes solve passes N GCR iterations and
    # remesh the start state (ElmerModel._launch); at most ESS_STOKES_ITER_REMESH_MAX (default 2) such remeshes in a row,
    # then the run carries on on the last mesh without the check
    lim = int(os.environ.get("ESS_STOKES_ITER_REMESH") or 0) if getattr(args, "remesh_auto", False) else 0
    nslow = getattr(args, "slow_remeshes", 0)
    if lim > 0 and nslow >= int(os.environ.get("ESS_STOKES_ITER_REMESH_MAX") or 2):
        log.warning(f"run: {nslow} remeshes in a row for a slow first Stokes solve: carrying on on {model.mesh_db} "
                    f"without the check")
        lim = 0
    model.stokes_iter_limit = lim
    if lim > 0:
        log.info(f"run: remesh the start state if the first Stokes solve passes {lim} GCR iterations")
    if getattr(args, "until", None) is not None:   # run to a model time, not a number of steps
        import math
        dt_ = model_dt(cfg, args)
        args.t_end_abs = float(args.until)
        args.steps = max(1, int(math.ceil((args.t_end_abs - t_off) / dt_ - 1e-9)))
        log.info(f"run: until t = {args.t_end_abs:g} yr: {args.steps} steps of {dt_:g} yr from t = {t_off:g}")
    if args.dt is not None:
        cfg.setdefault("map", {})["dt"] = args.dt
    if args.steps is not None:
        cfg.setdefault("map", {})["n_steps"] = args.steps
    cfg.setdefault("map", {})["rock_heat_capacity"] = args.rock_cap
    contact = _marine(model) and args.gl == "contact"
    if contact:
        model.gl_mode = "contact"          # ElmerStreams: the grounding line moves every step
    elif _marine(model):
        model.gl_mode = "frozen"           # --gl frozen also when the config says contact
    prob = _problem(cfg, model)
    if getattr(args, "t_end_abs", None) is None:   # the model time the whole run ends at (across restarts)
        args.t_end_abs = t_off + args.chunks * prob.spec.horizon
    if t_off and prob.spec.dt:              # a continuation (after a remesh): outputs on the whole run's step count
        model.step_offset = int(round(t_off / prob.spec.dt))
    model.time_offset = t_off               # parameters.lua ess_t_start (plots/job_frames.py), also without schedules
    log.info(f"run: dt = {prob.spec.dt:g}, {prob.spec.n_steps} steps per chunk, "
             f"rock heat capacity x {prob.spec.rock_heat_capacity:g}"
             + (", grounding line by contact every step (--gl contact)" if contact else ""))
    p = saved.p if args.p is None else args.p
    if args.cartesian_bed:
        model.cartesian_bed = True
        log.info("run: --cartesian-bed: the bed condition in x/y/z components (no normal-tangential velocities)")
    if args.stokes_block_file:
        model.stokes_block_file = args.stokes_block_file
    if args.stokes_preconditioner:
        model.stokes_precond = args.stokes_preconditioner
        log.info(f"run: Stokes preconditioner {args.stokes_preconditioner}")
    if args.stokes_element:
        model.stokes_element = args.stokes_element
        log.info(f"run: Stokes element {args.stokes_element}")
    if args.shelf_cut is not None:
        model.shelf_cut_x = args.shelf_cut * 1e3
        model.shelf_cut_target = not args.shelf_cut_no_target
        log.info(f"run: EXPERIMENTAL passive shelf beyond x = {args.shelf_cut:g} km"
                 + ("" if model.shelf_cut_target else " (no Passive Target boundary: the cut face stress free)"))
    if args.output_level is not None:
        model.output_level = args.output_level
    if args.stokes_solver:
        model.stokes_solver = args.stokes_solver
        log.info(f"run: Stokes module {args.stokes_solver}")
    if args.rotate_guess:
        model.stokes_rotate_guess = True
        log.info("run: the Stokes initial guess rotated to the normal-tangential frame before each solve")
    if getattr(args, "save_loads", False):         # both frictional heatings comparable: the loads form exported whatever friction_heat is
        args.add_diag = list(args.add_diag or []) + ["Friction Loads", "Flow Solution Loads 1", "Flow Solution Loads 2",
                                                     "Flow Solution Loads 3", "Strain Heating Boundary Weights",
                                                     "Temperature Boundary Weights"]
        log.info("run: --save-loads: Friction Loads, Flow Solution Loads 1-3 and the boundary weights written to the states")
    for nm in args.add_diag or []:
        if nm not in model.diagnostics:
            model.diagnostics.append(nm)
    if args.warm_start:
        ws = load_state(args.warm_start)
        allws = {**ws.diag, **ws.frozen}
        got = []
        for nm in ("Velocity 1", "Velocity 2", "Velocity 3", "Pressure"):
            try:
                k = find_name(allws, nm)
            except KeyError:
                continue
            model.warm_records[nm] = allws[k]
            got.append(nm)
        if not got:
            # e.g. a thin start (jobs/thin_start.py) from a state without velocities: its flow is zero anyway, so the
            # zero initial guess is the same warm start
            log.warning(f"run: --warm-start {args.warm_start}: no Velocity / Pressure in its diagnostics; "
                        "starting Stokes from zero")
        log.info(f"run: warm start from {args.warm_start}: {', '.join(got)}"
                 + ("" if "Pressure" in got else " (no Pressure: write it with --add-diag Pressure)"))
    if args.linear_stokes:
        model.linear_stokes = args.linear_stokes
        log.info(f"run: Stokes linear solver {args.linear_stokes}"
                 + (f" ({model.stokes_block_file})" if args.linear_stokes == "block" else ""))
    if args.friction_heat:
        model.friction_heat = args.friction_heat
        log.info(f"run: friction heating {args.friction_heat}")
    if args.periodic_gl:
        model.periodic_gl = args.periodic_gl
        log.info(f"run: periodic grounding line treatment: {args.periodic_gl}")
    for kv in args.lua or []:               # Lua parameter overrides for this run (e.g. forcing phases)
        k, _, v = kv.partition("=")
        if not k or not v:
            raise SystemExit(f"run: --lua expects NAME=VALUE, not {kv!r}")
        model.lua_overrides[k.strip()] = v.strip()
        log.info(f"run: Lua override {k.strip()} = {v.strip()}")
    if args.stokes_only and args.heat_only:
        raise SystemExit("run: --stokes-only and --heat-only exclude each other")
    if getattr(args, "hydro_diag", False):          # the bed pressure, temperature loads and boundary weights: for ess hydro-check
        _patch_diagnostics(model)
        log.info("run: hydrology diagnostics (Pressure, Temperature Loads, Boundary Weights) written to the state")
    if args.heat_only:
        model.heat_only = True
        log.info("run: --heat-only: no free surface (the geometry stays as in the start state); Stokes and heat run")
    if args.stokes_only:
        model.stokes_only = True
        log.info("run: --stokes-only: Stokes and the free surface only (no heat solve, no strain heating); "
                 "the temperature stays as in the start state")
    if args.bed:                            # the whole bed temperate or cold (marine: the shelf base is at T0
        kn = find_name(saved.frozen, "ColdTempMask")      # whatever the mask says: tempbc in ess_utils.lua)
        g_ = saved.frozen[kn][0]
        saved.frozen[kn] = (g_, np.full(len(g_), 1.0 if args.bed == "temperate" else -1.0))
        log.info(f"run: the whole bed {args.bed} (ColdTempMask {'+1' if args.bed == 'temperate' else '-1'} on "
                 f"{len(g_)} nodes); the cold/temperate mask is not moved")
        tb = next(b for b in saved.layout.blocks if b.name.lower() == "temperature")
        j = np.searchsorted(tb.gids, g_)
        ok = (j < len(tb.gids)) & (tb.gids[np.clip(j, 0, len(tb.gids) - 1)] == g_)
        xs = saved.x.copy()
        Tbed = saved.layout.split(xs)[tb.name]               # a view into xs
        if args.bed == "temperate":         # sliding reads the bed temperature: T0 now, not after the first heat solve
            Tbed[j[ok]] = 273.15
            saved.x = xs
            log.info(f"run: bed temperature set to T0 on {int(ok.sum())} bed nodes")
        else:                               # cold: the sliding factor is capped (temperature-independent) only well below T0
            from .masks import _on
            gm = _on(*saved.frozen[find_name(saved.frozen, "GroundedMask")], g_, fill=1.0)
            P_ = {}
            try:
                from .case import eval_lua_parameters
                P_ = eval_lua_parameters(model.params_file)
            except Exception:
                pass
            dTs = float(P_.get("dT", 0.15))
            cap = float(cfg.get("lua", {}).get("ess_slide_maxfactor", 0) or 0)
            Tw = 273.15 - (dTs * np.log(cap) if cap > 0 else 0.0)
            warm = ok & (gm > -0.5) & (Tbed[np.clip(j, 0, len(Tbed) - 1)] > Tw)
            if warm.any() and model.sliding != "temperate":
                log.warning(f"run: {int(warm.sum())} grounded bed nodes are warmer than {Tw:.2f} K, where the sliding "
                            f"factor still depends on temperature" + (" (--stokes-only keeps their temperature fixed)"
                                                                       if args.stokes_only else ""))
    if getattr(model, "thermal", "frozen") in ("nowater", "elmerstreams") and not args.stokes_only:
        # the no-water sheet: Elmer reads it from the state (ColdTempMaskSolver uses last step's value); from the
        # state's own sheet if it has one, otherwise from the mask (temperate: 1, cold: 0: the mask stays as it is)
        from .masks import _on
        kc = find_name(saved.frozen, "ColdTempMask")
        g_ct, ct0 = saved.frozen[kc]
        hw0, src = None, "the cold/temperate mask (temperate 1, cold 0)"
        for recs in (saved.frozen, getattr(saved, "diag", None) or {}):
            try:
                kh = find_name(recs, "Water Sheet Thickness")
            except KeyError:
                continue
            hw0 = _on(*recs[kh], g_ct, fill=np.nan)
            if np.isnan(hw0).any():
                hw0 = None
                continue
            src = "the state's own sheet"
            break
        es = model.thermal == "elmerstreams"
        if hw0 is None and es:
            # the water sheet (SheetSolverhw): no sheet in the state: Elmer's initial condition (InitialSheet, Lua)
            log.info("run: thermal = elmerstreams: no water sheet in the state: the sheet from its initial condition "
                     f"(InitialSheet); sheet solver {os.path.basename(model.thermal_libs['sheet'])}; mask temperate "
                     f"{int((np.asarray(ct0) > 0).sum())} / cold {int((np.asarray(ct0) <= 0).sum())} bed nodes")
        else:
            if hw0 is None:
                hw0 = np.where(np.asarray(ct0) > 0, 1.0, 0.0)
            for k in [k for k in saved.frozen if k.lower() == "water sheet thickness"]:
                del saved.frozen[k]
            saved.frozen["Water Sheet Thickness"] = (g_ct, hw0)
            model.frozen = saved.frozen
            log.info(f"run: thermal = {model.thermal}: the cold/temperate mask moves every step (ColdTempMaskSolver), "
                     + ("the water sheet SheetSolverhw (" + os.path.basename(model.thermal_libs['sheet']) + ")"
                        if es else "sheet = sign(melt)")
                     + f"; start sheet from {src}; mask temperate {int((np.asarray(ct0) > 0).sum())} / cold "
                     f"{int((np.asarray(ct0) <= 0).sum())} bed nodes")
    y = prob.scale(saved.x)
    on, _ = _masks_auto(cfg, model)
    remask = on if args.remask is None else args.remask
    if remask and getattr(model, "thermal", "frozen") in ("nowater", "elmerstreams") and not args.stokes_only:
        log.info(f"run: thermal = {model.thermal}: Elmer moves the cold/temperate mask; no remask between chunks")
        remask = False
    if args.bed and remask:
        log.info("run: --bed: no remask of the cold/temperate mask (the grounding line still moves with --gl contact)")
        remask = False
    if remask:
        log.info("run: the frozen masks are moved after every chunk (cold/temperate"
                 + (", grounding line)" if _marine(model) else ")"))
    from .masks import describe, n_changes, update_masks
    out = args.out or os.path.join(cfg["_work"], f"run_p{p:g}.npz")
    sdir = os.path.join(os.path.splitext(out)[0] + "_chunks", "points")
    if args.save_every:
        os.makedirs(sdir, exist_ok=True)
        log.info(f"run: states every {args.save_every} chunk(s) to {sdir}/state_XXXX.npz "
                 f"(plots/plot_branch_states.py with BRANCH = {os.path.dirname(sdir)})")
    t_end = 0.0
    ramp = None
    if args.ybump_ramp:             # the sliding y bump taken down linearly to 0 over the first N chunks
        a0, _, nr = args.ybump_ramp.partition(":")
        ramp = (float(a0), max(1, int(nr or 1)))
        log.info(f"run: sliding y bump {ramp[0]:g} -> 0 linearly over the first {ramp[1]} chunk(s) "
                 f"({ramp[1] * prob.spec.horizon:g} yr), uniform after")
    if getattr(args, "sea_level", None):
        if not _marine(model) or not model.sea_level_param:
            raise SystemExit("--sea-level: the marine template with sea_level_param")
        if remask:
            log.warning("run: --sea-level with the remask between chunks: its flotation test assumes sea level 0")
        model.sea_level_schedule = sea_level_schedule(args.sea_level)
        model.time_offset = t_off
        pts = model.sea_level_schedule
        sl0 = float(np.interp(t_off, [a_ for a_, _ in pts], [b_ for _, b_ in pts]))
        log.info(f"run: sea level {args.sea_level} (m @ yr since the first run's start, piecewise linear), a "
                 f"function of time in Elmer (every step); {sl0:.2f} m at the start (t = {t_off:g})")
    if getattr(args, "accumulation", None):
        model.accum_schedule = sea_level_schedule(args.accumulation)
        model.time_offset = t_off
        pts = model.accum_schedule
        f0 = float(np.interp(t_off, [a_ for a_, _ in pts], [b_ for _, b_ in pts]))
        log.info(f"run: accumulation x {args.accumulation} (factor @ yr since the first run's start, piecewise "
                 f"linear), a function of time in Elmer; x{f0:g} at the start (t = {t_off:g})")
    for c in range(args.chunks):
        if ramp:
            A0, nr = ramp
            model.slide_ybump = A0 * max(0.0, 1 - c / nr)
            model.slide_ybump_end = A0 * max(0.0, 1 - (c + 1) / nr)
            model.slide_ybump_horizon = prob.spec.horizon
            log.info(f"run: chunk {c + 1}: sliding y bump {model.slide_ybump:.4g} -> {model.slide_ybump_end:.4g}")
        try:
            yn = prob.phi(y, p, tag=f"run{c}", want_diag=True)
        except IluTooLarge as e:
            # the stall's stronger preconditioner could not be built on this mesh: remesh the run's latest checkpoint
            # (else its start state) and go on (ESS_STOKES_ITER_REMESH_MAX, default 2, such remeshes in a row)
            if not getattr(args, "remesh_auto", False) or c > 0 or nslow >= int(os.environ.get("ESS_STOKES_ITER_REMESH_MAX") or 2):
                raise
            import copy
            from .checkpoint import checkpoint_state
            a2 = copy.copy(args)
            ck = None
            if e.run_dir:
                ck = checkpoint_state(e.run_dir, args.state,
                                      os.path.join(cfg["_work"], f"{os.path.basename(model.mesh_db)}_ckpt.npz"),
                                      p=saved.p)
            if ck:
                a2.state, a2.time_offset = ck[0], ck[1]
                if getattr(args, "warm_start", None):
                    a2.warm_start = ck[0]
                log.warning(f"run: {e}: remeshing its checkpoint at t = {ck[1]:g} yr (step {ck[2]} of the run)")
            else:
                log.warning(f"run: {e}: no checkpoint yet: remeshing the run's start state {args.state}")
            a2.remesh_first = True
            a2.slow_remeshes = nslow + 1
            return _Next(a2)
        except SlowStokes as e:
            if c > 0:
                raise
            import copy
            log.warning(f"run: {e}: remeshing the start state {args.state} (on {model.mesh_db})")
            a2 = copy.copy(args)
            a2.remesh_first = True
            a2.slow_remeshes = nslow + 1
            return _Next(a2)
        t = (c + 1) * prob.spec.horizon
        rm = getattr(model, "last_remesh", None)
        dc = getattr(model, "last_dtchange", None)
        if rm:                                   # RemeshTrigger ended the run early
            t = c * prob.spec.horizon + rm["step"] * prob.spec.dt
        elif dc:                                 # the time step control (ESS_DT_ADAPT) ended it
            t = c * prob.spec.horizon + dc["step"] * prob.spec.dt
        dy = rms(yn - y)
        log.info(f"run: chunk {c + 1}/{args.chunks}  t = {t:g}  rms change {dy:.3e}")
        y = yn
        if contact:                         # the grounded mask Elmer ended the chunk with
            from .masks import _on
            k = find_name(saved.frozen, "GroundedMask")
            g = saved.frozen[k][0]
            gm_new = _on(*prob.last_diag[find_name(prob.last_diag, "GroundedMask")], g, fill=-1.0)
            gm_old = saved.frozen[k][1]
            saved.frozen[k] = (g, gm_new)
            xg = _on(*prob.last_diag[find_name(prob.last_diag, "coordinate 1")], g)
            if np.any((gm_new > -0.5) != (gm_old > -0.5)):
                log.info(f"run: contact grounding line {xg[gm_old > -0.5].max() / 1e3:.2f} -> "
                         f"{xg[gm_new > -0.5].max() / 1e3:.2f} km")
        if getattr(model, "thermal", "frozen") in ("elmerstreams", "nowater"):
            # ElmerStreams thermal chain (or the no-water sheet): Elmer moves the cold/temperate mask and the water sheet every step;
            # carry what it ended the chunk with into the next chunk (as the grounded mask above)
            from .masks import _on
            for nm in ("ColdTempMask", "Water Sheet Thickness"):
                try:
                    kf, kd = find_name(saved.frozen, nm), find_name(prob.last_diag, nm)
                except KeyError:
                    log.warning(f"run: thermal = elmerstreams: {nm} not in the frozen fields / diagnostics: not carried")
                    continue
                g, old = saved.frozen[kf]
                new = _on(*prob.last_diag[kd], g, fill=np.nan)
                miss = np.isnan(new)
                if miss.any():                  # nodes Elmer did not write: keep their old values
                    log.warning(f"run: {nm}: {int(miss.sum())} nodes without an Elmer value, old values kept")
                    new[miss] = old[miss]
                saved.frozen[kf] = (g, new)
        # the state after this chunk, with the masks it ran with (before the remask)
        save_state(out, saved.layout, prob.unscale(y), p, dict(saved.frozen), prob.last_diag, time=t + t_off,
                   mesh_db=model.mesh_db)
        if rm:
            return _auto_remesh(args, cfg, model, out, t + t_off, rm, dc)
        if dc:
            return _dt_change(args, model, out, t + t_off, dc)
        if args.save_every and (c + 1) % args.save_every == 0:
            save_state(os.path.join(sdir, f"state_{c + 1 + args.chunk_offset:04d}.npz"), saved.layout, prob.unscale(y), p,
                       dict(saved.frozen), prob.last_diag, time=t + t_off)
        t_end = t
        if args.until_tol and dy < args.until_tol:
            log.info(f"run: rms change {dy:.3e} < {args.until_tol:g} over one chunk ({prob.spec.horizon:g} yr): "
                     f"steady enough, stopping at t = {t:g}")
            break
        if remask:
            xn, frozen, rep = update_masks(saved.layout, prob.unscale(y), saved.frozen, prob.last_diag,
                                           marine=_marine(model), rho_ratio=getattr(model, "rho_ratio", None),
                                           grounding=not contact and not getattr(args, "keep_gl", False),
                                           periodic_width=(model.width if getattr(model, "periodic_sides", False)
                                                           else None))
            if n_changes(rep):
                log.info(f"run: remask after chunk {c + 1}: {describe(rep) if not contact else describe({k_: v_ for k_, v_ in rep.items() if not k_.startswith(('x_gl', 'to_gr', 'to_fl'))})}")
                saved.frozen.clear()
                saved.frozen.update(frozen)
                y = prob.scale(xn)
    nsteps_done = int(round(t_end / prob.spec.dt)) if prob.spec.dt else 0
    save_state(out, saved.layout, prob.unscale(y), p, saved.frozen, prob.last_diag, time=t_end + t_off,
               mesh_db=model.mesh_db,
               elmer_seconds=prob.t_model, elmer_runs=prob.nfev, steps=nsteps_done,
               linear_stokes=str(getattr(model, "linear_stokes", "")))
    log.info(f"wrote {out}; Elmer {prob.t_model:.0f} s for {prob.nfev} runs, {nsteps_done} steps"
             + (f" ({prob.t_model / nsteps_done:.2f} s per step)" if nsteps_done else ""))


def _mechanics_only(cfg, saved):
    """the state reduced to the geometry (Zs, Zb): Temperature moved to the frozen fields (fixed), the config's
    [state] lists changed to match; returns (saved_mech, the temperature record to put back)"""
    from .statefile import Block, StateLayout
    tb = next(b for b in saved.layout.blocks if b.name.lower() == "temperature")
    parts = saved.layout.split(saved.x)
    keep = [b for b in saved.layout.blocks if b.name.lower() != "temperature"]
    lay = StateLayout([Block(b.name, b.gids, b.scale) for b in keep])
    x = np.concatenate([parts[b.name] for b in keep])
    trec = (tb.gids, parts[tb.name].copy())
    frozen = {**saved.frozen, tb.name: trec}
    cfg["state"]["variables"] = [b.name for b in keep]
    cfg["state"]["frozen"] = list(dict.fromkeys(list(cfg["state"].get("frozen", [])) + [tb.name]))
    return SavedState(lay, x, saved.p, frozen, saved.diag, dict(saved.meta)), trec


def cmd_newton(args):
    cfg, model, saved = _setup(args)
    full = None
    if getattr(args, "stokes_only", False):
        # mechanics only (Stokes and the free surfaces, no heat): Newton on the geometry; for a bed whose sliding does
        # not depend on temperature (sliding = temperate, or frozen: no slip), where heat does not feed back
        full = saved
        saved, _ = _mechanics_only(cfg, saved)
        model = build_model(cfg, saved)
        model.stokes_only = True
        log.info(f"newton: mechanics only (Zs, Zb; temperature frozen; sliding {model.sliding})")
    prob = _problem(cfg, model)
    p = saved.p if args.p is None else args.p
    ck = os.path.join(cfg["_work"], "newton_checkpoint.npz")
    r = newton_krylov(prob, prob.scale(saved.x), p, newton_options(cfg), checkpoint=ck)
    if r.converged:
        def solve(y, p):
            return newton_krylov(prob, y, p, newton_options(cfg), checkpoint=ck, label="newton (remasked)")
        _, r2 = _remask_loop(cfg, model, saved, prob, r.y, p, solve, "newton")
        r = r2 or r
    x = prob.unscale(r.y)
    out = args.out or os.path.join(cfg["_work"], f"steady_p{p:g}.npz")
    mc = _mask_cols(cfg, model, saved, x, prob.last_diag)
    if full is not None:          # back to the full state (Temperature as before, the solved geometry)
        parts = saved.layout.split(x)
        pf = full.layout.split(full.x)
        xf = np.concatenate([parts[b.name] if b.name in parts else pf[b.name] for b in full.layout.blocks])
        fz = {k: v for k, v in saved.frozen.items() if k.lower() != "temperature"}
        save_state(out, full.layout, xf, p, fz, prob.last_diag, converged=r.converged, rms_F=r.history[-1],
                   newton_its=r.iterations, mechanics_only=1, sliding=model.sliding)
        log.info(f"newton: {'converged' if r.converged else 'NOT converged'} in {r.iterations} its, "
                 f"{prob.nfev} model runs ({prob.t_model / 3600:.2f} h); wrote {out} (mechanics only)"
                 + (f"; masks {mc}" if mc else ""))
        return 0 if r.converged else 1
    save_state(out, saved.layout, x, p, saved.frozen, prob.last_diag, converged=r.converged,
               rms_F=r.history[-1], newton_its=r.iterations)
    log.info(f"newton: {'converged' if r.converged else 'NOT converged'} in {r.iterations} its, "
             f"{prob.nfev} model runs ({prob.t_model / 3600:.2f} h); wrote {out}" + (f"; masks {mc}" if mc else ""))
    return 0 if r.converged else 1


def _hydro_params(cfg):
    hy = cfg.get("hydrology", {})
    return dict(K0=float(hy.get("K0", 1.0)), alpha=float(hy.get("alpha", 3.0)), h0=float(hy.get("h0", 0.1)),
                c_N=float(hy.get("c_N", 1.0)), h_max=float(hy.get("h_max", 1e3)))


def _patch_diagnostics(model):
    """the bed pressure (phi0) and the melt rate (hydrology on a temperate patch) need these"""
    model.diagnostics = list(dict.fromkeys(model.diagnostics + ["Pressure", "Temperature Loads",
                                                                "Temperature Boundary Weights"]
                                           + (["Strain Heating Boundary Weights"] if model.strain_heat else [])))


def cmd_continue(args):
    cfg, model, saved = _setup(args)
    prob = _problem(cfg, model)
    cc = cfg.get("continuation", {})
    name = args.name or cc.get("name", "main")
    bdir = os.path.join(cfg["_work"], f"branch_{name}")
    # --temperate-k K: a frozen temperate patch of K bed columns from the terminus of the START state (all
    # other bed nodes cold), kept fixed along the branch; every point gets the patch hydrology and the checks
    patch = None
    tk = getattr(args, "temperate_k", None)
    if tk is not None:
        if cfg["model"].get("type", "elmer") != "elmer":
            raise SystemExit("--temperate-k needs the Elmer model")
        if _masks_auto(cfg, model)[0]:
            raise SystemExit("--temperate-k: set [masks] auto = false (the patch must stay frozen)")
        from .case import eval_lua_parameters
        from .spectrum import bed_columns, mask_for
        g_ct, col, ux = bed_columns(saved.layout, saved.frozen, saved.diag, x=saved.x,
                                    edge_thickness=args.edge_thickness)
        if tk > len(ux):
            raise SystemExit(f"--temperate-k {tk}: only {len(ux)} glaciated bed columns")
        saved.frozen[find_name(saved.frozen, "ColdTempMask")] = (g_ct, mask_for(tk, g_ct, col))
        _patch_diagnostics(model)
        PP = eval_lua_parameters(model.params_file)
        patch = dict(g_ct=g_ct, col=col, ux=ux, k=tk, hydro=_hydro_params(cfg),
                     phys=dict(rhoi=PP["rhoi"], Lw=PP["Lw"], rhow=PP["rhow"], gravity=PP["gravity"]))
        log.info(f"continue: temperate patch of {tk} bed column(s) from the terminus at x = {ux[0] / 1e3:.2f} km "
                 + (f"(ice thicker than {args.edge_thickness:g} m)" if args.edge_thickness is not None
                    else "(the frozen GroundedMask)") + f", cold/temperate boundary at {ux[tk - 1] / 1e3:.2f} km"
                 if tk > 0 else "continue: --temperate-k 0: all-cold bed")
    every = int(cc.get("stability_every", 0))
    sopt = stability_options(cfg)
    sspec = map_spec(cfg, "stability_map")

    def on_save(k, y, p, row):
        x = prob.unscale(y)
        cols = _mask_cols(cfg, model, saved, x, prob.last_diag)
        hyd = {}
        if patch is not None:
            from .spectrum import patch_hydrology
            ok, h_b, mm, note, ex, hyd = (patch_hydrology(prob.last_diag, saved.layout, x, patch["g_ct"],
                                                          patch["col"], patch["ux"], patch["k"],
                                                          hydro=patch["hydro"], **patch["phys"])
                                          if patch["k"] > 0 else (True, np.nan, np.nan, "", {}, {}))
            cols.update(ex)
            from .spectrum import basal_temperature
            Tb = basal_temperature(saved.layout, x, patch["g_ct"])
            cold = (patch["col"] >= patch["k"])                 # glaciated columns outside the patch
            cols["cold_above_Tm"] = int((cold & (Tb > 273.15)).sum())
            cols["Tb_cold_max"] = float(np.nanmax(Tb[cold])) if cold.any() else np.nan
            cols.update(temperate_k=patch["k"], hydro_ok=int(ok), h_boundary=h_b, melt_mean=mm,
                        x_boundary_km=float(patch["ux"][patch["k"] - 1] / 1e3) if patch["k"] else np.nan,
                        thermal_ok=int(not cols.get("cold_above_Tm")), note=note)
            log.info(f"continue: point {k} p = {p:.6g}: cold nodes above T0 {cols.get('cold_above_Tm', 0)}, "
                     f"hydrology {'ok' if ok else 'FAILS'}, h at the boundary {h_b:.3g} m" + (f" ({note})" if note else ""))
        extra = {}
        if every and k % every == 0:
            sopt_small = type(sopt)(**{**sopt.__dict__, "m": min(sopt.m, int(cc.get("stability_m", 12)))})
            st = stability(prob, y, p, sspec, sopt_small)
            extra = dict(n_unstable=st.n_unstable, sigma_max=float(np.max(st.sigma.real)),
                         mu_max=float(np.max(np.abs(st.mu))))
            cols.update(extra)
        save_state(os.path.join(bdir, "points", f"state_{k:04d}.npz"), saved.layout, x, p, saved.frozen,
                   {**prob.last_diag, **hyd}, s=row["s"],
                   **{c: v for c, v in cols.items() if np.isscalar(v) and not isinstance(v, str)})
        return cols

    store = BranchStore(bdir, prob, on_save=on_save)
    if len(store):
        log.info(f"continue: resuming {bdir} at point {len(store)}")
    copt = continuation_options(cfg)
    ds_override = getattr(args, "ds", None)
    if ds_override is not None:
        copt.ds = ds_override
        if store.rows:
            store.rows[-1]["ds"] = ds_override
        log.info(f"continue: starting with ds = {ds_override:g}")
    on, _ = _masks_auto(cfg, model)
    refine = None
    if on:
        from dataclasses import replace as _replace
        nopt = _replace(newton_options(cfg), tol=copt.tol)

        def refine(y, p):
            """after each converged point: move the masks and re-converge at the same p"""
            return _remask_loop(cfg, model, saved, prob, y, p,
                                lambda yy, pp: newton_krylov(prob, yy, pp, nopt, label=f"remask p={pp:.6g}"),
                                f"continue p={p:.6g}")
        log.info("continue: [masks] auto: the frozen masks are moved after each point (GL / cold-temperate)")
    continuation(prob, prob.scale(saved.x), saved.p if args.p is None else args.p, store,
                 copt, newton_options(cfg), refine=refine)
    log.info(f"continue: {len(store)} points in {bdir}/branch.csv; {prob.nfev} model runs "
             f"({prob.t_model / 3600:.2f} h)")


def cmd_spectrum(args):
    """Steady states at one parameter value with temperate beds of 0, 1, 2, ... columns from the terminus
    (ess/spectrum.py): inconsistent ones (cold bed above melting; water sheet < 0 at the cold/temperate
    boundary) are discarded. With --p-step: the same at p, p + dp, ... (to --p-end), each starting from the
    previous parameter's all-cold steady state; --stop-after-dry N moves on after N hydrology failures."""
    cfg, model, saved = _setup(args)
    if cfg["model"].get("type", "elmer") != "elmer":
        raise SystemExit("spectrum needs the Elmer model")
    from dataclasses import replace as _replace
    from .case import eval_lua_parameters
    from .spectrum import run_spectrum
    from .statefile import load_state
    prob = _problem(cfg, model)
    p0 = saved.p if args.p is None else args.p
    P = eval_lua_parameters(model.params_file)
    nopt = newton_options(cfg)
    if args.maxit:
        nopt = _replace(nopt, maxit=args.maxit)
    _patch_diagnostics(model)
    if model.marine:
        # marine: temperate patches from the grounding line upstream, swept by length; the CS sheet's law
        from .spectrum import cs_sheet_params, run_spectrum_marine
        out = args.out or os.path.join(cfg["_work"], f"spectrum_p{p0:g}")
        rows = run_spectrum_marine(prob, model, saved, prob.scale(saved.x), p0, nopt, out,
                                   d_step=args.d_step_km * 1e3,
                                   d_max=None if args.d_max_km is None else args.d_max_km * 1e3, tol_T=args.tol_T,
                                   gl_rounds=args.gl_rounds, stop_after_dry=args.stop_after_dry,
                                   hp=cs_sheet_params(cfg), rhoi=P["rhoi"], Lw=P["Lw"], rhow=P["rhow"],
                                   gravity=P["gravity"])
        kept = [r for r in rows if str(r["kept"]) == "1"]
        log.info(f"spectrum (marine): p = {p0:g}: {len(kept)} consistent states of {len(rows)} tried; "
                 f"{out}/spectrum.csv")
        return 0 if kept else 1
    hydro = _hydro_params(cfg)
    log.info(f"spectrum: hydrology K(h) = {hydro['K0']:g} h^{hydro['alpha']:g}, h0 = {hydro['h0']:g} m at the "
             f"margin, potential {hydro['c_N']:g}/h - phi0")
    if args.p_step:
        p_end = args.p_end if args.p_end is not None else float(cfg.get("continuation", {}).get("p_max", p0))
        n = int(np.floor((p_end - p0) / args.p_step + 1e-9)) + 1
        plist = [p0 + i * args.p_step for i in range(max(n, 1))]
        base = args.out or cfg["_work"]
        tag = f"_e{args.edge_thickness:g}" if args.edge_thickness is not None else ""
        outs = [os.path.join(base, f"spectrum_p{p:g}{tag}") for p in plist]
        log.info(f"spectrum sweep: p = {', '.join(f'{p:g}' for p in plist)}")
    else:
        plist = [p0]
        outs = [args.out or os.path.join(cfg["_work"], f"spectrum_p{p0:g}")]
    y0 = prob.scale(saved.x)
    for p, out in zip(plist, outs):
        rows = run_spectrum(prob, saved, y0, p, nopt, out, k_max=args.k_max, k_step=args.k_step,
                            tol_T=args.tol_T, rhoi=P["rhoi"], Lw=P["Lw"], rhow=P["rhow"], gravity=P["gravity"],
                            hydro=hydro, edge_thickness=args.edge_thickness, stop_after_dry=args.stop_after_dry)
        kept = [r for r in rows if str(r["kept"]) == "1"]
        log.info(f"spectrum: p = {p:g}: {len(kept)} consistent states of {len(rows)} tried; {out}/spectrum.csv")
        f0 = os.path.join(out, "k0_state.npz")
        if not os.path.exists(f0):
            log.warning(f"spectrum: no converged all-cold state at p = {p:g}; stopping the sweep")
            break
        s0 = load_state(f0)                      # the next parameter starts from this all-cold steady state
        y0 = prob.scale(s0.x)
        saved.diag = s0.diag


def _spectrum_ps(work):
    """the Tsurf values of every spectrum folder under work (spectrum_p<T>..., also in subfolders)"""
    import glob
    import re
    ps = set()
    for f in glob.glob(os.path.join(work, "**", "spectrum_p*"), recursive=True):
        m = re.match(r"spectrum_p([0-9.]+)", os.path.basename(f))
        if m and os.path.isdir(f):
            ps.add(round(float(m.group(1)), 6))
    return sorted(ps)


def cmd_temperate_sweep(args):
    """The fully temperate bed (T = T0 on the whole bed, beyond the margin too): with a constant viscosity
    and sliding that depends on the basal temperature only, the flow and the geometry no longer depend on
    Tsurf. (1) converge that state at the start Tsurf: transient chunks (until --spinup-tol), then Newton;
    (2) Tsurf sweep: Newton
    at each Tsurf from the nearest finished one (only the temperature should change), the patch hydrology
    on the glaciated bed (from the terminus: ice thicker than --edge-thickness), and the geometry change from the start state as a check of the decoupling.
    Written as a branch (<work>/branch_<name>/branch.csv, points/state_XXXX.npz) for plots/plot_spectrum.py."""
    if not args.state:                      # default: this sweep's own converged start state
        st0 = os.path.join(load_config(args.config)["_work"], f"branch_{args.name}", "temperate_steady.npz")
        if not os.path.exists(st0):
            raise SystemExit(f"temperate-sweep: no {st0} yet: give --state (a state to spin up from)")
        args.state = st0
    cfg, model, saved = _setup(args)
    if cfg["model"].get("type", "elmer") != "elmer":
        raise SystemExit("temperate-sweep needs the Elmer model")
    if _masks_auto(cfg, model)[0]:
        raise SystemExit("temperate-sweep: set [masks] auto = false (the temperate mask is set here)")
    from dataclasses import replace as _replace
    from .case import eval_lua_parameters
    from .spectrum import bed_columns, mask_for, patch_hydrology
    if args.dt is not None:
        cfg.setdefault("map", {})["dt"] = args.dt
    if args.steps is not None:
        cfg.setdefault("map", {})["n_steps"] = args.steps
    _patch_diagnostics(model)
    prob = _problem(cfg, model)
    PP = eval_lua_parameters(model.params_file)
    phys = dict(rhoi=PP["rhoi"], Lw=PP["Lw"], rhow=PP["rhow"], gravity=PP["gravity"])
    hydro = _hydro_params(cfg)
    nopt = newton_options(cfg)
    if args.maxit:
        nopt = _replace(nopt, maxit=args.maxit)
    kname = find_name(saved.frozen, "ColdTempMask")
    et = args.edge_thickness
    bdir = os.path.join(cfg["_work"], f"branch_{args.name}")
    os.makedirs(os.path.join(bdir, "points"), exist_ok=True)
    p0 = saved.p if args.p is None else args.p

    g_all = saved.frozen[kname][0]
    saved.frozen[kname] = (g_all, np.ones(len(g_all)))      # the WHOLE bed temperate, beyond the margin too

    def fit_mask(x, diag):
        """the glaciated columns (terminus of x: ice thicker than --edge-thickness), for the hydrology and
        the reports; the mask itself is temperate everywhere. Returns (columns, terminus moved)"""
        g, col, ux = bed_columns(saved.layout, saved.frozen, diag, x=x, edge_thickness=et)
        moved = fit_mask.n is not None and fit_mask.n != len(ux)
        fit_mask.n = len(ux)
        return (g, col, ux), moved
    fit_mask.n = None

    # ---- (1) the fully temperate steady state at p0
    start = os.path.join(bdir, "temperate_steady.npz")
    if os.path.exists(start) and not args.restart:
        s0 = load_state(start)
        saved.frozen.clear()
        saved.frozen.update(s0.frozen)
        y, p0, diag0 = prob.scale(s0.x), s0.p, s0.diag
        saved.frozen[kname] = (g_all, np.ones(len(g_all)))
        cols, _ = fit_mask(s0.x, s0.diag)
        log.info(f"temperate-sweep: start from {start} (p = {p0:g}); --restart to converge it again")
    else:
        y, diag = prob.scale(saved.x), saved.diag
        cols, _ = fit_mask(saved.x, diag)
        log.info(f"temperate-sweep: p = {p0:g}, the whole bed temperate ({len(g_all)} bed nodes); "
                 f"{len(cols[2])} glaciated columns (terminus {cols[2][0] / 1e3:.2f} km)")
        nmax = args.chunks or (1000 if args.spinup_tol else 0)
        if args.spinup_tol:
            log.info(f"temperate-sweep: spin-up until the rms change per chunk ({prob.spec.horizon:g} yr) "
                     f"< {args.spinup_tol:g} (at most {nmax} chunks)")
        for c in range(nmax):
            yn = prob.phi(y, p0, tag=f"spin{c}", want_diag=True)
            dy = rms(yn - y)
            log.info(f"temperate-sweep: spin-up chunk {c + 1}/{nmax}, rms change {dy:.3e}")
            y = yn
            cols, ch = fit_mask(prob.unscale(y), prob.last_diag)
            if ch:
                log.info(f"temperate-sweep: terminus now {cols[2][0] / 1e3:.2f} km ({len(cols[2])} glaciated columns)")
            t_spin = float(getattr(saved, "meta", {}).get("spinup_time", 0.0)) + (c + 1) * prob.spec.horizon
            save_state(os.path.join(bdir, "spinup.npz"), saved.layout, prob.unscale(y), p0, dict(saved.frozen),
                       prob.last_diag, spinup_time=t_spin)
            log.info(f"temperate-sweep: spin-up time {t_spin:g} yr (wrote {bdir}/spinup.npz)")
            if args.spinup_tol and dy < args.spinup_tol:
                log.info(f"temperate-sweep: rms change {dy:.3e} < {args.spinup_tol:g}: spin-up done")
                break
        else:
            if args.spinup_tol and nmax:
                log.warning(f"temperate-sweep: spin-up tolerance not reached in {nmax} chunks; Newton anyway")
        if args.spinup_only:
            log.info(f"temperate-sweep: --spinup-only: stopping; continue with --state {bdir}/spinup.npz")
            return
        r = newton_krylov(prob, y, p0, nopt, label="temperate newton")
        if not r.converged:
            raise SystemExit(f"temperate-sweep: Newton did not converge at p = {p0:g} (spin up further: a "
                             "smaller --spinup-tol)")
        y = r.y
        cols, _ = fit_mask(prob.unscale(y), prob.last_diag)
        log.info(f"temperate-sweep: steady at p = {p0:g}: terminus {cols[2][0] / 1e3:.2f} km "
                 f"({len(cols[2])} glaciated columns)")
        diag0 = prob.last_diag
        save_state(start, saved.layout, prob.unscale(y), p0, dict(saved.frozen), diag0)
        log.info(f"temperate-sweep: wrote {start}")
    names = {b.name.lower(): b.name for b in saved.layout.blocks}
    zsn = names.get("zs")
    Zs0 = saved.layout.split(prob.unscale(y))[zsn].copy() if zsn else None

    # ---- (2) the Tsurf sweep
    if args.p_list:
        plist = sorted(float(v) for v in args.p_list.split(","))
    elif args.p_step:
        a, b = args.p_start if args.p_start is not None else p0, args.p_end if args.p_end is not None else p0
        n = int(np.floor((b - a) / args.p_step + 1e-9)) + 1
        plist = [a + i * args.p_step for i in range(max(n, 1))]
    else:
        plist = _spectrum_ps(cfg["_work"])
        log.info(f"temperate-sweep: the Tsurf of the spectrum folders: {', '.join(f'{v:g}' for v in plist)}")
    if not plist:
        raise SystemExit("temperate-sweep: no Tsurf values (--p-list, --p-step, or spectrum folders)")
    csvf = os.path.join(bdir, "branch.csv")
    import csv
    rows = []
    if os.path.exists(csvf):
        with open(csvf) as fh:
            rows = list(csv.DictReader(fh))
    done = {round(float(r["p"]), 6): int(r["index"]) for r in rows}
    states = {p0: y}
    for r_ in rows:                                         # resume: the finished states as starting points
        sf = os.path.join(bdir, "points", f"state_{int(r_['index']):04d}.npz")
        if str(r_.get("converged")) == "1" and os.path.exists(sf):
            states[float(r_["p"])] = prob.scale(load_state(sf).x)
    # --heat-only: the steady temperature on the frozen geometry by one Elmer run of a few very long
    # implicit steps without the free surface (BDF1, linear heat equation: a step of dt -> infinity is the
    # steady solve), then ONE ordinary map evaluation as the check: accepted when its residual is below the
    # Newton tolerance (its diagnostics, e.g. the melt rate, are then those of the full map, as in Newton);
    # otherwise Newton from there
    from .model import MapSpec
    hspec = MapSpec(float(args.heat_dt), int(args.heat_steps), 1, prob.spec.rock_heat_capacity)
    r_pred = None
    if args.heat_only:
        if _marine(model):
            raise SystemExit("--heat-only: land flowline only (the marine template has its own free surfaces)")
        log.info(f"temperate-sweep: --heat-only: {hspec.n_steps} step(s) of {hspec.dt:g} yr without the free "
                 f"surface per Tsurf, then one map evaluation as the check (Newton tolerance {nopt.tol:g})")

    class _Res:
        def __init__(self, y, F, its):
            self.y, self.converged, self.iterations = y, True, its
            self.history, self.F, self.gmres_iters = [rms(F)], F, []

    def heat_only_solve(y_start, p):
        nonlocal r_pred
        model.heat_only = True
        try:
            yh = prob.phi(y_start, p, tag=f"heat p={p:g}", spec=hspec)
        finally:
            model.heat_only = False
        if zsn:
            dz = np.max(np.abs(saved.layout.split(prob.unscale(yh))[zsn] - saved.layout.split(prob.unscale(y_start))[zsn]))
            if dz > 1e-6:
                log.warning(f"temperate-sweep: heat-only run changed Zs by {dz:.3g} m (free surface not off?)")
        F = prob.F(yh, p, tag=f"check p={p:g}", want_diag=True)
        res = rms(F)
        r_pred = yh
        if res <= nopt.tol:
            log.info(f"temperate-sweep: p = {p:g}: heat-only state is steady (residual {res:.2e} <= {nopt.tol:g})")
            return _Res(yh, F, 0)
        log.info(f"temperate-sweep: p = {p:g}: heat-only residual {res:.2e} > {nopt.tol:g}: Newton from there")
        return None

    # from p0 upwards, then from p0 downwards: each start is the neighbouring finished Tsurf
    order = sorted(v for v in plist if v >= p0) + sorted((v for v in plist if v < p0), reverse=True)
    COLS = ["index", "p", "converged", "newton_its", "rms_F", "temperate_k", "n_columns", "x_terminus_km",
            "cold_above_Tm", "temp_freezing", "hydro_ok", "hydro_status", "h_boundary", "h_min", "q_margin",
            "melt_mean", "n_melt_filled", "dZs_max", "dZs_rms", "note"]
    for p in order:
        if round(p, 6) in done:
            continue
        pn = min(states, key=lambda q: abs(q - p))
        log.info(f"temperate-sweep: p = {p:g} from the state at {pn:g}")
        r = None
        if args.heat_only:
            r = heat_only_solve(states[pn], p)
        if r is None:
            r = newton_krylov(prob, states[pn] if not args.heat_only else r_pred, p, nopt, label=f"temperate p={p:g}")
        x = prob.unscale(r.y)
        diag = prob.last_diag
        g, col, ux = bed_columns(saved.layout, saved.frozen, diag, x=x, edge_thickness=et)
        ncol = len(ux)
        row = dict(index=len(rows), p=p, converged=int(r.converged), newton_its=r.iterations,
                   rms_F=r.history[-1] if r.history else np.nan, temperate_k=ncol, n_columns=ncol,
                   x_terminus_km=float(ux[0] / 1e3), cold_above_Tm=0)
        hyd = {}
        if r.converged:
            states[p] = r.y
            # refreezing temperate nodes (heat removed to hold T0): information only; on the temperate bed
            # freezing is a matter for the hydrology (a negative melt rate), not for the mask
            mr = _mask_cols(cfg, model, saved, x, diag, warn=False)
            row["temp_freezing"] = mr.get("temp_freezing", "")
            ok, h_b, mm, note, ex, hyd = patch_hydrology(diag, saved.layout, x, g, col, ux, ncol,
                                                         hydro=hydro, **phys)
            row.update(ex)
            row.update(hydro_ok=int(ok), h_boundary=h_b, melt_mean=mm, note=note)
            if Zs0 is not None:
                dz = saved.layout.split(x)[zsn] - Zs0
                row.update(dZs_max=float(np.max(np.abs(dz))), dZs_rms=float(np.sqrt(np.mean(dz ** 2))))
            if ncol != len(cols[2]):
                row["note"] = (note + "; " if note else "") + f"terminus moved: {ncol} glaciated columns ({len(cols[2])} at p0)"
            save_state(os.path.join(bdir, "points", f"state_{row['index']:04d}.npz"), saved.layout, x, p,
                       dict(saved.frozen), {**diag, **hyd}, temperate_k=ncol)
            log.info(f"temperate-sweep: p = {p:g}: converged in {r.iterations} its; hydrology "
                     f"{'ok' if ok else 'FAILS'} (h at the divide end {h_b:.3g} m{', ' + note if note else ''}); "
                     f"geometry change from p = {p0:g}: max |dZs| {row.get('dZs_max', np.nan):.3g} m")
        else:
            row["note"] = "Newton did not converge"
            log.warning(f"temperate-sweep: p = {p:g}: Newton did not converge")
        rows.append({c: row.get(c, "") for c in COLS})
        with open(csvf + ".tmp", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        os.replace(csvf + ".tmp", csvf)
    log.info(f"temperate-sweep: {sum(str(r_['converged']) == '1' for r_ in rows)} of {len(rows)} converged; {csvf}")


def cmd_hydro_check(args):
    """marine: the map's consistency check of ONE existing state, without Newton: the thermal check (cold bed nodes above melting, temperate nodes refreezing)
    and the Creyts-Schoof water sheet of the temperate patch (patch_hydrology_cs), exactly as ess sweep evaluates a point. The state needs the hydrology
    diagnostics (ess run --hydro-diag). --d-km: the patch length (default the whole grounded bed: fully temperate); the state's own ColdTempMask is
    used as it is (jobs/gl_temperate_check.cmd sets it temperate everywhere). One row is appended to --csv."""
    import csv
    cfg, model, saved = _setup(args)
    if not _marine(model):
        raise SystemExit("ess hydro-check: marine configs only")
    from .case import eval_lua_parameters
    from .spectrum import _bed, _get, basal_temperature, cs_sheet_params, gl_position, patch_hydrology_cs, T0
    from .masks import _on
    P = eval_lua_parameters(model.params_file)
    hp = cs_sheet_params(cfg)
    x, diag, frozen, layout = saved.x, saved.diag, saved.frozen, saved.layout
    xg = gl_position(frozen, diag)
    d = args.d_km * 1e3 if args.d_km is not None else xg
    ok, st, hrow, hyd = patch_hydrology_cs(diag, layout, x, frozen, xg, d, hp, rhoi=P["rhoi"], Lw=P["Lw"], rhow=P["rhow"], gravity=P["gravity"])
    g_ct, xpos, grounded = _bed(frozen, diag)
    ct = frozen[find_name(frozen, "ColdTempMask")][1]
    Tb = basal_temperature(layout, x, g_ct)
    cold, temp = grounded & (ct < 0), grounded & (ct > 0)
    L = _get(diag, "Temperature Loads")
    refr = (temp & (_on(*L, g_ct, fill=-1.0) > 0)) if L is not None else np.zeros(len(g_ct), bool)
    row = dict(p=saved.p, d_km=d / 1e3, x_gl_km=xg / 1e3, x_head_km=(xg - d) / 1e3, n_cold_nodes=int(cold.sum()),
               n_cold_above_Tm=int((cold & (Tb > T0)).sum()), n_temp_refreezing=int(refr.sum()), hydro_ok=int(ok), **hrow)
    thermal_ok = row["n_cold_above_Tm"] == 0
    row["consistent"] = int(thermal_ok and ok)
    if st == "no-diag":
        log.warning("hydro-check: the state has no hydrology diagnostics: rerun ess run with --hydro-diag")
    log.info("hydro-check: " + ", ".join(f"{k} = {v:.5g}" if isinstance(v, float) else f"{k} = {v}" for k, v in row.items()))
    if args.csv:
        new = not os.path.exists(args.csv) or os.path.getsize(args.csv) == 0
        with open(args.csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        log.info(f"hydro-check: row appended to {args.csv}")


def cmd_sweep(args):
    """marine: steady states with a temperate patch of length d from the grounding line upstream, d swept in graded
    steps (ess/spectrum.py run_sweep_marine), the grounding line by contact between Newton solves"""
    cfg, model, saved = _setup(args)
    if not _marine(model):
        raise SystemExit("ess sweep: marine configs only (the patch is measured from the grounding line)")
    from dataclasses import replace as _replace
    from .case import eval_lua_parameters
    from .spectrum import cs_sheet_params, gl_position, run_sweep_marine
    _patch_diagnostics(model)
    P = eval_lua_parameters(model.params_file)
    prob = _problem(cfg, model)
    p = saved.p if args.p is None else args.p
    nopt = newton_options(cfg)
    if args.maxit:
        nopt = _replace(nopt, maxit=args.maxit)
    xg = gl_position(saved.frozen, saved.diag)
    d0 = args.d_start_km * 1e3 if args.d_start_km is not None else xg       # default: the whole grounded bed
    d1 = args.d_end_km * 1e3
    out = args.out or os.path.join(cfg["_work"], f"sweep_p{p:g}_{'down' if d1 < d0 else 'up'}")
    log.info(f"sweep: from {args.state}, into {out}")
    seed = None
    if args.prev_state:                          # an earlier point to extrapolate from (any mesh: carried over)
        from .predictor import on_layout
        ps = load_state(args.prev_state)
        if "sweep_d" not in ps.meta:
            raise SystemExit(f"--prev-state {args.prev_state}: not a sweep point (no meta sweep_d)")
        seed = (float(ps.meta["sweep_d"]), on_layout(ps, saved))
        log.info(f"sweep: earlier point d = {seed[0] / 1e3:g} km from {args.prev_state}")
    spawn = None
    if args.bisect_spawn and args.bisect_km:
        import subprocess

        def spawn(a_state, a_d, a_cons, b_state, b_d, b_cons):
            """the bisection of an interval as a job of its own (jobs/gl_bisect.cmd); False: refused (job limit ...)"""
            sub = os.path.join(out, f"bisect_{a_d / 1e3:g}_{b_d / 1e3:g}")
            env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
            env.update(BIS_CFG=os.path.abspath(args.config), BIS_A=os.path.abspath(a_state), BIS_AD=f"{a_d / 1e3:g}",
                       BIS_B=os.path.abspath(b_state), BIS_BD=f"{b_d / 1e3:g}", BIS_ACONS=str(int(bool(a_cons))),
                       BIS_BCONS=str(int(bool(b_cons))), BIS_OUT=os.path.abspath(sub), BIS_KM=f"{args.bisect_km:g}")
            try:
                r_ = subprocess.run(["sbatch", "--parsable", f"--job-name=glbis-{b_d / 1e3:.0f}", "jobs/gl_bisect.cmd"],
                                    env=env, capture_output=True, text=True, timeout=120)
            except Exception as e:                       # no sbatch here: bisected in this process
                log.warning(f"sweep: bisection not spawned ({e}): bisecting here")
                return False
            if r_.returncode != 0:
                log.warning(f"sweep: bisection not spawned ({r_.stderr.strip()[:200]}): bisecting here")
                return False
            log.info(f"sweep: the bisection between d = {a_d / 1e3:g} and {b_d / 1e3:g} km runs as job "
                     f"{r_.stdout.strip()} ({sub}); this sweep goes on")
            return True
    bonly = None
    if args.bisect_only:
        b_state, b_d, a_c, b_c = args.bisect_only.split(",")
        bonly = (b_state, float(b_d) * 1e3, int(a_c), int(b_c))
    rows = run_sweep_marine(cfg, prob, model, saved, prob.scale(saved.x), p, nopt, out, d_start=d0, d_end=d1,
                            frac=args.step_frac, smin=args.step_min_km * 1e3, smax=args.step_max_km * 1e3,
                            gl_rounds=args.gl_rounds, predictor=args.predictor, seed=seed,
                            its_max=args.newton_its_max, floor=args.step_floor_km * 1e3 if args.step_floor_km else None,
                            bisect=args.bisect_km * 1e3, hp=cs_sheet_params(cfg), rhoi=P["rhoi"], Lw=P["Lw"],
                            rhow=P["rhow"], gravity=P["gravity"],
                            start_cons=None if args.start_consistent is None else bool(int(args.start_consistent)),
                            stop_on_change=bool(getattr(args, 'stop_on_change', False)),
                            bisect_spawn=spawn, bisect_only=bonly, state_path=args.state)
    n = sum(1 for r_ in rows if str(r_.get("converged")) == "1")
    log.info(f"sweep: {n} converged states of {len(rows)} in {out}/sweep.csv")


def cmd_spectrum_down(args):
    """From a (fully) temperate steady state (e.g. a temperate-sweep point at 273.15 K): temperate patches of
    n, n - k_step, ... columns from the terminus, the cold bed spreading from the divide; full Newton for each
    (Stokes and heat coupled), the step cut down to 1 where Newton fails. A spectrum folder for the plots."""
    cfg, model, saved = _setup(args)
    if cfg["model"].get("type", "elmer") != "elmer":
        raise SystemExit("spectrum-down needs the Elmer model")
    if _masks_auto(cfg, model)[0]:
        raise SystemExit("spectrum-down: set [masks] auto = false (the patches are set here)")
    from dataclasses import replace as _replace
    from .case import eval_lua_parameters
    from .spectrum import run_spectrum_down
    _patch_diagnostics(model)
    prob = _problem(cfg, model)
    p = saved.p if args.p is None else args.p
    P = eval_lua_parameters(model.params_file)
    nopt = newton_options(cfg)
    if args.maxit:
        nopt = _replace(nopt, maxit=args.maxit)
    tag = f"_e{args.edge_thickness:g}" if args.edge_thickness is not None else ""
    out = args.out or os.path.join(cfg["_work"], f"spectrum_p{p:g}{tag}_down")
    rows = run_spectrum_down(prob, saved, prob.scale(saved.x), p, nopt, out, k_step=args.k_step, k_min=args.k_min,
                             tol_T=args.tol_T, rhoi=P["rhoi"], Lw=P["Lw"], rhow=P["rhow"], gravity=P["gravity"],
                             hydro=_hydro_params(cfg), edge_thickness=args.edge_thickness)
    kept = [r for r in rows if str(r["kept"]) == "1"]
    log.info(f"spectrum-down: {len(kept)} consistent states of {len(rows)}; {out}/spectrum.csv")


def cmd_transfer(args):
    """Carry a converged state (any config, e.g. the regularised full domain) onto this config's mesh."""
    cfg = load_config(args.config)
    setup_logging(cfg, args.verbose)
    from .transfer import transfer
    src = load_state(args.source)
    if getattr(args, "tile_mesh", None):
        return _transfer_tiled(cfg, args, src)
    dst = _saved(cfg, args.state)
    c = cfg.get("case", {})
    x_end = float(c.get("x_end", 1.0))
    x_end_m = None
    if x_end < 1.0:
        from .case import eval_lua_parameters
        P = eval_lua_parameters(cfg["_path"](c.get("parameters", "case/parameters.lua")))
        x_end_m = x_end * P["L"]
    from .transfer import is_sector, radial, with_bed_of, transfer_sector_pattern
    tgt = dst
    if c.get("sector_angle") and getattr(args, "keep_pattern", False) and not is_sector(src):
        dv = float(c["sector_divide_km"]) * 1e3 if c.get("sector_divide_km") else None
        sf = os.path.join(cfg["paths"]["case_dir"], "sector_side1.txt")
        if c.get("sector_cut_seed") is not None and not os.path.exists(sf):
            raise SystemExit(f"transfer: a cut sector needs {sf} (ess setup writes it)")
        side = tuple(np.loadtxt(sf, ndmin=2).T) if c.get("sector_cut_seed") is not None else None
        x, frozen, diag = transfer_sector_pattern(src, dst, float(c["sector_angle"]), dv,
                                                  copies=int(getattr(args, "pattern_copies", 1) or 1), side=side)
        out = args.out or os.path.join(cfg["_work"], "start_pattern.npz")
        save_state(out, dst.layout, x, src.p, frozen, diag, source=args.source)
        log.info(f"wrote {out} (p = {src.p:g}; the strip's pattern kept)")
        return
    if c.get("sector_angle"):             # a sector: everything by radius, the bed the source's at x = r
        dv = float(c["sector_divide_km"]) * 1e3 if c.get("sector_divide_km") else None
        if is_sector(src):                # a state of this sector set-up (e.g. its own average)
            src = radial(src, dv)
        tgt = with_bed_of(radial(dst, dv), src)
        log.info("transfer: onto a sector, by radius (Coordinate 1 = sqrt(x^2 + y^2))")
    x, frozen = transfer(src, tgt, x_end_m, float(c.get("edge_thickness", 30.0)))
    out = args.out or os.path.join(cfg["_work"], f"start_p{src.p:g}.npz")
    save_state(out, dst.layout, x, src.p, frozen, dst.diag, source=args.source)
    log.info(f"wrote {out} (p = {src.p:g}); next: ess newton {args.config} --state {out}")


def _transfer_tiled(cfg, args, src):
    """ess transfer --tile-mesh MESH --tile-width W: a periodic strip state (on MESH, period W m across the flow) onto
    this config's mesh, wider by a whole number of periods (or any width): every new node takes the source at
    (x, y mod W), interpolated in the triangles of the source footprint (three copies, y - W, y, y + W, so the jagged
    periodic sides are covered), level by level as a remesh does (ess.remesh.interpolate_state). The 2D pattern is kept
    exactly: the new strip holds whole copies of it."""
    from .remesh import read_footprint, interpolate_state, Locator
    _, sx, sy, stri = read_footprint(args.tile_mesh)
    nbs = len(sx)
    tmesh = os.path.join(cfg["paths"]["case_dir"], cfg["elmer"].get("mesh_db", "footprint"))
    _, dx, dy, _ = read_footprint(tmesh)
    nbd = len(dx)
    Wd = float(args.tile_width)
    sx3, sy3 = np.r_[sx, sx, sx], np.r_[sy - Wd, sy, sy + Wd]
    st3 = np.r_[stri, stri + nbs, stri + 2 * nbs]
    dyw = np.mod(dy, Wd)
    nodes, Wt = Locator(sx3, sy3, st3)(dx, dyw)
    layout, x, frozen, diag = interpolate_state(src, nbs, sx, sy, stri, dx, dyw, None, along=lambda a, b: a,
                                                located=(nodes % nbs, Wt))
    for k in [k for k in diag if k.lower() == "coordinate 2"]:          # the true y (not the wrapped one)
        g, _ = diag[k]
        diag[k] = (g, dy[(g - 1) % nbd])
    meta = {k: v for k, v in src.meta.items() if k not in ("mesh_db", "source")}
    out = args.out or os.path.join(cfg["_work"], "start.npz")
    save_state(out, layout, x, src.p, frozen, diag, source=args.source, mesh_db=cfg["elmer"].get("mesh_db", "footprint"),
               **meta)
    log.info(f"wrote {out}: {args.source} (footprint {args.tile_mesh}, {nbs} columns, period {Wd:g} m) tiled onto "
             f"{tmesh} ({nbd} columns, y {dy.min():.0f}..{dy.max():.0f} m)")


def cmd_remesh(args):
    """A new footprint for a cut sector from a state (size field: grounding line and margins fine, frozen bed and
    plug flow coarse), partitioned, and the state interpolated onto it (ess/remesh.py)."""
    cfg = load_config(args.config)
    setup_logging(cfg, args.verbose)
    from .remesh import remesh
    if not args.state:
        raise SystemExit("remesh: --state STATE.npz (the state to remesh from)")
    src = load_state(args.state)
    src_mesh = args.from_mesh or os.environ.get("ESS_MESH_DB") or str(src.meta.get("mesh_db", "")) or \
        cfg["elmer"].get("mesh_db", "footprint")
    n = int(args.ranks or os.environ.get("ESS_NPROCS", 0) or cfg["elmer"].get("n_procs", 1))
    _prev_for(args, cfg, src_mesh, keep_given=True)
    opt = _remesh_opt(args)
    log.info(f"remesh: {args.state} on mesh {src_mesh} -> mesh {args.name} ({n} partitions)")
    layout, x, frozen, diag, rep = remesh(cfg, src, args.name, src_mesh, n, opt, dry=args.dry_run)
    if args.dry_run:
        log.info("remesh: --dry-run: the size field only (no mesh written)")
        return
    out = args.out or os.path.join(cfg["_work"], f"{args.name}_start.npz")
    meta = {k: v for k, v in src.meta.items() if k not in ("mesh_db", "source", "remesh")}
    save_state(out, layout, x, src.p, frozen, diag, mesh_db=args.name, source=args.state, remesh="; ".join(rep),
               **meta)
    _mesh_pngs(cfg, args.name, out, src_mesh, args.state)
    log.info(f"wrote {out}: run on it with MESH_DB={args.name} START_STATE={out}")


def cmd_stability(args):
    cfg = load_config(args.config)
    if args.name is not None:
        args.state = os.path.join(cfg["_work"], f"branch_{args.name}", "points", f"state_{args.point:04d}.npz")
    cfg, model, saved = _setup(args)
    prob = _problem(cfg, model)
    spec = map_spec(cfg, args.map)
    opt = stability_options(cfg)
    if args.m:
        opt.m = args.m
    label = os.path.splitext(os.path.basename(args.state or "state0"))[0]
    if args.name is not None:
        label = f"branch_{args.name}_{label}"
    if args.map != "stability_map":
        label += f"_{args.map}"
    sdir = os.path.join(cfg["_work"], "stability", label)
    os.makedirs(sdir, exist_ok=True)
    y = prob.scale(saved.x)
    span = None
    if args.spanwise:
        from .spanwise import Spanwise
        span = Spanwise(saved.layout, saved.diag, periodic=bool(cfg["case"].get("periodic_sides", False)))
        sdir += "_spanwise" + (f"_n{args.span_n}" if getattr(args, "span_n", 0) else "")
        os.makedirs(sdir, exist_ok=True)
        log.info(f"stability: spanwise modes on a strip of width {span.W / 1e3:g} km "
                 f"({'periodic sides' if span.periodic else 'free-slip walls'}), {span.ny} nodes across "
                 f"(n = 1..{span.nmax}, wavelengths {span.wavenumber(1)[1] / 1e3:g}..{span.wavenumber(span.nmax)[1] / 1e3:.3g} km"
                 f"{'; each n a cos/sin pair' if span.periodic else ''}); "
                 f"the across-flow mean (n = 0, the 2D modes) is projected out")
    def family_profiles_for(path, ns_all):
        prof = np.load(path, allow_pickle=False)
        src = {tuple(int(v) for v in kk): i for i, kk in enumerate(prof["keys"])}
        li = [src.get(tuple(int(v) for v in kk), -1) for kk in span.line_keys]
        have = np.array(li) >= 0
        log.info(f"stability: the family profiles of {path}: {int(have.sum())} of {len(li)} node lines found")
        if have.mean() < 0.9:
            raise SystemExit("family profiles: under 90% of this strip's node lines are in the profile file: not the same x-z structure (mesh)")
        profiles = {}
        for n in ns_all:
            kt = float(span.wavenumber(n)[0])
            j = int(np.argmin(np.abs(np.asarray(prof["k"]) - kt)))
            h = np.where(have, np.asarray(prof["h"])[j][np.maximum(li, 0)], 0.0)
            profiles[n] = h
            log.info(f"  n = {n} (wavelength {span.wavenumber(n)[1] / 1e3:.4g} km): the profile of the source's n = {int(prof['n'][j])} (wavelength {2 * np.pi / float(prof['k'][j]) / 1e3:.4g} km, sigma {float(prof['sigma'][j]):+.3e} /yr)")
        return profiles

    proj = span.project if span else None
    if span and getattr(args, "family", None):         # Rayleigh-Ritz on the lowest flowline family: its profile (jobs/family_profiles.py) times cos / sin of each n
        ns_all = [int(v) for v in args.family_n.split(",")] if getattr(args, "family_n", None) else [int(v) for v in np.load(args.family, allow_pickle=False)["n"]]
        profiles = family_profiles_for(args.family, ns_all)
        proj = span.family_projector(profiles)
        sdir += "_family"
        os.makedirs(sdir, exist_ok=True)
        log.info(f"stability: Arnoldi restricted to the lowest-family profiles at n = {sorted(profiles)}: the Ritz values are Rayleigh-Ritz values of the map on that subspace "
                 "(not eigenvalues of the full map: check each by one full product)")
    if span and getattr(args, "span_n", 0):         # the Arnoldi in one across-flow sector: the cos/sin pair of that n only (its leading flowline modes)
        proj = span.sector(args.span_n)
        log.info(f"stability: restricted to the sector n = {args.span_n} (wavelength {span.wavenumber(args.span_n)[1] / 1e3:g} km): "
                 "the start vector and every product are projected onto it")
    start = None
    if span and getattr(args, "start_family", None):      # the start vector: the lowest family's profile times the across-flow cos of the sector (the projection itself stays the lateral sector only)
        if not getattr(args, "span_n", 0):
            raise SystemExit("--start-family needs --span-n (the sector whose cos it starts in)")
        pn = family_profiles_for(args.start_family, [args.span_n])
        start = span.family_projector(pn)(np.random.default_rng(1).standard_normal(prob.n))
        log.info(f"stability: start vector: the family profile at n = {args.span_n} times the across-flow cos (the Arnoldi itself is projected on the lateral sector only)")
    st = stability(prob, y, saved.p, spec, opt, checkpoint=os.path.join(sdir, "arnoldi.npz"),
                   project=proj, start=start)
    vec = st.vectors * prob.s[:, None]
    extra = {}
    if span:
        spec_n = np.array([span.spectrum(st.vectors[:, i]) for i in range(st.vectors.shape[1])])
        n_dom = spec_n[:, 1:].argmax(axis=1) + 1
        k, lam = span.wavenumber(n_dom)
        for i in range(len(st.mu)):
            log.info(f"  mode {i}: |mu| {abs(st.mu[i]):.6f}  sigma {st.sigma[i].real:+.4e}/yr  dominant n = {n_dom[i]} "
                     f"(k_y {k[i] * 1e3:.4g}/km, wavelength {lam[i] / 1e3:.4g} km, {spec_n[i, n_dom[i]]:.0%} of the energy)"
                     f"{'' if st.converged[i] else '  (not converged)'}")
        extra = dict(spanwise_spectrum=spec_n, spanwise_n=n_dom, spanwise_k=k, spanwise_wavelength=lam,
                     spanwise_width=span.W)
    out = os.path.join(sdir, "stability.npz")
    d = saved.layout.to_npz_dict()
    d.update(mu=st.mu, sigma=st.sigma, sigma_be=st.sigma_be, residual=st.residual, converged=st.converged,
             vectors=vec, x=saved.x, p=saved.p, dt=spec.dt, n_steps=spec.n_steps, drift=st.drift, **extra)
    for k_, (g, v) in saved.frozen.items():          # bed nodes etc. for the plots
        d[f"frozen_gids::{k_}"] = g
        d[f"frozen_vals::{k_}"] = v
    for k_, (g, v) in saved.diag.items():
        if k_.lower().startswith("coordinate") and f"diag_gids::{k_}" not in d:
            d[f"diag_gids::{k_}"] = g
            d[f"diag_vals::{k_}"] = v
    for k, (g, v) in prob.last_diag.items():
        d[f"diag_gids::{k}"] = g
        d[f"diag_vals::{k}"] = v
    np.savez(out, **d)
    log.info(f"stability: {st.n_unstable} unstable converged mode(s); wrote {out}")


def cmd_velocity(args):
    """Solve Stokes on saved states and write <state>_vel.npz: the state with Velocity 1-3 (and the
    usual diagnostics) evaluated on exactly that state, for plotting. One time step of 1e-12 yr: the
    velocity comes from the Stokes solve at the start of the step, so T and Zs are those of the file."""
    import glob
    from .model import MapSpec
    cfg = load_config(args.config)
    if args.name is not None:
        pts = os.path.join(cfg["_work"], f"branch_{args.name}", "points")
        files = ([os.path.join(pts, f"state_{k:04d}.npz") for k in args.points] if args.points
                 else sorted(f for f in glob.glob(os.path.join(pts, "state_*.npz")) if not f.endswith("_vel.npz")))
    else:
        files = list(args.state or [])
    if not files:
        raise SystemExit("no states: give --state F [F ...] or --name B [--points K ...]")
    args.state = files[0]
    cfg, model, saved = _setup(args)
    model.diagnostics = list(dict.fromkeys(model.diagnostics + ["Velocity 1", "Velocity 2", "Velocity 3"]
                                           + list(args.diag or [])))   # --diag: e.g. the Stokes loads (friction heat)
    if _marine(model) and args.gl:
        model.gl_mode = args.gl             # as ess run --gl (contact: the thermal = elmerstreams chain needs it)
    spec = MapSpec(1e-12, 1, 1, 1.0)
    for f in files:
        out = os.path.splitext(f)[0] + "_vel.npz"
        if os.path.exists(out) and not args.force:
            log.info(f"velocity: {out} exists (--force to redo)")
            continue
        s = load_state(f)
        if s.layout.size != model.layout.size:
            log.warning(f"velocity: {f} has a different layout, skipped")
            continue
        model.frozen = s.frozen or model.frozen
        if getattr(model, "thermal", "frozen") in ("nowater", "elmerstreams"):
            # Elmer reads the water sheet from the state (as ess run): the state's own, frozen or diagnostic
            from .masks import _on
            g_ct = model.frozen[find_name(model.frozen, "ColdTempMask")][0]
            hw = None
            for recs in (s.frozen, s.diag):
                try:
                    hw = _on(*recs[find_name(recs, "Water Sheet Thickness")], g_ct, fill=np.nan)
                    break
                except KeyError:
                    pass
            if hw is None or np.isnan(hw).any():
                raise SystemExit(f"velocity: {f}: no complete Water Sheet Thickness for thermal = {model.thermal}")
            model.frozen = {**{k: v for k, v in model.frozen.items() if k.lower() != "water sheet thickness"},
                            "Water Sheet Thickness": (g_ct, hw)}
        _, diag = model.run(s.x, s.p, spec, tag="velocity", want_diag=True)
        keep = {k: v for k, v in s.diag.items() if k not in diag}     # e.g. coordinates from older files
        save_state(out, s.layout, s.x, s.p, s.frozen, {**keep, **diag}, **s.meta)
        u = diag[find_name(diag, "velocity 1")][1]
        log.info(f"velocity: p = {s.p:g}, max |u| = {np.abs(u).max():.4g} m/yr; wrote {out}")


def cmd_toy_demo(args):
    """End-to-end run on the stand-in model (S-curve with an exact fold); no Elmer needed."""
    import tempfile
    work = args.work or tempfile.mkdtemp(prefix="ess_toy_")
    cfgp = os.path.join(work, "toy.toml")
    os.makedirs(work, exist_ok=True)
    with open(cfgp, "w") as f:
        f.write(f'''[paths]
work_dir = "{work}"
[model]
type = "toy"
[parameter]
name = "Ts"
value = -1.0
scale = 0.03
[map]
dt = 0.05
n_steps = 4
[stability_map]
dt = 0.005
n_steps = 20
[fd]
eps = 1e-6
[newton]
tol = 1e-10
[continuation]
ds = 0.3
dp0 = 0.05
ds_max = 1.0
ds_min = 1e-4
max_points = 40
p_min = -1.0
tol = 1e-9
stability_every = 5
stability_m = 8
[stability]
m = 10
nev = 4
''')
    ns = argparse.Namespace(config=cfgp, state=None, p=None, name=None, verbose=False)
    cmd_continue(ns)
    from .toy import ToyColumn
    m = ToyColumn()
    log.info(f"toy-demo: exact fold at Ts = {m.fold()[1]:.8f}; see {work}/branch_main/branch.csv")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ess", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(s, state=True):
        s.add_argument("config")
        s.add_argument("-v", "--verbose", action="store_true")
        if state:
            s.add_argument("--state", help="driver state file (.npz); default <work>/state0.npz")
            s.add_argument("--p", type=float, help="parameter value (default: the one stored with the state)")

    s = sub.add_parser("setup")
    common(s, state=False)
    s.add_argument("--ics-only", action="store_true", help="only rewrite the initial-condition tables")
    s.set_defaults(fn=cmd_setup)

    s = sub.add_parser("init")
    common(s, state=False)
    s.add_argument("--out")
    s.set_defaults(fn=cmd_extract)

    s = sub.add_parser("extract")
    common(s, state=False)
    s.add_argument("--restart", help="restart file name (relative to the mesh directory)")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_extract)

    s = sub.add_parser("remask")
    common(s)
    s.add_argument("--out")
    s.add_argument("--all-cold", action="store_true", help="start from an all-cold mask (then switch nodes above T0)")
    s.set_defaults(fn=cmd_remask)

    s = sub.add_parser("check")
    common(s)
    s.add_argument("--eps", type=float, nargs="+", default=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7])
    s.add_argument("--skip-roundtrip", action="store_true")
    s.add_argument("--vector", choices=["random", "residual", "bed"], default="random",
                   help="direction of the linearity test: random over all nodes, the residual "
                        "Phi(x)-x (what Newton works with), or random basal temperatures only")
    s.set_defaults(fn=cmd_check)

    s = sub.add_parser("run")
    common(s)
    s.add_argument("--remesh-auto", action="store_true",
                   help="remesh when needed: elmer/RemeshTrigger ends the run when the grounding line or the "
                        "cold/temperate transition comes near coarse mesh; then ess remesh from the state and the run "
                        "goes on on the new mesh (options as ess remesh)")
    s.add_argument("--remesh-first", action="store_true",
                   help="with --remesh-auto: remesh the start state before the first step even if it is on a fitted "
                        "mesh (e.g. a restart with other remesh settings: a smaller --max-triangles)")
    s.add_argument("--until", type=float, default=None,
                   help="run to this model time (yr) instead of --steps: the steps from the start time (--time-offset) "
                        "and dt, recomputed after every remesh or time step change")
    s.add_argument("--time-offset", type=float, default=0.0,
                   help="the model time (yr) this run starts at, e.g. a restart of a longer run from a checkpoint: the "
                        "--sea-level / --accumulation schedules and the VTU output steps go by the whole run's time")
    s.add_argument("--sea-level", help="sea level schedule --sea-level=SL@T,SL@T,.. (with '=': a value starting with "
                   "'-' is otherwise taken for an option; m @ yr since the run's start, piecewise "
                   "linear), evaluated by Elmer every time step (e.g. growing a marine sheet from land: "
                   "'-500@0,-500@15000,0@30000'); sets [elmer] sea_level_param")
    s.add_argument("--accumulation", help="accumulation factor schedule --accumulation=F@T,F@T,.. (aDIM times F; "
                   "yr since the run's start, piecewise linear, constant outside), evaluated by Elmer every time "
                   "step, e.g. '10@0,10@9000,1@10000': ten times the accumulation for 9 kyr, back to normal by 10 kyr")
    s.add_argument("--remesh-prefix", default=None,
                   help="--remesh-auto: the new meshes' names <prefix>001, 002, .. (default <job number>m: e.g. "
                        "31800m001, numbered from 1 in each run: the job number of the run label ESS_RUN_LABEL, jobs: job<id>)")
    _add_remesh_args(s)
    s.add_argument("--chunks", type=int, default=1, help="number of map evaluations ([map] dt, n_steps each)")
    s.add_argument("--dt", type=float, help="time step (years), overrides [map] dt for this run")
    s.add_argument("--steps", type=int, help="steps per chunk, overrides [map] n_steps for this run")
    s.add_argument("--rock-cap", type=float, default=1.0,
                   help="factor on the bedrock heat capacity (default 1: physical transient)")
    s.add_argument("--remask", dest="remask", action="store_true", default=None,
                   help="move the frozen masks after every chunk (default: [masks] auto, on for marine)")
    s.add_argument("--no-remask", dest="remask", action="store_false")
    s.add_argument("--keep-gl", action="store_true",
                   help="the remask between chunks moves the cold/temperate mask only, never the grounded mask (e.g. "
                        "a heat solve on a fixed geometry whose grounding line came from the contact)")
    s.add_argument("--gl", choices=["contact", "frozen"], default="contact",
                   help="marine: grounding line by ElmerStreams contact every step (default, spin-ups), or the "
                        "frozen mask moved between chunks (as Newton)")
    s.add_argument("--save-every", type=int, default=0,
                   help="also save the state every N chunks to <out>_chunks/points/state_XXXX.npz (XXXX = chunk), "
                        "for plots/plot_branch_states.py; the --out file is rewritten after every chunk anyway")
    s.add_argument("--bed", choices=["temperate", "cold"],
                   help="the whole bed temperate or cold for this run (ColdTempMask +1 / -1 everywhere, not moved; "
                        "marine: the shelf base stays at T0 either way)")
    s.add_argument("--linear-stokes", choices=["direct", "iterative", "block"],
                   help="Stokes linear solver for this run: direct (MUMPS), iterative (GCR + ILU), block (block "
                        "preconditioning, keywords from [elmer] stokes_block_file); default: [elmer] linear_stokes")
    s.add_argument("--cartesian-bed", action="store_true",
                   help="test: the bed condition in x/y/z instead of normal-tangential components (nearly flat beds; "
                        "marine: with --gl frozen)")
    s.add_argument("--stokes-block-file", help="block-preconditioner keywords for --linear-stokes block "
                                                "(default [elmer] stokes_block_file, elmer/stokes_block.sif.in)")
    s.add_argument("--stokes-preconditioner", help="iterative Stokes preconditioner (e.g. ILU0, ILU8); "
                                                   "default [elmer] stokes_preconditioner")
    s.add_argument("--stokes-element", choices=["P2/P1", "Stabilized", "Bubbles"],
                   help="Stokes element for this run (default [elmer] stokes_element, P2/P1)")
    s.add_argument("--shelf-cut", type=float, metavar="KM",
                   help="EXPERIMENTAL: Stokes elements beyond x = KM passive (Elmer passive elements), the cut face "
                        "with a free-floating shelf's stress ([elmer] shelf_cut_km)")
    s.add_argument("--shelf-cut-no-target", action="store_true",
                   help="with --shelf-cut: no Passive Target boundary (stress-free cut face; to test the machinery)")
    s.add_argument("--output-level", type=int, help="Elmer's Max Output Level for this run ([elmer] output_level)")
    s.add_argument("--stokes-solver", choices=["nsvec", "flowsolve", "ins"],
                   help="Elmer's Stokes module: IncompressibleNSVec (default), FlowSolve, IncompressibleNS")
    s.add_argument("--rotate-guess", action="store_true",
                   help="rotate the Stokes initial guess to the normal-tangential frame before each linear solve "
                        "(elmer/RotateGuess.so; [elmer] stokes_rotate_guess)")
    s.add_argument("--add-diag", action="append", metavar="NAME",
                   help="also write this variable with the diagnostics (repeatable; e.g. Pressure for --warm-start)")
    s.add_argument("--warm-start", metavar="STATE",
                   help="start Stokes from the velocity (and pressure) in STATE's diagnostics (same mesh)")
    s.add_argument("--save-loads", action="store_true",
                   help="write Friction Loads (the loads-form friction heat, nodal), Flow Solution Loads 1-3 and the "
                        "boundary weights to the saved states (plots/friction_heat_compare.py)")
    s.add_argument("--friction-heat", choices=["loads", "flux"],
                   help="frictional heating from the Stokes loads (nodal) or as a basal flux; default [elmer] friction_heat")
    s.add_argument("--chunk-offset", type=int, default=0,
                   help="number the --save-every states from this + 1 (continuing an interrupted run)")
    s.add_argument("--periodic-gl", choices=["none", "elmerstreams", "fix"],
                   help="contact grounding line with periodic sides: Elmer/Ice's, ElmerStreams' (Fw2) or the periodic "
                        "one (elmer/PeriodicGL.so); default [elmer] periodic_gl")
    s.add_argument("--lua", action="append", metavar="NAME=VALUE",
                   help="override a parameters.lua assignment for this run (repeatable), e.g. --lua fcoeff=0.002")
    s.add_argument("--stokes-only", action="store_true",
                   help="Stokes and the free surface only: no heat solve or strain heating (the temperature stays as in "
                        "the start state); for a bed whose sliding does not depend on temperature (with --bed)")
    s.add_argument("--heat-only", action="store_true",
                   help="no free surface: the geometry stays as in the start state, Stokes and heat run (with --dt 1e6 "
                        "--steps 2 --chunks 1: the steady temperature on that geometry in one run)")
    s.add_argument("--hydro-diag", action="store_true",
                   help="also write the bed pressure, temperature loads and boundary weights to the state (the diagnostics "
                        "ess hydro-check needs)")
    s.add_argument("--ybump-ramp", metavar="A:N",
                   help="the sliding coefficient's y bump (1 + a sin(2 pi y / width)) from A down to 0, linearly in "
                        "time over the first N chunks (continuous within each chunk), uniform friction after")
    s.add_argument("--until-tol", type=float,
                   help="stop when the rms change of the (scaled) state over one chunk is below this; --chunks is "
                        "then the maximum")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("newton")
    common(s)
    s.add_argument("--out")
    s.add_argument("--stokes-only", action="store_true",
                   help="mechanics only: Newton on the geometry (Zs, Zb) with the temperature fixed, no heat solve; for "
                        "a bed whose sliding does not depend on temperature ([elmer] sliding = temperate or frozen, env "
                        "ESS_SLIDING); the output is the full state (its temperature unchanged)")
    s.set_defaults(fn=cmd_newton)

    s = sub.add_parser("continue")
    common(s)
    s.add_argument("--name", help="branch name (directory <work>/branch_<name>)")
    s.add_argument("--ds", type=float, help="arclength step to (re)start with, overriding the saved one")
    s.add_argument("--temperate-k", type=int,
                   help="frozen temperate bed patch of this many columns from the terminus of the start state "
                        "(all else cold); each point gets the patch hydrology ([hydrology]) and thermal check")
    s.add_argument("--edge-thickness", type=float,
                   help="with --temperate-k: terminus = last column with ice thicker than this (m), as in spectrum")
    s.set_defaults(fn=cmd_continue)

    s = sub.add_parser("spectrum")
    common(s)
    s.add_argument("--k-max", type=int, help="largest temperate patch (bed columns from the terminus); default: to the divide")
    s.add_argument("--k-step", type=int, default=1, help="columns added per step (default 1)")
    s.add_argument("--tol-T", type=float, default=0.0, help="cold bed nodes may exceed T0 by this much (K)")
    s.add_argument("--p-step", type=float, help="sweep: also p + dp, p + 2 dp, ... (each from the previous all-cold state)")
    s.add_argument("--p-end", type=float, help="last parameter of the sweep (default [continuation] p_max)")
    s.add_argument("--stop-after-dry", type=int,
                   help="move on (next parameter) after this many consecutive failures (Newton or hydrology)")
    s.add_argument("--edge-thickness", type=float,
                   help="terminus = the last column (from the divide) with ice thicker than this (m), from the start "
                        "state; default: the frozen GroundedMask (the glaciated mask of the initial geometry)")
    s.add_argument("--maxit", type=int, help="Newton iterations per state (overrides [newton] maxit)")
    s.add_argument("--out", help="output directory (default <work>/spectrum_p<P>)")
    s.add_argument("--d-step-km", type=float, default=5.0,
                   help="marine: the temperate patch grows by this (km) per state, from the grounding line upstream")
    s.add_argument("--d-max-km", type=float, help="marine: the longest patch (km; default: to the divide)")
    s.add_argument("--gl-rounds", type=int, default=6,
                   help="marine: Newton solves per patch with the grounding line moved by flotation in between")
    s.set_defaults(fn=cmd_spectrum)

    s = sub.add_parser("temperate-sweep")
    common(s)
    s.add_argument("--name", default="temperate", help="branch name (<work>/branch_<name>), default temperate")
    s.add_argument("--edge-thickness", type=float, default=50.0,
                   help="terminus = last column with ice thicker than this (m), default 50 (as the spectra)")
    s.add_argument("--chunks", type=int, default=0, help="transient spin-up chunks before Newton (default 0)")
    s.add_argument("--dt", type=float, help="spin-up / map time step (overrides [map] dt)")
    s.add_argument("--steps", type=int, help="steps per chunk (overrides [map] n_steps)")
    s.add_argument("--restart", action="store_true", help="converge the start state again even if it exists")
    s.add_argument("--spinup-tol", type=float,
                   help="spin up until the rms change of the (scaled) state over one chunk is below this, then "
                        "Newton and the sweep; --chunks is then the maximum (default 1000)")
    s.add_argument("--spinup-only", action="store_true",
                   help="only the transient chunks (to <work>/branch_<name>/spinup.npz), no Newton / sweep; "
                        "continue with --state that file")
    s.add_argument("--p-list", help="Tsurf values, comma separated")
    s.add_argument("--p-step", type=float, help="Tsurf from --p-start (default the start) to --p-end in this step")
    s.add_argument("--p-start", type=float)
    s.add_argument("--p-end", type=float)
    s.add_argument("--maxit", type=int, help="Newton iterations (overrides [newton] maxit)")
    s.add_argument("--heat-only", action="store_true",
                   help="per Tsurf: a steady heat solve on the frozen geometry (no free surface), checked by one "
                        "map evaluation; Newton only if that check fails")
    s.add_argument("--heat-dt", type=float, default=1e6, help="--heat-only: step length (yr), default 1e6")
    s.add_argument("--heat-steps", type=int, default=2, help="--heat-only: steps, default 2")
    s.set_defaults(fn=cmd_temperate_sweep)

    s = sub.add_parser("hydro-check")
    common(s)
    s.add_argument("--d-km", type=float, help="patch length (km from the grounding line); default the whole grounded bed (fully temperate)")
    s.add_argument("--csv", help="append the result row to this csv")
    s.set_defaults(fn=cmd_hydro_check)

    s = sub.add_parser("sweep")
    common(s)
    s.add_argument("--d-start-km", type=float,
                   help="the first temperate patch length (km from the grounding line upstream; default: the whole "
                        "grounded bed, fully temperate)")
    s.add_argument("--d-end-km", type=float, default=0.0, help="the last patch length (km; default 0: all cold)")
    s.add_argument("--step-frac", type=float, default=0.1, help="each step this fraction of the current length")
    s.add_argument("--step-min-km", type=float, default=1.0, help="the smallest step (km)")
    s.add_argument("--step-max-km", type=float, default=20.0, help="the largest step (km)")
    s.add_argument("--gl-rounds", type=int, default=6,
                   help="Newton solves per length with the grounding line moved by contact in between")
    s.add_argument("--maxit", type=int, help="Newton iterations per solve (overrides [newton] maxit)")
    s.add_argument("--newton-its-max", type=int, default=0,
                   help="a converged Newton with more iterations than this halves the following steps (they double "
                        "back once a solve takes <= half of it); 0: off")
    s.add_argument("--step-floor-km", type=float, default=0.0,
                   help="the smallest step the halvings go down to (km; default 0: --step-min-km)")
    s.add_argument("--bisect-km", type=float, default=0.0,
                   help="where two converged points differ in consistency (no cold bed above melting and the patch's "
                        "water sheet stays above 0: the spectrum's 'kept'), bisect the interval down to this "
                        "length (km; sweep's bisect.csv); 0: off")
    s.add_argument("--bisect-spawn", action="store_true",
                   help="start each bisection (--bisect-km) as a job of its own (jobs/gl_bisect.cmd) and go on with the "
                        "sweep; bisected in this process if the submission is refused")
    s.add_argument("--bisect-only", help="B_STATE,B_D_KM,A_CONSISTENT,B_CONSISTENT: only the bisection between --state "
                                         "(at --d-start-km) and that point (jobs/gl_bisect.cmd)")
    s.add_argument("--stop-on-change", action="store_true",
                   help="marine sweep: stop after the first change of consistency (once it is bisected): the points beyond the boundary "
                        "are not needed (the margin trackers)")
    s.add_argument("--start-consistent", choices=["0", "1"],
                   help="the consistency of the start state (1 consistent, 0 not; the previous segment's last point): the "
                        "interval to the first point is bisected too if it changes (jobs/sweep_refined.py passes it)")
    s.add_argument("--out", help="output folder (default <work>/sweep_p<P>_down or _up)")
    s.add_argument("--predictor", choices=["none", "secant"], default="none",
                   help="secant: each Newton from the linear extrapolation of the last two converged states")
    s.add_argument("--prev-state", help="secant: an earlier converged sweep point (any mesh) to extrapolate from "
                                        "before two points of this sweep exist")
    s.set_defaults(fn=cmd_sweep)

    s = sub.add_parser("spectrum-down")
    common(s)
    s.add_argument("--k-step", type=int, default=5, help="temperate columns removed per step (default 5; cut "
                                                         "down to 1 where Newton fails)")
    s.add_argument("--k-min", type=int, default=0, help="stop at this patch size (default 0: all cold)")
    s.add_argument("--edge-thickness", type=float, default=50.0,
                   help="terminus = last column with ice thicker than this (m), from the start state (default 50)")
    s.add_argument("--tol-T", type=float, default=0.0, help="cold bed nodes may exceed T0 by this much (K)")
    s.add_argument("--maxit", type=int, help="Newton iterations (overrides [newton] maxit)")
    s.add_argument("--out", help="output folder (default <work>/spectrum_p<P>_e<edge>_down)")
    s.set_defaults(fn=cmd_spectrum_down)

    s = sub.add_parser("transfer")
    common(s)
    s.add_argument("--from", dest="source", required=True,
                   help="converged state to carry over (.npz, may come from another config)")
    s.add_argument("--out")
    s.add_argument("--pattern-copies", type=int, default=1,
                   help="with --keep-pattern: the strip's pattern this many times across the sector")
    s.add_argument("--tile-mesh", help="a periodic strip state's footprint mesh dir: tile it (y mod --tile-width) onto "
                   "this config's (wider) strip, keeping the 2D pattern")
    s.add_argument("--tile-width", type=float, default=65000.0, help="the source strip's period across the flow (m)")
    s.add_argument("--keep-pattern", action="store_true",
                   help="sector target, strip source: keep the strip's 2D pattern (arc fraction -> y), level by level, "
                        "instead of averaging across the strip")
    s.set_defaults(fn=cmd_transfer)

    s = sub.add_parser("remesh")
    common(s)
    s.add_argument("--name", required=True, help="the new mesh's name in the case dir (e.g. m001)")
    s.add_argument("--from-mesh", help="the state's mesh (default: ESS_MESH_DB, the state's mesh_db, [elmer] mesh_db)")
    s.add_argument("--out", help="the state on the new mesh (default <work>/<name>_start.npz)")
    s.add_argument("--ranks", type=int, help="partitions (default ESS_NPROCS / [elmer] n_procs)")
    _add_remesh_args(s)
    s.add_argument("--dry-run", action="store_true", help="only the size field and its report (triangle counts)")
    s.set_defaults(fn=cmd_remesh)

    s = sub.add_parser("stability")
    common(s)
    s.add_argument("--name", help="branch name, with --point")
    s.add_argument("--point", type=int, default=0)
    s.add_argument("--m", type=int, help="Krylov dimension (overrides [stability] m)")
    s.add_argument("--spanwise", action="store_true",
                   help="3D strip (y_elements > 1): project out the across-flow mean and classify the modes "
                        "by spanwise wavenumber")
    s.add_argument("--span-n", type=int, default=0,
                   help="with --spanwise: Arnoldi restricted to the sector of one across-flow wavenumber n (wavelength W/n periodic): "
                        "its own folder <label>_spanwise_n<N>; a few steps give that wavelength's leading flowline modes")
    s.add_argument("--family", help="with --spanwise: FILE.npz of jobs/family_profiles.py: the Arnoldi restricted to the lowest flowline family's profile times cos / sin of each n "
                                    "(own folder <label>_spanwise_family)")
    s.add_argument("--start-family", help="with --spanwise --span-n N: FILE.npz of jobs/family_profiles.py: start the sector Arnoldi from the lowest family's profile (nearest wavenumber) times the cos of sector N; the projection stays the lateral sector only")
    s.add_argument("--family-n", help="with --family: the wavenumbers to include, e.g. 1,2,3,4,5,6,7,8 (default: those of the profile file); each uses the profile of the nearest wavenumber of the file")
    s.add_argument("--map", default="stability_map", choices=["stability_map", "map"],
                   help="map to linearise: [stability_map] (physical, default) or [map] (the one Newton "
                        "and continuation use: |mu| near 1 there means an ill-conditioned Newton system)")
    s.set_defaults(fn=cmd_stability)

    s = sub.add_parser("velocity")
    s.add_argument("config")
    s.add_argument("-v", "--verbose", action="store_true")
    s.add_argument("--state", nargs="+", help="state files (.npz)")
    s.add_argument("--name", help="branch name: its points (all, or --points)")
    s.add_argument("--points", type=int, nargs="+", help="branch point indices (default: all)")
    s.add_argument("--force", action="store_true", help="redo states that already have a _vel.npz")
    s.add_argument("--gl", choices=["contact", "frozen"], help="the grounding line as ess run --gl (default: the config's gl_mode)")
    s.add_argument("--diag", nargs="+", help="more Elmer variables to write to the _vel.npz (e.g. 'Flow Solution Loads 1')")
    s.set_defaults(fn=cmd_velocity)

    s = sub.add_parser("toy-demo")
    s.add_argument("work", nargs="?")
    s.set_defaults(fn=cmd_toy_demo)

    args = ap.parse_args(argv)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
