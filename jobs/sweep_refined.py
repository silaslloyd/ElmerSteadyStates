#!/usr/bin/env python3
"""The marine bed sweep (ess sweep) with the mesh refined at the cold/temperate margin: the patch head moves
downstream as d shrinks, so the sweep runs in SEGMENTS, each on its own mesh with a fine band around the heads it covers.

Segment k starts from the last converged state (of the previous segment, or of a coarse sweep), at its length d0 and
head h0 = x_gl - d0, and covers the lengths d0 .. d0 - SPAN (heads h0 .. h0 + SPAN). Its mesh is the base config's
res_points with the element size min(base, band), the band FINE m over [h0 - PAD, h0 + SPAN + PAD] graded linearly back
to the base size over GRADE on each side. For each segment:

    1. config  <work>/refined/m<h0 in km>.toml: the base config, [case] res_points the banded ones,
               [paths] case_dir "{work}/m<h0>" (the runs and the cache stay in the base work dir)
    2. ess setup, ess init, ess transfer --from the last converged state, jobs/shelf_break.py (the bed as the base
       pipeline's, jobs/flowline_coarse_newton.cmd: transfer keeps the target's own bed)
    3. ess sweep --d-start-km d0 --d-end-km d0 - SPAN on it (d0 itself solved again first: the transferred state
       converged on the refined mesh), out <work>/sweep_refined/seg_<h0>/ (sweep.csv, points/)

The next segment starts from this one's last converged point. A segment whose sweep stopped before its end (Newton
failed at the smallest step) ends the run. Rerunning resumes: finished segments are skipped, an unfinished one resumed
(ess sweep resumes after its last converged row), steps already done (config, mesh, start states) not redone.

    python3 jobs/sweep_refined.py CONFIG --from-sweep DIR | --from-state STATE.npz --d-km D
                                  [--d-end-km 0] [--span-km 50] [--pad-km 10] [--grade-km 10] [--fine 250]
                                  [--step-frac 0.2] [--step-min-km 1] [--step-max-km 25] [--gl-rounds 6] [--maxit N]
                                  [--predictor none|secant] [--dry-run]

--from-sweep: the last converged row of DIR/sweep.csv (a coarse sweep's folder, e.g.
work/flowline_rect_coarse/sweep_p268.15_down) and its state. --dry-run: the segments' meshes only (res_points printed,
nothing run).
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ess.config import load_config  # noqa: E402
from ess.spectrum import gl_position  # noqa: E402
from ess.statefile import load_state  # noqa: E402


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} refined: {msg}", flush=True)


def run(cmd):
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def banded_points(base, a, b, fine, grade, front_km):
    """res_points (km, m) with the size min(base, band): the band `fine` over [a, b] km, graded linearly to the base
    size over `grade` km each side"""
    bx = np.array([p[0] for p in base], float)
    bh = np.array([p[1] for p in base], float)
    base_h = lambda x: float(np.interp(x, bx, bh))
    a0, b1 = max(a - grade, 0.0), min(b + grade, front_km)

    def band(x):
        if a <= x <= b:
            return fine
        if a0 < x < a:
            return fine + (base_h(a0) - fine) * (a - x) / (a - a0)
        if b < x < b1:
            return fine + (base_h(b1) - fine) * (x - b) / (b1 - b)
        return np.inf
    xs = sorted(set([float(v) for v in bx] + [a0, max(a, 0.0), min(b, front_km), b1]))
    pts = []
    for x in xs:
        h = min(base_h(x), band(x))
        if pts and x - pts[-1][0] < 1e-3:
            pts[-1] = [pts[-1][0], min(pts[-1][1], h)]
        else:
            pts.append([x, h])
    return [[round(x, 3), round(h, 1)] for x, h in pts]


def write_config(base_path, out_path, pts, case_dir, lua=None, map_steps=None):
    text = open(base_path).read()
    if map_steps:                                # Newton's map: n_steps x dt (the horizon), [map] only
        m = re.search(r"^\[map\]\s*$(.*?)(?=^\[|\Z)", text, flags=re.M | re.S)
        body, n = re.subn(r"^n_steps\s*=.*$", f"n_steps = {int(map_steps)}", m.group(1), count=1, flags=re.M)
        if n != 1:
            raise SystemExit("write_config: no n_steps in [map]")
        text = text[:m.start(1)] + body + text[m.end(1):]
    for k, v in (lua or {}).items():            # [lua] assignments (e.g. dT, the subtemperate sliding's width, K)
        text, n = re.subn(rf"^{re.escape(k)}\s*=.*$", f"{k} = {v}", text, count=1, flags=re.M)
        if n == 0:
            text, n = re.subn(r"^\[lua\]\s*$", lambda m: f"[lua]\n{k} = {v}", text, count=1, flags=re.M)
            if n != 1:
                text += f"\n[lua]\n{k} = {v}\n"
    rp = "res_points = [" + ", ".join(f"[{x:g}, {h:g}]" for x, h in pts) + "]   # sweep_refined.py: the margin band"
    text, n = re.subn(r"^res_points\s*=.*$", lambda m: rp, text, count=1, flags=re.M)
    if n != 1:
        raise SystemExit(f"{base_path}: no res_points line")
    cd = f'case_dir = "{case_dir}"                # sweep_refined.py: this segment\'s mesh'
    text, n = re.subn(r"^case_dir\s*=.*$", lambda m: cd, text, count=1, flags=re.M)
    if n != 1:
        text, n = re.subn(r"^\[paths\]\s*$", lambda m: "[paths]\n" + cd, text, count=1, flags=re.M)
        if n != 1:
            raise SystemExit(f"{base_path}: no [paths] section")
    with open(out_path, "w") as f:
        f.write(f"# generated by jobs/sweep_refined.py from {os.path.relpath(base_path, ROOT)}\n" + text)


def converged(folder):
    """the converged (d km, state path) of a sweep folder, in order"""
    f = os.path.join(folder, "sweep.csv")
    if not os.path.exists(f):
        return []
    rows = list(csv.DictReader(open(f)))
    return [(float(r["d_km"]), os.path.join(folder, "points", f"state_{int(round(float(r['d_km']) * 10)):05d}.npz"))
            for r in rows if str(r.get("converged")) == "1"]


def last_consistent(folder):
    """the 'consistent' flag (\"1\" / \"0\") of the last converged row of a sweep folder, or None"""
    f = os.path.join(folder, "sweep.csv")
    if not os.path.exists(f):
        return None
    rows = [r for r in csv.DictReader(open(f)) if str(r.get("converged")) == "1"]
    v = str(rows[-1].get("consistent", "")).strip() if rows else ""
    return v if v in ("0", "1") else None


def consistency_changed(folder, start_cons):
    """True when the consistency flag changes along a sweep folder's converged rows (from the start state's, if given): the boundary is bracketed (and bisected)"""
    f = os.path.join(folder, "sweep.csv")
    if not os.path.exists(f):
        return False
    flags = [str(r.get("consistent", "")).strip() for r in csv.DictReader(open(f)) if str(r.get("converged")) == "1"]
    flags = ([str(start_cons)] if start_cons in ("0", "1") else []) + [v for v in flags if v in ("0", "1")]
    return any(a != b for a, b in zip(flags, flags[1:]))


def last_converged(folder):
    c = converged(folder)
    return (c[-1] if c else None), c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--from-sweep")
    ap.add_argument("--from-state")
    ap.add_argument("--d-km", type=float)
    ap.add_argument("--d-end-km", type=float, default=0.0)
    ap.add_argument("--span-km", type=float, default=50.0)
    ap.add_argument("--pad-km", type=float, default=10.0)
    ap.add_argument("--grade-km", type=float, default=10.0)
    ap.add_argument("--fine", type=float, default=250.0)
    ap.add_argument("--step-frac", type=float, default=0.2)
    ap.add_argument("--step-min-km", type=float, default=1.0)
    ap.add_argument("--step-max-km", type=float, default=25.0)
    ap.add_argument("--gl-rounds", type=int, default=6)
    ap.add_argument("--maxit", type=int)
    ap.add_argument("--bisect-spawn", action="store_true", help="ess sweep: each bisection as a job of its own")
    ap.add_argument("--newton-its-max", type=int, default=0, help="ess sweep: more Newton iterations than this halve the next steps")
    ap.add_argument("--step-floor-km", type=float, default=0.0, help="ess sweep: the smallest step of the halvings (km)")
    ap.add_argument("--bisect-km", type=float, default=0.0,
                    help="ess sweep: bisect where the consistency of the steady state changes, down to this length (km)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--predictor", choices=["none", "secant"], default="none",
                    help="secant: each Newton from the linear extrapolation of the last two converged points (the "
                         "point before a segment's start carried over onto its mesh)")
    ap.add_argument("--prev-state", help="with --from-state: the converged point before it (the secant's second "
                                         "point for the first new point)")
    ap.add_argument("--out-root", default="sweep_refined",
                    help="the segments' folder under the work dir (another name: a branch run beside the main sweep)")
    ap.add_argument("--tag-prefix", default="m",
                    help="the segments' tag prefix (configs <work>/refined/<tag>.toml, meshes <work>/<tag>/): another "
                         "prefix keeps a branch's meshes apart from the main sweep's")
    ap.add_argument("--shelf-break", default="--strip-divide-r-km 1520.8 --r-break-km 450 --factor 30 --width-km 10",
                    help="jobs/shelf_break.py's arguments (as jobs/flowline_coarse_newton.cmd)")
    ap.add_argument("--lua", action="append", default=[], metavar="NAME=VALUE",
                    help="a [lua] assignment in every segment's config (e.g. dT=0.3: the subtemperate sliding's width "
                         "gamma in K, 0.15 in the base parameters)")
    ap.add_argument("--lua-ramp", metavar="NAME=V1,V2,..",
                    help="before the first segment, at the start's d: Newton at each value in turn (the last the --lua "
                         "one), each from the one before (e.g. dT=0.2,0.25 then --lua dT=0.3)")
    ap.add_argument("--stop-on-change", action="store_true",
                    help="stop at the first change of consistency (once bisected): the rest of the sweep is not needed (the margin trackers)")
    ap.add_argument("--start-consistent", choices=["0", "1"],
                    help="the consistency of the start state (1 consistent): a change from it to the first point is bisected too")
    ap.add_argument("--map-steps", type=int,
                    help="Newton's map: this many steps of [map] dt (the horizon n_steps x dt; the steady states are "
                         "the same, an unstable mode's growth over the map is not)")
    a = ap.parse_args()
    lua = dict(s.split("=", 1) for s in a.lua)
    cfg = load_config(a.config)
    work = cfg["_work"]
    c = cfg["case"]
    base = c["res_points"]
    front_km = float(c.get("front_km", base[-1][0]))
    prev = None                                  # the converged point before src (the secant's second point)
    if a.from_sweep:
        got, allc = last_converged(a.from_sweep)
        if got is None:
            raise SystemExit(f"{a.from_sweep}: no converged row in sweep.csv")
        d0, src = got
        prev = allc[-2][1] if len(allc) > 1 else None
    else:
        if not (a.from_state and a.d_km is not None):
            raise SystemExit("give --from-sweep DIR, or --from-state STATE.npz with --d-km D")
        d0, src = a.d_km, a.from_state
        prev = a.prev_state
    os.makedirs(os.path.join(work, "refined"), exist_ok=True)
    seg_root = os.path.join(work, a.out_root)
    os.makedirs(seg_root, exist_ok=True)
    py = sys.executable
    ramp_start = None                            # (mesh tag, state): the first segment starts from the ramp's end
    if a.lua_ramp and lua:
        rk, rv = a.lua_ramp.split("=", 1)
        s = load_state(src)
        xgl = gl_position(s.frozen, s.diag) / 1e3
        h0 = xgl - d0
        tag = f"{a.tag_prefix}{int(round(h0)):04d}"
        d1 = max(d0 - a.span_km, a.d_end_km)
        pts = banded_points(base, h0 - a.pad_km, h0 + (d0 - d1) + a.pad_km, a.fine, a.grade_km, front_km)
        mdir = os.path.join(work, tag)
        st0, st1, st2 = (os.path.join(mdir, f) for f in ("state0.npz", "start0.npz", "start.npz"))
        cfgs = []
        for v in rv.split(",") + [lua.get(rk)]:
            cf = os.path.join(work, "refined", f"{tag}_{rk}{v}.toml")
            write_config(a.config, cf, pts, "{work}/" + tag, {**lua, rk: v}, a.map_steps)
            cfgs.append((v, cf))
        if not os.path.exists(st0):
            run([py, "-u", "-m", "ess", "setup", cfgs[0][1]])
            run([py, "-u", "-m", "ess", "init", cfgs[0][1], "--out", st0])
        if not os.path.exists(st1):
            run([py, "-u", "-m", "ess", "transfer", cfgs[0][1], "--state", st0, "--from", src, "--out", st1])
        if not os.path.exists(st2):
            run([py, "jobs/shelf_break.py", st1, st2] + a.shelf_break.split() + ["--force"])
        cur = st2
        for v, cf in cfgs:
            rdir = os.path.join(seg_root, f"ramp_{rk}{v}")
            got, _ = last_converged(rdir)
            if got is None:
                log(f"ramp: {rk} = {v} at d = {d0:g} km")
                run([py, "-u", "-m", "ess", "sweep", cf, "--state", cur, "--d-start-km", f"{d0:g}", "--d-end-km",
                     f"{d0:g}", "--gl-rounds", str(a.gl_rounds), "--out", rdir]
                    + (["--maxit", str(a.maxit)] if a.maxit else []))
                got, _ = last_converged(rdir)
                if got is None:
                    log(f"ramp: {rk} = {v} did not converge: stopping")
                    sys.exit(1)
            cur = got[1]
        src, prev, ramp_start = cur, None, (tag, cur)
        log(f"ramp done: {rk} = {lua.get(rk)} at d = {d0:g} km ({os.path.relpath(src, ROOT)})")
    prev_cons = a.start_consistent               # the consistency of the last converged point (the next segment's start); the first segment's: given
    sgn = -1.0 if a.d_end_km < d0 else 1.0       # either direction: d down (the head inland) or up (towards the GL)
    while (a.d_end_km - d0) * sgn > 1e-6:
        s = load_state(src)
        xgl = gl_position(s.frozen, s.diag) / 1e3
        h0 = xgl - d0
        tag = f"{a.tag_prefix}{int(round(h0)):04d}"
        d1 = max(d0 - a.span_km, a.d_end_km) if sgn < 0 else min(d0 + a.span_km, a.d_end_km)
        hlo, hhi = min(h0, xgl - d1), max(h0, xgl - d1)      # the heads this segment covers
        seg = os.path.join(seg_root, f"seg_{tag}")
        got, allc = last_converged(seg)
        if got is not None and abs(got[0] - d1) < 1e-6:
            log(f"segment {tag} (d {d0:g} -> {d1:g} km) done already")
            prev = allc[-2][1] if len(allc) > 1 else src
            d0, src = got
            if a.stop_on_change and consistency_changed(seg, prev_cons):
                log(f"segment {tag}: the consistency changes in it: stopping (--stop-on-change)")
                break
            prev_cons = last_consistent(seg)
            continue
        pts = banded_points(base, hlo - a.pad_km, hhi + a.pad_km, a.fine, a.grade_km, front_km)
        log(f"segment {tag}: from {os.path.relpath(src, ROOT)} (d {d0:g} km, grounding line {xgl:.2f} km, head "
            f"{h0:.2f} km) to d {d1:g} km (head {xgl - d1:.2f} km); band {a.fine:g} m over {hlo - a.pad_km:.1f} .. "
            f"{hhi + a.pad_km:.1f} km; res_points {pts}")
        cfgf = os.path.join(work, "refined", f"{tag}.toml")
        mdir = os.path.join(work, tag)
        if a.dry_run:
            d0, src = d1, src            # (the segments' meshes only: the next head assumed at h0 + span)
            continue
        write_config(a.config, cfgf, pts, "{work}/" + tag, lua, a.map_steps)
        st0, st1, st2 = (os.path.join(mdir, f) for f in ("state0.npz", "start0.npz", "start.npz"))
        if not os.path.exists(st0):
            run([py, "-u", "-m", "ess", "setup", cfgf])
            run([py, "-u", "-m", "ess", "init", cfgf, "--out", st0])
        if not os.path.exists(st1):
            run([py, "-u", "-m", "ess", "transfer", cfgf, "--state", st0, "--from", src, "--out", st1])
        if not os.path.exists(st2):
            run([py, "jobs/shelf_break.py", st1, st2] + a.shelf_break.split() + ["--force"])
        st_in = ramp_start[1] if ramp_start and ramp_start[0] == tag else st2
        cmd = [py, "-u", "-m", "ess", "sweep", cfgf, "--state", st_in, "--d-start-km", f"{d0:g}", "--d-end-km",
               f"{d1:g}", "--step-frac", f"{a.step_frac:g}", "--step-min-km", f"{a.step_min_km:g}", "--step-max-km",
               f"{a.step_max_km:g}", "--gl-rounds", str(a.gl_rounds), "--out", seg]
        if a.maxit:
            cmd += ["--maxit", str(a.maxit)]
        if a.bisect_spawn:
            cmd += ["--bisect-spawn"]
        if prev_cons is not None:                # the previous segment's last point: a change to this one's first is bisected
            cmd += ["--start-consistent", prev_cons]
        if a.stop_on_change:
            cmd += ["--stop-on-change"]
        cmd += ["--newton-its-max", str(a.newton_its_max), "--step-floor-km", f"{a.step_floor_km:g}",
                "--bisect-km", f"{a.bisect_km:g}"]
        if a.predictor == "secant":
            cmd += ["--predictor", "secant"] + (["--prev-state", prev] if prev else [])
        run(cmd)
        got, allc = last_converged(seg)
        if a.stop_on_change and got is not None and consistency_changed(seg, prev_cons):
            log(f"segment {tag}: the first change of consistency found (bisected): stopping, the points beyond are not needed")
            break
        if got is None or abs(got[0] - d1) > 1e-6:
            log(f"segment {tag} stopped before its end (last converged d {got[0] if got else 'none'} km): stopping")
            sys.exit(1)
        prev = allc[-2][1] if len(allc) > 1 else src
        d0, src = got
        prev_cons = last_consistent(seg)
    log(f"done: d {a.d_end_km:g} km reached")


if __name__ == "__main__":
    main()
