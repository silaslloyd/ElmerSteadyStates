#!/usr/bin/env python3
"""
Newton check of the extrapolated start (plots/extrapolation_check.py) for ONE new head position of a finished / running sweep:

  python3 jobs/gl_extrap_newton.py SWEEP_DIR --head-km 350 [--last-d-km 248.9] [--order 2] [--prepare-only]

1. The sweep's points (SWEEP_DIR/seg_*/points/state_*.npz, one per d; with --last-d-km only those with d >= it) give, as in the
   check page, the extrapolated surface and bed temperature for the head at HEAD km (patch length d = x_gl - head): at fixed x
   from the earlier points (surface: four cold values minimum, then a straight line to the head; bed temperature: two, then its
   envelope to the head, the melting value in the new patch).
2. The start state is the newest point's with Zs set to the extrapolated surface (Zb, the grounded mask, the mesh as in that point).
3. STEADY HEAT on that geometry with the extrapolated bed temperature as the Dirichlet condition on the whole grounded bed
   (`ess run --heat-only --bed temperate` with an ess_tbed table, as jobs/sia_start.py): Stokes + heat, chunks of 2 steps of 1e6 yr
   until the temperature stops changing (jobs/gl_heat_steady.cmd).
4. NEWTON on the fixed-mask problem at that d (`ess sweep --d-start-km d --d-end-km d --gl-rounds 1`: the patch mask for d, the
   grounded mask frozen; the contact check after the solve is only reported), from the heat state: the iterations and rms(F)
   are in the log ("sweep d=... it k rms(F)") and in OUT/newton/sweep.csv.
MESH. The newest point's mesh is fine only around ITS segment's heads, so a head far beyond it (e.g. 350 km when the segment's band is at 250 km)
would be solved with a coarse mesh at the head. Unless --fine 0, the extrapolated start state is therefore put on a NEW mesh with a FINE m
band (default 100 m, as the sweep's) over [head - PAD, head + PAD] km (default 10), graded to the config's own size over GRADE km
(default 10): ess setup / init / transfer, jobs/shelf_break.py (as jobs/sweep_refined.py and gl_remesh_point.py), the patch mask set again on
it; the heat solve and the Newton then run on that mesh (config <work>/refined/ex_<out folder>.toml). --fine 0: the newest point's config
(work/refined/<tag>.toml: its mesh and the sweep's map steps). Output folder
(default <work>/extrap_<sweep>_h<head>): start.npz, heat.npz, newton/. --prepare-only: only step 1-2 and the table (no Elmer).
Run it on a compute node (jobs/gl_extrap_newton.cmd).
"""
import argparse
import glob
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "plots"))
sys.path.insert(0, os.path.join(ROOT, "jobs"))
from ess.config import load_config  # noqa: E402
from ess.masks import _on  # noqa: E402
from ess.spectrum import patch_mask  # noqa: E402
from ess.statefile import find_name, load_state, save_state  # noqa: E402

LUA_TBED = ("ess_tbed=function(x) local X, T = ess_tbed_x, ess_tbed_t; local n = #X; "
            "if x <= X[1] then return T[1] end; if x >= X[n] then return T[n] end; "
            "local lo, hi = 1, n; while hi - lo > 1 do local m = math.floor((lo + hi) / 2); "
            "if X[m] <= x then lo = m else hi = m end end; "
            "return T[lo] + (T[hi] - T[lo]) * (x - X[lo]) / (X[hi] - X[lo]) end")


def run(cmd, env=None):
    print("extrap-newton: $ " + " ".join(c if len(c) < 200 else c[:60] + " ...(long)... " for c in cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True, env=env)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep_dir")
    ap.add_argument("--head-km", type=float, required=True)
    ap.add_argument("--last-d-km", type=float, help="only the points with d >= this (the page's last solved point)")
    ap.add_argument("--extra", nargs="*", default=[], help="more solved states (files or globs, e.g. earlier checks' newton/points/state_*.npz) "
                    "that enter the extrapolation only (their heads must be nearer than --head-km); the start state stays the sweep's newest point")
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--margin-km", type=float, default=2.0)
    ap.add_argument("--zs-min", type=int, default=4)
    ap.add_argument("--chunks", type=int, default=20, help="heat solve: at most this many chunks")
    ap.add_argument("--heat-tol", type=float, default=1e-4)
    ap.add_argument("--fine", type=float, default=100.0, help="resolution (m) of the new mesh's band at the head; 0: keep the newest point's mesh")
    ap.add_argument("--pad-km", type=float, default=10.0, help="the band's extent either side of the head (km)")
    ap.add_argument("--grade-km", type=float, default=10.0, help="grading length to the config's own resolution (km)")
    ap.add_argument("--shelf-break", default="--strip-divide-r-km 1520.8 --r-break-km 450 --factor 30 --width-km 10")
    ap.add_argument("--out-dir")
    ap.add_argument("--prepare-only", action="store_true")
    a = ap.parse_args()
    import extrapolation_check as E

    # 1. the points, one per d (the first found), newest = smallest d
    by_d = {}
    for p in sorted(glob.glob(os.path.join(a.sweep_dir, "seg_*", "points", "state_*.npz"))):
        with np.load(p) as z:
            if "meta::sweep_d" not in z.files:
                continue
            d = float(z["meta::sweep_d"]) / 1e3
        if a.last_d_km is not None and d < a.last_d_km - 0.05:
            continue
        by_d.setdefault(round(d * 10), (d, p))
    if len(by_d) < 4:
        sys.exit(f"{a.sweep_dir}: {len(by_d)} sweep point(s) found (need 4 or more)")
    items = [by_d[k] for k in sorted(by_d, reverse=True)]
    last_d, last_path = items[-1]
    ex_items = []
    for pat in a.extra:
        for p in sorted(glob.glob(pat)):
            with np.load(p) as z:
                if "meta::sweep_d" in z.files:
                    ex_items.append((float(z["meta::sweep_d"]) / 1e3, p))
    pts = E.profiles([p for _, p in sorted(items + ex_items, key=lambda t: -t[0])])
    print(f"extrap-newton: {len(items)} points, d = {items[0][0]:g} .. {last_d:g} km; newest {last_path}"
          + (f"; plus {len(ex_items)} extra state(s), d = {min(d for d, _ in ex_items):g} .. {max(d for d, _ in ex_items):g} km" if ex_items else ""), flush=True)
    isw = min(range(len(pts)), key=lambda i: abs(pts[i][0] - last_d))          # the sweep's newest point among the profiles: the grids and the grounding line are its
    xgl = pts[isw][0] + pts[isw][1]
    d_new = xgl - a.head_km
    d_near = pts[-1][0]                                                         # the nearest head of all the inputs
    if d_new >= d_near - 0.05 or d_new <= 0:
        sys.exit(f"head {a.head_km:g} km: d = {d_new:g} km is not beyond the newest input (d = {d_near:g} km) / not positive")
    x_z, x_t = np.sort(pts[isw][2][0]), np.sort(pts[isw][3][0])
    pred = E.predict(pts[::-1], x_z, x_t, d_new, a.head_km, [a.order], a.margin_km, a.zs_min)
    zs_p, tb_p = pred["Zs"][f"o{a.order}"], pred["Tb"][f"o{a.order}"]
    print(f"extrap-newton: head {a.head_km:g} km, d = {d_new:g} km (grounding line {xgl:.2f} km): surface extrapolated from the data "
          f"upstream of x = {pred['Zs'].get('x_a', float('nan')):.1f} km, bed temperature upstream of {pred['Tb'].get('x_a', float('nan')):.1f} km; "
          f"max change of Zs {np.max(np.abs(zs_p - pred['Zs']['previous'])):.1f} m", flush=True)
    tag = os.path.basename(os.path.dirname(os.path.dirname(last_path)))
    if not tag.startswith("seg_"):
        sys.exit(f"{last_path}: not in a seg_<tag>/points folder")
    work = os.path.dirname(os.path.abspath(a.sweep_dir.rstrip("/")))          # <work>/sweep_<OUT>/ -> <work>
    cfg = os.path.join(work, "refined", tag[4:] + ".toml")
    if not os.path.exists(cfg):
        sys.exit(f"no segment config {cfg}")
    out = a.out_dir or os.path.join(work, f"extrap_{os.path.basename(a.sweep_dir.rstrip('/'))}_h{a.head_km:g}")
    os.makedirs(out, exist_ok=True)

    # 2. the start state: the newest point's with the extrapolated Zs and the patch mask for d_new
    s = load_state(last_path)
    allc = {**s.diag, **s.frozen}
    cx = allc[find_name(allc, "coordinate 1")]
    sl = s.layout.slices()
    bz = next(b for b in s.layout.blocks if b.name.lower() == "zs")
    x_new = np.asarray(s.x, float).copy()
    xn = _on(*cx, bz.gids) / 1e3
    x_new[sl[bz.name]] = np.interp(xn, x_z, zs_p)
    frozen = dict(s.frozen)
    kct = find_name(frozen, "ColdTempMask")
    g_ct, ct, xg = patch_mask(frozen, s.diag, d_new * 1e3)
    frozen[kct] = (g_ct, ct)
    start = os.path.join(out, "start.npz" if a.fine <= 0 else "start_oldmesh.npz")
    save_state(start, s.layout, x_new, s.p, frozen, s.diag, sweep_d=d_new * 1e3, x_gl=xg, extrapolated=1,
               extrap_head_km=a.head_km)
    print(f"extrap-newton: start state {start} (Zs {np.min(x_new[sl[bz.name]] - s.x[sl[bz.name]]):+.1f} .. "
          f"{np.max(x_new[sl[bz.name]] - s.x[sl[bz.name]]):+.1f} m from the newest point's; patch mask d = {d_new:g} km)", flush=True)

    # 3. the bed Dirichlet table: the cold-side envelope upstream of the head, the latest values downstream (melting), the jump over 2 m
    h_m = a.head_km * 1e3
    cold, warm = x_t < a.head_km, x_t >= a.head_km
    grid = np.unique(np.r_[np.arange(0.0, x_t.max() * 1e3 + 1.0, 500.0), h_m - 1.0, h_m + 1.0])
    gk = grid / 1e3
    tt = np.where(grid < h_m, np.interp(gk, x_t[cold], tb_p[cold]), np.interp(gk, x_t[warm], tb_p[warm]))
    print(f"extrap-newton: bed Dirichlet table of {len(grid)} points ({tt.min():.3f} .. {tt.max():.3f} K), "
          f"{np.interp(h_m - 1.0, grid, tt):.3f} K just upstream of the head, {np.interp(h_m + 1.0, grid, tt):.3f} K at it", flush=True)
    np.savez(os.path.join(out, "tbed_table.npz"), x=grid, T=tt)
    if a.prepare_only:
        print("extrap-newton: --prepare-only: done")
        return
    py = sys.executable
    cfg_run = cfg
    if a.fine > 0:
        # 3a. the new mesh: a FINE m band at the head, the extrapolated state transferred onto it, the patch mask set on it again
        from sweep_refined import banded_points, write_config
        c0 = load_config(cfg)
        base = c0["case"]["res_points"]
        front_km = float(c0["case"].get("front_km", base[-1][0]))
        name = "x_" + os.path.basename(out.rstrip("/")).replace("extrap_sweep_", "")   # short: Elmer reads only 128 characters of the mesh path
        pts_m = banded_points(base, a.head_km - a.pad_km, a.head_km + a.pad_km, a.fine, a.grade_km, front_km)
        cfg_run = os.path.join(work, "refined", name + ".toml")
        write_config(cfg, cfg_run, pts_m, "{work}/" + name)
        mdir = os.path.join(work, name)
        if len(os.path.abspath(mdir)) + len("/footprint") > 128:      # Elmer reads only 128 characters of the mesh path: fail now, not after the setup
            sys.exit(f"mesh path {os.path.abspath(mdir)}/footprint is longer than 128 characters: use a shorter OUT")
        print(f"extrap-newton: new mesh {mdir}: {a.fine:g} m band over [{a.head_km - a.pad_km:g}, {a.head_km + a.pad_km:g}] km, "
              f"graded over {a.grade_km:g} km; res_points {pts_m}; config {cfg_run}", flush=True)
        st0, st1, st2 = (os.path.join(mdir, f) for f in ("state0.npz", "start0.npz", "start1.npz"))
        if not os.path.exists(st0):
            run([py, "-u", "-m", "ess", "setup", cfg_run])
            run([py, "-u", "-m", "ess", "init", cfg_run, "--out", st0])
        if not os.path.exists(st1):
            run([py, "-u", "-m", "ess", "transfer", cfg_run, "--state", st0, "--from", start, "--out", st1])
        if not os.path.exists(st2):
            run([py, "jobs/shelf_break.py", st1, st2] + a.shelf_break.split() + ["--force"])
        s2 = load_state(st2)
        fz2 = dict(s2.frozen)
        try:
            g2, ct2, xg2 = patch_mask(fz2, s2.diag, d_new * 1e3)
        except Exception as e:                   # noqa: BLE001
            sys.exit(f"the patch mask on the new mesh ({st2}): {e!r}; frozen {sorted(fz2)}, diag {sorted(s2.diag)}")
        fz2[find_name(fz2, "ColdTempMask")] = (g2, ct2)
        start = os.path.join(out, "start.npz")
        save_state(start, s2.layout, s2.x, s2.p, fz2, s2.diag, sweep_d=d_new * 1e3, x_gl=xg2, extrapolated=1, extrap_head_km=a.head_km)
        print(f"extrap-newton: start state on the new mesh {start} (grounding line {xg2 / 1e3:.2f} km, patch d = {d_new:g} km)", flush=True)
    lua = ["--lua", "ess_tbed_x={" + ",".join(f"{v:.1f}" for v in grid) + "}",
           "--lua", "ess_tbed_t={" + ",".join(f"{v:.5f}" for v in tt) + "}", "--lua", LUA_TBED]

    # 3b. steady heat on that geometry, the whole grounded bed Dirichlet at the extrapolated bed temperature
    heat = os.path.join(out, "heat.npz")
    env = dict(os.environ, ESS_SEA_SPRING_DT=os.environ.get("ESS_SEA_SPRING_DT", "50"))
    run([py, "-u", "-m", "ess", "run", cfg_run, "--state", start, "--heat-only", "--gl", "frozen", "--bed", "temperate", "--no-remask",
         "--chunks", str(a.chunks), "--steps", "2", "--dt", "1e6", "--until-tol", f"{a.heat_tol:g}", "--out", heat] + lua, env=env)

    # 4. Newton on the fixed-mask problem at d_new from the heat state
    env = {k: v for k, v in os.environ.items() if k != "ESS_SEA_SPRING_DT"}
    nd = os.path.join(out, "newton")
    run([py, "-u", "-m", "ess", "sweep", cfg_run, "--state", heat, "--d-start-km", f"{d_new:g}", "--d-end-km", f"{d_new:g}",
         "--gl-rounds", "1", "--out", nd], env=env)
    import csv
    rows = list(csv.DictReader(open(os.path.join(nd, "sweep.csv"))))
    r = rows[-1] if rows else {}
    print(f"extrap-newton: RESULT head {a.head_km:g} km (d = {d_new:g} km): converged {r.get('converged')}, "
          f"{r.get('newton_its')} Newton iterations, rms(F) {r.get('rms_F')}, consistent {r.get('consistent')}", flush=True)


if __name__ == "__main__":
    main()
