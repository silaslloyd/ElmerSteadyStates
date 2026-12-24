#!/usr/bin/env python3
"""
The VTU output of one long Elmer run (ESS_VTU_EVERY / jobs VTU_EVERY=N: base_t*.pvtu and surface_t*.pvtu every N
steps, one piece per rank) packed into ONE small file for plots/plot_state_3d.py: the surface and the base of every
output step, nodes shared between partitions once, in the same (x, y) order in every frame, float32.

    python3 plots/vtu_frames.py RUNDIR [OUT.npz] [--t0 YEARS] [--tmin YEARS] [--tmax YEARS] [--every N | --every-yr Y | --last]
        (default OUT: RUNDIR/../<run dir name>_frames.npz; --t0: added to the times, e.g. a run continued from a
        checkpoint at year 1000; --tmin / --tmax: only the frames from / up to that time (after --t0), e.g. to join two runs;
        --last: only the newest output; --every N: every N-th output (and the last); --every-yr Y: the first, then outputs at multiples of Y yr, and
        the last: a smaller file for long runs)
    python3 plots/plot_state_3d.py OUT.npz [--full ...]    (on the Mac: one frame per output step on the slider)

Re-running it adds the steps written since. Each output is read from the VTU pieces once and kept in
<run dir>/frames_cache/ (uncompressed); later packs read only the new outputs. --uncompressed: OUT without compression
(writing it is then fast; the file larger). The time of frame k is
k * N * dt, N and dt from the run's run.sif (Exec Intervals of the "vtu base" solver, Timestep Sizes).
Fields: x, y, z (the surface / base elevation), velocity (vx, vy, vz), temperature; on the base also the grounded
mask and the bedrock, and when the run wrote them ColdTempMask, Water Sheet Thickness, Melt Rate (THERMAL=nowater)
and CFL, Step Change (STEP_CHECK=1).
"""
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plot_state_3d import read_vtu, vtu_steps  # noqa: E402

EXTRA = {"coldtempmask": "ct", "water sheet thickness": "hw", "melt rate": "melt", "cfl": "cfl", "step change": "dz",
         "stokes residual": "rs", "heat residual": "rh",
         "groundedmask": "mask", "bedrock": "bed", "temperature": "T",
         "phi0 output": "phi0", "effective pressure output": "N", "hydraulic conductivity output": "K",
         "zb": "zbv"}   # the Zb variable itself (the base's z is the mesh coordinate; plots/float_check.py compares)   # the sheet's potential (MPa): its flow lines


def conductivity(N, m, rundir):
    """the sheet's conductivity at the base nodes, for runs whose VTUs lack Hydraulic Conductivity Output: Lua
    conductivity(N, m) of elmer/ess_hydro.lua on the run's own Effective Pressure Output and Melt Rate (exact for these
    runs: Source = 0, so Melt Rate is the getmeltrate the conductivity keyword uses),
        K = D0 (sp(N)^-k0 - sp(N(0))^-k0) g(m),  sp(x) = log(1 + exp(10 x))/10,
        g = 1 (m >= 0 or ess_mc = 0), (1 - (-m/ess_mc))^2 for -m < ess_mc, 0 beyond (the sealing law, ESS_SHEET_MELT_K)
    with D0, k0, N0, hr, eps, Source from elmer/ess_hydro.lua and ess_mc, ess_N_hr_over_h from the run's parameters.lua
    (parameters.lua wins). N(0) as the Lua N(0, 0, N0, hr) (no melt). None if a constant is missing or Source != 0."""
    def consts(path):
        v = {}
        try:
            for ln in open(path):
                mm = re.match(r"^\s*(D0|k0|N0|hr|Source|ess_mc|ess_N_hr_over_h)\s*=\s*([-+0-9.eE/]+)\s*(--.*)?$", ln)
                if mm:
                    v[mm.group(1)] = float(eval(mm.group(2), {"__builtins__": {}}))
        except OSError:
            pass
        return v
    c = consts(os.path.join(os.path.dirname(HERE), "elmer", "ess_hydro.lua"))
    c.update(consts(os.path.join(rundir, "parameters.lua")))
    if not all(k in c for k in ("D0", "k0", "N0", "hr")) or c.get("Source", 0.0) != 0.0:
        print("  no sheet conductivity: constants missing or Source != 0")
        return None
    sp = lambda x: np.logaddexp(0.0, 10.0 * np.asarray(x, float)) / 10.0
    eps = 0.001
    N_0 = c["N0"] * c["hr"] / eps if c.get("ess_N_hr_over_h", 0) == 1 else c["N0"] * c["hr"] / eps + 0.01
    K = c["D0"] * (sp(N) ** (-c["k0"]) - sp(N_0) ** (-c["k0"]))
    mc = c.get("ess_mc", 0.0)
    if mc > 0:
        r = np.clip(-np.asarray(m, float) / mc, 0.0, None)
        K = K * np.where(r >= 1, 0.0, (1 - r) ** 2)
    print(f"  sheet conductivity from N and the melt rate (D0 {c['D0']:g}, k0 {c['k0']:.4g}, ess_mc {mc:g})")
    return K


def run_timing(rundir):
    """(output interval in steps, dt in years) from the run's sif"""
    sif = open(os.path.join(rundir, "run.sif")).read()
    m = re.search(r'Exec Intervals\(\d+\)\s*=\s*Integer\s+(\d+)[^\n]*\n(\s*Exec Intervals Offset[^=]*=\s*Integer\s+(\d+)'
                  r'[^\n]*\n)?\s*Equation = "vtu base"', sif)
    every = int(m.group(1)) if m else 1
    # Elmer writes at the steps t with MOD(t - 1 - offset, N) = 0: output k at step offset + 1 + (k - 1) N (offset N - 1:
    # k N; a run continuing a longer one after a remesh: the offset that keeps the whole run's multiples of N; no
    # offset, older runs: (k - 1) N + 1)
    offset = int(m.group(3)) if (m and m.group(3)) else 0
    m = re.search(r"Timestep Sizes(?:\(\d+\))?\s*=\s*(?:Real\s*)?([-+0-9.eE]+)", sif)
    dt = float(m.group(1)) if m else 1.0
    return every, dt, offset


def output_steps(rundir):
    """the time steps at which the run wrote its VTUs, in order (None: the uniform rule of run_timing applies): from
    the vtu base solver's Exec Intervals / Offset per timestep interval, as Elmer applies them (global step t is
    written when MOD(t - 1 - offset_i, every_i) = 0 in its timestep interval i); for runs with several timestep
    intervals (ESS_VTU_FIRST: every F for the first N0 steps, then every N)"""
    sif = open(os.path.join(rundir, "run.sif")).read()
    m = re.search(r"Timestep Intervals\((\d+)\)\s*=\s*Integer\s+([\d\s]+?)\n", sif)
    if m:
        counts = [int(v) for v in m.group(2).split()]
    else:
        # one timestep interval ("Timestep Intervals = N"): the uniform rule, unless elmer_overrides.txt changed the
        # vtu interval in this run (then the schedule from the overrides)
        m1 = re.search(r"Timestep Intervals\s*=\s*(?:Integer\s+)?(\d+)", sif)
        if not m1 or _override_vtu(rundir) == (None, None):
            return None
        counts = [int(m1.group(1))]
    m = re.search(r'Exec Intervals\(\d+\)\s*=\s*Integer\s+([\d\s]+?)\s*(?:!.*)?\n\s*Exec Intervals Offset\(\d+\)\s*='
                  r'\s*Integer\s+([\d\s]+?)\s*(?:!.*)?\n\s*Equation = "vtu base"', sif)
    if not m:
        return None
    ex = [int(v) for v in m.group(1).split()]
    off = [int(v) for v in m.group(2).split()]
    ex2, off2 = _override_vtu(rundir)          # elmer_overrides.txt: applied at the end of step 1, so from step 2
    out, t = [], 0
    for i, c in enumerate(counts):
        for _ in range(c):
            t += 1
            e_ = ex2[min(i, len(ex2) - 1)] if (ex2 and t >= 2) else ex[i]
            o_ = off2[min(i, len(off2) - 1)] if (off2 and t >= 2) else off[i]
            if e_ > 0 and (t - 1 - o_) % e_ == 0:
                out.append(t)
    return out


def _override_vtu(rundir):
    """the vtu base solver's Exec Intervals / Offset as elmer_overrides.txt set them in this run (RemeshTrigger logs
    each line it applied, at the end of step 1), or (None, None)"""
    import subprocess
    log = os.path.join(rundir, "elmer.log")
    if not os.path.exists(log):
        return None, None
    try:
        r = subprocess.run(["grep", "-m", "50", "ESS overrides", log], capture_output=True, text=True, timeout=60)
    except Exception:
        return None, None
    ex2 = off2 = None
    for ln in r.stdout.splitlines():
        mm = re.search(r'applied: vtu base\s*:\s*Exec Intervals( Offset)?\s*=\s*Integer(?:Array)?\s+([\d\s]+)', ln,
                       re.I)
        if mm:
            v = [int(a) for a in mm.group(2).split()]
            if mm.group(1):
                off2 = v
            else:
                ex2 = v
    return ex2, off2


def surface(path):
    """one surface (a .pvtu): nodes once, sorted by (x, y); {x, y, z, vx, vy, vz, extras}"""
    X, D = read_vtu(path)
    if not len(X):
        return None
    key = np.c_[np.round(X[:, 0], 0), np.round(X[:, 1], 0)]
    _, first = np.unique(key, axis=0, return_index=True)       # sorted by (x, y), shared nodes once
    out = dict(x=X[first, 0], y=X[first, 1], z=X[first, 2])
    u = D.get("velocity")
    if u is not None:
        for c, n in enumerate(("vx", "vy", "vz")):
            out[n] = u[first, c]
    for name, short in EXTRA.items():
        if name in D:
            out[short] = D[name][first, 0]
    return out


def cached_pair(fb, ft, newest):
    """the base and surface of one output, read once: kept (uncompressed) in <run dir>/frames_cache/<file>.npz, so a
    re-pack reads only the outputs written since. The run's newest output is not cached (it may still be written)."""
    cdir = os.path.join(os.path.dirname(fb), "frames_cache")
    cf = os.path.join(cdir, os.path.basename(fb) + ".npz")
    if os.path.exists(cf) and os.path.getmtime(cf) >= os.path.getmtime(fb):
        try:
            z = np.load(cf)
            b = {k[2:]: z[k] for k in z.files if k.startswith("b_")}
            t = {k[2:]: z[k] for k in z.files if k.startswith("t_")}
            if b and t:
                return b, t
        except Exception:
            pass
    b, t = surface(fb), surface(ft)
    if b is not None and t is not None and not newest:
        try:
            os.makedirs(cdir, exist_ok=True)
            tmp = cf + ".part.npz"
            np.savez(tmp, **{"b_" + k: v for k, v in b.items()}, **{"t_" + k: v for k, v in t.items()})
            os.replace(tmp, cf)
        except OSError as e:
            print(f"  (no cache for {os.path.basename(fb)}: {e})")
    return b, t


def main():
    args = sys.argv[1:]
    compress = "--uncompressed" not in args       # --uncompressed: write OUT without compression (much faster)
    args = [a for a in args if a != "--uncompressed"]
    t0, tmax, keep_every, keep_yr = 0.0, None, 1, None
    last_only = "--last" in args                  # --last: only the newest output
    no_start = "--no-start" in args               # --no-start: not the first step on the mesh (basestart) either
    args = [a for a in args if a not in ("--last", "--no-start")]
    keep_idx = None                               # --keep i,j,..: only these outputs (0-based, in time order)
    if "--keep" in args:
        k = args.index("--keep")
        keep_idx = {int(v) for v in args[k + 1].split(",") if v != ""}
        args = args[:k] + args[k + 2:]
    tmin = None
    for opt in ("--t0", "--tmin", "--tmax", "--every", "--every-yr"):
        if opt in args:
            k = args.index(opt)
            v = float(args[k + 1])
            args = args[:k] + args[k + 2:]
            if opt == "--t0":
                t0 = v
            elif opt == "--tmax":
                tmax = v
            elif opt == "--tmin":
                tmin = v
            elif opt == "--every":
                keep_every = max(1, int(v))
            else:
                keep_yr = v
    if not args:
        raise SystemExit(__doc__)
    sys.argv = [sys.argv[0]] + args
    rundir = sys.argv[1].rstrip("/")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(rundir),
                                                             os.path.basename(rundir) + "_frames.npz")
    steps = vtu_steps(rundir)
    # the run's first step on a new mesh (basestart_t*.pvtu: ess writes it when that step is no regular output), always
    # the first frame (not subject to --every / --keep): every mesh shows at once
    start = [] if no_start else sorted(glob.glob(os.path.join(rundir, "basestart_t*.pvtu")))[:1]
    if not steps and not start:
        raise SystemExit(f"{rundir}: no base_t*.pvtu (a run with VTU_EVERY?)")
    every, dt, offset = run_timing(rundir)
    step_of = lambda k: offset + 1 + (k - 1) * every
    sched = output_steps(rundir)
    if sched:                                     # several timestep intervals (e.g. denser output at first)
        print(f"  output steps from the run's schedule: {', '.join(map(str, sched[:8]))}{', ..' if len(sched) > 8 else ''}")
        step_of = lambda k: sched[k - 1] if k <= len(sched) else sched[-1] + (k - len(sched)) * every
    if keep_idx is not None:
        steps = [f for n, f in enumerate(steps) if n in keep_idx]
        print(f"  {len(steps)} outputs kept (--keep)")
    elif keep_every > 1 or keep_yr:               # thin the outputs before reading them
        kof = lambda f: int(re.findall(r"_t(\d+)", os.path.basename(f))[0])
        last = len(steps) - 1
        if keep_yr:
            ty = lambda f: t0 + step_of(kof(f)) * dt
            steps = [f for n, f in enumerate(steps) if n in (0, last)
                     or abs(ty(f) / keep_yr - round(ty(f) / keep_yr)) < 1e-6]
        else:
            steps = [f for n, f in enumerate(steps) if n % keep_every == 0 or n == last]
        print(f"  {len(steps)} outputs kept ({'every ' + str(keep_every) if keep_every > 1 else f'every {keep_yr:g} yr'})")
    if last_only:
        steps = steps[-1:]
        print(f"  the last output only: {os.path.basename(steps[0])}")
    newest = (vtu_steps(rundir) or [None])[-1]    # still being written, perhaps: never cached
    frames = {"top": [], "base": []}
    times = []
    if start and not last_only and (tmin is None or t0 + dt >= tmin - 1e-9):
        try:
            b, t = cached_pair(start[0], start[0].replace("basestart_t", "surfacestart_t"), False)
        except Exception as e:
            b = t = None
            print(f"  {os.path.basename(start[0])}: not readable ({e})")
        if b is not None and t is not None:
            frames["base"].append(b)
            frames["top"].append(t)
            times.append(t0 + dt)                 # after the run's first step
            print(f"  the first step on this mesh ({os.path.basename(start[0])}) as the first frame, t {t0 + dt:g} yr")
    for f in steps:
        if tmin is not None:                      # --tmin: skip earlier outputs (before reading them)
            k_ = int(re.findall(r"_t(\d+)", os.path.basename(f))[0])
            if t0 + step_of(k_) * dt < tmin - 1e-9:
                continue
        try:
            b, t = cached_pair(f, f.replace("base_t", "surface_t"), f == newest)
        except Exception as e:                    # the step being written right now
            print(f"  {os.path.basename(f)}: not readable ({e}), stopping there")
            break
        if b is None or t is None:
            break
        if frames["base"] and (len(b["x"]) != len(frames["base"][0]["x"]) or len(t["x"]) != len(frames["top"][0]["x"])):
            print(f"  {os.path.basename(f)}: a different number of nodes, stopping there")
            break
        frames["base"].append(b)
        frames["top"].append(t)
        k = int(re.findall(r"_t(\d+)", os.path.basename(f))[0])
        if tmax is not None and t0 + step_of(k) * dt > tmax + 1e-9:
            frames["base"].pop(); frames["top"].pop()
            break
        times.append(t0 + step_of(k) * dt)
    if not times:
        raise SystemExit("no readable steps")
    rec = {"frame_times": np.array(times), "frame_every": every, "frame_dt": dt, "frame_run": rundir}
    for side in ("top", "base"):
        fr = frames[side]
        rec[f"{side}_x"], rec[f"{side}_y"] = fr[0]["x"], fr[0]["y"]
        for n in sorted(set.intersection(*[set(d) for d in fr]) - {"x", "y"}):
            if n == "bed":
                rec[f"{side}_bed"] = fr[0]["bed"].astype(np.float32)
            else:
                rec[f"{side}_{n}"] = np.stack([d[n] for d in fr]).astype(np.float32)
    if "base_K" not in rec and "base_N" in rec and "base_melt" in rec:
        K = conductivity(rec["base_N"], rec["base_melt"], rundir)
        if K is not None:
            rec["base_K"] = K.astype(np.float32)
    # the friction noise of the run ([elmer] friction_noise: its tables in the run's parameters.lua), for the base
    # colouring option of plots/plot_state_3d.py
    try:
        lua = open(os.path.join(rundir, "parameters.lua")).read()
    except OSError:
        lua = ""
    if "function ess_fnoise" in lua:
        val = lambda n: float(re.search(rf"^{n} = (\S+)", lua, re.M).group(1))
        tab = lambda n: np.array([float(v) for v in re.search(rf"^{n} = \{{([^}}]*)\}}", lua, re.M).group(1).split(",")])
        sec = val("ess_fn_sector") > 0
        rec.update(fnoise_k=tab("ess_fn_k"), fnoise_m=tab("ess_fn_m"), fnoise_p=tab("ess_fn_p"), fnoise_a=tab("ess_fn_a"),
                   fnoise_geo=np.array([1.0 if sec else 0.0, val("ess_fn_A") if sec else val("ess_fn_W"),
                                        val("ess_fn_amp")]))
        print(f"  friction noise +-{val('ess_fn_amp'):g} from the run's parameters.lua (kept for the base colouring)")
    (np.savez_compressed if compress else np.savez)(out, **rec)
    print(f"{rundir}: {len(times)} steps (every {every} x {dt:g} yr, t {times[0]:g} .. {times[-1]:g} yr), "
          f"{len(rec['top_x'])} surface / {len(rec['base_x'])} base nodes -> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
