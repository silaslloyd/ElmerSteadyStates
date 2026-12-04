#!/usr/bin/env python3
"""Track a consistency boundary in the surface temperature: from a bracket at the known Tsurf (a CONSISTENT state and an INCONSISTENT one,
head positions on either side of the boundary), step Tsurf by DT (default 0.1 K) and find where the boundary has moved to, step after step.
One job, one node, nothing submitted from inside. Every T step:
  1. the consistent state of the last step, Tsurf -> the new value: Newton at its own d on its own mesh (`ess sweep --d-start = --d-end`,
     --p = the new Tsurf); a Newton that fails is retried in halves of the T step (up to 3 halvings);
  2. that state is consistent (inconsistent) at the new Tsurf: a short sweep from it away from (towards) the old inconsistent side, in chunks of
     EXT km (jobs/gl_sweep.cmd, STEP km steps, START_CONS given: a change from the start to the first point is bisected too), the first change
     of consistency bisected in the same job to BISECT km; no change in the chunk: the next chunk from its last point, twice as long (up to MAXEXT);
  3. the tightest bracket (consistent point, inconsistent point) is the next step's: margin.csv gets a row (T, the bracket's d and head x (km),
     its width, the state file); the next chunk length is 1.5 x the last shift of the boundary + 2 x BISECT (at least EXT_MIN).
Which boundary (the lower one, dry bed, or the upper one, cold nodes above melting) follows from the bracket: the direction from the consistent
state to the inconsistent one.
Environment: C_STATE (the consistent state file; its Tsurf is the start), I_STATE or I_D (the inconsistent state file, or its d in km); or instead
BRACKET_FROM (space-separated globs of sweep.csv / bisect.csv files, their points/ beside them) and X_NEAR (km): the change of consistency nearest that head,
C_CFG (the consistent state's config; default from its path: seg_<tag>/ -> refined/<tag>.toml, extrap_sweep_<X>/newton/ -> refined/x_<X>.toml),
LABEL (the track's name, default mg; output work/gl_ssa_gl549/margin_<LABEL>/ and sweep_<LABEL>_t..), PFX (the segment prefix: ONE per track, default y;
segment folders <PFX><step 2 digits><chunk letter><head 4 digits>, never reused by another track), DT (K, signed, 0.1), NSTEPS (6), BISECT (2 km),
EXT (first chunk length, 10 km), EXT_MIN (6), MAXEXT (40), STEP (5 km: the sweep's steps), TAG (the branch, default from the start Tsurf: gl549s100 + p q r t for +1..+4 K, m n o for -1..-3 K), FINE (head band, m, 100),
MAP_STEPS (Newton's horizon in steps of the config's dt, 50 yr: 10 = 500 yr is the sweeps' default; the shorter, the cheaper and the less an unstable mode grows per map; also the sweep chunks'; the Newton tolerance scales with it unless NEWTON_TOL is given), EXTRAP (1: on; 0: off) predicts each step's boundary (the first steps, with no rows of its own, from the consistency map's fitted edge curves, work/gl_ssa_gl549/edge_curves.json, if the map was built) from the last three rows (quadratic through three, linear through two) and sets the search
chunk to reach that position plus a margin (1.5 x the last prediction error + 2 x BISECT, at least 4 km), with coarser sweep steps on the approach
(STEP_MAX, default 10 km: the approach steps are the distance / 2, between STEP and STEP_MAX; the first change of consistency is bisected as before),
DRY=1 (print only). Resubmitting continues from the last row of margin.csv.
"""
import csv
import glob
import os
import re
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
W = "work/gl_ssa_gl549"
E = os.environ.get
DRY = E("DRY", "0") == "1"
LABEL = E("LABEL", "mg")
PFX = E("PFX", "y")
DT = float(E("DT", "0.1"))
NSTEPS = int(E("NSTEPS", "6"))
BISECT = float(E("BISECT", "2"))
EXT0 = float(E("EXT", "10"))
EXT_MIN = float(E("EXT_MIN", "6"))
MAXEXT = float(E("MAXEXT", "40"))
STEP = float(E("STEP", "5"))
TAG = E("TAG")                                   # the branch of the start Tsurf (default from it: gl549s100 + m n / p q r t)
FINE = E("FINE", "100")
EXTRAP = E("EXTRAP", "1") == "1"
MAP_STEPS = int(E("MAP_STEPS", "0") or 0)       # Newton's horizon: this many steps of the config's dt (50 yr) in every Newton of the track (0: the state's own config; the sweeps' default is 10 = 500 yr)
STEP_MAX = float(E("STEP_MAX", "10"))
MDIR = f"{W}/margin_{LABEL}"
CSV = f"{MDIR}/margin.csv"
COLS = ["k", "T", "c_d_km", "c_head_km", "i_d_km", "i_head_km", "x_gl_km", "width_km", "boundary_head_km", "c_state", "c_cfg"]
LETTERS = "abcdefghij"


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} track: {msg}", flush=True)


def sh(script, **env):
    """a job script with bash (not sbatch) and this environment; the exit code"""
    e = {k: v for k, v in os.environ.items() if not k.startswith("BIS_")}
    e.update({k: str(v) for k, v in env.items()})
    log(f"$ {' '.join(f'{k}={v}' for k, v in env.items())} bash {script}")
    return 0 if DRY else subprocess.run(["bash", script], env=e).returncode


def ess(*args):
    """python3 -m ess ...; the exit code"""
    log("$ python3 -m ess " + " ".join(str(a) for a in args))
    return 0 if DRY else subprocess.run([sys.executable, "-u", "-m", "ess", *[str(a) for a in args]]).returncode


def rows(path):
    try:
        return list(csv.DictReader(open(path)))
    except OSError:
        return []


def state_name(d_km):
    return f"state_{int(round(d_km * 10)):05d}.npz"


def read_state(path):
    """(Tsurf, d in km) of a sweep point file"""
    with np.load(path) as z:
        return float(z["p"]), float(z["meta::sweep_d"]) / 1e3


def with_p(src, dst, p):
    """a copy of a state file with another Tsurf (Tsurf is taken from the state)"""
    with np.load(src) as z:
        d = {k: z[k] for k in z.files}
    d["p"] = np.float64(p)
    np.savez(dst, **d)


def tag_for(T):
    """the branch tag of a Tsurf (base 268.15 K; +1..+4 K: p q r t, -1 -2 -3 K: m n o)"""
    k = int(round(T - 268.15))
    return "gl549s100" + ("" if k == 0 else "pqrt"[k - 1] if 0 < k <= 4 else "mno"[-k - 1] if -3 <= k < 0 else "")


def cfg_of(state):
    m = re.search(r"/extrap_sweep_([^/]+)/newton/", state)
    if m:
        return f"{W}/refined/x_{m.group(1)}.toml"
    m = re.search(r"/seg_([^/]+)/", state)
    if m:
        return f"{W}/refined/{m.group(1)}.toml"
    sys.exit(f"track: no config known for {state}: give C_CFG")


def points_of(out):
    """every converged point (sweep and in-job bisection) of the sweep folder sweep_<out>: dicts d, head, xgl, cons, state, cfg"""
    res = []
    for seg in sorted(glob.glob(os.path.join(W, f"sweep_{out}", "seg_*"))):
        tag = os.path.basename(seg)[len("seg_"):]
        for name in ("sweep.csv", "bisect.csv"):
            for r in rows(os.path.join(seg, name)):
                try:
                    if int(float(r["converged"])) != 1 or r.get("consistent", "") == "":
                        continue
                    d = float(r["d_km"])
                    res.append(dict(d=d, head=float(r["x_head_km"]), xgl=float(r["x_gl_km"]), cons=int(float(r["consistent"])),
                                    state=os.path.join(seg, "points", state_name(d)), cfg=os.path.join(W, "refined", tag + ".toml")))
                except (KeyError, ValueError):
                    continue
    return res


def bracket_from(globs, x_near):
    """the tightest-looking flip of consistency among the converged points of these sweep.csv / bisect.csv files (their points/ folders beside them):
    the neighbouring pair (in head x) whose consistency differs and whose middle is nearest x_near: (consistent point, inconsistent point)"""
    pts = {}
    for g in globs:
        for f in sorted(glob.glob(g)):
            for r in rows(f):
                try:
                    if int(float(r["converged"])) != 1 or r.get("consistent", "") == "":
                        continue
                    d = float(r["d_km"])
                    st = os.path.join(os.path.dirname(f), "points", state_name(d))
                    if os.path.exists(st) or DRY:
                        pts[round(d, 2)] = dict(d=d, head=float(r["x_head_km"]), xgl=float(r["x_gl_km"]), cons=int(float(r["consistent"])), state=st, cfg=None)
                except (KeyError, ValueError):
                    continue
    seq = sorted(pts.values(), key=lambda q: q["head"])
    flips = [(a, b) for a, b in zip(seq, seq[1:]) if a["cons"] != b["cons"]]
    if not flips:
        sys.exit(f"track: no change of consistency among {len(seq)} points of {globs}")
    a, b = min(flips, key=lambda ab: abs(0.5 * (ab[0]["head"] + ab[1]["head"]) - x_near))
    for q in (a, b):
        log(f"bracket point: head x = {q['head']:g} km (d = {q['d']:g}), {'consistent' if q['cons'] else 'inconsistent'}, {q['state']}")
    return (a, b) if a["cons"] else (b, a)


def horizon_cfg(cfg, n):
    """a copy of the config with [map] n_steps = n (the Newton horizon n x dt), next to it; its path"""
    out = cfg[:-5] + f"_m{n}.toml" if cfg.endswith(".toml") else f"{cfg}_m{n}"
    text = open(cfg).read()
    m = re.search(r"^\[map\]\s*$(.*?)(?=^\[|\Z)", text, flags=re.M | re.S)
    body, k = re.subn(r"^n_steps\s*=.*$", f"n_steps = {int(n)}", m.group(1), count=1, flags=re.M) if m else ("", 0)
    if k != 1:
        raise SystemExit(f"{cfg}: no n_steps in [map]")
    if not DRY:
        open(out, "w").write(text[:m.start(1)] + body + text[m.end(1):])
    log(f"Newton horizon {n} steps: {out}")
    return out


def solve_at(state, cfg, d, p, out):
    """Newton at the same d, Tsurf p, on cfg's mesh, from state: the point dict, or None"""
    if MAP_STEPS:
        cfg = horizon_cfg(cfg, MAP_STEPS)
    ess("sweep", cfg, "--state", state, "--p", f"{p:.4f}", "--d-start-km", f"{d:g}", "--d-end-km", f"{d:g}", "--gl-rounds", 1, "--out", out)
    for r in reversed(rows(os.path.join(out, "sweep.csv"))):
        try:
            if int(float(r["converged"])) == 1 and r.get("consistent", "") != "":
                dd = float(r["d_km"])
                return dict(d=dd, head=float(r["x_head_km"]), xgl=float(r["x_gl_km"]), cons=int(float(r["consistent"])),
                            state=os.path.join(out, "points", state_name(dd)), cfg=cfg)
        except (KeyError, ValueError):
            continue
    return None


def advance(pt, p_from, p_to, odir, depth=0):
    """the state pt carried from Tsurf p_from to p_to at its own d (halving the T step where Newton fails)"""
    tag = f"T{int(round((p_to - 268.15) * 1000)):+05d}" + (f"_h{depth}" if depth else "")
    start = os.path.join(odir, tag + "_start.npz")
    os.makedirs(odir, exist_ok=True)
    if not DRY:
        with_p(pt["state"], start, p_to)
    else:
        start = pt["state"]
    got = solve_at(start, pt["cfg"], pt["d"], p_to, os.path.join(odir, tag))
    if got is not None:
        return got
    if depth >= 3:
        return None
    mid = 0.5 * (p_from + p_to)
    log(f"Newton failed at Tsurf {p_to:.3f} K: halving the step ({p_from:.3f} -> {mid:.3f} -> {p_to:.3f})")
    h = advance(pt, p_from, mid, odir, depth + 1)
    return None if h is None else advance(h, mid, p_to, odir, depth + 1)


def find_flip(start, pts, u):
    """first adjacent pair along u (+1 / -1: the direction of d) whose consistency differs, starting from the start point: (consistent, inconsistent) or None"""
    seq = [start] + sorted((p for p in pts if u * (p["d"] - start["d"]) > 1e-6), key=lambda p: u * p["d"])
    for a, b in zip(seq, seq[1:]):
        if a["cons"] != b["cons"]:
            return (a, b) if a["cons"] else (b, a)
    return None


def edge_prior(T_prev, head_prev, T_new, xgl):
    """the boundary's expected head position (as d, km) at T_new from the CONSISTENCY MAP's fitted edge curves (work/gl_ssa_gl549/edge_curves.json, written by
    plots/consistency_map.py from every sweep and tracker point): the edge curve (left / right) that passes nearest this track's last boundary (within 60 km)
    gives the shift in head position between T_prev and T_new, added to this track's own last boundary. For the steps where the track has no history of its
    own (the first, after which predict_boundary takes over): a boundary near the divide moves 30-50 km per 0.1 K, a search chunk of 10 km misses it. None if
    there is no file or no curve near the track. Returns (d, side, gap km) or None."""
    import json
    try:
        with open(os.path.join(W, "edge_curves.json")) as fh:
            J = json.load(fh)
    except (OSError, ValueError):
        return None
    best = None
    for side in ("left", "right"):
        c = J.get(side)
        if not c or len(c.get("T", [])) < 2:
            continue
        Tn, X = np.asarray(c["T"], float), np.asarray(c["x"], float)
        gap = abs(float(np.interp(T_prev, Tn, X)) - head_prev)
        if best is None or gap < best[0]:
            best = (gap, side, Tn, X)
    if best is None or best[0] > 60.0:
        return None
    gap, side, Tn, X = best
    head = head_prev + float(np.interp(T_new, Tn, X) - np.interp(T_prev, Tn, X))
    head = float(np.clip(head, 1.0, xgl - 1.0))
    return xgl - head, side, gap


def predict_boundary(hist, T_new):
    """the boundary d (km) expected at T_new from the last three (T, d) of the track: quadratic through three, linear through two; (None, why) with
    fewer. A quadratic whose shift is over 2.5 x the linear one is rejected (noise in a bisected boundary); the shift is limited to MAXEXT."""
    h = hist[-3:]
    if len(h) < 2:
        return None, "no earlier rows"
    T = np.array([t for t, _ in h], float)
    b = np.array([x for _, x in h], float)
    lin = float(b[-1] + (b[-1] - b[-2]) / (T[-1] - T[-2]) * (T_new - T[-1]))
    kind = "linear"
    bp = lin
    if len(h) == 3:
        q = float(np.polyval(np.polyfit(T - T[-1], b, 2), T_new - T[-1]))
        if abs(q - b[-1]) <= 2.5 * max(abs(lin - b[-1]), 1.0):
            bp, kind = q, "quadratic"
        else:
            kind = "linear (quadratic rejected)"
    shift = float(np.clip(bp - b[-1], -MAXEXT, MAXEXT))
    return float(b[-1] + shift), kind


def search(start, u, ext, k, T0, step=None):
    """from the start point along u: chunks of ext km (a sweep with bisection each) until the consistency changes: (consistent, inconsistent) or None"""
    cur, chunk = start, 0
    while chunk < len(LETTERS):
        d_to = min(max(cur["d"] + u * ext, 1.0), cur["xgl"] - 1.0)
        if abs(d_to - cur["d"]) < 0.5:
            log(f"the end of the grounded bed (d = {d_to:g} km) reached without a change of consistency")
            return None
        out = f"{LABEL}_t{k:02d}{LETTERS[chunk]}"
        rc = sh("jobs/gl_sweep.cmd", TAG=TAG or tag_for(T0), OUT=out, TAGP=f"{PFX}{k:02d}{LETTERS[chunk]}", STEP=min(step or STEP, ext), D_END=f"{d_to:g}",
                FROM_POINT=cur["state"], START_CONS=cur["cons"], BISECT=f"{BISECT:g}", BISECT_SPAWN=0, FINE=FINE)
        pts = points_of(out)
        log(f"chunk {out}: exit {rc}, {len(pts)} converged points" + (f", d {min(p['d'] for p in pts):g} .. {max(p['d'] for p in pts):g} km" if pts else ""))
        pair = find_flip(cur, pts, u)
        if pair:
            return pair
        if not pts:
            log("no converged point in the chunk: the search stops")
            return None
        cur = max(pts, key=lambda p: u * p["d"])
        ext = min(2 * ext, MAXEXT)
        chunk += 1
    return None


def main():
    os.makedirs(MDIR, exist_ok=True)
    done = rows(CSV)
    if done:
        last = done[-1]
        c = dict(d=float(last["c_d_km"]), head=float(last["c_head_km"]), xgl=float(last["x_gl_km"]), cons=1, state=last["c_state"], cfg=last["c_cfg"])
        i_d = float(last["i_d_km"])
        k0, T = int(last["k"]), float(last["T"])
        log(f"resuming after step {k0} (Tsurf {T:.3f} K): boundary head x = {last['boundary_head_km']} km")
    else:
        cs = E("C_STATE")
        if E("BRACKET_FROM"):                      # the bracket found in the sweeps' csv files, nearest X_NEAR
            bc, bi = bracket_from(E("BRACKET_FROM").split(), float(E("X_NEAR", "0")))
            cs, d_c, i_d, xgl = bc["state"], bc["d"], bi["d"], bc["xgl"]
            cfg = E("C_CFG") or cfg_of(cs)
            T = read_state(cs)[0] if os.path.exists(cs) else 269.15
        else:
            if not cs:
                sys.exit("track: C_STATE (the consistent state file) and I_STATE or I_D (the inconsistent one), or BRACKET_FROM and X_NEAR, are needed")
            T, d_c = read_state(cs) if not DRY or os.path.exists(cs) else (269.15, 150.0)
            i_d = float(E("I_D")) if E("I_D") else read_state(E("I_STATE"))[1]
            cfg = E("C_CFG") or cfg_of(cs)
            with np.load(cs) as z:
                xgl = float(z["meta::x_gl"]) / 1e3 if "meta::x_gl" in z.files else 548.93
        c = dict(d=d_c, head=xgl - d_c, xgl=xgl, cons=1, state=cs, cfg=cfg)
        k0 = 0
        log(f"start: Tsurf {T:.3f} K, consistent d = {d_c:g} km (head x = {c['head']:.2f}), inconsistent d = {i_d:g} km; steps of {DT:+g} K")
    T0 = T
    sigma = 1.0 if i_d > c["d"] else -1.0
    if abs(i_d - c["d"]) < 1e-6:
        sys.exit("track: the consistent and the inconsistent state are at the same d")
    ext = max(EXT0, EXT_MIN)
    shift_prev = None
    b_prev = 0.5 * (c["d"] + i_d)
    hist = [(float(r["T"]), 0.5 * (float(r["c_d_km"]) + float(r["i_d_km"]))) for r in done] or [(T, b_prev)]
    err_prev = None
    if len(done) >= 2:
        shift_prev = abs(0.5 * (float(done[-1]["c_d_km"]) + float(done[-1]["i_d_km"])) - 0.5 * (float(done[-2]["c_d_km"]) + float(done[-2]["i_d_km"])))
        ext = float(np.clip(1.5 * shift_prev + 2 * BISECT, EXT_MIN, MAXEXT))
    for k in range(k0 + 1, k0 + NSTEPS + 1):
        T_new = round(T + DT, 4)
        odir = os.path.join(MDIR, f"step{k:02d}")
        log(f"== step {k}: Tsurf {T:.3f} -> {T_new:.3f} K; the boundary was at d = {b_prev:g} km (head x = {c['xgl'] - b_prev:.2f}); search chunk {ext:g} km")
        pt = advance(c, T, T_new, odir)
        if pt is None:
            log(f"Newton did not converge at Tsurf {T_new:.3f} K even in halved steps: the track stops")
            return 1
        log(f"the old consistent state at Tsurf {T_new:.3f} K: {'consistent' if pt['cons'] else 'INCONSISTENT'} (d = {pt['d']:g} km)")
        # consistent: the boundary lies further along sigma; inconsistent: back along -sigma
        u = sigma if pt["cons"] else -sigma
        b_pred, step_k = None, None
        if EXTRAP:
            b_pred, kind = predict_boundary(hist, T_new)
            if b_pred is None:                                   # no history of its own: the map's fitted edge curve
                ep = edge_prior(T, c["xgl"] - b_prev, T_new, c["xgl"])
                if ep is not None:
                    b_pred, kind = ep[0], f"the map's {ep[1]} edge curve, {ep[2]:.0f} km from this track's boundary"
            if b_pred is None:
                log(f"no prediction ({kind}): search chunk {ext:g} km as before")
            else:
                dist = (b_pred - pt["d"]) * u                    # how far along the search direction the boundary is expected
                if dist < 0:                                     # the prediction contradicts the state just solved: trust the state, use the size of the predicted shift
                    dist = abs(b_pred - b_prev)
                err = err_prev if err_prev is not None else 0.3 * abs(b_pred - b_prev)
                margin = max(1.5 * err + 2 * BISECT, 4.0)
                ext = float(np.clip(dist + margin, EXT_MIN, MAXEXT))
                step_k = float(np.clip(dist / 2, STEP, max(STEP, STEP_MAX)))
                log(f"predicted boundary ({kind}): d = {b_pred:.2f} km (head x = {c['xgl'] - b_pred:.2f}), {dist:+.1f} km from the start state; "
                    f"chunk {ext:g} km (margin {margin:.1f}), approach steps {step_k:g} km")
        pair = search(pt, u, ext, k, T0, step_k)
        if pair is None:
            log("no bracket found: the track stops")
            return 1
        cs_, is_ = pair
        b = 0.5 * (cs_["d"] + is_["d"])
        row = dict(k=k, T=f"{T_new:.4f}", c_d_km=f"{cs_['d']:g}", c_head_km=f"{cs_['head']:.3f}", i_d_km=f"{is_['d']:g}", i_head_km=f"{is_['head']:.3f}",
                   x_gl_km=f"{cs_['xgl']:.3f}", width_km=f"{abs(cs_['d'] - is_['d']):.3f}", boundary_head_km=f"{cs_['xgl'] - b:.3f}",
                   c_state=cs_["state"], c_cfg=cs_["cfg"])
        new = not os.path.exists(CSV)
        with open(CSV, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            if new:
                w.writeheader()
            w.writerow(row)
        log(f"Tsurf {T_new:.3f} K: boundary between head x = {cs_['head']:.2f} (consistent) and {is_['head']:.2f} km (inconsistent), "
            f"width {abs(cs_['d'] - is_['d']):.2f} km; it moved {abs(b - b_prev):.2f} km")
        if b_pred is not None:
            err_prev = abs(b - b_pred)
            log(f"prediction error {err_prev:.2f} km")
        hist.append((T_new, b))
        ext = float(np.clip(1.5 * abs(b - b_prev) + 2 * BISECT, EXT_MIN, MAXEXT))
        c, i_d, T, b_prev = cs_, is_["d"], T_new, b
        sigma = 1.0 if i_d > c["d"] else -1.0
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
