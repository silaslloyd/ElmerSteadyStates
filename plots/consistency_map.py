#!/usr/bin/env python3
"""Plotly page: every converged sweep point as a scatter point, the surface temperature Tsurf on y, the temperate patch's head position
x_head (km, = grounding line - d) on x. Colours: green = consistent steady state; red = thermally forbidden (cold bed nodes above melting);
orange = hydrologically forbidden (thermally fine, but the patch's water sheet is not positive / the hydrology check failed).
A point failing both is red. Points: the sweeps' sweep.csv and the bisections' bisect.csv.

    python3 plots/consistency_map.py Tsurf_268.15_K(base) FILE.csv [FILE.csv ...] -- Tsurf_269.15_K FILE.csv ... [--frac] [--xvar area|tb|theta|deficit|phi [--cache FILE] [--phi-k K]] [--grad-arrows] [--labels] [--green] [--noswap] [--flip] [--deg N] [--sia] [--sia-tsurf K] [--hydro-D0 V [V ..] [--hydro-config CONFIG] [--hydro-melt-N [CM]] [--hydro-tsurf T [T ..]]] [--out FILE.html]\n\n--hydro-D0: re-solve every point's steady sheet with these D0 and draw the hydrological (left) edge each gives (dashed, through the bracket midpoints, the brackets drawn; cached in hydro_D0_cache.json beside the page)\n\n--green: the consistent window shaded plain green (no stability shading, Arnoldi points or |mu| = 1 curve)\n--labels: the two region labels (why each part is inconsistent)\n\n--deg N: force the degree of the polynomial edge fits (default: chosen per edge by AIC)\n\n--local K / --local-deg N: the edges are continued beyond their last rows by a local fit (degree N, default 2) to the last K (default 5) rows at that end, joined to the global curve at its end; --local 0: the global polynomial continues\n\n--frac: the x axis is the fraction of the grounded bed that is temperate, 1 - x_head / x_gl (1 = fully temperate, head at the divide), not the head position
--singularity [NEAR_KM]: no page; per Tsurf, the head singularity's coefficient b (m = a + b/sqrt(x - x_h)) and the cold side's C
(T - Tm = c0 + C sqrt(x_h - x)) of the points within NEAR_KM (default 40) of the thermal edge, and where b changes sign against
that edge (--hydro-tsurf limits the Tsurf)
--hydro-melt-N [CM]: the sheets re-solved with the melt-opening term in N, N = (N0 hr + Cm m)/sqrt(h^2 + eps^2) (ess/spectrum.py
cs_N; CM in MPa yr, default the ice viscosity of the case parameters)

A group headed Tsurf_auto takes each file's surface temperature from the state files beside it (points/state_*.npz, key p): for the
margin trackers (jobs/gl_margin_track.py), whose steps run at many different Tsurf. The fully temperate check's temperate_check/hydro.csv
(jobs/gl_temperate_check.cmd) goes in such a group too: its rows carry p, and plot at x_head = 0 (the whole bed temperate).
"""
import csv
import glob
import os
import re
import sys

import numpy as np

_TCACHE = {}
SPAN = 8.0     # K: how far the edges are continued beyond their coldest / warmest refined rows (clipped at the divide and the grounding line)


FITINFO = {}
MIN_DEG = 3          # the lowest degree the automatic choice tries (cubic); fewer rows than that allow: fewer
MAX_DEG = 7          # --maxdeg N: the highest degree the automatic choice tries (an edge with a knee and a steep end needs more than a quartic)
POLY_DEG = None      # --deg N: force this polynomial degree for the edge fits (default: chosen by AIC)
LOCAL_K = 5          # --local K: the continuation beyond an edge's coldest / warmest row is a LOCAL fit to its last K rows (0: the global polynomial continues)
PHI_K = 1.0          # --phi-k K: --xvar phi, K of (Tb - Tm) at the warmest bed point that count as 1.0 of temperate fraction
LOCAL_DEG = 2        # --local-deg N: the degree of that local fit (2: the end slope and a curvature; 1: a straight line)


def _poly_curve(edge, refined, xgl, span, n):
    """x(Tsurf) of an edge as a weighted least-squares POLYNOMIAL (degree MIN_DEG (cubic) to MAX_DEG by AICc; sigma 2 km on the refined rows, 25 km on the others), instead of an
    interpolation through the points (a refined point is only known to the bisection's 2 km, and the rows between the sweeps' gaps have no data to
    interpolate). Rows at the divide / the grounding line are only bounds and are left out of the fit. The same polynomial continues the curve
    beyond the data (colder, warmer) until it reaches the grounding line / the divide, its slope turns round, or `span` K are used. None if there are
    fewer than 5 rows, they span under 0.8 K, or no degree gives a monotone curve. Returns (solid (T, x), [(way, T, x), ..]) like curve_edge."""
    pts = sorted((t, x) for t, x in edge.items() if 1.0 < x < xgl - 1.0)
    if len(pts) < 5:
        return None
    T = np.array([q[0] for q in pts])
    X = np.array([q[1] for q in pts])
    if T[-1] - T[0] < 0.8:
        return None
    sig = np.array([2.0 if t in refined else 25.0 for t in T])
    tc = float(T.mean())
    trend = np.sign((X[-1] - X[0]) / (T[-1] - T[0]))                  # the sign of dx/dT
    best = None
    for deg in ([POLY_DEG] if POLY_DEG else range(min(MIN_DEG, len(T) - 2), min(MAX_DEG, len(T) - 2) + 1)):
        if deg > len(T) - 2:
            continue
        q = np.polyfit(T - tc, X, deg, w=1.0 / sig)
        fx = lambda t, q=q: np.polyval(q, np.asarray(t, float) - tc)    # noqa: E731
        dq = np.polyder(q)
        res = float(np.sum(((fx(T) - X) / sig) ** 2))
        kpar = deg + 1
        aic = res + 2.0 * kpar + (2.0 * kpar * (kpar + 1) / (len(T) - kpar - 1) if len(T) - kpar - 1 > 0 else 1e9)      # AICc: the correction keeps a high degree from winning on few rows
        if np.any(trend * np.polyval(dq, np.linspace(T[0], T[-1], 400) - tc) <= 0):
            if not POLY_DEG:
                continue                                               # not monotone over the data
            print(f"edge fit: the degree {deg} polynomial is not monotone over the data (its slope turns round); no continuation beyond the turn")
        if best is None or aic < best[0]:
            best = (aic, deg, q, fx, dq, res)
    if best is None:
        return None
    _, deg, q, fx, dq, res = best
    solid = (np.linspace(T[0], T[-1], n), fx(np.linspace(T[0], T[-1], n)))
    out = []
    for way, t_end, sgn in (("colder", T[0], -1.0), ("warmer", T[-1], 1.0)):
        fxw, dqw = fx, dq                                                # what continues the edge: the global polynomial ...
        if LOCAL_K >= 2 and len(T) >= 3:                                 # ... or a local fit to the last rows at this end: it leaves the data with the data's own slope
            sl = slice(0, LOCAL_K) if sgn < 0 else slice(len(T) - LOCAL_K, len(T))
            Tl, Xl, sl_sig = T[sl], X[sl], sig[sl]
            dl = min(LOCAL_DEG, len(Tl) - 1)
            if T[-1] - T[0] > 0 and Tl[-1] - Tl[0] > 0.05:
                ql = np.polyfit(Tl - t_end, Xl, dl, w=1.0 / sl_sig)
                off = float(fx(t_end)) - float(np.polyval(ql, 0.0))       # joined to the global curve at the end of the data
                fxw = lambda t, ql=ql, off=off, t_end=t_end: np.polyval(ql, np.asarray(t, float) - t_end) + off      # noqa: E731
                dqw = np.polyder(ql)
                dqw = np.poly1d(dqw)
                dq_at = lambda t, dqw=dqw, t_end=t_end: dqw(np.asarray(t, float) - t_end)                          # noqa: E731
        h = np.linspace(0.0, span, 801)
        tt = t_end + sgn * h
        xx = fxw(tt)
        if fxw is not fx:
            bad = (xx < 0) | (xx > xgl) | (trend * dq_at(tt) <= 0)
        else:
            bad = (xx < 0) | (xx > xgl) | (trend * np.polyval(dq, tt - tc) <= 0)
        k = int(np.argmax(bad)) if bad.any() else len(h)
        if k >= 2:
            tt, xx = tt[:k], xx[:k]
            if k < len(h):                                              # the limit reached: end exactly on it
                lim = 0.0 if xx[-1] + (fxw(t_end + sgn * h[k]) - xx[-1]) < 0 else xgl
                x2 = float(fxw(t_end + sgn * h[k]))
                if x2 < 0 or x2 > xgl:
                    lim = 0.0 if x2 < 0 else xgl
                    fr = (lim - xx[-1]) / (x2 - xx[-1])
                    tt = np.append(tt, tt[-1] + fr * (t_end + sgn * h[k] - tt[-1]))
                    xx = np.append(xx, lim)
            out.append((way, tt, xx))
    rms = float(np.sqrt(np.mean((fx(T) - X) ** 2)))
    FITINFO.update(deg=deg, rms=rms, n=len(T))
    print(f"edge fit: degree {deg} polynomial x(T), {len(T)} rows, rms residual {rms:.2f} km"
          + "".join(f"; continued {w} to x = {xx[-1]:.1f} km at {tt[-1]:.2f} K" for w, tt, xx in out))
    return solid, out


def curve_edge(edge, refined, xgl, span=1.5, n=200, brackets=None, fit=None):
    """A smooth curve x(Tsurf) through the refined boundary points of an edge (dict Tsurf -> head x km; refined: the Tsurf of the bisected rows) and the bracketed rows beyond them,
    shape-preserving (monotone cubic, PCHIP), and its continuation beyond the coldest and the warmest of them: the end slope and a curvature from the
    three points at that end, the curvature kept only while the slope keeps its sign over the span; clipped to the divide (x = 0) / grounding line.
    brackets {"colder": (T_far, T_near), "warmer": (...)} (closing_brackets): the data say the window is empty at T_far and has consistent states at T_near. A
    continuation that would not reach the grounding line (colder) / the divide (warmer) between the two is bent, a quadratic with the smooth curve's end slope,
    so that it reaches it halfway between them: the edges then close the window where the data allow.
    Returns ((T, x) arrays of the curve, [(way, T array, x array) of the continuations])."""
    if fit == "poly":
        r = _poly_curve(edge, refined, xgl, span, n)
        if r is not None:
            return r
    R = sorted(refined)
    if len(R) < 2:
        return None, []
    R = sorted(set(R) | {t for t in edge if t > R[-1] or t < R[0]})     # the bracketed rows beyond the refined ones anchor the curve's ends
    X = np.array([edge[t] for t in R])
    try:
        from scipy.interpolate import PchipInterpolator
        f = PchipInterpolator(R, X)
        df = f.derivative()
    except Exception:                                                # noqa: BLE001  (no scipy: straight pieces)
        f = lambda t: np.interp(t, R, X)                             # noqa: E731
        sl = np.diff(X) / np.diff(R)
        df = lambda t: sl[0] if t <= R[0] else sl[-1]                # noqa: E731
    Ts = np.linspace(R[0], R[-1], n)
    solid = (Ts, np.asarray(f(Ts), float))
    out = []
    for way, idx in (("colder", [0, 1, 2]), ("warmer", [-3, -2, -1])):
        te, xe = (R[0], X[0]) if way == "colder" else (R[-1], X[-1])
        ta, tb = (R[0], R[1]) if way == "colder" else (R[-2], R[-1])
        s_e = (X[1] - X[0]) / (R[1] - R[0]) if way == "colder" else (X[-1] - X[-2]) / (R[-1] - R[-2])     # the slope of the nearest interval
        c = 0.0
        if len(R) >= 3:
            ta3, tb3, tc3 = (R[k] for k in idx)
            xa3, xb3, xc3 = (X[k] for k in idx)
            g = (tb3 - ta3, tc3 - tb3)
            if max(g) <= 3 * min(g):                                 # evenly spaced rows only: else the curvature is noise
                ma, mb = (xb3 - xa3) / g[0], (xc3 - xb3) / g[1]
                c = (mb - ma) / (0.5 * (tc3 - ta3))                  # d2x/dT2
                s_e = ma - c * g[0] / 2 if way == "colder" else mb + c * g[1] / 2     # the slope AT the end point
        if s_e * (X[-1] - X[0]) <= 0:                                # not the overall trend of the edge: no curvature, the overall slope
            s_e, c = (X[-1] - X[0]) / (R[-1] - R[0]), 0.0
        try:                                                         # C1 with the smooth curve: its own slope at this end
            s_c = float(df(te))
            if s_c * s_e > 0:
                s_e = s_c
        except Exception:                                            # noqa: BLE001
            pass
        sgn = -1.0 if way == "colder" else 1.0
        span_w = span
        h = sgn * np.linspace(0.0, span_w, 4001)
        if np.any((s_e + c * h) * s_e <= 0):
            c = 0.0                                                  # the curvature would turn the slope round: straight on
        br = (brackets or {}).get(way)
        lim_w = xgl if way == "colder" else 0.0
        if br is not None and (lim_w - xe) * (-s_e if way == "colder" else s_e) > 0:
            lo_b, hi_b = sorted(br)
            xn = xe + s_e * h + 0.5 * c * h * h
            hit = np.flatnonzero((xn < 0) | (xn > xgl))
            t_hit = float(te + h[hit[0]]) if len(hit) else None
            if t_hit is None or not (lo_b < t_hit < hi_b):
                t_t = 0.5 * (lo_b + hi_b)
                h_t = t_t - te
                if sgn * h_t > 0.02:
                    c = 2.0 * (lim_w - xe - s_e * h_t) / h_t ** 2
                    span_w = min(span, abs(h_t) * 1.02)
                    print(f"edge continued {way}: bent to close the window at {t_t:.2f} K (the data: empty at {br[0]:.2f} K, consistent at {br[1]:.2f} K; "
                          f"the unconstrained continuation {'did not reach the limit' if t_hit is None else f'reached it at {t_hit:.2f} K'})")
        h = sgn * np.linspace(0.0, span_w, 160)
        xs = xe + s_e * h + 0.5 * c * h * h
        tt = te + h
        keep = [0]
        done = False
        for k in range(1, len(h)):
            if xs[k] < 0 or xs[k] > xgl:
                lim = 0.0 if xs[k] < 0 else xgl
                fr = (lim - xs[keep[-1]]) / (xs[k] - xs[keep[-1]])
                out.append((way, np.append(tt[keep], tt[keep[-1]] + fr * (tt[k] - tt[keep[-1]])), np.append(xs[keep], lim)))
                done = True
                break
            keep.append(k)
        if not done:
            out.append((way, tt[keep], xs[keep]))
    return solid, out


def edge_poly(edge, refined, xgl, span=None, brackets=None, fit=None):
    """(T, x) arrays of an edge's whole curve, sorted in Tsurf: the colder continuation, the smooth curve through the refined rows, the warmer
    continuation (curve_edge). None when the edge has fewer than two refined rows."""
    if not edge:
        return None
    solid, ext = curve_edge(edge, refined, xgl, span=span or SPAN, brackets=brackets, fit=fit)
    if solid is None:
        return None
    T, X = [np.asarray(solid[0], float)], [np.asarray(solid[1], float)]
    for _, tt, xx in ext:
        if len(xx) >= 2:
            T.append(np.asarray(tt, float))
            X.append(np.asarray(xx, float))
    T, X = np.concatenate(T), np.concatenate(X)
    o = np.argsort(T, kind="stable")
    T, X = T[o], X[o]
    keep = np.r_[True, np.diff(T) > 1e-9]
    return T[keep], X[keep]


def closing_brackets(byT, xgl, cover=60.0, min_pts=5):
    """Where the window must close, from the rows of the data: {"colder": (T_far, T_near), "warmer": (T_far, T_near)} with T_near the coldest (warmest) Tsurf with a
    consistent point and T_far the nearest colder (warmer) row with at least min_pts points, none consistent, and points within `cover` km of the grounding
    line (colder) / the divide (warmer), where the window would be: the window is empty there."""
    gT = sorted(t for t, pts in byT.items() if any(k == "green" for _, k in pts))
    out = {}
    if not gT:
        return out
    t0, t1 = gT[0], gT[-1]
    cold = [t for t, pts in byT.items() if t < t0 and len(pts) >= min_pts and max(x for x, _ in pts) >= xgl - cover]
    warm = [t for t, pts in byT.items() if t > t1 and len(pts) >= min_pts and min(x for x, _ in pts) <= cover]
    if cold:
        out["colder"] = (max(cold), t0)
    if warm:
        out["warmer"] = (min(warm), t1)
    return out


def window_classes(polyL, polyR, gt, XX, xgl):
    """Class of every cell of the (gt, x) grid XX from the two edge curves (edge_poly, the continuations included; beyond a curve's ends its last x holds, which is
    the divide or the grounding line where the continuation was clipped): 1 = left of the left edge (hydrologically forbidden), 2 = right of the right
    edge (thermally forbidden), 0 = between them (the consistent window). Where the window has closed (the edges crossed) the left rule wins, so a row is all
    orange on the cold side and all red on the warm side. NaN beyond the grounding line."""
    xl, xr = np.interp(gt, polyL[0], polyL[1]), np.interp(gt, polyR[0], polyR[1])
    C = np.where(XX < xl[:, None], 1.0, np.where(XX > xr[:, None], 2.0, 0.0))
    return np.where(XX > xgl + 1e-6, np.nan, C)


def tsurf_of(csvfile):
    """the surface temperature (K) of the points beside a sweep.csv / bisect.csv: p of any state in its points/ folder (None if none)"""
    d = os.path.dirname(csvfile)
    if d not in _TCACHE:
        t = None
        for st in sorted(glob.glob(os.path.join(d, "points", "state_*.npz"))):
            try:
                with np.load(st) as z:
                    t = round(float(z["p"]), 3)
                break
            except Exception:                                  # noqa: BLE001
                continue
        _TCACHE[d] = t
    return _TCACHE[d]


def stability_points(pattern="work/gl_ssa_gl549/stability/state_*"):
    """(x head km, Tsurf K, |mu| of the most unstable OSCILLATING (complex) Ritz mode, converged?, folder) per Arnoldi folder: state_NNNNN (or state_NNNNN_<tag>) has d = NNNNN x 100 m,
    x = x_gl - d (x_gl from the points' x_gl_km: 548.93); Tsurf = p of stability.npz (a run still going: of its remesh state). Folders without a complex pair or without Tsurf are skipped."""
    out = []
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        from ess.linalg import ArnoldiState, ritz
    except Exception as e:                                       # noqa: BLE001
        print(f"no stability colouring: {e}")
        return out
    for fo in sorted(glob.glob(pattern)):
        m = re.search(r"state_(\d+)(?:_[0-9A-Za-z]+)?$", fo.rstrip("/"))      # state_NNNNN, or state_NNNNN_<tag>: the same d at another Tsurf (its own folder)
        ck, base = os.path.join(fo, "arnoldi.npz"), os.path.join(fo, "stability.npz")
        if not m or not os.path.exists(ck):
            continue
        try:
            tsurf, tmap = None, 5000.0
            if os.path.exists(base):
                with np.load(base) as zb:
                    tsurf = float(zb["p"])
                    tmap = float(zb["dt"]) * int(zb["n_steps"]) if "dt" in zb.files and "n_steps" in zb.files else 5000.0
            else:                                                # a run that has not finished: Tsurf = p of the state it linearised at (the remesh's point of that name)
                tg = re.search(r"_T(\d+)p(\d+)$", fo.rstrip("/"))   # a tagged folder (state_00989_T268p4): its own Tsurf is in the tag (268.4 K), not the remesh state's (269.15 K)
                cand = [] if tg else sorted(glob.glob(f"work/gl_ssa_gl549/remesh_*/seg_*/points/state_{m.group(1)}.npz"))
                if tg:
                    tsurf = float(f"{tg.group(1)}.{tg.group(2)}")
                elif cand:
                    with np.load(cand[0]) as zs:
                        tsurf = float(zs["p"])
            if tsurf is None:
                print(f"skip {fo}: no stability.npz and no remesh state of that name for its Tsurf")
                continue
            with np.load(ck) as z:
                st = ArnoldiState(np.array(z["V"]), np.array(z["H"]), int(z["k"]))
            mu, _, res = ritz(st)
        except Exception as e:                                   # noqa: BLE001
            print(f"skip {fo}: {e}")
            continue
        mu = np.asarray(mu)
        aw = np.abs(mu)
        cx = [i for i in range(len(mu)) if mu[i].imag > 1e-8 * max(aw[i], 1e-300)]
        if not cx:
            continue
        i = max(cx, key=lambda j: aw[j])
        out.append((548.93 - int(m.group(1)) / 10.0, tsurf, float(aw[i]), bool(res[i] <= 1e-3 * aw[i]), os.path.basename(fo.rstrip("/")), tmap))
    return out

import plotly.graph_objects as go


def rows_of(files):
    out = []
    for f in files:
        try:
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    out.append((f, r))
        except OSError as e:
            print(f"skip {f}: {e}")
    return out


def num(v, default=None):
    try:
        x = float(v)
        return default if x != x else x
    except (TypeError, ValueError):
        return default


def sia_head(path=None):
    """the dimensionless SIA steady state (plots/data/sia_profile.npz, as plots/plot_section.py --sia): where its bed turns from cold to temperate (Tb >= 0
    from there to the profile's flotation point = its grounding line), as a fraction of the grounded length. Returns (x_t / x_gl, the temperate
    fraction 1 - x_t / x_gl) or None (no file / no cold-temperate transition)."""
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sia_profile.npz")
    try:
        z = np.load(path)
        x, h, b, tb = z["x"], z["h"], z["bed"], z["Tb"]
    except Exception as e:                                           # noqa: BLE001
        print(f"no SIA state: {e}")
        return None
    fl = h * 920.0 / 1003.27 < -b                                    # RHO_I, RHO_W of case/parameters.lua (plot_section.py)
    i = int(np.argmax(fl)) if fl.any() else len(x) - 1
    warm = tb[:i + 1] >= -1e-9
    if not warm.any() or warm[0]:
        return None
    xt = float(x[int(np.argmax(warm))])
    return xt / float(x[i]), 1.0 - xt / float(x[i])


def running_trackers():
    """the margin trackers that are running now (squeue on tethys) and where each is going: from its slurms/gl_margin_track_<id>.out, the LAST '== step' line
    ('Tsurf a -> b K; the boundary was at d = X km (head x = Y)'), i.e. the boundary it last found (head Y at a) and the Tsurf it is heading for (b).
    [(job id, T_from, head_from, T_to)]; [] if squeue or the logs are not there."""
    import re, subprocess
    try:
        ids = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i %j"], capture_output=True, text=True, timeout=20).stdout.split("\n")
    except Exception:                                              # noqa: BLE001
        return []
    rx = re.compile(r"== step \d+: Tsurf ([-\d.]+) -> ([-\d.]+) K; the boundary was at d = [-\d.]+ km \(head x = ([-\d.]+)\)")
    res = []
    for ln in ids:
        w = ln.split()
        if len(w) < 2 or w[1] != "glmargin":
            continue
        try:
            with open(f"slurms/gl_margin_track_{w[0]}.out") as fh:
                m = rx.findall(fh.read())
        except OSError:
            continue
        if m:
            t0, t1, h = m[-1]
            res.append((w[0], float(t0), float(h), float(t1)))
    return res


def state_path(csvfile, d_km):
    """the state file of a sweep row: <csv folder>/points/state_<d in 100 m>.npz (5 digits; 4 in the older sweeps)"""
    base = os.path.join(os.path.dirname(csvfile), "points")
    k = int(round(d_km * 10))
    for fmt in (f"state_{k:05d}.npz", f"state_{k:04d}.npz"):
        q = os.path.join(base, fmt)
        if os.path.exists(q):
            return q
    return os.path.join(base, f"state_{k:05d}.npz")


def props(path):
    """what the other x variables need from one state: the ice area (km^2, per m of width) between the lower and upper surface to the grounding
    line and to the shelf end, and the mean basal temperature (K) of the grounded bed (length-weighted, divide to grounding line)"""
    from plot_branch_states import extract
    o = extract(path)
    trap = getattr(np, "trapezoid", None) or np.trapz
    res = {"area": None, "area_float": None, "tb": None, "theta": None, "deficit": None, "dmax": None}
    if "xs" in o and "xzb" in o:
        xs, zs, xz, zb = o["xs"], o["zs"], o["xzb"], o["zb"]
        xa = max(xs.min(), xz.min())
        for key, xe in (("area", o.get("x_gl") or xs.max()), ("area_float", max(xs.max(), xz.max()))):
            xg = np.linspace(xa, min(xe, xs.max(), xz.max()), 4000)
            h = np.interp(xg, xs, zs) - np.interp(xg, xz, zb)
            res[key] = float(trap(np.maximum(h, 0.0), xg) / 1e6)
    xb, tb = o["xb"], o["Tb"]
    sel = xb <= (o.get("x_gl") or xb.max())
    if sel.sum() > 1:
        L = xb[sel].max() - xb[sel].min()
        res["tb"] = float(trap(tb[sel], xb[sel]) / L)
        if "xs" in o and "xzb" in o:
            # the melting point of the model: Tm = 273.15 K everywhere (the model has no pressure dependence), and the bed temperature normalised between the surface
            # temperature and Tm: theta = (Tb - Tsurf) / (Tm - Tsurf), 1 on the temperate bed, below 1 on the cold part. Its mean over the grounded bed =
            # temperate fraction + (1 - temperate fraction) * normalised mean of the subtemperate bed. deficit: the mean undercooling Tm - Tb (K).
            H = np.interp(xb[sel], o["xs"], o["zs"]) - np.interp(xb[sel], o["xzb"], o["zb"])
            tm = np.full_like(H, 273.15)
            ts_ = float(o["p"])
            den = np.maximum(tm - ts_, 1e-6)
            th = np.clip((tb[sel] - ts_) / den, 0.0, 1.0)
            res["theta"] = float(trap(th, xb[sel]) / L)
            res["deficit"] = float(trap(np.maximum(tm - tb[sel], 0.0), xb[sel]) / L)
            res["dmax"] = float(np.max(tb[sel] - tm))        # the warmest bed point relative to melting (K): <= 0 for a subtemperate bed, > 0 for a cold-masked bed above melting
    return res


def xvar_values(groups, xvar, cache_f):
    """the other x variable of every sweep row: {(csv file, d km): value}, read from the states (or the json cache: state path -> props), and the
    points (x head km, Tsurf, value) for the interpolation F; the cache is written back"""
    import json
    try:
        with open(cache_f) as fh:
            cache = json.load(fh)
    except (OSError, ValueError):
        cache = {}
    key = "dmax" if xvar == "phi" else xvar
    vals, pts, ncomp, nmiss = {}, [], 0, 0
    for g in groups:
        m = re.match(r"Tsurf_([0-9.]+)_K", g[0])
        auto = g[0] == "Tsurf_auto"
        if not m and not auto:
            continue
        ts = None if auto else float(m.group(1))
        for f, r in rows_of(g[1:]):
            if auto:
                ts = num(r.get("p")) if "p" in r else tsurf_of(f)
                if ts is None:
                    continue
            if str(r.get("converged", "1")).strip() in ("0", "False", ""):
                continue
            d, xh = num(r.get("d_km")), num(r.get("x_head_km"))
            if d is None or xh is None:
                continue
            if xvar == "phi":
                xglr = num(r.get("x_gl_km"), 548.93) or 548.93
                if xh < xglr - 0.05:                 # a temperate patch: the temperate fraction itself, exactly as the fraction map (no state needed)
                    vals[(f, d)] = 1.0 - xh / xglr
                    pts.append((xh, ts, 1.0 - xh / xglr))
                    continue
            pth = state_path(f, d)
            k = os.path.normpath(pth)
            if k in cache and not isinstance(cache[k], dict):
                del cache[k]
            if k not in cache or (key not in cache[k] and os.path.exists(pth)):
                if not os.path.exists(pth):
                    nmiss += 1
                    continue
                try:
                    cache[k] = props(pth)
                    ncomp += 1
                    if ncomp % 20 == 0:
                        print(f"{ncomp} states read ...")
                except Exception as e:                                   # noqa: BLE001
                    print(f"skip {pth}: {e!r}")
                    continue
            v = (cache.get(k) or {}).get(key)
            if v is None:
                nmiss += 1
                continue
            if xvar == "phi":
                v = v / PHI_K                         # no patch: the warmest bed point relative to melting (K) in units of PHI_K
            vals[(f, d)] = v
            pts.append((xh, ts, v))
    with open(cache_f, "w") as fh:
        json.dump(cache, fh)
    print(f"x variable '{xvar}': {len(pts)} rows with a value ({ncomp} states read, {nmiss} rows without a state or cached value); cache {cache_f}")
    return vals, pts


def make_xvar(pts, XG):
    """The other x variable v for the whole fitting code. The edges, the window, the shading and the timescale gradient are FITTED in this variable, so
    each point gets the pseudo head position x' = (v - v_lo) / (v_hi - v_lo) * XG (0 .. XG like the head position, reversed if v falls with the head
    position, so that 'left' and 'right' keep their meaning); the finished figure is converted back to v (unmap_xvar). F(x head, Tsurf) = v is the
    interpolation (radial basis, linear kernel + plane, clipped to the data range +- 35 %) for the things that come as a head position: rows with no
    state, the Arnoldi points, the trackers.  Returns (F, pz, info)."""
    from scipy.interpolate import RBFInterpolator
    agg = {}
    for x, t, v in pts:
        agg.setdefault((round(x, 2), round(t, 3)), []).append(v)
    keys = list(agg)
    P = np.array([(k[0] / 25.0, k[1]) for k in keys])
    V = np.array([np.mean(agg[k]) for k in keys])
    rbf = RBFInterpolator(P, V, kernel="linear", degree=1, smoothing=1e-9)
    lo, hi = float(V.min()), float(V.max())
    clo, chi = lo - 0.35 * (hi - lo), hi + 0.35 * (hi - lo)
    sgn = 1.0 if np.corrcoef(P[:, 0], V)[0, 1] >= 0 else -1.0
    pad = 0.02 * (hi - lo)
    vlo, vhi = lo - pad, hi + pad

    def F(x, t):
        xb, tb = np.broadcast_arrays(np.asarray(x, float), np.asarray(t, float))
        out = np.full(xb.shape, np.nan)
        ok = np.isfinite(xb) & np.isfinite(tb)
        if ok.any():
            out[ok] = np.clip(rbf(np.c_[xb[ok] / 25.0, tb[ok]]), clo, chi)
        return out

    def pz(v):
        u = (np.asarray(v, float) - vlo) / (vhi - vlo) * XG
        return u if sgn > 0 else XG - u

    return F, pz, dict(vlo=vlo, vhi=vhi, sgn=sgn, XG=XG, lo=lo, hi=hi)


def unmap_xvar(fig, info, xvar):
    """back from the pseudo head position to the variable: every trace, heatmap grid (kept increasing) and annotation in data coordinates"""
    vlo, vhi, sgn, XG = info["vlo"], info["vhi"], info["sgn"], info["XG"]

    def back(x):
        u = np.asarray(x, float) / XG if sgn > 0 else 1.0 - np.asarray(x, float) / XG
        return vlo + u * (vhi - vlo)

    for tr in fig.data:
        if tr.x is None:
            continue
        xv = back(np.array(tr.x, dtype=float))
        if tr.type in ("heatmap", "contour"):
            if sgn < 0:
                xv = xv[::-1]
                tr.z = np.asarray(tr.z)[:, ::-1]
            tr.x = xv
        else:
            tr.x = xv
    for an in fig.layout.annotations:
        if an.xref == "x" and an.x is not None:
            an.x = float(back(an.x))
            if an.axref == "x" and an.ax is not None:
                an.ax = float(back(an.ax))
    dv = info["hi"] - info["lo"]
    fig.update_xaxes(range=[info["lo"] - 0.08 * dv, info["hi"] + 0.08 * dv])
    return {"area": "ice area between the lower and upper surface, divide to grounding line (km^2, per m of width)",
            "tb": "mean basal temperature of the grounded bed, divide to grounding line (K)",
            "theta": "thermal index: mean over the grounded bed of (Tb - Tsurf) / (Tm - Tsurf)  (1 = all temperate; = temperate fraction + (1 - f) x normalised mean of the cold bed)",
            "deficit": "mean basal undercooling Tm - Tb over the grounded bed (K; 0 = all temperate)",
            "phi": f"temperate fraction where a patch exists; with none: warmest bed point minus melting (Tb - Tm)max / {PHI_K:g} K (< 0 subtemperate)"}[xvar]


def swap_axes(fig):
    """transpose the finished figure: every trace's x and y, the heatmaps' / contours' grids, the annotations (and arrows) in data coordinates, the axis titles and ranges"""
    for tr in fig.data:
        if tr.x is None or tr.y is None:
            continue
        if tr.type in ("heatmap", "contour"):
            tr.x, tr.y, tr.z = tr.y, tr.x, np.asarray(tr.z).T
        else:
            tr.x, tr.y = tr.y, tr.x
    for an in fig.layout.annotations:
        if an.xref == "x" and an.yref == "y":
            an.x, an.y = an.y, an.x
            if an.axref == "x" and an.ayref == "y":
                an.ax, an.ay = an.ay, an.ax
    xa, ya = fig.layout.xaxis, fig.layout.yaxis
    xt, yt = xa.title.text, ya.title.text
    xr, yr = xa.range, ya.range
    fig.update_xaxes(title_text=yt, range=list(yr) if yr is not None else None, autorange=None if yr is not None else True)
    fig.update_yaxes(title_text=xt, range=list(xr) if xr is not None else None, autorange=None if xr is not None else True)


HYDRO_TS = None                                # --hydro-tsurf T [T ..]: re-solve only the points at these Tsurf (K)
HYDRO_CM = 0.0                                 # --hydro-melt-N: the melt-opening coefficient Cm of N (0 = off, -1 = the ice viscosity)


def resolve_hydro(rowinfo, d0s, out, cfgf=None):
    """--hydro-D0: the steady CS sheet of every point's state re-solved with each D0 (ess/spectrum.py patch_hydrology_cs, the same
    integration the sweeps judged the points by, the other sheet parameters Marine_Term's / CONFIG [hydrology]'s). Returns
    {D0: {(csv, d_km): (ok, status)}}; rows without a state file are left out. Cached in hydro_D0_cache.json beside the page
    (keyed by the state path, its mtime and D0)."""
    import json
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    from ess.case import eval_lua_parameters
    from ess.spectrum import cs_sheet_params, gl_position, patch_hydrology_cs
    from ess.statefile import load_state
    cfg = {}
    if cfgf:
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib
        with open(cfgf, "rb") as fh:
            cfg = tomllib.load(fh)
    hp0 = cs_sheet_params(cfg)
    P = eval_lua_parameters(os.path.join(root, cfg.get("case", {}).get("parameters") or "case/parameters_fine2x.lua"))
    if HYDRO_CM:                                 # the melt-opening term of N: Cm = eta (MPa yr) unless given
        hp0["Cm"] = float(P["viscosity"]) if HYDRO_CM < 0 else HYDRO_CM
        print(f"hydrology: N = (N0 hr + Cm m) / sqrt(h^2 + eps^2), Cm = {hp0['Cm']:.4g} MPa yr (m: melt rate, m/yr of ice)")
    ctag = f"|Cm{hp0['Cm']:g}" if hp0.get("Cm") else ""     # the cache key: unchanged without the melt term
    cf = os.path.join(os.path.dirname(os.path.abspath(out)), "hydro_D0_cache.json")
    try:
        with open(cf) as fh:
            cache = json.load(fh)
    except (OSError, ValueError):
        cache = {}
    res = {d0: {} for d0 in d0s}
    nostate = 0
    import time
    pts_ = sorted({(ri["f"], ri["d"]) for ri in rowinfo if ri["d"] is not None and ri["cold"] == 0
                   and (HYDRO_TS is None or any(abs(ri["ts"] - t) < 0.01 for t in HYDRO_TS))})
    t0_ = time.time()
    print(f"hydrology: {len(pts_)} points to check" + (f" (Tsurf {' '.join(f'{t:g}' for t in HYDRO_TS)} K)" if HYDRO_TS else ""), flush=True)
    for n_, (f, d) in enumerate(pts_, 1):   # thermally forbidden points stay red: not solved
        sp = state_path(f, d)
        if not os.path.exists(sp):
            nostate += 1
            continue
        mt = os.path.getmtime(sp)
        todo = [d0 for d0 in d0s if f"{sp}|{mt:.0f}|{d0:g}{ctag}" not in cache]
        if todo:
            s = load_state(sp)
            xg = gl_position(s.frozen, s.diag)
            for d0 in todo:
                hp = {**hp0, "D0": d0}
                ok, st, _, _ = patch_hydrology_cs(s.diag, s.layout, s.x, s.frozen, xg, d * 1e3, hp, rhoi=P["rhoi"], Lw=P["Lw"],
                                                  rhow=P["rhow"], gravity=P["gravity"])
                cache[f"{sp}|{mt:.0f}|{d0:g}{ctag}"] = [bool(ok), st]
                el = time.time() - t0_
                print(f"  [{n_}/{len(pts_)}] d = {d:g} km, D0 = {d0:g}: {st}  ({el:.0f} s, ~{el / n_ * (len(pts_) - n_):.0f} s left)", flush=True)
        for d0 in d0s:
            ok, st = cache[f"{sp}|{mt:.0f}|{d0:g}{ctag}"]
            res[d0][(f, d)] = (ok, st)
    with open(cf + ".tmp", "w") as fh:
        json.dump(cache, fh)
    os.replace(cf + ".tmp", cf)
    sheet = ", ".join(f"{k} {v:g}" for k, v in hp0.items() if k != "D0")
    for d0 in d0s:
        sts = {}
        for ok, st in res[d0].values():
            sts[st] = sts.get(st, 0) + 1
        print(f"hydrology re-solved with D0 = {d0:g} on the thermally allowed points ({sheet}): " + ", ".join(f"{k} {n}" for k, n in sorted(sts.items()))
              + (f"; {nostate} rows without a state file left out" if nostate else ""))
    return res


def hydro_edge(rowinfo, res_d0, bracket=55.0):
    """the left (hydrological) edge of the consistent window with the re-solved sheets: per Tsurf the smallest consistent x and the
    nearest not-consistent point to its left (within `bracket` km), or the divide. Returns ({T: (x_lo, x_hi)}, [T with no consistent
    point]): the edge lies between x_lo (last forbidden point) and x_hi (first consistent one)."""
    byT = {}
    for ri in rowinfo:
        key = (ri["f"], ri["d"])
        if ri["cold"] > 0:
            k = "red"
        elif key in res_d0:
            k = "green" if res_d0[key][0] else "orange"
        else:
            continue
        byT.setdefault(ri["ts"], []).append((ri["x"], k))
    edge, closed = {}, []
    for t, pts in sorted(byT.items()):
        cons = [x for x, k in pts if k == "green"]
        if not cons:
            if any(k == "orange" for _, k in pts):
                closed.append(t)
            continue
        lo = min(cons)
        nl = [x for x, k in pts if k != "green" and lo - bracket <= x < lo]
        if lo <= 1.0:
            edge[t] = (0.0, lo)
        elif nl:
            edge[t] = (max(nl), lo)
    return edge, closed



def singularity_check(rowinfo, out, near=40.0, fit_km=2.0, skip_km=0.05, ts_only=None):
    """--singularity: the strength of the head singularity next to the THERMAL edge. Near the cold/temperate transition the bed
    temperature is locally T - Tm ~ C r^(1/2) sin(theta/2) (Dirichlet T = Tm downstream, flux continuity upstream), so ONE
    coefficient sets both sides: the melt m ~ a + b / sqrt(s) downstream of the head (b ~ C) and T - Tm ~ C sqrt(-s) upstream of it.
    C > 0: the cold bed just upstream is above melting (thermally forbidden) and the head melts (b > 0); C < 0: the cold side is
    fine but the head refreezes (b < 0: negative melt, N < 0 with the melt-opening term). So the thermal edge should sit where
    b = 0. Per point within `near` km (in d) of each Tsurf's thermal edge: b and a of the melt fit (patch_hydrology_cs, the window
    skip_km .. fit_km downstream of the head) and C of T - Tm = c0 + C sqrt(-s) on the cold bed nodes skip_km .. fit_km upstream of
    it; then per Tsurf the bracket of the thermal edge (last red d, first not-red d) against the bracket of b's sign change.
    Cached in singularity_cache.json beside OUT."""
    import json
    import numpy as np
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    from ess.case import eval_lua_parameters
    from ess.spectrum import T0, _bed, basal_temperature, cs_sheet_params, gl_position, patch_hydrology_cs
    from ess.statefile import load_state
    P = eval_lua_parameters(os.path.join(root, "case/parameters_fine2x.lua"))
    hp = {**cs_sheet_params({}), "melt_fit_km": fit_km, "melt_fit_skip_km": skip_km, "return_bins": True}
    cf = os.path.join(os.path.dirname(os.path.abspath(out)), "singularity_cache.json")
    try:
        with open(cf) as fh:
            cache = json.load(fh)
    except (OSError, ValueError):
        cache = {}
    byT = {}
    for ri in rowinfo:
        if ri["d"] is None or (ts_only and not any(abs(ri["ts"] - t) < 0.01 for t in ts_only)):
            continue
        byT.setdefault(round(ri["ts"], 3), []).append(ri)
    summary = []
    for t, pts in sorted(byT.items()):
        reds = [ri["d"] for ri in pts if ri["cold"] > 0]
        if not reds:
            print(f"Tsurf {t:.2f} K: no thermally forbidden point: no thermal edge")
            continue
        dr = max(reds)                                     # red at small d (the head too close to the grounding line)
        oks = [ri["d"] for ri in pts if ri["cold"] == 0 and ri["d"] > dr]
        do = min(oks) if oks else None
        sel = [ri for ri in pts if abs(ri["d"] - dr) <= near or (do is not None and abs(ri["d"] - do) <= near)]
        rows = []
        for ri in sorted({(r_["f"], r_["d"]): r_ for r_ in sel}.values(), key=lambda r_: r_["d"]):
            sp = state_path(ri["f"], ri["d"])
            if not os.path.exists(sp):
                continue
            key = f"{sp}|{os.path.getmtime(sp):.0f}|{fit_km:g}|{skip_km:g}"
            if key not in cache:
                s = load_state(sp)
                xg = gl_position(s.frozen, s.diag)
                d = ri["d"] * 1e3
                _, _, hrow, _ = patch_hydrology_cs(s.diag, s.layout, s.x, s.frozen, xg, d, hp, rhoi=P["rhoi"], Lw=P["Lw"],
                                                   rhow=P["rhow"], gravity=P["gravity"])
                fit = hrow.get("melt_fit") or {}
                g_ct, xpos, grounded = _bed(s.frozen, s.diag)
                Tb = basal_temperature(s.layout, s.x, g_ct)
                xh = xg - d
                up = xh - xpos
                w = grounded & np.isfinite(Tb) & (up > skip_km * 1e3) & (up < fit_km * 1e3)
                C = c0 = tmax = np.nan
                if w.sum() >= 3:
                    A = np.c_[np.ones(w.sum()), np.sqrt(up[w])]
                    (c0, C), *_ = np.linalg.lstsq(A, Tb[w] - T0, rcond=None)
                    tmax = float(np.max(Tb[w] - T0))
                cache[key] = dict(a=fit.get("a"), b=fit.get("b"), r2=fit.get("r2"), n=fit.get("n"), C=float(C), c0=float(c0),
                                  tmax=tmax)
                with open(cf + ".tmp", "w") as fh:
                    json.dump(cache, fh)
                os.replace(cf + ".tmp", cf)
            v = cache[key]
            rows.append((ri["d"], "red" if ri["cold"] > 0 else "ok", v))
        print(f"\nTsurf {t:.2f} K: thermal edge between d = {dr:g} km (last red) and "
              + (f"{do:g} km (first not red)" if do is not None else "(no not-red point beyond)"))
        print("   d (km)  thermal     b (m/yr m^1/2)      a (m/yr)   r2     C (K/m^1/2)   c0 (K)  max(T-Tm) upstream (K)")
        for d, k, v in rows:
            f_ = lambda z, fmt: (format(z, fmt) if z is not None and z == z else "   n/a")
            print(f"  {d:7.2f}  {k:7s}  {f_(v['b'], '12.4e')}  {f_(v['a'], '11.3e')}  {f_(v['r2'], '5.2f')}  "
                  f"{f_(v['C'], '12.4e')}  {f_(v['c0'], '8.4f')}  {f_(v['tmax'], '8.4f')}")
        bs = [(d, v["b"]) for d, _, v in rows if v.get("b") is not None]
        flip = [(d1, d2) for (d1, b1), (d2, b2) in zip(bs, bs[1:]) if b1 > 0 >= b2]
        if flip:
            lo, hi = flip[0]
            agree = do is not None and lo <= do and hi >= dr
            print(f"  b changes sign (+ to -) between d = {lo:g} and {hi:g} km; thermal edge between {dr:g} and "
                  + (f"{do:g}" if do is not None else "?") + f" km: {'overlap' if agree else 'NO overlap'}")
            summary.append((t, lo, hi, dr, do, agree))
        else:
            sg = sorted({np.sign(b) for _, b in bs})
            print(f"  b does not change sign from + to - over these points (signs {sg})")
            summary.append((t, None, None, dr, do, False))
    print("\nsummary: Tsurf, b sign change bracket (km), thermal edge bracket (km), overlap")
    for t, lo, hi, dr, do, ag in summary:
        print(f"  {t:.2f} K: b {'%g..%g' % (lo, hi) if lo is not None else 'no change'}; thermal {dr:g}..{do if do is not None else '?'}; "
              f"{'yes' if ag else 'no'}")

def main():
    a = sys.argv[1:]
    out = "consistency_map.html"
    frac = "--frac" in a                         # x axis = the fraction of the grounded bed that is temperate, (x_gl - x_head) / x_gl
    if frac:
        a.remove("--frac")
    trackers = "--trackers" in a                     # an arrow for each running margin tracker: from the boundary it last found, towards the Tsurf it is solving for
    if trackers:
        a.remove("--trackers")
    sia, sia_T = "--sia" in a, 278.15                  # the SIA steady state: a marker at its temperate fraction and Tsurf (278.15 K, --sia-tsurf K to change), joined to the data by a dashed line
    if "--sia" in a:
        a.remove("--sia")
    if "--sia-tsurf" in a:
        i = a.index("--sia-tsurf"); sia_T = float(a[i + 1]); del a[i:i + 2]
    global POLY_DEG, LOCAL_K, LOCAL_DEG, MAX_DEG
    xvar, vcache = None, "work/gl_ssa_gl549/consistency_volume_cache.json"
    if "--xvar" in a:
        i = a.index("--xvar"); xvar = a[i + 1]; del a[i:i + 2]
        if xvar not in ("area", "tb", "theta", "deficit", "phi"):
            sys.exit("--xvar area | tb | theta | deficit | phi")
        frac = False
    if "--phi-k" in a:
        i = a.index("--phi-k"); globals()["PHI_K"] = float(a[i + 1]); del a[i:i + 2]
    if "--cache" in a:
        i = a.index("--cache"); vcache = a[i + 1]; del a[i:i + 2]
    labels = "--labels" in a                           # the two region labels "no thermal / hydrology state consistent with ..." (off by default)
    if labels:
        a.remove("--labels")
    ring = []                                          # --ring state_01489,state_00989: those Arnoldi points circled (their stability folders' names)
    if "--ring" in a:
        k_ = a.index("--ring")
        ring = [t for t in a[k_ + 1].split(",") if t]
        del a[k_:k_ + 2]
    green_only = "--green" in a                         # the consistent window plain green: no stability (timescale) shading, Arnoldi points or |mu| = 1 curve
    if green_only:
        a.remove("--green")
    grad_arrows = "--grad-arrows" in a                   # the black arrows along the gradient of ln|mu| in the timescale shading (off by default)
    if grad_arrows:
        a.remove("--grad-arrows")
    flip = "--flip" in a                                # the x axis runs backwards (largest value on the left)
    if flip:
        a.remove("--flip")
    swap = "--noswap" not in a                          # x and y swapped: Tsurf on x, the head position / fraction / area / bed T on y; --noswap for the old layout
    if "--noswap" in a:
        a.remove("--noswap")
    if "--local" in a:
        i = a.index("--local"); LOCAL_K = int(a[i + 1]); del a[i:i + 2]
    if "--local-deg" in a:
        i = a.index("--local-deg"); LOCAL_DEG = int(a[i + 1]); del a[i:i + 2]
    if "--maxdeg" in a:
        i = a.index("--maxdeg"); MAX_DEG = int(a[i + 1]); del a[i:i + 2]
    if "--deg" in a:
        i = a.index("--deg"); POLY_DEG = int(a[i + 1]); del a[i:i + 2]
    if "--out" in a:
        i = a.index("--out"); out = a[i + 1]; del a[i:i + 2]
    json_out = None                                     # --json FILE: the finished figure as JSON too (plots/sweep_profiles.py --map)
    if "--json" in a:
        i = a.index("--json"); json_out = a[i + 1]; del a[i:i + 2]
    hydro_d0s, hydro_cfg = [], None              # --hydro-D0 V [V ..]: the hydrological edge again with the sheet re-solved at each D0
    if "--hydro-D0" in a:
        i = a.index("--hydro-D0"); j = i + 1
        while j < len(a) and not a[j].startswith("--"):
            j += 1
        hydro_d0s = [float(v) for v in a[i + 1:j]]; del a[i:j]
    if "--hydro-config" in a:                    # the [hydrology] of this config for the other sheet parameters (default: Marine_Term's)
        i = a.index("--hydro-config"); hydro_cfg = a[i + 1]; del a[i:i + 2]
    global HYDRO_CM, HYDRO_TS
    if "--hydro-tsurf" in a:                     # --hydro-tsurf T [T ..]: only these Tsurf re-solved
        i = a.index("--hydro-tsurf"); j = i + 1
        while j < len(a) and not a[j].startswith("--"):
            j += 1
        HYDRO_TS = [float(v) for v in a[i + 1:j]]; del a[i:j]
    if "--hydro-melt-N" in a:                    # --hydro-melt-N [CM]: N = (N0 hr + Cm m)/sqrt(h^2 + eps^2), the melt-opening term
        i = a.index("--hydro-melt-N")            # (ess/spectrum.py cs_N); CM in MPa yr, default the ice viscosity (case parameters)
        if i + 1 < len(a) and not a[i + 1].startswith("--"):
            HYDRO_CM = float(a[i + 1]); del a[i:i + 2]
        else:
            HYDRO_CM = -1.0; del a[i:i + 1]      # -1: the viscosity, set in resolve_hydro
    sing = None
    if "--singularity" in a:                     # --singularity [NEAR_KM]: b of the head singularity next to the thermal edge (no page)
        i = a.index("--singularity")
        if i + 1 < len(a) and not a[i + 1].startswith("--") and not a[i + 1].startswith("Tsurf_"):
            sing = float(a[i + 1]); del a[i:i + 2]
        else:
            sing = 40.0; del a[i:i + 1]
    groups, cur = [], []
    for t in a + ["--"]:
        if t == "--":
            if cur:
                groups.append(cur)
            cur = []
        else:
            cur.append(t)
    xvals, F_, pz_ = {}, None, None
    if xvar:
        try:
            xvals, xpts = xvar_values(groups, xvar, vcache)
            if len(xpts) < 6:
                print(f"--xvar {xvar}: only {len(xpts)} rows have a state or a cached value; the x axis stays the head position")
                xvar = None
            else:
                F_, pz_, xinfo = make_xvar(xpts, 548.93)
        except Exception as e:                      # noqa: BLE001
            print(f"--xvar {xvar} failed ({e!r}); the x axis stays the head position")
            xvar = None
    mapx = (lambda x, t: float(pz_(F_(x, t)))) if xvar else (lambda x, t: x)
    cls = {"green": ([], [], [], "consistent"), "orange": ([], [], [], "hydrologically forbidden"), "red": ([], [], [], "thermally forbidden")}
    counts = {k: 0 for k in cls}
    allp = []                                    # (x head km, Tsurf, class) of every point
    rowinfo = []                                 # every plotted row: csv, d, plotted x, Tsurf, cold nodes above melting (for --hydro-D0)
    xgl = 0.0                                    # the grounding line: the head can be anywhere from the divide (0) to it
    for g in groups:
        m = re.match(r"Tsurf_([0-9.]+)_K", g[0])
        auto = g[0] == "Tsurf_auto"
        if not m and not auto:
            sys.exit(f"first item of a group must be Tsurf_<K>_K or Tsurf_auto, got {g[0]}")
        ts = None if auto else float(m.group(1))
        for f, r in rows_of(g[1:]):
            if auto:
                ts = num(r.get("p")) if "p" in r else tsurf_of(f)       # hydro.csv (jobs/gl_temperate_check.cmd) has p in every row
                if ts is None:
                    print(f"skip {f}: no state file beside it to read Tsurf from")
                    continue
            if str(r.get("converged", "1")).strip() in ("0", "False", ""):
                continue
            if str(r.get("hydro_status", "")).strip().startswith("no-diag"):
                print(f"skip {f}: no hydrology diagnostics in the state")
                continue
            xh, d = num(r.get("x_head_km")), num(r.get("d_km"))
            xgl = max(xgl, num(r.get("x_gl_km"), 0.0) or 0.0)
            if xh is None:
                continue
            xh0 = xh                                 # the head position (hover text); xh: what is plotted and fitted
            if xvar:
                vv = xvals.get((f, d))
                xh = float(pz_(vv)) if vv is not None else mapx(xh, ts)
            cold = int(num(r.get("n_cold_above_Tm"), 0) or 0)
            hyd = str(r.get("hydro_ok", "1")).strip() not in ("0", "False")
            k = "red" if cold > 0 else ("orange" if not hyd else "green")
            xs, ys, tx, _ = cls[k]
            xs.append(xh); ys.append(ts)
            tx.append(f"Tsurf {ts:.2f} K<br>head x = {xh0:.2f} km (d = {d if d is None else round(d, 2)} km)<br>"
                      f"Newton its {r.get('newton_its', '')}, rms(F) {num(r.get('rms_F'), float('nan')):.2e}<br>"
                      f"cold nodes above melting: {cold}; hydrology: {r.get('hydro_status', 'n/a')}"
                      + (f"<br>{'fully temperate check (no Newton)' if f.endswith('hydro.csv') else 'bisection' if f.endswith('bisect.csv') else 'sweep'}" ))
            counts[k] += 1
            allp.append((xh, ts, k))
            rowinfo.append(dict(f=f, d=d, x=xh, ts=ts, cold=cold))
    if sing is not None:
        singularity_check(rowinfo, out, near=sing, ts_only=HYDRO_TS)
        return
    fig = go.Figure()
    # the two edges of the consistent window, per Tsurf. A row only marks an edge where that edge is BRACKETED by the data: the left edge
    # (the smallest consistent x) needs a not-consistent point within BRACKET km to its left (or the divide, x ~ 0), the right edge (the largest
    # consistent x) one within BRACKET km to its right. A row with data near one edge only (a margin tracker's) marks that edge alone, never the other;
    # each edge's line joins the rows where it is bracketed.
    REFINED = 5.0       # km: an edge bracketed within this is a refined (bisected) boundary point; the extrapolations are built on these
    BRACKET = 55.0      # km: a not-consistent point farther than this from the consistent run does not bracket the edge (the sweeps' steps are 25-50 km, bisected to 2)
    byT = {}
    for x, t, k in allp:
        byT.setdefault(t, []).append((x, k))
    left, right = {}, {}
    refined_l, refined_r = set(), set()          # the rows whose edge is bracketed within REFINED km (a bisected boundary), not the divide (x ~ 0)
    for t, pts in byT.items():
        cons = [x for x, k in pts if k == "green"]
        if not cons:
            continue
        lo, hi = min(cons), max(cons)
        nl = [lo - x for x, k in pts if k != "green" and lo - BRACKET <= x < lo]
        nr = [x - hi for x, k in pts if k != "green" and hi < x <= hi + BRACKET]
        if lo <= 1.0 or nl:
            left[t] = lo
            if nl and lo > 1.0 and min(nl) <= REFINED:
                refined_l.add(t)
        if nr:
            right[t] = hi
            if min(nr) <= REFINED:
                refined_r.add(t)
    ts_all = sorted(byT)
    if left or right:
        print("left edge per Tsurf: " + ", ".join(f"{t:.2f} K at x = {left[t]:.2f} km" for t in sorted(left)))
        print("right edge per Tsurf: " + ", ".join(f"{t:.2f} K at x = {right[t]:.2f} km" for t in sorted(right)))
    # phase-space shading: every cell of the (x, Tsurf) plane takes the class of its nearest data point (distances in units of
    # LX km and LT K); cells farther than REACH from every point (beyond how far a sweep has got) stay blank
    LX, LT, REACH = 25.0, 1.0, 1.2
    brk = {}
    if allp:
        try:
            import numpy as np
            from scipy.spatial import cKDTree
            P = np.array([(x / LX, t / LT) for x, t, _ in allp])
            code = np.array([{"green": 0, "orange": 1, "red": 2}[k] for _, _, k in allp], float)
            brk = closing_brackets(byT, xgl or 548.93)
            if brk:
                print("the window must close: " + "; ".join(f"{w}: empty at {a:.2f} K, consistent at {b:.2f} K" for w, (a, b) in brk.items()))
            polyL = edge_poly(left, refined_l, xgl or 548.93, brackets=brk, fit="poly")
            polyR = edge_poly(right, refined_r, xgl or 548.93, brackets=brk, fit="poly")
            try:                                                   # the fitted edges, for the margin trackers' first predictions (jobs/gl_margin_track.py edge_prior)
                if xvar:
                    raise RuntimeError("not written for --xvar (the curves are in another variable)")
                import json
                curves = {n: {"T": [round(float(v), 4) for v in pl[0]], "x": [round(float(v), 3) for v in pl[1]]}
                          for n, pl in (("left", polyL), ("right", polyR)) if pl is not None}
                with open(os.path.join(os.path.dirname(os.path.abspath(out)), "edge_curves.json"), "w") as fh:
                    json.dump(curves, fh)
                print(f"edge curves written: {os.path.join(os.path.dirname(os.path.abspath(out)), 'edge_curves.json')}")
            except Exception as e:                                 # noqa: BLE001
                print(f"no edge_curves.json: {e}")
            d_lo, d_hi = min(t for _, t, _ in allp), max(t for _, t, _ in allp)
            t_lo, t_hi = d_lo - 0.6, d_hi + 0.6
            if polyL is not None and polyR is not None:             # the grid reaches the ends of the continued edges, at most 2.5 K beyond the data
                t_lo = max(min(t_lo, max(polyL[0][0], polyR[0][0]) - 0.05), d_lo - 2.5)
                t_hi = min(max(t_hi, min(polyL[0][-1], polyR[0][-1]) + 0.05), d_hi + 2.5)
            if sia and sia_T is not None:
                t_hi = max(t_hi, sia_T + 0.4)                       # the grid (and so the shading) reaches the SIA state's Tsurf
            gx = np.linspace(-0.02 * (xgl or 550.0), 1.02 * (xgl or 550.0), 400)
            gt = np.linspace(t_lo, t_hi, max(160, int(round(160 * (t_hi - t_lo) / (d_hi - d_lo + 1.2)))))
            XX, TT = np.meshgrid(gx, gt)
            dist, idx = cKDTree(P).query(np.c_[XX.ravel() / LX, TT.ravel() / LT])
            if polyL is not None and polyR is not None:
                # the classes from the two (continued) edge curves everywhere on the plot: orange left of the left edge, red right of the right edge,
                # the consistent window between them (the gradient); nothing is left blank
                Z = window_classes(polyL, polyR, gt, XX, xgl or 548.93)
            elif left or right:
                # the rule: at each Tsurf, between the left and the right edge green, left of the left edge orange, right of the right edge red;
                # the edges interpolated linearly in Tsurf between the rows where they are bracketed (nearest value beyond the last row); rows
                # colder than every consistent point: all orange. Cells far from every data point stay blank.
                cons_t = [t for t, pts in byT.items() if any(k == "green" for _, k in pts)]
                # colder than the coldest row where an edge is known: that edge is unknown, so no orange / red is claimed there
                Lg = np.interp(gt, sorted(left), [left[t] for t in sorted(left)], left=-np.inf) if left else np.full(gt.shape, -np.inf)
                Rg = np.interp(gt, sorted(right), [right[t] for t in sorted(right)], left=np.inf) if right else np.full(gt.shape, np.inf)
                C = np.where(XX < Lg[:, None], 1.0, np.where(XX > Rg[:, None], 2.0, 0.0))
                if cons_t:
                    C[gt < min(cons_t) - 1e-9, :] = 1.0
                Z = np.where(dist.reshape(XX.shape) < REACH, C, np.nan)
            else:
                Z = np.where(dist < REACH, code[idx], np.nan).reshape(XX.shape)
            for cid, txt, colr in ((2, "no thermal state consistent<br>with temperate fraction", "#8b1a1a"),
                                   (1, "no hydrology state consistent<br>with temperate fraction", "#8a5200")):
                inc = (Z == cid)
                if inc.any() and labels:
                    # the label sits at the point of that class FARTHEST from any other class (the deepest part of the zone, in
                    # axis-normalised distance), not at its centroid, which for an L-shaped zone lies near its edge
                    from scipy.ndimage import distance_transform_edt
                    dt_ = distance_transform_edt(np.pad(inc, 1, constant_values=False), sampling=(1.0 / len(gt), 1.0 / len(gx)))[1:-1, 1:-1]
                    # a band of even width has many deepest points: take the middle of those within 5% of the deepest
                    jt, it_ = np.nonzero(dt_ >= 0.95 * dt_.max())
                    kk = int(np.argmin(((jt - jt.mean()) / len(gt)) ** 2 + ((it_ - it_.mean()) / len(gx)) ** 2))
                    jk, ik = int(jt[kk]), int(it_[kk])
                    fig.add_annotation(x=float(gx[ik]), y=float(gt[jk]), xref="x", yref="y", text=txt, showarrow=False,
                                       font=dict(size=15, color=colr), bgcolor="rgba(255,255,255,0.55)")
            sp = [] if green_only else stability_points()
            if xvar:
                sp = [(mapx(q[0], q[1]),) + tuple(q[1:]) for q in sp]
            green = (Z == 0.0)
            inw = green
            col = [[0, "rgba(40,170,60,0.28)"], [1 / 3, "rgba(40,170,60,0.28)"], [1 / 3, "rgba(255,150,0,0.28)"],
                   [2 / 3, "rgba(255,150,0,0.28)"], [2 / 3, "rgba(220,30,30,0.28)"], [1, "rgba(220,30,30,0.28)"]]
            if len(sp) >= 3:
                # consistent cells: ln|mu| of the most unstable oscillating mode, interpolated between the Arnoldi points (linear inside their hull, nearest
                # outside it; the points sit on the boundaries so this fills the window between them). White = |mu| 1, red unstable, blue stable.
                from scipy.interpolate import RBFInterpolator
                SP = np.array([(x / LX, t / LT) for x, t, *_ in sp])
                SV = np.array([np.log(a) for _, _, a, *_ in sp])
                Q = np.c_[XX.ravel() / LX, TT.ravel() / LT]
                # a smooth gradient through the Arnoldi values: radial basis (linear kernel) plus a plane, so it keeps sloping beyond the points
                try:
                    V = RBFInterpolator(SP, SV, kernel="linear", degree=1, smoothing=1e-9)(Q).reshape(XX.shape)
                except Exception:                                    # noqa: BLE001  (degenerate point set: plane fit / mean)
                    V = np.full(XX.shape, float(np.mean(SV)))
                amax = max(float(np.max(np.abs(SV))), 0.02)
                Zg = np.where(green, V, np.nan)
                Zo = np.where(green, np.nan, Z)
                # arrows along the gradient of ln|mu| (normal to its lines of constant value, pointing to increasing |mu|), a fixed length on the page:
                # the direction is taken in axis-normalised units so it looks right whatever the x and Tsurf ranges
                gTd, gXd = np.gradient(V, gt, gx)                     # dV/dT (per K), dV/dx (per km)
                xr, tr = gx[-1] - gx[0], gt[-1] - gt[0]
                for tq in (np.arange(np.ceil(gt[0] / 0.6) * 0.6, gt[-1], 0.6) if grad_arrows else []):
                    for xq in np.arange(40.0, gx[-1], 80.0):
                        j, i = int(np.argmin(np.abs(gt - tq))), int(np.argmin(np.abs(gx - xq)))
                        if not (inw[j, i] and inw[max(j - 3, 0), i] and inw[min(j + 3, len(gt) - 1), i]):
                            continue                                  # well inside the consistent window only
                        vx, vy = gXd[j, i] * xr, gTd[j, i] * tr
                        nv = float(np.hypot(vx, vy))
                        if nv < 1e-9:
                            continue
                        L = 0.05                                      # arrow length, fraction of the axis ranges
                        x1, t1 = gx[i] + 0.5 * L * xr * vx / nv, gt[j] + 0.5 * L * tr * vy / nv
                        x0, t0 = gx[i] - 0.5 * L * xr * vx / nv, gt[j] - 0.5 * L * tr * vy / nv
                        fig.add_annotation(x=x1, y=t1, ax=x0, ay=t0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                                           arrowhead=2, arrowsize=1.3, arrowwidth=2, arrowcolor="rgba(20,20,20,0.85)", text="")
                tmap_kyr = sp[0][5] / 1000.0                          # the map time (kyr): sigma = ln|mu| / T, timescale = 1 / sigma = T / ln|mu| (signed: + growth, - decay)
                cb_v, cb_t = [0.0], ["inf"]
                for tau in (3, 5, 10, 20, 50):
                    for sg in (1, -1):
                        v = sg * tmap_kyr / tau
                        if 0.12 * amax <= abs(v) <= amax:          # none too close to white (the labels would overprint)
                            cb_v.append(v); cb_t.append(f"{'+' if sg > 0 else '-'}{tau} kyr")
                o = np.argsort(cb_v); cb_v = [cb_v[k] for k in o]; cb_t = [cb_t[k] for k in o]
                fig.add_trace(go.Heatmap(x=gx, y=gt, z=Zg, zmin=-amax, zmax=amax, zmid=0.0, colorscale="RdBu_r", opacity=0.75, hoverinfo="skip", zsmooth="best",
                                         xgap=0, ygap=0, name="timescale", colorbar=dict(orientation="h", x=0.45, xanchor="center", y=-0.2, yanchor="top", len=0.55, thickness=14,
                                                       tickvals=cb_v, ticktext=cb_t, tickangle=0, tickfont=dict(size=11),
                                                       title=dict(text="timescale of the most unstable oscillating mode<br>(+ growth, - decay; white = marginal; arrows: towards faster growth)", side="top"))))
                # the zero curve: ln|mu| = 0 (|mu| = 1, marginal stability), EXTRAPOLATED from the Arnoldi points: the RBF field above if it changes sign
                # on the plot, else a least-squares PLANE ln|mu| = a + b x + c Tsurf through the points, whose zero line is drawn where it crosses the plot
                if np.nanmin(V) < 0.0 < np.nanmax(V):
                    fig.add_trace(go.Contour(x=gx, y=gt, z=V, contours=dict(start=0.0, end=0.0, size=1.0, coloring="lines", showlabels=False),
                                             line=dict(color="red", width=3, dash="dash"), showscale=False, hoverinfo="skip",
                                             name="|mu| = 1 (marginal, extrapolated)", showlegend=True))
                    print("zero curve |mu| = 1 drawn from the interpolated field (dashed red)")
                else:
                    A = np.c_[np.ones(len(SP)), SP]
                    coef = np.linalg.lstsq(A, SV, rcond=None)[0]            # in the (x / LX, T / LT) units
                    a0, bx, cT = coef[0], coef[1] / LX, coef[2] / LT      # per km, per K
                    print(f"plane fit ln|mu| = {a0:+.3f} {bx:+.5f} x(km) {cT:+.4f} T(K); the fitted RBF field spans {np.nanmin(V):+.3f} to {np.nanmax(V):+.3f}")
                    xs0 = np.linspace(gx[0], gx[-1], 200)
                    drew = False
                    if abs(cT) > 1e-12:
                        T0 = -(a0 + bx * xs0) / cT                           # Tsurf where the plane is 0 at each x
                        ok = (T0 >= gt[0]) & (T0 <= gt[-1])
                        if ok.sum() > 1:
                            fig.add_trace(go.Scatter(x=np.where(ok, xs0, np.nan), y=np.where(ok, T0, np.nan), mode="lines",
                                                     line=dict(color="red", width=3, dash="dash"), name="|mu| = 1 (marginal, plane-extrapolated)", hoverinfo="skip"))
                            drew = True
                    if not drew and abs(bx) > 1e-12:
                        Tm = 0.5 * (gt[0] + gt[-1])
                        X0 = -(a0 + cT * Tm) / bx
                        fig.add_annotation(xref="paper", yref="paper", x=0.01, y=0.01, xanchor="left", yanchor="bottom", showarrow=False, bgcolor="rgba(255,255,255,0.8)",
                                           text=f"plane-extrapolated |mu| = 1 lies off the plot (at x = {X0:.0f} km for Tsurf {Tm:.1f} K)")
                    elif not drew:
                        fig.add_annotation(xref="paper", yref="paper", x=0.01, y=0.01, xanchor="left", yanchor="bottom", showarrow=False, bgcolor="rgba(255,255,255,0.8)",
                                           text="|mu| does not trend to 1 on this plot")
                fig.add_trace(go.Heatmap(x=gx, y=gt, z=Zo, zmin=0, zmax=2, colorscale=col, showscale=False, hoverinfo="skip",
                                         xgap=0, ygap=0, name="shading"))
                fig.add_trace(go.Scatter(x=[p[0] for p in sp], y=[p[1] for p in sp], mode="markers", name=f"Arnoldi points ({len(sp)}; outline green = converged, red = not)",
                                         marker=dict(symbol="star", size=13, color=[float(np.log(p[2])) for p in sp], colorscale="RdBu_r", cmin=-amax, cmax=amax,
                                                     cmid=0.0,
                                                     line=dict(color=["#1a9a2a" if p[3] else "#e01010" for p in sp], width=3)),
                                         hovertext=[f"{p[4]}: Tsurf {p[1]:.2f} K, x = {p[0]:.1f} km<br>|mu| = {p[2]:.4f} (oscillating), timescale {p[5] / np.log(p[2]) / 1000.0:+.1f} kyr" + ("" if p[3] else " - not converged") for p in sp],
                                         hoverinfo="text"))
                rp = [p for p in sp if p[4] in ring]
                if ring:
                    miss = [r_ for r_ in ring if r_ not in [p[4] for p in sp]]
                    if miss:
                        print(f"--ring: no Arnoldi point named {', '.join(miss)} (names: {', '.join(p[4] for p in sp)})")
                if rp:
                    fig.add_trace(go.Scatter(x=[p[0] for p in rp], y=[p[1] for p in rp], mode="markers", name="the modes shown (circled)",
                                             marker=dict(symbol="circle-open", size=30, color="black", line=dict(width=2.5)),
                                             hoverinfo="skip"))
                print("Arnoldi points: " + ", ".join(f"{p[4]} {p[1]:.2f} K x {p[0]:.1f} |mu| {p[2]:.4f}" for p in sp))
            else:
                if sp:
                    print(f"only {len(sp)} Arnoldi point(s): need 3 to interpolate, consistent cells stay green")
                fig.add_trace(go.Heatmap(x=gx, y=gt, z=Z, zmin=0, zmax=2, colorscale=col, showscale=False, hoverinfo="skip",
                                         xgap=0, ygap=0, name="shading"))
        except Exception as e:                     # noqa: BLE001
            print(f"no shading: {e}")
    # every bracketed edge row as a marker; through the refined (bisected) ones a smooth curve, continued beyond its ends (dotted)
    for edge, refined, label, sym in ((left, refined_l, "left", "circle"), (right, refined_r, "right", "diamond")):
        if not edge:
            continue
        et = sorted(edge)
        fig.add_trace(go.Scatter(x=[edge[t] for t in et], y=et, mode="markers", name=f"{label} edge of the consistent window: bracketed rows",
                                 marker=dict(color="#1b7837", size=7, symbol=sym),
                                 hovertext=[f"Tsurf {t:.2f} K: {label} edge at x = {edge[t]:.2f} km" + (" (refined)" if t in refined else "") for t in et],
                                 hoverinfo="text"))
        FITINFO.clear()
        solid, ext = curve_edge(edge, refined, xgl or 548.93, span=SPAN, brackets=brk, fit="poly")
        if solid is None:
            continue
        how = f"degree {FITINFO['deg']} polynomial fit x(T)" if FITINFO.get("deg") else "smooth curve through the refined boundary points"
        fig.add_trace(go.Scatter(x=solid[1], y=solid[0], mode="lines", name=f"{label} edge: {how}",
                                 line=dict(color="#1b7837", width=2.5), hoverinfo="skip"))
        for way, tt, xx in ext:
            if len(xx) < 2 or np.ptp(xx) + np.ptp(tt) < 1e-6:
                continue
            print(f"{label} edge continued {way}: x = {xx[0]:.1f} km at {tt[0]:.2f} K to x = {xx[-1]:.1f} km at {tt[-1]:.2f} K")
            fig.add_trace(go.Scatter(x=xx, y=tt, mode="lines", name=f"{label} edge continued {way}", line=dict(color="#1b7837", width=2, dash="dot"),
                                     hovertext=[f"continued {label} edge: x = {a:.1f} km at {b:.2f} K" for a, b in zip(xx, tt)], hoverinfo="text"))
    if hydro_d0s and rowinfo:
        res = resolve_hydro(rowinfo, hydro_d0s, out, hydro_cfg)
        hcols = ["#6a3d9a", "#1f78b4", "#b15928", "#e7298a"]
        mtag = ", melt term in N" if HYDRO_CM else ""
        for n_, d0 in enumerate(hydro_d0s):
            he, closed = hydro_edge(rowinfo, res[d0])
            c_ = hcols[n_ % len(hcols)]
            sts_ok = {}
            for ri in rowinfo:
                if ri["cold"] == 0 and (ri["f"], ri["d"]) in res[d0]:
                    st_ = res[d0][(ri["f"], ri["d"])][1]
                    sts_ok[st_] = sts_ok.get(st_, 0) + 1
            print(f"D0 = {d0:g}, thermally allowed points only (the ones drawn): " + ", ".join(f"{k} {n}" for k, n in sorted(sts_ok.items())))
            if closed:
                print(f"D0 = {d0:g}: no consistent point at Tsurf " + ", ".join(f"{t:.2f}" for t in closed) + " K (the window is shut there)")
            # every re-solved point as an open marker, coloured by its sheet status with this D0 (the filled points stay the sweeps' own D0)
            stcol = {"ok": "#1a9a2a", "dry": "#ff8c00", "flood": "#2166ac", "fail": "#555555"}
            sym = ["circle-open", "square-open", "diamond-open", "triangle-up-open"][n_ % 4]
            for stn, scol in stcol.items():
                pts = [(ri["x"], ri["ts"]) for ri in rowinfo if ri["cold"] == 0 and res[d0].get((ri["f"], ri["d"]), (None, None))[1] == stn]
                if pts:
                    fig.add_trace(go.Scatter(x=[q[0] for q in pts], y=[q[1] for q in pts], mode="markers",
                                             name=f"D0 = {d0:g}{mtag}: sheet {stn} ({len(pts)})",
                                             marker=dict(symbol=sym, size=14, color=scol, line=dict(width=2.5)),
                                             hovertext=[f"D0 = {d0:g}: sheet {stn}<br>Tsurf {q[1]:.2f} K" for q in pts], hoverinfo="text"))
            if closed:
                fig.add_trace(go.Scatter(x=[(xgl or 548.93) * 0.98] * len(closed), y=closed, mode="markers", name=f"D0 = {d0:g}{mtag}: no consistent point at this Tsurf",
                                         marker=dict(color=c_, size=11, symbol="x"), hovertext=[f"D0 = {d0:g}: every point at {t:.2f} K hydrologically forbidden" for t in closed],
                                         hoverinfo="text"))
            if not he:
                print(f"D0 = {d0:g}: no bracketed hydrological edge")
                continue
            et = sorted(he)
            mid = [0.5 * (he[t][0] + he[t][1]) for t in et]
            print(f"hydrological edge with D0 = {d0:g}: " + ", ".join(f"{t:.2f} K between x = {he[t][0]:.1f} and {he[t][1]:.1f} km" for t in et))
            fig.add_trace(go.Scatter(x=mid, y=et, mode="lines+markers", name=f"left (hydrological) edge with D0 = {d0:g}{mtag} (bracket midpoints)",
                                     line=dict(color=c_, width=2.5, dash="dash"), marker=dict(color=c_, size=7, symbol="square"),
                                     hovertext=[f"D0 = {d0:g}, Tsurf {t:.2f} K: edge between x = {he[t][0]:.1f} (forbidden) and {he[t][1]:.1f} km (consistent)" for t in et],
                                     hoverinfo="text"))
            bx, by = [], []                      # the brackets as short segments (plain x/y, so --frac / the axis swap transform them like every curve)
            for t in et:
                bx += [he[t][0], he[t][1], None]; by += [t, t, None]
            fig.add_trace(go.Scatter(x=bx, y=by, mode="lines+markers", line=dict(color=c_, width=1.2), marker=dict(color=c_, size=6, symbol="line-ns-open"),
                                     name=f"D0 = {d0:g}: bracket (last forbidden .. first consistent point)", hoverinfo="skip"))
    for k, (xs, ys, tx, label) in cls.items():
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=f"{label} ({counts[k]})", text=tx, hoverinfo="text",
                                 marker=dict(color=k, size=9, line=dict(color="black", width=0.5))))
    fig.update_xaxes(range=[-0.02 * (xgl or 550.0), 1.02 * (xgl or 550.0)])      # the full range: divide (x = 0) to the grounding line
    sh = sia_head() if sia and allp and not xvar else None
    if sh is not None:
        xh_sia = sh[0] * (xgl or 548.93)                         # the head position on this run's grounded length
        tl = [min(t for _, t, _ in allp) - 0.6, sia_T if sia_T is not None else max(t for _, t, _ in allp) + 0.6]
        fig.add_trace(go.Scatter(x=[xh_sia, xh_sia], y=tl, mode="lines", line=dict(color="black", width=2.5, dash="dash"),
                                 name=f"SIA steady state: same temperate fraction ({100 * sh[1]:.1f}%)",
                                 hovertext=f"SIA steady state: cold/temperate transition at x = {xh_sia:.1f} km, temperate fraction {sh[1]:.3f} (its Tsurf is not in the file)",
                                 hoverinfo="text"))
        if sia_T is not None:
            fig.add_trace(go.Scatter(x=[xh_sia], y=[sia_T], mode="markers", name=f"SIA steady state (Tsurf {sia_T:g} K, {100 * sh[1]:.1f}% temperate)",
                                     marker=dict(symbol="diamond", size=15, color="black", line=dict(color="white", width=1.5)),
                                     hovertext=f"SIA steady state: Tsurf {sia_T:g} K, cold/temperate transition at x = {xh_sia:.1f} km, temperate fraction {sh[1]:.3f}",
                                     hoverinfo="text"))
        print(f"SIA steady state: cold/temperate transition at x = {xh_sia:.1f} km, temperate fraction {sh[1]:.3f}")
    if trackers:
        pl_ = [q for q in (locals().get("polyL"), locals().get("polyR")) if q is not None]
        for jid, t0, h0, t1 in running_trackers():
            h0 = mapx(h0, t0)
            h1 = h0
            if pl_:                                                # moves along the nearer fitted edge, as the tracker's own first prediction does
                q = min(pl_, key=lambda c: abs(float(np.interp(t0, c[0], c[1])) - h0))
                h1 = h0 + float(np.interp(t1, q[0], q[1]) - np.interp(t0, q[0], q[1]))
            fig.add_trace(go.Scatter(x=[h0], y=[t0], mode="markers+text", text=[jid], textposition="middle right", showlegend=False, hoverinfo="text",
                                     hovertext=f"tracker {jid}: last boundary at Tsurf {t0:g} K, head x = {h0:.1f} km; now solving {t1:g} K",
                                     marker=dict(symbol="circle-open", size=12, color="black", line=dict(width=2))))
            fig.add_annotation(x=h1, y=t1, ax=h0, ay=t0, xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3, arrowsize=1.4, arrowwidth=2.5, arrowcolor="black")
            print(f"tracker {jid}: boundary at {t0:g} K head x = {h0:.1f} km, heading for {t1:g} K (head x about {h1:.1f} km)")
    xtitle = "temperate head position x (km)"
    if frac:
        # x -> f = 1 - x / x_gl: f = 1 the whole grounded bed temperate (head at the divide), f = 0 a patch of zero length. Done on the finished figure,
        # so every curve, point, shading, arrow and edge is transformed the same way (the shading grids are reversed to keep x increasing).
        X_gl = xgl or 548.93
        for tr in fig.data:
            if tr.x is None:
                continue
            xf = 1.0 - np.array(tr.x, dtype=float) / X_gl
            if tr.type in ("heatmap", "contour"):
                tr.x = xf[::-1]
                tr.z = np.asarray(tr.z)[:, ::-1]
            else:
                tr.x = xf
        for an in fig.layout.annotations:
            if an.xref == "x":
                an.x = 1.0 - an.x / X_gl
                if an.ax is not None:
                    an.ax = 1.0 - an.ax / X_gl
        fig.update_xaxes(range=[-0.02, 1.02])
        xtitle = "temperate fraction"
    if xvar:
        xtitle = unmap_xvar(fig, xinfo, xvar)
    fig.update_layout(title="steady-state consistency of the sweep points", xaxis_title=xtitle,
                      yaxis_title="surface temperature Tsurf (K)", height=820, margin=dict(b=200), legend=dict(title="point", x=1.02, xanchor="left", y=1, yanchor="top"), plot_bgcolor="#eef1f8")
    if swap:
        swap_axes(fig)
    if flip:
        rg = fig.layout.xaxis.range
        if rg is not None and len(rg) == 2:
            fig.update_xaxes(range=[rg[1], rg[0]])
        else:
            fig.update_xaxes(autorange="reversed")
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"{out}: " + ", ".join(f"{k} {n}" for k, n in counts.items()))
    if json_out:
        import json
        with open(json_out, "w") as fh:
            json.dump({"fig": json.loads(fig.to_json()), "swap": bool(swap), "frac": bool(frac), "flip": bool(flip),
                       "xvar": xvar, "xgl": 548.93}, fh)
        print(f"{json_out}: the figure as JSON (swap {swap}, frac {frac})")


if __name__ == "__main__":
    main()
