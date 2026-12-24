#!/usr/bin/env python3
"""tau_b against |u_b| at sampled grounded bed nodes (plots/tau_u_scatter.py), one frame every --every-yr years, on one page
with a time slider and play / pause buttons. 2D (tau, u; log-log) or --3d (u, tau and x, y or T_b - T_m).

    python3 plots/tau_u_anim.py FRAMES_seg*.npz [--every-yr 1000] [--tmin T] [--tmax T] [--n 20000] [--x XMIN XMAX]
                                [--3d [--z x|y|T]] [--color T|x|y] [--fixed [--substeps K] [--traj M] [--surface [--surface-points]]] [--config CONFIG.toml] [--seed 0] [--ms 400]
                                [--out FILE.html]

FRAMES: the job_frames / vtu_frames packs (e.g. work/coarse_rect_gl549/ks_old_seg*.npz ks_new_seg*.npz). For each multiple
of --every-yr between the first and the last frame time (within --tmin .. --tmax) the frame nearest it (within half a
step; a frame stands for one time only). tau_b from the model's sliding law at each node, as tau_u_scatter.py
(tau = fcoeff min(exp(-(T - T_m)/dT), cap) |u_b|). --n nodes sampled per frame (the mesh changes where the run remeshed,
so each frame samples its own nodes). Axis and colour ranges fixed over all frames. Overlays (2D): the median tau_b in
bins of log u (per frame), the temperate law tau = fcoeff u and lines of constant friction heat (fixed). --fixed: the same N bed positions in
every frame (chosen at random on the first frame's grounded bed; u and T linearly interpolated from each frame's mesh onto
them; a position under floating ice at some time is left out of that frame), so each point follows one place on the
bed; positions are kept in the same order with NaN where not grounded, so point i is the same place in every
frame. In 2D plotly then slides each point between frames when playing. --substeps K (with --fixed): K frames
interpolated in time between consecutive outputs (u and tau linear in log, T linear) for a smooth 3D animation (plotly
does not tween 3D); the frames lie on smooth curves in time (PCHIP through all the outputs: smooth, no overshoot), not
straight segments. --traj M (with --fixed, default 150, 0: none): the paths of M of the fixed points (those grounded
in at least half the frames), the whole run as faint grey lines and, growing frame by frame, the path up to the
current time (3D: coloured by T_b - T_m; 2D: dark); each path is a smooth curve in time through the outputs (PCHIP,
--traj-res points per interval, default 12). --ms: frame duration when playing (ms).
--surface (with --3d --fixed): the fixed positions triangulated once in bed coordinates (x, y) and drawn as one
surface whose vertices move to (u_b, tau_b, z) each frame with the same triangles (coloured by T_b - T_m); positions not
grounded in every output are left out; log10 axes with decade ticks. --surface-points: the positions on it too.
Sampling: uniform in bed area by default (--fixed: random positions over the grounded bed; otherwise the node nearest each
of uniformly random positions, i.e. nodes weighted by their Voronoi area), so the refined mesh bands are not over-represented; --by-node: nodes picked uniformly (follows the mesh
density).
Cache: the per-output samples are kept in OUT's name + _cache.npz (--cache FILE elsewhere, --no-cache: off); a rerun
recomputes only new outputs (or those whose pack changed) and keeps the --fixed positions. Other --n / --seed / --fixed /
--x: the cache is rebuilt. Values are rounded to 4 significant digits to keep the page small (about n x frames x 5
numbers).
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
YR = 365.25 * 24 * 3600.0


def opt(a, name, n=1, conv=float, default=None):
    if name not in a:
        return a, default
    k = a.index(name)
    v = [conv(x) for x in a[k + 1:k + 1 + n]]
    return a[:k] + a[k + 1 + n:], (v[0] if n == 1 else v)


def r4(v):
    v = np.asarray(v, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(v != 0, np.floor(np.log10(np.abs(v))), 0)
    return np.round(v / 10 ** (m - 3)) * 10 ** (m - 3)


def smooth(tk, V, tq, log=False):
    """V (len(tk), npts) sampled at times tk, at the times tq: a shape-preserving cubic (PCHIP: smooth, no overshoot) in
    time per point, through each point's finite samples (a run of NaN, e.g. under floating ice, breaks the curve: NaN
    there); in log space for log=True (u, tau)"""
    from scipy.interpolate import PchipInterpolator
    W = np.log(V) if log else np.asarray(V, float)
    out = np.full((len(tq), W.shape[1]), np.nan)
    full = np.all(np.isfinite(W), axis=0)
    if full.any() and len(tk) >= 2:
        out[:, full] = PchipInterpolator(tk, W[:, full], axis=0, extrapolate=False)(tq)
    for j in np.flatnonzero(~full):
        f_ = np.isfinite(W[:, j])
        # contiguous runs of finite samples
        edges = np.flatnonzero(np.diff(np.r_[0, f_.astype(int), 0]))
        for a_, b_ in zip(edges[::2], edges[1::2]):
            if b_ - a_ >= 2:
                m_ = (tq >= tk[a_]) & (tq <= tk[b_ - 1])
                out[m_, j] = PchipInterpolator(tk[a_:b_], W[a_:b_, j], extrapolate=False)(tq[m_])
            else:
                out[np.isclose(tq, tk[a_]), j] = W[a_, j]
    return np.exp(out) if log else out


def main():
    a = sys.argv[1:]
    a, every = opt(a, "--every-yr", default=1000.0)
    a, tmin = opt(a, "--tmin", default=-np.inf)
    a, tmax = opt(a, "--tmax", default=np.inf)
    a, n = opt(a, "--n", conv=int, default=20000)
    a, xwin = opt(a, "--x", n=2)
    a, cfgf = opt(a, "--config", conv=str, default=os.path.join(ROOT, "configs", "coarse_rect_gl549.toml"))
    a, seed = opt(a, "--seed", conv=int, default=0)
    a, ms = opt(a, "--ms", conv=int, default=400)
    a, substeps = opt(a, "--substeps", conv=int, default=0)
    a, ntraj = opt(a, "--traj", conv=int, default=150)        # --fixed: trajectories of this many points (0: none)
    a, tres = opt(a, "--traj-res", conv=int, default=12)      # trajectory points per interval between outputs   # --fixed: frames interpolated in time between the outputs
    a, out = opt(a, "--out", conv=str)
    a, cachef_opt = opt(a, "--cache", conv=str)
    use_cache = "--no-cache" not in a
    by_node = "--by-node" in a                   # sample mesh nodes uniformly (old: follows the mesh density)
    a = [v for v in a if v not in ("--no-cache", "--by-node")]
    three = "--3d" in a
    surface = "--surface" in a                   # --3d --fixed: the fixed positions as one surface (triangulated once, in x-y)
    show_pts = "--surface-points" in a           # with --surface: the points too
    a = [v for v in a if v not in ("--surface", "--surface-points")]
    fixed = "--fixed" in a                       # the same bed positions in every frame (fields interpolated onto them)
    a = [v for v in a if v not in ("--3d", "--fixed")]
    a, zsel = opt(a, "--z", conv=str, default="x")
    a, csel = opt(a, "--color", conv=str, default="T")
    files = [f for p in a for f in (sorted(glob.glob(p)) or [p])]
    if not files:
        raise SystemExit(__doc__)
    if zsel not in ("x", "y", "T") or csel not in ("x", "y", "T"):
        raise SystemExit("--z x | y | T, --color T | x | y")
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    with open(cfgf, "rb") as fh:
        cfg = tomllib.load(fh)
    case = cfg.get("case", {})
    for k in ("slide_ybump", "slide_ydip", "slide_ymid", "slide_yside"):
        if float(case.get(k, 0.0) or 0.0) != 0.0:
            raise SystemExit(f"{cfgf}: [case] {k} = {case[k]}: a non-uniform friction factor, not applied here")
    from ess.case import eval_lua_parameters
    pf = os.path.join(ROOT, case.get("parameters") or "case/parameters_fine2x.lua")
    P = eval_lua_parameters(pf)
    fco, dT = float(P["fcoeff"]), float(P["dT"])
    cap = float(cfg.get("lua", {}).get("ess_slide_maxfactor", 0.0) or 0.0)
    print(f"sliding: fcoeff {fco:.4g} MPa yr/m, dT {dT:g} K, cap {cap:g}")

    # every frame of every pack: (time, file, index); then the one nearest each multiple of `every`
    cand = []
    for f in files:
        with np.load(f) as z:
            for k, t in enumerate(np.asarray(z["frame_times"], float)):
                cand.append((t, f, k))
    if not cand:
        raise SystemExit("no frames")
    tc = np.array([c[0] for c in cand])
    lo_m, hi_m = np.ceil(max(tc.min(), tmin) / every), np.floor(min(tc.max(), tmax) / every)
    picks, used = [], set()
    for m in np.arange(lo_m, hi_m + 1) * every:
        i = int(np.argmin(np.abs(tc - m)))
        if abs(tc[i] - m) <= every / 2 and i not in used:
            used.add(i)
            picks.append((m, cand[i]))
    if not picks:
        raise SystemExit(f"no frame near a multiple of {every:g} yr")
    print(f"{len(picks)} frames: {picks[0][0]:g} .. {picks[-1][0]:g} yr every {every:g}")

    rng = np.random.default_rng(seed)
    # the per-output results cached beside the page (--cache FILE; --no-cache): a rerun recomputes only the outputs that
    # are new or whose pack changed; with --fixed the positions are kept. The cache is valid for the same sampling options.
    out = out or os.path.join(os.path.dirname(files[0]), f"tau_u_anim{'_3d_' + zsel if three else ''}_c{csel}{'_fixed' if fixed else ''}.html")
    cachef = cachef_opt or (os.path.splitext(out)[0] + "_cache.npz")
    ckey = repr((n, seed, fixed, tuple(xwin) if xwin else None, round(fco, 12), dT, cap, by_node, "area-interp"))
    cache = {}
    fx = fy = None                                # --fixed: the sampled positions (km), chosen on the first frame
    if use_cache and os.path.exists(cachef):
        try:
            with np.load(cachef, allow_pickle=False) as c:
                if str(c["key"]) == ckey:
                    for nm in c.files:
                        if nm.startswith("e_"):
                            tag = nm[2:].split("__")[0]
                            cache.setdefault(tag, {})[nm[2:].split("__")[1]] = c[nm]
                    if fixed and "fx" in c.files:
                        fx, fy = c["fx"], c["fy"]
                else:
                    print(f"cache {cachef}: other options, not used")
        except Exception as e:                   # noqa: BLE001
            print(f"cache {cachef} not read ({e})")
    data = []
    zcache, tricache = {}, {}
    NEED = ("base_vx", "base_vy", "base_vz", "base_T", "base_mask")
    n_new = 0
    for m, (t, f, k) in picks:
        tag = f"{os.path.basename(f)}#{k}"
        src = f"{os.path.abspath(f)}|{os.path.getmtime(f):.0f}|{k}"
        ce = cache.get(tag)
        if ce is not None and str(ce.get("src")) == src:
            d = {nm: (ce[nm] if nm != "src" else None) for nm in ("u", "tau", "T", "x", "y", "bc", "med")}
            d.update(t=m, tt=t)
            data.append(d)
            continue
        if f not in zcache:                       # each pack read ONCE (z[name] reads the whole array every time)
            zcache.clear()
            with np.load(f) as z:
                zcache[f] = {nm: np.asarray(z[nm]) for nm in ("base_x", "base_y") + NEED if nm in z.files}
        z = zcache[f]
        x, y = z["base_x"] / 1e3, z["base_y"] / 1e3
        g = lambda nm: np.asarray(z[nm][k], float) if nm in z else None
        vx, vy, vz, T, mask = (g(nm) for nm in NEED)
        u = np.sqrt(vx ** 2 + vy ** 2 + (vz if vz is not None else 0.0) ** 2)
        if fixed:
            if f not in tricache:                 # one mesh per pack (a remesh starts a new segment / pack)
                from matplotlib.tri import Triangulation
                tricache.clear()
                tri = Triangulation(x, y)
                tricache[f] = (tri, tri.get_trifinder())
            from matplotlib.tri import LinearTriInterpolator
            tri, tf_ = tricache[f]
            if fx is None:
                okn = (mask >= 0) & (u > 0) & ((x >= xwin[0]) & (x <= xwin[1]) if xwin else True)
                if by_node:
                    s0 = rng.choice(np.flatnonzero(okn), min(n, int(okn.sum())), replace=False)
                    fx, fy = x[s0], y[s0]
                else:                             # uniform in area: random (x, y) over the grounded bed of this frame
                    x0_, x1_ = (xwin if xwin else (x[okn].min(), x[okn].max()))
                    y0_, y1_ = y.min(), y.max()
                    gm = LinearTriInterpolator(tri, mask, trifinder=tf_)
                    got_x, got_y, tries = [], [], 0
                    while sum(len(v) for v in got_x) < n and tries < 50:
                        cx = rng.uniform(x0_, x1_, 4 * n); cy = rng.uniform(y0_, y1_, 4 * n)
                        mv = np.asarray(gm(cx, cy).filled(np.nan))
                        keep = np.isfinite(mv) & (mv >= -1e-6)
                        got_x.append(cx[keep]); got_y.append(cy[keep]); tries += 1
                    fx, fy = np.concatenate(got_x)[:n], np.concatenate(got_y)[:n]
                print(f"--fixed: {len(fx)} positions, {'random nodes' if by_node else 'uniform in area over the grounded bed'}")
            ip = lambda v: np.asarray(LinearTriInterpolator(tri, v, trifinder=tf_)(fx, fy).filled(np.nan), float)
            u, T, mask = ip(u), ip(T), ip(mask)
            x, y = fx, fy
        Tr = np.minimum(T - 273.15, 0.0)
        fac = np.exp(-Tr / dT)
        if cap > 0:
            fac = np.minimum(fac, cap)
        tau = fco * fac * u * 1e3
        if fixed:                                 # all positions, in the same order every frame (point i = the same place);
            sel = (mask >= -1e-6) & np.isfinite(tau) & (u > 0)    # under floating ice / off the mesh: NaN (not drawn)
            u, tau, Tr = np.where(sel, u, np.nan), np.where(sel, tau, np.nan), np.where(sel, Tr, np.nan)
            idx = np.arange(len(u))
        else:
            sel = (mask >= 0) & np.isfinite(tau) & (u > 0)
            if xwin:
                sel &= (x >= xwin[0]) & (x <= xwin[1])
            idx = np.flatnonzero(sel)
            if len(idx) > n:
                if by_node:
                    idx = rng.choice(idx, n, replace=False)
                else:                             # uniform in area: n random positions over this frame's grounded bed
                    # (in the x window), u and T linearly interpolated there from the mesh; tau from them. Not the
                    # nearest nodes: with n near the node count that collapses into every node once (the mesh density)
                    if f not in tricache:
                        from matplotlib.tri import Triangulation
                        tricache.clear()
                        tri_ = Triangulation(x, y)
                        tricache[f] = (tri_, tri_.get_trifinder())
                    from matplotlib.tri import LinearTriInterpolator
                    tri_, tf_ = tricache[f]
                    x0_, x1_ = x[idx].min(), x[idx].max()
                    y0_, y1_ = y.min(), y.max()
                    gm = LinearTriInterpolator(tri_, mask, trifinder=tf_)
                    got_x, got_y, tries = [], [], 0
                    while sum(len(v) for v in got_x) < n and tries < 50:
                        cx = rng.uniform(x0_, x1_, 4 * n); cy = rng.uniform(y0_, y1_, 4 * n)
                        mv = np.asarray(gm(cx, cy).filled(np.nan))
                        keep = np.isfinite(mv) & (mv >= -1e-6)
                        got_x.append(cx[keep]); got_y.append(cy[keep]); tries += 1
                    px, py = np.concatenate(got_x)[:n], np.concatenate(got_y)[:n]
                    ip = lambda v: np.asarray(LinearTriInterpolator(tri_, v, trifinder=tf_)(px, py).filled(np.nan), float)
                    u, T = ip(u), ip(T)
                    Tr = np.minimum(T - 273.15, 0.0)
                    fac = np.exp(-Tr / dT)
                    if cap > 0:
                        fac = np.minimum(fac, cap)
                    tau = fco * fac * u * 1e3
                    x, y = px, py
                    idx = np.flatnonzero(np.isfinite(tau) & (u > 0))
        d = dict(t=m, tt=t, u=u[idx], tau=tau[idx], T=Tr[idx], x=x[idx], y=y[idx])
        okm = np.isfinite(d["u"]) & np.isfinite(d["tau"])
        lu = np.log10(np.maximum(d["u"][okm], 1e-6))
        tu = d["tau"][okm]
        edges = np.linspace(lu.min(), lu.max(), 31)
        bc, med = [], []
        for i in range(30):
            m_ = (lu >= edges[i]) & ((lu < edges[i + 1]) if i < 29 else (lu <= edges[i + 1]))
            if m_.sum() >= 10:
                bc.append(10 ** (0.5 * (edges[i] + edges[i + 1])))
                med.append(float(np.median(tu[m_])))
        d["bc"], d["med"] = np.array(bc), np.array(med)
        temp = d["T"][np.isfinite(d["T"])] >= -1e-3
        print(f"  {m:g} yr ({os.path.basename(f)} #{k}, t {t:g}): {sel.sum()} {'of the fixed positions grounded' if fixed else 'grounded nodes'}"
              f"{'' if fixed else f', {len(idx)} sampled'}, temperate {100 * temp.mean():.0f}%")
        data.append(d)
        cache[tag] = dict(src=np.array(src), **{nm: d[nm] for nm in ("u", "tau", "T", "x", "y", "bc", "med")})
        n_new += 1
    print(f"{len(picks) - n_new} outputs from the cache, {n_new} computed")
    if use_cache and n_new:
        rec = {"key": np.array(ckey)}
        if fixed and fx is not None:
            rec.update(fx=fx, fy=fy)
        for tag, ce in cache.items():
            for nm, v in ce.items():
                rec[f"e_{tag}__{nm}"] = np.asarray(v)
        np.savez(cachef + ".tmp.npz", **rec)
        os.replace(cachef + ".tmp.npz", cachef)
        print(f"cache: {cachef} ({os.path.getsize(cachef) / 1e6:.1f} MB)")

    base = data                                  # the model outputs (the trajectories are drawn through these)
    tk = np.array([d["t"] for d in base], float)
    if substeps > 0:
        if not fixed:
            raise SystemExit("--substeps needs --fixed (the same points in every frame)")
        # frames between the outputs: each point's u, tau (in log) and T on a smooth (PCHIP) curve in time through
        # all the outputs, not straight segments between neighbours
        tq = np.concatenate([np.linspace(tk[i], tk[i + 1], substeps + 2)[:-1] for i in range(len(tk) - 1)] + [tk[-1:]])
        Ui = smooth(tk, np.array([d["u"] for d in base]), tq, log=True)
        Ai = smooth(tk, np.array([d["tau"] for d in base]), tq, log=True)
        Ti = np.minimum(smooth(tk, np.array([d["T"] for d in base]), tq), 0.0)
        dense = []
        for q_, tt_ in enumerate(tq):
            i = min(int(np.searchsorted(tk, tt_, side="right")) - 1, len(tk) - 2)
            w = (tt_ - tk[i]) / (tk[i + 1] - tk[i])
            d0_, d1_ = base[i], base[i + 1]
            di = dict(t=tt_, tt=None, x=d0_["x"], y=d0_["y"], u=Ui[q_], tau=Ai[q_], T=Ti[q_])
            di["bc"] = (1 - w) * d0_["bc"] + w * d1_["bc"] if len(d0_["bc"]) == len(d1_["bc"]) else d0_["bc"]
            di["med"] = (1 - w) * d0_["med"] + w * d1_["med"] if len(d0_["med"]) == len(d1_["med"]) else d0_["med"]
            dense.append(di)
        print(f"{substeps} frames between each pair of outputs (smooth in time): {len(dense)} frames")
        data = dense
    allu = np.concatenate([d["u"] for d in data])
    allu = allu[np.isfinite(allu)]
    allt = np.concatenate([d["tau"] for d in data])
    allt = allt[np.isfinite(allt)]
    ulo, uhi = np.percentile(allu, 0.2) / 2, allu.max() * 1.5
    tlo, thi = max(np.percentile(allt, 0.5) / 3, 1e-3), np.percentile(allt, 99.8) * 2
    rngs = {"x": (min(np.nanmin(d["x"]) for d in data), max(np.nanmax(d["x"]) for d in data)),
            "y": (min(np.nanmin(d["y"]) for d in data), max(np.nanmax(d["y"]) for d in data))}
    _allT = np.concatenate([np.asarray(d["T"], float).ravel() for d in data])
    _allT = _allT[np.isfinite(_allT)]
    # T colours from the data (all frames): the 1st percentile (the coldest outliers saturate) .. the warmest value
    TLO = float(np.percentile(_allT, 1)) if _allT.size else -2.0
    THI = float(_allT.max()) if _allT.size else 0.0
    if THI - TLO < 1e-6:
        TLO = THI - 1e-3
    rngs["T"] = (TLO, THI)
    print(f"colour: T_b - T_m {TLO:.3f} .. {THI:.3f} K (data min {float(_allT.min()):.3f})")
    cols = {"x": ("Viridis", "x (km)"), "y": ("Twilight", "y (km)"), "T": ("RdBu_r", "T_b - T_m (K)")}

    def cval(d):
        return np.maximum(d["T"], TLO) if csel == "T" else d[csel]

    def marker(d, size):
        return dict(size=size, opacity=0.75, color=r4(cval(d)), colorscale=cols[csel][0], cmin=rngs[csel][0],
                    cmax=rngs[csel][1], colorbar=dict(title=cols[csel][1]))

    custom = lambda d: np.c_[r4(d["x"]), r4(d["y"]), r4(d["T"])]
    hov = "x %{customdata[0]} km, y %{customdata[1]} km<br>u %{x:.3g} m/yr, tau %{y:.3g} kPa<br>T_b - T_m %{customdata[2]} K<extra></extra>"

    import plotly.graph_objects as go
    d0 = data[0]
    # trajectories (--fixed): ntraj of the fixed points, those grounded in most frames first; paths as one trace with NaN breaks
    tj = None
    if fixed and ntraj > 0:
        U = np.array([d["u"] for d in base]); TA = np.array([d["tau"] for d in base]); TT = np.array([d["T"] for d in base])
        valid = np.isfinite(U).sum(0)
        cand_ = np.flatnonzero(valid >= max(2, int(0.5 * len(base))))
        sel_ = rng.choice(cand_, min(ntraj, len(cand_)), replace=False) if len(cand_) else np.array([], int)
        # each path a smooth curve in time (PCHIP through the outputs), tres points per interval
        tf = np.concatenate([np.linspace(tk[i], tk[i + 1], tres + 1)[:-1] for i in range(len(tk) - 1)] + [tk[-1:]])
        Uf = smooth(tk, U[:, sel_], tf, log=True)
        Af = smooth(tk, TA[:, sel_], tf, log=True)
        Tf = np.minimum(smooth(tk, TT[:, sel_], tf), 0.0)
        Zf = Tf if zsel == "T" else np.broadcast_to(np.asarray(base[0][zsel])[sel_], Uf.shape)
        tj = dict(t=tf, U=Uf, TA=Af, Z=Zf, T=Tf)
        print(f"trajectories: {len(sel_)} points, smooth in time, {len(tf)} points each")

    def paths(t_now, three_):
        """the trajectories from the start up to time t_now (the whole run: inf), joined into one trace's arrays
        (NaN between points)"""
        cut = tj["t"] <= t_now + 1e-6
        nan = np.full((1, tj["U"].shape[1]), np.nan)
        X_ = np.vstack([tj["U"][cut], nan]).T.ravel()
        Y_ = np.vstack([tj["TA"][cut], nan]).T.ravel()
        Z_ = np.vstack([tj["Z"][cut], nan]).T.ravel()
        C_ = np.vstack([np.maximum(tj["T"][cut], TLO), nan]).T.ravel()
        return r4(X_), r4(Y_), r4(Z_), np.nan_to_num(C_, nan=-1.0)
    if three and surface:
        if not fixed:
            raise SystemExit("--surface needs --fixed (the same positions, so the same triangles, in every frame)")
        # the fixed positions triangulated ONCE in bed coordinates (x, y); each frame moves the vertices to (u, tau, z)
        # with the same triangles, so the bed's connections are kept. Positions not grounded in every output are left
        # out (so the triangles never change). Axes: log10 u and log10 tau on linear axes (decade ticks), since
        # plotly's log axes do not carry a mesh.
        from matplotlib.tri import Triangulation
        Ub = np.array([dd["u"] for dd in base]); Ab = np.array([dd["tau"] for dd in base])
        keep = np.all(np.isfinite(Ub) & np.isfinite(Ab), axis=0)
        px, py = np.asarray(base[0]["x"])[keep], np.asarray(base[0]["y"])[keep]
        tri = Triangulation(px, py)
        tr_ = tri.triangles
        el = np.max(np.c_[np.hypot(px[tr_[:, 0]] - px[tr_[:, 1]], py[tr_[:, 0]] - py[tr_[:, 1]]),
                          np.hypot(px[tr_[:, 1]] - px[tr_[:, 2]], py[tr_[:, 1]] - py[tr_[:, 2]]),
                          np.hypot(px[tr_[:, 2]] - px[tr_[:, 0]], py[tr_[:, 2]] - py[tr_[:, 0]])], axis=1)
        tr_ = tr_[el < 4.0 * np.median(el)]      # drop the long slivers Delaunay adds along the strip's edges
        print(f"surface: {keep.sum()} of {len(keep)} positions grounded in every output, {len(tr_)} triangles")
        L = lambda v: np.log10(np.asarray(v, float)[keep])
        zof = lambda d: np.asarray(d["T"] if zsel == "T" else d[zsel], float)[keep]

        def mesh(d, first=False):
            kw = dict(x=r4(L(d["u"])), y=r4(L(d["tau"])), z=r4(zof(d)), intensity=r4(np.maximum(np.asarray(d["T"])[keep], TLO)))
            if first:
                kw.update(i=tr_[:, 0], j=tr_[:, 1], k=tr_[:, 2], colorscale="RdBu_r", cmin=TLO, cmax=THI,
                          colorbar=dict(title="T_b - T_m (K)"), name="bed surface", showscale=True, flatshading=False,
                          lighting=dict(ambient=0.7, diffuse=0.5, specular=0.1), hoverinfo="skip")
            return go.Mesh3d(**kw)

        def pts_l(d):
            return go.Scatter3d(x=r4(np.log10(d["u"])), y=r4(np.log10(d["tau"])), z=r4(np.asarray(d["T"] if zsel == "T" else d[zsel])),
                                mode="markers", marker=dict(size=1.5, color="black", opacity=0.4), name="positions", hoverinfo="skip")
        traces = [mesh(d0, True)]
        upd = [0]
        if show_pts:
            traces.append(pts_l(d0)); upd.append(len(traces) - 1)
        if zsel == "T":
            ug = np.logspace(np.log10(ulo), np.log10(uhi), 60)
            traces.append(go.Scatter3d(x=np.log10(ug), y=np.log10(fco * ug * 1e3), z=np.zeros_like(ug), mode="lines",
                                       line=dict(color="#1f78b4", width=5), name="temperate law tau = fcoeff u"))
        if tj is not None:
            def lpaths(t_):
                X_, Y_, Z_, C_ = paths(t_, True)
                with np.errstate(divide="ignore", invalid="ignore"):
                    return r4(np.log10(X_)), r4(np.log10(Y_)), Z_, C_
            X_, Y_, Z_, C_ = lpaths(np.inf)
            traces.append(go.Scatter3d(x=X_, y=Y_, z=Z_, mode="lines", line=dict(color="rgba(60,60,60,0.35)", width=1),
                                       name=f"trajectories ({tj['U'].shape[1]} points, whole run)", hoverinfo="skip"))

            def trail_l(t_):
                X_, Y_, Z_, C_ = lpaths(t_)
                return go.Scatter3d(x=X_, y=Y_, z=Z_, mode="lines", name="trajectories up to t", hoverinfo="skip",
                                    line=dict(color="black", width=3))
            traces.append(trail_l(d0["t"])); upd.append(len(traces) - 1)
        fig = go.Figure(data=traces)
        frames = [go.Frame(name=f"{d['t']:.0f}", data=[mesh(d)] + ([pts_l(d)] if show_pts else []) + ([trail_l(d["t"])] if tj is not None else []),
                           traces=upd, layout=dict(title=f"bed surface in (u_b, tau_b, {zsel}): t = {d['t']:.0f} yr"))
                  for d in data]
        dec = lambda lo_, hi_: list(range(int(np.floor(np.log10(lo_))), int(np.ceil(np.log10(hi_))) + 1))
        du, dt_ = dec(ulo, uhi), dec(tlo, thi)
        zr = {"x": rngs["x"], "y": rngs["y"], "T": (TLO, THI + 0.05)}[zsel]
        fig.update_layout(scene=dict(xaxis=dict(title="|u_b| (m/yr)", range=[np.log10(ulo), np.log10(uhi)], tickvals=du,
                                                ticktext=[f"{10.0 ** e:g}" for e in du]),
                                     yaxis=dict(title="tau_b (kPa)", range=[np.log10(tlo), np.log10(thi)], tickvals=dt_,
                                                ticktext=[f"{10.0 ** e:g}" for e in dt_]),
                                     zaxis=dict(title={"x": "x (km)", "y": "y (km)", "T": "T_b - T_m (K)"}[zsel], range=list(zr)),
                                     camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9)), aspectmode="cube"),
                          height=900)
    elif three:
        def pts(d):
            return go.Scatter3d(x=r4(d["u"]), y=r4(d["tau"]), z=r4(d[zsel] if zsel != "T" else d["T"]), mode="markers",
                                marker=marker(d, 2), customdata=custom(d), hovertemplate=hov, name="bed nodes")
        ug = np.logspace(np.log10(ulo), np.log10(uhi), 60)
        zlaw = {"T": np.zeros_like(ug)}.get(zsel)
        traces = [pts(d0)]
        if zlaw is not None:
            traces.append(go.Scatter3d(x=ug, y=fco * ug * 1e3, z=zlaw, mode="lines", line=dict(color="#1f78b4", width=5),
                                       name="temperate law tau = fcoeff u"))
        upd = [0]
        if tj is not None:
            X_, Y_, Z_, C_ = paths(np.inf, True)
            traces.append(go.Scatter3d(x=X_, y=Y_, z=Z_, mode="lines", line=dict(color="rgba(120,120,120,0.25)", width=1),
                                       name=f"trajectories ({tj['U'].shape[1]} points, whole run)", hoverinfo="skip"))

            def trail(t_):
                X_, Y_, Z_, C_ = paths(t_, True)
                return go.Scatter3d(x=X_, y=Y_, z=Z_, mode="lines", name="trajectories up to t", hoverinfo="skip",
                                    line=dict(color=C_, colorscale="RdBu_r", cmin=TLO, cmax=THI, width=3))
            traces.append(trail(d0["t"]))
            upd.append(len(traces) - 1)
        n3d = len(traces)                         # traces 0 .. n3d-1: the 3D view; the last: its 2D twin (tau against u)

        def pts2(d, first=False):                # visible only set on the initial trace: a frame must not reset it
            kw = dict(visible=False) if first else {}
            return go.Scatter(x=r4(d["u"]), y=r4(d["tau"]), mode="markers", marker=marker(d, 4), customdata=custom(d),
                              hovertemplate=hov, name="bed nodes (2D)", xaxis="x", yaxis="y", **kw)
        traces.append(pts2(d0, True))
        i2d = len(traces) - 1
        upd.append(i2d)
        fig = go.Figure(data=traces)
        frames = [go.Frame(name=f"{d['t']:.0f}",
                           data=[pts(d)] + ([trail(d["t"])] if tj is not None else []) + [pts2(d)], traces=upd,
                           layout=dict(title=f"tau_b, |u_b| and {zsel}: t = {d['t']:.0f} yr")) for k_, d in enumerate(data)]
        fig.update_xaxes(type="log", title="basal speed |u_b| (m/yr)", range=[np.log10(ulo), np.log10(uhi)], visible=False)
        fig.update_yaxes(type="log", title="basal shear stress tau_b (kPa)", range=[np.log10(tlo), np.log10(thi)], visible=False)
        zr = {"x": rngs["x"], "y": rngs["y"], "T": (TLO, THI + 0.05)}[zsel]
        fig.update_layout(scene=dict(xaxis=dict(type="log", title="|u_b| (m/yr)", range=[np.log10(ulo), np.log10(uhi)]),
                                     yaxis=dict(type="log", title="tau_b (kPa)", range=[np.log10(tlo), np.log10(thi)]),
                                     zaxis=dict(title={"x": "x (km)", "y": "y (km)", "T": "T_b - T_m (K)"}[zsel], range=list(zr)),
                                     camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9)), aspectmode="cube"),
                          height=900)
    else:
        def pts(d):
            return go.Scatter(x=r4(d["u"]), y=r4(d["tau"]), mode="markers", marker=marker(d, 4), customdata=custom(d),
                              hovertemplate=hov, name="bed nodes")

        def medtr(d):
            return go.Scatter(x=r4(d["bc"]), y=r4(d["med"]), mode="lines+markers", line=dict(color="black", width=3),
                              marker=dict(size=5, color="black"), name="median tau_b in bins of log u")
        ug = np.logspace(np.log10(ulo), np.log10(uhi), 100)
        traces = [pts(d0), medtr(d0),
                  go.Scatter(x=ug, y=fco * ug * 1e3, mode="lines", line=dict(color="#1f78b4", width=2, dash="dash"),
                             name="temperate law tau = fcoeff u (lower bound)")]
        if cap > 0:                                # the cold cap: every bed point lies between the two lines
            traces.append(go.Scatter(x=ug, y=fco * cap * ug * 1e3, mode="lines", line=dict(color="#b2182b", width=2, dash="dash"),
                                     name=f"cold cap tau = {cap:g} fcoeff u (upper bound; T_b <= T_m - {dT * np.log(cap):.2f} K)"))
        for qq in (10, 30, 100):
            traces.append(go.Scatter(x=ug, y=qq * 1e-3 * YR / ug / 1e3, mode="lines", line=dict(color="grey", width=1, dash="dot"),
                                     name=f"tau u = {qq} mW/m2"))
        upd = [0, 1]
        if tj is not None:
            X_, Y_, _, _ = paths(np.inf, False)
            traces.append(go.Scatter(x=X_, y=Y_, mode="lines", line=dict(color="rgba(120,120,120,0.3)", width=1),
                                     name=f"trajectories ({tj['U'].shape[1]} points, whole run)", hoverinfo="skip"))

            def trail(t_):
                X_, Y_, _, _ = paths(t_, False)
                return go.Scatter(x=X_, y=Y_, mode="lines", line=dict(color="rgba(30,30,30,0.8)", width=1.5),
                                  name="trajectories up to t", hoverinfo="skip")
            traces.append(trail(d0["t"]))
            upd.append(len(traces) - 1)
        fig = go.Figure(data=traces)
        frames = [go.Frame(name=f"{d['t']:.0f}", data=[pts(d), medtr(d)] + ([trail(d["t"])] if tj is not None else []),
                           traces=upd, layout=dict(title=f"tau_b against |u_b|: t = {d['t']:.0f} yr"))
                  for k_, d in enumerate(data)]
        fig.update_xaxes(type="log", title="basal speed |u_b| (m/yr)", range=[np.log10(ulo), np.log10(uhi)])
        fig.update_yaxes(type="log", title="basal shear stress tau_b (kPa)", range=[np.log10(tlo), np.log10(thi)])
        fig.update_layout(height=820)
    fig.frames = frames
    tw = int(0.9 * ms) if (fixed and not three) else 0          # 2D + fixed points: plotly slides each point between frames
    steps = [dict(method="animate", label=f"{d['t']:.0f}",
                  args=[[f"{d['t']:.0f}"], dict(mode="immediate", frame=dict(duration=tw, redraw=three),
                                                 transition=dict(duration=tw, easing="linear"))])
             for d in data]
    fig.update_layout(
        title=f"tau_b against |u_b|: t = {d0['t']:.0f} yr", template="plotly_white",
        legend=dict(orientation="h", x=0, y=-0.22), margin=dict(b=160),
        updatemenus=[dict(type="buttons", direction="left", x=0.0, xanchor="left", y=-0.08, yanchor="top", showactive=False,
                          buttons=[dict(label="play", method="animate",
                                        args=[None, dict(frame=dict(duration=ms, redraw=three), transition=dict(duration=tw, easing="linear"),
                                                         fromcurrent=True, mode="immediate")]),
                                   dict(label="pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, x=0.12, len=0.88, y=-0.06, yanchor="top", currentvalue=dict(prefix="t = ", suffix=" yr"),
                      steps=steps)])
    # view buttons: log / linear axes; for the 3D scatter also a 2D view (looking down the third axis, orthographic, so it
    # drops out: tau against u) and back to 3D
    lr_u, lr_t = [np.log10(ulo), np.log10(uhi)], [np.log10(tlo), np.log10(thi)]
    menus = list(fig.layout.updatemenus)
    if three and not surface:
        ax = "scene."
        lin = {"type": "linear", "autorange": True}
        scale_btns = [dict(label="log", method="relayout",
                           args=[{"scene.xaxis.type": "log", "scene.yaxis.type": "log", "scene.xaxis.range": lr_u,
                                  "scene.yaxis.range": lr_t, "xaxis.type": "log", "yaxis.type": "log",
                                  "xaxis.range": lr_u, "yaxis.range": lr_t}]),
                      dict(label="linear", method="relayout",
                           args=[{"scene.xaxis.type": "linear", "scene.yaxis.type": "linear",
                                  "scene.xaxis.autorange": True, "scene.yaxis.autorange": True,
                                  "xaxis.type": "linear", "yaxis.type": "linear", "xaxis.autorange": True, "yaxis.autorange": True}])]
        menus.append(dict(type="buttons", direction="left", x=0.0, xanchor="left", y=1.06, yanchor="bottom", showactive=True,
                          buttons=scale_btns))
        ntr = len(fig.data)
        vis3 = [True] * (ntr - 1) + [False]
        vis2 = [False] * (ntr - 1) + [True]
        menus.append(dict(type="buttons", direction="left", x=0.25, xanchor="left", y=1.06, yanchor="bottom", showactive=True,
                          buttons=[dict(label="3D", method="update",
                                        args=[{"visible": vis3}, {"scene.domain": {"x": [0, 1], "y": [0, 1]},
                                                                  "scene.xaxis.visible": True, "scene.yaxis.visible": True,
                                                                  "scene.zaxis.visible": True,
                                                                  "xaxis.visible": False, "yaxis.visible": False}]),
                                   dict(label=f"2D (tau against u, no {zsel})", method="update",
                                        args=[{"visible": vis2}, {"scene.domain": {"x": [0, 0.001], "y": [0, 0.001]},
                                                                  "scene.xaxis.visible": False, "scene.yaxis.visible": False,
                                                                  "scene.zaxis.visible": False,
                                                                  "xaxis.visible": True, "yaxis.visible": True}])]))
    elif not three:
        menus.append(dict(type="buttons", direction="left", x=0.0, xanchor="left", y=1.06, yanchor="bottom", showactive=True,
                          buttons=[dict(label="log", method="relayout",
                                        args=[{"xaxis.type": "log", "yaxis.type": "log", "xaxis.range": lr_u, "yaxis.range": lr_t}]),
                                   dict(label="linear", method="relayout",
                                        args=[{"xaxis.type": "linear", "yaxis.type": "linear",
                                               "xaxis.autorange": True, "yaxis.autorange": True}])]))
    fig.update_layout(updatemenus=menus, margin=dict(t=110, b=160))
    fig.write_html(out, include_plotlyjs="cdn", auto_play=False)
    print(f"-> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
