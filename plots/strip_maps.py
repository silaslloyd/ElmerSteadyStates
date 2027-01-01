#!/usr/bin/env python3
"""Two flat 2D maps of a periodic strip, the surface (top) and the base (bottom), one frame per output on a slider:
plain plotly heatmaps on a regular grid (no 3D), so the page is small.

    python3 plots/strip_maps.py FRAMES_seg001.npz [FRAMES_seg002.npz ..] [--x XMIN XMAX] [--res KM] [--fs-ssa KM]
        [--stream-km KM] [--sheet-km KM] [--ct-panel] [--surface-panel] [--bedT-min T] [--bedT-max T] [--hw-max H]
        [--melt-max M] [--vmax V] [--vel-cmap rignot] [--t YEARS] [--cache DIR] [--out FILE.html] [--dump FILE.npz]

One panel per field, stacked, all in true aspect (x and y on one scale): the basal speed (the 3D page's colours: 0 ..
--vmax, default 100 m/yr), the basal temperature, the water sheet, the melt rate (grounded; as the 3D page: red
freeze-on, white 0, blue melt, its 2nd .. 98th percentile on the grounded temperate bed, or -M .. M with --melt-max);
--surface-panel: the surface speed on top as well; --zs: on top, the surface elevation; --zs-anomaly: on top, the surface elevation minus its mean
across y at each x (red higher, blue lower); --no-nk: no effective pressure / sheet conductivity panels; --ct-panel: the cold / temperate bed at the bottom as well.
Lines, each with on / off buttons: the grounding line (red, every panel), the cold/temperate boundary of the grounded bed
(magenta, every panel), the full-Stokes | SSA boundary (--fs-ssa KM beyond the grounding line, violet, both; default 10, 0:
none), streamlines of the basal velocity (white, basal-speed panel; of the surface velocity on the surface panel with
--surface-panel), the sheet's flow lines (orange, water-sheet panel; arrowheads every --sheet-arrow-km along them, default 4, 0: none,
pointing downstream).
The fields are sampled from the model's triangles onto a --res km grid (default 0.25; the page holds one float32 map
per field and frame: about 2.7 MB per map for the whole 649 x 65 km strip at 0.25 km). Shifted frames
(plots/shift_frames.py) work as any other. --t YEARS: only the frame nearest that time (one state per page).
--cache DIR: each frame's sampled maps and lines kept in DIR (one file per frame, keyed by the frame's content and
these options), so a page remade with a few new frames samples only those (the colour ranges are still over all
frames). A frame shifted by another --y0 is another frame: keep the shift fixed (plots/k_maps.sh). Default OUT: the first file's name with _maps.html.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_state_3d as P3  # noqa: E402


def opt(args, name, n=1, conv=float, default=None):
    if name not in args:
        return args, default
    k = args.index(name)
    v = [conv(a) for a in args[k + 1:k + 1 + n]]
    return args[:k] + args[k + 1 + n:], (v[0] if n == 1 else v)


def lines_xy(xs, ys):
    """plotly line lists (None gaps) from lists that may hold None"""
    return [None if v is None else float(v) for v in xs], [None if v is None else float(v) for v in ys]


def arrow_points(xs, ys, every):
    """arrowheads along polylines (None between lines, each traced upstream to downstream): every `every` km along
    each, a pair (a point just behind, the head), as plotly markers with angleref "previous" (the head pointed from
    the point behind it); the points behind get size 0. Returns x, y, sizes."""
    ax_, ay_, sz = [], [], []
    seg = []
    for x, y in list(zip(xs, ys)) + [(None, None)]:
        if x is not None and y is not None:
            seg.append((x, y))
            continue
        if len(seg) > 1:
            P = np.asarray(seg, float)
            d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
            if d[-1] > 0.3 * every:
                for s_ in np.arange(min(every / 2, d[-1] / 2), d[-1], every):
                    hx, hy = np.interp(s_, d, P[:, 0]), np.interp(s_, d, P[:, 1])
                    bx, by = np.interp(s_ - 0.05, d, P[:, 0]), np.interp(s_ - 0.05, d, P[:, 1])
                    ax_ += [float(bx), float(hx)]
                    ay_ += [float(by), float(hy)]
                    sz += [0, 1]
        seg = []
    return ax_, ay_, sz


def state_pack(path):
    """a full state (.npz, not a frames file) as a one-frame pack <state>_frame.npz (made once, again if the state is
    newer): its surface and base as plot_state_3d.surfaces reads them (Zs, Zb, velocity, temperature, masks, bed) and
    the base records the state carries (water sheet, melt rate, effective pressure, Phi0, conductivity; missing ones are
    left out: a remeshed start state has no melt rate)"""
    out = os.path.splitext(path)[0] + "_frame.npz"
    if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(path):
        return out
    from ess.statefile import load_state
    top, base, t = P3.surfaces(path)
    s = load_state(path)
    d = {"frame_times": np.array([t if np.isfinite(t) else 0.0])}
    for side, D in (("top", top), ("base", base)):
        d[f"{side}_x"], d[f"{side}_y"] = np.asarray(D["x"], float), np.asarray(D["y"], float)
        d[f"{side}_z"] = np.asarray(D["v"], np.float32)[None]
        for n in ("vx", "vy", "vz", "T", "mask", "ct"):
            if n in D:
                d[f"{side}_{n}"] = np.asarray(D[n], np.float32)[None]
    if "bed" in base:
        d["base_bed"] = np.asarray(base["bed"], np.float32)
    got = []
    for name, key in (("water sheet thickness", "hw"), ("melt rate", "melt"), ("effective pressure output", "N"),
                      ("phi0 output", "phi0"), ("hydraulic conductivity output", "K")):
        r = P3._rec(s, name)
        if r is None:
            continue
        m = dict(zip(np.asarray(r[0]).tolist(), np.asarray(r[1], float).tolist()))
        d[f"base_{key}"] = np.array([m.get(g, np.nan) for g in base["g"].tolist()], np.float32)[None]
        got.append(name)
    np.savez(out, **d)
    print(f"{path}: state as a one-frame pack {out} (t {d['frame_times'][0]:g} yr; base records: {', '.join(got) or 'none'})")
    return out


def main():
    args = sys.argv[1:]
    args, xwin = opt(args, "--x", n=2)
    args, res = opt(args, "--res", default=0.25)
    args, fsssa = opt(args, "--fs-ssa", default=10.0)
    args, skm = opt(args, "--stream-km", default=5.0)
    args, hkm = opt(args, "--sheet-km", default=8.0)
    args, bt0 = opt(args, "--bedT-min")
    args, bt1 = opt(args, "--bedT-max")
    args, hwmax = opt(args, "--hw-max")
    args, out = opt(args, "--out", conv=str)
    args, meltmax = opt(args, "--melt-max")
    args, tsel = opt(args, "--t", conv=str)       # --t T[,T..]: only the frames nearest these times (yr)
    args, tevery = opt(args, "--t-every")
    no_tcap = "--no-tcap" in args                      # --no-tcap: basal T as computed (default: capped at melting, 273.15 K)
    args = [x_ for x_ in args if x_ != "--no-tcap"]
    args, tmax = opt(args, "--t-max")                  # --t-max YEARS / --t-min YEARS: only the frames in that time range
    args, tmin = opt(args, "--t-min")              # --t-every E: the frames nearest E, 2E, 3E, .. yr (with --dump: one file each)
    args, vmax = opt(args, "--vmax", default=P3.VMAX)
    args, vel_cmap = opt(args, "--vel-cmap", conv=str, default="default")   # default | rignot (the MEaSUREs map's colours)
    args, cache = opt(args, "--cache", conv=str)
    args, arrow_km = opt(args, "--sheet-arrow-km", default=4.0)
    args, dump = opt(args, "--dump", conv=str)          # --dump FILE.npz (with --t): the sampled maps and lines of that frame, no page
    ct_panel = "--ct-panel" in args
    surf_panel = "--surface-panel" in args
    no_hydro_pn = "--no-nk" in args                # --no-nk: no effective pressure and sheet conductivity panels
    args = [a_ for a_ in args if a_ != "--no-nk"]
    zs_panel = "--zs-anomaly" in args
    zs_elev = "--zs" in args                       # --zs: on top, the surface elevation itself (m)
    args, zs_bands = opt(args, "--zs-bands", default=20)   # its colours in this many bands
    args = [a for a in args if a not in ("--true-aspect", "--ct-panel", "--surface-panel", "--zs-anomaly", "--zs")]
    # full states (not frames files) are turned into one-frame packs first (state_pack), so a page can show states too
    args = [a if P3.is_frames(a) else state_pack(a) for a in args]
    if not args:
        raise SystemExit(__doc__)
    import matplotlib.tri as mtri
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    items = []                                     # (time, file, k)
    for f in args:
        for k, t in enumerate(P3._frames(f)["frame_times"]):
            items.append((float(t), f, k))
    items.sort()
    if tmin is not None or tmax is not None:
        items = [it for it in items if (tmin is None or it[0] >= tmin) and (tmax is None or it[0] <= tmax)]
        if not items:
            raise SystemExit(f"no frames between {tmin} and {tmax} yr")
    all_times = np.array([it[0] for it in items])
    if tsel is not None:                           # --t T[,T..]: only the frames nearest those times (one each, in time order)
        want = [float(v) for v in str(tsel).split(",") if v.strip()]
        pick_ = {min(range(len(items)), key=lambda j: abs(items[j][0] - tw)) for tw in want}
        items = [items[j] for j in sorted(pick_, key=lambda j: items[j][0])]
        print("frames at t " + ", ".join(f"{it[0]:g}" for it in items) + f" yr (asked {tsel})")
    elif tevery:                                   # --t-every E: the frame nearest each multiple of E in the run
        tt = np.arange(np.ceil(all_times[0] / tevery) * tevery, all_times[-1] + 1e-6, tevery)
        pick = []
        for t_ in tt:
            it = min(items, key=lambda it: abs(it[0] - t_))
            if abs(it[0] - t_) <= 0.5 * tevery and it not in pick:
                pick.append(it)
        items = pick
    print(f"{len(items)} frames, t {items[0][0]:g} .. {items[-1][0]:g} yr")
    # the grid: the window in x, all frames' y range
    allx = np.concatenate([P3._frames(f)["base_x"] for f in args]).astype(float)
    ally = np.concatenate([P3._frames(f)["base_y"] for f in args]).astype(float)
    x0, x1 = (xwin if xwin else (allx.min() / 1e3, allx.max() / 1e3))
    # the grid on whole multiples of res (outward), so it stays the same when frames are added and each frame's
    # cached maps (--cache) stay valid; the old grid started at the exact data minimum, which moved with every new
    # pack's margin nodes (and printed -2.8e-22 for 0)
    snap = lambda v, f: float(f(round(v, 6) / res) * res) + 0.0
    if not xwin:
        x0, x1 = snap(x0, np.floor), snap(x1, np.ceil)
    gx = np.arange(x0, x1 + res / 2, res)
    gy = np.arange(snap(ally.min() / 1e3, np.floor), snap(ally.max() / 1e3, np.ceil) + res / 2, res)
    GX, GY = np.meshgrid(gx * 1e3, gy * 1e3)
    F0 = P3._frames(args[0])
    # a SECTOR (configs/coarse_sector*.toml, normal or inverted, mirrored or cut): the maps on the true footprint (x, y;
    # blank outside the wedge), streamlines traced in the unrolled sector (P3.streamlines_sector), sheet flow lines and
    # the grounding-line distance periodic by the sector's rotation, the surface anomaly about the mean at each radius
    sector = P3.is_sector(ally)
    sector_a = P3.sector_angle(allx, ally) if sector else 0.0
    if sector:
        W = 0.0
        GR = np.hypot(GX, GY)
        print(f"grid {len(gx)} x {len(gy)} at {res:g} km, x {x0:g} .. {x1:g} km; SECTOR of {np.degrees(sector_a):.3f} deg "
              f"(r {np.hypot(allx, ally).min() / 1e3:.1f} .. {np.hypot(allx, ally).max() / 1e3:.1f} km)")
    else:
        W = float(F0["shift_width"]) if "shift_width" in F0 else P3.strip_width(allx, ally)   # shifted: the true width
        print(f"grid {len(gx)} x {len(gy)} at {res:g} km, x {x0:g} .. {x1:g} km; strip width {W / 1e3:.2f} km")
    tri_cache = {}

    if sector:                                     # sectors are sampled in the unrolled wedge: (r, arc at the mean radius)
        RM = float(np.mean(np.hypot(allx, ally)))
        QU, QV = np.hypot(GX, GY), np.arctan2(GY, GX) * RM
    else:
        QU, QV = GX, GY

    def nk_maps(base, sb):
        """the sheet's effective pressure N (MPa) and log10 conductivity K on the grounded temperate bed (the sheet's
        domain; elsewhere blank): K = 0 (sealed) as log10 K = -3, below every colour range (the bottom colour)"""
        out = {}
        wet = base["mask"] > -0.5 if "mask" in base else np.ones(len(base["x"]), bool)
        if "ct" in base:
            wet = wet & (np.nan_to_num(base["ct"], nan=-1.0) > 0)
        if "N" in base:
            out["effective pressure"] = sb(np.where(wet, base["N"], np.nan))
        if "K" in base:
            out["sheet conductivity"] = sb(np.where(wet, np.log10(np.maximum(base["K"], 1e-3)), np.nan))
        return out

    def sampler(d):
        key = (len(d["x"]), float(d["x"][0]), float(d["y"][0]), float(d["x"][-1]))
        if key not in tri_cache:
            x_, y_ = np.asarray(d["x"], float), np.asarray(d["y"], float)
            u_, v_ = (np.hypot(x_, y_), np.arctan2(y_, x_) * RM) if sector else (x_, y_)
            i, j, k = P3.triangles(d["x"], d["y"])
            tr = mtri.Triangulation(u_, v_, np.c_[i, j, k])
            try:
                finder = tr.get_trifinder()
            except RuntimeError:                   # overlapping / degenerate triangles (a sector's mapped Delaunay): a fresh
                tr = mtri.Triangulation(u_, v_)    # Delaunay in the sampling coordinates, its long bridging edges masked
                P = np.c_[u_, v_][tr.triangles]
                e = np.max(np.linalg.norm(P - np.roll(P, 1, axis=1), axis=2), axis=1)
                tr.set_mask(e > 4.0 * np.median(e))
                finder = tr.get_trifinder()
                print(f"  sampling triangulation rebuilt (Delaunay, {int((e > 4.0 * np.median(e)).sum())} long triangles masked)")
            tri_cache[key] = finder, tr
        finder, tr = tri_cache[key]

        def f(v):
            z = mtri.LinearTriInterpolator(tr, np.asarray(v, float), trifinder=finder)(QU, QV)
            return np.ma.filled(z, np.nan).astype(np.float32)
        return f

    frames = []
    melt_pool = []
    if cache:
        import hashlib
        import pickle
        os.makedirs(cache, exist_ok=True)
        # everything a frame's maps and lines depend on besides the frame itself
        opts_key = repr((round(float(gx[0]), 6), round(float(gx[-1]), 6), len(gx), round(float(gy[0]), 6),
                         round(float(gy[-1]), 6), len(gy), fsssa, skm, hkm, surf_panel, zs_panel, round(W, 3), sector, zs_elev))
        nhit = 0
    for t, f, k in items:
        ckey = None
        if cache:
            # the frame's content (not its file: the packs are rewritten on every update), so a frame already drawn
            # with these options is read back instead of sampled again
            F = P3._frames(f)
            h = hashlib.sha1(opts_key.encode() + np.float64(t).tobytes())
            for n in ("base_x", "base_y", "shift_y0"):
                if n in F:
                    h.update(np.ascontiguousarray(F[n]).tobytes())
            for n in ("base_T", "top_z", "base_melt"):
                if n in F:
                    h.update(np.ascontiguousarray(F[n][k]).tobytes())
            ckey = os.path.join(cache, h.hexdigest()[:20] + ".pkl")
            if os.path.exists(ckey):
                with open(ckey, "rb") as fh:
                    m, L, mp = pickle.load(fh)
                if ("base_N" in F and "effective pressure" not in m) or ("base_K" in F and "sheet conductivity" not in m):
                    # drawn before the N / K panels: those two sampled now, the rest from the cache
                    _, base_, _ = P3.frame_surfaces(f"{f}#{k}")
                    m.update(nk_maps(base_, sampler(base_)))
                    with open(ckey + ".tmp", "wb") as fh:
                        pickle.dump((m, L, mp), fh, protocol=pickle.HIGHEST_PROTOCOL)
                    os.replace(ckey + ".tmp", ckey)
                if mp is not None:
                    melt_pool.append(mp)
                frames.append((t, m, L))
                nhit += 1
                print(f"  t {t:g} yr: from the cache")
                continue
        mp = None
        top, base, _ = P3.frame_surfaces(f"{f}#{k}")
        st, sb = sampler(top), sampler(base)
        m = {"surface speed": st(np.hypot(top["vx"], top["vy"]))}
        if zs_elev:                               # the surface elevation itself
            m["surface elevation"] = st(top["v"])
        if zs_panel:                              # the surface elevation minus its mean across y at each x
            zs = st(top["v"])
            if sector:                            # a sector: minus its mean along the arc at the same radius (res-wide bins)
                rb = np.floor(GR / (res * 1e3)).astype(int)
                ok_ = np.isfinite(zs)
                sm = np.bincount(rb[ok_], zs[ok_], minlength=rb.max() + 1)
                cn = np.bincount(rb[ok_], minlength=rb.max() + 1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    mean_r = sm / cn
                m["surface anomaly"] = (zs - mean_r[rb]).astype(np.float32)
            else:
                with np.errstate(invalid="ignore"):
                    m["surface anomaly"] = (zs - np.nanmean(zs, axis=0, keepdims=True)).astype(np.float32)
        m["basal speed"] = sb(np.hypot(base["vx"], base["vy"]))
        grounded = base["mask"] > -0.5 if "mask" in base else np.ones(len(base["x"]), bool)
        if "T" in base:
            m["basal T"] = sb(base["T"])
        if "hw" in base:
            m["water sheet"] = sb(np.where(grounded, base["hw"], np.nan))
        if "melt" in base:
            m["melt rate"] = sb(np.where(grounded, base["melt"], np.nan))
            if "ct" in base and "mask" in base:      # the colour range from the grounded temperate bed
                mp = base["melt"][(base["mask"] > 0.5) & (np.nan_to_num(base["ct"], nan=-1.0) > 0)]
                melt_pool.append(mp)
        m.update(nk_maps(base, sb))
        if "ct" in base and "mask" in base:
            m["cold / temperate bed"] = sb(np.where(base["mask"] < -0.5, 0.0,
                                                    np.where(np.nan_to_num(base["ct"], nan=-1.0) > 0, 1.0, -1.0)))
        L = {}
        if "mask" in base:
            gxl, gyl = P3.contour(base["x"], base["y"], base["mask"], 0.0, [])[:2]
            L["grounding line"] = lines_xy(gxl, gyl)
            if "ct" in base:
                fm = np.where(base["mask"] > -0.5, np.nan_to_num(base["ct"], nan=-1.0), -1.0)
                L["cold/temperate"] = lines_xy(*P3.contour(base["x"], base["y"], fm, 0.0, [])[:2])
            if fsssa > 0:
                dist = P3.gl_distance(base, periodic=True)
                L["FS | SSA"] = lines_xy(*P3.contour(base["x"], base["y"], np.where(base["mask"] < -0.5, dist, 0.0),
                                                     fsssa, [])[:2])
        try:
            if sector:
                sx, sy, _ = P3.streamlines_sector(top if surf_panel else base, skm)
            else:
                sx, sy, _ = P3.streamlines(top if surf_panel else base, skm, W, periodic=True)
            L["streamlines"] = lines_xy(sx, sy)
        except Exception as e:
            print(f"  no streamlines ({e})")
        if all(n in base for n in ("phi0", "N", "hw", "mask")):
            try:
                fx, fy, _, _ = P3.sheet_flow_lines(base, hkm, sector_a, periodic=True)
                L["sheet flow"] = lines_xy(fx, fy)
            except Exception as e:
                print(f"  no sheet flow lines ({e})")
        frames.append((t, m, L))
        if ckey:
            with open(ckey + ".tmp", "wb") as fh:
                pickle.dump((m, L, mp), fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(ckey + ".tmp", ckey)
        print(f"  t {t:g} yr: {', '.join(m)}; lines: {', '.join(L)}")
    if cache:
        print(f"{nhit} of {len(items)} frames from the cache {cache}")
    if not no_tcap:                                # basal T capped at melting (273.15 K): numerically warmer nodes show as T_m
        for _, m_, _ in frames:
            if "basal T" in m_:
                m_["basal T"] = np.minimum(m_["basal T"], np.float32(273.15))
    if dump:                                       # the chosen frames' maps and lines for plots/strip_maps_mpl.py (no page)
        for t, m, L in frames:
            d = dict(t=float(t), gx=gx, gy=gy, strip_width_km=W / 1e3, frame_times=all_times, sector=sector,
                     sector_angle=sector_a)
            for n, v in m.items():
                d["map::" + n] = v
            for n, (xs, ys) in L.items():
                d["line_x::" + n] = np.array([np.nan if v is None else v for v in xs], float)
                d["line_y::" + n] = np.array([np.nan if v is None else v for v in ys], float)
            fn = dump if len(frames) == 1 else dump.replace(".npz", "") + f"_t{t:.0f}.npz"
            np.savez_compressed(fn, **d)
            print(f"-> {fn} (t {t:g} yr: {', '.join(m)}; lines {', '.join(L)})")
        return

    # colour ranges over all frames
    def pool(name, sel=None):
        v = np.concatenate([fr[1][name].ravel() for fr in frames if name in fr[1]])
        return v[np.isfinite(v)]
    smax = vmax                                    # as plot_state_3d.py: SPEED_CS, 0 .. 100 m/yr (--vmax)
    base_fields = [n for n in ("basal speed", "basal T", "water sheet", "melt rate", "cold / temperate bed",
                               "effective pressure", "sheet conductivity")
                   if any(n in fr[1] for fr in frames)
                   and not (no_hydro_pn and n in ("effective pressure", "sheet conductivity"))]

    def pool_temperate(name):
        """the values on the grounded temperate bed (the cold / temperate map = 1) over all frames"""
        v = [fr[1][name][fr[1]["cold / temperate bed"] > 0.5] if "cold / temperate bed" in fr[1] else fr[1][name].ravel()
             for fr in frames if name in fr[1]]
        v = np.concatenate(v) if v else np.zeros(0)
        return v[np.isfinite(v)]
    scs = P3.SPEED_CS
    if vel_cmap == "rignot":                       # the colour ramp of the MEaSUREs Antarctic velocity map (rema_3d.RIGNOT)
        from rema_3d import colour_lut
        scs = colour_lut("rignot")[1]
    style = {"surface speed": dict(colorscale=scs, zmin=0, zmax=smax, title="surface speed (m/yr)"),
             "basal speed": dict(colorscale=scs, zmin=0, zmax=smax, title="basal speed (m/yr)")}
    if "basal T" in base_fields:
        tv = pool("basal T")
        style["basal T"] = dict(colorscale="RdYlBu_r", zmin=bt0 if bt0 is not None else float(np.percentile(tv, 1)),
                                zmax=bt1 if bt1 is not None else float(tv.max()), title="basal T")
    if "water sheet" in base_fields:
        hv = pool("water sheet")
        style["water sheet"] = dict(colorscale="Blues", zmin=0,
                                    zmax=hwmax if hwmax else max(float(np.percentile(hv[hv > 0], 99)) if (hv > 0).any() else 1e-3, 1e-3),
                                    title="water sheet (m)")
    if zs_elev:                                    # stepped colours (--zs-bands N, default 20): the band edges show as contours
        ze = pool("surface elevation")
        zlo, zhi = (float(ze.min()), float(ze.max())) if ze.size else (0.0, 1.0)
        import matplotlib
        nb = max(int(zs_bands), 2)
        vir = matplotlib.colormaps["viridis"] if hasattr(matplotlib, "colormaps") else matplotlib.cm.get_cmap("viridis")
        cols_ = ["rgb({:.0f},{:.0f},{:.0f})".format(*(255 * np.array(vir(i / (nb - 1))[:3]))) for i in range(nb)]
        cs_ = []
        for i, c in enumerate(cols_):
            cs_ += [[i / nb, c], [(i + 1) / nb, c]]
        style["surface elevation"] = dict(colorscale=cs_, zmin=zlo, zmax=zhi, title="surface elevation (m)")
        print(f"surface elevation: {nb} bands of {(zhi - zlo) / nb:.0f} m from {zlo:.0f} to {zhi:.0f} m")
    if zs_panel:
        za = pool("surface anomaly")
        zm = float(np.percentile(np.abs(za), 99)) if za.size else 1.0
        style["surface anomaly"] = dict(colorscale="RdBu_r", zmin=-zm, zmax=zm,
                                        title="Zs - mean along the arc (m)" if sector else "Zs - mean over y (m)")
        print(f"surface anomaly colours -{zm:.3g} .. {zm:.3g} m (the 99th percentile of |anomaly|)")
    if "melt rate" in base_fields:
        mt = np.concatenate(melt_pool) if melt_pool and sum(len(a) for a in melt_pool) else pool("melt rate")
        mt = mt[np.isfinite(mt)]
        if meltmax:
            lo_, hi_ = -meltmax, meltmax
        else:
            lo_ = min(float(np.percentile(mt, 2)), 0.0) if mt.size else -1e-6
            hi_ = max(float(np.percentile(mt, 98)), 0.0) if mt.size else 1e-6
            if hi_ - lo_ <= 0:
                lo_, hi_ = -1e-6, 1e-6
        z0 = -lo_ / (hi_ - lo_)
        cs_ = [[0.0, "#b2182b"], [z0, "#ffffff"], [1.0, "#08306b"]] if 0 < z0 < 1 else \
            ([[0.0, "#ffffff"], [1.0, "#08306b"]] if z0 <= 0 else [[0.0, "#b2182b"], [1.0, "#ffffff"]])
        style["melt rate"] = dict(colorscale=cs_, zmin=lo_, zmax=hi_, title="melt rate (m/yr)")
        print(f"melt rate colours {lo_:.3g} .. {hi_:.3g} m/yr (red freeze-on, white 0, blue melt)")
    if "effective pressure" in base_fields:       # colours from the grounded temperate bed (cold bed: N ~ 100 MPa)
        nv = pool_temperate("effective pressure")
        n0_, n1_ = (float(np.percentile(nv, 1)), float(np.percentile(nv, 99))) if nv.size else (0.0, 1.0)
        style["effective pressure"] = dict(colorscale="Viridis", zmin=n0_, zmax=max(n1_, n0_ + 1e-6),
                                           title="effective pressure N (MPa)")
        print(f"effective pressure colours {n0_:.3g} .. {n1_:.3g} MPa (1st..99th percentile, grounded temperate bed)")
    if "sheet conductivity" in base_fields:
        kv = pool_temperate("sheet conductivity")
        kv = kv[np.isfinite(kv) & (kv > -2.5)]       # without the sealed nodes (log10 K = -3: the bottom colour)
        k0_, k1_ = (float(np.percentile(kv, 1)), float(np.percentile(kv, 99))) if kv.size else (0.0, 1.0)
        style["sheet conductivity"] = dict(colorscale="Cividis", zmin=k0_, zmax=max(k1_, k0_ + 1e-6),
                                           title="log10 K (sealed: bottom)")
        print(f"sheet conductivity colours 10^{k0_:.3g} .. 10^{k1_:.3g} (grounded temperate bed; sealed K = 0 at the bottom)")
    if "cold / temperate bed" in base_fields:
        style["cold / temperate bed"] = dict(colorscale=[[0, "#2166ac"], [0.333, "#2166ac"], [0.333, "#bbbbbb"],
                                                         [0.667, "#bbbbbb"], [0.667, "#b2182b"], [1, "#b2182b"]],
                                             zmin=-1.5, zmax=1.5, title="cold | floating | temperate")
    # one panel per field, stacked: basal speed, basal T, water sheet, melt rate (the surface speed on top with
    # --surface-panel, the cold/temperate bed at the bottom with --ct-panel), all in true aspect
    pan = (["surface elevation"] if zs_elev else []) + (["surface anomaly"] if zs_panel else []) + \
        (["surface speed"] if surf_panel else []) + \
        [n for n in base_fields if n != "cold / temperate bed" or ct_panel]
    npn = len(pan)
    row_of = {n: r + 1 for r, n in enumerate(pan)}
    allrows = tuple(range(1, npn + 1))
    LINES = {"grounding line": ("red", 3, allrows), "cold/temperate": ("magenta", 2, allrows),
             "FS | SSA": ("#7b3fbf", 2, allrows), "streamlines": ("white", 1, (1,)),   # the top panel: surface or basal speed
             "sheet flow": ("#ff7f00", 1, (row_of["water sheet"],) if "water sheet" in row_of else ())}
    line_names = [n for n in LINES if LINES[n][2] and any(n in fr[2] for fr in frames)]
    ax = lambda r: ("x" if r == 1 else f"x{r}", "y" if r == 1 else f"y{r}")
    gap = 0.12 / max(npn - 1, 1)
    hpan = (1.0 - gap * (npn - 1)) / npn

    def frame_traces(m, L, full):
        tr = []
        for name in pan:
            r = row_of[name]
            st = style[name]
            z = m.get(name, np.full((len(gy), len(gx)), np.nan, np.float32))
            d = dict(type="heatmap", z=z)
            if full:
                cy = 1.0 - (r - 1) * (hpan + gap) - hpan / 2
                d.update(x=gx, y=gy, colorscale=st["colorscale"], zmin=st["zmin"], zmax=st["zmax"], name=name,
                         colorbar=dict(title=st["title"], y=cy, len=hpan * 0.95), xaxis=ax(r)[0], yaxis=ax(r)[1],
                         hovertemplate=f"x %{{x:.2f}} km, y %{{y:.2f}} km<br>{name} %{{z:.4g}}<extra></extra>")
            tr.append(d)
        for name in line_names:
            col, wd, rows = LINES[name]
            xs, ys = L.get(name, ([], []))
            for r in rows:
                d = dict(type="scatter", x=xs, y=ys)
                if full:
                    d.update(mode="lines", line=dict(color=col, width=wd), name=name, hoverinfo="skip",
                             xaxis=ax(r)[0], yaxis=ax(r)[1], showlegend=False, connectgaps=False)
                tr.append(d)
                if name == "sheet flow":          # its direction: arrowheads along the lines
                    axx, ayy, sz = arrow_points(xs, ys, arrow_km) if arrow_km > 0 else ([], [], [])
                    d = dict(type="scatter", x=axx, y=ayy, marker=dict(size=[9 * v for v in sz]))
                    if full:
                        d.update(mode="markers", name=name, hoverinfo="skip", xaxis=ax(r)[0], yaxis=ax(r)[1],
                                 showlegend=False,
                                 marker=dict(size=[9 * v for v in sz], symbol="arrow", angleref="previous",
                                             color=col, line=dict(width=0)))
                    tr.append(d)
        return tr

    fig = make_subplots(rows=npn, cols=1, shared_xaxes=True, vertical_spacing=gap, subplot_titles=pan)
    t0, m0, L0 = frames[-1]
    for d in frame_traces(m0, L0, True):
        fig.add_trace(go.Heatmap(**{k: v for k, v in d.items() if k != "type"}) if d["type"] == "heatmap"
                      else go.Scatter(**{k: v for k, v in d.items() if k != "type"}))
    fig.frames = [go.Frame(data=frame_traces(m, L, False), name=str(n)) for n, (t, m, L) in enumerate(frames)]
    steps = [dict(method="animate", label=f"t {t:,.0f} yr", args=[[str(n)], dict(mode="immediate",
                  frame=dict(duration=0, redraw=True), transition=dict(duration=0))]) for n, (t, _, _) in enumerate(frames)]
    menus = []
    idx = npn
    for q, name in enumerate(line_names):
        nr = len(LINES[name][2]) * (2 if name == "sheet flow" else 1)     # the sheet flow: its lines and arrows
        ii = list(range(idx, idx + nr))
        idx += nr
        menus.append(dict(type="buttons", direction="right", x=(q % 3) * 0.3, y=1.0 + 0.04 + 0.05 * (1 - q // 3),
                          xanchor="left", yanchor="bottom", pad=dict(r=4, t=0), showactive=True, active=0,
                          buttons=[dict(label=f"{name} on", method="restyle", args=[{"visible": True}, ii]),
                                   dict(label=f"{name} off", method="restyle", args=[{"visible": False}, ii])]))
    # true aspect: each panel's y on the x scale; the page tall enough for the panels at the window's width
    ph = 1400 * (gy.max() - gy.min()) / max(x1 - x0, 1e-9) + 70
    # a second slider at the top, the same steps (both follow the frame shown): just above the first panel, below the
    # two rows of line buttons (positions in pixels above the plot area, as paper fractions of its height)
    tb, bb = 240, 40
    H = int(npn * ph + 260 + 100)
    ph_px = H - tb - bb                                        # the plot area's height (paper units 0..1)
    top_y = 1.0 + 35.0 / ph_px                                 # the slider: 35 px above the first panel (its title)
    for q, mnu in enumerate(menus):                            # the buttons: 125 and 165 px above it
        mnu["y"] = 1.0 + (125.0 + 40.0 * (1 - q // 3)) / ph_px
    fig.update_layout(updatemenus=menus, template="plotly_white", margin=dict(l=60, r=20, t=tb, b=bb),
                      height=H,
                      sliders=[dict(steps=steps, active=len(frames) - 1, currentvalue=dict(prefix="state: "),
                                    pad=dict(t=40), x=0.0, len=1.0),
                               dict(steps=steps, active=len(frames) - 1, currentvalue=dict(prefix="state: "),
                                    pad=dict(t=0, b=0), x=0.0, len=1.0, y=top_y, yanchor="bottom")],
                      showlegend=False, title=dict(text=f"{os.path.basename(args[0])}", x=0.99, xanchor="right"))
    fig.update_xaxes(range=[x0, x1])
    fig.update_xaxes(title_text="x (km)", row=npn, col=1)
    fig.update_yaxes(title_text="y (km)", range=[gy.min(), gy.max()])
    for r in allrows:
        fig.update_yaxes(scaleanchor=ax(r)[0], scaleratio=1, constrain="domain", row=r, col=1)
    out = out or os.path.splitext(args[0])[0] + "_maps.html"
    fig.write_html(out, include_plotlyjs="cdn", config=dict(responsive=True), default_width="100%")
    print(f"-> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
