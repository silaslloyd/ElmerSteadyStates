#!/usr/bin/env python3
"""Water-sheet velocity (flux / thickness) along a flowline of a 3D state: the base nodes within --band km of y = --y
(default mid-strip), binned in x (--dx km): mean of |q| / h over the nodes with h > --hmin (m), and h and |q|.
q: the sheet solver's own "Water Flux" when the state has it; otherwise computed as the solver defines it,
q = -K grad(Phi0 - N) (K: Hydraulic Conductivity Output, Phi0: Phi0 Output, N: Effective Pressure Output, all
nodal), with linear gradients on a triangulation of the base nodes (x, y), per triangle, and no flux on a triangle
with a cold node (ColdTempMask <= 0: the solver switches the flux off on elements with a cold node).

    python3 plots/sheet_velocity_profile.py STATE_OR_FRAMES.npz [..] [--y KM] [--band 1] [--dx 2 | 0] [--hmin 1e-3]
                                            [--t YR] [--signed 1] [--to-gl 1 [--gl-margin 1]] [--out OUT.png] [--list 1]
A packed frames file (plots/job_frames.py, e.g. cold1000_seg002.npz: the base VTU fields incl. K, Phi0 Output, N) is
read at its frame nearest --t (default the last); a full state usually lacks K, Phi0, N (checkpoints).\n--dx 0: no binning, every triangle of the run's base mesh within the band (the run's resolution).
--list 1: only the state's field names with flux / sheet / conductivity / phi in them.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cross_section_3d import rec_of  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ess.statefile import find_name, load_state  # noqa: E402


def field(s, gX, pos, name):
    g, v = rec_of(s, name)
    out = np.full(len(gX), np.nan)
    out[pos(g)] = v
    return out


def profile_frames(path, o):
    """a packed frames file (plots/job_frames.py: base_x, base_y, base_hw, base_K, base_phi0, base_N, base_ct per frame):
    the frame nearest --t (yr), default the last"""
    z = np.load(path, allow_pickle=True)
    ts = z["frame_times"]
    k = int(np.argmin(np.abs(ts - float(o["t"])))) if "t" in o else len(ts) - 1
    need = ["base_hw", "base_K", "base_phi0", "base_N"]
    miss = [n for n in need if n not in z.files]
    if miss:
        raise SystemExit(f"{path}: no {miss} in the frames (fields: {sorted(z.files)})")
    x, y = z["base_x"].astype(float), z["base_y"].astype(float)
    g = lambda n: z[n][k].astype(float)
    ct = g("base_ct") if "base_ct" in z.files else np.ones(len(x))
    if o.get("to-gl"):                            # --to-gl 1: grounded ice only (floating nodes dropped: the sheet
        if "base_mask" not in z.files:            # there is the outlet's fixed thickness)
            raise SystemExit("--to-gl: no grounded mask (base_mask) in the frames")
        gm = g("base_mask")
        keep = gm > -0.5
        # --gl-margin KM (default 1): also drop the nodes within KM of the grounding line along the band (the
        # elements across it mix grounded and floating sheet: a spread of values)
        yc = float(o.get("y", (y.min() + y.max()) / 2e3))
        inb = np.abs(y / 1e3 - yc) <= float(o.get("band", 1)) + 0.5
        fl = (gm < -0.5) & inb
        if fl.any():
            xg = x[fl].min()
            keep &= x < xg - 1e3 * float(o.get("gl-margin", 1))
            print(f"  grounding line along the band at x = {xg / 1e3:.2f} km; plotted to {xg / 1e3 - float(o.get('gl-margin', 1)):.2f} km")
        x, y = x[keep], y[keep]
        ct = ct[keep]
        g0 = g
        g = lambda n: g0(n)[keep]
    y0 = float(o.get("y", (y.min() + y.max()) / 2e3))
    band, dx, hmin = float(o.get("band", 1)), float(o.get("dx", 2)), float(o.get("hmin", 1e-3))
    xs, hs, qs = flux_on_triangles(x, y, g("base_hw"), g("base_K"), g("base_phi0"), g("base_N"), ct, y0, band)
    if o.get("signed"):                           # --signed 1: q_x (signed) in place of |q|, velocity q_x / h
        qs = LAST_QX
        return dict(t=float(ts[k]), y=y0, rows=bins_signed(xs, hs, qs, dx, hmin), src="q_x = -K d(Phi0 - N)/dx, signed",
                    signed=True)
    return dict(t=float(ts[k]), y=y0, rows=bins(xs, hs, qs, dx, hmin), src="q = -K grad(Phi0 - N), computed (frames)")


def bins_signed(xs, hs, qs, dx, hmin):
    if dx <= 0:
        o = np.argsort(xs)
        return [(xs[i], 1, int(hs[i] > hmin), hs[i], qs[i], qs[i] / hs[i] if hs[i] > hmin else np.nan) for i in o]
    rows = []
    for e in np.arange(np.floor(xs.min() / dx) * dx, xs.max() + dx, dx):
        k = (xs >= e) & (xs < e + dx)
        if k.any():
            w = hs[k] > hmin
            rows.append((e + dx / 2, int(k.sum()), int(w.sum()), np.mean(hs[k]), np.mean(qs[k]),
                         np.mean(qs[k][w] / hs[k][w]) if w.any() else np.nan))
    return rows


def bins(xs, hs, qs, dx, hmin):
    if dx <= 0:                                   # --dx 0: every triangle as it is (the run's resolution)
        o = np.argsort(xs)
        return [(xs[i], 1, int(hs[i] > hmin), hs[i], qs[i], qs[i] / hs[i] if hs[i] > hmin else np.nan) for i in o]
    rows = []
    for e in np.arange(np.floor(xs.min() / dx) * dx, xs.max() + dx, dx):
        k = (xs >= e) & (xs < e + dx)
        if not k.any():
            continue
        hk, qk = hs[k], qs[k]
        w = hk > hmin
        rows.append((e + dx / 2, int(k.sum()), int(w.sum()), np.mean(hk), np.mean(qk),
                     np.mean(qk[w] / hk[w]) if w.any() else np.nan))
    return rows


def profile(path, o):
    if path.endswith(".npz") and "frame_times" in np.load(path, allow_pickle=True).files:
        return profile_frames(path, o)
    s = load_state(path)
    if o.get("list"):
        names = [b.name for b in s.layout.blocks] + list(s.diag) + list(s.frozen)
        print(path, [n for n in names if any(k in n.lower() for k in ("flux", "sheet", "conduct", "phi"))])
        return None
    gX, X = rec_of(s, "coordinate 1")
    _, Y = rec_of(s, "coordinate 2")
    o_ = np.argsort(gX); gs = gX[o_]
    pos = lambda g: o_[np.searchsorted(gs, np.asarray(g))]
    h = field(s, gX, pos, "water sheet thickness")
    y0 = float(o.get("y", (np.nanmin(Y) + np.nanmax(Y)) / 2e3))
    band, dx, hmin = float(o.get("band", 1)), float(o.get("dx", 2)), float(o.get("hmin", 1e-3))
    try:
        qm = np.hypot(field(s, gX, pos, "water flux 1"), field(s, gX, pos, "water flux 2"))
        src = "the solver's Water Flux"
        m = np.isfinite(h) & np.isfinite(qm) & (np.abs(Y / 1e3 - y0) <= band)
        xs, hs, qs = X[m] / 1e3, h[m], qm[m]
    except SystemExit:
        src = "q = -K grad(Phi0 - N), computed"
        xs, hs, qs = computed_flux(s, gX, pos, X, Y, h, y0, band)
    return dict(t=float(s.meta.get("time", np.nan)), y=y0, rows=bins(xs, hs, qs, dx, hmin), src=src)


def computed_flux(s, gX, pos, X, Y, h, y0, band):
    """per triangle of the base nodes: |q| = |K grad(Phi0 - N)| (K, h the triangle's node means); returns the triangles'
    centroid x (km), mean h, |q| for the triangles within band of y0 with no cold node"""
    from scipy.spatial import Delaunay
    try:
        K = field(s, gX, pos, "hydraulic conductivity output")
        P0 = field(s, gX, pos, "phi0 output")
        N = field(s, gX, pos, "effective pressure output")
    except SystemExit as e:
        raise SystemExit(f"no Water Flux, and not the fields to compute it ({e})")
    try:
        ct = field(s, gX, pos, "coldtempmask")
    except SystemExit:
        ct = np.ones(len(gX))
    b = np.isfinite(h) & np.isfinite(K) & np.isfinite(P0) & np.isfinite(N) & (np.abs(Y / 1e3 - y0) <= band + 3.0)
    # one node per column (the sheet lives on the base nodes)
    idx = np.flatnonzero(b)
    key = np.round(X[idx]).astype(np.int64) * 10 ** 8 + np.round(Y[idx]).astype(np.int64)
    _, first = np.unique(key, return_index=True)
    idx = idx[first]
    return flux_on_triangles(X[idx], Y[idx], h[idx], K[idx], P0[idx], N[idx], ct[idx], y0, band)


LAST_QX = None


def flux_on_triangles(x, y, h, K, P0, N, ct, y0, band):
    """x, y in m (one point per base node); |q| = |K grad(Phi0 - N)| per triangle, centroid x (km), mean h"""
    from scipy.spatial import Delaunay
    sel0 = np.isfinite(h) & np.isfinite(K) & np.isfinite(P0) & np.isfinite(N) & (np.abs(y / 1e3 - y0) <= band + 3.0)
    x, y, h, K, P0, N, ct = (v[sel0] for v in (x, y, h, K, P0, N, ct))
    idx = np.arange(len(x))
    tri = Delaunay(np.c_[x, y]).simplices
    px, py = x[tri], y[tri]
    edge = np.max(np.hypot(px - np.roll(px, 1, 1), py - np.roll(py, 1, 1)), axis=1)
    phi = (P0 - N)[tri]
    # linear gradient on each triangle
    x1, x2, x3 = px.T; y1, y2, y3 = py.T
    det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    ok = (np.abs(det) > 0) & (edge < 3e3)
    f1, f2, f3 = phi.T
    gx = ((f2 - f1) * (y3 - y1) - (f3 - f1) * (y2 - y1)) / np.where(ok, det, 1)
    gy = ((f3 - f1) * (x2 - x1) - (f2 - f1) * (x3 - x1)) / np.where(ok, det, 1)
    Kt = K[tri].mean(1)
    ht = h[tri].mean(1)
    warm = (ct[tri] > 0).all(1)
    cx, cy = px.mean(1) / 1e3, py.mean(1) / 1e3
    sel = ok & warm & (np.abs(cy - y0) <= band)
    global LAST_QX
    LAST_QX = (-Kt * gx)[sel]                     # the along-flow component q_x = -K d(Phi0 - N)/dx (signed)
    return cx[sel], ht[sel], (np.abs(Kt) * np.hypot(gx, gy))[sel]


def main(a):
    o = {a[i][2:]: a[i + 1] for i in range(len(a)) if a[i].startswith("--")}
    paths = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    res = [(p, profile(p, o)) for p in paths]
    if o.get("list"):
        return
    for p, r in res:
        if float(o.get("dx", 2)) <= 0:
            print(f"{os.path.basename(p)}: t = {r['t']:g} yr, {len(r['rows'])} triangles within the band ({r['src']})")
            continue
        print(f"\n{os.path.basename(p)}: t = {r['t']:g} yr, y = {r['y']:.2f} km ({r['src']}); x km, points, with h > hmin, "
              f"mean h m, mean |q|, mean |q|/h (flux units / m)")
        for row in r["rows"]:
            print(f"  {row[0]:7.1f} {row[1]:5d} {row[2]:5d} {row[3]:10.4g} {row[4]:10.4g} {row[5]:10.4g}")
    if "out" in o:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
        for p, r in res:
            R = np.array([row for row in r["rows"]], float)
            lab = f"t = {r['t']:g} yr"
            st = "." if float(o.get("dx", 2)) <= 0 else ".-"
            ms = 2 if st == "." else 6
            ax[0].plot(R[:, 0], R[:, 5], st, ms=ms, label=lab)
            ax[1].plot(R[:, 0], R[:, 4], st, ms=ms, label=lab)
            ax[2].plot(R[:, 0], R[:, 3], st, ms=ms, label=lab)
        if res[0][1].get("signed"):
            ax[0].set_ylabel("along-flow sheet velocity q_x/h")
            ax[1].set_ylabel("along-flow sheet flux q_x")
            ax[1].set_yscale("symlog", linthresh=1.0)
            for a_ in ax[:2]:
                a_.axhline(0, color="k", lw=0.6)
        else:
            ax[0].set_ylabel("sheet velocity |q|/h")
            ax[1].set_ylabel("sheet flux |q|")
            ax[1].set_yscale("log")
        ax[2].set_ylabel("sheet thickness h (m)")
        ax[2].set_xlabel("x (km)")
        ax[0].set_title(f"water sheet along y = {res[0][1]['y']:.1f} km (+-{o.get('band', 1)} km)")
        ax[0].legend()
        fig.tight_layout()
        fig.savefig(o["out"], dpi=120)
        print(f"\n-> {o['out']}")


if __name__ == "__main__":
    main(sys.argv[1:])
