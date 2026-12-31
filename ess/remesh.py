"""
Remeshing a CUT SECTOR footprint from a state (`ess remesh`): a new 2D footprint whose element size follows the
state, the same domain (the same jagged periodic sides, their segments only subdivided; the same arcs), partitioned,
and the state interpolated onto it level by level (Elmer extrudes the footprint: node id = level * nb + base id).

Element size h (m): size_field_budget (the default, --mode curves): from the distance to the grounding line and to
the cold/temperate transition on the grounded bed (--fine, default 250 m at the grounding line; --fine-margin, 250 m
at the transition; bands --gl-band-km 25, --ct-band-km 10, optionally directional: --directional), growing by --grade
away from them; the background [case] res_points scaled to a triangle budget (--max-triangles); the grounded bed away
from both curves at least --coarse (2 km), beyond --far-km (200) at least --far-h (5 km); a random factor exp(+-jitter).
The size field is periodic: the distances to the curves count their images across the periodic seam (Periodic.wrap),
and the grading crosses it (the periodic node pairs as edges of length 0), so a curve near one side refines the other
side as well and the two sides of every pair get the same size.
(--mode thresholds: the older strain-rate thresholds, size_field.) Sectors and strips alike (class Periodic: a strip is
the sector of infinite radius).

The new geometry: ess/case.py's cut sector with a background size field (gmsh PostView) instead of size points; the
side chain the old one's (case/sector_side1.txt or the source mesh's own side file) with every segment longer than
the local size split into equal parts, side 2 its rotation (periodic curves). Partitioned like `ess setup`
(sector_partition, every periodic pair in one partition).

State interpolation: on every level, linear in the old footprint's triangles (a new node takes the old triangle it
lies in); the masks (GroundedMask, ColdTempMask) the nearest old node's; the bed radial when it is (by radius, no
smoothing over repeated remeshes), else linear; Zb on the bed where grounded and not below it elsewhere; the
coordinates the new mesh's (x, y) and Coordinate 3 interpolated.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess

import numpy as np

from .statefile import Block, SavedState, StateLayout, find_name, load_state

log = logging.getLogger("ess")

MASKS = ("groundedmask", "coldtempmask")


# ------------------------------------------------------------------ footprints
def read_footprint(meshdir):
    """(ids, x, y, tri) of an Elmer 2D mesh directory: tri as 0-based rows into ids (ids sorted, 1..n)"""
    nodes = np.loadtxt(os.path.join(meshdir, "mesh.nodes"), ndmin=2)
    ids = nodes[:, 0].astype(np.int64)
    o = np.argsort(ids)
    ids, x, y = ids[o], nodes[o, 2], nodes[o, 3]
    if not np.array_equal(ids, np.arange(1, len(ids) + 1)):
        raise SystemExit(f"{meshdir}: node ids are not 1..n")
    tri = []
    for line in open(os.path.join(meshdir, "mesh.elements")):
        f = line.split()
        if f[2] == "303":
            tri.append([int(f[3]), int(f[4]), int(f[5])])
    if not tri:
        raise SystemExit(f"{meshdir}: no triangles (303) in mesh.elements")
    return ids, x, y, np.array(tri, np.int64) - 1


def node_areas(x, y, tri):
    a = 0.5 * np.abs((x[tri[:, 1]] - x[tri[:, 0]]) * (y[tri[:, 2]] - y[tri[:, 0]])
                     - (x[tri[:, 2]] - x[tri[:, 0]]) * (y[tri[:, 1]] - y[tri[:, 0]]))
    w = np.zeros(len(x))
    for c in range(3):
        np.add.at(w, tri[:, c], a / 3)
    return a, w


def node_gradient(x, y, tri, f):
    """d f / dx, d f / dy at the nodes: per triangle (linear), area-weighted average to the nodes"""
    xa, ya, fa = x[tri[:, 0]], y[tri[:, 0]], f[tri[:, 0]]
    dxb, dyb, dfb = x[tri[:, 1]] - xa, y[tri[:, 1]] - ya, f[tri[:, 1]] - fa
    dxc, dyc, dfc = x[tri[:, 2]] - xa, y[tri[:, 2]] - ya, f[tri[:, 2]] - fa
    det = dxb * dyc - dxc * dyb
    det = np.where(np.abs(det) > 0, det, 1.0)
    gx = (dfb * dyc - dfc * dyb) / det
    gy = (dfc * dxb - dfb * dxc) / det
    w = 0.5 * np.abs(det)
    G = np.zeros((len(x), 2))
    W = np.zeros(len(x))
    for c in range(3):
        np.add.at(G[:, 0], tri[:, c], w * gx)
        np.add.at(G[:, 1], tri[:, c], w * gy)
        np.add.at(W, tri[:, c], w)
    return G / np.maximum(W, 1e-300)[:, None]


class Locator:
    """the old footprint's triangle under each point: (tri index, barycentric weights); a point outside every
    triangle (round-off at the boundary) the nearest node's weight 1"""

    def __init__(self, x, y, tri):
        from scipy.spatial import cKDTree
        self.x, self.y, self.tri = x, y, tri
        self.cx, self.cy = x[tri].mean(1), y[tri].mean(1)
        self.tree = cKDTree(np.c_[self.cx, self.cy])
        self.ntree = cKDTree(np.c_[x, y])

    def __call__(self, px, py, k=12, quiet=False):
        """(nodes (n, 3), weights (n, 3)); a point in no triangle (just outside the old boundary, e.g. on an arc
        between the old arc's chords) takes the nearest candidate triangle's barycentric weights clamped to >= 0
        (the closest point of that triangle)"""
        n = len(px)
        T = np.full(n, -1)
        Wt = np.zeros((n, 3))
        bestT = np.zeros(n, int)
        bestM = np.full(n, -np.inf)
        bestW = np.zeros((n, 3))
        todo = np.arange(n)
        for kk in (min(k, len(self.tri)), min(96, len(self.tri))):      # then a wider search for the misses
            if not len(todo):
                break
            _, cand = self.tree.query(np.c_[px[todo], py[todo]], k=kk)
            cand = cand.reshape(len(todo), -1)
            sub = np.arange(len(todo))                 # rows of cand still looking
            for j in range(cand.shape[1]):
                if not len(sub):
                    break
                q = todo[sub]
                t = cand[sub, j]
                i0, i1, i2 = self.tri[t, 0], self.tri[t, 1], self.tri[t, 2]
                x0, y0 = self.x[i0], self.y[i0]
                d = (self.x[i1] - x0) * (self.y[i2] - y0) - (self.x[i2] - x0) * (self.y[i1] - y0)
                l1 = ((px[q] - x0) * (self.y[i2] - y0) - (self.x[i2] - x0) * (py[q] - y0)) / d
                l2 = ((self.x[i1] - x0) * (py[q] - y0) - (px[q] - x0) * (self.y[i1] - y0)) / d
                l0 = 1 - l1 - l2
                lm = np.minimum(np.minimum(l0, l1), l2)
                better = lm > bestM[q]
                bestM[q[better]] = lm[better]
                bestT[q[better]] = t[better]
                bestW[q[better]] = np.c_[l0, l1, l2][better]
                ok = lm > -1e-9
                T[q[ok]] = t[ok]
                Wt[q[ok]] = np.c_[l0, l1, l2][ok]
                sub = sub[~ok]
            todo = todo[sub]
        if len(todo):                                   # outside every triangle: the closest point of the best one
            T[todo] = bestT[todo]
            w = np.clip(bestW[todo], 0, None)
            Wt[todo] = w / np.maximum(w.sum(1), 1e-300)[:, None]
            if not quiet:
                tri = self.tri[T[todo]]
                qx, qy = np.sum(Wt[todo] * self.x[tri], 1), np.sum(Wt[todo] * self.y[tri], 1)
                dist = np.hypot(qx - px[todo], qy - py[todo])
                log.info(f"remesh: {len(todo)} new nodes just outside the old triangles (by at most {dist.max():.3g} m: "
                         f"the arcs between the old chords): the closest point's values")
        nodes = self.tri[np.maximum(T, 0)].copy()
        return nodes, np.clip(Wt, 0, 1) / np.maximum(np.clip(Wt, 0, 1).sum(1), 1e-300)[:, None]


# ------------------------------------------------------------------ the size field
def _level_values(rec, nb, level=None):
    """a record's values on one level of the extruded mesh, as an array over the footprint columns (NaN where
    missing); level None: the record's top level"""
    g, v = rec
    lv = (g - 1) // nb
    if level is None:
        level = int(lv.max())
    m = lv == level
    out = np.full(nb, np.nan)
    out[((g[m] - 1) % nb)] = v[m]
    return out, level


def base_values(rec, nb):
    """a base-only record (masks: one level, the ice base): its values per column"""
    g, v = rec
    lv = np.unique((g - 1) // nb)
    if len(lv) != 1:
        lv = [int(np.bincount(((g - 1) // nb)).argmax())]
    return _level_values(rec, nb, int(lv[0]))[0]


def grade(h, x, y, tri, g, pairs=None):
    """h_i <= h_j + g |x_i - x_j| along the mesh edges (repeated until nothing changes); pairs (k x 2: a side-1 node and
    its periodic image on side 2) are edges of length 0, so the grading crosses the periodic seam. g: one growth rate,
    or one per node (an edge then takes the larger of its two nodes': --ct-zoom's steeper grading around its band)"""
    e = np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]
    e = np.unique(np.sort(e, 1), axis=0)
    L = np.hypot(x[e[:, 0]] - x[e[:, 1]], y[e[:, 0]] - y[e[:, 1]])
    if pairs is not None and len(pairs):
        e = np.r_[e, pairs]
        L = np.r_[L, np.zeros(len(pairs))]
    gL = (np.maximum(g[e[:, 0]], g[e[:, 1]]) if np.ndim(g) else g) * L
    h = h.copy()
    for it in range(10000):
        h0 = h.copy()
        np.minimum.at(h, e[:, 0], h[e[:, 1]] + gL)
        np.minimum.at(h, e[:, 1], h[e[:, 0]] + gL)
        if np.array_equal(h, h0):
            break
    return h


def size_field(src: SavedState, x, y, tri, h_res, opt):
    """the element size (m) at the old footprint's nodes and a report"""
    nb = len(x)
    f = {**src.diag, **src.frozen}
    gm = base_values(f[find_name(f, "groundedmask")], nb)
    ct = base_values(f[find_name(f, "coldtempmask")], nb)
    u, top = _level_values(f[find_name(f, "velocity 1")], nb)
    v, _ = _level_values(f[find_name(f, "velocity 2")], nb, top)
    u, v = np.nan_to_num(u), np.nan_to_num(v)
    Gu, Gv = node_gradient(x, y, tri, u), node_gradient(x, y, tri, v)
    exx, eyy, exy = Gu[:, 0], Gv[:, 1], 0.5 * (Gu[:, 1] + Gv[:, 0])
    ee = np.sqrt(exx ** 2 + eyy ** 2 + exx * eyy + exy ** 2)
    sp = np.hypot(u, v)
    tx, ty = u / np.maximum(sp, 1e-9), v / np.maximum(sp, 1e-9)
    nx, ny = -ty, tx
    # e_ns = n . E . t (E symmetric): the lateral shear
    ens = nx * (exx * tx + exy * ty) + ny * (exy * tx + eyy * ty)
    grounded = np.nan_to_num(gm, nan=-1) > -0.5
    cold = np.nan_to_num(ct, nan=1) < 0
    h = h_res.copy()
    plug = grounded & (sp > opt["fast_speed"]) & (ee < opt["low_strain"])
    coarse = grounded & (cold | plug)
    h[coarse] = np.maximum(h[coarse], opt["coarse"])
    # the grounding line: grounded nodes with a floating neighbour (and the mask-0 nodes)
    e = np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]
    gl = np.zeros(nb, bool)
    mix = grounded[e[:, 0]] != grounded[e[:, 1]]
    gl[e[mix].ravel()] = True
    gl |= np.abs(np.nan_to_num(gm, nan=-1)) < 0.5
    from scipy.spatial import cKDTree
    per = opt.get("periodic")
    P = np.c_[x[gl], y[gl]]
    if per is not None:
        P = per.wrap(P)[0]
    dgl = cKDTree(P).query(np.c_[x, y])[0] if gl.any() else np.full(nb, np.inf)
    margin = np.abs(ens) > opt["margin_shear"]
    fine = (dgl < opt["gl_band"]) | (margin & (sp > 1.0))
    h[fine] = np.minimum(h[fine], opt["fine"])
    h = grade(h, x, y, tri, opt["grade"], per.seam_pairs(x, y) if per is not None else None)
    _, area = node_areas(x, y, tri)
    est = lambda hh: float(np.sum(area / (0.433 * hh ** 2)))
    pc = lambda a: ", ".join(f"{q:g}%: {np.percentile(a, q):.3g}" for q in (50, 90, 99)) if len(a) else "-"
    rep = [f"surface speed on the grounded bed (m/yr): {pc(sp[grounded])}",
           f"effective strain rate there (1/yr): {pc(ee[grounded])}",
           f"lateral shear |e_ns| there (1/yr): {pc(np.abs(ens[grounded]))}",
           f"coarse (>= {opt['coarse']:g} m): cold {np.sum(area[grounded & cold]) / 1e6:.0f} km2, fast plug flow "
           f"{np.sum(area[plug & ~cold]) / 1e6:.0f} km2 (speed > {opt['fast_speed']:g} m/yr, strain rate < "
           f"{opt['low_strain']:g} /yr)",
           f"fine (<= {opt['fine']:g} m): grounding-line band {np.sum(area[dgl < opt['gl_band']]) / 1e6:.0f} km2 "
           f"(+- {opt['gl_band'] / 1e3:g} km, {int(gl.sum())} GL nodes), margins {np.sum(area[margin]) / 1e6:.0f} "
           f"km2 (|e_ns| > {opt['margin_shear']:g} /yr)",
           f"triangles: old mesh {len(tri)}, size field ~{est(h):.0f} (res_points alone ~{est(h_res):.0f})"]
    return h, rep


def _edges(tri):
    e = np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]
    return np.unique(np.sort(e, 1), axis=0)


def _smooth(f, e, n=2):
    """n passes of averaging each node with its edge neighbours"""
    for _ in range(n):
        s = f.copy()
        c = np.ones(len(f))
        np.add.at(s, e[:, 0], f[e[:, 1]])
        np.add.at(s, e[:, 1], f[e[:, 0]])
        np.add.at(c, e[:, 0], 1)
        np.add.at(c, e[:, 1], 1)
        f = s / c
    return f


def size_field_budget(src: SavedState, x, y, tri, h_res, opt):
    """the size from the distance to two curves, the background scaled to a triangle budget:

        h = min( h_min + grade max(d_GL - b_GL, 0),           the grounding line (+- b_GL at h_min)
                 h_ct + grade max(d_CT - b_CT, 0),            the cold/temperate transition on the grounded bed (the
                                                              stream margins; h_ct opt["fine_ct"], default h_min)
                 clip(s h_res, h_min, h_max) )                the background ([case] res_points), scaled by s
    and at least opt["coarse"] on a grounded bed away from both curves, opt["far_h"] farther than opt["far"] from both; s found by bisection so the estimated
    triangle count sum(area / (0.433 h^2)) is opt["max_triangles"] (no budget: s = 1). The stream margins of a
    thermally controlled bed are the cold/temperate transition, so the distance to it puts the resolution there
    without thresholds on strain rates. If even s at h_max overshoots the budget, the transition band is narrowed."""
    nb = len(x)
    f = {**src.diag, **src.frozen}
    gm = base_values(f[find_name(f, "groundedmask")], nb)
    ct = base_values(f[find_name(f, "coldtempmask")], nb)
    e = _edges(tri)
    grounded = np.nan_to_num(gm, nan=-1) > -0.5
    tempe = np.nan_to_num(ct, nan=1) > 0
    cold = grounded & ~tempe
    from scipy.spatial import cKDTree
    # the grounding line: grounded nodes with a floating neighbour (and the mask-0 nodes); the curve as edge midpoints
    mix = grounded[e[:, 0]] != grounded[e[:, 1]]
    glp = np.c_[0.5 * (x[e[mix, 0]] + x[e[mix, 1]]), 0.5 * (y[e[mix, 0]] + y[e[mix, 1]])]
    m0 = np.abs(np.nan_to_num(gm, nan=-1)) < 0.5
    glp = np.r_[glp, np.c_[x[m0], y[m0]]]
    # the cold/temperate transition: edges between a cold and a temperate node, both grounded
    tr = grounded[e[:, 0]] & grounded[e[:, 1]] & (tempe[e[:, 0]] != tempe[e[:, 1]])
    ctp = np.c_[0.5 * (x[e[tr, 0]] + x[e[tr, 1]]), 0.5 * (y[e[tr, 0]] + y[e[tr, 1]])]
    # periodic: the curves' images across the seam count too (a curve near side 1 refines side 2 as well), and the
    # grading crosses the seam (the periodic node pairs as edges of length 0)
    per = opt.get("periodic")
    wrap = (lambda P: per.wrap(P)) if per is not None else (lambda P: (P, np.arange(len(P))))
    pairs = per.seam_pairs(x, y) if per is not None else None
    dist = lambda P: cKDTree(wrap(P)[0]).query(np.c_[x, y])[0] if len(P) else np.full(nb, np.inf)
    dgl, dct = dist(glp), dist(ctp)
    # directional bands (opt["prev_state"]: the state this mesh was made from, the curves at the last remesh): how far
    # each piece of each curve moved since, and to which side; the band ahead of a moving piece reaches look x that
    # distance (plus the minimum band), behind it and along still pieces only the minimum band
    # A node is fine when ANY piece's band reaches it (not only its nearest piece's: in a corner the nearest piece can
    # be a still one with the minimum band while a moving arm's band ahead should reach the node; job 32775 m001: the
    # arm of the transition moved into such a notch, 2.4 % of the curve on coarse mesh for 400 yr). Pieces grouped by
    # band (10 % classes, each band rounded up to its class); per class the distance from every node to the class's
    # pieces; the excess e(s) = min over classes (d_c - s b_c): fine where e < 0, the size grading from max(e, 0)
    cls_gl = [(dgl.astype(np.float32), float(opt["gl_band"]))]
    cls_ct = [(dct.astype(np.float32), float(opt["ct_band"]))]
    xy = np.c_[x, y]

    def excess_classes(P, bP, bN, pos_now):
        out = []
        for side, bb in ((pos_now, bP), (~pos_now, bN)):
            if not side.any():
                continue
            q = np.exp(np.ceil(np.log(np.maximum(bb, 1.0)) / np.log(1.1) - 1e-9) * np.log(1.1))
            for v in np.unique(q):
                D = np.full(nb, np.inf, np.float32)
                D[side] = cKDTree(wrap(P[q == v])[0]).query(xy[side])[0]
                out.append((D, float(v)))
        return out
    prev = opt.get("prev_state")
    if prev is not None:
        fp = {**prev.diag, **prev.frozen}
        gm0 = base_values(fp[find_name(fp, "groundedmask")], nb)
        ct0 = base_values(fp[find_name(fp, "coldtempmask")], nb)
        if np.isnan(gm0).all():
            raise SystemExit("remesh --directional: the previous state is not on this mesh")
        g0 = np.nan_to_num(gm0, nan=-1) > -0.5
        t0 = np.nan_to_num(ct0, nan=1) > 0
        look, jump = opt.get("look", 2.5), opt.get("band_max", 50e3)
        hn = 2.0 * opt["fine"]                                 # displacements below this: noise of the masks
        report_dir = []

        def bands(Pnow, ein, pos_now, pos_prev, ok_prev, bmin, bdef, label):
            """per current curve piece its band for the nodes on the positive side and for those on the negative side:
            ahead of a moving piece look x the distance moved (plus the minimum), behind it and along still pieces the
            minimum, a new piece the default. Returns the excess classes (see excess_classes)"""
            if not len(Pnow):
                return [(np.full(nb, np.inf, np.float32), float(bdef))]
            mix0 = ok_prev[e[:, 0]] & ok_prev[e[:, 1]] & (pos_prev[e[:, 0]] != pos_prev[e[:, 1]])
            P0 = np.c_[0.5 * (x[e[mix0, 0]] + x[e[mix0, 1]]), 0.5 * (y[e[mix0, 0]] + y[e[mix0, 1]])]
            if not len(P0):
                return excess_classes(Pnow, np.full(len(Pnow), float(bdef)), np.full(len(Pnow), float(bdef)), pos_now)
            # each current piece (edge midpoint): how far the old curve is along the piece's normal (the curve's local
            # direction from the pieces within 3 km; the nearest old point's offset projected on the normal, so a
            # stream's sides that grew with its head count as still), on the old positive side or not
            P0w = wrap(P0)[0]                                  # the old curve with its periodic images
            d0, i0 = cKDTree(P0w).query(Pnow)
            off = P0w[i0] - Pnow
            Pw, iw = wrap(Pnow)                                # the current pieces with their images
            tn = cKDTree(Pw)
            nrm = np.zeros_like(Pnow)
            for q, nb_ in enumerate(tn.query_ball_point(Pnow, r=3e3)):
                Q = Pw[nb_] - Pw[nb_].mean(0)
                if len(nb_) < 3:
                    nrm[q] = off[q] / max(np.hypot(*off[q]), 1e-9)
                    continue
                w, v = np.linalg.eigh(Q.T @ Q)
                nrm[q] = v[:, 0]                                   # the smaller principal axis: the normal
            dn = np.abs(np.sum(off * nrm, 1))
            a, b = e[ein, 0], e[ein, 1]
            side0 = np.where(pos_prev[a] & pos_prev[b], 1.0, np.where(~pos_prev[a] & ~pos_prev[b], -1.0, 0.0))
            disp = np.maximum(dn - hn, 0.0) * side0                # signed: > 0 moved into the positive side
            new = d0 > jump                                        # no old curve near: a new piece, default band
            ahead_w = np.where(new, bdef, np.minimum(bmin + look * np.abs(disp), jump))
            # the band each piece gives the nodes on either side: the side it moves into gets the band ahead
            bP = np.where(new, bdef, np.where(disp > 0, ahead_w, bmin))
            bN = np.where(new, bdef, np.where(disp < 0, ahead_w, bmin))
            mv = np.abs(disp) > 0
            report_dir.append(f"{label}: {mv.sum()} of {len(Pnow)} pieces moved (median {np.median(np.abs(disp[mv])) / 1e3 if mv.any() else 0:.1f} km, "
                              f"max {np.abs(disp).max() / 1e3:.1f} km; {int(np.sum(disp > 0))} into the "
                              f"{'grounded' if label == 'grounding line' else 'temperate'} side), {int(new.sum())} new")
            return excess_classes(Pnow, bP, bN, pos_now)
        cls_gl = bands(glp[:mix.sum()], mix, grounded, g0, np.ones(nb, bool), opt.get("band_min_gl", 5e3),
                        opt["gl_band"], "grounding line")
        cls_ct = bands(ctp, tr, tempe, t0, g0 & grounded, opt.get("band_min_ct", 2e3), opt["ct_band"],
                        "cold/temperate transition")
        for r_ in report_dir:
            log.info(f"remesh: directional: {r_}")
    _, area = node_areas(x, y, tri)
    hmin, hmax, hc, g = opt["fine"], opt["h_max"], opt["coarse"], opt["grade"]
    # --h-max-bg: the background and the grounded bed near the curves capped lower than --h-max, so only the far
    # upstream (--far-h) and the shelf (--shelf-h) reach --h-max (default: --h-max for all)
    hbmax = min(float(opt.get("h_max_bg") or hmax), hmax)
    count = lambda h: float(np.sum(area / (0.433 * h ** 2)))

    def excess(cls, sc_, floor=0.0):
        """min over the classes of (distance - band), each band scaled by sc_ (the budget's narrowing) but not below
        floor (nor above its own width): the minimum band of still pieces is kept whatever the budget (it was halved
        too, to 1 km, barely more than the trigger's 1 km safety distance: job 32775)"""
        e_ = np.full(nb, np.inf, np.float32)
        for D, v in cls:
            np.minimum(e_, D - np.float32(max(sc_ * v, min(floor, v))), out=e_)
        return e_.astype(float)
    eg = excess(cls_gl, 1.0)                                   # the grounding line's bands are never narrowed
    # --ct-zoom XMIN XMAX H BAND: the transition pieces with x in [XMIN, XMAX] (km) also at H (m) within +- BAND (km),
    # graded away from that band at --ct-zoom-grade (steeper than --grade: a fine zone costs ~1/(grade H) triangles per
    # metre of curve and side in its graded halo); everything else as without it
    zoom = opt.get("ct_zoom")
    if zoom and len(ctp):
        zx0, zx1, zh, zb = float(zoom[0]) * 1e3, float(zoom[1]) * 1e3, float(zoom[2]), float(zoom[3]) * 1e3
        zg = float(opt.get("ct_zoom_grade") or 0.2)
        inz = (ctp[:, 0] >= zx0) & (ctp[:, 0] <= zx1)
        dz = dist(ctp[inz]) if inz.any() else np.full(nb, np.inf)
        hz = zh + zg * np.maximum(dz - zb, 0.0)
        log.info(f"remesh: ct zoom: {int(inz.sum())} transition pieces in x {zx0 / 1e3:g}..{zx1 / 1e3:g} km at {zh:g} m "
                 f"within +- {zb / 1e3:g} km, graded {zg:g} m/m")
    else:
        hz = None
    # --warm-band DT H: the grounded cold bed within DT kelvin of melting at most H (the subtemperate sliding zone: a
    # stream head that is not yet temperate slides on its basal temperature, beta ~ exp((Tm - T)/0.15 K), so its
    # speed changes by e per 0.15 K there and the transition curve alone does not refine it)
    warm = None
    wb = opt.get("warm_band")
    if wb:
        dT_w, h_w = float(wb[0]), float(wb[1])
        Tr = src.layout.to_records(src.x).get("Temperature")
        if Tr is None:
            log.warning("remesh: --warm-band: no Temperature in the state, ignored")
        else:
            lvl = _level_values(f[find_name(f, "coldtempmask")], nb)[1]
            Tb = _level_values(Tr, nb, lvl)[0]
            warm = cold & np.isfinite(Tb) & (Tb > 273.15 - dT_w)
            log.info(f"remesh: warm band: {int(warm.sum())} grounded cold base nodes within {dT_w:g} K of melting "
                     f"at most {h_w:g} m")

    def build(sc, bct, graded=False):
        ect = excess(cls_ct, bct / opt["ct_band"], opt.get("band_min_ct", 2e3) if prev is not None else 0.0)
        hgl = hmin + g * np.maximum(eg, 0)
        hct = opt.get("fine_ct", hmin) + g * np.maximum(ect, 0)   # the margins: their own (finer) size
        hbg = np.clip(sc * h_res, hmin, hbmax)
        # the grounded bed away from both curves, cold (frozen) or temperate (the streams' interiors: fast, little
        # deformation), at least opt["coarse"]: only the boundaries are fine
        far = grounded & (eg > 0) & (ect > 0)
        hbg[far] = np.maximum(hbg[far], min(hc, hbmax))
        # and coarser still far from both (default 5 km beyond 200 km): the interior away from any margin
        far2 = grounded & (np.minimum(dgl, dct) > opt.get("far", np.inf))
        hbg[far2] = np.maximum(hbg[far2], min(opt.get("far_h", hc), hmax))
        # floating ice outside the grounding-line band at least opt["shelf_h"] (--shelf-h): the shelf beyond the
        # full-Stokes strip is SSA, nothing there needs the background's resolution
        if opt.get("shelf_h"):
            fl = ~grounded & (eg > 0)
            hbg[fl] = np.maximum(hbg[fl], min(opt["shelf_h"], hmax))
        h_ = np.minimum(np.minimum(hgl, hct), hbg)
        if warm is not None:                                  # --warm-band
            h_ = np.where(warm, np.minimum(h_, h_w), h_)
        if hz is not None:                                    # --ct-zoom: its band and its own (steeper) grading
            gn = np.where(hz < h_, zg, g)
            h_ = np.minimum(h_, hz)
            return grade(h_, x, y, tri, gn, pairs) if graded else h_
        return grade(h_, x, y, tri, g, pairs) if graded else h_
    bct = opt["ct_band"]
    target = opt.get("max_triangles")
    # the budget search on the ungraded size (grading is the slow part), then once more with the target scaled by
    # the grading's effect on the count (grading only refines: the graded count is the larger)
    target0 = target
    if not target:
        sc, note = 1.0, "no budget: the background res_points as they are"
    else:
        target = float(target)
        sc_max = hbmax / max(float(h_res.min()), 1.0)
        while count(build(sc_max, bct)) > target and bct > hmin:
            bct *= 0.5                                       # even the coarsest background overshoots: narrower
        if hmin < bct < opt["ct_band"]:
            # halving overshot (job 32775 dry run: 757k triangles of a 1M budget): the widest band between bct and 2 bct
            # that still fits with the coarsest background
            lo, hi = bct, min(2.0 * bct, float(opt["ct_band"]))
            for _ in range(12):
                mid = np.sqrt(lo * hi)
                if count(build(sc_max, mid)) <= target:
                    lo = mid
                else:
                    hi = mid
            bct = lo
        if count(build(sc_max, bct)) > target:
            sc, note = sc_max, f"the budget {target:.0f} is below the floor {count(build(sc_max, bct)):.0f}: using it"
        elif count(build(1.0, bct)) <= target:              # the budget is a cap: never finer than res_points
            sc, note = 1.0, (f"the background res_points as they are: ~{count(build(1.0, bct, True)):.0f} triangles, "
                             f"under the budget")
        else:
            def search(tgt):
                lo, hi = 1.0, sc_max
                for _ in range(60):
                    mid = np.sqrt(lo * hi)
                    if count(build(mid, bct)) > tgt:
                        lo = mid
                    else:
                        hi = mid
                    if hi / lo < 1.005:
                        break
                return hi
            sc = search(target)
            ratio = count(build(sc, bct, True)) / max(count(build(sc, bct)), 1.0)
            sc = search(target / ratio)
            note = f"background res_points x {sc:.3g} (grading adds {100 * (ratio - 1):.1f}%)"
        if bct < opt["ct_band"]:
            note += f"; the transition band narrowed to +- {bct / 1e3:g} km to fit"
    h = build(sc, bct, True)
    bins = [0, 1.5 * hmin, 1000, 2000, 4000, 1e9]
    lab = [f"<= {1.5 * hmin:.0f} m", "..1 km", "1..2 km", "2..4 km", "> 4 km"]
    fr = [np.sum(area[(h > a) & (h <= b)]) / area.sum() * 100 for a, b in zip(bins[:-1], bins[1:])]
    rep = [f"curves: grounding line {len(glp)} points, cold/temperate transition {len(ctp)} points (grounded); "
           f"{note}",
           f"fine (<= {1.5 * hmin:.0f} m): GL band +- {opt['gl_band'] / 1e3:g} km {np.sum(area[dgl < opt['gl_band']]) / 1e6:.0f} km2, "
           f"transition band +- {bct / 1e3:g} km {np.sum(area[dct < bct]) / 1e6:.0f} km2; growth {g:g} m/m away from "
           f"them; grounded bed away from both (frozen or the streams' interiors) >= {min(hc, hbmax):g} m"
           + (f"; shelf outside the GL band >= {min(opt['shelf_h'], hmax):g} m" if opt.get("shelf_h") else ""),
           "area by size: " + ", ".join(f"{l} {v:.1f}%" for l, v in zip(lab, fr)),
           f"triangles: old mesh {len(tri)}, new ~{count(h):.0f}" + (f" (budget {target:.0f})" if target else "")
           + f"; footprint nodes ~{count(h) / 2:.0f}"]
    return h, rep


# ------------------------------------------------------------------ geometry
def write_pos(path, x, y, tri, h):
    with open(path, "w") as f:
        f.write('View "size" {\n')
        for a, b, c in tri:
            f.write(f"ST({float(x[a])!r},{float(y[a])!r},0,{float(x[b])!r},{float(y[b])!r},0,{float(x[c])!r},"
                    f"{float(y[c])!r},0){{{float(h[a])!r},{float(h[b])!r},{float(h[c])!r}}};\n")
        f.write("};\n")


class Periodic:
    """The periodic frame of a footprint: a sector (side 2 = side 1 rotated by the angle A about the apex) or a strip,
    the sector of infinite radius (side 2 = side 1 translated by the width W across the flow; flow convergence 1).
    Everything the remesher does with the geometry goes through it, the same for both."""

    def __init__(self, c):
        self.strip = not c.get("sector_angle")
        self.A = 0.0 if self.strip else np.radians(float(c["sector_angle"]))
        self.W = float(c.get("width", 0.0))
        # where the divide is: a sector's divide radius (inverted: the outer arc), a strip's at x = 0 (the chain's start)
        self.divide = None if self.strip else (float(c["sector_divide_km"]) * 1e3 if c.get("sector_divide_km") else None)
        self.divide_last = (not self.strip) and self.divide is not None    # the divide at the chain's outer end
        if self.strip and not c.get("periodic_sides"):
            raise SystemExit("remesh: a strip needs periodic sides ([case] periodic_sides)")
        if not self.strip and c.get("sector_cut_seed") is None:
            raise SystemExit("remesh: a sector must be cut ([case] sector_cut_seed): its sides are kept as they are")

    def image(self, x, y):
        """side 1 -> side 2"""
        if self.strip:
            return x, y + self.W
        ca, sa = np.cos(self.A), np.sin(self.A)
        return ca * x - sa * y, sa * x + ca * y

    def inverse(self, x, y):
        """side 2 -> side 1"""
        if self.strip:
            return x, y - self.W
        ca, sa = np.cos(self.A), np.sin(self.A)
        return ca * x + sa * y, -sa * x + ca * y

    def wrap(self, P):
        """points P (n x 2) with their images one period either way: (3n x 2, the index of each into P)"""
        P = np.asarray(P, float).reshape(-1, 2)
        a = np.c_[self.image(P[:, 0], P[:, 1])]
        b = np.c_[self.inverse(P[:, 0], P[:, 1])]
        return np.r_[P, a, b], np.tile(np.arange(len(P)), 3)

    def seam_pairs(self, x, y, tol=0.5):
        """the periodic node pairs of a footprint (k x 2: a node and the node at its image, within tol m)"""
        from scipy.spatial import cKDTree
        ix, iy = self.image(np.asarray(x, float), np.asarray(y, float))
        d, j = cKDTree(np.c_[x, y]).query(np.c_[ix, iy])
        i = np.nonzero(d < tol)[0]
        return np.c_[i, j[i]]

    def along(self, x, y):
        """the coordinate along the flow the bed may depend on alone: a sector's radius, a strip's x"""
        return np.asarray(x, float) if self.strip else np.hypot(x, y)

    def from_divide(self, x, y):
        """the distance from the divide ([case] res_points are given along it)"""
        r = self.along(x, y)
        return (self.divide - r) if self.divide is not None else r

    def side_path(self, case, mesh):
        return os.path.join(case, f"{'strip' if self.strip else 'sector'}_side1_{mesh}.txt")

    def load_side(self, case, mesh, sx, sy):
        """side 1 as points (x, y) from the inner end (small r / x) out: the mesh's own side file, else the setup's
        (a sector), else the old mesh's nodes on y = 0 (a strip)"""
        p = self.side_path(case, mesh)
        if self.strip:
            if os.path.exists(p):
                X, Y = np.loadtxt(p, ndmin=2).T
            else:
                X = np.unique(np.round(np.asarray(sx)[np.abs(sy) < 1e-3], 6))
                Y = np.zeros_like(X)
            o = np.argsort(X)
            return X[o], Y[o], p
        if not os.path.exists(p):
            p = os.path.join(case, "sector_side1.txt")
        R, P = np.loadtxt(p, ndmin=2).T
        return R * np.cos(P), R * np.sin(P), p

    def save_side(self, case, mesh, X, Y, note):
        p = self.side_path(case, mesh)
        if self.strip:
            np.savetxt(p, np.c_[X, Y], fmt="%.17g", header=f"strip side 1 (x, y m) of mesh {mesh}, {note}")
        else:          # (r, phi): what ess/case.py sector_partition reads
            np.savetxt(p, np.c_[np.hypot(X, Y), np.arctan2(Y, X)], fmt="%.17g",
                       header=f"cut sector side 1 (r m, phi rad) of mesh {mesh}, {note}")
        return p

    def geo(self, X, Y, pos_name):
        """gmsh .geo of the footprint with side 1 through (X, Y), side 2 its image, the ends the divide and the front
        (arcs about the apex; a strip's: straight, the arcs of infinite radius), the size from the background view
        pos_name. Physical groups as ess/case.py: surface 21, divide 22, front 23, side 1 24, side 2 25"""
        n = len(X)
        X2, Y2 = self.image(np.asarray(X), np.asarray(Y))
        out = ["// generated by ess remesh: " + ("a periodic strip" if self.strip else "a cut sector") +
               ", the size from a background field (the state), see ess/remesh.py",
               # Delaunay (5), as ess setup: random, isotropic triangles. Frontal-Delaunay (6) lays the triangles in
               # rows (straight lines of aligned edges, which the streams lock onto)
               "Mesh.Algorithm = 5;", "Mesh.MeshSizeFromPoints = 0;", "Mesh.MeshSizeExtendFromBoundary = 0;",
               "Mesh.MeshSizeFromCurvature = 0;", f'Merge "{pos_name}";',
               "Field[1] = PostView;", "Field[1].ViewIndex = 0;", "Background Field = 1;",
               "Point(100000) = {0, 0, 0, 1000};   // the apex (a sector's arcs' centre)"]
        for k in range(n):
            out.append(f"Point({k + 1}) = {{{float(X[k])!r}, {float(Y[k])!r}, 0, 1000}};")
        for k in range(n):
            out.append(f"Point({n + k + 1}) = {{{float(X2[k])!r}, {float(Y2[k])!r}, 0, 1000}};")
        s1, s2 = list(range(1, n)), list(range(n, 2 * n - 1))
        for k in range(n - 1):
            out.append(f"Line({k + 1}) = {{{k + 1}, {k + 2}}};")
        for k in range(n - 1):
            out.append(f"Line({n + k}) = {{{n + k + 1}, {n + k + 2}}};")
        a_in, a_out = 2 * n - 1, 2 * n
        end = (lambda i, a, b: f"Line({i}) = {{{a}, {b}}};") if self.strip else \
            (lambda i, a, b: f"Circle({i}) = {{{a}, 100000, {b}}};")
        out += [end(a_in, 1, n + 1), end(a_out, n, 2 * n)]
        j = lambda v: ", ".join(str(t) for t in v)
        loop = s1 + [a_out] + [-l for l in reversed(s2)] + [-a_in]
        divide, front = ((a_out,), (a_in,)) if self.divide_last else ((a_in,), (a_out,))
        per = (f"Translate {{0, {self.W!r}, 0}}" if self.strip else
               f"Rotate {{{{0, 0, 1}}, {{0, 0, 0}}, {float(self.A)!r}}}")
        out += [f"Transfinite Curve {{{j(s1 + s2)}}} = 2;     // one element edge per side segment",
                f"Curve Loop(1) = {{{j(loop)}}};", "Plane Surface(100) = {1};",
                f"Periodic Curve {{{j(s2)}}} = {{{j(s1)}}} {per};",
                "Physical Surface(21) = {100};", f"Physical Curve(22) = {{{j(divide)}}};",
                f"Physical Curve(23) = {{{j(front)}}};", f"Physical Curve(24) = {{{j(s1)}}};",
                f"Physical Curve(25) = {{{j(s2)}}};"]
        return "\n".join(out) + "\n"


def refine_chain(X, Y, hfun):
    """a side chain (points X, Y) with each segment longer than hfun at its midpoint split into equal straight parts
    (the side's shape unchanged); hfun(x, y) on arrays"""
    ox, oy = [X[0]], [Y[0]]
    H = hfun(0.5 * (X[:-1] + X[1:]), 0.5 * (Y[:-1] + Y[1:]))
    for k in range(len(X) - 1):
        L = np.hypot(X[k + 1] - X[k], Y[k + 1] - Y[k])
        m = max(1, int(np.ceil(L / max(float(H[k]), 1.0) - 0.2)))
        for jj in range(1, m + 1):
            ox.append(X[k] + (X[k + 1] - X[k]) * jj / m)
            oy.append(Y[k] + (Y[k + 1] - Y[k]) * jj / m)
    return np.array(ox), np.array(oy)


# ------------------------------------------------------------------ the state
def interpolate_state(src: SavedState, nbs, sx, sy, stri, dx, dy, divide=None, along=None, located=None):
    """src (on the old footprint sx, sy, stri; nbs columns) onto the new footprint dx, dy (same levels).
    located: (nodes, weights) of the new nodes already found (e.g. ess transfer --tile-mesh: in a tiled copy of the old
    footprint). Returns (layout, x, frozen, diag)."""
    nbd = len(dx)
    if located is not None:
        nodes, W = located
    else:
        nodes, W = Locator(sx, sy, stri)(dx, dy)
    near = nodes[np.arange(nbd), np.argmax(W, 1)]
    from scipy.spatial import cKDTree
    stree = cKDTree(np.c_[sx, sy])
    # the coordinate the bed may depend on alone (along: Periodic.along; a sector's radius, a strip's x)
    along = along or (lambda x_, y_: np.hypot(x_, y_))
    rs, rd = along(sx, sy), along(dx, dy)

    def onto(rec, name):
        g, v = rec
        lv, col = (g - 1) // nbs, (g - 1) % nbs
        levels = np.unique(lv)
        ismask = name.lower() in MASKS
        full = np.full((int(levels.max()) + 1, nbs), np.nan)
        full[lv, col] = v
        gids, vals = [], []
        whole = [L for L in levels if np.isfinite(full[L]).all()]
        if whole:                                          # complete levels: all at once
            F = full[whole]                                # (levels, nbs)
            val = F[:, near] if ismask else np.einsum("lnk,nk->ln", F[:, nodes], W)
            for i, L in enumerate(whole):
                gids.append(L * nbd + np.arange(nbd) + 1)
                vals.append(val[i])
        for L in [L for L in levels if L not in set(whole)]:
            have = np.isfinite(full[L])
            cover = np.ones(nbd, bool) if have.mean() > 0.99 else have[near]   # partial: where the nearest has it
            fill = full[L].copy()
            idx = np.where(have)[0]                        # gaps: the nearest old value
            _, k = cKDTree(np.c_[sx[idx], sy[idx]]).query(np.c_[sx[~have], sy[~have]])
            fill[~have] = full[L][idx[k]]
            val = fill[near] if ismask else np.sum(W * fill[nodes], 1)
            c = np.where(cover)[0]
            gids.append(L * nbd + c + 1)
            vals.append(val[c])
        g2, v2 = np.concatenate(gids).astype(np.int64), np.concatenate(vals)
        o = np.argsort(g2)
        return g2[o], v2[o]

    recs = {}
    for b in src.layout.blocks:
        recs[b.name] = onto((b.gids, src.layout.split(src.x)[b.name]), b.name)
    frozen = {k: onto(r, k) for k, r in src.frozen.items()}
    diag = {}
    for k, r in src.diag.items():            # only the warm start and the coordinates (the rest are outputs the next
        kl = k.lower()                       # run writes again)
        if kl in ("velocity 1", "velocity 2", "velocity 3", "pressure", "coordinate 3"):
            diag[k] = onto(r, k)
    # the water sheet: a state of the run (carried between runs as an output, "water sheet thickness" in diag), so
    # onto the new mesh too, as the frozen field the next run starts its sheet from; without it every remesh
    # restarted the sheet from its initial condition (jobs up to 31811)
    if not any(k.lower() == "water sheet thickness" for k in frozen):
        ks = [k for k in src.diag if k.lower() == "water sheet thickness"]
        if ks:
            frozen["Water Sheet Thickness"] = onto(src.diag[ks[0]], ks[0])
    # the coordinates: the new mesh's x, y on every level the old ones covered
    for k in [k for k in src.diag if k.lower() in ("coordinate 1", "coordinate 2")]:
        g, _ = src.diag[k]
        L = np.unique((g - 1) // nbs)
        gg = (L[:, None] * nbd + np.arange(nbd)[None, :] + 1).ravel()
        diag[k] = (gg, np.tile(dx if k.lower() == "coordinate 1" else dy, len(L)))
    # the bed: radial when it is (by radius: exact, no smoothing over repeated remeshes)
    kb = find_name(frozen, "bedrock")
    gS, bS = src.frozen[find_name(src.frozen, "bedrock")]
    lvS, colS = (gS - 1) // nbs, (gS - 1) % nbs
    m0 = lvS == lvS.min()
    bcol = np.full(nbs, np.nan)
    bcol[colS[m0]] = bS[m0]
    ok = np.isfinite(bcol)
    o = np.argsort(rs[ok])
    rr, bb = rs[ok][o], bcol[ok][o]
    radial = float(np.max(np.abs(np.interp(rs[ok], rr, bb) - bcol[ok]))) < 0.05 if ok.any() else False
    gB, vB = frozen[kb]
    if radial:
        vB = np.interp(rd[(gB - 1) % nbd], rr, bb)
        frozen[kb] = (gB, vB)
        log.info("remesh: the bed depends on the coordinate along the flow alone (r, or a strip's x): interpolated by it")
    else:
        log.info("remesh: the bed is not radial: interpolated in the triangles")
    bed_col = np.full(nbd, np.nan)
    bed_col[(gB - 1) % nbd] = vB
    # Zb: on the bed where grounded, not below it elsewhere
    names = {b.name.lower(): b.name for b in src.layout.blocks}
    if "zb" in names:
        gm_g, gm_v = frozen[find_name(frozen, "groundedmask")]
        gmc = np.full(nbd, -1.0)
        gmc[(gm_g - 1) % nbd] = gm_v
        g, z = recs[names["zb"]]
        c = (g - 1) % nbd
        recs[names["zb"]] = (g, np.where(gmc[c] > -0.5, bed_col[c], np.maximum(z, bed_col[c])))
    layout = StateLayout([Block(b.name, recs[b.name][0], b.scale) for b in src.layout.blocks])
    x = np.concatenate([recs[b.name][1] for b in src.layout.blocks])
    return layout, x, frozen, diag


def remesh_distance(x, y, tri, fine, nlev, h_target=None):
    """'Remesh Distance' for elmer/RemeshTrigger.F90: at each footprint node the distance (m) to the nearest node whose
    size is above 1.3 fine, on every one of nlev levels: (gids, values, measured sizes). The size: h_target, the size
    field the mesh was made from (before the random jitter), when given; else the measured local size (the mean length
    of the node's edges). The measured one put nodes inside the fine bands above 1.3 fine (gmsh's edges scatter
    around the target, and the jitter adds up to 16 %), so the grounding line was "in coarse mesh" right after every
    remesh and the trigger fired at the minimum step count every time (job 31838)"""
    from scipy.spatial import cKDTree
    e = _edges(tri)
    L = np.hypot(x[e[:, 0]] - x[e[:, 1]], y[e[:, 0]] - y[e[:, 1]])
    s, c = np.zeros(len(x)), np.zeros(len(x))
    for k in (0, 1):
        np.add.at(s, e[:, k], L)
        np.add.at(c, e[:, k], 1)
    h = s / np.maximum(c, 1)
    coarse = (h if h_target is None else h_target) > 1.3 * fine
    d = cKDTree(np.c_[x[coarse], y[coarse]]).query(np.c_[x, y])[0] if coarse.any() else np.full(len(x), 1e9)
    nb = len(x)
    g = (np.arange(nlev)[:, None] * nb + np.arange(nb)[None, :] + 1).ravel().astype(np.int64)
    return g, np.tile(d, nlev), h


def levels_of(src: SavedState, nb):
    """the number of extruded levels of a state on a footprint of nb nodes"""
    f = {**src.diag, **src.frozen}
    g, _ = f[find_name(f, "bedrock")]
    return int((int(g.max()) - 1) // nb + 1)


def mark(cfg, src: SavedState, mesh: str, fine: float):
    """'Remesh Distance' of a state on its own (old) mesh, so a run on it can trigger the first remesh"""
    ids, x, y, tri = read_footprint(os.path.join(cfg["paths"]["case_dir"], mesh))
    g, d, h = remesh_distance(x, y, tri, fine, levels_of(src, len(ids)))
    log.info(f"remesh: Remesh Distance on mesh {mesh}: {int(np.sum(h <= 1.3 * fine))} of {len(ids)} footprint nodes "
             f"fine (<= {1.3 * fine:g} m)")
    return g, d


# ------------------------------------------------------------------ driver
def remesh(cfg, src: SavedState, name: str, src_mesh: str, n_procs: int, opt: dict, run=None, dry=False):
    """the new footprint `name` in the case dir (geo, size view, msh, Elmer mesh, partitioning.<n_procs>) and the
    state on it, for a cut sector or a periodic strip (a sector of infinite radius: class Periodic). Returns (layout,
    x, frozen, diag, report lines)."""
    from .case import sector_partition
    c = cfg.get("case", {})
    case = cfg["paths"]["case_dir"]
    fr = Periodic(c)
    front = float(c["front_km"]) * 1e3
    ids, sx, sy, stri = read_footprint(os.path.join(case, src_mesh))
    nbs = len(ids)
    # the base size (res_points along the distance from the divide)
    pts = np.array([[float(a) * 1e3, float(b)] for a, b in c["res_points"]])
    h_res = np.interp(fr.from_divide(sx, sy), pts[:, 0], pts[:, 1])
    opt = dict(opt, periodic=fr)          # the size field periodic across the seam (wrapped distances, grading)
    pairs = fr.seam_pairs(sx, sy)
    log.info(f"remesh: {len(pairs)} periodic node pairs on the old footprint (the size field made periodic across them)")
    if opt.get("mode", "curves") == "curves":
        if opt.get("prev") and opt.get("prev_state") is None:
            opt = dict(opt, prev_state=load_state(opt["prev"]))
            log.info(f"remesh: directional bands from the motion since {opt['prev']}")
        h, rep = size_field_budget(src, sx, sy, stri, h_res, opt)
    else:
        h, rep = size_field(src, sx, sy, stri, h_res, opt)
    for line in rep:
        log.info("remesh: " + line)
    if dry:
        return None, None, None, None, rep
    # the side: the old chain, its segments split to the new size (at both sides: the smaller of side 1 and its image)
    X, Y, side_src = fr.load_side(case, src_mesh, sx, sy)
    hl = Locator(sx, sy, stri)

    def hfun(px, py):
        out = []
        for qx, qy in ((px, py), fr.image(px, py)):
            nd, w = hl(qx, qy, quiet=True)
            out.append(np.sum(w * h[nd], 1))
        return np.minimum(out[0], out[1])
    X2, Y2 = refine_chain(X, Y, hfun)
    side_new = fr.save_side(case, name, X2, Y2, f"from {os.path.basename(side_src)} with its segments split "
                            f"({len(X) - 1} -> {len(X2) - 1})")
    R, R2 = X, X2
    # a random factor on the size (log-uniform, +- opt["jitter"], one per old node, then graded): no regular patches
    # even where the size is uniform
    h0 = h.copy()                         # the designed size, before the jitter: what Remesh Distance measures from
    jit = float(opt.get("jitter", 0.15))
    if jit > 0:
        rng = np.random.default_rng(int(opt.get("seed", 0)) + len(R2))
        _, area_ = node_areas(sx, sy, stri)
        n0 = np.sum(area_ / h ** 2)
        hj = grade(h * np.exp(rng.uniform(-jit, jit, len(h))), sx, sy, stri, opt["grade"], pairs)
        # grading takes the smaller neighbour, so the jitter refines on balance: scaled back to the same count
        h = hj * np.sqrt(np.sum(area_ / hj ** 2) / n0)
    write_pos(os.path.join(case, f"{name}_size.pos"), sx, sy, stri, h)
    with open(os.path.join(case, f"{name}.geo"), "w") as f:
        f.write(fr.geo(X2, Y2, f"{name}_size.pos"))
    gmsh, eg = c.get("gmsh", "gmsh"), c.get("elmergrid", "ElmerGrid")
    run = run or (lambda cmd: subprocess.run(cmd, cwd=case, check=True))
    run([gmsh, f"{name}.geo", "-1", "-2", "-format", "msh2", "-o", f"{name}.msh"])
    out = os.path.join(case, name)
    if os.path.isdir(out):
        shutil.rmtree(out)
    run([eg, "14", "2", f"{name}.msh", "-autoclean", "-out", name])
    _, dx, dy, dtri = read_footprint(out)
    rep.append(f"new mesh {name}: {len(dx)} nodes, {len(dtri)} triangles (old {nbs} nodes, {len(stri)} triangles); "
               f"side segments {len(R) - 1} -> {len(R2) - 1}")
    log.info("remesh: " + rep[-1])
    if n_procs > 1:   # periodic partners together, on the map that makes both sides straight (a sector's r, angle;
                      # a strip's x, y - side 1)
        sector_partition(case, name, n_procs, float(np.degrees(fr.A)), front, eg,
                         metisper=c.get("partitioner") == "metisper", msh=f"{name}.msh", side_file=side_new,
                         strip_width=fr.W if fr.strip else None)
    layout, x, frozen, diag = interpolate_state(src, nbs, sx, sy, stri, dx, dy, fr.divide, along=fr.along)
    nlev = levels_of(src, nbs)
    nd_, w_ = hl(dx, dy, quiet=True)
    ht = np.sum(w_ * h0[nd_], 1)          # the designed size at the new nodes
    g, d, hn = remesh_distance(dx, dy, dtri, opt["fine"], nlev, h_target=ht)
    for k in [k for k in frozen if k.lower() == "remesh distance"]:
        del frozen[k]
    frozen["Remesh Distance"] = (g, d)
    rep.append(f"new mesh: {int(np.sum(ht <= 1.3 * opt['fine']))} of {len(dx)} footprint nodes in the fine bands "
               f"(designed size <= {1.3 * opt['fine']:g} m; measured mean edge there "
               f"{np.median(hn[ht <= 1.3 * opt['fine']]) if np.any(ht <= 1.3 * opt['fine']) else 0:.0f} m median)")
    return layout, x, frozen, diag, rep
