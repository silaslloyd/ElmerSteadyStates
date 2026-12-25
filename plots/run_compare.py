#!/usr/bin/env python3
"""Two runs of the same strip compared over model time, from their packed frames (plots/job_frames.py: OUT_seg*.npz,
e.g. every 1000 yr), as plots: one figure of whole-domain measures against time, one of along-flow profiles at
chosen times.

    python3 plots/run_compare.py --a LABEL "GLOB" --b LABEL "GLOB" OUT.png [--tmax 14000] [--points 300,400,500,540]
                                 [--y KM] [--profiles 2000,8000,14000]
                                 [--measures "grounded volume,zs,speed"]

e.g. --a half "work/coarse_rect_gl549/half1000_seg*.npz" --b fine "work/coarse_rect_gl549/edge1000_seg*.npz"

Measures (each frame; integrals over the footprint with node areas from a Delaunay triangulation of the nodes,
triangles with an edge over 25 km left out):
  ice volume (km^3, surface minus base), grounded area (km^2, GroundedMask > 0.5), grounding line x (km: mean, min,
  max of the grounding-line nodes, |GroundedMask| < 0.5), temperate share of the grounded bed (ColdTempMask > 0),
  mean and max surface speed over grounded ice, surface speed at points (x km, at y = --y, default mid-strip),
  basal melt over the grounded bed (km^3/yr, Melt Rate when written), mean water sheet thickness over the grounded
  temperate bed (Water Sheet Thickness), mean basal temperature over the grounded bed.
Profiles (OUT with _profiles before the extension): across-strip means in 2 km bins of x of the surface and base
elevation and the surface speed, at the frames nearest --profiles (default: 3 times up to --tmax), both runs.
Frames after --tmax are left out. The runs need not share meshes or output times."""
import glob
import json
import os
import sys

import numpy as np


def opts_of(argv):
    o, pos, i = {}, [], 0
    while i < len(argv):
        a = argv[i]
        if a in ("--a", "--b"):
            o[a[2:]] = (argv[i + 1], argv[i + 2])
            i += 3
        elif a.startswith("--"):
            o[a[2:]] = argv[i + 1]
            i += 2
        else:
            pos.append(a)
            i += 1
    return o, pos


def weights(x, y, emax=25e3):
    from scipy.spatial import Delaunay
    tri = Delaunay(np.c_[x, y]).simplices
    P = np.stack([np.c_[x[tri[:, k]], y[tri[:, k]]] for k in range(3)], 1)
    e = np.max([np.linalg.norm(P[:, (k + 1) % 3] - P[:, k], axis=1) for k in range(3)], 0)
    tri = tri[e < emax]
    a = 0.5 * np.abs((x[tri[:, 1]] - x[tri[:, 0]]) * (y[tri[:, 2]] - y[tri[:, 0]])
                     - (x[tri[:, 2]] - x[tri[:, 0]]) * (y[tri[:, 1]] - y[tri[:, 0]]))
    w = np.zeros(len(x))
    for k in range(3):
        np.add.at(w, tri[:, k], a / 3)
    return w


def match(xa, ya, xb, yb):
    """index into (xb, yb) of each (xa, ya) node (same nodes, maybe another order), or None"""
    if len(xa) != len(xb):
        return None
    ka = np.round(xa).astype(np.int64) * 10_000_000 + np.round(ya).astype(np.int64)
    kb = np.round(xb).astype(np.int64) * 10_000_000 + np.round(yb).astype(np.int64)
    ob = np.argsort(kb)
    pos = np.searchsorted(kb[ob], ka)
    pos = np.clip(pos, 0, len(kb) - 1)
    if not np.all(kb[ob][pos] == ka):
        return None
    return ob[pos]


class _NpzMap:
    """an .npz read lazily: the members stored uncompressed (job_frames --uncompressed) memory-mapped (a frame's slice
    reads only that frame, and nothing stays in memory), compressed ones loaded once each and kept"""
    def __init__(self, path):
        import zipfile
        self.path, self.cache, self.off = path, {}, {}
        self._z = np.load(path, allow_pickle=True)
        self.files = [f for f in self._z.files]
        with zipfile.ZipFile(path) as zf, open(path, "rb") as fh:
            for info in zf.infolist():
                if info.compress_type != zipfile.ZIP_STORED or not info.filename.endswith(".npy"):
                    continue
                fh.seek(info.header_offset)
                h = fh.read(30)
                n, m = int.from_bytes(h[26:28], "little"), int.from_bytes(h[28:30], "little")
                fh.seek(info.header_offset + 30 + n + m)
                ver = np.lib.format.read_magic(fh)
                shape, fortran, dtype = (np.lib.format.read_array_header_1_0(fh) if ver == (1, 0)
                                         else np.lib.format.read_array_header_2_0(fh))
                if dtype.hasobject:
                    continue
                self.off[info.filename[:-4]] = (fh.tell(), shape, fortran, dtype)

    def __getitem__(self, n):
        if n not in self.cache:
            if n in self.off:
                o, shape, fortran, dtype = self.off[n]
                self.cache[n] = np.memmap(self.path, dtype=dtype, mode="r", offset=o, shape=shape,
                                          order="F" if fortran else "C")
            else:
                self.cache[n] = self._z[n]
        return self.cache[n]


def frames(pattern, tmax, only=None, light=False):
    """per frame: (t, dict of the frame's arrays and weights); segments in name order, later ones win for a time;
    only: the segment files to read (the others skipped)"""
    out = {}
    for f in sorted(glob.glob(pattern)):
        if only is not None and f not in only:
            continue
        z = _NpzMap(f)
        ts = np.atleast_1d(z["frame_times"])
        tx, ty = z["top_x"], z["top_y"]
        bx, by = z["base_x"], z["base_y"]
        wt = weights(tx, ty)
        wb = None if light else weights(bx, by)  # light: only what the profiles need (the top weights)
        from scipy.spatial import Delaunay
        tri = None if light else Delaunay(np.c_[tx, ty])   # once per segment: the point values interpolate on it
        mb = match(tx, ty, bx, by)             # base value of each top node
        for k, t in enumerate(ts):
            if t > tmax + 1e-6:
                continue
            g = lambda n: z[n][k] if n in z.files and z[n].ndim == 2 else None   # memory-mapped: read when used
            d = dict(tx=tx, ty=ty, bx=bx, by=by, wt=wt, wb=wb, mb=mb, tri=tri, zs=g("top_z"), zb=g("base_z"),
                     vx=g("top_vx"), vy=g("top_vy"), mask=g("base_mask"), ct=g("base_ct"), melt=g("base_melt"),
                     hw=g("base_hw"), T=g("base_T"))
            out[round(float(t), 3)] = d
    return [(t, out[t]) for t in sorted(out)]


def measures(d, points, ymid):
    from scipy.interpolate import LinearNDInterpolator
    r = {}
    if d["mb"] is not None:
        H = d["zs"] - d["zb"][d["mb"]]
    else:                                         # different node sets: the base interpolated to the surface nodes
        H = d["zs"] - LinearNDInterpolator(np.c_[d["bx"], d["by"]], d["zb"])(d["tx"], d["ty"])
    r["volume"] = np.nansum(d["wt"] * H) / 1e9
    sp = np.hypot(d["vx"], d["vy"])
    m = d["mask"]
    if m is not None:
        gr = m > 0.5
        r["grounded area"] = np.sum(d["wb"][gr]) / 1e6
        gl = np.abs(m) < 0.5
        if gl.any():
            r["GL x mean"], r["GL x min"], r["GL x max"] = (np.mean(d["bx"][gl]) / 1e3, np.min(d["bx"][gl]) / 1e3,
                                                            np.max(d["bx"][gl]) / 1e3)
        # surface speed over grounded ice: the surface nodes over grounded base nodes
        if d["mb"] is not None:
            gt = gr[d["mb"]]
            r["grounded volume"] = np.nansum(d["wt"][gt] * H[gt]) / 1e9   # the ice over grounded base nodes
            r["mean speed grounded"] = np.sum(d["wt"][gt] * sp[gt]) / np.sum(d["wt"][gt])
            r["max speed grounded"] = np.max(sp[gt])
        if d["ct"] is not None:
            r["temperate share"] = np.sum(d["wb"][gr & (d["ct"] > 0)]) / np.sum(d["wb"][gr])
        if d["melt"] is not None:
            r["melt"] = np.sum(d["wb"][gr] * d["melt"][gr]) / 1e9
        if d["hw"] is not None and d["ct"] is not None:
            s = gr & (d["ct"] > 0)
            if s.any():
                r["sheet"] = np.sum(d["wb"][s] * d["hw"][s]) / np.sum(d["wb"][s])
        if d["T"] is not None:
            r["basal T"] = np.sum(d["wb"][gr] * d["T"][gr]) / np.sum(d["wb"][gr])
    r.update(point_measures(d, points, ymid))
    return r


def point_measures(d, points, ymid):
    """surface speed and elevation at (p km, ymid) for each p: on the segment's triangulation"""
    from scipy.interpolate import LinearNDInterpolator
    r = {}
    sp = np.hypot(d["vx"], d["vy"])
    f = LinearNDInterpolator(d["tri"], sp)        # the segment's triangulation (not one per frame and field)
    fz = LinearNDInterpolator(d["tri"], d["zs"])
    for p in points:
        r[f"speed {p:g} km"] = float(f(p * 1e3, ymid))
        r[f"zs {p:g} km"] = float(fz(p * 1e3, ymid))
    return r


def profile(d, dx=2e3):
    x = d["tx"]
    b0 = int(np.floor(x.min() / dx))              # x can start a little below 0 (the jagged ends)
    b = np.floor(x / dx).astype(int) - b0
    sp = np.hypot(d["vx"], d["vy"])
    zb = d["zb"][d["mb"]] if d["mb"] is not None else None
    out = {}
    for name, v in (("zs", d["zs"]), ("zb", zb), ("speed", sp)):
        if v is None:
            continue
        num = np.bincount(b, d["wt"] * v)
        den = np.bincount(b, d["wt"])
        ok = den > 0
        out[name] = ((np.nonzero(ok)[0] + b0 + 0.5) * dx / 1e3, num[ok] / den[ok])
    return out


def main(argv):
    o, pos = opts_of(argv)
    if "a" not in o or "b" not in o or len(pos) != 1:
        raise SystemExit(__doc__)
    out = pos[0]
    tmax = float(o.get("tmax", 14000))
    tmin = float(o.get("tmin", -1e18))           # --tmin T: plot from T on (the measures are cached all the same)
    points = [float(v) for v in o.get("points", "300,400,500,540").split(",")]
    # the measures of each segment file are cached (OUT.cache.json, by the file's path and modification time, the points
    # and y): a later call reads only the segments that are new or changed (job_frames rewrites only those)
    # one cache per directory, shared by every plot written there (it was one per output file: a new output name
    # measured everything again); the older per-output caches in it are merged in
    od = os.path.dirname(os.path.abspath(out))
    cpath = os.path.join(od, "run_compare.cache.json")
    try:
        cache = json.load(open(cpath))
    except (OSError, ValueError):
        cache = {}
    for oc in glob.glob(os.path.join(od, "*.cache.json")):
        if os.path.abspath(oc) == cpath or not oc.endswith(".png.cache.json"):
            continue
        try:
            for k_, ent in json.load(open(oc)).items():
                c_ = cache.setdefault(k_, {})
                for t_, m_ in ent.items():
                    c_.setdefault(t_, {}).update(m_)
        except (OSError, ValueError):
            pass
    yall = []
    for key in ("a", "b"):
        f0 = sorted(glob.glob(o[key][1]))
        if f0:
            yall.append(np.load(f0[0], allow_pickle=True)["top_y"])
    yall = np.concatenate(yall)
    ymid = float(o["y"]) * 1e3 if "y" in o else 0.5 * (yall.min() + yall.max())
    pkey = ",".join(f"{p:g}" for p in points) + f"|{ymid:.1f}"
    # the cache: per segment file (path, modification time, y of the points) one dict per frame time holding every
    # measure computed so far, the point values of every point ever asked for among them; new points are added to
    # it (only they are computed), the whole-domain measures kept. Entries of the older layout (keyed by the point
    # list too) are taken over.
    def ckey(f):                                  # by the file's content (size, modification time), not its name:
        # job_frames renumbers segments and links unchanged packs in under new names (same size and mtime)
        return f"{os.path.getsize(f)}|{os.path.getmtime(f)}|y{ymid:.1f}"

    for k_ in [k_ for k_ in cache if k_.count("|") == 2 and k_.split("|")[0].startswith("/")]:   # path|mtime|y
        pth, mt, yk = k_.split("|")
        if os.path.exists(pth) and repr(os.path.getmtime(pth)) == mt or (os.path.exists(pth) and f"{os.path.getmtime(pth)}" == mt):
            cache.setdefault(f"{os.path.getsize(pth)}|{mt}|{yk}", {}).update(cache[k_])
    for k_ in [k_ for k_ in cache if not k_.split("|")[-1].startswith("y") and "|" in k_]:
        parts = k_.split("|")                     # old: path|mtime|points|ymid
        if len(parts) == 4 and abs(float(parts[3]) - ymid) < 0.05:
            if not os.path.exists(parts[0]):
                continue
            nk = f"{os.path.getsize(parts[0])}|{parts[1]}|y{ymid:.1f}"
            ent = cache.setdefault(nk, {})
            for t, m in cache[k_].items():
                ent.setdefault(t, {}).update(m)
    series, runs = [], []
    for key in ("a", "b"):
        lab, pat = o[key]
        files = sorted(glob.glob(pat))
        need = {}
        for f in files:
            ent = cache.get(ckey(f))
            if not ent:
                need[f] = None                    # everything
            else:
                miss = [p for p in points if any(f"zs {p:g} km" not in m for m in ent.values())]
                if miss:
                    need[f] = miss                # only these points
        if need:
            full = sum(1 for v in need.values() if v is None)
            print(f"{lab}: measuring {full} of {len(files)} segments (new or changed: new outputs), "
                  f"{len(need) - full} only at x positions not measured before; the rest from the cache")
            for f, miss in need.items():
                fr = frames(f, 1e18, light=False)
                if miss is None:
                    cache[ckey(f)] = {repr(float(t)): {k_: float(v_) for k_, v_ in measures(d, points, ymid).items()}
                                      for t, d in fr}
                else:
                    ent = cache[ckey(f)]
                    for t, d in fr:
                        ent.setdefault(repr(float(t)), {}).update(
                            {k_: float(v_) for k_, v_ in point_measures(d, miss, ymid).items()})
            json.dump(cache, open(cpath, "w"))
        per_t = {}
        for f in files:                           # later segments win for a time, as frames()
            for t, m in cache[ckey(f)].items():
                if float(t) <= tmax + 1e-6:
                    per_t[float(t)] = m
        ms = sorted(per_t.items())
        if not ms:
            raise SystemExit(f"{lab}: no frames in {pat} up to {tmax:g} yr")
        series.append((lab, ms))
        runs.append((lab, pat))
        print(f"{lab}: {len(ms)} frames, t {ms[0][0]:g} .. {ms[-1][0]:g} yr")
    keys = ["volume", "grounded area", "GL x mean", "temperate share", "mean speed grounded", "max speed grounded",
            "melt", "sheet", "basal T"] + [f"speed {p:g} km" for p in points]
    if "measures" in o:                           # --measures "grounded volume,zs,speed": only these (zs, speed: every point)
        want = [w.strip() for w in o["measures"].split(",")]
        keys = []
        for w in want:
            keys += [f"{w} {p:g} km" for p in points] if w in ("zs", "speed") else [w]
    else:
        keys = ["grounded volume"] + keys + [f"zs {p:g} km" for p in points]
    keys = [k for k in keys if any(k in m for _, ms in series for _, m in ms)]
    units = {"volume": "km$^3$", "grounded area": "km$^2$", "GL x mean": "km (mean; band: min-max)",
             "temperate share": "of the grounded bed", "mean speed grounded": "m/yr", "max speed grounded": "m/yr",
             "melt": "km$^3$/yr", "sheet": "m", "basal T": "K (as written)", "grounded volume": "km$^3$"}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # rows: the whole-domain measures first (one row), then one row per point quantity (surface elevation, speed:
    # one column per point, in the order of --measures)
    glob_k = [k for k in keys if not k.startswith(("zs ", "speed "))]
    rows_k = [glob_k] if glob_k else []
    for pre in [w for w in (o.get("measures", "grounded volume,zs,speed").split(",")) if w.strip() in ("zs", "speed")] or ["zs", "speed"]:
        r_ = [k for k in keys if k.startswith(pre.strip() + " ")]
        if r_:
            rows_k.append(r_)
    nc = max(len(r_) for r_ in rows_k)
    nr = len(rows_k)
    fig, axs = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.4 * nr), squeeze=False)
    cells = []
    for i, r_ in enumerate(rows_k):
        for j in range(nc):
            cells.append((axs[i, j], r_[j] if j < len(r_) else None))
    styles = [dict(color="#1f77b4", marker="o", ls="-"), dict(color="#d62728", marker="^", ls="--", mfc="none")]
    for ax, k in cells:
        if k is None:
            ax.axis("off")
            continue
        for (lab, ms), st in zip(series, styles):
            t = np.array([tt for tt, m in ms if k in m and tt >= tmin - 1e-6]) / 1e3     # --tmin: a zoom (y fits it)
            v = np.array([m[k] for tt, m in ms if k in m and tt >= tmin - 1e-6])
            if not len(t):
                continue
            ax.plot(t, v, ms=4, label=lab, **st)
            if k == "GL x mean":
                lo = np.array([m["GL x min"] for tt, m in ms if k in m and tt >= tmin - 1e-6])
                hi = np.array([m["GL x max"] for tt, m in ms if k in m and tt >= tmin - 1e-6])
                ax.fill_between(t, lo, hi, color=st["color"], alpha=0.12)
        title = (f"surface speed at x = {k[6:]} (y = {ymid / 1e3:.1f} km)" if k.startswith("speed ") else
                 f"surface elevation at x = {k[3:]} (y = {ymid / 1e3:.1f} km)" if k.startswith("zs ") else k)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(units.get(k, "m" if k.startswith("zs ") else "m/yr"), fontsize=8)
        ax.set_xlabel("model time (kyr)", fontsize=8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"{series[0][0]} vs {series[1][0]}" + (f", from {tmin:g} yr" if tmin > -1e17 else "")
                 + (f", up to {tmax:g} yr" if tmax < 1e8 else ""), fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")
    # profiles
    if o.get("profiles") == "none":               # --profiles none: no profile figure
        return
    tp = [float(v) for v in o["profiles"].split(",")] if "profiles" in o else list(np.linspace(0, tmax, 4)[1:])
    fig, axs = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    shades = plt.cm.viridis(np.linspace(0, 0.85, len(tp)))
    for (lab, pat), st in zip(runs, styles):
        segs = []                                 # (segment file, its frame times): read only the frames needed
        for f in sorted(glob.glob(pat)):
            segs.append((f, np.atleast_1d(np.load(f, allow_pickle=True)["frame_times"])))
        alltimes = np.array(sorted({float(t) for _, ts in segs for t in ts if t <= tmax + 1e-6}))
        for c, want in zip(shades, tp):
            tk = alltimes[int(np.argmin(np.abs(alltimes - want)))]
            f = [g for g, ts in segs if np.any(np.isclose(ts, tk))][-1]
            fr = dict(frames(f, 1e18, light=True))
            pr = profile(fr[round(float(tk), 3)])
            times = np.array([tk])
            k = 0
            for ax, name in zip(axs, ("zs", "zb", "speed")):
                if name in pr:
                    ax.plot(*pr[name], color=c, ls=st["ls"], lw=1.4, label=f"{lab} {tk / 1e3:g} kyr")
    for ax, name, yl in zip(axs, ("zs", "zb", "speed"), ("surface (m)", "base (m)", "surface speed (m/yr)")):
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7, ncol=2)
    axs[-1].set_xlabel("x (km); across-strip means in 2 km bins")
    fig.suptitle(f"along-flow profiles: {runs[0][0]} (solid) vs {runs[1][0]} (dashed)")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    pout = out.rsplit(".", 1)[0] + "_profiles." + out.rsplit(".", 1)[1]
    fig.savefig(pout, dpi=120)
    print(f"wrote {pout}")


if __name__ == "__main__":
    main(sys.argv[1:])
