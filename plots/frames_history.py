#!/usr/bin/env python3
"""How a 3D strip run evolves, one line per output frame, from the packed frames of plots/job_frames.py (or
plots/vtu_frames.py): the grounding line, the ice volume, the drift of the laterally averaged state from the first
frame, and the size of the variation ACROSS the strip (the lateral perturbation: mesh-level noise, or a growing mode).

    python3 plots/frames_history.py OUTBASE_seg*.npz [--dx KM] [--dy KM] [--edge KM] [--sub0 KM] [--sub1 KM] [--fit-from YR]
        [--html OUT.html]   (the temperate fraction and the grounded volume against time; the table as always)
        [--rms-html OUT.html]   (the rms change between successive outputs: Zs, basal speed (relative), basal T)
        [--json OUT.json] [--tmax T] [--with OTHER.json LABEL]   (--json: those measures for another page's --with,
        which draws them in grey, the volume scaled by the ratio of the analysed widths; --tmax: frames up to T only)

Everything is binned on a regular x-y grid (--dx, --dy: 1 km and 1 km) inside the strip, staying --edge km (3) away
from the jagged periodic sides, and the bins' means used:
  GL        the grounding line: per y row of bins the largest x of a grounded base node (mask >= 0); mean, min, max
  volume    (Zs - Zb) on a regular 250 m grid, nearest nodes (km^3; the floating shelf included), and its change
            from the first frame; grounded volume (--html): only the cells whose nearest base node is grounded
  drift     the laterally averaged surface: max |<Zs>(x) - <Zs>_first(x)| (m) and where
  temperate the temperate share (%) of the grounded bed by area (a 250 m grid, nearest node), and the upstream end of the temperate bed (km, the
            cold/temperate transition: per y row the smallest x of a temperate grounded node, the mean over the rows)
  sub       the subtemperate region (--sub0 .. --sub1 km, default 300 .. 400): the variation across the strip of the
            basal temperature (K) and the basal speed (%), as for "lateral" below, and the warmest basal temperature
            there (C; melting is near 0 C, a little below under thick ice)
  lateral   the variation across the strip: per x column of bins the rms of (bin mean - column mean), then the rms
            over the grounded columns; for Zs (m) and for the basal speed (relative, %). Mesh noise sits flat; a
            growing mode grows exponentially (a straight line on a log scale): the growth time from the last frames.
"""
import glob
import os
import sys

import warnings

import numpy as np

warnings.filterwarnings("ignore", message="Mean of empty slice")   # bins without nodes on the coarse mesh


def binned(x, y, v, xe, ye):
    """the mean of v in each (x, y) bin (nan where empty)"""
    ix = np.clip(np.searchsorted(xe, x) - 1, 0, len(xe) - 2)
    iy = np.clip(np.searchsorted(ye, y) - 1, 0, len(ye) - 2)
    ok = (x >= xe[0]) & (x <= xe[-1]) & (y >= ye[0]) & (y <= ye[-1])
    k = ix[ok] * (len(ye) - 1) + iy[ok]
    n = np.bincount(k, minlength=(len(xe) - 1) * (len(ye) - 1)).astype(float)
    s = np.bincount(k, weights=v[ok], minlength=len(n))
    with np.errstate(invalid="ignore"):
        return (s / n).reshape(len(xe) - 1, len(ye) - 1)


def lateral_rms(B, cols):
    """rms over the columns `cols` of the rms across y of (bin - column mean)"""
    d = B[cols] - np.nanmean(B[cols], axis=1, keepdims=True)
    return float(np.sqrt(np.nanmean(np.nanmean(d ** 2, axis=1))))


def main():
    a = sys.argv[1:]
    html = None
    if "--html" in a:                                       # --html OUT: the global measures against time (plotly)
        i = a.index("--html")
        html = a[i + 1]
        del a[i:i + 2]
    jout = None                                             # --json OUT: those measures as JSON (for --with)
    if "--json" in a:
        i = a.index("--json")
        jout = a[i + 1]
        del a[i:i + 2]
    withs = []                                              # --with JSON LABEL (repeatable): another run's measures
    while "--with" in a:                                    # drawn on the same page (its volume scaled to this strip's
        i = a.index("--with")                               # analysed width)
        withs.append((a[i + 1], a[i + 2]))
        del a[i:i + 3]
    rms_html = None                                         # --rms-html OUT: the rms change between successive outputs
    if "--rms-html" in a:                                   # (surface, basal speed, basal temperature on the bins)
        i = a.index("--rms-html")
        rms_html = a[i + 1]
        del a[i:i + 2]
    store = {}
    tmax_keep = None                                        # --tmax T: only frames up to model time T
    if "--tmax" in a:
        i = a.index("--tmax")
        tmax_keep = float(a[i + 1])
        del a[i:i + 2]
    opt = {"--dx": 1.0, "--dy": 1.0, "--edge": 3.0, "--sub0": 300.0, "--sub1": 400.0, "--fit-from": 0.0}
    for k in list(opt):
        if k in a:
            i = a.index(k)
            opt[k] = float(a[i + 1])
            del a[i:i + 2]
    files = sorted(f for p in a for f in glob.glob(p)) if a else []
    if not files:
        raise SystemExit(__doc__)
    rows = []
    first_avg = first_vol = None
    for f in files:
        d = np.load(f, allow_pickle=True)
        t = d["frame_times"]
        tx, ty = d["top_x"] / 1e3, d["top_y"] / 1e3
        bx, by = d["base_x"] / 1e3, d["base_y"] / 1e3
        if first_avg is None:     # one grid for all files (segments on other meshes: the same bins, comparable)
            y0, y1 = max(ty.min(), by.min()) + opt["--edge"], min(ty.max(), by.max()) - opt["--edge"]
            xe = np.arange(np.floor(min(tx.min(), bx.min())), np.ceil(max(tx.max(), bx.max())) + opt["--dx"],
                           opt["--dx"])
            ye = np.arange(y0, y1 + 1e-9, opt["--dy"])
            xc = 0.5 * (xe[1:] + xe[:-1])
        area = opt["--dx"] * opt["--dy"]                     # km^2
        tree = grid = None
        for n in range(len(t)):
            zs = binned(tx, ty, d["top_z"][n], xe, ye)
            zb = binned(bx, by, d["base_z"][n], xe, ye)
            m = d["base_mask"][n] if "base_mask" in d else None
            ub = None
            if "base_vx" in d:
                ub = binned(bx, by, np.hypot(d["base_vx"][n], d["base_vy"][n]), xe, ye)
            # volume on a regular 250 m grid, each cell from its nearest surface and base node (bins of nodes would
            # leave out the cells of the coarse mesh)
            if grid is None:
                from scipy.spatial import cKDTree
                gx, gy = np.meshgrid(np.arange(xe[0], xe[-1], 0.25) + 0.125, np.arange(ye[0], ye[-1], 0.25) + 0.125)
                G = np.c_[gx.ravel(), gy.ravel()]
                grid = (cKDTree(np.c_[tx, ty]).query(G)[1], cKDTree(np.c_[bx, by]).query(G)[1])
            H_ = d["top_z"][n][grid[0]] - d["base_z"][n][grid[1]]
            vol = float(np.sum(H_) * 0.0625 / 1e3)   # km^3
            # grounded volume: the cells whose nearest base node is grounded (GroundedMask >= -0.5, as the GL above)
            vgr = float(np.sum(H_[m[grid[1]] >= -0.5]) * 0.0625 / 1e3) if m is not None else np.nan
            # water sheet volume (km^3): the sheet thickness of each cell's nearest base node, grounded cells only
            vw = np.nan
            if "base_hw" in d:
                hwc = d["base_hw"][n][grid[1]]
                gw = np.isfinite(hwc) & ((m[grid[1]] >= -0.5) if m is not None else True)
                vw = float(np.sum(hwc[gw]) * 0.0625 / 1e3)
            avg = np.nanmean(zs, axis=1)
            # grounding line per y row: the largest x of a grounded base node in that row
            gl = []
            if m is not None:
                iy = np.clip(np.searchsorted(ye, by) - 1, 0, len(ye) - 2)
                inside = (by >= ye[0]) & (by <= ye[-1]) & (m >= -0.5)
                for r in range(len(ye) - 1):
                    s = inside & (iy == r)
                    if s.any():
                        gl.append(bx[s].max())
            gl = np.array(gl) if gl else np.array([np.nan])
            g = np.nanmean(gl)
            cols = np.where(xc < g)[0]                       # grounded columns
            # across the strip: each node minus the laterally averaged profile at its own x (so the slope along x
            # inside a bin does not count), binned, then the rms across y per grounded column
            ok = np.isfinite(avg)
            rz = d["top_z"][n] - np.interp(tx, xc[ok], avg[ok])
            lz = lateral_rms(binned(tx, ty, rz, xe, ye), cols)
            lu = np.nan
            if "base_vx" in d:
                sp = np.hypot(d["base_vx"][n], d["base_vy"][n])
                ua = np.nanmean(ub, axis=1)
                ok = np.isfinite(ua) & (ua > 1e-3)
                ru = sp / np.interp(bx, xc[ok], ua[ok]) - 1.0
                lu = 100 * lateral_rms(binned(bx, by, ru, xe, ye), cols)
            # the cold/temperate transition: the temperate share of the grounded bed (by node count inside the strip),
            # and per y row the upstream end of the temperate bed (the smallest x of a grounded temperate node)
            tf = ct_x = np.nan
            if "base_ct" in d and m is not None:
                c = d["base_ct"][n]
                inside = (by >= ye[0]) & (by <= ye[-1]) & (m >= -0.5)
                tmp = inside & (c > 0)
                # by AREA: each cell of a regular 250 m grid takes its nearest base node (bins of nodes would miss
                # the coarse mesh, 2-5 km elements, and over-weight the 100 m bands)
                gx, gy = np.meshgrid(np.arange(xe[0], xe[-1], 0.25) + 0.125, np.arange(ye[0], ye[-1], 0.25) + 0.125)
                if tree is None:
                    from scipy.spatial import cKDTree
                    tree = cKDTree(np.c_[bx, by])
                near = tree.query(np.c_[gx.ravel(), gy.ravel()])[1]
                gr = m[near] >= -0.5
                tf = 100 * np.sum(c[near][gr] > 0) / max(gr.sum(), 1)
                iy = np.clip(np.searchsorted(ye, by) - 1, 0, len(ye) - 2)
                up = [bx[tmp & (iy == r)].min() for r in range(len(ye) - 1) if (tmp & (iy == r)).any()]
                ct_x = float(np.mean(up)) if up else np.nan
            # the subtemperate region (--sub0 .. --sub1 km, default 300 .. 400): across the strip, the basal
            # temperature (K) and the basal speed (%), each node minus the lateral mean at its x as above; and the
            # warmest basal temperature there (C)
            sT = su = sTmax = np.nan
            sub = np.where((xc >= opt["--sub0"]) & (xc <= opt["--sub1"]))[0]
            if "base_T" in d and len(sub):
                Tb = d["base_T"][n]
                Ta = binned(bx, by, Tb, xe, ye)
                ta = np.nanmean(Ta, axis=1)
                ok = np.isfinite(ta)
                sT = lateral_rms(binned(bx, by, Tb - np.interp(bx, xc[ok], ta[ok]), xe, ye), sub)
                inr = (bx >= opt["--sub0"]) & (bx <= opt["--sub1"])
                sTmax = float(Tb[inr].max()) - 273.15 if inr.any() else np.nan
                if "base_vx" in d:
                    su = 100 * lateral_rms(binned(bx, by, ru, xe, ye), sub)
            if first_avg is None:
                first_avg, first_vol = avg, vol
            dr = np.abs(avg - first_avg)
            k = int(np.nanargmax(dr)) if np.isfinite(dr).any() else 0
            if rms_html:                                  # the binned fields of this frame, for the rms changes
                store[round(float(t[n]), 3)] = (zs, ub, binned(bx, by, d["base_T"][n], xe, ye) if "base_T" in d else None)
            rows.append((t[n], g, np.nanmin(gl), np.nanmax(gl), vol, vol - first_vol, dr[k], xc[k], lz, lu, tf, ct_x, sT, su, sTmax,
                         vgr, vw))
    print(f"strip y {ye[0]:.1f}..{ye[-1]:.1f} km (edges {opt['--edge']:g} km left out), bins {opt['--dx']:g} x {opt['--dy']:g} km")
    print(f"{'t (yr)':>8} {'GL mean':>8} {'min':>7} {'max':>7} {'volume km3':>11} {'dV':>9} "
          f"{'drift <Zs> m':>12} {'at x':>6} {'lateral Zs m':>12} {'lateral u_b %':>13} {'temperate %':>11} {'C/T at x':>8}"
          f" | sub {opt['--sub0']:g}-{opt['--sub1']:g} km: {'lat T_b K':>9} {'lat u_b %':>9} {'max T_b C':>9}")
    seen = set()
    for r in sorted(rows):
        if round(r[0], 3) in seen:                           # a frame in two segments (a mesh's first step)
            continue
        seen.add(round(r[0], 3))
        print(f"{r[0]:8.0f} {r[1]:8.2f} {r[2]:7.2f} {r[3]:7.2f} {r[4]:11.1f} {r[5]:+9.2f} {r[6]:12.2f} {r[7]:6.0f} "
              f"{r[8]:12.4f} {r[9]:13.3f} {r[10]:11.1f} {r[11]:8.1f}"
              f" | {'':>18} {r[12]:9.4f} {r[13]:9.3f} {r[14]:9.3f}")
    if tmax_keep is not None:
        rows = [r for r in rows if r[0] <= tmax_keep + 1e-6]
    R = sorted(rows)
    if rms_html and len(store) > 1:
        import plotly.graph_objects as go
        ts = sorted(store)
        if tmax_keep is not None:
            ts = [t_ for t_ in ts if t_ <= tmax_keep + 1e-6]
        # only the regular outputs: a frame closer than half the typical spacing to the one kept before it (a mesh's
        # first-step frame just after an output, or another job's output at a restart) is left out, so that successive
        # pairs are equally spaced and the per-output values comparable (they zigzagged otherwise)
        gaps = np.diff(ts)
        typ = float(np.median(gaps)) if len(gaps) else 0.0
        kept_t = [ts[0]] if ts else []
        for t_ in ts[1:]:
            if t_ - kept_t[-1] >= 0.5 * typ:
                kept_t.append(t_)
        print(f"rms page: {len(kept_t)} of {len(ts)} frames (typical spacing {typ:g} yr; closer ones left out)")
        ts = kept_t
        tt, dz, du, dT, dtl = [], [], [], [], []
        for t0_, t1_ in zip(ts[:-1], ts[1:]):
            (z0, u0, T0), (z1, u1, T1) = store[t0_], store[t1_]
            ok = np.isfinite(z0) & np.isfinite(z1)
            tt.append(t1_)
            dtl.append(t1_ - t0_)
            dz.append(float(np.sqrt(np.mean((z1[ok] - z0[ok]) ** 2))) if ok.any() else np.nan)
            if u0 is not None and u1 is not None:      # relative: the rms change over the rms speed
                ok = np.isfinite(u0) & np.isfinite(u1)
                du.append(float(np.sqrt(np.mean((u1[ok] - u0[ok]) ** 2)) / np.sqrt(np.mean(u0[ok] ** 2))) if ok.any() else np.nan)
            if T0 is not None and T1 is not None:
                ok = np.isfinite(T0) & np.isfinite(T1)
                dT.append(float(np.sqrt(np.mean((T1[ok] - T0[ok]) ** 2))) if ok.any() else np.nan)
        dtl = np.array(dtl)
        series = [("surface Zs (m)", np.array(dz))]
        if du:
            series.append(("basal speed (relative)", np.array(du)))
        if dT:
            series.append(("basal temperature (K)", np.array(dT)))
        fig = go.Figure()
        for nm, v in series:
            fig.add_trace(go.Scatter(x=tt, y=v, mode="lines+markers", name=nm, marker=dict(size=4)))
        per_out = [list(v) for _, v in series]
        per_yr = [list(v / dtl) for _, v in series]
        fig.update_layout(title=f"{os.path.basename(files[0]).split('_seg')[0]}: rms change between successive outputs "
                                f"({opt['--dx']:g} x {opt['--dy']:g} km bins, every output against the one before)",
                          xaxis_title="model time (yr)", yaxis_title="rms change per output", yaxis_type="log",
                          template="plotly_white", height=600, legend=dict(orientation="h", y=-0.2),
                          updatemenus=[dict(type="buttons", direction="right", x=0.0, y=1.12, xanchor="left", showactive=True,
                                            active=0, buttons=[
                              dict(label="per output", method="update", args=[{"y": per_out}, {"yaxis.title.text": "rms change per output"}]),
                              dict(label="per year", method="update", args=[{"y": per_yr}, {"yaxis.title.text": "rms change per model year"}])]),
                              dict(type="buttons", direction="right", x=0.35, y=1.12, xanchor="left", showactive=True, active=0, buttons=[
                              dict(label="log y", method="relayout", args=[{"yaxis.type": "log"}]),
                              dict(label="linear y", method="relayout", args=[{"yaxis.type": "linear"}])])])
        fig.write_html(rms_html, include_plotlyjs="cdn")
        print(f"wrote {rms_html}")
    width = float(ye[-1] - ye[0])                           # the analysed width (km): the strip less the edges
    if jout:
        import json
        U = []
        for r in R:
            if not U or abs(r[0] - U[-1][0]) > 1e-3:
                U.append(r)
        json.dump(dict(width_km=width, t=[r[0] for r in U], temperate=[r[10] for r in U],
                       grounded_volume=[r[15] for r in U]), open(jout, "w"))
        print(f"wrote {jout}")
    if html:
        U = []
        for r in R:
            if not U or abs(r[0] - U[-1][0]) > 1e-3:
                U.append(r)
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        tt = [r[0] for r in U]
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                            subplot_titles=("temperate fraction of the grounded bed (%, by area)",
                                            "grounded ice volume (km³)",
                                            "water sheet volume under grounded ice (km³ of water)"))
        fig.add_trace(go.Scatter(x=tt, y=[r[10] for r in U], mode="lines+markers", name="temperate %"), row=1, col=1)
        fig.add_trace(go.Scatter(x=tt, y=[r[15] for r in U], mode="lines+markers", name="grounded volume"), row=2, col=1)
        fig.add_trace(go.Scatter(x=tt, y=[r[16] for r in U], mode="lines+markers", name="water sheet volume"), row=3, col=1)
        import json
        for jf, lab in withs:                               # other runs: volume x (this width / its width)
            o = json.load(open(jf))
            k = width / o["width_km"]
            print(f"{lab}: {len(o['t'])} frames, t {min(o['t']):g}..{max(o['t']):g} yr, volume x {k:.4f} "
                  f"(analysed widths {width:g} / {o['width_km']:g} km)")
            fig.add_trace(go.Scatter(x=o["t"], y=o["temperate"], mode="lines+markers", name=lab,
                                     line=dict(color="#7f7f7f"), marker=dict(size=4)), row=1, col=1)
            fig.add_trace(go.Scatter(x=o["t"], y=[v * k for v in o["grounded_volume"]], mode="lines+markers",
                                     name=f"{lab} (volume x {k:.3f})", line=dict(color="#7f7f7f"), marker=dict(size=4)),
                          row=2, col=1)
        fig.update_xaxes(title_text="t (yr)", row=3, col=1)
        fig.update_layout(height=1050, template="simple_white", showlegend=bool(withs),
                          title=f"{os.path.basename(files[0]).split('_seg')[0]}: strip y {ye[0]:.0f}..{ye[-1]:.0f} km "
                                f"({opt['--edge']:g} km from the periodic sides left out)")
        # vertical scale toggle, both panels: linear / logarithmic
        fig.update_layout(updatemenus=[dict(type="buttons", direction="right", x=0.0, xanchor="left", y=1.08,
                                            yanchor="bottom", showactive=True, active=0, buttons=[
            dict(label="linear y", method="relayout", args=[{"yaxis.type": "linear", "yaxis2.type": "linear", "yaxis3.type": "linear"}]),
            dict(label="log y", method="relayout", args=[{"yaxis.type": "log", "yaxis2.type": "log", "yaxis3.type": "log"}])])],
            margin=dict(t=120))
        fig.write_html(html, include_plotlyjs="cdn")
        print(f"wrote {html}")
    # growth of the lateral variations: per interval (e-folding time of each step between outputs) and one
    # exponential fitted to all outputs from --fit-from yr on (least squares on the logarithm)
    cols = [(8, "lateral Zs"), (9, "lateral u_b"), (12, "sub lat T_b"), (13, "sub lat u_b")]
    uniq = []
    for r in R:
        if not uniq or abs(r[0] - uniq[-1][0]) > 1e-3:
            uniq.append(r)
    if len(uniq) >= 3:
        print("\ne-folding times (yr; + growing, - decaying) between successive outputs:")
        print(f"{'t (yr)':>16} " + " ".join(f"{nm:>12}" for _, nm in cols))
        for a_, b_ in zip(uniq[:-1], uniq[1:]):
            dt = b_[0] - a_[0]
            if dt < 50:
                continue
            ef = []
            for c, _ in cols:
                v0, v1 = a_[c], b_[c]
                if np.isfinite(v0) and np.isfinite(v1) and v0 > 0 and v1 > 0 and v1 != v0:
                    ef.append(f"{dt / np.log(v1 / v0):12.0f}")
                else:
                    ef.append(f"{'flat' if v1 == v0 else '-':>12}")
            print(f"{a_[0]:7.0f}-{b_[0]:<7.0f}  " + " ".join(ef))
        t0f = opt["--fit-from"]
        sel = [r for r in uniq if r[0] >= t0f]
        if len(sel) >= 3:
            tt = np.array([r[0] for r in sel])
            out = []
            for c, nm in cols:
                v = np.array([r[c] for r in sel])
                ok = np.isfinite(v) & (v > 0)
                if ok.sum() >= 3:
                    k, b0 = np.polyfit(tt[ok], np.log(v[ok]), 1)
                    res = np.log(v[ok]) - (k * tt[ok] + b0)
                    ef = f"{1 / k:+.0f} yr" if abs(k) > 1e-7 else "flat"
                    out.append(f"{nm}: e-folding {ef} (fit rms {np.sqrt(np.mean(res ** 2)):.3f} in ln)")
            print(f"one exponential fitted from {t0f:g} yr ({len(sel)} outputs): " + "; ".join(out))
    if len(R) >= 3:
        tt = np.array([r[0] for r in R[-4:]])
        lz = np.array([r[8] for r in R[-4:]])
        if np.all(lz > 0) and tt[-1] > tt[0]:
            rate = np.polyfit(tt, np.log(lz), 1)[0]
            print(f"lateral Zs over the last {len(tt)} frames: "
                  + (f"growing, e-folding {1 / rate:.0f} yr" if rate > 0 else f"decaying, e-folding {-1 / rate:.0f} yr"))


if __name__ == "__main__":
    main()
