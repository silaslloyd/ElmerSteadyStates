#!/usr/bin/env python3
"""The ice thickness at the grounding line against the flotation thickness, along the grounding line of one frame of a
3D strip run (packed frames, plots/job_frames.py), default the latest.

    python3 plots/gl_flotation.py PARAMS_LUA FRAMES_seg*.npz [--frame N] [--dy KM] [--html OUT.html]

The grounding line per y row (--dy km wide, default 0.25): the most downstream grounded base node (GroundedMask
>= -0.5, as the model's grounded test) and the first floating one just seaward of it in the same row. At each:
  H   = Zs - Zb  (the base node's Zb, Zs of the nearest surface node in x, y)
  H_f = (rho_w / rho_i) max(-bed, 0)   (sea level 0; rhoi, rhow from the run's parameters.lua)
  H / H_f, and the height above flotation H - H_f (m).
Printed: their mean, min and max over the rows; --html: the lines against y.
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ess.case import eval_lua_parameters  # noqa: E402


def main():
    a = sys.argv[1:]

    def opt(name, conv=float, default=None):
        if name in a:
            i = a.index(name)
            v = conv(a[i + 1])
            del a[i:i + 2]
            return v
        return default
    frame = opt("--frame", int)
    dy = opt("--dy", default=0.25)
    html = opt("--html", str)
    if len(a) < 2:
        raise SystemExit(__doc__)
    P = eval_lua_parameters(a[0])
    r = float(P["rhoi"]) / float(P["rhow"])
    files = sorted(f for p in a[1:] for f in glob.glob(p))
    if not files:
        raise SystemExit("no frames")
    d = np.load(files[-1], allow_pickle=True)          # the latest segment
    t = d["frame_times"]
    n = len(t) - 1 if frame is None else frame
    bx, by = d["base_x"] / 1e3, d["base_y"] / 1e3
    tx, ty = d["top_x"] / 1e3, d["top_y"] / 1e3
    zb, zs, m = d["base_z"][n], d["top_z"][n], d["base_mask"][n]
    bed = d["base_bed"] if d["base_bed"].ndim == 1 else d["base_bed"][n]
    from scipy.spatial import cKDTree
    H = zs[cKDTree(np.c_[tx, ty]).query(np.c_[bx, by])[1]] - zb
    Hf = np.maximum(-bed, 0.0) / r
    gr = m >= -0.5
    ye = np.arange(by.min(), by.max() + dy, dy)
    iy = np.clip(np.searchsorted(ye, by) - 1, 0, len(ye) - 2)
    rows = []
    for k in range(len(ye) - 1):
        s = iy == k
        g = np.flatnonzero(s & gr)
        if not len(g):
            continue
        i = g[np.argmax(bx[g])]                       # the most downstream grounded node of the row
        f = np.flatnonzero(s & ~gr & (bx > bx[i]))
        j = f[np.argmin(bx[f])] if len(f) else -1     # the first floating node seaward of it
        rows.append((0.5 * (ye[k] + ye[k + 1]), bx[i], H[i], Hf[i], bed[i],
                     bx[j] if j >= 0 else np.nan, H[j] if j >= 0 else np.nan, Hf[j] if j >= 0 else np.nan))
    R = np.array(rows)
    print(f"{os.path.basename(files[-1])} frame {n}: t = {t[n]:g} yr; rho_i/rho_w = {r:.5f} (rhoi {P['rhoi']:g}, "
          f"rhow {P['rhow']:g}); {len(R)} rows of {dy:g} km")
    for lab, c in (("last grounded node", 1), ("first floating node", 5)):
        Hn, Hfn = R[:, c + 1], R[:, c + 2]
        ok = np.isfinite(Hn) & (Hfn > 0)
        q, e = Hn[ok] / Hfn[ok], Hn[ok] - Hfn[ok]
        print(f"  {lab}: x {np.nanmean(R[ok, c]):.2f} km (min {np.nanmin(R[ok, c]):.2f}, max {np.nanmax(R[ok, c]):.2f}); "
              f"H {np.mean(Hn[ok]):.1f} m, H_f {np.mean(Hfn[ok]):.1f} m; H/H_f mean {np.mean(q):.4f} "
              f"(min {q.min():.4f}, max {q.max():.4f}); H - H_f mean {np.mean(e):+.1f} m (min {e.min():+.1f}, max {e.max():+.1f})")
    if html:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                            subplot_titles=("H / H_f", "H - H_f (m)", "grounding-line x (km)"))
        for lab, c, col in (("last grounded node", 1, "#d62728"), ("first floating node", 5, "#1f77b4")):
            fig.add_trace(go.Scatter(x=R[:, 0], y=R[:, c + 1] / R[:, c + 2], name=lab, line=dict(color=col)), row=1, col=1)
            fig.add_trace(go.Scatter(x=R[:, 0], y=R[:, c + 1] - R[:, c + 2], name=lab, line=dict(color=col),
                                     showlegend=False), row=2, col=1)
            fig.add_trace(go.Scatter(x=R[:, 0], y=R[:, c], name=lab, line=dict(color=col), showlegend=False), row=3, col=1)
        fig.add_hline(y=1, line=dict(color="black", dash="dot"), row=1, col=1)
        fig.add_hline(y=0, line=dict(color="black", dash="dot"), row=2, col=1)
        fig.update_xaxes(title_text="y (km)", row=3, col=1)
        fig.update_layout(height=850, template="simple_white",
                          title=f"{os.path.basename(files[-1])}: t = {t[n]:g} yr, ice thickness at the grounding line "
                                f"against flotation (rho_i/rho_w {r:.4f})")
        fig.write_html(html, include_plotlyjs="cdn")
        print(f"wrote {html}")


if __name__ == "__main__":
    main()
