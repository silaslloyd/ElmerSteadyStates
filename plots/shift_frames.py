#!/usr/bin/env python3
"""Frames files of a periodic strip shifted across the flow: y' = (y - Y0) mod W, so the domain's edge sits at
y = Y0 (e.g. the centreline of the cold ridge, the stream then whole in the middle). Every plot that reads frames
files (plot_state_3d.py, basal_line.py, point_history.py, speed_change_map.py, strain_native.py, frames_history.py)
then draws the shifted strip.

    python3 plots/shift_frames.py OUTBASE IN_seg001.npz [IN_seg002.npz ..] [--y0 KM | --y0 auto] [--width KM]
        [--sub X0 X1] [--margin KM]

Writes OUTBASE_seg001.npz, .. (one per input, in the order given). --y0 auto (default): the centreline of the cold
ridge in the LAST input's last frame: the y of the lowest basal temperature averaged over x in --sub (default 300
400 km) on grounded nodes, in 0.25 km bins; the same Y0 for every input (printed: pass it with --y0 to shift other
frames the same way). --width: the periodic width (default 65 km). The periodic pairs (a jagged side's node and its
image W away) land on one point: kept once. --margin (default 1 km): the nodes within that much of the new lower
edge copied to beyond the upper edge, so the strip has no gap at its new edges (no nodes lie exactly on them).
The partitions (frame_run, strain_native.py --parts) are not shifted: do not use --parts on shifted frames.
"""
import os
import sys

import numpy as np


def opt(args, name, n=1, conv=float, default=None):
    if name not in args:
        return args, default
    k = args.index(name)
    v = args[k + 1:k + 1 + n]
    if v and v[0] == "auto":
        return args[:k] + args[k + 2:], "auto"
    v = [conv(a) for a in v]
    return args[:k] + args[k + 1 + n:], (v[0] if n == 1 else v)


def cold_ridge_y0(F, sub, W):
    k = len(F["frame_times"]) - 1
    x, y = F["base_x"].astype(float), F["base_y"].astype(float)
    T = F["base_T"][k].astype(float)
    sel = (x >= sub[0] * 1e3) & (x <= sub[1] * 1e3) & np.isfinite(T)
    if "base_mask" in F:
        sel &= F["base_mask"][k] > 0.5
    if not sel.any():
        raise SystemExit(f"no grounded nodes in x {sub[0]:g} .. {sub[1]:g} km for --y0 auto")
    yw = np.mod(y[sel], W)
    nb = int(round(W / 250.0))
    b = np.minimum((yw / W * nb).astype(int), nb - 1)
    s = np.bincount(b, T[sel], nb)
    c = np.bincount(b, None, nb)
    prof = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    j = int(np.nanargmin(prof))
    print(f"cold ridge: lowest mean basal T {prof[j]:.4g} at y {(j + 0.5) * W / nb / 1e3:.2f} km "
          f"(x {sub[0]:g} .. {sub[1]:g} km, t {F['frame_times'][k]:g} yr; highest {np.nanmax(prof):.4g})")
    return (j + 0.5) * W / nb


def main():
    args = sys.argv[1:]
    args, y0 = opt(args, "--y0", default="auto")
    args, wk = opt(args, "--width", default=65.0)
    args, sub = opt(args, "--sub", n=2, default=[300.0, 400.0])
    args, mg = opt(args, "--margin", default=1.0)
    if len(args) < 2:
        raise SystemExit(__doc__)
    outbase, ins = args[0], args[1:]
    W = wk * 1e3
    files = [dict(np.load(p, allow_pickle=True)) for p in ins]
    Y0 = cold_ridge_y0(files[-1], sub, W) if y0 == "auto" else y0 * 1e3
    print(f"shift: y' = (y - {Y0 / 1e3:.3f} km) mod {W / 1e3:g} km (--y0 {Y0 / 1e3:.3f} to repeat it)")
    import glob
    written = []
    for n, (p, F) in enumerate(zip(ins, files), 1):
        out = dict(F)
        for side in ("base", "top"):
            x, y = F[f"{side}_x"].astype(float), F[f"{side}_y"].astype(float)
            ys = np.mod(y - Y0, W)
            key = np.c_[np.round(x, 0), np.round(ys, 0)]
            _, keep = np.unique(key, axis=0, return_index=True)      # the periodic pairs once
            extra = keep[ys[keep] < mg * 1e3]                         # the margin beyond the upper edge
            idx = np.r_[keep, extra]
            ynew = np.r_[ys[keep], ys[extra] + W]
            nn = len(x)
            for kname, v in F.items():
                if not kname.startswith(side + "_") or not isinstance(v, np.ndarray):
                    continue
                if v.ndim == 1 and len(v) == nn:
                    out[kname] = v[idx]
                elif v.ndim == 2 and v.shape[1] == nn:
                    out[kname] = v[:, idx]
            out[f"{side}_x"] = x[idx].astype(F[f"{side}_x"].dtype)
            out[f"{side}_y"] = ynew.astype(F[f"{side}_y"].dtype)
            # the velocity's y component is unchanged by a translation
            print(f"  {os.path.basename(p)} {side}: {nn} nodes -> {len(keep)} (pairs once) + {len(extra)} margin")
        out["shift_y0"] = np.array(Y0)
        out["shift_width"] = np.array(W)
        dst = f"{outbase}_seg{n:03d}.npz"
        tmp = dst + ".part.npz"
        np.savez(tmp, **out)
        os.replace(tmp, dst)
        written.append(dst)
        print(f"-> {dst} ({os.path.getsize(dst) / 1e6:.0f} MB)")
    for old in glob.glob(f"{outbase}_seg*.npz"):  # an earlier, longer set's files beyond these: not mixed in
        if old not in written and not old.endswith(".part.npz"):
            os.remove(old)
            print(f"   removed the old {old}")


if __name__ == "__main__":
    main()
