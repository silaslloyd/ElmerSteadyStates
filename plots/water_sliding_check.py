#!/usr/bin/env python3
"""What the water-dependent sliding (elmer/ContactPeriodic.F90, 'Water Sliding C') would do on a frame: on the melting,
grounded bed f = phi + (1 - phi) / (1 + r), r = beta u / (C N), beta = fcoeff there (TDepSliding at T >= 273.15).

    python3 plots/water_sliding_check.py FRAMES.npz FCOEFF [--floor 0.5] [--C 0.01,0.02,0.05,0.1,0.2,0.5]

FCOEFF: the run's fcoeff (MPa a/m, parameters.lua). Uses the newest frame of the file: the melting grounded nodes'
speed u (basal, m/yr) and N (the sheet's effective pressure, MPa). Prints the distribution of beta u / N (the C at
which r = 1 there) and, per C: the share of the melting bed with f < 0.9 and f < 0.75, the mean f in the fastest 1 % and
the speed-up 1/f there at a fixed stress.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_state_3d as P3  # noqa: E402


def main():
    a = sys.argv[1:]
    phi, Cs = 0.5, [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    if "--floor" in a:
        k = a.index("--floor"); phi = float(a[k + 1]); del a[k:k + 2]
    if "--C" in a:
        k = a.index("--C"); Cs = [float(v) for v in a[k + 1].split(",")]; del a[k:k + 2]
    path, fco = a[0], float(a[1])
    n = len(P3._frames(path)["frame_times"])
    top, b, t = P3.frame_surfaces(f"{path}#{n - 1}")
    T, u, N = b["T"], b["speed"], b.get("N")
    if N is None:
        sys.exit("this frame has no N (effective pressure)")
    gm = b.get("mask", np.ones(len(T)))
    m = (T >= 273.15 - 1e-3) & (gm > -0.5) & np.isfinite(N) & (N > 0)
    bu = fco * u[m]
    s = bu / N[m]
    print(f"t {t:.0f}: {int(m.sum())} melting grounded nodes; basal speed there: median {np.median(u[m]):.3g}, "
          f"99th pct {np.percentile(u[m], 99):.3g}, max {u[m].max():.3g} m/yr; N median {np.median(N[m]):.3g}, "
          f"1st pct {np.percentile(N[m], 1):.3g} MPa; beta u (tau_b) median {np.median(bu):.3g}, max {bu.max():.3g} MPa")
    print("beta u / N (the C at which r = 1): " + ", ".join(f"{q}th pct {np.percentile(s, q):.3g}"
                                                            for q in (50, 90, 99, 99.9)) + f", max {s.max():.3g}")
    fast = u[m] >= np.percentile(u[m], 99)
    print(f"floor phi = {phi:g}")
    for C in Cs:
        f = phi + (1 - phi) / (1 + s / C)
        print(f"  C {C:<6g}: f < 0.9 on {100 * np.mean(f < 0.9):5.1f} %, f < 0.75 on {100 * np.mean(f < 0.75):5.1f} % of "
              f"the melting bed; fastest 1 %: mean f {f[fast].mean():.3f} (speed-up {1 / f[fast].mean():.2f}x), "
              f"least f {f.min():.3f}")


if __name__ == "__main__":
    main()
