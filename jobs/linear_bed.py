#!/usr/bin/env python3
"""linear_bed.py: the linear bed of case/marine_ics/bed_dim.xy (slope -0.15715 m/km, b(0) = -95.85 m) shifted UP by SHIFT metres and extended
to --end-km, as an x(m) b(m) table. A shift moves the steady grounding line seaward (about 15 km per metre; 24 m: ~1000 km, see
diag/ssa_profile.py --gl-km: the thickness of the SSA solution at an imposed grounding line against the bed's flotation thickness).

    python3 jobs/linear_bed.py --shift 24 --end-km 1700 --out work/gl_ssa_gl1000/bed_shifted.xy
"""
import argparse
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shift", type=float, default=0.0, help="m, added to the bed (positive: shallower)")
    ap.add_argument("--end-km", type=float, default=1700.0)
    ap.add_argument("--bed", default=os.path.join(ROOT, "case", "marine_ics", "bed_dim.xy"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = np.loadtxt(a.bed)
    s, b0 = np.polyfit(t[:, 0], t[:, 1], 1)
    dev = np.abs(t[:, 1] - (s * t[:, 0] + b0)).max()
    if dev > 0.05:
        raise SystemExit(f"{a.bed} is not linear (max deviation {dev:.3f} m)")
    x = np.arange(0.0, a.end_km * 1e3 + 1.0, 100.0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savetxt(a.out, np.c_[x, b0 + a.shift + s * x], fmt="%.6f")
    print(f"{a.out}: b(x) = {b0 + a.shift:.3f} + ({s * 1e3:.5f}) x[km] m, 0..{a.end_km:g} km (shift {a.shift:+g} m)")


if __name__ == "__main__":
    main()
