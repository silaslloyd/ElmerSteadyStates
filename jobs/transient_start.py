#!/usr/bin/env python3
"""The start state of a full transient (ess run, [elmer] thermal = elmerstreams: the cold/temperate mask and the water sheet move every
time step) from a converged steady point: the state's own steady water sheet (its "Water Sheet Thickness" diagnostic, the hydrology check's,
defined on the temperate patch only) made a complete bed field and put among the frozen fields, where ess run reads the sheet it starts from:
the temperate grounded bed keeps the steady sheet, the cold bed gets 0, the floating bed the sheet's value under floating ice (hr = 0.1 m,
elmer/ess_hydro.lua); a temperate node the steady sheet left dry (no value) gets 0.

    python3 jobs/transient_start.py STATE.npz OUT.npz [--hr 0.1]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ess.masks import _on  # noqa: E402
from ess.statefile import find_name, load_state, save_state  # noqa: E402


def main():
    a = sys.argv[1:]
    hr = 0.1
    if "--hr" in a:
        i = a.index("--hr")
        hr = float(a[i + 1])
        del a[i:i + 2]
    if len(a) != 2:
        sys.exit(__doc__)
    s = load_state(a[0])
    g, ct = s.frozen[find_name(s.frozen, "ColdTempMask")]
    gm = _on(*s.frozen[find_name(s.frozen, "GroundedMask")], g, fill=-1.0)
    try:
        h = _on(*s.diag[find_name(s.diag, "Water Sheet Thickness")], g)
    except KeyError:
        sys.exit(f"{a[0]}: no Water Sheet Thickness in the state's diagnostics (the steady sheet comes from the hydrology check)")
    temp = np.asarray(ct) > 0
    grounded = gm > -0.5
    out = np.where(np.isfinite(h) & (h >= 0), h, 0.0)
    out[~temp & grounded] = 0.0                       # cold grounded bed
    out[~grounded] = hr                               # floating bed
    n_dry = int((temp & grounded & ~(np.isfinite(h) & (h >= 0))).sum())
    for k in [k for k in s.frozen if k.lower() == "water sheet thickness"]:
        del s.frozen[k]
    s.frozen["Water Sheet Thickness"] = (g, out)
    save_state(a[1], s.layout, s.x, s.p, frozen=s.frozen, diag=s.diag, **s.meta)
    ht = out[temp & grounded]
    print(f"{a[1]}: Tsurf {s.p:g} K; bed nodes {len(g)}: temperate grounded {int((temp & grounded).sum())} (sheet {ht.min():.3g} .. {ht.max():.3g} m, "
          f"mean {ht.mean():.3g}; {n_dry} without a steady value set to 0), cold grounded {int((~temp & grounded).sum())} (0), "
          f"floating {int((~grounded).sum())} ({hr:g} m)")


if __name__ == "__main__":
    main()
