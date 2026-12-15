#!/usr/bin/env python3
"""The state an `ess stability` Arnoldi folder linearised at, for a run that has not written stability.npz yet.

    python3 plots/find_stability_state.py work/gl_ssa_gl549/stability/state_00989_T268p4

Folder state_NNNNN[_T<K>p<frac>]: candidates are every work/gl_ssa_gl549/**/points/state_NNNNN.npz (remesh points first); one whose
Tsurf (p) matches the tag (untagged: any) and whose state vector has as many entries as the Arnoldi vectors. Prints its path (empty
when stability.npz exists: not needed), exits 1 when none matches."""
import glob
import os
import re
import sys

import numpy as np

fo = sys.argv[1].rstrip("/")
if os.path.exists(os.path.join(fo, "stability.npz")):
    sys.exit(0)
m = re.search(r"state_(\d+)(?:_T(\d+)p(\d+))?", os.path.basename(fo))
if not m:
    sys.exit(f"{fo}: not a state_NNNNN folder")
want_T = float(f"{m.group(2)}.{m.group(3)}") if m.group(2) else None
with np.load(os.path.join(fo, "arnoldi.npz")) as z:
    n = z["V"].shape[1]
work = fo.split("/stability/")[0]
cands = sorted(glob.glob(f"{work}/remesh_*/seg_*/points/state_{m.group(1)}.npz")) + \
    sorted(set(glob.glob(f"{work}/**/points/state_{m.group(1)}.npz", recursive=True))
           - set(glob.glob(f"{work}/remesh_*/seg_*/points/state_{m.group(1)}.npz")), key=os.path.getmtime, reverse=True)
for c in cands:
    try:
        with np.load(c) as z:
            p = float(z["p"])
            if want_T is not None and abs(p - want_T) > 1e-3:
                continue
            nx = len(z["x"]) if "x" in z.files else None
    except Exception:                                    # noqa: BLE001
        continue
    if nx is not None and nx != n:
        continue
    print(c)
    sys.exit(0)
sys.exit(f"{fo}: no state_{m.group(1)}.npz under {work} with Tsurf {want_T} and {n} entries")
