#!/usr/bin/env python3
"""A converged flowline state with the steady CS water sheet of its temperate patch added (ess/spectrum.py
patch_hydrology_cs: the sheet the hydrology check judges a state by, N = N0 hr / h, [hydrology] of CONFIG overriding
the Marine_Term values) as its frozen Water Sheet Thickness: the sheet on the patch, hr under floating ice, 1e-4 m
(ColdTempMaskSolver's cold value) on cold bed and where it runs dry. ess transfer carries it onto another mesh (e.g. the
3D strip: FROM= of jobs/scaling_sweep.sh), and a thermal = elmerstreams run starts from it instead of InitialSheet.
Prints the sheet's status: ok (wet from the head to the grounding line) or dry (it runs out: under ElmerStreams' rule
those nodes turn cold at once).

    python3 jobs/steady_sheet_state.py SRC.npz OUT.npz CONFIG
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "jobs"))
from free_transient import with_steady_sheet  # noqa: E402
from ess.config import load_config  # noqa: E402

if len(sys.argv) != 4:
    raise SystemExit(__doc__)
src, out, cfgf = sys.argv[1:]
st = with_steady_sheet(src, out, load_config(cfgf))
print(f"sheet status: {st}")
