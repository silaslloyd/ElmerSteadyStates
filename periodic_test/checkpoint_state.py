#!/usr/bin/env python3
"""A state file from a run's checkpoint (CHECKPOINT_EVERY=N / ESS_CHECKPOINT_EVERY: checkpoint.bin.* in the run
directory, written every N steps, overwritten each time), to continue a long single run that stopped
(START_STATE=OUT.npz), or to look at it with the usual tools (slim_states.py, thermal_start.py, seam_check.py).

    python3 periodic_test/checkpoint_state.py RUNDIR START.npz OUT.npz

START.npz: the state the run started from (the layout of the state vector and the frozen fields not in the
checkpoint). The time of the checkpoint (years since the run's start) from the run's log and sif: the last
multiple of N steps that was finished."""
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ess.checkpoint import checkpoint_state  # noqa: E402

if len(sys.argv) != 4:
    raise SystemExit(__doc__)
rundir, start, out = sys.argv[1:]
if checkpoint_state(rundir, start, out) is None:
    raise SystemExit(f"{rundir}: no checkpoint.bin.* written yet (a run with CHECKPOINT_EVERY?)")
