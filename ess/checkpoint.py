"""A state file from an Elmer run's checkpoint (checkpoint.bin.* in the run directory, written every N steps by
StateWriteCheckpoint, ESS_CHECKPOINT_EVERY): used by periodic_test/checkpoint_state.py and by `ess run --remesh-auto`
when a run fails part-way (its latest checkpoint is remeshed and the run continues from it)."""
import os
import re

from .statefile import find_name, load_state, merge_partitions, partition_files, save_state


def kept_steps(rundir):
    """the steps of this run with a kept state (keep.bin_t<step>.<partition>, ESS_CHECKPOINT_KEEP_EVERY), ascending"""
    import glob
    st = set()
    for f in glob.glob(os.path.join(rundir, "keep.bin_t*.*")):
        m = re.match(r"keep\.bin_t(\d+)\.\d+$", os.path.basename(f))
        if m:
            st.add(int(m.group(1)))
    return sorted(st)


def checkpoint_state(rundir, start, out, p=None, keep_step=None):
    """the run's last checkpoint as a state file `out` (layout and frozen fields not in the checkpoint from `start`,
    the state the run started from; the masks and the sheet as the run had them). Returns (out, model time, step of
    this run) or None when the run has no checkpoint (or none written yet)."""
    files = partition_files(os.path.join(rundir, "checkpoint.bin" if keep_step is None else f"keep.bin_t{keep_step}"))
    if not files:
        return None
    rec, mism = merge_partitions(files)
    bad = {k: v for k, v in mism.items() if v > 1e-8}
    if bad:
        print("shared-node values differ between partitions: " + ", ".join(f"{k} {v:.1e}" for k, v in bad.items()))
    s0 = load_state(start)
    x = s0.layout.to_vector(rec)
    names = {find_name(rec, b.name) for b in s0.layout.blocks}
    diag = {k: v for k, v in rec.items() if k not in names}
    frozen = dict(s0.frozen)
    for nm in ("ColdTempMask", "GroundedMask", "Water Sheet Thickness"):     # the masks the run moved: as it had them
        try:
            kr = find_name(rec, nm)
        except KeyError:
            continue
        for k in [k for k in frozen if k.lower() == nm.lower()]:
            del frozen[k]
        frozen[nm] = rec[kr]
    sif = open(os.path.join(rundir, "run.sif")).read()
    m = re.search(r'Exec Intervals\(\d+\)\s*=\s*Integer\s+(\d+)[^\n]*\n(\s*Exec Intervals Offset[^=]*=\s*Integer\s+(\d+)[^\n]*\n)?'
                  r'\s*Equation = "StateWriteCheckpoint"', sif)
    every = int(m.group(1)) if m else 1
    # Elmer runs it at the (this run's) steps t with MOD(t - 1 - offset, every) = 0: offset every-1 gives N, 2N, ..; a
    # run continuing a longer one (after a remesh) has its offset set so that the whole run's step count is a multiple
    # of N; without an offset (older runs): 1, N + 1, ...
    off = int(m.group(3)) if (m and m.group(3)) else 0
    m = re.search(r"Timestep Sizes\s*=\s*(?:Real\s*)?([-+0-9.eE]+)", sif)
    dt = float(m.group(1)) if m else 1.0
    logtxt = open(os.path.join(rundir, "elmer.log"), errors="replace").read()
    steps = [int(v) for v in re.findall(r"MAIN: Time:\s*(\d+)/", logtxt)]
    done = (steps[-1] if steps else 0)                      # the last step started; finished if the run ended
    ended = "ALL DONE" in logtxt[-5000:]
    last = done if ended else done - 1                      # the last finished step
    k = last - ((last - 1 - off) % every)                   # the last step the checkpoint was written at
    if keep_step is not None:                               # a kept state: its step is in its name
        k = keep_step
    if k < 1:
        return None
    t0 = float(s0.meta.get("time", 0.0) or 0.0)            # the model time this run started at
    t = t0 + k * dt
    save_state(out, s0.layout, x, s0.p if p is None else p, frozen, diag, time=t)   # p: the run's (ess run --p)
    print(f"{rundir}: {'kept state' if keep_step is not None else 'checkpoint'} after step {k} of this run (every {every} x {dt:g} yr), model time t = {t:g} yr "
          f"(the run started at {t0:g}; last step started {done}) -> {out}")
    return out, t, k
