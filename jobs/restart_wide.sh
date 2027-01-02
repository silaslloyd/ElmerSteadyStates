#!/bin/bash
# Restart a 130 km wide run from the latest checkpoint of its newest Elmer run, on that run's mesh (no remesh first):
#   TSURF=264.15 bash jobs/restart_wide.sh JOB [WORKDIR]
#   (RESET_ROCK_G=0.065: the bedrock reset to that geothermal flux, W/m^2, needs gthf in hydro_overrides.lua; DT, UNTIL passed on;
#    RESET_ROCK_TOP=273.15: the rock top uniform at that temperature too, no lateral pattern left in the rock)
# JOB: the job whose newest run directory holds the checkpoint (e.g. 32917); WORKDIR (default work/coarse_rect_gl549_w130,
# the tiled run; work/coarse_rect_gl549_w130u for the uniform one). Waits up to 5 min for the job to leave the queue (it
# must have ended, so its last checkpoint is final; this script does NOT scancel). Finds the run's mesh (run.sif Mesh DB)
# and that mesh's start state (<work>/<mesh>_start.npz), turns the checkpoint into <work>/restart_<t>.npz (model time t
# from the run's start and the checkpoint step), then submits jobs/submit_wide_warm.sh with STATE / T0 / MESH (and TSURF
# if set: ess run --p from the first step). The work directory's live-control files (hydro_overrides.lua, sheet_hmax,
# elmer_overrides.txt, remesh_overrides.txt) stay in force: they are listed before the submit.
cd /SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates || exit 1
J=${1:?job number}
W=${2:-work/coarse_rect_gl549_w130}
for i in $(seq 60); do squeue -h -j $J 2>/dev/null | grep -q . || break; [ $i = 60 ] && { echo "job $J still in the queue after 5 min: not restarting"; exit 1; }; sleep 5; done
OUT=$(python3 - "$J" "$W" <<'EOF'
import contextlib, glob, os, re, sys
sys.path.insert(0, ".")
from ess.checkpoint import checkpoint_state
from ess.statefile import load_state
j, w = sys.argv[1], sys.argv[2]
runs = sorted(glob.glob(f"{w}/runs/*_job{j}_*/"), key=lambda r: os.path.basename(r.rstrip("/")), reverse=True)
if not runs:
    raise SystemExit(f"no run directories of job {j} in {w}")
for r in runs:                                   # the newest run with a checkpoint
    r = r.rstrip("/")
    m = None
    for ln in open(os.path.join(r, "run.sif")):
        if "mesh db" in ln.lower():
            m = re.findall(r'"([^"]*)"', ln)[-1]
    s = f"{w}/{m}_start.npz"
    if not (m and os.path.isfile(s) and os.path.isdir(f"{w}/case/{m}")):
        raise SystemExit(f"{r}: mesh {m} / start state {s} not found")
    print(f"run {r}, mesh {m}, start state {s}", file=sys.stderr)
    with contextlib.redirect_stdout(sys.stderr):
        ck = checkpoint_state(r, s, f"{w}/restart_tmp.npz")
    if ck is not None:
        break
    print(f"  no checkpoint in {r}: the run before it", file=sys.stderr)
else:
    raise SystemExit("no checkpoint in any run of the job")
print(f"Tsurf in the state (p) {load_state(ck[0]).p}", file=sys.stderr)
print(f"{ck[1]:.6g} {m}")
EOF
) || exit 1
MESH=$(echo "$OUT" | tail -1 | cut -d' ' -f2)
T0=$(echo "$OUT" | tail -1 | cut -d' ' -f1)
mv $W/restart_tmp.npz $W/restart_${T0}.npz
echo "checkpoint at model time $T0 yr on $MESH -> $W/restart_${T0}.npz"
if [ -n "$RESET_ROCK_G" ]; then           # a new geothermal flux (W/m^2): the bedrock in equilibrium with it (periodic_test/reset_rock.py)
    python3 periodic_test/reset_rock.py $W/restart_${T0}.npz $W/restart_${T0}_G${RESET_ROCK_G}.npz $RESET_ROCK_G case/parameters.lua \
      ${RESET_ROCK_TOP:+--top $RESET_ROCK_TOP} \
      2>&1 | grep -v "cannot evaluate" || exit 1
    [ -f $W/restart_${T0}_G${RESET_ROCK_G}.npz ] || exit 1
    grep -q "gthf" $W/hydro_overrides.lua 2>/dev/null || { echo "RESET_ROCK_G set but no gthf in $W/hydro_overrides.lua: not submitting"; exit 1; }
    ST=$W/restart_${T0}_G${RESET_ROCK_G}.npz
else
    ST=$W/restart_${T0}.npz
fi
echo "live controls in $W:"; for f in hydro_overrides.lua sheet_hmax elmer_overrides.txt remesh_overrides.txt dt_now remesh_now; do [ -e $W/$f ] && echo "  $f: $(tr '\n' ';' < $W/$f)"; done
case $W in *_w130) T=1;; *) T=;; esac
echo "DT ${DT:-20}, UNTIL ${UNTIL:-200000}"
TILE=$T STATE=$ST T0=$T0 MESH=$MESH bash jobs/submit_wide_warm.sh
