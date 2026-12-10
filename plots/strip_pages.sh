#!/bin/bash
# All the pages of a 3D strip run in one go (on tethys; then fetch the HTML files to the Mac):
#   bash plots/strip_pages.sh JOB[,JOB2] [WORK] [OLDJOBS]
# JOB: the run's job(s), e.g. 32756; WORK (default work/coarse_rect_gl549); OLDJOBS (default 32740,32744): an older run
# packed as hist_seg* for the temperature trends (none: leave it out). Writes into WORK:
#   gl549fix_seg001_flat.html the surface and base maps (plot_state_3d.py --flat; first and newest frame)
#   basal_fix.html            basal speed across the strip at x = 350, 380, 395 km, one line per output
#   point_T.html              basal temperature against time at x = 350, 380 km, y = 55 km (and the old run)
#   speed_change_fix.html     surface speed change between successive outputs (maps)
# SHIFT=auto (or SHIFT=KM): the same pages with the strip shifted across the flow (plots/shift_frames.py: the edge at
# the cold ridge's centreline, or at y = KM), written as ..._shift.html / gl549fixs_seg001_3d.html; point_T's y is
# then the shifted y
set -e
cd "$(dirname "$0")/.."
JOB=${1:?job number(s)}
W=${2:-work/coarse_rect_gl549}
OLD=${3:-32740,32744}
python3 plots/job_frames.py $W $JOB $W/fix --uncompressed
python3 plots/job_frames.py $W $JOB $W/gl549fix --last 1 --uncompressed
F=fix; G=gl549fix; S=
if [ -n "$SHIFT" ]; then
    Y0=$(python3 plots/shift_frames.py $W/fixs $(ls $W/fix_seg*.npz) --y0 $SHIFT | tee /dev/stderr | sed -n 's/.*--y0 \([0-9.]*\) to repeat.*/\1/p')
    python3 plots/shift_frames.py $W/gl549fixs $(ls $W/gl549fix_seg*.npz) --y0 $Y0
    F=fixs; G=gl549fixs; S=_shift
fi
python3 plots/plot_state_3d.py $W/${G}_seg*.npz --x 0 649 --true-aspect --fs-ssa 10 --tile 1 --flat
python3 plots/basal_line.py $W/basal_fix$S.html $W/${F}_seg*.npz --x 350 380 395
if [ "$OLD" != none ]; then
    [ -f $W/hist_seg001.npz ] || python3 plots/job_frames.py $W $OLD $W/hist --uncompressed
    H=hist
    if [ -n "$SHIFT" ]; then python3 plots/shift_frames.py $W/hists $(ls $W/hist_seg*.npz) --y0 $Y0; H=hists; fi
    python3 plots/point_history.py $W/point_T$S.html $W/${H}_seg*.npz $W/${F}_seg*.npz --x 350 380 --y 55
else
    python3 plots/point_history.py $W/point_T$S.html $W/${F}_seg*.npz --x 350 380 --y 55
fi
python3 plots/speed_change_map.py $W/speed_change_fix$S.html $W/${F}_seg*.npz
python3 plots/frames_history.py $W/${F}_seg*.npz --fit-from 1000
ls -lh $W/${G}_seg001_flat.html $W/basal_fix$S.html $W/point_T$S.html $W/speed_change_fix$S.html
