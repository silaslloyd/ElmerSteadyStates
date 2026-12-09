#!/bin/bash
# All the pages of a 3D strip run in one go (on tethys; then fetch the HTML files to the Mac):
#   bash plots/strip_pages.sh JOB[,JOB2] [WORK] [OLDJOBS]
# JOB: the run's job(s), e.g. 32756; WORK (default work/coarse_rect_gl549); OLDJOBS (default 32740,32744): an older run
# packed as hist_seg* for the temperature trends (none: leave it out). Writes into WORK:
#   gl549fix_seg001_3d.html   the 3D page (first and newest frame, the whole strip)
#   basal_fix.html            basal speed across the strip at x = 350, 380, 395 km, one line per output
#   point_T.html              basal temperature against time at x = 350, 380 km, y = 55 km (and the old run)
#   speed_change_fix.html     surface speed change between successive outputs (maps)
set -e
cd "$(dirname "$0")/.."
JOB=${1:?job number(s)}
W=${2:-work/coarse_rect_gl549}
OLD=${3:-32740,32744}
python3 plots/job_frames.py $W $JOB $W/fix --uncompressed
python3 plots/job_frames.py $W $JOB $W/gl549fix --last 1 --uncompressed
python3 plots/plot_state_3d.py $W/gl549fix_seg*.npz --x 0 649 --true-aspect --z-scale 1 --fs-ssa 10 --no-temp --tile 1
python3 plots/basal_line.py $W/basal_fix.html $W/fix_seg*.npz --x 350 380 395
if [ "$OLD" != none ]; then
    [ -f $W/hist_seg001.npz ] || python3 plots/job_frames.py $W $OLD $W/hist --uncompressed
    python3 plots/point_history.py $W/point_T.html $W/hist_seg*.npz $W/fix_seg*.npz --x 350 380 --y 55
else
    python3 plots/point_history.py $W/point_T.html $W/fix_seg*.npz --x 350 380 --y 55
fi
python3 plots/speed_change_map.py $W/speed_change_fix.html $W/fix_seg*.npz
python3 plots/frames_history.py $W/fix_seg*.npz --fit-from 1000
ls -lh $W/gl549fix_seg001_3d.html $W/basal_fix.html $W/point_T.html $W/speed_change_fix.html
