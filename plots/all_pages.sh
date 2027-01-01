#!/bin/bash
# The standard set of pages (tethys, login node, nice 19, never a browser):
#   bash plots/all_pages.sh
# 3D tiled 130 km run (work/coarse_rect_gl549_w130, jobs $TJ):
#   w130_maps.html     the strip maps of the last $N3 marks every $STEP yr (--zs --no-nk --fs-ssa 10 --vmax 250 --vel-cmap rignot; env VMAX, VCMAP)
#   w130_global.html   temperate fraction, grounded volume, water sheet volume against time (+ the 65 km warm run)
#   w130_rms.html      rms change between successive regular outputs
# flowline (work/gl_ssa_gl549/transient_R0480f_dt10, job $FJ):
#   slider.html        the time slider (every $EVERY-th chunk), progress.html  the rms change per chunk
# Environment: TJ (default 32917,32919), FJ (default 32910), N3 (default 10), STEP (default 5000), EVERY (default 5).
export BROWSER=true; unset DISPLAY
cd /SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates || exit 1
exec < /dev/null
TJ=${TJ:-32917,32919} FJ=${FJ:-32910} N3=${N3:-10} STEP=${STEP:-5000} EVERY=${EVERY:-5}
T=work/coarse_rect_gl549_w130 H=work/coarse_rect_gl549
W=work/gl_ssa_gl549 R=$W/transient_R0480f_dt10 P=$R/transient_chunks/points
N="nice -n 19 python3"

echo "== 3D: packing every output of $TJ (only new runs are read)"
$N plots/job_frames.py $T $TJ $T/w130 --uncompressed | grep -v "^  unchanged" | tail -4
TL=$(python3 -c "
import glob, numpy as np
print(max(float(np.load(f, allow_pickle=True)['frame_times'].max()) for f in glob.glob('$T/w130_seg*.npz')))")
T2=$(awk -v t=$TL -v s=$STEP 'BEGIN{print int(t / s) * s}'); T1=$((T2 - STEP * (N3 - 1)))
echo "== 3D: maps of $T1 .. $T2 (latest output t = $TL)"
$N plots/job_frames.py $T $TJ $T/w130_maps_frames --every-yr $STEP --from $T1 --to $T2 --uncompressed | tail -1 \
  && $N plots/strip_maps.py $T/w130_maps_frames_seg*.npz --zs --no-nk --fs-ssa 10 --vmax ${VMAX:-250} --vel-cmap ${VCMAP:-rignot} --out $T/w130_maps.html | tail -1
echo "== 3D: trends and rms"
$N plots/frames_history.py "$T/w130_seg*.npz" --edge 0 --html $T/w130_global.html --rms-html $T/w130_rms.html \
  --with $H/warm65_trend_e0.json "65 km warm run (32864)" | grep "rms page\|wrote"
echo "== flowline: $(grep -h 'run: chunk' slurms/gl_transient_$FJ.out | tail -1 | sed 's/.*run: //')"
EVERY=$EVERY $N plots/flowline_transient_slider.py $R $R/slider.html | tail -1
$N plots/plot_transient_progress.py slurms/gl_transient_$FJ.out $R/progress.html | tail -1
echo "== pages"
ls -lh --time-style=+%H:%M $T/w130_maps.html $T/w130_global.html $T/w130_rms.html $R/slider.html $R/progress.html
