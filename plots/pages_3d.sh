#!/bin/bash
# The 3D pages of the tiled 130 km run in one go (tethys, login node, nice 19, never a browser):
#   bash plots/pages_3d.sh
#   w130_maps_5k.html   strip maps of the last 10 marks every 5000 yr
#   w130_maps_1k.html   strip maps of the last 10 marks every 1000 yr
#   w130_global.html    temperate fraction, grounded volume, water sheet volume against time (+ the 65 km warm run)
#   w130_rms.html       rms change between successive regular outputs
# Maps: --zs --no-nk --fs-ssa 10 --vmax 250 --vel-cmap rignot (env VMAX, VCMAP=default for the old colours). Environment: TJ (jobs, default 32917,32919,32922), N (marks per page, default 10).
export BROWSER=true; unset DISPLAY
cd /SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates || exit 1
exec < /dev/null
TJ=${TJ:-32917,32919,32922} N=${N:-10}
T=work/coarse_rect_gl549_w130 H=work/coarse_rect_gl549
P="nice -n 19 python3"

echo "== packing every output of $TJ (only new runs are read)"
$P plots/job_frames.py $T $TJ $T/w130 --uncompressed | grep -v "^  unchanged" | tail -4
TL=$(python3 -c "
import glob, numpy as np
print(max(float(np.load(f, allow_pickle=True)['frame_times'].max()) for f in glob.glob('$T/w130_seg*.npz')))")
echo "latest output t = $TL"
for S in 5000 1000; do
    T2=$(awk -v t=$TL -v s=$S 'BEGIN{print int(t / s) * s}'); T1=$((T2 - S * (N - 1)))
    K=$((S / 1000))k
    echo "== maps every $S yr: $T1 .. $T2"
    $P plots/job_frames.py $T $TJ $T/w130_maps${K}_frames --every-yr $S --from $T1 --to $T2 --uncompressed | tail -1 \
      && $P plots/strip_maps.py $T/w130_maps${K}_frames_seg*.npz --zs --no-nk --fs-ssa 10 --vmax ${VMAX:-250} --vel-cmap ${VCMAP:-rignot} --out $T/w130_maps_$K.html | tail -1
done
echo "== trends and rms"
$P plots/frames_history.py "$T/w130_seg*.npz" --edge 0 --html $T/w130_global.html --rms-html $T/w130_rms.html \
  --with $H/warm65_trend_e0.json "65 km warm run (32864)" | grep "rms page\|wrote"
echo "== pages"
ls -lh --time-style=+%H:%M $T/w130_maps_5k.html $T/w130_maps_1k.html $T/w130_global.html $T/w130_rms.html
