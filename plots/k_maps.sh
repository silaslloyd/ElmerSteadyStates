#!/bin/bash
# The every-1000-years page of the gl549 strip run (k_maps.html), updated with the newest job's outputs without
# redoing the rest. Run from the repo root:   bash plots/k_maps.sh
#   - only the newest job (JOB, model time T0 at its start) is repacked (plots/job_frames.py --every-yr 1000);
#   - the earlier jobs' packs (OLD) are shifted once into ks_old_seg*.npz and then left alone;
#   - the shift across y (to the cold ridge) is fixed: worked out once (--y0 auto) and kept in ks_y0.txt, so frames
#     already drawn stay the same frames (delete ks_y0.txt to centre on the cold ridge again: then everything is redone);
#   - strip_maps.py --cache: only the frames not drawn before are sampled.
# Env: W (work dir), JOB, T0, OLD (the earlier packs' base names), OUT, EVERY (the page's frames: the nearest to every
# EVERY yr, default 2000; the packs stay every 1000) and EXTRA (more strip_maps options).
set -e
W=${W:-work/coarse_rect_gl549}
JOB=${JOB:-32787}
T0=${T0:-14500}
OLD=${OLD:-"k56 k75 k80 k82"}
OUT=${OUT:-$W/k_maps.html}
python3 plots/job_frames.py $W $JOB $W/k$JOB --every-yr 1000 --uncompressed --t0 $T0
y0f=$W/ks_y0.txt
if [ ! -s $y0f ] || [ ! -f $W/ks_old_seg001.npz ]; then
    olds=$(for b in $OLD; do ls $W/${b}_seg*.npz; done)
    if [ ! -s $y0f ]; then
        # the cold ridge of the newest frame, as shift_frames --y0 auto: worked out on all packs, then kept
        python3 plots/shift_frames.py $W/ks_old $olds $W/k${JOB}_seg*.npz | tee $W/ks_shift.log
        grep -o "\-\-y0 [-0-9.]*" $W/ks_shift.log | head -1 | cut -d" " -f2 > $y0f
    fi
    python3 plots/shift_frames.py $W/ks_old $olds --y0 $(cat $y0f)
fi
echo "shift: --y0 $(cat $y0f) km (from $y0f)"
python3 plots/shift_frames.py $W/ks_new $W/k${JOB}_seg*.npz --y0 $(cat $y0f)
python3 plots/strip_maps.py $W/ks_old_seg*.npz $W/ks_new_seg*.npz --res 0.5 --zs-anomaly --cache $W/k_maps_cache \
    --t-every ${EVERY:-2000} \
    $EXTRA --out $OUT
ls -lh $OUT
