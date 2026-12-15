#!/bin/bash
# On the Mac: publication figures of frames of the gl549 strip run's maps (the k_maps.html page's frames: ks_old + ks_new,
# shifted to the cold ridge), one figure per frame: by default every 5000 yr (EVERY=5000), or one frame with T=YEARS.
# On tethys strip_maps.py --dump samples the frames (from k_maps' cache when they are there: the same options as plots/k_maps.sh),
# the small npz files come over, plots/strip_maps_mpl.py draws them here (~/Downloads/strip_figs/strip_t<T>.pdf) and opens them.
#   cd ~/Desktop/ElmerSteadyStates && git pull -q && bash plots/strip_maps_mpl.sh                 # every 5000 yr
#   T=25000 bash plots/strip_maps_mpl.sh                                                            # one frame
#   EVERY=2500 X="250 450" FIELDS="basal speed,basal T,water sheet,melt rate" bash plots/strip_maps_mpl.sh
#   FIELDS: any of "surface elevation (sector_maps.sh), surface anomaly,surface speed,basal speed,basal T,water sheet,melt rate,cold / temperate bed"
#   EXTRA="--vmax 60 --bedT-min -3 --fs-ssa --no-streamlines --sheet-every 1 --sheet-arrow-km 15" (more strip_maps_mpl.py options)
#   FRAMES="ks_old ks_new" (the packs, in work/coarse_rect_gl549), RES=0.5
# The model times of all frames are printed; the frame nearest each requested time is drawn.
D=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
W=work/coarse_rect_gl549
J="ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de"
FR=""; for b in ${FRAMES:-ks_old ks_new}; do FR="$FR $W/${b}_seg*.npz"; done
if [ -n "$T" ]; then SEL="--t $T"; TAG=t$T; else SEL="--t-every ${EVERY:-5000}"; TAG=every${EVERY:-5000}; fi
rm -rf /tmp/strip_figs/$TAG && mkdir -p /tmp/strip_figs/$TAG
$J slloyd@tethys-3g "bash -lc 'cd $D && git pull -q && mkdir -p $W/strip_dump && rm -f $W/strip_dump/${TAG}*.npz && python3 plots/strip_maps.py $FR --res ${RES:-0.5} --zs-anomaly --cache $W/k_maps_cache $SEL --dump $W/strip_dump/$TAG.npz'" || exit 1
rsync -a -e "$J" --include "${TAG}*.npz" --exclude "*" "slloyd@tethys-3g:$D/$W/strip_dump/" /tmp/strip_figs/$TAG/ || exit 1
python3 -c "import numpy as np, glob; z = np.load(sorted(glob.glob('/tmp/strip_figs/$TAG/*.npz'))[0]); print('frames in the run (yr):', ' '.join(f'{v:g}' for v in z['frame_times']))"
for f in /tmp/strip_figs/$TAG/*.npz; do
    python3 plots/strip_maps_mpl.py "$f" ${X:+--x $X} --fields "${FIELDS:-basal speed,basal T,water sheet,melt rate}" $EXTRA --out-dir ~/Downloads/strip_figs || exit 1
done
