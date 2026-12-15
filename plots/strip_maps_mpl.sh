#!/bin/bash
# On the Mac: the publication figure of ONE frame of the gl549 strip run's maps (the k_maps.html page's frames: ks_old + ks_new,
# shifted to the cold ridge). On tethys strip_maps.py --t T --dump samples that frame (from k_maps' cache when it is there:
# the same options as plots/k_maps.sh), the small npz comes over, plots/strip_maps_mpl.py draws it here and opens it.
#   cd ~/Desktop/ElmerSteadyStates && git pull -q && T=25000 bash plots/strip_maps_mpl.sh
#   T=20000 X="250 450" FIELDS="basal speed,basal T,water sheet,melt rate" bash plots/strip_maps_mpl.sh
#   FIELDS: any of "surface anomaly,surface speed,basal speed,basal T,water sheet,melt rate,cold / temperate bed"
#   EXTRA="--vmax 60 --bedT-min -3 --fs-ssa --no-streamlines" (more strip_maps_mpl.py options)
#   FRAMES="ks_old ks_new" (the packs, in work/coarse_rect_gl549), RES=0.5
# The model times of all frames are printed (the nearest one to T is drawn).
D=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
W=work/coarse_rect_gl549
J="ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de"
T=${T:-25000}
FR=""; for b in ${FRAMES:-ks_old ks_new}; do FR="$FR $W/${b}_seg*.npz"; done
mkdir -p /tmp/strip_figs
$J slloyd@tethys-3g "bash -lc 'cd $D && git pull -q && python3 plots/strip_maps.py $FR --res ${RES:-0.5} --zs-anomaly --cache $W/k_maps_cache --t $T --dump $W/strip_frame_t$T.npz'" || exit 1
rsync -a -e "$J" "slloyd@tethys-3g:$D/$W/strip_frame_t$T.npz" /tmp/strip_figs/ || exit 1
python3 -c "import numpy as np; z = np.load('/tmp/strip_figs/strip_frame_t$T.npz'); print('frames (yr):', ' '.join(f'{v:g}' for v in z['frame_times'])); print('drawn: t =', float(z['t']))"
python3 plots/strip_maps_mpl.py /tmp/strip_figs/strip_frame_t$T.npz ${X:+--x $X} --fields "${FIELDS:-basal speed,basal T,water sheet,melt rate}" $EXTRA --out-dir ~/Downloads/strip_figs
