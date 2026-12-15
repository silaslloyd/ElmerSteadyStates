#!/bin/bash
# On the Mac: the 2D map views of a SECTOR run (as the strip's k_maps.html / strip_maps_mpl.py figures), on the true
# wedge footprint: surface elevation, basal speed, basal T, water sheet, melt rate, cold/temperate bed; grounding line,
# cold/temperate boundary, streamlines and sheet flow lines.
#   cd ~/Desktop/ElmerSteadyStates && git pull -q && bash plots/sector_maps.sh                  # the time-slider page
#   FIGS=1 bash plots/sector_maps.sh                  # publication figures (matplotlib), one every 5000 yr (EVERY=..; T=.. one)
#   RUN=coarse_sector_inv2_cut PACK=sectorinv2cut_latest_frames.npz bash plots/sector_maps.sh   # another run
# RUN: the work dir under work/ (default coarse_sector_inv38_cut_ext); PACK: its frame pack(s), a glob (default
# grow100k_now_seg*.npz). TMAX / TMIN (yr): only the frames in that range. ZS_BANDS (20): the surface elevation's colour bands. RES (km, default 1), X="XMIN XMAX" (figures: an x window), FIELDS / EXTRA as strip_maps_mpl.sh.
# The inverted runs and their packs:
#   coarse_sector_inv            sectorinv_50k_frames.npz
#   coarse_sector_inv2           sectorinv2_every10_frames.npz, sectorinv2_50k_frames.npz (930 MB)
#   coarse_sector_inv2_cut       sectorinv2cut_latest_frames.npz (also _31654, _31663, _31642, noise: sectorinv2cutnoise_50k)
#   coarse_sector_inv2_cut_ext   ext_latest_frames.npz
#   coarse_sector_inv38_cut      sectorcut_500_frames.npz, sectorcut_50k_frames.npz
#   coarse_sector_inv38_cut_cold hydro50k_c_frames.npz, hydro50k_frames.npz
#   coarse_sector_inv38_cut_ext  grow100k_now_seg*.npz
D=/SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates
RUN=${RUN:-coarse_sector_inv38_cut_ext}
W=work/$RUN
P=${PACK:-grow100k_now_seg*.npz}
J="ssh -J slloyd@sshproxy-m.geophysik.uni-muenchen.de"
OUT=~/Desktop/sector_maps/$RUN
mkdir -p $OUT
if [ -z "$FIGS" ]; then
    $J slloyd@tethys-3g "bash -lc 'cd $D && git pull -q && python3 plots/strip_maps.py $W/$P --res ${RES:-1} --zs ${ZS_BANDS:+--zs-bands $ZS_BANDS} --cache $W/maps_cache ${TMAX:+--t-max $TMAX} ${TMIN:+--t-min $TMIN} --out $W/sector_maps${TMAX:+_to$TMAX}.html'" || exit 1
    rsync -av -e "$J" "slloyd@tethys-3g:$D/$W/sector_maps${TMAX:+_to$TMAX}.html" $OUT/ || exit 1
    open $OUT/sector_maps${TMAX:+_to$TMAX}.html
else
    if [ -n "$T" ]; then SEL="--t $T"; TAG=t$T; else SEL="--t-every ${EVERY:-5000}"; TAG=every${EVERY:-5000}; fi
    rm -rf /tmp/sector_figs/$RUN/$TAG && mkdir -p /tmp/sector_figs/$RUN/$TAG
    $J slloyd@tethys-3g "bash -lc 'cd $D && git pull -q && mkdir -p $W/strip_dump && rm -f $W/strip_dump/${TAG}*.npz && python3 plots/strip_maps.py $W/$P --res ${RES:-1} --zs ${ZS_BANDS:+--zs-bands $ZS_BANDS} --cache $W/maps_cache $SEL --dump $W/strip_dump/$TAG.npz'" || exit 1
    rsync -a -e "$J" --include "${TAG}*.npz" --exclude "*" "slloyd@tethys-3g:$D/$W/strip_dump/" /tmp/sector_figs/$RUN/$TAG/ || exit 1
    python3 -c "import numpy as np, glob; z = np.load(sorted(glob.glob('/tmp/sector_figs/$RUN/$TAG/*.npz'))[0]); print('frames in the run (yr):', ' '.join(f'{v:g}' for v in z['frame_times']))"
    for f in /tmp/sector_figs/$RUN/$TAG/*.npz; do
        python3 plots/strip_maps_mpl.py "$f" ${X:+--x $X} --fields "${FIELDS:-basal speed,basal T,water sheet,melt rate}" $EXTRA --out-dir $OUT --name "${RUN}_t$(python3 -c "import numpy as np; print(int(round(float(np.load('$f')['t']))))")" || exit 1
    done
fi
