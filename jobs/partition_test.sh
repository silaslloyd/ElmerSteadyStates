#!/bin/bash
# Load balance of a remeshed strip's partitioning, and the same mesh partitioned again (plain and with work weights),
# on the login node (seconds to a minute; the case dir is not changed: the repartitions are made in a scratch copy):
#   bash jobs/partition_test.sh CONFIG MESH NPROCS [ELMER_LOG]
# e.g. bash jobs/partition_test.sh configs/coarse_rect_gl549.toml 32854m007 1024 work/.../elmer.log
# ELMER_LOG: an elmer.log of a run on that mesh with DIAGNOSTICS (MatrixStats lines): the work model checked against
# the measured matrix entries per rank. ElmerGrid: $EG (default /SCRATCH/$USER/elmer/egtest/bin/ElmerGrid, built by
# ELMER_PREFIX=/SCRATCH/$USER/elmer/egtest bash jobs/build_elmer.cmd elmergrid). SEAM=F: the seam coupling's weight
# (default: fitted to ELMER_LOG's measured entries per rank).
set -e
cd "$(dirname "$0")/.."
CFG=$1; M=$2; N=$3; LOG=$4
EG=${EG:-/SCRATCH/$USER/elmer/egtest/bin/ElmerGrid}
read C WID < <(python3 -c "
import sys; sys.path.insert(0, '.')
from ess.config import load_config
c = load_config('$CFG'); print(c['paths']['case_dir'], c['case']['width'])" | tail -1)
[ -d $C/$M/partitioning.$N ] || { echo "no $C/$M/partitioning.$N"; exit 1; }
echo "=== the run's partitioning ($C/$M/partitioning.$N)"
python3 plots/partition_balance.py $C $M $N --width $WID ${LOG:+--log $LOG} ${SEAM:+--seam-factor $SEAM} | tee /tmp/ptest_run_$$.txt
# the seam coupling's weight: SEAM=F, else the fit to the measured entries, else 1
F=${SEAM:-$(grep -o "seam factor [0-9.-]*," /tmp/ptest_run_$$.txt | head -1 | grep -o "[0-9.-]*" | head -1)}
F=${F:-1}; rm -f /tmp/ptest_run_$$.txt
echo; echo "seam factor used below: $F"
T=$(mktemp -d /tmp/ptest_XXXX)
mkdir -p $T/$M && cp $C/$M/mesh.* $T/$M/ && cp $C/$M.msh $C/strip_side1_$M.txt $T/
for mode in plain work; do
    echo
    echo "=== repartitioned in a scratch copy with $EG: $mode"
    rm -rf $T/$M/partitioning.$N
    ESS_PARTITION_SEAM=$F ESS_PARTITION_WORK=$([ $mode = work ] && echo 1 || echo 0) python3 -c "
import sys; sys.path.insert(0, '.')
from ess.case import sector_partition
sector_partition('$T', '$M', $N, 0.0, 0.0, '$EG', metisper=True, msh='$M.msh', side_file='$T/strip_side1_$M.txt',
                 strip_width=$WID)" > $T/eg_$mode.log 2>&1 || { tail -20 $T/eg_$mode.log; exit 1; }
    grep -h "Periodic Metis\|Edge cut" $T/eg_$mode.log | sed 's/^/  ElmerGrid: /' || true
    python3 plots/partition_balance.py $T $M $N --width $WID --seam-factor $F
done
rm -rf $T
