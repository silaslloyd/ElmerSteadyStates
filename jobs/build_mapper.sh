#!/bin/bash
# Build ESS's patched StructuredMeshMapper (elmer/patch_mapper.py: Elmer patch 07, the node loop writing dS(0) and
# reading OrigCoord(0)) from the Elmer source install6 was built from, as elmer/ESSStructuredMeshMapper.so; ess uses
# it in place of Elmer's whenever it exists. Login node, a few seconds.
cd /SCRATCH/slloyd/github/ElmerStreams/MasterCopy/ElmerStreams/ElmerSteadyStates || exit 1
SRC=/SCRATCH/slloyd/elmer/src/fem/src/modules/StructuredMeshMapper.F90
[ -f $SRC ] || { echo "no $SRC"; exit 1; }
mkdir -p elmer/build
python3 elmer/patch_mapper.py $SRC elmer/build/ESSStructuredMeshMapper.F90 || exit 1
cd elmer/build && PATH=/SCRATCH/slloyd/elmer/install6/bin:$PATH ../elmerf90_safe -o ESSStructuredMeshMapper_new.so \
    ESSStructuredMeshMapper.F90 || { echo "build failed"; exit 1; }
mv -f ESSStructuredMeshMapper_new.so ../ESSStructuredMeshMapper.so && ls -l ../ESSStructuredMeshMapper.so
nm -D ../ESSStructuredMeshMapper.so | grep -ci "structuredmeshmapper"
