#!/usr/bin/env python3
"""ESS patch 07 of Elmer's StructuredMeshMapper (fem/src/modules/StructuredMeshMapper.F90), built as ESS's own
library elmer/ESSStructuredMeshMapper.so (jobs/build_mapper.sh) and used by every run in place of Elmer's.

    python3 elmer/patch_mapper.py ELMER_SRC/fem/src/modules/StructuredMeshMapper.F90 OUT.F90

The bug (valgrind on rank 107 of job 32883, 23 Dec 2026): in BinaryLayerMapper's node loop
    itop = TopPointer(j); ibot = BotPointer(j)     -> 0 for a node outside the extruded structure of the mapper's
                                                      elements: OrigCoord(0) read (8 bytes before its block)
    IF( GotUpdateVar ) UpdateVar % Values ( UpdateVar % Perm(i) ) = ...
                                                   -> Perm(i) = 0 for a node outside the "Mesh Update Variable"'s
                                                      (dS) Perm: dS % Values(0) written, 8 bytes before its block:
                                                      the heap chunk's size field overwritten
The two lines above it (the Mesh Velocity variable) already check Perm(i) > 0. The overwritten chunk header made
glibc abort later at an unrelated free ("free(): invalid pointer", "double free or corruption", "corrupted size vs.
prev_size"): at the end of a run (FreeModel), in a later solver, or in step 1, on a rank that depended on the
partitioning (828, 96, 107).
The patch: dS is written only where it is defined (the invalid write, the heap corruption). The OrigCoord(0) reads
are left as Elmer has them: skipping those nodes (a first version of this patch) changed the mesh motion and tripled
the Stokes iterations (job 32884: 430/206 per step against 140/94 with Elmer's mapper from the same state), so the
stock mapper's results for them are kept exactly; only the out-of-bounds write is removed.
"""
import sys

src, out = sys.argv[1:]
s = open(src).read()
k = s.index("SUBROUTINE BinaryLayerMapper()")
e = s.index("END SUBROUTINE BinaryLayerMapper")
body = s[k:e]

a = "      IF( GotUpdateVar ) UpdateVar % Values ( UpdateVar % Perm(i) ) = Coord(j) - OrigCoord(j)\n"
if body.count(a) != 1:
    raise SystemExit(f"patch 07: the dS update line found {body.count(a)} times in BinaryLayerMapper (expected 1)")
body = body.replace(a, "      IF( GotUpdateVar ) THEN                 ! ESS patch 07: only where dS is defined\n"
                       "        IF( UpdateVar % Perm(i) > 0 ) UpdateVar % Values ( UpdateVar % Perm(i) ) = Coord(j) - OrigCoord(j)\n"
                       "      END IF\n")
s = s[:k] + body + s[e:]
open(out, "w").write(s)
print(f"patch 07 applied: {out}")
