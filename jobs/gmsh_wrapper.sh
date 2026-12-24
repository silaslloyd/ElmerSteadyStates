#!/bin/bash
# gmsh in front of the real gmsh, for remesh overrides of a RUNNING job (jobs/gmsh_override.py).
# Installed as $ELMER_PREFIX/bin/gmsh (the jobs put $ELMER_PREFIX/bin first on PATH; ess runs gmsh by its bare name at
# every remesh, so the running driver picks this up at its next remesh):
#     cp jobs/gmsh_wrapper.sh /SCRATCH/slloyd/elmer/install6/bin/gmsh && chmod +x /SCRATCH/slloyd/elmer/install6/bin/gmsh
# With no <work>/remesh_overrides.txt (or any other gmsh use) it only runs the real gmsh with the same arguments.
self_dir=$(cd "$(dirname "$0")" && pwd)
real=""
IFS=: read -ra dirs <<< "$PATH"
for d in "${dirs[@]}"; do
    [ -z "$d" ] && continue
    [ "$(cd "$d" 2>/dev/null && pwd)" = "$self_dir" ] && continue
    if [ -x "$d/gmsh" ]; then real="$d/gmsh"; break; fi
done
[ -z "$real" ] && { echo "gmsh wrapper: no real gmsh on PATH" >&2; exit 127; }
geo=""
case "$1" in *.geo) geo="$1";; esac
helper=""
if [ -n "$geo" ]; then
    d=$(pwd)
    while [ "$d" != "/" ]; do
        [ -f "$d/jobs/gmsh_override.py" ] && { helper="$d/jobs/gmsh_override.py"; break; }
        d=$(dirname "$d")
    done
fi
if [ -n "$helper" ]; then
    python3 "$helper" pre "$geo"
    pre=$?
    "$real" "$@"
    rc=$?
    [ $pre -eq 0 ] && [ $rc -eq 0 ] && python3 "$helper" post "$geo"
    exit $rc
fi
exec "$real" "$@"
