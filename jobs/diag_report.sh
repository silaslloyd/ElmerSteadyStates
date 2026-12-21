#!/bin/bash
# The DIAGNOSTICS=K output of a job's newest Elmer run, side by side: the stalled rank(s) (ResidualMap) against all
# ranks, for every quantity the Diagnostics / MatrixStats lines carry, at the last solve that printed them.
#   bash jobs/diag_report.sh JOB [RANK]
# RANK: default the rank ResidualMap names last (where the residual sits).
J=$1
[ -z "$J" ] && { echo "usage: bash jobs/diag_report.sh JOB [RANK]"; exit 1; }
D=$(ls -td work/*/runs/*job${J}_* 2>/dev/null | head -1)
L=$D/elmer.log
[ -f "$L" ] || { echo "no elmer.log for job $J"; exit 1; }
echo "run $D"
grep "Diagnostics: the last solve took" $L | tail -3
R=${2:-$(grep "ResidualMap: flow" $L | grep -E " rank [0-9]+ share " | tail -1 | awk '{for(i=1;i<=NF;i++) if($i=="rank") print $(i+1)}')}
echo "== residual (last 2 solves):"
grep "ResidualMap: flow" $L | grep -v -E " rank [0-9]+ " | tail -4 | cut -c1-200
grep "ResidualMap: flow" $L | grep -E " rank [0-9]+ (scaled )?share " | tail -2 | cut -c1-260
S=$(grep "^Diagnostics: solve" $L | tail -1 | awk '{print $3}')
[ -z "$S" ] && { echo "no Diagnostics lines yet"; exit 0; }
echo "== Diagnostics at solve $S (the latest that printed), rank $R:"
grep "^Diagnostics: solve $S rank $R:" $L
grep "^MatrixStats: solve $S rank $R " $L
grep "^Diagnostics: solve $S rank " $L > /tmp/diag_$$.txt
python3 - /tmp/diag_$$.txt "$R" <<'EOF'
import re, sys
import numpy as np
rows = {}
for ln in open(sys.argv[1]):
    m = re.match(r"Diagnostics: solve \d+ rank (\d+):", ln)
    if not m:
        continue
    r = int(m.group(1))
    def num(pat):
        q = re.search(pat, ln)
        if not q:
            return np.nan
        t = q.group(1)
        if re.match(r"^[-+]?\d+\.\d+[-+]\d+$", t):      # Fortran ES with a 3-digit exponent drops the E
            t = re.sub(r"([-+]\d+)$", r"E\1", t)
        v = float(t)
        return np.nan if abs(v) > 1e300 else v          # HUGE: nothing measured (e.g. no ILU factors yet)
    rows[r] = dict(
        slaves=num(r"slaves\s+(-?\d+)"), zero=num(r"zero\s+(\d+)"), neg=num(r"negative\s+(\d+)"),
        dom=num(r"weakest dominance\s+([-+0-9.Ee]+)"), piv=num(r"smallest pivot/diag\s+([-+0-9.Ee]+)"),
        p3=num(r"below 1e-3\s+(\d+)"), p6=num(r"below 1e-6\s+(\d+)"), flip=num(r"sign flips\s+(\d+)"),
        rep=num(r"replaced\s+(\d+)"), nnz=num(r"factor nnz\s+(\d+)"), dz=num(r"thinnest layer \(m\)\s+([-+0-9.Ee]+)"),
        asp=num(r"h/dz\s+([-+0-9.Ee]+)"))
R = int(sys.argv[2]) if sys.argv[2] else None
keys = [("slaves", "periodic slave nodes", 1), ("zero", "zero diagonals", 1), ("neg", "negative diagonals", 1),
        ("dom", "weakest diagonal dominance (small = weak)", -1), ("piv", "smallest ILU pivot/diag (small = bad)", -1),
        ("p3", "pivots below 1e-3", 1), ("p6", "pivots below 1e-6", 1), ("flip", "pivot sign flips", 1),
        ("rep", "near-zero pivots replaced by 1", 1), ("nnz", "ILU factor nonzeros", 1),
        ("dz", "thinnest layer (m) (small = bad)", -1), ("asp", "flattest element h/dz", 1)]
print(f"{len(rows)} ranks; rank {R}'s value, its place among them (1 = worst), and the spread")
for k, name, sign in keys:
    v = np.array([rows[r][k] for r in rows], float)
    ok = np.isfinite(v)
    if not ok.any():
        continue
    order = sorted((r for r in rows if np.isfinite(rows[r][k])), key=lambda r: -sign * rows[r][k])
    mine = rows.get(R, {}).get(k, np.nan) if R is not None else np.nan
    place = order.index(R) + 1 if R in order else -1
    worst = ", ".join(f"{r}:{rows[r][k]:.3g}" for r in order[:4])
    print(f"  {name:45s} rank {R}: {mine:11.4g}  (place {place:4d})   median {np.median(v[ok]):10.4g}   worst {worst}")
EOF
rm -f /tmp/diag_$$.txt
