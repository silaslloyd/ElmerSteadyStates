#!/usr/bin/env python3
"""Where extreme water sheet thicknesses came from: water piled up by melt (mass conserved) or a numerical blow-up
(mass made from nothing). Reads every base VTU output of a job's runs (run directories *_job<JOB>_*, all meshes).

    python3 plots/sheet_blowup.py JOB [JOB ..] [--hw 10] [--tmin T] [--tmax T] [--top 5]

Per output: the largest sheet thickness and where, how many nodes exceed 1 m and --hw m, the largest melt rate.
Every cluster of nodes above --hw (connected by mesh edges) is followed through the outputs of its run (same mesh,
same nodes), and for each the budget test:
  - the "flux region" around it: the nodes the sheet can exchange water with. SheetSolverhwCS moves water only
    through elements whose nodes are all temperate or floating (Sheet Open At Grounding Line); a cold node has
    dh/dt = 0. So the region is the connected set of temperate/floating nodes over such elements;
  - its supply S = sum over its temperate nodes of max(melt, 0) * nodal area (m^3/yr), the most water it can gain;
  - the cluster's volume V = sum h * nodal area, and its growth between outputs dV / dt.
dV/dt > S (beyond a margin) is impossible for a mass-conserving sheet: the water was made by the solve (blow-up).
dV/dt <= S means melt can account for it. Whether the region has an outlet (floating nodes) is shown: a region
without one keeps every drop of its melt. The melt at the cluster's nodes is shown too (a spuriously large melt rate
would pile water up "conservatively").
From each run's elmer.log: the steps whose sheet solve hit its iteration cap, with their times.
Run on the login node: nice -n 19 python3 plots/sheet_blowup.py 32887
"""
import glob
import os
import re
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vtu_frames import cached_pair, output_steps, run_timing  # noqa: E402
from plot_state_3d import vtu_steps  # noqa: E402
from job_frames import start_time  # noqa: E402


def opt(args, name, default, conv=float):
    if name in args:
        k = args.index(name)
        v = conv(args[k + 1])
        del args[k:k + 2]
        return v, args
    return default, args


def mesh_graph(x, y):
    """triangles of the footprint (Delaunay; hull slivers longer than 5 km dropped), nodal areas (m^2)"""
    tri = Delaunay(np.c_[x, y]).simplices
    P = np.c_[x, y][tri]
    e = np.max([np.hypot(*(P[:, a] - P[:, b]).T) for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
    tri = tri[e < 5000.0]
    P = np.c_[x, y][tri]
    a = 0.5 * np.abs((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
                     - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1]))
    area = np.bincount(tri.ravel(), weights=np.repeat(a / 3.0, 3), minlength=len(x))
    return tri, area


def components(n, tri, keep_tri, keep_node):
    """connected components of the nodes keep_node over the edges of the triangles keep_tri; -1 elsewhere"""
    t = tri[keep_tri]
    i = np.r_[t[:, 0], t[:, 1], t[:, 2]]
    j = np.r_[t[:, 1], t[:, 2], t[:, 0]]
    g = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    lab = np.where(keep_node, lab, -1)
    return lab


def log_caps(rundir):
    """(time, iterations) of every step whose sheet solve used the most iterations of the run (the cap), from
    elmer.log, and the cap"""
    log = os.path.join(rundir, "elmer.log")
    if not os.path.exists(log):
        return [], 0
    cap = 0
    m = re.search(r"Nonlinear System Max Iterations\s*=\s*(?:Integer\s*)?(\d+)",
                  _sheet_block(os.path.join(rundir, "run.sif")))
    if m:
        cap = int(m.group(1))
    out, t, n = [], None, 0
    tpat = re.compile(r"MAIN: Time: \d+/\d+:\s+(\S+)")
    # grep picks the two kinds of line out of the (gigabyte) log far faster than a Python loop over every line
    import subprocess
    p = subprocess.Popen(["grep", "-E", "Sheet solver iteration:|MAIN: Time:", log], stdout=subprocess.PIPE,
                         text=True, errors="replace")
    for ln in p.stdout:
        if "Sheet solver iteration:" in ln:
            n = int(ln.split()[-1])
        else:
            if t is not None and cap and n >= cap:
                out.append((t, n))
            mm = tpat.search(ln)
            t = float(mm.group(1)) if mm else None
            n = 0
    p.wait()
    if t is not None and cap and n >= cap:
        out.append((t, n))
    return out, cap


def _sheet_block(sif):
    try:
        s = open(sif).read()
    except OSError:
        return ""
    for b in s.split("\nEnd"):
        if "SheetSolverhw" in b:
            return b
    return ""


def frames_of(rundir, tmin, tmax):
    """[(t, base dict)] of the run's outputs (its first step on the mesh, then every base_t*), absolute times"""
    t0 = start_time(rundir) or 0.0
    every, dt, offset = run_timing(rundir)
    sched = output_steps(rundir)

    def step_of(k):
        if sched:
            return sched[k - 1] if k <= len(sched) else sched[-1] + (k - len(sched)) * every
        return offset + 1 + (k - 1) * every
    files = []
    st = sorted(glob.glob(os.path.join(rundir, "basestart_t*.pvtu")))[:1]
    if st:
        files.append((t0 + dt, st[0], st[0].replace("basestart_t", "surfacestart_t")))
    steps = vtu_steps(rundir)
    for f in steps:
        k = int(re.findall(r"_t(\d+)", os.path.basename(f))[0])
        files.append((t0 + step_of(k) * dt, f, f.replace("base_t", "surface_t")))
    newest = steps[-1] if steps else None
    out = []
    for t, fb, ft in files:
        if (tmin is not None and t < tmin - 1e-9) or (tmax is not None and t > tmax + 1e-9):
            continue
        try:
            b, _ = cached_pair(fb, ft, fb == newest)
        except Exception as e:
            print(f"  {os.path.basename(fb)}: not readable ({e})")
            continue
        if b is None or "hw" not in b:
            continue
        out.append((t, b))
    return out, dt


def main():
    args = sys.argv[1:]
    H, args = opt(args, "--hw", 10.0)
    tmin, args = opt(args, "--tmin", None)
    tmax, args = opt(args, "--tmax", None)
    ntop, args = opt(args, "--top", 5, int)
    jobs = [a for a in args if a.isdigit()]
    if not jobs:
        raise SystemExit(__doc__)
    work = "work/coarse_rect_gl549"
    dirs = sorted(d for j in jobs for d in glob.glob(os.path.join(work, "runs", f"*_job{j}_*")))
    print(f"{len(dirs)} run directories of job(s) {' '.join(jobs)}; clusters: h > {H:g} m")
    for d in dirs:
        frames, dt = frames_of(d, tmin, tmax)
        if not frames:
            continue
        caps, cap = log_caps(d)
        print(f"\n######## {os.path.basename(d)}: {len(frames)} outputs, t {frames[0][0]:g} .. {frames[-1][0]:g}; "
              f"sheet solves at the cap ({cap}): {len(caps)}"
              + (f" at t {', '.join(f'{t:g}' for t, _ in caps[:30])}{' ..' if len(caps) > 30 else ''}" if caps else ""))
        x, y = frames[0][1]["x"].astype(float), frames[0][1]["y"].astype(float)
        tri, area = mesh_graph(x, y)
        n = len(x)
        tracked = {}                                    # node of the cluster's first maximum -> its node set
        prev = None
        nbr = None
        for t, b in frames:
            if len(b["x"]) != n:
                print(f"  t {t:g}: a different node count: skipped")
                continue
            hw = b["hw"].astype(float)
            ct = b.get("ct", np.ones(n)).astype(float)
            gm = b.get("mask", np.ones(n)).astype(float)
            melt = b.get("melt", np.zeros(n)).astype(float)
            temp = ct > 0
            flo = gm < -0.5
            k = int(np.nanargmax(hw))
            print(f"  t {t:9.1f}: max h {hw[k]:10.4g} m at ({x[k] / 1e3:.2f}, {y[k] / 1e3:.2f}) km | nodes h > 1 m "
                  f"{int((hw > 1).sum())}, > {H:g} m {int((hw > H).sum())} | melt max {np.nanmax(melt):.3g}, "
                  f"min {np.nanmin(melt):.3g} m/yr | temperate {int(temp.sum())}, floating {int(flo.sum())} | h < 0 at "
                  f"{int((hw < 0).sum())} nodes (min {np.nanmin(hw):.4g} m, {int(((hw < 0) & temp).sum())} temperate)")
            big = hw > H
            if big.any():
                lab = _big_clusters(n, tri, big)     # big nodes joined by mesh edges between two big nodes
                for c in np.unique(lab[lab >= 0]):
                    nodes = np.where(lab == c)[0]
                    kmax = nodes[np.argmax(hw[nodes])]
                    if not any(np.intersect1d(nodes, v).size for v in tracked.values()):
                        tracked[int(kmax)] = nodes
            # the flux regions: temperate or floating nodes joined by elements whose nodes all are
            ok = temp | flo
            reg = components(n, tri, ok[tri].all(axis=1), ok)
            def supply(kk, reg, melt, temp):
                r = reg[kk]
                if r < 0:
                    return 0.0, None
                rn = np.where(reg == r)[0]
                return float(np.sum(np.clip(melt[rn], 0, None) * area[rn] * temp[rn])), rn
            if nbr is None:
                from scipy.sparse import csr_matrix
                ii = np.r_[tri[:, 0], tri[:, 1], tri[:, 2], tri[:, 1], tri[:, 2], tri[:, 0]]
                jj = np.r_[tri[:, 1], tri[:, 2], tri[:, 0], tri[:, 0], tri[:, 1], tri[:, 2]]
                A = csr_matrix((np.ones(len(ii)), (ii, jj)), shape=(n, n))
                nbr = A
            rows = []
            for k0, nodes in tracked.items():
                V = float(np.sum(hw[nodes] * area[nodes]))
                kk = nodes[np.argmax(hw[nodes])]
                S, rn = supply(kk, reg, melt, temp)
                if rn is not None:
                    rinfo = (f"region {len(rn)} nodes {area[rn].sum() / 1e6:.1f} km2, outlet "
                             f"{'yes' if flo[rn].any() else 'NO'}, supply S {S:.4g} m3/yr")
                else:
                    rinfo = "max node cold: no flux region (dh/dt = 0 there)"
                growth = ""
                if prev is not None:            # the same nodes in the previous output (a cluster new now too)
                    tp, hwp, meltp, tempp, regp = prev
                    Vp = float(np.sum(hwp[nodes] * area[nodes]))
                    Sp, _ = supply(kk, regp, meltp, tempp)
                    rate = (V - Vp) / max(t - tp, 1e-9)
                    Sm = max(S, Sp)
                    verdict = ("IMPOSSIBLE from melt (mass made by the solve)" if rate > 1.5 * Sm + 1e-9
                               else "melt can account for it")
                    growth = (f" | since t {tp:g}: max h {hwp[nodes].max():.4g} -> {hw[kk]:.4g} m, dV/dt {rate:.4g} "
                              f"m3/yr vs S {Sm:.4g}: {verdict}")
                ring = np.setdiff1d(np.unique(np.concatenate([nbr.indices[nbr.indptr[i]:nbr.indptr[i + 1]]
                                                               for i in nodes])), nodes)
                rinfo += (f" | ring {len(ring)} nodes: cold {int((~temp[ring]).sum())}, h {np.min(hw[ring]):.4g}.."
                          f"{np.max(hw[ring]):.4g} m, h < 0 at {int((hw[ring] < 0).sum())}") if len(ring) else ""
                rows.append((hw[kk], f"    cluster @({x[k0] / 1e3:.2f}, {y[k0] / 1e3:.2f}) km, {len(nodes)} nodes "
                             f"{area[nodes].sum() / 1e6:.3f} km2: max h {hw[kk]:.4g} m, V {V:.4g} m3, temperate "
                             f"{int(temp[nodes].sum())}/{len(nodes)}, floating {int(flo[nodes].sum())}, melt there "
                             f"{np.min(melt[nodes]):.3g}..{np.max(melt[nodes]):.3g} m/yr; {rinfo}{growth}"))
            for hm, line in sorted(rows, key=lambda r: -r[0])[:ntop]:
                print(line)
            prev = (t, hw, melt, temp, reg)


def _big_clusters(n, tri, big):
    """clusters of the nodes big: joined by triangle edges whose two ends are big"""
    i = np.r_[tri[:, 0], tri[:, 1], tri[:, 2]]
    j = np.r_[tri[:, 1], tri[:, 2], tri[:, 0]]
    e = big[i] & big[j]
    g = coo_matrix((np.ones(int(e.sum())), (i[e], j[e])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    return np.where(big, lab, -1)


if __name__ == "__main__":
    main()
