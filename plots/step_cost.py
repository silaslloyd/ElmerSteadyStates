#!/usr/bin/env python3
"""Time per step against mesh size, from a run's Elmer logs: every Elmer run (one per mesh: a remesh starts a new run)
of the jobs listed, its mesh (run.sif's Mesh DB), the mesh's footprint nodes and triangles (case/<mesh>/mesh.header),
and its steps' times: the whole step (every solver's REAL time summed between 'MAIN: Time:' lines, Solver Timing) and
Stokes alone. The first STEPS_SKIP steps of each run (default 2: factorisations, diagnostics) are left out; a run
needs at least 3 steps left to be shown.

    python3 plots/step_cost.py WORK JOB1,JOB2,.. OUT.png [--skip 2] [--title TEXT] [--x nodes|triangles] [--detail 1] [--norm-nodes 1]
           [--jobs2 J1,J2,.. --label2 TEXT] [--its-max N] [--only-run 1] [--no-legend 1]

--detail 1: four panels instead (Stokes s/step and GCR iterations/step vs nodes, linear-solve s per iteration vs the
largest rank's matrix entries, iterations per step along the run; --norm-nodes 1: that last panel divided by the mesh's
footprint nodes, per 100k); --jobs2: a second run in the same panels (open triangles, its own colours; its steps
counted from 0 in the last panel), named --label2. --its-max N: the iteration panels' y axis from 0 to N. --only-run 1: only the iterations-along-the-run panel.

Prints a table (run, job, mesh, nodes, triangles, steps, median step and Stokes seconds) and plots the median with the
25-75 % range as error bars, one colour per job."""
import glob
import os
import re
import sys

import numpy as np


def run_steps(log):
    """per complete step: (whole step REAL s, Stokes REAL s, Stokes GCR iterations, Stokes linear-solve REAL s);
    and the run's MatrixStats (first solve: entries per rank mean, max) when DIAGNOSTICS wrote them"""
    steps, started = [], False
    cur = stokes = its = lin = 0.0
    in_ns, k = False, 0
    nnz = []
    for line in open(log, errors="replace"):
        if "MAIN: Time:" in line:
            if started:
                steps.append((cur, stokes, its, lin))
            started, cur, stokes, its, lin = True, 0.0, 0.0, 0.0, 0.0
            continue
        f = line.split()
        if f and f[0] == "gcr:":
            if in_ns:
                try:
                    k = int(f[1])
                except ValueError:
                    pass
            continue
        if "IncompressibleNSSolver: Nonlinear iteration" in line:
            if in_ns and k:
                its += k
            in_ns, k = True, 0
        elif in_ns and ("ComputeChange" in line or "Solver time" in line or "Linear system time" in line):
            if k:
                its += k
            in_ns, k = False, 0
        if "Linear system time (CPU,REAL) for flow solution" in line:
            try:
                lin += float(f[-2])
            except (ValueError, IndexError):
                pass
        elif "Solver time (CPU,REAL)" in line:
            try:
                v = float(f[-2])
            except (ValueError, IndexError):
                continue
            cur += v
            if "stokes-vec" in line.lower():
                stokes += v
        elif line.startswith("MatrixStats: solve 1 rank") and " local:" in line:
            try:
                nnz.append(int(f[f.index("nnz") + 1]))
            except (ValueError, IndexError):
                pass
    ms = (float(np.mean(nnz)), float(np.max(nnz))) if nnz else (np.nan, np.nan)
    return steps, ms


def mesh_of(rundir):
    sif = os.path.join(rundir, "run.sif")
    if not os.path.exists(sif):
        return None
    m = re.search(r'Mesh DB\s+"([^"]*)"\s+"([^"]+)"', open(sif, errors="replace").read())
    return m.group(2) if m else None


def main(argv):
    args, opts, i = [], {}, 0
    while i < len(argv):
        if argv[i].startswith("--"):
            opts[argv[i][2:]] = argv[i + 1]
            i += 2
        else:
            args.append(argv[i])
            i += 1
    if len(args) != 3:
        raise SystemExit(__doc__)
    work, jobs, out = args[0], args[1].split(","), args[2]
    jobs2 = opts["jobs2"].split(",") if opts.get("jobs2") else []    # a second run (--detail): its own markers
    jobs = jobs + [j for j in jobs2 if j not in jobs]
    skip = int(opts.get("skip", 2))
    xkey = opts.get("x", "nodes")
    rows = []
    for j in jobs:
        for rd in sorted(glob.glob(os.path.join(work, "runs", f"*_job{j}_*/"))):
            log = os.path.join(rd, "elmer.log")
            if not os.path.exists(log):
                continue
            mesh = mesh_of(rd)
            hdr = os.path.join(work, "case", mesh or "-", "mesh.header")
            if not mesh or not os.path.exists(hdr):
                continue
            nn, nt = (int(v) for v in open(hdr).readline().split()[:2])
            st, ms = run_steps(log)
            st = st[skip:]
            if len(st) < 3:
                continue
            a = np.array(st)
            rows.append(dict(run=os.path.basename(rd.rstrip("/")), job=j, mesh=mesh, nodes=nn, tri=nt, n=len(a),
                             step=a[:, 0], stokes=a[:, 1], its=a[:, 2], lin=a[:, 3], nnz_mean=ms[0], nnz_max=ms[1]))
    if not rows:
        raise SystemExit("no runs with enough steps found")
    print(f"{'job':>6s} {'mesh':12s} {'nodes':>7s} {'steps':>5s} {'step s':>7s} {'Stokes s':>8s} {'its/step':>8s} "
          f"{'lin s':>6s} {'s/it':>6s} {'entries/rank max':>16s} {'max/mean':>8s} {'s/it per 1M max':>15s}")
    for r in rows:
        md = {k: np.median(r[k]) for k in ("step", "stokes", "its", "lin")}
        r["sit"] = r["lin"] / np.maximum(r["its"], 1)
        spi = np.median(r["sit"])
        print(f"{r['job']:>6s} {r['mesh']:12s} {r['nodes']:7d} {r['n']:5d} {md['step']:7.1f} {md['stokes']:8.1f} "
              f"{md['its']:8.0f} {md['lin']:6.1f} {spi:6.3f} {r['nnz_max']:16.0f} {r['nnz_max'] / r['nnz_mean']:8.2f} "
              f"{spi / (r['nnz_max'] / 1e6):15.3f}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if opts.get("detail"):
        return detail(rows, jobs, out, opts, plt, jobs2)
    fig, ax = plt.subplots(figsize=(10, 6))
    # one colour per job (tab20: distinct up to 20 jobs; beyond, the marker shape changes as well)
    cols = [plt.cm.tab20(k % 20) for k in range(20)]
    shapes = "oDv^<>"
    for k, j in enumerate(jobs):
        rr = [r for r in rows if r["job"] == j]
        if not rr:
            continue
        x = np.array([r["nodes" if xkey == "nodes" else "tri"] for r in rr]) / 1e3
        for key, mk, fill in (("step", shapes[(k // 20) % len(shapes)], True), ("stokes", "s", False)):
            q = np.array([np.percentile(r[key], [25, 50, 75]) for r in rr])
            c = cols[(k * 2) % 20 if len(jobs) <= 10 else k % 20]
            ax.errorbar(x, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt=mk, color=c,
                        mfc=c if fill else "none", ms=6, capsize=2, lw=1,
                        label=f"{j} {'whole step' if key == 'step' else 'Stokes'}")
    ax.set_xlabel(f"footprint {'nodes' if xkey == 'nodes' else 'triangles'} (thousands)")
    ax.set_ylabel("seconds per step (median; bars 25-75 %)")
    ax.set_ylim(bottom=0)
    ax.set_title(opts.get("title", f"time per step vs mesh size, jobs {','.join(jobs)}"))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


def detail(rows, jobs, out, opts, plt, jobs2=()):
    """four panels: Stokes s/step vs nodes; Stokes GCR its/step vs nodes; s per iteration vs the largest rank's
    entries; its/step along the run (each step, in run order: drift within a mesh = the state, jumps at remeshes =
    the mesh)"""
    cols = [plt.cm.tab10(k % 10) for k in range(10)]
    norm = opts.get("norm-nodes") == "1"
    only_run = opts.get("only-run") == "1"         # just the iterations-along-the-run panel
    if only_run:
        fig, a4 = plt.subplots(1, 1, figsize=(14, 5.5))
        a1 = a2 = a3 = None
        axs = np.array([a4])
    else:
        fig, axs = plt.subplots(2, 2, figsize=(14, 9))
        a1, a2, a3, a4 = axs.ravel()
    cols2 = [plt.cm.Dark2(k % 8) for k in range(8)]
    lab2 = opts.get("label2", "2nd run")
    pos, pos2, k1, k2 = 0, 0, 0, 0
    for j in jobs:
        rr = [r for r in rows if r["job"] == j]
        second = j in jobs2
        if second:                                  # the second run: open triangles, its own colours and step axis
            c, mk, mfc, k2 = cols2[k2 % 8], "^", "none", k2 + 1
        else:
            c, mk, mfc, k1 = cols[k1 % 10], "o", None, k1 + 1
        for i, r in enumerate(rr):
            lab = (f"{j} ({lab2})" if second else j) if i == 0 else None
            if second:
                pos, pos2 = pos2, pos               # the second run's steps counted on their own
            x = r["nodes"] / 1e3
            for ax_, key in (((a1, "stokes"), (a2, "its")) if not only_run else ()):
                q = np.percentile(r[key], [25, 50, 75])
                ax_.errorbar([x], [q[1]], yerr=[[q[1] - q[0]], [q[2] - q[1]]], fmt=mk, color=c, mfc=mfc or c, capsize=2,
                             label=lab)
            if np.isfinite(r["nnz_max"]) and not only_run:
                q = np.percentile(r["sit"], [25, 50, 75])
                a3.errorbar([r["nnz_max"] / 1e6], [q[1]], yerr=[[q[1] - q[0]], [q[2] - q[1]]], fmt=mk, color=c,
                            mfc=mfc or c,
                            capsize=2, label=lab)
            n = len(r["its"])
            y4 = r["its"] / (r["nodes"] / 1e5) if norm else r["its"]
            a4.plot(np.arange(pos, pos + n), y4, "^" if second else ".", color=c, ms=3, mfc="none" if second else c,
                    label=lab)
            if second:                              # the second run's meshes: faint dashed lines, no labels
                a4.axvline(pos - 0.5, color="0.9", lw=0.6, ls="--")
            else:
                a4.axvline(pos - 0.5, color="0.85", lw=0.8)
                a4.text(pos, np.nanmax(y4), f"{r['nodes'] / 1e3:.0f}k", fontsize=6, color=c, va="bottom")
            pos += n
            if second:
                pos, pos2 = pos2, pos
    if not only_run:
        a1.set(xlabel="footprint nodes (thousands)", ylabel="Stokes s per step", title="Stokes time per step")
        a2.set(xlabel="footprint nodes (thousands)", ylabel="Stokes GCR iterations per step", title="Stokes iterations")
    if not only_run:
        a3.set(xlabel="largest rank's matrix entries (millions)", ylabel="linear-solve s per GCR iteration",
           title="cost of one iteration (runs with MatrixStats)")
    a4.set(xlabel="step (runs in order; grey lines: a new mesh, label: its nodes)",
           ylabel="Stokes GCR its per step" + (" per 100k footprint nodes" if norm else ""),
           title="iterations along the run" + (", per 100k footprint nodes" if norm else ""))
    for ax_ in axs.ravel():
        ax_.grid(alpha=0.3)
        ax_.set_ylim(bottom=0)
        if opts.get("no-legend") != "1":
            ax_.legend(fontsize=7)
    if opts.get("its-max"):                     # the iteration panels' y axis capped (points above are cut off)
        for ax_ in ((a2, a4) if not only_run else (a4,)):
            ax_.set_ylim(0, float(opts["its-max"]))
    fig.suptitle(opts.get("title", "Stokes cost breakdown"))
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
