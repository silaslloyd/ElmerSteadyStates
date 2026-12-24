#!/usr/bin/env python3
"""Remesh overrides for a RUNNING job (jobs/gmsh_wrapper.sh calls this around gmsh; see there).

The ess driver keeps its remesh options (REMESH_ARGS) in memory for the whole job, but it runs gmsh as a separate
program at every remesh, found on PATH. The wrapper, put in front of the real gmsh on the job's PATH, calls:

    gmsh_override.py pre GEO    before gmsh, in the case directory
        with <work>/remesh_overrides.txt present (flags as REMESH_ARGS, e.g. "--fine-margin 400 --ct-band-km 3";
        # comments, several lines fine): parse the job's own REMESH_ARGS (inherited environment) and then these
        flags (a later flag wins, as on the command line), and redo the size design of this remesh with them: the
        same ess.remesh code the driver runs (a fresh process: the repository's current code), from the same state
        (the driver's output state, written just before) and the same old mesh (ESS_MESH_DB). Its side chain, size
        view (.pos) and .geo replace the driver's (same names), so gmsh meshes the new design. On any error the
        driver's files are put back and gmsh meshes the driver's design. Exit 3: nothing to do (no overrides, not this
        job's case directory).
    gmsh_override.py post GEO   after gmsh succeeded
        the trigger's "Remesh Distance" for the new design: the driver computes it from ITS design (the old options),
        so the trigger would judge the new mesh by the old bands. At every node of the new mesh the distance to the
        nearest node whose designed size is above 1.3 x fine (as ess.remesh.remesh_distance), written to
        <work>/remesh_distance_override.dat ("x y d" per node, header "N fine mesh"): elmer/RemeshTrigger reads it at
        the first step of the next run and uses it where the coordinates match its nodes (all of them, else not at
        all: a file left from another mesh is ignored).
A dry test on the login node (no job involved): ESS_OVERRIDE_FILE=<a flags file> ESS_OVERRIDE_STATE=<a state on mesh
ESS_MESH_DB> with GL_CONFIG, ESS_MESH_DB and REMESH_ARGS set, in the case directory: pre TESTNAME.geo writes TESTNAME.geo,
TESTNAME_size.pos and the side chain there; then gmsh TESTNAME.geo -1 -2 shows the mesh it gives.
Every step is logged to stderr (the job log) and to <work>/remesh_overrides.log.
"""
import argparse
import glob
import logging
import os
import sys
import time


def find_repo(d):
    while d and d != "/":
        if os.path.isfile(os.path.join(d, "ess", "remesh.py")):
            return d
        d = os.path.dirname(d)
    return None


def main():
    mode, geo = sys.argv[1], sys.argv[2]
    case = os.getcwd()
    name = os.path.splitext(os.path.basename(geo))[0]
    repo = find_repo(case)
    if repo is None or not os.environ.get("GL_CONFIG"):
        sys.exit(3)
    sys.path.insert(0, repo)
    from ess.config import load_config
    cfg = load_config(os.path.join(repo, os.environ["GL_CONFIG"]))
    if os.path.realpath(cfg["paths"]["case_dir"]) != os.path.realpath(case):
        sys.exit(3)
    work = cfg["_work"]
    ovf = os.environ.get("ESS_OVERRIDE_FILE") or os.path.join(work, "remesh_overrides.txt")   # (a test: another file)
    logf = open(os.path.join(work, "remesh_overrides.log"), "a")

    def say(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} gmsh override {name}: {msg}"
        print(line, file=sys.stderr, flush=True)
        logf.write(line + "\n")
        logf.flush()
    design = os.path.join(case, f"{name}_override_design.npz")
    import numpy as np
    if mode == "pre":
        if not os.path.exists(ovf):
            sys.exit(3)
        extra = " ".join(ln.split("#")[0] for ln in open(ovf)).split()
        if not extra:
            sys.exit(3)
        base = os.environ.get("REMESH_ARGS", "").split()
        from ess.cli import _add_remesh_args, _remesh_opt, _prev_for
        p = argparse.ArgumentParser(prog="remesh overrides")
        _add_remesh_args(p)
        try:
            args = p.parse_args(base + extra)
        except SystemExit:
            say(f"could not parse {base + extra}: the driver's design kept")
            sys.exit(4)
        src_mesh = os.environ.get("ESS_MESH_DB", "")
        from ess.statefile import load_state
        # the driver's output state: written seconds before this remesh (the newest state of the old mesh)
        cands = [os.environ["ESS_OVERRIDE_STATE"]] if os.environ.get("ESS_OVERRIDE_STATE") else \
                [f for f in glob.glob(os.path.join(work, "*.npz"))
                 if "_before_" not in f and not f.endswith(("_start.npz", "_frame.npz", "_ckpt.npz", "_dtstart.npz"))
                 and time.time() - os.path.getmtime(f) < 3600]
        src, srcf = None, None
        for f in sorted(cands, key=os.path.getmtime, reverse=True):
            try:
                s = load_state(f)
            except Exception:
                continue
            if os.path.basename(str(s.meta.get("mesh_db", ""))) == os.path.basename(src_mesh):
                src, srcf = s, f
                break
        if src is None:
            say(f"no state of mesh {src_mesh} written in the last hour in {work}: the driver's design kept")
            sys.exit(4)
        say(f"overrides {' '.join(extra)} on the job's REMESH_ARGS {' '.join(base)}; from {srcf} on {src_mesh}")
        _prev_for(args, cfg, os.path.basename(src_mesh))
        opt = _remesh_opt(args)
        import ess.remesh as R
        logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="  gmsh override: %(message)s")
        got = {}
        for fn in ("size_field", "size_field_budget"):         # the designed size before the jitter: kept for post
            orig = getattr(R, fn)

            def wrap(src_, x, y, tri, h_res, opt_, _orig=orig):
                h, rep = _orig(src_, x, y, tri, h_res, opt_)
                got.update(x=x, y=y, tri=tri, h=h)
                return h, rep
            setattr(R, fn, wrap)
        mine = sorted(glob.glob(os.path.join(case, f"{name}*")) + glob.glob(os.path.join(case, f"*_side1_{name}.txt")))
        keep = {f: open(f, "rb").read() for f in mine if os.path.isfile(f)}

        class Stop(Exception):
            pass

        def stop(cmd):
            raise Stop()
        try:
            R.remesh(cfg, src, name, os.path.basename(src_mesh), 1, opt, run=stop)
            raise RuntimeError("remesh did not reach gmsh")
        except Stop:
            pass
        except Exception as e:
            for f in set(glob.glob(os.path.join(case, f"{name}*")) + glob.glob(os.path.join(case, f"*_side1_{name}.txt"))) - set(keep):
                if os.path.isfile(f):
                    os.remove(f)
            for f, b in keep.items():
                with open(f, "wb") as g:
                    g.write(b)
            say(f"failed ({type(e).__name__}: {e}): the driver's files put back, its design kept")
            sys.exit(4)
        np.savez(design, x=got["x"], y=got["y"], tri=got["tri"], h=got["h"], fine=float(opt["fine"]))
        say(f"new design written ({name}.geo, {name}_size.pos, side chain); fine {opt['fine']:g} m")
        sys.exit(0)
    if mode == "post":
        if not os.path.exists(design):
            sys.exit(3)
        d = np.load(design)
        from ess.remesh import Locator, remesh_distance
        msh = os.path.join(case, f"{name}.msh")
        xs, ys, ids, tris = read_msh2(msh)
        loc = Locator(d["x"], d["y"], d["tri"])
        nd, w = loc(xs, ys, quiet=True)
        ht = np.sum(w * d["h"][nd], 1)
        _, dist, _ = remesh_distance(xs, ys, tris, float(d["fine"]), 1, h_target=ht)
        out = os.path.join(work, "remesh_distance_override.dat")
        tmp = out + ".part"
        with open(tmp, "w") as f:
            f.write(f"{len(xs)} {float(d['fine']):.6g} {name}\n")
            np.savetxt(f, np.c_[xs, ys, dist], fmt="%.3f %.3f %.3f")
        os.replace(tmp, out)
        os.remove(design)
        say(f"Remesh Distance of the new design for {len(xs)} nodes -> {out} "
            f"({int(np.sum(ht <= 1.3 * float(d['fine'])))} nodes in the fine bands)")
        sys.exit(0)
    sys.exit(3)


def read_msh2(path):
    """nodes (x, y) and triangles (as indices) of a gmsh msh2 file"""
    import numpy as np
    with open(path) as f:
        lines = f.read().split("\n")
    i = lines.index("$Nodes")
    n = int(lines[i + 1])
    a = np.array([ln.split() for ln in lines[i + 2:i + 2 + n]], float)
    ids = a[:, 0].astype(int)
    pos = {k: j for j, k in enumerate(ids)}
    i = lines.index("$Elements")
    m = int(lines[i + 1])
    tri = []
    for ln in lines[i + 2:i + 2 + m]:
        s = ln.split()
        if s[1] == "2":
            nt = int(s[2])
            tri.append([pos[int(v)] for v in s[3 + nt:6 + nt]])
    used = np.unique(np.array(tri, int))
    re = -np.ones(len(ids), int)
    re[used] = np.arange(len(used))
    return a[used, 1], a[used, 2], ids[used], re[np.array(tri, int)]


if __name__ == "__main__":
    main()
