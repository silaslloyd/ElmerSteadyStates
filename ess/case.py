"""
Self-contained case set-up (`ess setup`): mesh and initial conditions for the thermo-coupled flowline.

Writes into the case directory (default <work>/case):
    footprint.geo, footprint.msh, footprint/      gmsh + ElmerGrid mesh (partitioned for n_procs)
    ics/bed.xy, zs.xy, gm.xy, ctmask.xy           tables along x for the sif initial conditions
    ics/ics.lua                                   initial temperature functions (Lua, used by the sif)

Initial geometry: steady shallow-ice profile for linear (n = 1) viscous ice without sliding, for the
accumulation in ess_utils.lua (margin at 0.8 L, where the flux returns to zero), on the linear bed
b = -dbdx (zscale/xscale) x. Beyond the margin a 30 m 'unglaciated' layer (GroundedMask = 0), as in
ElmerStreams. Initial temperature: conduction only, linear in the ice from Tsurf to the bed,
Tb = min(Tsurf + gthf H / k, T0), geothermal gradient in the bedrock. Temperate bed
(ColdTempMask = +1) only under the ice where Tb reaches T0 - 0.01 K; cold (flux condition) everywhere
else, including beyond the margin. This is only a first guess: spin it
up with `ess run`, or go straight to `ess newton`.

Marine ([case] geometry = "marine"): the ElmerStreams Marine_Term initial state, from its
Initialisation/Dimensional_ICs tables (copied to case/marine_ics): an SIA ice sheet on the bed
-96 m .. -224 m (deepening seaward) with its grounding line where the flux matches the accumulation,
an unconfined shelf beyond it to the calving front at L, and the SIA basal temperature. Grounded
(GroundedMask 1) where Zb is within 0.5 m of the bed, floating (-1) elsewhere; temperate bed only under
grounded ice at T0. Also written: ics/zb.xy (the base).
"""
from __future__ import annotations

import logging
import math
import os
import shutil
import subprocess

import numpy as np

log = logging.getLogger("ess")


def eval_lua_parameters(path: str) -> dict:
    """Evaluate a Lua file of `name = expression` lines (as parameters.lua) in Python."""
    v = {}
    with open(path) as f:
        for raw in f:
            line = raw.split("--")[0].strip().rstrip(";").strip()
            if not line or "=" not in line or line.startswith(("function", "if", "print", "local")):
                continue
            k, e = line.split("=", 1)
            k = k.strip()
            if not k.isidentifier():
                continue
            try:
                v[k] = eval(e.replace("^", "**"), {"__builtins__": {}, "math": math}, v)
            except Exception as ex:
                log.warning(f"parameters: cannot evaluate '{line}': {ex}")
    return v


def initial_geometry(P, n=4001, x_end=1.0, edge=30.0):
    """x_end < 1: fixed-margin mode, the domain ends at x_end * L (the margin, 0.8 L), ice everywhere,
    thickness `edge` at the margin."""
    L = P["L"]
    a = P["aDIM"]
    rg = P["rhoi"] * P["gravity"]
    eta = P["viscosity"]
    slope = P["dbdx"] * P["zscale"] / P["xscale"]
    xm = 0.8 * L
    x = np.linspace(0, min(x_end, 1.0) * L, n)
    bed = -slope * x
    # flux of the accumulation (x - 0.4 L) 2a / (-0.4 L): q = 2a (x - x^2 / (0.8 L)), zero at 0 and 0.8 L
    q = lambda s: 2 * a * (s - s * s / (0.8 * L))
    bx = -slope
    # u = H^4:  du/dx = -12 eta q / (rho g) - 4 H^3 b_x, integrated from the margin to the divide
    xs = np.linspace(xm, 0, 40001)
    h = xs[1] - xs[0]
    u = np.zeros(len(xs))
    u[0] = (edge if x_end < 1.0 else 30.0) ** 4

    def f(s, uu):
        return -12 * eta * q(s) / rg - 4 * max(uu, 0.0) ** 0.75 * bx

    for i in range(len(xs) - 1):
        s, uu = xs[i], u[i]
        k1 = f(s, uu)
        k2 = f(s + h / 2, uu + h / 2 * k1)
        k3 = f(s + h / 2, uu + h / 2 * k2)
        k4 = f(s + h, uu + h * k3)
        u[i + 1] = uu + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    H_ice = np.interp(x, xs[::-1], np.maximum(u[::-1], 0) ** 0.25, right=0.0)
    if x_end < 1.0:
        H = np.maximum(H_ice, edge)              # ice everywhere; the end is the margin
        gm = np.ones_like(x)
    else:
        gm = (H_ice > 150).astype(float)
        H = np.where(gm > 0, H_ice, 30.0)
    zs = bed + H
    Ts = P["Tsurf"]
    Tb = np.minimum(Ts + P["gthf"] / P["heatconductivity"] * H, P["T0"])
    ct = np.where((gm > 0) & (Tb >= P["T0"] - 0.01), 1.0, -1.0)     # temperate only under ice
    return dict(x=x, bed=bed, zs=zs, H=H, gm=gm, ct=ct, Tb=Tb, Ts_surf=np.full_like(x, Ts))


def extrapolate_linear(xq, xt, yt, frac=0.2):
    """np.interp inside the table, beyond either end the straight line fitted to the table's last (first) frac of its
    length: a bed keeps its slope instead of going flat"""
    o = np.argsort(xt)
    xt, yt = np.asarray(xt, float)[o], np.asarray(yt, float)[o]
    out = np.interp(xq, xt, yt)
    span = xt[-1] - xt[0]
    hi, lo = xq > xt[-1], xq < xt[0]
    if hi.any():
        k = xt >= xt[-1] - frac * span
        m_, c_ = np.polyfit(xt[k], yt[k], 1)
        out[hi] = yt[-1] + m_ * (xq[hi] - xt[-1])
    if lo.any():
        k = xt <= xt[0] + frac * span
        m_, c_ = np.polyfit(xt[k], yt[k], 1)
        out[lo] = yt[0] + m_ * (xq[lo] - xt[0])
    return out


def marine_geometry(P, icdir, n=8001, rho_tol=0.5, x_max=None):
    """ElmerStreams Marine_Term initial state from its dimensional tables (x in m, values in m / K); x_max > L: the
    tables (they reach 1020 km) out to x_max (a mesh whose front is beyond L: [case] front_km)."""
    L = max(P["L"], x_max or 0.0)
    x = np.linspace(0, L, n)
    tab = lambda f: np.loadtxt(os.path.join(icdir, f))
    at = lambda f: np.interp(x, *tab(f).T)
    # the bed beyond the tables (x_max > 1020 km): the tables' slope continued (np.interp would hold the last value:
    # a flat bed out to the front)
    bed = extrapolate_linear(x, *tab("bed_dim.xy").T)
    zs, zb, Tb = at("zs_dim.xy"), at("zb_dim.xy"), at("Tb_dim.xy")
    zb = np.maximum(zb, bed)
    H = zs - zb
    gm = np.where(zb - bed < rho_tol, 1.0, -1.0)
    Tb = np.where(gm > 0, np.minimum(Tb, P["T0"]), P["T0"])
    ct = np.where((gm > 0) & (Tb >= P["T0"] - 0.01), 1.0, -1.0)
    return dict(x=x, bed=bed, zs=zs, zb=zb, H=H, gm=gm, ct=ct, Tb=Tb, Ts_surf=np.full_like(x, P["Tsurf"]))


def schoof_gl(P, bed, x, friction=10.0, flux_factor=1.7):
    """the stable grounding-line position (m) where the accumulation upstream, a x, equals the grounding-line flux
    of Schoof (2007) for linear viscosity and linear Weertman sliding (n = m = 1),
    q_g = flux_factor sqrt(A (rho_i g)^2 (1 - rho_i/rho_w) / (4 C)) h_g^(5/2), h_g the flotation thickness,
    A = 1 / (2 viscosity), C = friction * fcoeff. flux_factor: the model's flux / Schoof's (~1.7 from the
    ElmerStreams flowline runs: 1 .. 2.4)."""
    rg, r = P["rhoi"] * P["gravity"], P["rhoi"] / P["rhow"]
    K = flux_factor * np.sqrt(1 / (2 * P["viscosity"]) * rg ** 2 * (1 - r) / (4 * friction * P["fcoeff"]))
    f = K * (np.maximum(-bed, 0.0) / r) ** 2.5 - P["aDIM"] * x
    i = np.where((f[:-1] < 0) & (f[1:] >= 0))[0]
    if not len(i):
        raise SystemExit("setup: this bed has no stable grounding line in the domain (Schoof's flux never catches up "
                         "with the accumulation): a steeper bed, or one higher at the divide")
    return float(x[i[0]])


def linear_bed_geometry(P, top, slope, n=8001, friction=10.0, flux_factor=1.7, front_thinning=0.6):
    """marine flowline on the linear bed b(x) = top - slope x (MISMIP-like: above sea level at the divide, deepening
    to the calving front), with a near-steady first guess: the grounding line at Schoof's position (schoof_gl), the
    grounded ice from basal drag = driving stress for the flux a x (sliding only, C = friction * fcoeff), integrated
    upstream from the flotation thickness at the grounding line; the shelf thinning linearly to front_thinning of
    that thickness at the front. All cold (the runs fix the bed mask anyway)."""
    L = P["L"]
    x = np.linspace(0, L, n)
    bed = top - slope * x
    r = P["rhoi"] / P["rhow"]
    rg = P["rhoi"] * P["gravity"]
    C = friction * P["fcoeff"]
    a = P["aDIM"]
    xg = schoof_gl(P, bed, x, friction, flux_factor)
    hg = -np.interp(xg, x, bed) / r
    # dzs/dx = -C a x / (rho g H^2), H = zs - b(x): from (xg, b + hg) to the divide
    xs = np.linspace(xg, 0.0, 20001)
    h = xs[1] - xs[0]
    zs = np.empty(len(xs))
    zs[0] = top - slope * xg + hg
    fz = lambda s_, z_: -C * a * s_ / (rg * max(z_ - (top - slope * s_), 1.0) ** 2)
    for i in range(len(xs) - 1):
        s_, z_ = xs[i], zs[i]
        k1 = fz(s_, z_)
        k2 = fz(s_ + h / 2, z_ + h / 2 * k1)
        k3 = fz(s_ + h / 2, z_ + h / 2 * k2)
        k4 = fz(s_ + h, z_ + h * k3)
        zs[i + 1] = z_ + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    grounded = x <= xg
    zs_g = np.interp(x, xs[::-1], zs[::-1])
    Hs = hg * (1 - (1 - front_thinning) * (x - xg) / (L - xg))          # shelf thickness
    H = np.where(grounded, zs_g - bed, Hs)
    zb = np.where(grounded, bed, -r * H)
    zs_all = zb + H
    gm = np.where(grounded, 1.0, -1.0)
    Ts = P["Tsurf"]
    Tb = np.where(grounded, np.minimum(Ts + P["gthf"] / P["heatconductivity"] * H, P["T0"]), P["T0"])
    ct = -np.ones_like(x)
    log.info(f"setup: linear bed {top:g} m - {slope:g} x (sea level at {top / slope / 1e3:.0f} km, {-bed[-1]:.0f} m "
             f"deep at the front); first guess: grounding line {xg / 1e3:.1f} km (Schoof, flux x {flux_factor:g}, "
             f"fcoeff x {friction:g}), {hg:.0f} m thick there, {H.max():.0f} m at the divide")
    return dict(x=x, bed=bed, zs=zs_all, zb=zb, H=H, gm=gm, ct=ct, Tb=Tb, Ts_surf=np.full_like(x, Ts))


def slab_geometry(P, c, n=2001):
    """[case] geometry = "slab": a parallel-sided slab, uniform in x and y: the bed flat at [case] slab_bed (m,
    default 0) in the model frame, the surface H = [case] slab_thickness (m) above it, everything grounded; the slope
    alpha ([case] slab_slope_deg) is in the gravity vector (ess/elmer.py _slab), not in the geometry, so both
    directions are simply periodic. Initial temperature: conduction only, Tsurf at the surface rising linearly with
    the geothermal gradient to Tb = min(Tsurf + gthf H / k, T0) at the bed; temperate bed (ColdTempMask +1) only
    where that reaches T0 - 0.01 K."""
    Ls = float(c["slab_length_km"]) * 1e3
    x = np.linspace(0, Ls, n)
    H0 = float(c.get("slab_thickness", 1000.0))
    b0 = float(c.get("slab_bed", 0.0))
    bed = np.full_like(x, b0)
    H = np.full_like(x, H0)
    Ts = P["Tsurf"]
    Tb = np.full_like(x, min(Ts + P["gthf"] / P["heatconductivity"] * H0, P["T0"]))
    ct = np.where(Tb >= P["T0"] - 0.01, 1.0, -1.0)
    log.info(f"setup: SLAB {Ls / 1e3:g} x {float(c['width']) / 1e3:g} km, {H0:g} m thick on a flat bed at {b0:g} m, "
             f"slope {float(c.get('slab_slope_deg', 0.1)):g} deg (in gravity), no accumulation; initial bed "
             f"temperature {Tb[0]:.2f} K")
    return dict(x=x, bed=bed, zs=bed + H, zb=bed.copy(), H=H, gm=np.ones_like(x), ct=ct, Tb=Tb,
                Ts_surf=np.full_like(x, Ts))


def slab_geo(L, W, h):
    """gmsh .geo of the slab footprint: the rectangle 0 <= x <= L, 0 <= y <= W, unstructured triangles of size h,
    periodic in both directions (the front x = L node for node the image of the inflow x = 0, side 2 y = W of side 1
    y = 0). Physical groups as mirror_geo: inflow (x = 0) 22, front (x = L) 23, side1 (y = 0) 24, side2 (y = W) 25."""
    return "\n".join([
        "// generated by ess setup ([case] geometry = \"slab\"): a doubly periodic rectangle, see ess/case.py slab_geo",
        "Mesh.Algorithm = 5;", "Mesh.MeshSizeFromPoints = 1;", "Mesh.MeshSizeExtendFromBoundary = 1;",
        "Mesh.MeshSizeFromCurvature = 0;", f"Mesh.MeshSizeMax = {h!r};",
        f"Point(1) = {{0, 0, 0, {h!r}}};", f"Point(2) = {{{L!r}, 0, 0, {h!r}}};",
        f"Point(3) = {{{L!r}, {W!r}, 0, {h!r}}};", f"Point(4) = {{0, {W!r}, 0, {h!r}}};",
        "Line(1) = {1, 2};   // side 1, y = 0", "Line(2) = {2, 3};   // front, x = L",
        "Line(3) = {4, 3};   // side 2, y = W", "Line(4) = {1, 4};   // inflow, x = 0",
        "Curve Loop(1) = {1, 2, -3, -4};", "Plane Surface(100) = {1};",
        f"Periodic Curve {{3}} = {{1}} Translate {{0, {W!r}, 0}};",
        f"Periodic Curve {{2}} = {{4}} Translate {{{L!r}, 0, 0}};",
        "Physical Surface(21) = {100};", "Physical Curve(22) = {4};", "Physical Curve(23) = {2};",
        "Physical Curve(24) = {1};", "Physical Curve(25) = {3};"]) + "\n"


def _lua_array(name, a):
    return f"{name} = {{" + ", ".join(f"{v:.10g}" for v in a) + "}\n"


ICS_LUA = """
-- interpolation on the tables above (x ascending)
function ics_interp(ys, x)
  local n = #ics_x
  if x <= ics_x[1] then return ys[1] end
  if x >= ics_x[n] then return ys[n] end
  local lo, hi = 1, n
  while hi - lo > 1 do
    local mid = math.floor((lo + hi) / 2)
    if ics_x[mid] <= x then lo = mid else hi = mid end
  end
  local t = (x - ics_x[lo]) / (ics_x[hi] - ics_x[lo])
  return ys[lo] + t * (ys[hi] - ys[lo])
end

-- initial temperature; z is the extruded (unmapped) coordinate: bedrock 0..0.5, ice 0.5..1
function Tinit_ice(x, z)
  local zn = (z - 0.5) / 0.5
  if zn < 0 then zn = 0 end
  if zn > 1 then zn = 1 end
  local Tb = ics_interp(ics_Tb, x)
  local Ts = ics_interp(ics_Ts, x)
  return Tb + (Ts - Tb) * zn
end

function Tinit_rock(x, z)
  local d = (0.5 - z) / 0.5 * 10 * zscale
  if d < 0 then d = 0 end
  return ics_interp(ics_Tb, x) + gthf / heatconductivityrock * d
end
"""


def mirror_geo(points, L):
    """gmsh .geo of the marine footprint as case/flowline_marine_gl_mirror.geo.in (unstructured triangles mirrored
    about y = W/2, so the sides y = 0 and y = W are node-for-node periodic; physical groups: inflow 22, front 23,
    side1 24, side2 25), with the element size given at points along x ([case] res_points = [[x_km, size_m], ...]:
    gmsh grades linearly between them; the first point must be at x = 0, the last at the front)."""
    pts = [(float(xk) * 1e3, float(r)) for xk, r in points]
    if abs(pts[0][0]) > 1e-6 or abs(pts[-1][0] - L) > 1.0 or any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
        raise SystemExit(f"[case] res_points must increase in x from 0 to the front ({L / 1e3:g} km): {points}")
    n = len(pts)
    out = ["// generated by ess setup ([case] res_points): mirrored unstructured triangles, see ess/case.py mirror_geo",
           "Mesh.Algorithm = 5;", "Mesh.MeshSizeFromPoints = 1;", "Mesh.MeshSizeExtendFromBoundary = 1;",
           "Mesh.MeshSizeFromCurvature = 0;", "W = {Wmesh};"]
    for i, (x, r) in enumerate(pts):                       # side y = 0: points 1..n
        out.append(f"Point({i + 1}) = {{{x!r}, 0, 0, {r!r}}};")
    for i, (x, r) in enumerate(reversed(pts)):             # mid line y = W/2 from the front back: n+1..2n
        out.append(f"Point({n + i + 1}) = {{{x!r}, W/2, 0, {r!r}}};")
    for i, (x, r) in enumerate(reversed(pts)):             # side y = W from the front back: 2n+1..3n
        out.append(f"Point({2 * n + i + 1}) = {{{x!r}, W, 0, {r!r}}};")
    ln = 0
    def line(a, b):
        nonlocal ln
        ln += 1
        out.append(f"Line({ln}) = {{{a}, {b}}};")
        return ln
    bot = [line(i, i + 1) for i in range(1, n)]            # y = 0
    fr_lo = line(n, n + 1)                                 # front, lower half
    mid = [line(n + i, n + i + 1) for i in range(1, n)]    # mid line, front to divide
    in_lo = line(2 * n, 1)                                 # inflow, lower half
    fr_hi = line(n + 1, 2 * n + 1)                         # front, upper half
    top = [line(2 * n + i, 2 * n + i + 1) for i in range(1, n)]   # y = W, front to divide
    in_hi = line(3 * n, 2 * n)                             # inflow, upper half
    j = lambda v: ", ".join(str(t) for t in v)
    out += [f"Curve Loop(1) = {{{j(bot + [fr_lo] + mid + [in_lo])}}};", "Plane Surface(100) = {1};",
            f"Curve Loop(2) = {{{j([-m for m in reversed(mid)] + [fr_hi] + top + [in_hi])}}};", "Plane Surface(200) = {2};",
            "Periodic Surface {200} = {100} Affine {1, 0, 0, 0, 0, -1, 0, W, 0, 0, 1, 0, 0, 0, 0, 1};",
            "Physical Surface(21) = {100, 200};", f"Physical Curve(22) = {{{in_lo}, {in_hi}}};",
            f"Physical Curve(23) = {{{fr_lo}, {fr_hi}}};", f"Physical Curve(24) = {{{j(bot)}}};",
            f"Physical Curve(25) = {{{j(top)}}};"]
    return "\n".join(out) + "\n"


def structured_y_geo(points, L, ny):
    """gmsh .geo of the marine footprint with STRUCTURED rows across the flow ([case] mesh_across = "structured"):
    the side y = 0 meshed with the element sizes of [case] res_points (as mirror_geo), then extruded across the strip
    in ny layers (triangles), so every node line across the flow has the same x and ny + 1 equally spaced nodes (what
    ess/spanwise.py needs to separate the across-flow modes), and the sides y = 0, W are node-for-node periodic.
    Physical groups as mirror_geo: surface 21, inflow 22, front 23, side1 24, side2 25."""
    pts = [(float(xk) * 1e3, float(r)) for xk, r in points]
    if abs(pts[0][0]) > 1e-6 or abs(pts[-1][0] - L) > 1.0 or any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
        raise SystemExit(f"[case] res_points must increase in x from 0 to the front ({L / 1e3:g} km): {points}")
    n = len(pts)
    e = 1.0                                                 # bounding-box slack (m)
    out = ["// generated by ess setup ([case] res_points, mesh_across = structured): see ess/case.py structured_y_geo",
           "Mesh.MeshSizeFromPoints = 1;", "Mesh.MeshSizeExtendFromBoundary = 1;", "Mesh.MeshSizeFromCurvature = 0;",
           "W = {Wmesh};", f"NY = {int(ny)};", f"L = {L!r};"]
    for i, (x, r) in enumerate(pts):
        out.append(f"Point({i + 1}) = {{{x!r}, 0, 0, {r!r}}};")
    for i in range(1, n):
        out.append(f"Line({i}) = {{{i}, {i + 1}}};")
    out += [f"ex[] = Extrude {{0, W, 0}} {{ Curve{{1:{n - 1}}}; Layers{{NY}}; }};",     # one call: shared lateral lines
            f"Physical Surface(21) = {{Surface In BoundingBox{{{-e}, {-e}, {-e}, L + {e}, W + {e}, {e}}}}};",
            f"Physical Curve(22) = {{Curve In BoundingBox{{{-e}, {-e}, {-e}, {e}, W + {e}, {e}}}}};",
            f"Physical Curve(23) = {{Curve In BoundingBox{{L - {e}, {-e}, {-e}, L + {e}, W + {e}, {e}}}}};",
            f"Physical Curve(24) = {{Curve In BoundingBox{{{-e}, {-e}, {-e}, L + {e}, {e}, {e}}}}};",
            f"Physical Curve(25) = {{Curve In BoundingBox{{{-e}, W - {e}, {-e}, L + {e}, W + {e}, {e}}}}};"]
    return "\n".join(out) + "\n"


def sector_cut_side(rs, hs, r0, r1, A, seed, max_turn_deg=60.0):
    """side 1 of a CUT sector (sector_geo cut_seed): a chain of single element edges from (r0, -A/2) to (r1, -A/2),
    each about the local element size h(r) long, every interior vertex offset across the side by a random amount
    (uniform, at most h/2: as where a random triangle mesh is cut along its edges), no long-range drift (the offsets
    are about the straight side, independent vertex to vertex), the turn between two edges at most max_turn_deg (no
    near-degenerate triangles against the side). Returns the vertices as (r, phi) arrays, r increasing."""
    rng = np.random.default_rng(int(seed))
    hloc = lambda r: float(np.interp(r, rs, hs))
    R, P = [r0], [-A / 2]
    turn = np.radians(max_turn_deg)

    def xy(r, p):
        return np.array([r * np.cos(p), r * np.sin(p)])
    while True:
        r = R[-1]
        h = hloc(r)
        if r1 - r < 1.5 * h:                  # the last edge ends on the outer corner (offset 0)
            R.append(r1); P.append(-A / 2)
            break
        for _ in range(200):
            rn = r + h * rng.uniform(0.75, 1.0)
            off = rng.uniform(-0.5, 0.5) * hloc(rn)
            pn = -A / 2 + off / rn
            if len(R) < 2:
                break
            a, b, c = xy(R[-2], P[-2]), xy(R[-1], P[-1]), xy(rn, pn)
            u, v = b - a, c - b
            ang = np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))
            if ang <= turn:
                break
        R.append(rn); P.append(pn)
    # the last edge too: its turn and length are what they are (one edge); fine for meshing
    return np.array(R), np.array(P)


def sector_geo(points, L, angle_deg, r0, divide_r=None, cut_seed=None, side_file=None):
    """gmsh .geo of an annular SECTOR footprint ([case] sector_angle): r from r0 (a small arc around the divide at the
    centre) to the front L, angle -A/2 .. +A/2 about the x-axis, unstructured triangles mirrored about the x-axis
    (y -> -y), so side 1 (-A/2) and side 2 (+A/2) are node for node the images of each other under the rotation by A
    as well (rotational periodic sides). Element size at radii ([case] res_points = [[r_km, size_m], ...], graded
    linearly between; points inside r0 are dropped, the size at r0 interpolated). Physical groups as mirror_geo:
    inner arc ("inflow", the divide) 22, front 23, side1 24, side2 25.
    cut_seed ([case] sector_cut_seed): NOT mirrored, one unstructured surface, and the two sides not straight: side 1
    a jagged chain of single element edges (sector_cut_side: as if a random mesh had been cut along its edges), side 2
    the same chain rotated by A, so no straight line of aligned edges anywhere (centre line or seams). side_file: its
    vertices (r, phi) are written there (sector_partition maps the sector by them)."""
    if cut_seed is not None:
        return _sector_cut_geo(points, L, angle_deg, r0, divide_r, int(cut_seed), side_file)
    pts = [(float(xk) * 1e3, float(r)) for xk, r in points]
    if abs(pts[-1][0] - L) > 1.0 or any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
        raise SystemExit(f"[case] res_points must increase in r up to the front ({L / 1e3:g} km): {points}")
    if divide_r:          # INVERTED sector: the divide the outer arc at divide_r, the front the inner one at divide_r - L;
        # res_points are along the distance from the divide s = divide_r - r
        r0 = divide_r - L
        pts = sorted((divide_r - sd, h) for sd, h in pts)
    rs, hs = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    Lr = divide_r if divide_r else L          # the outer radius
    A = np.radians(float(angle_deg))
    # near the divide the sector is narrower than the requested size: there at most half the local width (r A / 2),
    # so the triangles stay well shaped (extra size points out to where the requested size is the smaller one)
    size = lambda r: float(min(np.interp(r, rs, hs), max(r * A / 2, 50.0)))
    extra, r = [], r0
    while r * A / 2 < np.interp(r, rs, hs) and r < Lr:
        extra.append(r)
        r *= 1.3
    radii = sorted(set([float(v) for v in extra] + [float(r_) for r_ in rs if r_ > r0 + 1.0] + [float(r0)]))
    radii = [v for k, v in enumerate(radii) if k == 0 or v - radii[k - 1] > 1.0]
    pts = [(v, size(v)) for v in radii]
    n = len(pts)
    out = ["// generated by ess setup ([case] sector_angle): an annular sector, mirrored unstructured triangles, "
           "see ess/case.py sector_geo",
           "Mesh.Algorithm = 5;", "Mesh.MeshSizeFromPoints = 1;", "Mesh.MeshSizeExtendFromBoundary = 1;",
           "Mesh.MeshSizeFromCurvature = 0;", f"Point(1000) = {{0, 0, 0, {pts[0][1]!r}}};   // the centre"]
    c, s = np.cos(A / 2), np.sin(A / 2)
    for i, (r, h) in enumerate(pts):                       # side 1 (-A/2): points 1..n, inner -> front
        out.append(f"Point({i + 1}) = {{{float(r * c)!r}, {float(-r * s)!r}, 0, {h!r}}};")
    for i, (r, h) in enumerate(reversed(pts)):             # centre line (y = 0), front -> inner: n+1..2n
        out.append(f"Point({n + i + 1}) = {{{float(r)!r}, 0, 0, {h!r}}};")
    for i, (r, h) in enumerate(reversed(pts)):             # side 2 (+A/2), front -> inner: 2n+1..3n
        out.append(f"Point({2 * n + i + 1}) = {{{float(r * c)!r}, {float(r * s)!r}, 0, {h!r}}};")
    ln = 0

    def line(a, b, arc=False):
        nonlocal ln
        ln += 1
        out.append(f"Circle({ln}) = {{{a}, 1000, {b}}};" if arc else f"Line({ln}) = {{{a}, {b}}};")
        return ln
    bot = [line(i, i + 1) for i in range(1, n)]            # side 1
    fr_lo = line(n, n + 1, arc=True)                       # front, lower half
    mid = [line(n + i, n + i + 1) for i in range(1, n)]    # centre line, front to inner
    in_lo = line(2 * n, 1, arc=True)                       # inner arc, lower half
    fr_hi = line(n + 1, 2 * n + 1, arc=True)               # front, upper half
    top = [line(2 * n + i, 2 * n + i + 1) for i in range(1, n)]   # side 2, front to inner
    in_hi = line(3 * n, 2 * n, arc=True)                   # inner arc, upper half
    j = lambda v: ", ".join(str(t) for t in v)
    inner, outer = (in_lo, in_hi), (fr_lo, fr_hi)
    divide, front = (outer, inner) if divide_r else (inner, outer)
    out += [f"Curve Loop(1) = {{{j(bot + [fr_lo] + mid + [in_lo])}}};", "Plane Surface(100) = {1};",
            f"Curve Loop(2) = {{{j([-m for m in reversed(mid)] + [fr_hi] + top + [in_hi])}}};", "Plane Surface(200) = {2};",
            "Periodic Surface {200} = {100} Affine {1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};",
            "Physical Surface(21) = {100, 200};", f"Physical Curve(22) = {{{j(divide)}}};",
            f"Physical Curve(23) = {{{j(front)}}};", f"Physical Curve(24) = {{{j(bot)}}};",
            f"Physical Curve(25) = {{{j(top)}}};"]
    return "\n".join(out) + "\n"


def _sector_cut_geo(points, L, angle_deg, r0, divide_r, seed, side_file):
    """sector_geo with cut_seed: see there"""
    pts = [(float(xk) * 1e3, float(r)) for xk, r in points]
    if abs(pts[-1][0] - L) > 1.0 or any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
        raise SystemExit(f"[case] res_points must increase in r up to the front ({L / 1e3:g} km): {points}")
    if divide_r:
        r0 = divide_r - L
        pts = sorted((divide_r - sd, h) for sd, h in pts)
    rs, hs = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    r1 = divide_r if divide_r else L
    A = np.radians(float(angle_deg))
    # the local size: as sector_geo, at most half the local width
    hfun = lambda r: float(min(np.interp(r, rs, hs), max(r * A / 2, 50.0)))
    rr = np.linspace(r0, r1, 2000)
    hh = np.array([hfun(v) for v in rr])
    R, P = sector_cut_side(rr, hh, r0, r1, A, seed)
    if np.any(np.abs(P + A / 2) * R > 0.45 * R * A):
        raise SystemExit("sector cut: the side's offsets reach across the sector (too narrow for the element size)")
    if side_file:
        np.savetxt(side_file, np.c_[R, P], fmt="%.17g", header=f"sector cut side 1 (r m, phi rad), seed {seed}, "
                   f"angle {float(angle_deg)!r} deg; side 2 = side 1 rotated by the angle")
    n = len(R)
    out = [f"// generated by ess setup ([case] sector_angle, sector_cut_seed = {seed}): an annular sector, unstructured "
           "triangles (not mirrored), jagged periodic sides (one element edge per segment), see ess/case.py sector_geo",
           "Mesh.Algorithm = 5;", "Mesh.MeshSizeFromPoints = 1;", "Mesh.MeshSizeExtendFromBoundary = 1;",
           "Mesh.MeshSizeFromCurvature = 0;", f"Point(100000) = {{0, 0, 0, {hfun(r0)!r}}};   // the centre"]
    for k in range(n):                                   # side 1: points 1..n (inner -> outer)
        h = hfun(R[k])
        out.append(f"Point({k + 1}) = {{{float(R[k] * np.cos(P[k]))!r}, {float(R[k] * np.sin(P[k]))!r}, 0, {h!r}}};")
    for k in range(n):                                   # side 2 = side 1 rotated by A: n+1..2n
        h = hfun(R[k])
        out.append(f"Point({n + k + 1}) = {{{float(R[k] * np.cos(P[k] + A))!r}, "
                   f"{float(R[k] * np.sin(P[k] + A))!r}, 0, {h!r}}};")
    s1 = list(range(1, n))                               # Line k: side 1 edge k -> k+1
    s2 = list(range(n, 2 * n - 1))                       # Line n-1+k: side 2 edge k -> k+1
    for k in range(n - 1):
        out.append(f"Line({k + 1}) = {{{k + 1}, {k + 2}}};")
    for k in range(n - 1):
        out.append(f"Line({n + k}) = {{{n + k + 1}, {n + k + 2}}};")
    a_in, a_out = 2 * n - 1, 2 * n                       # the arcs: inner (r0) side1 -> side2, outer side1 -> side2
    out.append(f"Circle({a_in}) = {{1, 100000, {n + 1}}};")
    out.append(f"Circle({a_out}) = {{{n}, 100000, {2 * n}}};")
    j = lambda v: ", ".join(str(t) for t in v)
    loop = s1 + [a_out] + [-l for l in reversed(s2)] + [-a_in]
    divide, front = ((a_out,), (a_in,)) if divide_r else ((a_in,), (a_out,))
    out += [f"Transfinite Curve {{{j(s1 + s2)}}} = 2;     // one element edge per side segment",
            f"Curve Loop(1) = {{{j(loop)}}};", "Plane Surface(100) = {1};",
            f"Periodic Curve {{{j(s2)}}} = {{{j(s1)}}} Rotate {{{{0, 0, 1}}, {{0, 0, 0}}, {float(A)!r}}};",
            "Physical Surface(21) = {100};", f"Physical Curve(22) = {{{j(divide)}}};",
            f"Physical Curve(23) = {{{j(front)}}};", f"Physical Curve(24) = {{{j(s1)}}};",
            f"Physical Curve(25) = {{{j(s2)}}};"]
    log.info(f"setup: CUT sector sides (seed {seed}): {n - 1} element edges per side, offsets across the side up to "
             f"{float(np.max(np.abs(P + A / 2) * R)) / 1e3:.2f} km")
    return "\n".join(out) + "\n"


def strip_cut_geo(points, L, W, seed, side_file=None, max_turn_deg=60.0):
    """A periodic strip 0 <= x <= L (the divide at x = 0, the front at L), its sides CUT as a cut sector's (the sector
    of infinite radius): side 1 a chain of single element edges along y = 0, each about the local size h(x) long
    ([case] res_points along x), every interior vertex offset across by a random amount (uniform, at most h/2, no drift:
    rough but straight on the whole), the turn between two edges at most max_turn_deg; side 2 = side 1 translated by W
    (node for node periodic). Unstructured triangles (Delaunay), not mirrored. Physical groups as mirror_geo."""
    pts = [(float(xk) * 1e3, float(r)) for xk, r in points]
    if abs(pts[0][0]) > 1e-6 or abs(pts[-1][0] - L) > 1.0 or any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
        raise SystemExit(f"[case] res_points must increase in x from 0 to the front ({L / 1e3:g} km): {points}")
    xs, hs = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    hloc = lambda x: float(np.interp(x, xs, hs))
    rng = np.random.default_rng(int(seed))
    X, Y = [0.0], [0.0]
    turn = np.radians(max_turn_deg)
    while True:
        x = X[-1]
        h = hloc(x)
        if L - x < 1.5 * h:                   # the last edge ends on the front corner (offset 0)
            X.append(L); Y.append(0.0)
            break
        for _ in range(200):
            xn = x + h * rng.uniform(0.75, 1.0)
            yn = rng.uniform(-0.5, 0.5) * hloc(xn)
            if len(X) < 2:
                break
            u = np.array([X[-1] - X[-2], Y[-1] - Y[-2]])
            v = np.array([xn - X[-1], yn - Y[-1]])
            if np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)) <= turn:
                break
        X.append(xn); Y.append(yn)
    X, Y = np.array(X), np.array(Y)
    if np.max(np.abs(Y)) > 0.45 * W:
        raise SystemExit("strip cut: the side's offsets reach across the strip (too narrow for the element size)")
    if side_file:
        np.savetxt(side_file, np.c_[X, Y], fmt="%.17g", header=f"strip cut side 1 (x, y m), seed {seed}, width "
                   f"{W!r} m; side 2 = side 1 translated by the width")
    n = len(X)
    out = [f"// generated by ess setup ([case] strip_cut_seed = {seed}): a periodic strip, unstructured triangles (not "
           "mirrored), jagged periodic sides (one element edge per segment), see ess/case.py strip_cut_geo",
           "Mesh.Algorithm = 5;", "Mesh.MeshSizeFromPoints = 1;", "Mesh.MeshSizeExtendFromBoundary = 1;",
           "Mesh.MeshSizeFromCurvature = 0;"]
    for k in range(n):                                   # side 1: points 1..n (divide -> front)
        out.append(f"Point({k + 1}) = {{{float(X[k])!r}, {float(Y[k])!r}, 0, {hloc(X[k])!r}}};")
    for k in range(n):                                   # side 2 = side 1 + (0, W): n+1..2n
        out.append(f"Point({n + k + 1}) = {{{float(X[k])!r}, {float(Y[k] + W)!r}, 0, {hloc(X[k])!r}}};")
    s1, s2 = list(range(1, n)), list(range(n, 2 * n - 1))
    for k in range(n - 1):
        out.append(f"Line({k + 1}) = {{{k + 1}, {k + 2}}};")
    for k in range(n - 1):
        out.append(f"Line({n + k}) = {{{n + k + 1}, {n + k + 2}}};")
    a_in, a_fr = 2 * n - 1, 2 * n
    out += [f"Line({a_in}) = {{1, {n + 1}}};", f"Line({a_fr}) = {{{n}, {2 * n}}};"]
    j = lambda v: ", ".join(str(t) for t in v)
    loop = s1 + [a_fr] + [-l for l in reversed(s2)] + [-a_in]
    out += [f"Transfinite Curve {{{j(s1 + s2)}}} = 2;     // one element edge per side segment",
            f"Curve Loop(1) = {{{j(loop)}}};", "Plane Surface(100) = {1};",
            f"Periodic Curve {{{j(s2)}}} = {{{j(s1)}}} Translate {{0, {float(W)!r}, 0}};",
            "Physical Surface(21) = {100};", f"Physical Curve(22) = {{{a_in}}};",
            f"Physical Curve(23) = {{{a_fr}}};", f"Physical Curve(24) = {{{j(s1)}}};",
            f"Physical Curve(25) = {{{j(s2)}}};"]
    log.info(f"setup: CUT strip sides (seed {seed}): {n - 1} element edges per side, offsets across the side up to "
             f"{float(np.max(np.abs(Y))) / 1e3:.2f} km")
    return "\n".join(out) + "\n"


def _work_weights():
    """ESS_PARTITION_WORK=1 (jobs PARTITION_WORK=1): ElmerGrid -metisper with -metisperwork (elmer/patches/
    06-elmergrid-work-weights.patch): each element weighted by its share of the matrix entries, so the ranks on the
    periodic seam (rows coupled to both sides' neighbours) get fewer elements. Unweighted, the seam ranks of job 32856
    had ~2x the entries per row and ~1.5x the rows (3x the work per Krylov iteration)."""
    if os.environ.get("ESS_PARTITION_WORK") != "1":
        return []
    f = os.environ.get("ESS_PARTITION_SEAM")      # jobs PARTITION_SEAM=F: the seam coupling's weight (default 1)
    return ["-metisperwork"] + (["-metisperseam", str(float(f))] if f else [])


def sector_partition(case, mesh_db, n, angle_deg, front, elmergrid="ElmerGrid", metisper=True, msh="footprint.msh",
                     side_file=None, strip_width=None):
    """partitioning.<n> of a sector footprint (sector_geo) in case/mesh_db, every periodic pair in one partition.
    metisper: ElmerGrid -periodic -metisper on a copy of the 2D mesh mapped to (r, (theta + A/2) front), on which the
    rotational periodic sides are translational (y' = 0 and y' = A front), then the partition files given back the
    true coordinates (by node id); else strips in x (-partition n 1 1: a pair has one x).
    strip_width W: a CUT strip (strip_cut_geo; the sector of infinite radius): the map (x, y - side 1's y at x), its
    side vertices exactly on y' = 0 and y' = W (side_file: side 1 as (x, y))."""
    tmp = f"fp_map{n}"
    shutil.rmtree(os.path.join(case, tmp), ignore_errors=True)
    _run([elmergrid, "14", "2", msh, "-autoclean", "-out", tmp], case)     # msh, side_file: a remeshed footprint
    d = os.path.join(case, tmp)
    nodes = os.path.join(d, "mesh.nodes")
    true = {}
    if metisper and strip_width:
        Xs, Ys = np.loadtxt(side_file, ndmin=2).T
        Wd = float(strip_width)

        def ymap(x, y):
            k = int(np.argmin(np.abs(Xs - x)))
            if abs(Xs[k] - x) < 0.01:                  # a side vertex (or its image: translated by W)
                if abs(y - Ys[k]) < 1e-6:
                    return 0.0
                if abs(y - Ys[k] - Wd) < 1e-6:
                    return Wd
            v = y - np.interp(x, Xs, Ys)
            return float(min(max(v, 0.01 * Wd), 0.99 * Wd))
        xmap = lambda x, y: x
    elif metisper:
        xmap = lambda x, y: np.hypot(x, y)
        A = np.radians(float(angle_deg))
        side = side_file or os.path.join(case, "sector_side1.txt")
        if os.path.exists(side):          # a CUT sector (jagged sides): the angle from side 1 at the node's radius,
            # so both sides map to straight lines y' = 0 and y' = A front (their vertices exactly; the interior
            # kept strictly between, ElmerGrid pairs the nodes on the two extreme lines)
            Rs, Ps = np.loadtxt(side, ndmin=2).T
            Y = A * front

            def ymap(x, y):
                r = np.hypot(x, y)
                k = int(np.argmin(np.abs(Rs - r)))
                if abs(Rs[k] - r) < 0.01:              # a side vertex (or its image: rotated by A)
                    d = np.arctan2(y, x) - Ps[k]
                    if abs(d) < 1e-9:
                        return 0.0
                    if abs(d - A) < 1e-9:
                        return Y
                v = (np.arctan2(y, x) - np.interp(r, Rs, Ps)) * front
                return float(min(max(v, 0.01 * Y), 0.99 * Y))
        else:
            ymap = lambda x, y: (np.arctan2(y, x) + A / 2) * front
    if metisper:
        out = []
        for line in open(nodes):
            f = line.split()
            x, y = float(f[2]), float(f[3])
            true[f[0]] = f[2:]
            out.append(f"{f[0]} {f[1]} {xmap(x, y)!r} {ymap(x, y)!r} {f[4]}\n")
        open(nodes, "w").writelines(out)
        _run([elmergrid, "2", "2", tmp, "-periodic", "0", "1", "0", "-metisper", str(n)] + _work_weights(), case)
    else:
        _run([elmergrid, "2", "2", tmp, "-partition", str(n), "1", "1"], case)
    part = os.path.join(d, f"partitioning.{n}")
    if not os.path.isdir(part):
        raise SystemExit(f"sector partition: ElmerGrid made no {part}")
    if true:                                  # the true coordinates back into the partition files
        for fn in os.listdir(part):
            if fn.endswith(".nodes"):
                pf = os.path.join(part, fn)
                lines = []
                for line in open(pf):
                    f = line.split()
                    lines.append(" ".join(f[:2] + true[f[0]]) + "\n")
                open(pf, "w").writelines(lines)
    dst = os.path.join(case, mesh_db, f"partitioning.{n}")
    shutil.rmtree(dst, ignore_errors=True)
    shutil.move(part, dst)
    shutil.rmtree(d, ignore_errors=True)
    log.info(f"setup: {'strip' if strip_width else 'sector'} partitioning.{n} "
             f"({'METIS on the straightened map' if metisper else 'strips in x'})")


def write_ics(g, icdir):
    os.makedirs(icdir, exist_ok=True)
    for name, key in [("bed", "bed"), ("zs", "zs"), ("gm", "gm"), ("ctmask", "ct")] + ([("zb", "zb")] if "zb" in g else []):
        np.savetxt(os.path.join(icdir, f"{name}.xy"), np.column_stack([g["x"], g[key]]), fmt="%.10g")
    # coarser tables for Lua
    k = max(1, len(g["x"]) // 800)
    with open(os.path.join(icdir, "ics.lua"), "w") as f:
        f.write("-- generated by ess setup\n")
        f.write(_lua_array("ics_x", g["x"][::k]))
        f.write(_lua_array("ics_Tb", g["Tb"][::k]))
        f.write(_lua_array("ics_Ts", g["Ts_surf"][::k]))
        f.write(ICS_LUA)


def _run(cmd, cwd):
    log.info("setup: " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        raise SystemExit(f"setup: command failed ({r.returncode}): {' '.join(cmd)}\n{r.stdout[-3000:]}")
    return r.stdout


def setup_case(cfg, mesh=True):
    case = cfg["paths"]["case_dir"]
    os.makedirs(case, exist_ok=True)
    params = cfg["_path"](cfg.get("case", {}).get("parameters", "case/parameters.lua"))
    shutil.copy(params, os.path.join(case, "parameters.lua"))
    P = eval_lua_parameters(params)
    pname = cfg["parameter"]["name"]
    if pname in P and "value" in cfg["parameter"]:
        P[pname] = float(cfg["parameter"]["value"])
    c = cfg.get("case", {})
    x_end = float(c.get("x_end", 1.0))
    slab = c.get("geometry", "land") == "slab"
    marine = c.get("geometry", "land") == "marine" or slab
    if slab:                                  # a parallel-sided, doubly periodic slab (slab_geometry, slab_geo)
        for k in ("slab_length_km", "width", "slab_res"):
            if k not in c:
                raise SystemExit(f"[case] geometry = slab needs [case] {k}")
        if not c.get("periodic_sides", False):
            raise SystemExit("[case] geometry = slab: periodic_sides = true (the slab is periodic in x and y)")
        g = slab_geometry(P, c)
    elif marine and "bed_slope" in c:           # a linear bed of its own (MISMIP-like) instead of ElmerStreams' tables
        g = linear_bed_geometry(P, float(c.get("bed_top", 0.0)), float(c["bed_slope"]),
                                friction=float(c.get("ic_friction", 10.0)),
                                flux_factor=float(c.get("ic_flux_factor", 1.7)))
    elif marine:
        g = marine_geometry(P, cfg["_path"](c.get("marine_ics", "case/marine_ics")),
                            x_max=float(c["front_km"]) * 1e3 if "front_km" in c else None)
    else:
        g = initial_geometry(P, x_end=x_end, edge=float(c.get("edge_thickness", 30.0)))
    write_ics(g, os.path.join(case, "ics"))
    xm = g["x"][g["gm"] > 0].max()
    if not slab: log.info(f"setup: L = {P['L'] / 1e3:.1f} km, {'grounding line' if marine else 'margin'} at {xm / 1e3:.1f} km, "
             f"max thickness {g['H'].max():.0f} m, "
             + (f"front thickness {g['H'][-1]:.0f} m, " if marine else "")
             + f"bed temperature {g['Tb'][g['gm'] > 0].min():.2f}..{g['Tb'][g['gm'] > 0].max():.2f} K, "
             f"cold-bed fraction {np.mean(g['ct'][g['gm'] > 0] < 0):.2f}")
    P["GLx"] = float(xm)
    if "gl_from_state" in c:                  # refine around the grounding line of this state (another mesh is fine)
        from .masks import _on
        from .statefile import find_name, load_state
        st = load_state(cfg["_path"](c["gl_from_state"]))
        g_, m_ = st.frozen[find_name(st.frozen, "GroundedMask")]
        x_ = _on(*st.diag[find_name(st.diag, "coordinate 1")], g_)
        P["GLx"] = float(x_[m_ > -0.5].max())
        log.info(f"setup: mesh refined around the grounding line of {c['gl_from_state']}: x = {P['GLx'] / 1e3:.2f} km")
    elif "gl_x_km" in c:                      # refine around this grounding line instead of the initial one
        P["GLx"] = float(c["gl_x_km"]) * 1e3
        log.info(f"setup: mesh refined around x = {P['GLx'] / 1e3:.2f} km ([case] gl_x_km)")
    P["FineRes"] = float(c.get("fine_res", P.get("MarginRes", 1000.0)))       # flowline_marine_gl.geo.in
    P["FineHalf"] = float(c.get("fine_half_width", 10e3))
    geo_name = cfg.get("case", {}).get("geo", "case/flowline.geo.in")
    # [case] front_km (marine): the mesh ends at this x (a calving front with sea pressure there) instead of at L;
    # the geometry and initial conditions are the full domain's, so states carry over (`ess transfer`)
    Lgeo = float(c["front_km"]) * 1e3 if "front_km" in c else P["L"]
    if slab:
        Lgeo = float(c["slab_length_km"]) * 1e3
    if Lgeo != P["L"] and not slab:
        log.info(f"setup: the mesh ends at {Lgeo / 1e3:g} km ([case] front_km; L = {P['L'] / 1e3:g} km)")
    if "flowline_marine_gl" in geo_name:      # its points must stay in order along x, or gmsh folds the mesh
        gl, df, res = P["GLx"], P["FineHalf"], P.get("MarginRes", 1000.0)
        # the downstream ends pulled back from the calving front when they would reach it (a grounding line near
        # the front: the fine band runs up to it); unchanged otherwise
        P["Xa"], P["Xb"] = gl - gl / 6, gl - df
        P["Xd"] = min(gl + gl / 16, Lgeo - res)
        P["Xc"] = min(gl + df, P["Xd"] - res)
        if "fine_band_km" in c:              # [case] fine_band_km = [x0, x1]: the fine band given directly
            b0, b1 = (float(v) * 1e3 for v in c["fine_band_km"])
            P["Xb"], P["Xc"] = b0, b1
            P["Xa"] = min(gl - gl / 6, b0 - 20e3)
            P["Xd"] = min(max(gl + gl / 16, b1 + 20e3), Lgeo - res)
        if not (0 < P["Xa"] < P["Xb"] < P["Xc"] < P["Xd"] < Lgeo):
            raise SystemExit(f"setup: fine_half_width {df / 1e3:g} km does not fit {geo_name} around GL = "
                             f"{gl / 1e3:.1f} km: the points {P['Xa'] / 1e3:.1f}, {P['Xb'] / 1e3:.1f}, "
                             f"{P['Xc'] / 1e3:.1f}, {P['Xd'] / 1e3:.1f} km must increase (GL - GL/6, GL - df, GL + df, "
                             f"GL + GL/16), or the mesh folds over itself")
        if P["Xc"] < gl + df:
            log.info(f"setup: the fine band ends at {P['Xc'] / 1e3:.1f} km, {(Lgeo - P['Xc']) / 1e3:.1f} km before "
                     f"the calving front")
    if not mesh:
        return g
    sector = c.get("sector_angle")             # [case] sector_angle (degrees): an annular sector, see sector_geo
    if sector:
        if "res_points" not in c:
            raise SystemExit("[case] sector_angle needs res_points (element sizes along r)")
        dr = float(c["sector_divide_km"]) * 1e3 if c.get("sector_divide_km") else None
        side_file = os.path.join(case, "sector_side1.txt")
        if os.path.exists(side_file):
            os.remove(side_file)
        geo = sector_geo(c["res_points"], Lgeo, float(sector), float(c.get("sector_r0_km", 15.0)) * 1e3, dr,
                         cut_seed=c.get("sector_cut_seed"), side_file=side_file)
        if dr:
            log.info(f"setup: INVERTED sector of {float(sector):g} deg, divide arc r = {dr / 1e3:g} km "
                     f"({np.radians(float(sector)) * dr / 1e3:.1f} km long), front arc r = {(dr - Lgeo) / 1e3:g} km "
                     f"({np.radians(float(sector)) * (dr - Lgeo) / 1e3:.1f} km)")
        else:
            log.info(f"setup: sector of {float(sector):g} deg, r {float(c.get('sector_r0_km', 15.0)):g} .. "
                     f"{Lgeo / 1e3:g} km (front arc {np.radians(float(sector)) * Lgeo / 1e3:.1f} km)")
    elif slab:
        geo = slab_geo(Lgeo, float(c["width"]), float(c["slab_res"]))
        log.info(f"setup: slab footprint {Lgeo / 1e3:g} x {float(c['width']) / 1e3:g} km, {float(c['slab_res']):g} m "
                 "triangles, periodic in x and y")
    elif "res_points" in c and c.get("strip_cut_seed") is not None:   # a CUT strip: jagged straight-ish sides
        side_file = os.path.join(case, f"strip_side1_{cfg['elmer'].get('mesh_db', 'footprint')}.txt")
        geo = strip_cut_geo(c["res_points"], Lgeo, float(c["width"]), int(c["strip_cut_seed"]), side_file)
    elif "res_points" in c and c.get("mesh_across") == "structured":   # rows across the flow (spanwise stability)
        geo = structured_y_geo(c["res_points"], Lgeo, int(c.get("y_elements", 1)))
        log.info(f"setup: structured across the flow: {int(c.get('y_elements', 1))} rows of "
                 f"{float(c['width']) / max(int(c.get('y_elements', 1)), 1):g} m")
    elif "res_points" in c:                   # [case] res_points: the mirrored triangle footprint from size points
        geo = mirror_geo(c["res_points"], Lgeo)
    else:
        geo = open(cfg["_path"](cfg.get("case", {}).get("geo", "case/flowline.geo.in"))).read()
    P["Lend"] = min(x_end, 1.0) * P["L"]
    if "width" in c:                          # m, width of the strip across the flow
        P["Wmesh"] = float(c["width"])
    ny = int(c.get("y_elements", 1))          # elements across the flow
    geo = geo.replace("{YElements}", str(ny))
    for k in ("L", "Lend", "Wmesh", "BoundaryRes", "MarginRes", "GLx", "FineRes", "FineHalf", "Xa", "Xb", "Xc", "Xd"):
        if "{" + k + "}" in geo:
            geo = geo.replace("{" + k + "}", repr(float(Lgeo if k == "L" else P[k])))
    if ny > 1:
        log.info(f"setup: {ny} elements across a width of {P['Wmesh'] / 1e3:g} km")
    with open(os.path.join(case, "footprint.geo"), "w") as f:
        f.write(geo)
    _run([c.get("gmsh", "gmsh"), "footprint.geo", "-1", "-2", "-format", "msh2", "-o", "footprint.msh"], case)
    n = (int(os.environ.get("ESS_NPROCS", 0)) or int(cfg["elmer"].get("n_procs", 0))
         or int(os.environ.get("SLURM_NTASKS", "1")))
    eg = c.get("elmergrid", "ElmerGrid")
    out = os.path.join(case, cfg["elmer"].get("mesh_db", "footprint"))
    if os.path.isdir(out):
        shutil.rmtree(out)
    cmd = [eg, "14", "2", "footprint.msh", "-autoclean", "-out", cfg["elmer"].get("mesh_db", "footprint")]
    periodic = bool(c.get("periodic_sides", False))
    cut_strip = (not sector) and c.get("strip_cut_seed") is not None and "res_points" in c
    if slab:                                  # front the image of the inflow, side 2 of side 1
        cmd += ["-periodic", "1", "1", "0"]
    elif periodic and not sector and not cut_strip:   # side 2 the periodic image of side 1 (ElmerStreams flowline.cmd)
        cmd += ["-periodic", "0", "1", "0"]
    if n > 1 and (sector or cut_strip):       # partitioned below (sector_partition)
        pass
    elif n > 1:
        part = c.get("partition")              # [px, py]: px x py boxes (px * py = n), e.g. [64, 4] (stream.cmd)
        if c.get("partitioner") == "metisper":  # Metis on the element graph, periodic partners kept together
            cmd += ["-metisper", str(n)] + _work_weights()   # (ElmerGrid with elmer/patches/03-elmergrid-metisper.patch)
        elif part:
            px, py = (int(v) for v in part)
            if px * py != n:
                raise SystemExit(f"[case] partition {px} x {py} != {n} processes")
            cmd += ["-partition", str(px), str(py), "1"]
        else:
            cmd += ["-partition", str(n), "1", "1"] if periodic else ["-metiskway", str(n)]
    _run(cmd, case)
    if sector and n > 1:
        sector_partition(case, cfg["elmer"].get("mesh_db", "footprint"), n, float(sector), Lgeo, eg,
                         metisper=c.get("partitioner") == "metisper")
    elif cut_strip and n > 1:                 # jagged sides: ElmerGrid pairs only straight extreme lines, so mapped
        sector_partition(case, cfg["elmer"].get("mesh_db", "footprint"), n, 0.0, Lgeo, eg,
                         metisper=c.get("partitioner") == "metisper", side_file=side_file,
                         strip_width=float(c["width"]))
    log.info(f"setup: mesh in {out}" + (f" (partitioned for {n})" if n > 1 else ""))
    return g
