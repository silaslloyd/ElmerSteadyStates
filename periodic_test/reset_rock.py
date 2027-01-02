#!/usr/bin/env python3
"""Put the bedrock of a state in equilibrium with a new geothermal flux, for a restart with a changed G: the 10.7 km
bedrock would otherwise take ~2 Myr (d^2/kappa_rock) to carry the new bottom flux up to the bed.

    python3 periodic_test/reset_rock.py IN.npz OUT.npz GTHF_W_M2 [PARAMS.lua] [--top T_K]

Per column of the extruded mesh (nodes with the same x, y): the top of the rock is the highest node at or below
bedrock - minh (the bottom of the thin filler layer; parameters.lua minh, 1 m); its temperature is kept, and every
node below it gets T = T_top + (G / k_rock) (z_top - z), the linear conductive profile that carries G (W/m^2) with the
rock conductivity of PARAMS (default case/parameters.lua). The ice, the filler and everything else are unchanged.
--top T_K: the rock top set to T_K in every column as well (e.g. 273.15 under a fully temperate bed), so the rock
carries no lateral pattern at all (without it each column keeps its own top temperature, and the profile below it
carries that offset: a faint imprint of the old bed pattern, though never in the flux).
Set the same flux for the run: gthf = G * yearinsec / MPainPa in the work directory's hydro_overrides.lua.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ess.case import eval_lua_parameters  # noqa: E402
from ess.statefile import find_name, load_state, save_state  # noqa: E402


def lookup(allf, name, g):
    rg, rv = allf[find_name(allf, name)]
    rg = np.asarray(rg)
    o = np.argsort(rg)
    rg, rv = rg[o], np.asarray(rv, float)[o]
    j = np.clip(np.searchsorted(rg, g), 0, len(rg) - 1)
    if not np.array_equal(rg[j], g):
        raise SystemExit(f"'{name}' does not cover all the Temperature nodes")
    return rv[j]


def main():
    argv = sys.argv[1:]
    top = None
    if "--top" in argv:
        i = argv.index("--top")
        top = float(argv[i + 1])
        del argv[i:i + 2]
    if len(argv) not in (3, 4):
        raise SystemExit(__doc__)
    src, out, G = argv[0], argv[1], float(argv[2])
    P = eval_lua_parameters(argv[3] if len(argv) == 4 else "case/parameters.lua")
    kr = P["heatconductivityrock"] * P["MPainPa"] / P["yearinsec"]     # W m^-1 K^-1
    minh = float(P.get("minh", 1.0))
    s = load_state(src)
    allf = dict(s.diag)
    allf.update(s.frozen)
    blocks = s.layout.split(s.x)
    for b in s.layout.blocks:
        allf[b.name] = (b.gids, blocks[b.name])
    bt = next(b for b in s.layout.blocks if b.name.lower() == "temperature")
    g = np.asarray(bt.gids)
    T = np.asarray(blocks[bt.name], float).copy()
    x, y, z = (lookup(allf, f"coordinate {k}", g) for k in (1, 2, 3))
    bed = lookup(allf, "bedrock", g)
    key = np.round(x, 2) * 1e9 + np.round(y, 2)
    _, inv = np.unique(key, return_inverse=True)
    nc = inv.max() + 1
    rock = z <= bed - minh + 1e-3                  # rock nodes, the top of the rock included
    # the top of the rock per column: the highest rock node
    ztop = np.full(nc, -np.inf)
    np.maximum.at(ztop, inv[rock], z[rock])
    istop = rock & (z == ztop[inv])
    Ttop = np.full(nc, np.nan)
    Ttop[inv[istop]] = T[istop]
    if top is not None:                            # a uniform rock top: no lateral pattern left in the rock
        print(f"  rock top: {np.nanmin(Ttop) - 273.15:.2f} .. {np.nanmax(Ttop) - 273.15:.2f} C before, all "
              f"{top - 273.15:.2f} C now")
        T[istop] = top
        Ttop[np.isfinite(Ttop)] = top
    below = rock & ~istop
    ok = below & np.isfinite(Ttop[inv])
    Tnew = Ttop[inv[ok]] + G / kr * (ztop[inv[ok]] - z[ok])
    d = Tnew - T[ok]
    T[ok] = Tnew
    print(f"{src}: {nc} columns, {ok.sum()} rock nodes below the rock top reset to G = {1e3 * G:g} mW/m^2 "
          f"(k_rock {kr:.4g} W/m/K, gradient {1e3 * G / kr:.4g} K/km); rock top at bedrock - {minh:g} m")
    print(f"  change: mean {d.mean():+.2f} K, min {d.min():+.2f}, max {d.max():+.2f}; deepest rock "
          f"{(ztop[inv[ok]] - z[ok]).max():.0f} m below the rock top; rock top T {np.nanmin(Ttop) - 273.15:.2f} .. "
          f"{np.nanmax(Ttop) - 273.15:.2f} C")
    if (below & ~ok).any():
        print(f"  WARNING {(below & ~ok).sum()} rock nodes in columns without a rock top: unchanged")
    x_new = s.x.copy()
    sl = s.layout.slices()[bt.name]
    x_new[sl] = T
    save_state(out, s.layout, x_new, s.p, s.frozen, s.diag, **s.meta)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
