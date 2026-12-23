#!/usr/bin/env python3
"""Water-sheet velocity (flux / thickness) along a flowline of a 3D state: the base nodes within --band km of y = --y
(default mid-strip), binned in x (--dx km): mean of |q| / h over the nodes with h > --hmin (m), and h and |q|.
q is the sheet solver's own "Water Flux" (as stored in the state); a state without it is refused (no stand-in).

    python3 plots/sheet_velocity_profile.py STATE.npz [STATE2.npz ..] [--y KM] [--band 1] [--dx 2] [--hmin 1e-3]
                                            [--out OUT.png] [--list 1]
--list 1: only the state's field names with flux / sheet / conductivity / phi in them.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cross_section_3d import rec_of  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ess.statefile import find_name, load_state  # noqa: E402


def field(s, gX, pos, name):
    g, v = rec_of(s, name)
    out = np.full(len(gX), np.nan)
    out[pos(g)] = v
    return out


def profile(path, o):
    s = load_state(path)
    if o.get("list"):
        names = [b.name for b in s.layout.blocks] + list(s.diag) + list(s.frozen)
        print(path, [n for n in names if any(k in n.lower() for k in ("flux", "sheet", "conduct", "phi"))])
        return None
    gX, X = rec_of(s, "coordinate 1")
    _, Y = rec_of(s, "coordinate 2")
    o_ = np.argsort(gX); gs = gX[o_]
    pos = lambda g: o_[np.searchsorted(gs, np.asarray(g))]
    h = field(s, gX, pos, "water sheet thickness")
    q = []
    for c in (1, 2):
        try:
            q.append(field(s, gX, pos, f"water flux {c}"))
        except SystemExit:
            raise SystemExit(f"{path}: no 'Water Flux {c}' in the state: the sheet velocity needs the solver's flux "
                             f"(--list 1 shows what the state has)")
    qm = np.hypot(q[0], q[1])
    y0 = float(o.get("y", (np.nanmin(Y) + np.nanmax(Y)) / 2e3))
    band, dx, hmin = float(o.get("band", 1)), float(o.get("dx", 2)), float(o.get("hmin", 1e-3))
    m = np.isfinite(h) & np.isfinite(qm) & (np.abs(Y / 1e3 - y0) <= band)
    x = X[m] / 1e3
    rows = []
    for e in np.arange(np.floor(x.min() / dx) * dx, x.max() + dx, dx):
        k = (x >= e) & (x < e + dx)
        if not k.any():
            continue
        hk, qk = h[m][k], qm[m][k]
        w = hk > hmin
        rows.append((e + dx / 2, int(k.sum()), int(w.sum()), np.mean(hk), np.mean(qk),
                     np.mean(qk[w] / hk[w]) if w.any() else np.nan))
    return dict(t=float(s.meta.get("time", np.nan)), y=y0, rows=rows)


def main(a):
    o = {a[i][2:]: a[i + 1] for i in range(len(a)) if a[i].startswith("--")}
    paths = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    res = [(p, profile(p, o)) for p in paths]
    if o.get("list"):
        return
    for p, r in res:
        print(f"\n{os.path.basename(p)}: t = {r['t']:g} yr, y = {r['y']:.2f} km; x km, nodes, nodes with h > hmin, "
              f"mean h m, mean |q|, mean |q|/h (flux units / m)")
        for row in r["rows"]:
            print(f"  {row[0]:7.1f} {row[1]:5d} {row[2]:5d} {row[3]:10.4g} {row[4]:10.4g} {row[5]:10.4g}")
    if "out" in o:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        for p, r in res:
            R = np.array([row for row in r["rows"]], float)
            lab = f"t = {r['t']:g} yr"
            ax[0].plot(R[:, 0], R[:, 5], ".-", label=lab)
            ax[1].plot(R[:, 0], R[:, 3], ".-", label=lab)
        ax[0].set_ylabel("sheet velocity |q|/h")
        ax[0].set_yscale("log")
        ax[1].set_ylabel("sheet thickness h (m)")
        ax[1].set_xlabel("x (km)")
        ax[0].set_title(f"water sheet along y = {res[0][1]['y']:.1f} km (+-{o.get('band', 1)} km)")
        ax[0].legend()
        fig.tight_layout()
        fig.savefig(o["out"], dpi=120)
        print(f"\n-> {o['out']}")


if __name__ == "__main__":
    main(sys.argv[1:])
