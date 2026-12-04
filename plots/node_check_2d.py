#!/usr/bin/env python3
"""
The node count of one mode of a 2D flowline Arnoldi, every way it is counted, and the profile itself (so a complex pair, a travelling wave, can be seen).

    python3 plots/node_check_2d.py work/gl_ssa_gl549/stability/state_01489 [RITZ_INDEX=8] [OUT.html]

RITZ_INDEX is the index in the Ritz table (8 = the first of the 8/9 pair; the plot label is 2D<position after the pairs are collapsed>). Prints the sign changes of the real part
(after the global phase is rotated so the real part dominates) with the floor and the lobe rule of the plots, with no rules at all, the same for the imaginary part and for the
modulus' maxima, and where each one would sit on the colour maps (x = log nodes; the row "0 (2D)"; colour = sigma). Writes a small page of Re, Im and |Zs| along x if OUT is given.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from plot_mode_3d import NODE_FLOOR, NODE_LOBE, NODE_PLUS, sign_changes  # noqa: E402
from plot_mode_branch import profiles_2d  # noqa: E402


def main():
    a = [x for x in sys.argv[1:] if not x.endswith(".html")]
    out = next((x for x in sys.argv[1:] if x.endswith(".html")), None)
    if not a:
        raise SystemExit(__doc__)
    folder = a[0]
    i = int(a[1]) if len(a) > 1 else 8
    z = np.load(os.path.join(folder, "stability_all.npz"), allow_pickle=False)
    x, prof = profiles_2d(z)
    p = np.nan_to_num(np.asarray(prof[i], complex))
    T = float(z["dt"]) * int(z["n_steps"])
    mu = np.asarray(z["mu"])[i]
    sg = np.log(abs(mu)) / T
    print(f"Ritz {i}: |mu| {abs(mu):.5f}, Im mu {mu.imag:+.3e}, sigma {sg:+.3e} /yr, residual {float(np.asarray(z['residual'])[i]):.1e}, converged {bool(np.asarray(z['converged'])[i])}")
    r = p * np.exp(-0.5j * np.angle(np.sum(p * p)))                                 # the global phase rotated away
    amp = np.abs(p)
    keep = amp >= NODE_FLOOR * amp.max()
    print(f"profile: {len(x)} points, x {x.min():.1f} .. {x.max():.1f} km; {int(keep.sum())} above the floor {NODE_FLOOR:g} x max")
    for name, part in (("real part", r.real), ("imaginary part", r.imag)):
        ptp = np.abs(part).max()
        raw = sign_changes(part[keep], 0.0)
        rob = sign_changes(part[keep], NODE_LOBE * ptp)
        print(f"{name}: {raw} sign changes with no lobe rule; {rob} with the lobe rule (a lobe must peak above {NODE_LOBE:g} x max); the plots count {rob} + {NODE_PLUS} = {rob + NODE_PLUS} nodes" if name == "real part"
              else f"{name}: {raw} sign changes with no lobe rule; {rob} with the lobe rule")
    j = np.flatnonzero((amp[1:-1] > amp[:-2]) & (amp[1:-1] >= amp[2:]) & (amp[1:-1] > 0.05 * amp.max())) + 1
    print(f"modulus |Zs|: {len(j)} local maxima above 5% of the largest, at x = " + ", ".join(f"{x[k]:.1f}" for k in j) + " km")
    n_plot = sign_changes(r.real[keep], NODE_LOBE * np.abs(r.real).max()) + NODE_PLUS
    print(f"on the 2D colour map: x = log10({max(n_plot, 0.5):.1f} nodes) = {np.log10(max(n_plot, 0.5)):.2f}, on the '0 (2D)' row at the bottom; colour = sigma {sg:+.3e} /yr (decaying: grey side of the scale)")
    if out:
        import plotly.graph_objects as go
        f = go.Figure()
        f.add_trace(go.Scatter(x=x, y=r.real / np.abs(r).max(), name="real part (phase rotated)", line=dict(color="#1f5fbf")))
        f.add_trace(go.Scatter(x=x, y=r.imag / np.abs(r).max(), name="imaginary part", line=dict(color="#d62728", dash="dot")))
        f.add_trace(go.Scatter(x=x, y=amp / amp.max(), name="|Zs|", line=dict(color="black", width=1)))
        f.update_layout(template="plotly_white", title=f"Ritz {i}: surface perturbation along the flow (scaled to |max| 1)", xaxis_title="x (km)", height=500)
        f.write_html(out, include_plotlyjs="cdn")
        print(f"wrote {out}")
        if os.environ.get("SHOW", "1") == "1":
            import webbrowser
            webbrowser.open("file://" + os.path.abspath(out))


if __name__ == "__main__":
    main()
