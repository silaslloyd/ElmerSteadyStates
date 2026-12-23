#!/usr/bin/env python3
"""An x-y map of the basal sliding speed in two colours, above / below a threshold, with a slider for the threshold
(one self-contained HTML page: the base nodes drawn on a canvas, redrawn as the slider moves). Floating nodes in
grey; zoom with the x range boxes; the y stretch box exaggerates y (the strip is 10x longer than wide).

    python3 plots/bed_speed_threshold.py FRAMES.npz [--t YR] --out PAGE.html
FRAMES.npz: packed frames (plots/job_frames.py, e.g. cold1000_seg002.npz); the frame nearest --t (default the last).
The speed: the horizontal basal velocity |(vx, vy)| at the base nodes (m/a).
"""
import base64
import json
import sys

import numpy as np


def main(a):
    o = {a[i][2:]: a[i + 1] for i in range(len(a)) if a[i].startswith("--")}
    path = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))][0]
    z = np.load(path, allow_pickle=True)
    ts = z["frame_times"]
    k = int(np.argmin(np.abs(ts - float(o["t"])))) if "t" in o else len(ts) - 1
    x = z["base_x"].astype(np.float32) / 1e3
    y = z["base_y"].astype(np.float32) / 1e3
    sp = np.hypot(z["base_vx"][k], z["base_vy"][k]).astype(np.float32)
    fl = (z["base_mask"][k] < -0.5).astype(np.uint8) if "base_mask" in z.files else np.zeros(len(x), np.uint8)
    b64 = lambda v: base64.b64encode(np.ascontiguousarray(v).tobytes()).decode()
    meta = dict(t=float(ts[k]), n=int(len(x)), xmin=float(x.min()), xmax=float(x.max()), ymin=float(y.min()),
                ymax=float(y.max()), smax=float(np.nanmax(sp)))
    html = PAGE.replace("__META__", json.dumps(meta)).replace("__X__", b64(x)).replace("__Y__", b64(y)) \
               .replace("__S__", b64(sp)).replace("__F__", b64(fl))
    open(o["out"], "w").write(html)
    print(f"{path}: frame t = {ts[k]:g} yr, {len(x)} base nodes, speed 0 .. {meta['smax']:.1f} m/a -> {o['out']}")


PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>basal speed threshold</title>
<style>body{font-family:sans-serif;margin:12px} .row{margin:6px 0} input[type=number]{width:70px}
#c{border:1px solid #999} .key{display:inline-block;width:12px;height:12px;vertical-align:middle;margin:0 4px 0 12px}</style>
</head><body>
<div class="row"><b id="title"></b></div>
<div class="row">threshold <input type="range" id="s" min="-1" max="3" step="0.01" value="1" style="width:420px">
 <b id="v"></b> m/a
 <span class="key" style="background:#d62728"></span>above
 <span class="key" style="background:#1f77b4"></span>at or below
 <span class="key" style="background:#bbb"></span>floating
 <span id="frac"></span></div>
<div class="row">x from <input type="number" id="x0"> to <input type="number" id="x1"> km,
 y stretch <input type="number" id="ys" value="3" step="0.5"> &nbsp; point size <input type="number" id="ps" value="1.5" step="0.5">
 <button id="all">whole strip</button></div>
<canvas id="c" width="1600" height="500"></canvas>
<script>
const M = __META__;
const dec = (s, T) => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new T(u.buffer); };
const X = dec("__X__", Float32Array), Y = dec("__Y__", Float32Array), S = dec("__S__", Float32Array), F = dec("__F__", Uint8Array);
const c = document.getElementById("c"), g = c.getContext("2d");
const $ = id => document.getElementById(id);
$("title").textContent = `basal sliding speed, t = ${M.t} yr (${M.n} base nodes, max ${M.smax.toFixed(1)} m/a)`;
$("x0").value = M.xmin.toFixed(0); $("x1").value = M.xmax.toFixed(0);
function draw() {
  const thr = Math.pow(10, +$("s").value); $("v").textContent = thr < 10 ? thr.toFixed(2) : thr.toFixed(0);
  const x0 = +$("x0").value, x1 = +$("x1").value, ys = Math.max(+$("ys").value, 0.1), ps = Math.max(+$("ps").value, 0.5);
  const W = c.width, sc = W / (x1 - x0), H = Math.round((M.ymax - M.ymin) * sc * ys) + 2;
  if (c.height !== H) c.height = Math.min(H, 4000);
  g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height);
  let up = 0, gr = 0;
  const cols = ["#1f77b4", "#d62728", "#bbb"];
  for (let pass = 0; pass < 3; pass++) {
    g.fillStyle = cols[pass];
    for (let i = 0; i < M.n; i++) {
      if (X[i] < x0 || X[i] > x1) continue;
      const k = F[i] ? 2 : (S[i] > thr ? 1 : 0);
      if (pass === 0 && !F[i]) { gr++; if (k === 1) up++; }
      if (k !== pass) continue;
      g.fillRect((X[i] - x0) * sc - ps / 2, c.height - 1 - (Y[i] - M.ymin) * sc * ys - ps / 2, ps, ps);
    }
  }
  $("frac").textContent = ` - grounded nodes in view above: ${gr ? (100 * up / gr).toFixed(1) : 0} %`;
}
["s", "x0", "x1", "ys", "ps"].forEach(id => $(id).addEventListener("input", draw));
$("all").onclick = () => { $("x0").value = M.xmin.toFixed(0); $("x1").value = M.xmax.toFixed(0); draw(); };
draw();
</script></body></html>"""

if __name__ == "__main__":
    main(sys.argv[1:])
