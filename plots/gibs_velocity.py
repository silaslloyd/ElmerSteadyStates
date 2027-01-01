#!/usr/bin/env python3
"""Antarctic ice speed from NASA Worldview / GIBS (the MEaSUREs "Ice Velocity (Antarctica)" layer, radar-based, so it
covers the pole and the Siple Coast), no login: the layer is drawn by the GIBS WMS for a box in EPSG:3031 and its
colours turned back into speeds with the layer's published colour map. Writes an .npz (x, y in m, v in m/yr, nan =
no data) that plots/rema_3d.py takes as --vel-fill (or --vel).

    python3 plots/gibs_velocity.py OUT.npz [--box X0 X1 Y0 Y1 (km, default -1900 0 -1550 1050)] [--res 1000 (m)]
        [--layer NAME]   (default: the first GIBS EPSG:3031 layer whose name has "Velocity"; the candidates are printed)

The colour map is linear 0 .. 5600 m/yr in ~256 steps (about 22 m/yr each): the ice streams are well resolved, the
slow interior only to about +-10 m/yr. Every colour of the image must be one of the colour map's: the number of
pixels that were not (anti-aliasing, none expected with nearest resampling) is printed and left as no data.
"""
import io
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np

WMS = "https://gibs.earthdata.nasa.gov/wms/epsg3031/best/wms.cgi"
CMAPS = "https://gibs.earthdata.nasa.gov/colormaps/v1.3/"


def get(url, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def opt(a, name, n=1, conv=float, default=None):
    if name not in a:
        return default
    i = a.index(name)
    v = [conv(s) for s in a[i + 1:i + 1 + n]]
    del a[i:i + 1 + n]
    return v if n > 1 else v[0]


def strip(tag):
    return tag.split("}")[-1]


def find_layers():
    """(name, title) of the WMS layers; the velocity ones first"""
    root = ET.fromstring(get(WMS + "?SERVICE=WMS&REQUEST=GetCapabilities&VERSION=1.3.0"))
    out = []
    for lay in root.iter():
        if strip(lay.tag) != "Layer":
            continue
        name = title = None
        for ch in lay:
            if strip(ch.tag) == "Name":
                name = ch.text
            elif strip(ch.tag) == "Title":
                title = ch.text
        if name:
            out.append((name, title or ""))
    vel = [l for l in out if "velocity" in (l[0] + l[1]).lower()]
    vel.sort(key=lambda l: (" " in l[0], not l[0].startswith("MEaSUREs")))   # real identifiers (no spaces) first
    return vel, out


def colormap(layer):
    """{(r, g, b): speed} from the GIBS colour map XML (the middle of each entry's value interval)"""
    from urllib.parse import quote
    root = ET.fromstring(get(CMAPS + quote(layer) + ".xml"))
    lut, units = {}, ""
    for e in root.iter():
        t = strip(e.tag)
        if t == "ColorMap" and e.get("units"):
            units = e.get("units")
        if t != "ColorMapEntry" or e.get("transparent", "false").lower() == "true":
            continue
        rgb = tuple(int(v) for v in e.get("rgb").split(","))
        txt = e.get("value") or e.get("label") or ""
        nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", txt)]
        nums = [v for v in nums if np.isfinite(v)]
        if not nums:
            continue
        lut[rgb] = float(np.mean(nums[:2]))
    return lut, units


def main():
    a = sys.argv[1:]
    box = opt(a, "--box", 4, default=[-1900.0, 0.0, -1550.0, 1050.0])
    res = opt(a, "--res", default=1000.0)
    layer = opt(a, "--layer", conv=str)
    if len(a) != 1:
        raise SystemExit(__doc__)
    out = a[0]
    if layer is None:
        vel, allv = find_layers()
        print("GIBS EPSG:3031 layers with 'velocity':")
        for n, t in vel:
            print(f"  {n}   ({t})")
        if not vel:
            raise SystemExit(f"no velocity layer among the {len(allv)} layers: pass --layer")
        layer = vel[0][0]
    print(f"layer {layer}")
    lut, units = colormap(layer)
    print(f"colour map: {len(lut)} colours, {min(lut.values()):g} .. {max(lut.values()):g} {units}")
    x0, x1, y0, y1 = (v * 1e3 for v in box)
    W, H = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    url = (f"{WMS}?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&LAYERS={__import__("urllib.parse").parse.quote(layer)}&STYLES=&CRS=EPSG:3031"
           f"&BBOX={x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f}&WIDTH={W}&HEIGHT={H}&FORMAT=image/png&TRANSPARENT=TRUE")
    png = get(url, timeout=300)
    if not png.startswith(b"\x89PNG"):
        raise SystemExit(f"the WMS did not return a PNG: {png[:300]!r}")
    from PIL import Image
    im = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))
    print(f"image {im.shape[1]} x {im.shape[0]} px at {res:g} m")
    rgb = im[..., :3].astype(np.int64)
    key = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    keys = np.array([(r << 16) | (g << 8) | b for r, g, b in lut])
    vals = np.array(list(lut.values()))
    o = np.argsort(keys)
    keys, vals = keys[o], vals[o]
    j = np.clip(np.searchsorted(keys, key), 0, len(keys) - 1)
    hit = keys[j] == key
    v = np.where(hit, vals[j], np.nan)
    opaque = im[..., 3] > 0
    v[~opaque] = np.nan
    print(f"pixels with data {int(np.sum(hit & opaque))}, transparent {int(np.sum(~opaque))}, "
          f"opaque but not in the colour map {int(np.sum(opaque & ~hit))} (left as no data)")
    xs = x0 + res * (np.arange(W) + 0.5)
    ys = y1 - res * (np.arange(H) + 0.5)            # the image's first row is the top (largest y)
    np.savez_compressed(out, x=xs, y=ys, v=v.astype(np.float32), layer=layer)
    print(f"wrote {out}: speed {np.nanmin(v):g} .. {np.nanmax(v):g} m/yr")


if __name__ == "__main__":
    main()
