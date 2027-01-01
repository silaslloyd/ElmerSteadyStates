#!/usr/bin/env python3
"""The real Siple Coast (or any box) of a REMA surface-elevation mosaic as a shaded grey 3D model, in the style of
plots/surface_3d.py (plotly, one HTML page; never opens a browser).

    python3 plots/rema_3d.py REMA.tif OUT.html [--lat -86 -79] [--lon -165 -115] [--vexag 40] [--step 1]
        [--ambient 0.1] [--light-elev 0.15] [--hillshade Z] [--sun-alt 25] [--box X0 X1 Y0 Y1]

REMA.tif: a REMA v2 mosaic GeoTIFF in Antarctic polar stereographic coordinates (EPSG:3031, metres), e.g. the 1 km
mosaic. The box: --lat/--lon (degrees; default the Siple Coast ice streams and their catchments, about 79-86 S,
115-165 W), or --box in polar-stereographic km. --step N: every N-th pixel (a 500 m / 100 m mosaic over a big box).
--hillshade Z: the grey is a hillshade baked into the surface (z exaggerated Z times in it, sun from the NW at
--sun-alt degrees): much stronger relief than the 3D lighting alone. Reads the GeoTIFF with rasterio or GDAL if installed, else tifffile (pixel scale and tie point from its tags).
No-data (< -1000 m, or the file's nodata value) and the ocean (elevation <= 0) left out.
"""
import math
import sys

import numpy as np


def opt(a, name, n=1, conv=float, default=None):
    if name not in a:
        return default
    i = a.index(name)
    v = [conv(s) for s in a[i + 1:i + 1 + n]]
    del a[i:i + 1 + n]
    return v if n > 1 else v[0]


def ps_xy(lat, lon):
    """EPSG:3031 (WGS84, true scale at 71 S) x, y in m of geographic lat, lon (degrees; south negative)"""
    a, e = 6378137.0, 0.0818191908426215
    phic = math.radians(71.0)
    phi, lam = np.radians(-np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    t = np.tan(np.pi / 4 - phi / 2) / ((1 - e * np.sin(phi)) / (1 + e * np.sin(phi))) ** (e / 2)
    tc = math.tan(math.pi / 4 - phic / 2) / ((1 - e * math.sin(phic)) / (1 + e * math.sin(phic))) ** (e / 2)
    mc = math.cos(phic) / math.sqrt(1 - e * e * math.sin(phic) ** 2)
    rho = a * mc * t / tc
    return rho * np.sin(lam), rho * np.cos(lam)


def read_tif(path):
    """elevation array, x of the columns, y of the rows (m, pixel centres), nodata"""
    try:
        import rasterio
        with rasterio.open(path) as r:
            z = r.read(1).astype(float)
            T = r.transform
            nod = r.nodata
        x = T.c + T.a * (np.arange(z.shape[1]) + 0.5)
        y = T.f + T.e * (np.arange(z.shape[0]) + 0.5)
        return z, x, y, nod
    except ImportError:
        pass
    try:
        from osgeo import gdal
        ds = gdal.Open(path)
        b = ds.GetRasterBand(1)
        z = b.ReadAsArray().astype(float)
        g = ds.GetGeoTransform()
        x = g[0] + g[1] * (np.arange(z.shape[1]) + 0.5)
        y = g[3] + g[5] * (np.arange(z.shape[0]) + 0.5)
        return z, x, y, b.GetNoDataValue()
    except ImportError:
        pass
    import tifffile
    with tifffile.TiffFile(path) as tf:
        pg = tf.pages[0]
        z = pg.asarray().astype(float)
        tags = pg.tags
        sc = tags["ModelPixelScaleTag"].value
        tp = tags["ModelTiepointTag"].value
        nod = tags["GDAL_NODATA"].value if "GDAL_NODATA" in tags else None
    nod = float(str(nod).strip("\x00 ")) if nod not in (None, "") else None
    x0 = tp[3] - tp[0] * sc[0]
    y0 = tp[4] + tp[1] * sc[1]
    x = x0 + sc[0] * (np.arange(z.shape[1]) + 0.5)
    y = y0 - sc[1] * (np.arange(z.shape[0]) + 0.5)
    return z, x, y, nod


def hillshade(Z, dx, zf, alt_deg, az_deg=315.0):
    """a hillshade (0 dark .. 1 lit) of the grid Z (m) with spacing dx (m), z exaggerated zf times, sun at azimuth
    az_deg (clockwise from +y) and altitude alt_deg"""
    Zf = np.where(np.isfinite(Z), Z, np.nanmean(Z)) * zf
    gy, gx = np.gradient(Zf, dx)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    alt, az = np.radians(alt_deg), np.radians(az_deg)
    h = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    h = np.clip(h, 0, 1)
    h[~np.isfinite(Z)] = np.nan
    return h


def main():
    a = sys.argv[1:]
    lat = opt(a, "--lat", 2, default=[-86.0, -79.0])
    lon = opt(a, "--lon", 2, default=[-165.0, -115.0])
    box = opt(a, "--box", 4)
    vexag = opt(a, "--vexag", default=40.0)
    step = opt(a, "--step", conv=int, default=1)
    amb = opt(a, "--ambient", default=0.1)
    hs = opt(a, "--hillshade", default=None)    # --hillshade Z: grey = a hillshade of the surface (z exaggerated Z x in it), baked in
    hs_alt = opt(a, "--sun-alt", default=25.0)  # the hillshade's sun altitude (degrees; lower: stronger relief)
    elev = opt(a, "--light-elev", default=0.15)
    if len(a) != 2:
        raise SystemExit(__doc__)
    src, out = a
    if box:
        x0, x1, y0, y1 = (v * 1e3 for v in box)
    else:
        la, lo = np.meshgrid(np.linspace(lat[0], lat[1], 60), np.linspace(lon[0], lon[1], 60))
        px, py = ps_xy(la, lo)
        x0, x1, y0, y1 = px.min(), px.max(), py.min(), py.max()
    z, x, y, nod = read_tif(src)
    ix = np.where((x >= x0) & (x <= x1))[0][::step]
    iy = np.where((y >= y0) & (y <= y1))[0][::step]
    if not len(ix) or not len(iy):
        raise SystemExit(f"the box x {x0 / 1e3:.0f}..{x1 / 1e3:.0f}, y {y0 / 1e3:.0f}..{y1 / 1e3:.0f} km is outside the "
                         f"file (x {x.min() / 1e3:.0f}..{x.max() / 1e3:.0f}, y {y.min() / 1e3:.0f}..{y.max() / 1e3:.0f} km)")
    Z = z[np.ix_(iy, ix)]
    bad = ~np.isfinite(Z) | (Z < -1000) | (Z <= 0)
    if nod is not None:
        bad |= Z == nod
    Z[bad] = np.nan
    X, Y = np.meshgrid(x[ix] / 1e3, y[iy] / 1e3)
    import plotly.graph_objects as go
    if hs:
        C = hillshade(Z, float(abs(x[ix][1]-x[ix][0])), hs, hs_alt)
        C = np.clip(C / np.sin(np.radians(hs_alt)), 0, 1.6)   # flat ground = 1: light grey, not the raw (dark) value
        CS = [[0, "rgb(70,70,70)"], [1 / 1.6, "rgb(215,215,215)"], [1, "rgb(255,255,255)"]]
    else:
        C = np.zeros_like(Z)
        CS = [[0, "rgb(200,200,200)"], [1, "rgb(200,200,200)"]]
    zr = np.nanmax(Z) - np.nanmin(Z)
    xr, yr = X.max() - X.min(), Y.max() - Y.min()
    fig = go.Figure(go.Surface(
        x=X, y=Y, z=Z, surfacecolor=C, colorscale=CS, cmin=0, cmax=(1.6 if hs else 1),
        showscale=False, hovertemplate="x %{x:.0f} km<br>y %{y:.0f} km<br>z %{z:.0f} m<extra></extra>",
        lighting=(dict(ambient=0.8, diffuse=0.3, specular=0.0, roughness=1.0, fresnel=0.0) if hs else
                  dict(ambient=amb, diffuse=1.0, specular=0.1, roughness=0.7, fresnel=0.05)),
        lightposition=dict(x=-1e5, y=1e5, z=elev * 1.414e5)))
    fig.update_layout(
        title=f"REMA surface elevation ({vexag:g}x vertical), polar stereographic x {x0 / 1e3:.0f}..{x1 / 1e3:.0f}, "
              f"y {y0 / 1e3:.0f}..{y1 / 1e3:.0f} km",
        scene=dict(xaxis_title="x (km)", yaxis_title="y (km)", zaxis_title="z (m)", aspectmode="manual",
                   aspectratio=dict(x=1, y=yr / xr, z=vexag * zr / 1e3 / xr)),
        height=850, margin=dict(l=0, r=0, t=40, b=0))
    fig.write_html(out, include_plotlyjs="cdn", auto_open=False)
    print(f"{out}: {len(ix)} x {len(iy)} pixels, z {np.nanmin(Z):.0f} .. {np.nanmax(Z):.0f} m, {vexag:g}x vertical")


if __name__ == "__main__":
    main()
