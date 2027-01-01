#!/usr/bin/env python3
"""The real Siple Coast (or any box) of a REMA surface-elevation mosaic as a shaded grey 3D model, in the style of
plots/surface_3d.py (plotly, one HTML page; never opens a browser).

    python3 plots/rema_3d.py REMA.tif OUT.html [--lat -86 -79] [--lon -165 -115] [--vexag 40] [--step 1]
        [--ambient 0.1] [--light-elev 0.15] [--hillshade Z] [--sun-alt 25]
        [--vel SPEED.tif [--vel-fill OTHER] [--vel-max 1000] [--lin-max V]]   (a toggled speed overlay, e.g. the ITS_LIVE Antarctic speed mosaic; a URL works:
        only the overview level needed is fetched, by HTTP range requests) [--box X0 X1 Y0 Y1]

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


class HTTPRangeFile:
    """a read-only, seekable file over HTTP range requests (blocks of 1 MiB cached), so tifffile reads only the
    header and the tiles it needs of a remote cloud-optimised GeoTIFF: an overview level of a 5 GB mosaic is a few
    tens of MB"""
    BLOCK = 1 << 20

    def __init__(self, url, token=None):
        """token: a NASA Earthdata login token (Bearer). The data server answers with a redirect to a signed cloud
        URL, which is then used for every range request WITHOUT the token (the cloud store refuses two kinds of
        authentication at once); the signed URL stays valid for about an hour, long enough for one plot."""
        import urllib.error
        import urllib.request
        self.pos, self.cache, self.fetched, self.name = 0, {}, 0, url
        if token:
            class NoRedirect(urllib.request.HTTPRedirectHandler):
                def redirect_request(self, *a, **k):
                    return None
            op = urllib.request.build_opener(NoRedirect)
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Range": "bytes=0-0"})
            loc = None
            try:
                with op.open(req, timeout=60) as r:          # no redirect: the server serves it itself
                    loc = url
            except urllib.error.HTTPError as e:
                if e.code in (301, 302, 303, 307, 308):
                    loc = e.headers["Location"]
                else:
                    raise OSError(f"{url}: HTTP {e.code} with the Earthdata token (expired, or not authorised for "
                                  f"this dataset?)") from None
            if loc is None or "urs.earthdata.nasa.gov" in loc:
                raise OSError(f"{url}: redirected to the Earthdata login page: the token was not accepted")
            self.headers = {} if loc != url else {"Authorization": f"Bearer {token}"}
            url = loc
        else:
            self.headers = {}
        self.url = url
        req = urllib.request.Request(url, headers={**self.headers, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            cr = r.headers.get("Content-Range")
            self.size = int(cr.split("/")[-1]) if cr else int(r.headers["Content-Length"])

    def _block(self, k):
        if k not in self.cache:
            import urllib.request
            a, b = k * self.BLOCK, min(self.size, (k + 1) * self.BLOCK) - 1
            req = urllib.request.Request(self.url, headers={**self.headers, "Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise OSError(f"{self.url}: the server ignores range requests (HTTP {r.status}): download the file")
                self.cache[k] = r.read()
            self.fetched += len(self.cache[k])
        return self.cache[k]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while len(out) < n:
            k, off = divmod(self.pos + len(out), self.BLOCK)
            out += self._block(k)[off:off + n - len(out)]
        self.pos += n
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def readable(self):
        return True

    def close(self):
        pass


def read_tif(path, res=None):
    """elevation array, x of the columns, y of the rows (m, pixel centres), nodata. res (m): with tifffile, the coarsest
    overview level of a cloud-optimised GeoTIFF whose pixels are still <= res (a 240 m velocity mosaic read at ~2 km)"""
    remote = path.startswith(("http://", "https://"))
    try:
        if remote:
            raise ImportError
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
        if remote:
            raise ImportError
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
    src = HTTPRangeFile(path) if remote else path
    with tifffile.TiffFile(src) as tf:
        pg = tf.pages[0]
        tags = pg.tags
        sc = tags["ModelPixelScaleTag"].value
        tp = tags["ModelTiepointTag"].value
        nod = tags["GDAL_NODATA"].value if "GDAL_NODATA" in tags else None
        levels = tf.series[0].levels
        H0, W0 = levels[0].shape[-2:]
        pick = 0
        if res:
            for k, lv in enumerate(levels):
                if sc[0] * W0 / lv.shape[-1] <= res:
                    pick = k
        lv = levels[pick]
        z = lv.asarray().astype(float)
        while z.ndim > 2:
            z = z[0]
        fx, fy = W0 / z.shape[1], H0 / z.shape[0]
        if pick:
            print(f"  {path}: overview level {pick}, {sc[0] * fx:.0f} m pixels ({z.shape[1]} x {z.shape[0]})")
        if remote:
            print(f"  fetched {src.fetched / 1e6:.1f} MB of {src.size / 1e6:.0f} MB")
    nod = float(str(nod).strip("\x00 ")) if nod not in (None, "") else None
    x0 = tp[3] - tp[0] * sc[0]
    y0 = tp[4] + tp[1] * sc[1]
    x = x0 + sc[0] * fx * (np.arange(z.shape[1]) + 0.5)
    y = y0 - sc[1] * fy * (np.arange(z.shape[0]) + 0.5)
    return z, x, y, nod


def bilinear(V, vx, vy, X, Y):
    """V on the regular grid (rows vy, columns vx; either order) at the points X, Y (same units); nan outside"""
    if vx[1] < vx[0]:
        vx, V = vx[::-1], V[:, ::-1]
    if vy[1] < vy[0]:
        vy, V = vy[::-1], V[::-1]
    fx = (X - vx[0]) / (vx[1] - vx[0])
    fy = (Y - vy[0]) / (vy[1] - vy[0])
    i = np.clip(np.floor(fx).astype(int), 0, len(vx) - 2)
    j = np.clip(np.floor(fy).astype(int), 0, len(vy) - 2)
    tx, ty = np.clip(fx - i, 0, 1), np.clip(fy - j, 0, 1)
    out = ((1 - tx) * (1 - ty) * V[j, i] + tx * (1 - ty) * V[j, i + 1] + (1 - tx) * ty * V[j + 1, i]
           + tx * ty * V[j + 1, i + 1])
    out[(fx < 0) | (fx > len(vx) - 1) | (fy < 0) | (fy > len(vy) - 1)] = np.nan
    return out


# the colour ramp of the MEaSUREs Antarctic velocity map (Rignot, Mouginot & Scheuchl; IceVelocityMapVer2.png on
# Rignot's UCI page): pale pink - cream - green - cyan - blue - purple - magenta - red, sampled along its colour bar
# (log 1.5 .. 2750 m/yr there; here stretched over whatever range the overlay uses), as (position 0..1, r, g, b)
RIGNOT = [(0.0, 239, 184, 170), (0.0244, 243, 198, 171), (0.0488, 246, 210, 172), (0.0732, 249, 220, 172), (0.0976, 249, 231, 172), (0.122, 252, 240, 172), (0.1463, 251, 245, 175), (0.1707, 245, 241, 173), (0.1951, 236, 238, 171), (0.2195, 230, 235, 168), (0.2439, 223, 232, 164), (0.2683, 217, 229, 161), (0.2927, 208, 223, 156), (0.3171, 187, 214, 146), (0.3415, 171, 208, 138), (0.3659, 167, 207, 149), (0.3902, 164, 206, 159), (0.4146, 160, 206, 171), (0.439, 157, 206, 182), (0.4634, 154, 206, 192), (0.4878, 150, 206, 202), (0.5122, 147, 206, 214), (0.5366, 141, 206, 224), (0.5854, 107, 195, 239), (0.6098, 99, 162, 214), (0.6341, 72, 100, 171), (0.6585, 66, 86, 161), (0.6829, 63, 82, 159), (0.7073, 69, 83, 159), (0.7317, 84, 83, 158), (0.7561, 95, 82, 157), (0.7805, 111, 83, 156), (0.8049, 126, 83, 156), (0.8293, 138, 83, 155), (0.8537, 153, 85, 155), (0.9024, 179, 85, 153), (0.9268, 193, 82, 150), (0.9512, 217, 58, 135), (0.9756, 218, 55, 89), (1.0, 217, 56, 57)]


def colour_lut(name):
    """256 x 3 RGB of the colour scale: "turbo" (plotly) or "rignot" (RIGNOT above), and the plotly colorscale list"""
    import plotly.colors as pc
    t = np.linspace(0, 1, 256)
    if name == "rignot":
        P = np.array(RIGNOT, float)
        lut = np.stack([np.interp(t, P[:, 0], P[:, k]) for k in (1, 2, 3)], axis=1)
        cs = [[float(q), f"rgb({r:.0f},{g:.0f},{b:.0f})"] for q, r, g, b in P]
        cs[0][0], cs[-1][0] = 0.0, 1.0
        return lut, cs
    lut = np.array([[float(v) for v in c[c.index("(") + 1:-1].split(",")] for c in pc.sample_colorscale("Turbo", list(t))])
    return lut, "Turbo"


def add_speed_overlay(fig, X, Y, Z, S, C, hs, vmin, vmax, lin_max=None, cmap="turbo"):
    """the speed as a second, separately toggled trace: a triangle mesh on the same points, each vertex coloured with
    the Turbo colour of its log speed times its hillshade C (exact RGB, interpolated smoothly over the triangles).
    Only one of the two is visible at a time (buttons), so they never z-fight (the moire stripes of the first
    version, which drew both at once), and no index colour scale is needed (the WebGL surface refuses colour scales of
    more than 256 stops; a binned one left dark seams at the bin edges). Trace 0: the grey surface; 1: the mesh; 2: a
    tiny marker trace carrying the speed colour bar."""
    import plotly.colors as pc
    import plotly.graph_objects as go
    ny, nx = Z.shape
    Sf = np.where(np.isfinite(S), S, vmin)
    Llog = (np.log10(np.clip(Sf, vmin, vmax)) - np.log10(vmin)) / (np.log10(vmax) - np.log10(vmin))
    lmax = lin_max or vmax                                   # the linear scale's top (--lin-max; default vmax)
    Llin = np.clip(Sf / lmax, 0, 1)
    lut, cscale = colour_lut(cmap)
    def shaded(L):
        rgb = lut[np.clip((L * 255).round().astype(int), 0, 255)]
        if hs:                                                   # flat ground (C = 1) keeps the colour; shaded down to 0.35
            f = np.clip(0.35 + 0.65 * np.clip(C, 0, 1.6), 0.35, 1.3)
        else:
            f = np.ones_like(Z)
        rgb = np.clip(rgb * f[..., None], 0, 255)
        nodata = ~np.isfinite(S)                                 # no speed: the plain grey of the hillshade
        g = 215 * (np.clip(C, 0, 1.6) if hs else np.ones_like(Z))
        rgb[nodata] = np.clip(g[nodata], 70, 255)[:, None]
        return rgb

    ok = np.isfinite(Z)
    k = np.arange(ny * nx).reshape(ny, nx)
    a, b, c_, d = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel()
    okf = ok.ravel()
    t1 = okf[a] & okf[b] & okf[c_]
    t2 = okf[b] & okf[d] & okf[c_]
    I = np.r_[a[t1], b[t2]]
    J = np.r_[b[t1], d[t2]]
    K = np.r_[c_[t1], c_[t2]]
    used = np.zeros(ny * nx, bool)
    used[I] = used[J] = used[K] = True
    new = -np.ones(ny * nx, int)
    new[used] = np.arange(used.sum())
    def strings(rgb):
        return [f"rgb({r:.0f},{gg:.0f},{bb:.0f})" for r, gg, bb in rgb.reshape(-1, 3)[used]]
    col = strings(shaded(Llog))
    col_lin = strings(shaded(Llin))
    fig.add_trace(go.Mesh3d(
        x=X.ravel()[used].astype(np.float32), y=Y.ravel()[used].astype(np.float32),
        z=Z.ravel()[used].astype(np.float32), i=new[I].astype(np.int32), j=new[J].astype(np.int32),
        k=new[K].astype(np.int32), vertexcolor=col,
        visible=False, flatshading=False, name="speed", showscale=False,
        lighting=dict(ambient=0.8, diffuse=0.3, specular=0.0, roughness=1.0, fresnel=0.0),
        customdata=np.round(np.where(np.isfinite(S), S, -1)).ravel()[used].astype(np.float32),
        hovertemplate="x %{x:.0f} km<br>y %{y:.0f} km<br>z %{z:.0f} m<br>speed %{customdata:.0f} m/yr<extra></extra>"))
    ticks = [v for v in (0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000) if vmin <= v <= vmax]
    lv = [(np.log10(v) - np.log10(vmin)) / (np.log10(vmax) - np.log10(vmin)) for v in ticks]
    fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", visible=False, showlegend=False,
                               hoverinfo="skip", marker=dict(size=0.1, color=[0], cmin=0, cmax=1, colorscale=cscale,
                               showscale=True, colorbar=dict(title="speed (m/yr)", tickvals=lv,
                                                             ticktext=[f"{v:g}" for v in ticks]))))
    # linear colour bar ticks: a round step giving about five ticks from 0 to vmax
    base = 10 ** np.floor(np.log10(lmax / 5))
    stp = next(m * base for m in (1, 2, 2.5, 5, 10) if lmax / (m * base) <= 6)   # at most ~6 round ticks
    tlin = list(np.arange(0, lmax + 1e-9, stp))
    cb_log = dict(tickvals=lv, ticktext=[f"{v:g}" for v in ticks])
    cb_lin = dict(tickvals=[t / lmax for t in tlin], ticktext=[f"{t:g}" for t in tlin])
    # restyle with one entry per trace (0 grey surface, 1 mesh, 2 colour bar); attributes a trace does not have are
    # ignored by it
    fig.update_layout(updatemenus=[dict(type="buttons", direction="left", x=0.0, y=1.06, xanchor="left", buttons=[
        dict(label="shading only", method="restyle", args=[{"visible": [True, False, False]}, [0, 1, 2]]),
        dict(label="speed (log)", method="restyle", args=[{
            "visible": [False, True, True], "vertexcolor": [None, col, None],
            "marker.colorbar.tickvals": [None, None, cb_log["tickvals"]],
            "marker.colorbar.ticktext": [None, None, cb_log["ticktext"]]}, [0, 1, 2]]),
        dict(label="speed (linear)", method="restyle", args=[{
            "visible": [False, True, True], "vertexcolor": [None, col_lin, None],
            "marker.colorbar.tickvals": [None, None, cb_lin["tickvals"]],
            "marker.colorbar.ticktext": [None, None, cb_lin["ticktext"]]}, [0, 1, 2]])])])
    return None


def earthdata_token():
    """a NASA Earthdata login token: $EDL_TOKEN, else the file ~/.edl_token (made at urs.earthdata.nasa.gov, Generate
    Token); None if neither"""
    import os
    t = os.environ.get("EDL_TOKEN")
    if not t and os.path.exists(os.path.expanduser("~/.edl_token")):
        t = open(os.path.expanduser("~/.edl_token")).read().strip()
    return t or None


def read_speed(path, res, X, Y):
    """the speed (m/yr) of a velocity product at the points X, Y (m, EPSG:3031), nan where it has none: a speed
    GeoTIFF (e.g. ITS_LIVE ..._v.tif, a URL too), or a NetCDF with VX, VY (e.g. MEaSUREs NSIDC-0484
    antarctica_ice_velocity_450m_v2.nc, read with h5py, thinned to about res; an https URL too, with the Earthdata
    token of earthdata_token(): only the plot's box is fetched)"""
    if path.endswith(".npz"):                       # plots/gibs_velocity.py: x, y (m), v (m/yr)
        d = np.load(path)
        V, vxg, vyg, vnod = d["v"].astype(float), d["x"], d["y"], None
    elif path.endswith((".nc", ".nc4", ".h5")):
        import h5py
        src = path
        if path.startswith(("http://", "https://")):
            src = HTTPRangeFile(path, token=earthdata_token())
        with h5py.File(src, "r") as f:
            names = {k.lower(): k for k in f.keys()}
            xv, yv = f[names["x"]][:], f[names["y"]][:]
            st = max(1, int(round(res / abs(xv[1] - xv[0]))))
            # only the box of the plot (plus a margin), every st-th pixel: a remote file is read for that part only
            xin = np.where((xv >= np.nanmin(X) - 5 * res) & (xv <= np.nanmax(X) + 5 * res))[0]
            yin = np.where((yv >= np.nanmin(Y) - 5 * res) & (yv <= np.nanmax(Y) + 5 * res))[0]
            i0, i1, j0, j1 = xin.min(), xin.max() + 1, yin.min(), yin.max() + 1
            vx = f[names["vx"]][j0:j1:st, i0:i1:st].astype(float)
            vy = f[names["vy"]][j0:j1:st, i0:i1:st].astype(float)
            fv = [f[names[n]].attrs.get("_FillValue") for n in ("vx", "vy")]
            chunks = f[names["vx"]].chunks
        for a_, fv_ in ((vx, fv[0]), (vy, fv[1])):
            if fv_ is not None:
                a_[a_ == np.asarray(fv_).ravel()[0]] = np.nan
        V = np.hypot(vx, vy)
        vxg, vyg = xv[i0:i1:st], yv[j0:j1:st]
        vnod = None
        print(f"  {path}: VX, VY in the box, every {st} pixels ({abs(xv[1] - xv[0]) * st:.0f} m; chunks {chunks})")
        if src is not path:
            print(f"  fetched {src.fetched / 1e6:.1f} MB of {src.size / 1e6:.0f} MB")
    if not path.endswith((".npz", ".nc", ".nc4", ".h5")):
        V, vxg, vyg, vnod = read_tif(path, res=res)
    # no data: the file's nodata value, negatives, zeros, and implausibly large values (> 20 km/yr: fill values such as
    # 32767 in the polar hole of the satellite coverage, which showed as a red disc)
    V[~np.isfinite(V) | (V <= 0) | (V > 2e4) | ((V == vnod) if vnod is not None else False)] = np.nan
    return bilinear(V, vxg, vyg, X, Y)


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
    marks = []                                  # --mark NAME LAT LON (repeatable; degrees, south and west negative)
    while "--mark" in a:
        i = a.index("--mark")
        marks.append((a[i + 1], float(a[i + 2]), float(a[i + 3])))
        del a[i:i + 4]
    vel = opt(a, "--vel", conv=str)             # --vel SPEED.tif: a speed mosaic (m/yr, EPSG:3031), the toggled overlay
    vel_fill = opt(a, "--vel-fill", conv=str)   # --vel-fill F: a second velocity product where the first has no data
    vmax = opt(a, "--vel-max", default=1000.0)
    lin_max = opt(a, "--lin-max", default=None)   # the linear colour scale's top (m/yr; default --vel-max)
    cmap = opt(a, "--vel-cmap", conv=str, default="turbo")   # turbo | rignot (the MEaSUREs map's colours)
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
    post = None
    if vel:
        dxg = float(abs(x[ix][1] - x[ix][0])) if len(ix) > 1 else 1000.0
        S = read_speed(vel, dxg, X * 1e3, Y * 1e3)
        if vel_fill:
            gap = ~np.isfinite(S) & np.isfinite(Z)
            S2 = read_speed(vel_fill, dxg, X * 1e3, Y * 1e3)
            S = np.where(np.isfinite(S), S, S2)
            print(f"  {vel_fill}: filled {int(np.sum(gap & np.isfinite(S)))} of {int(gap.sum())} points without speed")
        S[~np.isfinite(Z)] = np.nan
        post = add_speed_overlay(fig, X, Y, Z, S, C, hs, 1.0, vmax, lin_max, cmap)
        print(f"  speed overlay from {vel}: {np.nanmin(S):.1f} .. {np.nanmax(S):.0f} m/yr (toggle buttons; no-data above the 20 km/yr cut: {int(np.sum(~np.isfinite(S) & np.isfinite(Z)))} points)")
    for name, la, lo in marks:                  # --mark NAME LAT LON: a labelled dot on the surface
        mx, my = ps_xy(la, lo)
        mz = float(bilinear(Z, x[ix] / 1e3, y[iy] / 1e3, np.array([mx / 1e3]), np.array([my / 1e3]))[0])
        if not np.isfinite(mz):
            print(f"  mark {name} ({la}, {lo}): outside the box or no elevation there: left out")
            continue
        lift = 0.02 * zr * 120 / vexag               # just above the surface, whatever the exaggeration
        fig.add_trace(go.Scatter3d(x=[mx / 1e3], y=[my / 1e3], z=[mz + lift], mode="markers+text", text=[name],
                                   textposition="top center", textfont=dict(size=14, color="black"), showlegend=False,
                                   marker=dict(size=6, color="black", line=dict(color="white", width=2)),
                                   hovertemplate=f"{name}<br>{abs(la):.2f} S, {abs(lo):.2f} W<br>"
                                                 f"z {mz:.0f} m<extra></extra>"))
        print(f"  mark {name}: {la}, {lo} -> x {mx / 1e3:.0f} km, y {my / 1e3:.0f} km, surface {mz:.0f} m")
    fig.update_layout(
        title=f"REMA surface elevation ({vexag:g}x vertical), polar stereographic x {x0 / 1e3:.0f}..{x1 / 1e3:.0f}, "
              f"y {y0 / 1e3:.0f}..{y1 / 1e3:.0f} km",
        scene=dict(xaxis_title="x (km)", yaxis_title="y (km)", zaxis_title="z (m)", aspectmode="manual",
                   aspectratio=dict(x=1, y=yr / xr, z=vexag * zr / 1e3 / xr)),
        height=850, margin=dict(l=0, r=0, t=40, b=0))
    fig.write_html(out, include_plotlyjs="cdn", auto_open=False, post_script=post)
    print(f"{out}: {len(ix)} x {len(iy)} pixels, z {np.nanmin(Z):.0f} .. {np.nanmax(Z):.0f} m, {vexag:g}x vertical")


if __name__ == "__main__":
    main()
