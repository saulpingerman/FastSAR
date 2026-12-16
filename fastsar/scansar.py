"""ScanSAR from raw data: every burst formed by exact backprojection on one map grid, the looks of each beam
combined with the azimuth antenna pattern, the beams flattened and joined.

    out = fastsar.form_scansar('ALPSRS104252900-L1.0', spacing=50.0)          # ALOS PALSAR WB1 or WB2, level 1.0
    fastsar.products.write_geotiff('scene.tif', out['data'], out['transform'], out['crs'])

A ScanSAR radar illuminates one beam (sub-swath) for a burst of a few hundred pulses, then the next, and returns
to a beam before the ground it left has passed out of its azimuth beam: a point is seen by several bursts of one
beam, each time through a different part of the azimuth pattern and over a different part of its Doppler history.
A burst is a short aperture (0.15 s, 1 km for PALSAR) that resolves lambda r / (2 L) along track (about 100 m)
over the whole footprint of the azimuth beam (20 km), so its image is formed directly on the output grid:
fastsar.backproject on the map pixels inside the burst's footprint, whose heights are the ellipsoid's, a constant
or a DEM's (the image is then terrain corrected by construction). No azimuth spectrum is unfolded and no burst is
resampled; the geometry is the pulse's own (orbit state vectors, range gate, line times).

Footprint of a burst: the pixels whose slant range at mid burst lies in the burst's range window, and whose sine
of the look angle from the zero-Doppler plane, u = v . (x - a) / (|v| |x - a|), lies within azimuth_fraction of the
band the PRF samples, |u - u_c| <= azimuth_fraction lambda PRF / (4 |v|) (beyond it the burst's image is the
azimuth ambiguity of the main beam).

Looks. Burst b of a beam gives the power p_b(x) = |image_b(x)|^2 (summed over range_looks sub-bands of the chirp),
an estimate of sigma(x) g_b(x) with g_b the two-way power pattern of the azimuth beam at u,
g = sinc^4(L_a (u - u_c) / lambda) for an antenna of length L_a. The beam's estimate is sum_b p_b / sum_b g_b,
which removes the scalloping a plain average of the looks would show. Beams: each beam's estimate is divided by a
smooth range profile (a quadratic in dB of the slant range fitted to the beam's median power, its level set so
that neighbouring beams agree where they overlap), and the beams are averaged in their overlaps with weights
that fall to zero at the edges of each range window. The profile is empirical (it stands for the elevation
pattern, the range spreading and the mean incidence-angle trend of the scene): the result is not radiometrically
calibrated.

Burst interface. A reader supplies `bursts(path)` (a list of dicts with index, beam, prf and valid) and
`read(path, index)` -> (col, meta) with meta's tx, rcv, ref, tx_velocity (local frame), slant_range (near, far) and
burst (the list's entry): io.palsar_bursts and io.read_palsar(burst=) by default, another pair through reader=.
The beam center is one value per burst (a fixed beam); a beam steered within the burst needs it per pulse.
"""
import time

import numpy as np

from . import io
from . import _warnings

__all__ = ['form_scansar', 'burst_power', 'footprint', 'pattern']

C = 299792458.0
ANTENNA_LENGTH = {'ALOS': 8.9}          # m, azimuth length of the antenna, by collector


def _taylor(n, sll=35.0, nbar=4):
    from scipy.signal.windows import taylor
    return taylor(n, nbar=nbar, sll=sll, norm=False).astype(np.float32) if n > 1 else np.ones(1, np.float32)


def _map_functions(crs):
    """(forward(lon, lat) -> x, y; inverse(x, y) -> lon, lat; geographic) for a map crs; rasterio for other than
    longitude and latitude."""
    if str(crs).upper() in ('EPSG:4326', 'OGC:CRS84'):
        ident = lambda a, b: (np.asarray(a, np.float64), np.asarray(b, np.float64))
        return ident, ident, True
    from . import _deps
    _deps.require('rasterio')
    from rasterio.warp import transform as warp

    def fwd(lon, lat):
        s = np.shape(lon)
        x, y = warp('EPSG:4326', crs, np.ravel(lon), np.ravel(lat))
        return np.reshape(x, s), np.reshape(y, s)

    def inv(x, y):
        s = np.shape(x)
        lon, lat = warp(crs, 'EPSG:4326', np.ravel(x), np.ravel(y))
        return np.reshape(lon, s), np.reshape(lat, s)
    return fwd, inv, False


def pattern(u, wavelength, antenna_length):
    """Two-way power pattern of a uniformly illuminated antenna of the given length at the sine u of the angle from
    its boresight plane: sinc^4(L u / lambda)."""
    return np.sinc(antenna_length * np.asarray(u, np.float64) / wavelength) ** 4


def footprint(meta, wavelength, azimuth_fraction=0.8, squint=0.0):
    """The range and azimuth limits of a burst: (near, far) slant range (m) and (low, high) of the sine u of the
    look angle from the zero-Doppler plane, the band azimuth_fraction of the PRF about the beam center `squint`
    (a sine)."""
    v = float(np.linalg.norm(meta['tx_velocity'], axis=1).mean())
    half = azimuth_fraction * wavelength * meta['burst']['prf'] / (4.0 * v)
    return tuple(meta['slant_range']), (squint - half, squint + half)


def burst_power(col, meta, points, *, range_looks=1, window=True, backend='auto', upsample=8):
    """The power of one burst's image at points [N, 3] (the burst's local frame): the sum over range_looks equal
    sub-bands of the chirp of |fastsar.backproject|^2, the pulses and the frequencies of each sub-band under Taylor
    windows (window=False: none). -> float32 [N]."""
    from .bp import backproject
    S = col['S']
    P, K = S.shape
    L = max(1, int(range_looks))
    Kl = K // L
    wp = _taylor(P) if window else np.ones(P, np.float32)
    wk = _taylor(Kl) if window else np.ones(Kl, np.float32)
    out = np.zeros(len(points), np.float32)
    for l in range(L):
        k0 = (K - L * Kl) // 2 + l * Kl
        Sl = S[:, k0:k0 + Kl] * (wp[:, None] * wk[None, :])
        img = backproject(Sl, meta['tx'], col['fmin'] + k0 * col['df'], col['df'], points, rcv=meta['rcv'], ref=meta['ref'],
                          backend=backend, upsample=upsample, window=False)
        out += img.real ** 2 + img.imag ** 2
    return out


def _robust_quadratic(x, y, iterations=6):
    """Coefficients (c0, c1, c2) of y ~ c0 + c1 x + c2 x^2 by iteratively reweighted least squares (Huber)."""
    A = np.stack([np.ones_like(x), x, x * x], 1)
    w = np.ones_like(y)
    c = np.zeros(3)
    for _ in range(iterations):
        c, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
        r = y - A @ c
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        w = np.sqrt(np.minimum(1.0, 1.5 * s / np.maximum(np.abs(r), 1e-12)))
    return c


def form_scansar(path, *, spacing=50.0, crs=None, bounds=None, height=0.0, beams=None, bursts=None, polarization=None,
                 range_looks=4, azimuth_fraction=0.8, squint=0.0, antenna_length=None, window=True, flatten=True,
                 backend='auto', troposphere='model', upsample=8, reader=None, progress=None):
    """Form a ScanSAR scene from raw data on a north-up map grid (see the module docstring).

    path: an ALOS PALSAR WB1 or WB2 level 1.0 product (directory, zip or IMG- file). spacing: the map pixel in crs
    units (m for a projected crs; one number or (x, y)). crs: default the UTM zone of the scene center ('EPSG:4326'
    for longitude and latitude, spacing then in degrees; other crs need rasterio). bounds: (xmin, ymin, xmax, ymax)
    in crs units, default the footprint of the bursts formed. height: the surface the pixels lie on, m above the
    WGS-84 ellipsoid: a number or a function dem(lat, lon) (products.read_dem); with a DEM the image is terrain
    corrected. beams: the beams (scan numbers) to form, default all; bursts: the burst indices to form, default
    all. range_looks: sub-bands of the chirp whose powers are summed (4 of PALSAR's 14 MHz give 43 m slant range
    resolution, about the along-track resolution of a burst). azimuth_fraction: the part of the PRF band of each
    burst that is used. squint: the sine of the beam center's angle from the zero-Doppler plane, one number or
    {beam: number} (PALSAR is yaw steered: 0). antenna_length: m, default by collector (PALSAR 8.9). flatten: divide
    each beam by its fitted range profile and level the beams in their overlaps. backend: fastsar.backproject's.
    troposphere: the reader's. reader: (bursts(path), read(path, index)) in place of PALSAR's. progress: a function
    called with (bursts done, bursts) after each burst.

    -> dict(data [rows, cols] float32 (amplitude: the square root of the multilooked power; NaN where no burst
    looks; row 0 north), transform (affine: rasterio's Affine, or its six coefficients without rasterio; pixel
    corners), crs, looks [rows, cols] float32 (the sum of the pattern weights of the looks), beam [rows, cols] int8
    (the beam with the largest weight, 0 none), profiles ({beam: dict(range, db, fit, offset)}), bursts (the entries
    formed, each with seconds and pixels), notes, meta (collector, scene, polarization, wavelength), timing (seconds:
    total), and seconds, the same total (deprecated: read timing['total'])."""
    t_start = time.time()
    if reader is None:
        list_bursts = lambda p: io.palsar_bursts(p, polarization)
        read = lambda p, i: io.read_palsar(p, polarization=polarization, burst=i, meta=True, troposphere=troposphere)
    else:
        list_bursts, read = reader
    table = list_bursts(path)
    if not table:
        raise ValueError(f'{path}: no ScanSAR bursts (a stripmap product forms with form_cphd)')
    sel = [b for b in table if (beams is None or b['beam'] in set(np.atleast_1d(beams).tolist()))
           and (bursts is None or b['index'] in set(np.atleast_1d(bursts).tolist()))
           and b['valid'][1] - b['valid'][0] >= 8]
    if not sel:
        raise ValueError('no burst selected: beams and bursts leave none')
    notes = []
    # the first burst read gives the wavelength and the collector; every burst's footprint corners give the bounds
    col0, meta0 = read(path, sel[len(sel) // 2]['index'])
    K0 = col0['S'].shape[1]
    lam = C / (col0['fmin'] + K0 / 2 * col0['df'])
    La = float(antenna_length if antenna_length is not None else ANTENNA_LENGTH.get(str(meta0.get('collector', '')).strip(), 0.0))
    if La <= 0:
        raise ValueError(f"antenna_length: none known for collector {meta0.get('collector')!r}; give it in meters")
    # the first and last bursts of each beam selected: their footprints give the bounds (the track is smooth between
    # them) and their mean position the default map zone
    seen = {meta0['burst']['index']: meta0}
    ends = {}
    for b in sel:
        ends.setdefault(b['beam'], [b, b])[1] = b
    if bounds is None or crs is None:
        for pair in ends.values():
            for b in pair:
                if b['index'] not in seen:
                    seen[b['index']] = read(path, b['index'])[1]
    lat0, lon0, _ = (float(np.ravel(v)[0]) for v in io.ecf_to_geodetic(np.mean([m['origin'] for m in seen.values()], 0)))
    if crs is None:
        crs = f'EPSG:{(32600 if lat0 >= 0 else 32700) + int((lon0 + 180) // 6) % 60 + 1}'
    fwd, inv, geographic = _map_functions(crs)
    sp = np.ravel(np.asarray(spacing, np.float64))
    sx, sy = (float(sp[0]), float(sp[0])) if sp.size == 1 else (float(sp[0]), float(sp[1]))
    if sx <= 0 or sy <= 0:
        raise ValueError(f'spacing must be positive, got {spacing!r}')
    sq = (lambda b: float(squint.get(b, 0.0))) if isinstance(squint, dict) else (lambda b: float(squint))
    hfun = height if callable(height) else (lambda la, lo: np.full(np.shape(la), float(height)))

    def surface(lat, lon):
        h = np.asarray(hfun(lat, lon), np.float64)
        return np.where(np.isfinite(h), h, 0.0)

    def corners_of(meta, margin=1.05):
        """Map coordinates of the corners of a burst's footprint: the near and far range at the azimuth limits."""
        (rn, rf), (ul, uh) = footprint(meta, lam, azimuth_fraction, sq(meta['burst']['beam']))
        m = len(meta['tx']) // 2
        a = 0.5 * (meta['tx'][m] + meta['rcv'][m])
        v = meta['tx_velocity'][m] / np.linalg.norm(meta['tx_velocity'][m])
        up = np.array([0.0, 0.0, 1.0])
        right = np.cross(v, up)
        right /= np.linalg.norm(right)
        side = np.sign(-(a @ right)) or 1.0              # the scene (the local origin) is on this side of the track
        pts = []
        for r in (rn - 1500.0, rf + 1500.0):
            g = np.sqrt(max(r * r - a[2] ** 2, 1.0))     # ground distance on the local tangent plane, enough for bounds
            for u in (margin * ul - 0.002, margin * uh + 0.002):
                pts.append(np.array([a[0], a[1], 0.0]) + side * g * right + r * u * v * np.array([1.0, 1.0, 0.0]))
        lat, lon, _ = io.ecf_to_geodetic(io.local_to_ecf(np.array(pts), meta))
        return fwd(lon, lat)

    if bounds is None:
        xs, ys = [], []
        for pair in ends.values():
            for b in pair:
                x, y = corners_of(seen[b['index']])
                xs.append(x), ys.append(y)
        xs, ys = np.concatenate(xs), np.concatenate(ys)
        bounds = (xs.min(), ys.min(), xs.max(), ys.max())
    xmin, ymin, xmax, ymax = (float(v) for v in bounds)
    cols, rows = int(np.ceil((xmax - xmin) / sx)), int(np.ceil((ymax - ymin) / sy))
    if cols < 1 or rows < 1:
        raise ValueError(f'bounds {bounds!r} hold no pixel at spacing {spacing!r}')
    from . import memory as _mem
    used = sorted({b['beam'] for b in sel})
    need = 4 * rows * cols * (3 * len(used) + 4)
    if need > 0.8 * _mem.host_available():
        raise MemoryError(f'the {rows} x {cols} map of {len(used)} beams needs about {need / 2**30:.0f} GiB of host memory: '
                          'give a coarser spacing= or smaller bounds=')
    notes.append(f'map grid {rows} x {cols} at {sx:g} x {sy:g} ({crs}), {len(sel)} bursts of beams {used}, {range_looks} range looks, '
                 f'azimuth band {azimuth_fraction:.2f} of the PRF, antenna {La:g} m')
    # per beam: the sum of the looks' powers, of their pattern weights, and of the weights times the slant range
    num = {k: np.zeros((rows, cols), np.float32) for k in used}
    den = {k: np.zeros((rows, cols), np.float32) for k in used}
    rsum = {k: np.zeros((rows, cols), np.float32) for k in used}
    span = {}
    done = []
    nu = 48                                               # bins of the look sine across the band used, per beam
    upow = {k: np.zeros(nu) for k in used}
    ucnt = {k: np.zeros(nu) for k in used}
    uhalf = {}
    for nb, b in enumerate(sel):
        t0 = time.time()
        col, meta = (col0, meta0) if b['index'] == meta0['burst']['index'] else read(path, b['index'])
        (rn, rf), (ul, uh) = footprint(meta, lam, azimuth_fraction, sq(b['beam']))
        span[b['beam']] = (min(rn, span.get(b['beam'], (rn, rf))[0]), max(rf, span.get(b['beam'], (rn, rf))[1]))
        x, y = corners_of(meta)
        j0, j1 = max(0, int(np.floor((x.min() - xmin) / sx))), min(cols, int(np.ceil((x.max() - xmin) / sx)) + 1)
        i0, i1 = max(0, int(np.floor((ymax - y.max()) / sy))), min(rows, int(np.ceil((ymax - y.min()) / sy)) + 1)
        entry = dict(b, seconds=0.0, pixels=0)
        done.append(entry)
        if j1 - j0 < 1 or i1 - i0 < 1:
            continue
        # the block's pixel centers on the surface, in the burst's local frame
        X, Y = np.meshgrid(xmin + (np.arange(j0, j1) + 0.5) * sx, ymax - (np.arange(i0, i1) + 0.5) * sy)
        lon, lat = inv(X, Y)
        pts = io.ecf_to_local(io.geodetic_to_ecf(lat.ravel(), lon.ravel(), surface(lat, lon).ravel()), meta)
        m = len(meta['tx']) // 2
        a = 0.5 * (meta['tx'][m] + meta['rcv'][m])
        v = meta['tx_velocity'][m] / np.linalg.norm(meta['tx_velocity'][m])
        w = pts - a
        r = np.linalg.norm(w, axis=1)
        u = (w @ v) / r
        guard = 2.0 * C / (2.0 * K0 * col0['df']) * range_looks              # two range cells of a look inside the window
        keep = np.nonzero((r > rn + guard) & (r < rf - guard) & (u >= ul) & (u <= uh))[0]
        if keep.size == 0:
            continue
        p = burst_power(col, meta, pts[keep], range_looks=range_looks, window=window, backend=backend, upsample=upsample)
        g = pattern(u[keep] - sq(b['beam']), lam, La).astype(np.float32)
        ii, jj = np.divmod(keep, j1 - j0)
        k = b['beam']
        uhalf[k] = 0.5 * (uh - ul)
        q = np.clip(((u[keep] - ul) / (uh - ul) * nu).astype(np.int64), 0, nu - 1)
        upow[k] += np.bincount(q, p, nu)
        ucnt[k] += np.bincount(q, None, nu)
        num[k][i0 + ii, j0 + jj] += p
        den[k][i0 + ii, j0 + jj] += g
        rsum[k][i0 + ii, j0 + jj] += g * r[keep].astype(np.float32)
        entry.update(seconds=time.time() - t0, pixels=int(keep.size))
        if progress is not None:
            progress(nb + 1, len(sel))
    # each beam's estimate, flattened by its range profile; the beams leveled in their overlaps and joined
    floor = 0.02                                          # least sum of pattern weights for a pixel to count
    est, rng, profiles = {}, {}, {}
    for k in used:
        ok = den[k] > floor
        est[k] = np.where(ok, num[k] / np.where(ok, den[k], 1.0), np.nan).astype(np.float32)
        rng[k] = np.where(ok, rsum[k] / np.where(ok, den[k], 1.0), np.nan).astype(np.float32)
        del num[k], rsum[k]
        profiles[k] = dict(offset=0.0)
        if k in uhalf and np.all(ucnt[k] > 0):
            # the beam center the looks show: the shift of the model pattern that fits the mean power against u
            uc = (np.arange(nu) + 0.5) / nu * 2 * uhalf[k] - uhalf[k] + sq(k)
            pdb = 10.0 * np.log10(upow[k] / ucnt[k])
            trial = np.linspace(-0.4, 0.4, 161) * uhalf[k]
            cost = [np.var(pdb - 10.0 * np.log10(pattern(uc - sq(k) - t, lam, La))) for t in trial]
            profiles[k].update(u=uc, u_db=pdb - pdb.max(), beam_center=float(sq(k) + trial[int(np.argmin(cost))]),
                               beam_fit_db=float(np.sqrt(np.min(cost))))
        if not flatten or not ok.any():
            continue
        rk, pk = rng[k][ok], est[k][ok]
        good = pk > 0
        edges = np.linspace(span[k][0], span[k][1], 97)
        which = np.digitize(rk[good], edges) - 1
        db = 10.0 * np.log10(pk[good])
        cen, med = [], []
        for q in range(96):
            s = which == q
            if s.sum() >= 50:
                cen.append(0.5 * (edges[q] + edges[q + 1])), med.append(np.median(db[s]))
        if len(cen) < 6:
            continue
        cen, med = np.array(cen), np.array(med)
        mid, half = 0.5 * (span[k][0] + span[k][1]), 0.5 * (span[k][1] - span[k][0])
        c = _robust_quadratic((cen - mid) / half, med)
        c[2] = min(c[2], 0.0)                             # a beam's profile falls away from its center, never rises
        profiles[k].update(range=cen, db=med, fit=c, mid=mid, half=half)
        xr = (rng[k] - mid) / half
        est[k] = (est[k] / 10.0 ** ((c[0] + c[1] * xr + c[2] * xr * xr) / 10.0)).astype(np.float32)
    if flatten and len(used) > 1:
        # level neighbouring beams where both look: the median ratio (dB) over their overlap, chained from the first
        for k0, k1 in zip(used[:-1], used[1:]):
            both = np.isfinite(est[k0]) & np.isfinite(est[k1]) & (est[k0] > 0) & (est[k1] > 0)
            if both.sum() >= 200:
                d = float(np.median(10.0 * np.log10(est[k1][both] / est[k0][both])))
                profiles[k1]['offset'] = d                # dB above its (leveled) neighbour before leveling
                est[k1] = (est[k1] * 10.0 ** (-d / 10.0)).astype(np.float32)
            else:
                notes.append(f'beams {k0} and {k1} do not overlap on the map: not leveled')
    total = np.zeros((rows, cols), np.float32)
    wsum = np.zeros((rows, cols), np.float32)
    looks = np.zeros((rows, cols), np.float32)
    best = np.zeros((rows, cols), np.float32)
    beam = np.zeros((rows, cols), np.int8)
    for k in used:
        ok = np.isfinite(est[k])
        half = 0.5 * (span[k][1] - span[k][0])
        # weights that fall linearly to zero over the outer tenth of the range window, times the looks' weights
        edge = np.clip((half - np.abs(np.where(ok, rng[k], span[k][0]) - 0.5 * (span[k][0] + span[k][1]))) / (0.1 * half), 0.02, 1.0)
        w = np.where(ok, den[k] * edge, 0.0).astype(np.float32)
        total += np.where(ok, est[k], 0.0) * w
        wsum += w
        looks += np.where(ok, den[k], 0.0)
        beam[w > best] = k
        best = np.maximum(best, w)
        del est[k], rng[k], den[k]
    data = np.where(wsum > 0, np.sqrt(total / np.where(wsum > 0, wsum, 1.0)), np.nan).astype(np.float32)
    coef = (sx, 0.0, xmin, 0.0, -sy, ymax)
    try:
        from rasterio.transform import Affine
        transform = Affine(*coef)
    except ImportError:
        transform = coef
    if flatten:
        notes.append('beams flattened by fitted range profiles and leveled in their overlaps (empirical, not a calibration)')
    total = time.time() - t_start
    return _warnings.DeprecatedKeys(dict(
        data=data, transform=transform, crs=crs, looks=looks, beam=beam, profiles=profiles, bursts=done, notes=notes,
        meta=dict(collector=meta0.get('collector'), scene=meta0.get('core_name'), polarization=meta0.get('polarization'),
                  wavelength=lam, start=meta0.get('start'), antenna_length=La),
        timing=dict(total=total), seconds=total), old=dict(seconds="out['timing']['total']"))
