"""Sentinel-1 TOPS bursts formed by backprojection: one burst on a ground grid (exact or factorized), one burst on
an SLC grid of zero-Doppler lines and slant-range samples (exact), and the selection of bursts and subswaths for a
wide-area image.

    col, meta = fastsar.io.read_sentinel1(safe, swath='IW2', burst=7, meta=True, orbit=poeorb)
    out = tops.ground_burst(col, meta, origin, nx, ny, spx, spy, e1, e2, method='factorized', backend='cuda')
    img = tops.slc_burst(col, meta, points, backend='cuda')               # points [lines, samples, 3]

Ground grid (e1 along the track). Each pulse weighs a pixel by the pixel's place in the pulse's steered beam over a
band of look angles (sentinel1.tops_beam): flat over the processed band, then a raised cosine over a margin `pad`
beyond it on either side, so the weight has no step that a factorized former would have to place between its
subapertures. The image is then brought to baseband with the steered beam's sine (moving.baseband: its phase is
stationary where the beam center crosses each pixel, which is the TOPS deramp), its azimuth spectrum along e1
multiplied by the product's window over the processed band (moving.band_limit: a rectangle by default, FastSAR's
unweighted product; ('hamming', 0.75) for ESA's), and the carrier put back. Exact and factorized formation then
differ only inside the margin, which the window removes.

SLC grid. Exact backprojection with the window in the kernel (a step at the band's edge costs exact
backprojection nothing): ESA's Hamming 0.75 over ESA's processed band with the antenna pattern divided out, so that
the image compares with ESA's SLC pixel by pixel, in ESA's phase convention (exp(-j 4 pi R0 / lambda) applied)."""
import numpy as np

from . import sentinel1 as s1

C = 299792458.0


def _range_window(S, coefficient):
    """S [P, K] weighted by a generalized Hamming window over the band (coefficient a; None: unweighted)."""
    if coefficient is None:
        return np.asarray(S, np.complex64)
    K = S.shape[1]
    k = np.arange(K)
    w = (coefficient - (1 - coefficient) * np.cos(2 * np.pi * k / (K - 1))).astype(np.float32)
    return (S * w[None]).astype(np.complex64)


def _window_values(window, x):
    """Azimuth window over x in [-1/2, 1/2]: None or 'uniform' a rectangle, ('hamming', a) or a number a."""
    if window is None or window == 'uniform':
        return np.where(np.abs(x) <= 0.5, 1.0, 0.0)
    a = float(window[1] if isinstance(window, (tuple, list)) else window)
    return np.where(np.abs(x) <= 0.5, a + (1 - a) * np.cos(2 * np.pi * x), 0.0)


def ground_burst(col, meta, origin, nx, ny, spx, spy, e1, e2, *, method='factorized', backend='auto', window=None,
                 range_window=None, bandwidth=None, pad=0.3, edge=None, antenna_length=12.3, moving_receiver=True,
                 doppler_shift=True, patch=(256, 256), info=None, baseband=False, T=16, doppler_kernel=False,
                 aux_cal=None, aux_ins=None, target_db=-40.0):
    """One burst (io.read_sentinel1(..., burst=k, meta=True)) on the ground grid origin + i spx e1 + j spy e2 (local
    frame, e1 along the track): dict(image [nx, ny] complex64, origin, e1, e2, spx, spy, band, beam, bandwidth, keep,
    notes). method 'exact' (fastsar.backproject) or 'factorized' (patches.form_mosaic); window the azimuth window over
    the processed band (default a rectangle; ('hamming', 0.75) ESA's); range_window a Hamming coefficient for the
    range band (None: unweighted); bandwidth the processed Doppler band (Hz; default ESA's for the subswath); pad the
    margin formed beyond it on either side (a fraction of it), of which the outer `edge` (default pad / 2) is a
    raised cosine to zero (a factorized former's final subapertures straddle the edge: the flat part beyond the kept
    band keeps their averaged weights off it); baseband=True leaves the image at baseband. doppler_shift: the chirp's
    range-Doppler coupling corrected in the image at baseband (_doppler_shift), or with doppler_kernel=True and method
    'exact' per pulse in the kernel. T: the factorized former's tile (16: its final subapertures short enough for the
    edges of a TOPS band); target_db the factorized former's predicted phase error (patches.form_mosaic)."""
    import time
    from . import moving
    from .bp import backproject, plane_points
    clock = [time.perf_counter()]
    timing = {}

    def lap(name):
        now = time.perf_counter()
        timing[name] = now - clock[0]
        clock[0] = now
    if method not in ('exact', 'factorized'):
        raise ValueError(f"method must be 'exact' or 'factorized', got {method!r}")
    name = meta['burst']['name']
    B = float(s1.AZIMUTH_BANDWIDTH[name] if bandwidth is None else bandwidth)
    # the formation weight is flat with soft edges and nothing else: the antenna pattern, like the window, is divided
    # out in the image's azimuth spectrum, where it is a function of frequency alone
    beam = s1.tops_beam(meta, bandwidth=B * (1 + 2 * pad), window=1.0, antenna_length=None,
                        moving_receiver=moving_receiver, doppler_shift=doppler_shift and method == 'exact' and doppler_kernel)
    edge = pad / 2 if edge is None else float(edge)
    beam['edge'] = edge / (1 + 2 * pad)
    S = _range_window(col['S'], range_window)
    e1, e2, origin = (np.asarray(v, np.float64) for v in (e1, e2, origin))
    if method == 'exact':
        pts = plane_points(nx, ny, spx, spy, e1, e2) + origin + (nx / 2.0) * spx * e1 + (ny / 2.0) * spy * e2
        img = backproject(S, meta['tx'], col['fmin'], col['df'], pts, rcv=meta['rcv'], ref=meta['ref'], backend=backend,
                          window=False, beam=beam)
    else:
        from . import patches
        u, w = s1.mosaic_beam(beam, meta['tx'], meta['rcv'])
        fx = dict(S=S, fmin=col['fmin'], df=col['df'], ref=meta['ref'])
        img = patches.form_mosaic(fx, col['ant'], origin, nx, ny, spx, spy, e1, e2, patch=patch, beam=u, umax=0.5, weight=w,
                                  backend=backend, info=info, T=T, track=s1.mosaic_track(meta, moving_receiver), target_db=target_db)
    lap('formation')
    # the beam model of the steered beam, at the processed band about the grid center's range
    c0, c1 = meta['beam']['band']
    center = origin + (nx // 2) * spx * e1 + (ny // 2) * spy * e2
    apc = 0.5 * (np.asarray(meta['tx']) + np.asarray(meta['rcv']))
    Rc = float(np.median(np.linalg.norm(center - apc, axis=1)))
    dsin = B * (c0 + c1 * Rc)
    bm = moving.beam_model(apc, apc + 1.0, meta['tx_time'], dsin, sine=meta['beam']['s'])
    K = col['S'].shape[1]
    band = (float(col['fmin']), float(col['fmin'] + (K - 1) * col['df']))
    out = dict(image=img, origin=origin, e1=e1, e2=e2, spx=float(spx), spy=float(spy), band=band, beam=bm, baseband=False,
               bandwidth=(B, None), notes=list(meta.get('notes', [])))
    # the processed band along e1 at the grid center: its width at the center frequency (cycles/m)
    # at grid points the burst illuminates (the center, or others for a grid it covers in part)
    gi, gj = np.meshgrid(np.linspace(0, nx - 1, 5), np.linspace(0, ny - 1, 5), indexing='ij')
    probe = np.concatenate([center[None], origin + gi.reshape(-1, 1) * spx * e1 + gj.reshape(-1, 1) * spy * e2])
    sp = moving.spectrum(bm, apc, band, K, probe, e1, e2, umax=1.0)
    lit = sp['b1'] > 0
    b1 = float(sp['b1'][lit][0]) if lit.any() else 0.0
    lap('beam model')
    if not b1 > 0:
        raise ValueError('the burst illuminates none of the grid: no processed band to keep')
    if b1 * spx > 1.0:
        raise ValueError(f'the processed band ({b1:.4f} cycles/m along the track) exceeds the grid sampling ({1 / spx:.4f})')
    moving.baseband(out)
    lap('baseband')
    if doppler_shift and not (method == 'exact' and doppler_kernel):
        _doppler_shift(out, meta, bm, b1, B)
        lap('doppler shift')
    k = np.fft.fftfreq(nx, spx)
    keep = _window_values(window, k / b1)
    if antenna_length:
        # the spectral component at k comes from the pulses that see a pixel at the place k / b1 in the band: their
        # look angles lie (k / b1) dsin from the beam center's, where the two-way pattern is sinc^2(L / lambda ...)
        ant = float(antenna_length) * s1.F_CARRIER / C
        keep = keep / np.sinc(ant * dsin * np.clip(k / b1, -0.5, 0.5)) ** 2
    out['image'] = moving.band_limit(out['image'], keep)
    lap('window')
    out['keep'] = dict(width=b1, window=window, antenna_length=antenna_length)
    if not baseband:
        moving.baseband(out, sign=+1)
        lap('carrier')
    if aux_cal is not None:
        from .bp import plane_points as _pp
        pts = _pp(nx, ny, spx, spy, e1, e2) + origin + (nx / 2.0) * spx * e1 + (ny / 2.0) * spy * e2
        out['image'] = (np.asarray(out['image']) * _gain_map(meta, pts, aux_cal, aux_ins)).astype(np.complex64)
        lap('gain')
    out['timing'] = timing
    out['notes'].append(f'azimuth band {B:.0f} Hz ({b1:.5f} cycles/m along the track) kept with window {window or "uniform"}, '
                        f'formed by {method} backprojection over {1 + 2 * pad:.2f} of it')
    return out


def slc_burst(col, meta, points, *, ranges=None, backend='auto', bandwidth=None, window=0.75, range_window=0.75,
              antenna_length=12.3, moving_receiver=True, doppler_shift=True, wavelength=None, aux_cal=None, aux_ins=None):
    """One burst by exact backprojection on the points [..., 3] (local frame) of an SLC grid of zero-Doppler lines
    and slant-range samples (sentinel1's native grid or an ESA annotation's), with ESA's processing by default:
    Hamming 0.75 over the processed band in azimuth (in the kernel) and over the chirp's band in range, the antenna
    pattern divided out; the pixels in ESA's phase convention, multiplied by exp(-j 4 pi R0 / lambda) with R0 the
    distance of each point from the antenna at its zero-Doppler time (the slant range of its sample): ranges, which
    broadcasts against the points' shape (an SLC grid's samples, [samples]), or computed from the orbit. aux_cal and
    aux_ins (ESA's AUX_CAL and AUX_INS products): ESA's elevation antenna pattern and range spreading loss
    corrections applied (sentinel1.range_gain); otherwise the image keeps both."""
    from .bp import backproject
    beam = s1.tops_beam(meta, bandwidth=bandwidth, window=window, antenna_length=antenna_length,
                        moving_receiver=moving_receiver, doppler_shift=doppler_shift)
    S = _range_window(col['S'], range_window)
    pts = np.asarray(points, np.float64)
    img = backproject(S, meta['tx'], col['fmin'], col['df'], pts, rcv=meta['rcv'], ref=meta['ref'], backend=backend,
                      window=False, beam=beam)
    lam = C / s1.F_CARRIER if wavelength is None else float(wavelength)
    R0 = _zero_doppler_range(meta, pts) if ranges is None else np.asarray(ranges, np.float64)
    img = img * np.exp(-4j * np.pi * R0 / lam)
    if aux_cal is not None:
        img = img * _gain_map(meta, pts, aux_cal, aux_ins)
    return img.astype(np.complex64)


def _gain_map(meta, pts, aux_cal, aux_ins, step=16):
    """sentinel1.range_gain on a grid of points [n0, n1, 3] (every step-th point, linear between; the gain changes
    slowly) or on points of any shape."""
    pol = meta.get('polarization', 'VV')
    pts = np.asarray(pts, np.float64)
    if pts.ndim != 3 or min(pts.shape[:2]) < 2 * step:
        return s1.range_gain(meta, pts, aux_cal, aux_ins, pol)
    from scipy.interpolate import RegularGridInterpolator
    n0, n1 = pts.shape[:2]
    i = np.unique(np.r_[np.arange(0, n0, step), n0 - 1])
    j = np.unique(np.r_[np.arange(0, n1, step), n1 - 1])
    g = s1.range_gain(meta, pts[np.ix_(i, j)], aux_cal, aux_ins, pol)
    I, J = np.meshgrid(np.arange(n0), np.arange(n1), indexing='ij')
    q = np.stack([I.ravel(), J.ravel()], -1)
    re = RegularGridInterpolator((i, j), g.real)(q).reshape(n0, n1)
    im = RegularGridInterpolator((i, j), g.imag)(q).reshape(n0, n1)
    return (re + 1j * im).astype(np.complex64)


def _zero_doppler_range(meta, pts):
    """Slant range (m) of points [..., 3] (local frame) from the orbit (meta['orbit'], the reader's state vectors) at
    their zero-Doppler times, by Newton's iteration on the Hermite orbit."""
    from .raw import hermite_orbit
    from .io import local_to_ecf
    ot, op, ov = meta['orbit']
    orb = hermite_orbit(ot, op, ov)
    q = local_to_ecf(np.asarray(pts, np.float64).reshape(-1, 3), meta)
    t = np.full(len(q), float(np.median(meta['tx_time'])))
    for _ in range(10):
        p, v = orb(t)
        h = 1e-3
        acc = (orb(t + h)[1] - orb(t - h)[1]) / (2 * h)
        w = q - p
        f = (w * v).sum(1)
        df = -(v * v).sum(1) + (w * acc).sum(1)
        t = t - f / df
    p, _ = orb(t)
    return np.linalg.norm(q - p, axis=1).reshape(np.shape(pts)[:-1])


def _doppler_shift(out, meta, bm, b1, B, sign=1.0):
    """The chirp's range-Doppler coupling corrected in a ground image at baseband (out, ground_burst's): the echo of
    a pixel whose look angle from broadside has sine sn arrives with its envelope kappa sn nearer (kappa = |v| f_c /
    K_r) and its carrier phase in place. At baseband the envelope moves alone: each line along e1 is shifted along e2
    by kappa s_c / (u . e2), s_c the sine where the steered beam crosses the line's middle and u . e2 the horizontal
    part of the line of sight across the grid, and each azimuth frequency k by kappa (k / b1) lambda B / (2 |v|) /
    (u . e2) more (the pixel's own sine across its band; b1 the band along e1, cycles/m). In place."""
    from . import moving
    from scipy import fft as sfft
    from .exact import _threads
    nw = _threads()
    img = np.asarray(out['image'])
    nx, ny = img.shape
    o, e1, e2 = out['origin'], out['e1'], out['e2']
    spx, spy = out['spx'], out['spy']
    tx = np.asarray(meta['tx'])
    speed = float(np.median(meta['beam']['speed']))
    kappa = speed * s1.F_CARRIER / float(meta['burst']['chirp_rate'])
    lam = C / s1.F_CARRIER
    rows = np.arange(0, nx + 31, 32).clip(max=nx - 1)
    X = o + rows[:, None] * spx * e1 + (ny // 2) * spy * e2
    xc = moving.center_time(bm, X)
    sc = np.interp(xc, bm['x'], bm['s'])                       # the beam center's sine at the crossing
    mid = 0.5 * (tx + np.asarray(meta['rcv']))[len(tx) // 2]
    c = o + (nx // 2) * spx * e1 + (ny // 2) * spy * e2
    ue2 = float(((c - mid) / np.linalg.norm(c - mid)) @ e2)    # dR = ue2 dy for a step dy along e2
    shift_rows = sign * kappa * np.interp(np.arange(nx), rows, sc) / ue2          # m along e2, per line
    ky = sfft.fftfreq(ny, spy)
    F = sfft.fft(img, axis=1, workers=nw)
    F *= np.exp(-2j * np.pi * ky[None, :] * shift_rows[:, None]).astype(np.complex64)
    kx = sfft.fftfreq(nx, spx)
    shift_k = sign * kappa * (kx / b1) * lam * B / (2 * speed) / ue2
    F = sfft.fft(F, axis=0, workers=nw)
    F *= np.exp(-2j * np.pi * ky[None, :] * shift_k[:, None]).astype(np.complex64)
    out['image'] = sfft.ifft(sfft.ifft(F, axis=0, workers=nw), axis=1, workers=nw).astype(np.complex64)


# ------------------------------------------------------------------------------------------------- grids

def zero_doppler_grid(meta, times, ranges, height=0.0, step=32):
    """Points [L, N, 3] (local frame of meta) at zero-Doppler times [L] (GPS s) and slant ranges [N] (m) from the
    reader's orbit (meta['orbit']), right-looking, at a height above the WGS-84 ellipsoid: exact every step-th range
    and at the last, cubic splines between (the zero-Doppler circle is smooth: under a micrometre over 32 samples)."""
    from scipy.interpolate import CubicSpline
    from .raw import hermite_orbit, zero_doppler_points
    from .io import ecf_to_local
    orb = hermite_orbit(*meta['orbit'])
    times, ranges = np.atleast_1d(np.asarray(times, np.float64)), np.atleast_1d(np.asarray(ranges, np.float64))
    pos, vel = orb(times)
    kk = np.unique(np.r_[np.arange(0, len(ranges), step), len(ranges) - 1])
    if len(kk) < 4:
        kk = np.arange(len(ranges))                      # few ranges: every one exactly
    out = np.empty((len(times), len(ranges), 3))
    for i in range(len(times)):
        P = zero_doppler_points(np.repeat(pos[i][None], len(kk), 0), np.repeat(vel[i][None], len(kk), 0), ranges[kk], 'right',
                                height=height)
        out[i] = CubicSpline(ranges[kk], P, axis=0)(ranges) if len(kk) < len(ranges) else P
    return ecf_to_local(out, meta)


def _crossing(meta, beam, pts):
    """For points [M, 3] (local frame): the fractional pulse index at which the burst's steered beam center crosses
    each (u = 0), and the half width of its processed band in pulses (np.nan where the beam never crosses)."""
    u, _ = s1.mosaic_beam(beam, meta['tx'], meta['rcv'])
    P = len(meta['tx'])
    pc, hw = np.full(len(pts), np.nan), np.full(len(pts), np.nan)
    for a in range(0, len(pts), 4096):
        g = u(slice(None), pts[a:a + 4096])                   # [P, m], decreasing with the pulse
        neg = g < 0
        first = np.argmax(neg, axis=0)
        ok = neg.any(0) & (first > 0)
        i = np.where(ok, first - 1, 0)
        col = np.arange(g.shape[1])
        g0, g1 = g[i, col], g[np.minimum(i + 1, P - 1), col]
        f = np.where(ok, g0 / np.where(g0 != g1, g0 - g1, 1.0), np.nan)
        pc[a:a + 4096] = np.where(ok, i + f, np.nan)
        hw[a:a + 4096] = np.where(ok, 0.5 / np.maximum(g0 - g1, 1e-12), np.nan)
    return pc, hw


def native_grid(meta, height=0.0, spacing=None):
    """The SLC grid of a burst by ESA's definitions, from Level-0 alone: lines every azimuth time interval (IW
    2.0555563 ms, EW 2.919195 ms) on a grid anchored at the ascending node time, over the zero-Doppler times at mid
    range whose whole processed band the burst's pulses hold; samples at ESA's SLC rate (12/7 of the reference
    frequency in IW, 2/3 in EW) from the window's start (internal delay removed) over the window less the chirp.
    -> dict(times [L] GPS s, taus [N] two-way slant range times, ranges [N] m, dt, fs, burst_id, mode)."""
    b = meta['burst']
    mode = b['name'][:2]
    dt, fs = s1.SLC_GRID[mode] if spacing is None else spacing
    n = int(np.floor((b['samples'] / b['fs'] - b['chirp_length']) * fs))
    taus = b['window'][0] + np.arange(n) / fs
    ranges = C * taus / 2
    beam = s1.tops_beam(meta, antenna_length=None, moving_receiver=False, doppler_shift=False)
    t = np.asarray(meta['tx_time'], np.float64)
    cand = np.arange(t[0] - 3.0, t[-1] + 3.0, 4 * dt)
    pts = zero_doppler_grid(meta, cand, [ranges[n // 2]], height=height)[:, 0]
    pc, hw = _crossing(meta, beam, pts)
    full = (pc - hw >= 0) & (pc + hw <= len(t) - 1)
    if not full.any():
        raise ValueError(f"burst {b['name']} {b['index']}: no zero-Doppler time at mid range holds the whole processed band")
    lo, hi = cand[full][0], cand[full][-1]
    anchor = b['anx'] if b.get('anx') is not None else 0.0
    k0, k1 = int(np.ceil((lo - anchor) / dt)), int(np.floor((hi - anchor) / dt))
    return dict(times=anchor + np.arange(k0, k1 + 1) * dt, taus=taus, ranges=ranges, dt=dt, fs=fs, burst_id=b.get('burst_id'),
                mode=mode)


def annotation_grid(annotation, burst):
    """The SLC grid of burst k of an ESA IW or EW SLC annotation file: dict(times [L] GPS s, taus [N], ranges [N],
    dt, fs, burst_id)."""
    import xml.etree.ElementTree as ET
    from .io import gps_seconds
    r = ET.parse(annotation).getroot()
    q = lambda p: r.find(p).text
    bl = r.findall('swathTiming/burstList/burst')
    b = bl[int(burst)]
    dt = float(q('imageAnnotation/imageInformation/azimuthTimeInterval'))
    fs = float(q('generalAnnotation/productInformation/rangeSamplingRate'))
    L, N = int(q('swathTiming/linesPerBurst')), int(q('swathTiming/samplesPerBurst'))
    taus = float(q('imageAnnotation/imageInformation/slantRangeTime')) + np.arange(N) / fs
    bid = b.find('burstId')
    return dict(times=gps_seconds(b.find('azimuthTime').text) + np.arange(L) * dt, taus=taus, ranges=C * taus / 2, dt=dt, fs=fs,
                burst_id=int(bid.text) if bid is not None else None)


# ------------------------------------------------------------------------------------------------- wide area

def scores(meta, pts):
    """How central points [M, 3] (local frame) lie in a burst: (azimuth, range) scores, 0 at the middle and 1 where
    the burst's pulses just hold the whole processed band (azimuth) or at the edge of the swath's window less the
    chirp (range); np.inf where the beam never crosses. A pixel takes the burst whose larger score is least."""
    b = meta['burst']
    beam = s1.tops_beam(meta, antenna_length=None, moving_receiver=False, doppler_shift=False)
    pc, hw = _crossing(meta, beam, pts)
    P = len(meta['tx'])
    half = 0.5 * (P - 1)
    az = np.abs(pc - half) / np.maximum(half - hw, 1.0)
    apc = 0.5 * (np.asarray(meta['tx']) + np.asarray(meta['rcv']))
    R = np.linalg.norm(pts - apc[P // 2], axis=1)
    r0 = C * b['window'][0] / 2
    r1 = r0 + C * (b['samples'] / b['fs'] - b['chirp_length']) / 2
    rg = np.abs(R - 0.5 * (r0 + r1)) / (0.5 * (r1 - r0))
    return np.where(np.isfinite(az), az, np.inf), rg


def _reframe(col, meta, frame):
    """A burst's collection and meta in another reader's local frame (frame: a meta with origin and R)."""
    Ra, oa = np.asarray(meta['R']), np.asarray(meta['origin'])
    Rb, ob = np.asarray(frame['R']), np.asarray(frame['origin'])
    pos = lambda x: ((np.asarray(x) @ Ra + oa) - ob) @ Rb.T
    rot = lambda x: (np.asarray(x) @ Ra) @ Rb.T
    m = dict(meta)
    m.update(tx=pos(meta['tx']), rcv=pos(meta['rcv']), origin=ob, R=Rb, srp_pulses=pos(meta['srp_pulses']))
    m['beam'] = dict(meta['beam'], d=rot(meta['beam']['d']))
    m['receive'] = dict(meta['receive'], vel=rot(meta['receive']['vel']))
    c = dict(col, ant=pos(col['ant']))
    return c, m


def form_sentinel1(path, *, orbit=None, polarization=None, swaths=None, bursts=None, grid='ground', spacing=(10.0, 5.0),
                   height=0.0, method='exact', backend='auto', window=None, troposphere=None, annotation=None,
                   tile=(2048, 4096), margin=64, quicklook=None, keep_image=True, progress=None, aux_cal=None, aux_ins=None,
                   overlap='select', target_db=-40.0):
    """Sentinel-1 IW or EW bursts from a Level-0 product (path as io.read_sentinel1) formed by backprojection.

    grid 'slc': each burst on its SLC grid of zero-Doppler lines and slant-range samples (native_grid, by ESA's
    definitions; or the matching burst of an ESA SLC annotation file given as annotation=, matched by sensing time),
    with ESA's processing of the subswath (slc_burst) -> list of dict(image, grid, burst, notes). grid 'ground':
    the bursts on one ground plane (e1 along the track, e2 across it away from the radar, at `height`, spacing
    (along, across) m) over their union, in tiles, each pixel from the burst and subswath it lies most centrally in
    (scores: ESA's deburst and merge at the middle of overlaps, per pixel; overlap='sum' instead adds every burst
    whose whole processed band covers the pixel, coherently), each burst formed by ground_burst
    (method 'exact' or 'factorized', window as there, the processed band ESA's) -> dict(image [nx, ny] (or None
    with keep_image=False), quicklook (power in quicklook = (la, lr) looks, if asked; quicklook_burst the burst, as an
    index into bursts, at each look's center, -1 for none), origin, e1, e2, spx, spy,
    meta (all bursts' pulses in one local frame), band, bandwidth, mode 'TOPS', timing, tiles, notes).
    swaths: subswath names (default all); bursts: (name, index) pairs (default every complete burst).
    troposphere: default 'model' on the ground grid and None on the SLC grid (ESA's SLCs keep it). aux_cal, aux_ins:
    ESA's AUX_CAL and AUX_INS products, for ESA's elevation antenna pattern and range spreading loss corrections
    (otherwise the images keep both, and the notes say so)."""
    if aux_cal is not None:
        aux_cal = s1.read_aux_cal(aux_cal) if not isinstance(aux_cal, dict) else aux_cal
        aux_ins = s1.read_aux_ins(aux_ins) if not isinstance(aux_ins, dict) else aux_ins
    import time
    from . import io
    from .bp import plane_points
    if method not in ('exact', 'factorized', 'both'):
        raise ValueError(f"method must be 'exact', 'factorized' or 'both', got {method!r}")
    if grid not in ('ground', 'slc'):
        raise ValueError(f"grid must be 'ground' or 'slc', got {grid!r}")
    if overlap not in ('select', 'sum'):
        raise ValueError(f"overlap must be 'select' or 'sum', got {overlap!r}")
    tropo = troposphere if troposphere is not None else ('model' if grid == 'ground' else None)
    listing = [b for b in io.sentinel1_bursts(path, polarization) if b['name'] in s1.ESA_PROCESSING and b['complete']
               and (swaths is None or b['name'] in swaths) and (bursts is None or (b['name'], b['index']) in set(map(tuple, bursts)))]
    if not listing:
        raise ValueError('no complete IW or EW burst selected')
    timing = dict(read=0.0, grid=0.0, formation=0.0)
    notes = []
    if grid == 'slc':
        results = []
        for b in listing:
            t0 = time.perf_counter()
            col, meta = io.read_sentinel1(path, polarization=polarization, swath=b['name'], burst=b['index'], meta=True, orbit=orbit,
                                          troposphere=tropo)
            t1 = time.perf_counter()
            if annotation is not None:
                g = _annotation_match(annotation, meta)
            else:
                g = native_grid(meta, height=height)
            pts = zero_doppler_grid(meta, g['times'], g['ranges'], height=height)
            t2 = time.perf_counter()
            band, aw, rw = s1.ESA_PROCESSING[b['name']]
            img = slc_burst(col, meta, pts, ranges=g['ranges'], backend=backend, bandwidth=band, window=aw, range_window=rw,
                            aux_cal=aux_cal, aux_ins=aux_ins)
            t3 = time.perf_counter()
            timing['read'] += t1 - t0
            timing['grid'] += t2 - t1
            timing['formation'] += t3 - t2
            results.append(dict(image=img, grid=g, burst=meta['burst'], notes=meta['notes'], meta=meta,
                                timing=dict(read=t1 - t0, grid=t2 - t1, formation=t3 - t2)))
            if progress:
                progress(f"{b['name']} burst {b['index']}: {img.shape}, formation {t3 - t2:.1f} s")
        return results
    # ground: every burst read once, in the first burst's frame
    cols, metas = [], []
    for b in listing:
        t0 = time.perf_counter()
        col, meta = io.read_sentinel1(path, polarization=polarization, swath=b['name'], burst=b['index'], meta=True, orbit=orbit,
                                      troposphere=tropo)
        if metas:
            col, meta = _reframe(col, meta, metas[0])
        cols.append(col)
        metas.append(meta)
        timing['read'] += time.perf_counter() - t0
    frame = metas[0]
    t0 = time.perf_counter()
    tx_all = np.concatenate([m['tx'] for m in metas])
    e1 = np.r_[metas[0]['tx'][-1, :2] - metas[0]['tx'][0, :2], 0.0]
    e1 /= np.linalg.norm(e1)
    e2 = np.array([-e1[1], e1[0], 0.0])
    mid = tx_all[len(tx_all) // 2]
    corners = []
    for m in metas:
        g = native_grid(m, height=height)
        c = zero_doppler_grid(m, g['times'][[0, -1]], g['ranges'][[0, -1]], height=height).reshape(-1, 3)
        corners.append(c)
    boxes = corners
    corners = np.concatenate(corners)
    if np.mean((corners - mid) @ e2) < 0:
        e2 = -e2
    zc = float(np.median(corners[:, 2]))
    a1, a2 = (corners - mid) @ e1, (corners - mid) @ e2
    spx, spy = (float(v) for v in spacing)
    nx = int(np.ceil((a1.max() - a1.min()) / spx)) + 1
    ny = int(np.ceil((a2.max() - a2.min()) / spy)) + 1
    origin = mid + a1.min() * e1 + a2.min() * e2
    origin[2] = zc
    # each burst's footprint as pixel bounds, to score only the bursts that can reach a tile
    bbox = []
    for c in boxes:
        b1_, b2_ = (c - origin) @ e1 / spx, (c - origin) @ e2 / spy
        bbox.append((b1_.min(), b1_.max(), b2_.min(), b2_.max()))
    timing['grid'] += time.perf_counter() - t0
    both = method == 'both'
    image = np.zeros((nx, ny), np.complex64) if keep_image and not both else None
    la, lr = quicklook if quicklook else (0, 0)
    ql = np.zeros((-(-nx // la), -(-ny // lr)), np.float64) if quicklook else None       # sums, then means
    qn = np.zeros(ql.shape, np.int64) if quicklook else None
    qk = np.full(ql.shape, -1, np.int16) if quicklook else None                           # the burst at each look's center
    tiles = []
    tx_, ty_ = tile
    for i0 in range(0, nx, tx_):
        for j0 in range(0, ny, ty_):
            ti, tj = min(tx_, nx - i0), min(ty_, ny - j0)
            # the tile with margins (the image-domain steps transform across the tile)
            I0, J0 = i0 - margin, j0 - margin
            TI, TJ = ti + 2 * margin, tj + 2 * margin
            o_t = origin + I0 * spx * e1 + J0 * spy * e2
            step = 32
            ci, cj = np.arange(0, TI + step - 1, step).clip(max=TI - 1), np.arange(0, TJ + step - 1, step).clip(max=TJ - 1)
            CI, CJ = np.meshgrid(ci, cj, indexing='ij')
            cp = o_t + CI.reshape(-1, 1) * spx * e1 + CJ.reshape(-1, 1) * spy * e2
            sc = np.full((len(metas), CI.size), np.inf)
            for k, m in enumerate(metas):
                lo1, hi1, lo2, hi2 = bbox[k]
                if hi1 < I0 or lo1 > I0 + TI or hi2 < J0 or lo2 > J0 + TJ:
                    continue
                az, rg = scores(m, cp)
                sc[k] = np.maximum(az, rg)
            if not np.isfinite(sc).any() or (sc.min(0) > 1).all():
                continue
            from scipy.interpolate import RegularGridInterpolator
            fi, fj = np.arange(TI), np.arange(TJ)
            FI, FJ = np.meshgrid(fi, fj, indexing='ij')
            best = np.full((TI, TJ), np.inf, np.float32)
            pick = np.full((TI, TJ), -1, np.int16)
            inside = {}
            for k in range(len(metas)):
                if not (sc[k] <= 1.2).any():
                    continue
                s_k = np.where(np.isfinite(sc[k]), sc[k], 10.0).reshape(CI.shape)
                f = RegularGridInterpolator((ci.astype(float), cj.astype(float)), s_k, bounds_error=False, fill_value=None)
                v = f(np.stack([FI.ravel(), FJ.ravel()], -1)).reshape(TI, TJ).astype(np.float32)
                better = (v < best) & (v <= 1.0)
                best = np.where(better, v, best)
                pick = np.where(better, k, pick)
                if overlap == 'sum' and (v <= 1.0).any():
                    inside[k] = v <= 1.0
            tile_img = np.zeros((TI, TJ), np.complex64)
            tile_ex = np.zeros((TI, TJ), np.complex64) if both else None
            ft, fe, area = {}, {}, {}
            for k in (sorted(inside) if overlap == 'sum' else np.unique(pick[pick >= 0])):
                # the burst is formed only over the part of the tile it supplies (within the kept core), with the
                # margin about it for the image-domain steps
                mk = inside[k] if overlap == 'sum' else pick == k
                core_k = mk[margin:margin + ti, margin:margin + tj]
                if not core_k.any():
                    continue
                rr, cc = np.nonzero(core_k.any(1))[0], np.nonzero(core_k.any(0))[0]
                a0, a1 = max(0, rr[0]), min(TI, rr[-1] + 1 + 2 * margin)
                b0, b1 = max(0, cc[0]), min(TJ, cc[-1] + 1 + 2 * margin)
                o_k = o_t + a0 * spx * e1 + b0 * spy * e2
                sub = (slice(a0, a1), slice(b0, b1))
                for meth in (('factorized', 'exact') if both else (method,)):
                    t1 = time.perf_counter()
                    o = ground_burst(cols[k], metas[k], o_k, a1 - a0, b1 - b0, spx, spy, e1, e2, method=meth, backend=backend,
                                     window=window, aux_cal=aux_cal, aux_ins=aux_ins, target_db=target_db)
                    img = np.asarray(o['image'])
                    dt_ = time.perf_counter() - t1
                    acc = tile_ex if (meth == 'exact' and both) else tile_img
                    if overlap == 'sum':
                        acc[sub] += np.where(mk[sub], img, 0)
                    else:
                        acc[sub] = np.where(mk[sub], img, acc[sub])
                    if meth == 'exact' and both:
                        fe[int(k)] = dt_
                        timing['exact'] = timing.get('exact', 0.0) + dt_
                    else:
                        ft[int(k)] = dt_
                        timing['formation'] += dt_
                        area[int(k)] = (a1 - a0) * (b1 - b0)
            core = tile_img[margin:margin + ti, margin:margin + tj]
            err = None
            if both:
                cex = tile_ex[margin:margin + ti, margin:margin + tj]
                den = float(np.sum(np.abs(cex) ** 2))
                err = (float(np.sum(np.abs(core - cex) ** 2)), den)
            if image is not None:
                image[i0:i0 + ti, j0:j0 + tj] = core
            if ql is not None:
                # looks on the image's own grid of la by lr pixels, a look that straddles tiles summed from both
                p = np.abs(core).astype(np.float64) ** 2
                rs = np.r_[0, np.nonzero(np.diff(np.arange(i0, i0 + ti) // la))[0] + 1]
                cs = np.r_[0, np.nonzero(np.diff(np.arange(j0, j0 + tj) // lr))[0] + 1]
                r0, c0 = i0 // la, j0 // lr
                ql[r0:r0 + len(rs), c0:c0 + len(cs)] += np.add.reduceat(np.add.reduceat(p, rs, axis=0), cs, axis=1)
                qn[r0:r0 + len(rs), c0:c0 + len(cs)] += np.outer(np.diff(np.r_[rs, ti]), np.diff(np.r_[cs, tj]))
                ci_ = np.arange(r0, r0 + len(rs)) * la + la // 2 - i0
                cj_ = np.arange(c0, c0 + len(cs)) * lr + lr // 2 - j0
                ii, jj = (ci_ >= 0) & (ci_ < ti), (cj_ >= 0) & (cj_ < tj)
                qk[r0 + np.nonzero(ii)[0][:, None], c0 + np.nonzero(jj)[0][None, :]] = \
                    pick[margin + ci_[ii][:, None], margin + cj_[jj][None, :]]
            tiles.append(dict(i0=i0, j0=j0, ni=ti, nj=tj, bursts=[(listing[k]['name'], listing[k]['index']) for k in ft], seconds=ft,
                              exact_seconds=fe, pixels=area, error=err, valid=float(np.mean(pick[margin:margin + ti, margin:margin + tj] >= 0))))
            if progress:
                progress(f'tile {i0},{j0} of {nx}x{ny}: bursts {[listing[k]["name"] + "/" + str(listing[k]["index"]) for k in ft]}, '
                         f'{sum(ft.values()):.1f} s')
    bw = _ground_bandwidth(metas, origin + (nx / 2.0) * spx * e1 + (ny / 2.0) * spy * e2, e1, e2, height)
    order = np.argsort(np.concatenate([m['tx_time'] for m in metas]))
    meta = dict(frame)
    for key in ('tx', 'rcv', 'tx_time'):
        meta[key] = np.concatenate([m[key] for m in metas])[order]
    meta['mode'] = 'TOPS'
    K = cols[0]['S'].shape[1]
    band = (float(cols[0]['fmin']), float(cols[0]['fmin'] + (K - 1) * cols[0]['df']))
    win = window[1] if isinstance(window, (tuple, list)) else window
    notes = notes + [f'{b["name"]} burst {b["index"]}: ' + '; '.join(m['notes'][1:]) for b, m in zip(listing, metas)]
    notes.append('elevation antenna pattern and range spreading loss corrected (AUX_CAL, AUX_INS)' if aux_cal is not None else
                 'no elevation antenna pattern or range spreading loss correction (no AUX_CAL and AUX_INS given)')
    if ql is not None:
        ql = (ql / np.maximum(qn, 1)).astype(np.float32)
    return dict(image=image, quicklook=ql, quicklook_burst=qk, origin=origin, e1=e1, e2=e2, spx=spx, spy=spy, meta=meta, band=band,
                bandwidth=bw, window=(win, None), mode='TOPS', timing=timing, tiles=tiles,
                bursts=[(b['name'], b['index']) for b in listing], burst_ids=[m['burst'].get('burst_id') for m in metas],
                notes=notes, method=method, overlap=overlap, troposphere=tropo)


def _annotation_match(annotation, meta):
    """The grid of the burst of an ESA SLC annotation (a file of the burst's subswath) whose sensing time is the
    burst's first packet's."""
    import xml.etree.ElementTree as ET
    from .io import gps_seconds
    r = ET.parse(annotation).getroot()
    for k, b in enumerate(r.findall('swathTiming/burstList/burst')):
        if abs(gps_seconds(b.find('sensingTime').text) - meta['burst']['t_first']) < 1e-3:
            return annotation_grid(annotation, k)
    raise ValueError(f"{annotation}: no burst with the sensing time of {meta['burst']['name']} burst {meta['burst']['index']}")


# ------------------------------------------------------------------------------------------------- products

def _ground_bandwidth(metas, center, e1, e2, height=0.0):
    """Nominal spatial bandwidths (cycles/m) of a ground product along e1 and e2 at a point (local frame): the
    processed Doppler band of the burst nearest it over the speed of the zero-Doppler point along the plane, and the
    chirp's band times 2 / c times the line of sight's horizontal part along e2."""
    best = min(range(len(metas)), key=lambda k: float(np.max(np.r_[scores(metas[k], center[None])])))
    m = metas[best]
    B = s1.ESA_PROCESSING[m['burst']['name']][0]
    t = float(np.median(m['tx_time']))
    apc = 0.5 * (np.asarray(m['tx']) + np.asarray(m['rcv']))[len(m['tx']) // 2]
    R = float(np.linalg.norm(center - apc))
    p = zero_doppler_grid(m, [t - 0.5, t + 0.5], [R], height=height)[:, 0]
    vg = float(abs((p[1] - p[0]) @ e1))
    u = (center - apc) / R
    Br = abs(float(m['burst']['chirp_rate'])) * float(m['burst']['chirp_length'])
    return (B / vg, 2.0 * Br / C * abs(float(u @ e2)))


def write_ground(out, path, *, formats=('sicd',), geotiff_spacing=None, crs=None):
    """Write form_sentinel1's ground product (grid 'ground', keep_image=True): 'sicd' a SICD of the complex image on
    its plane (fastsar.products.write_sicd: Grid.Type PLANE; one center of aperture time for the image, so SICD's
    range-Doppler projection is exact on the plane and approximate off it), 'geotiff' the amplitude resampled to a
    north-up map (products.geocode_image; crs default the scene's UTM zone), and always a JSON sidecar (path +
    '.json') with the bursts, the tiles' burst choice, the corrections and the notes. path without extension.
    -> list of the files written."""
    import json
    from . import products
    if out.get('image') is None:
        raise ValueError('the product holds no image: form it with keep_image=True')
    files = []
    if 'sicd' in formats:
        products.write_sicd(path + '.nitf', out)
        files.append(path + '.nitf')
    if 'geotiff' in formats:
        g = products.geocode_image(out, spacing=geotiff_spacing, crs=crs)
        products.write_geotiff(path + '.tif', **g)
        files.append(path + '.tif')
    side = dict(product='FastSAR Sentinel-1 TOPS ground image', bursts=[list(b) for b in out['bursts']],
                burst_ids=out.get('burst_ids'), method=out.get('method'), overlap=out.get('overlap'),
                origin_local=np.asarray(out['origin']).tolist(), e1=np.asarray(out['e1']).tolist(), e2=np.asarray(out['e2']).tolist(),
                spacing=[out['spx'], out['spy']], shape=list(np.shape(out['image'])), frame=dict(
                    origin_ecef=np.asarray(out['meta']['origin']).tolist(), R=np.asarray(out['meta']['R']).tolist()),
                band_hz=list(out['band']), bandwidth_cycles_per_m=list(out['bandwidth']), window=list(out.get('window') or []),
                troposphere=out.get('troposphere'), tiles=[dict(i0=t['i0'], j0=t['j0'], ni=t['ni'], nj=t['nj'],
                                                                bursts=[list(b) for b in t['bursts']]) for t in out['tiles']],
                notes=out['notes'])
    with open(path + '.json', 'w') as fh:
        json.dump(side, fh, indent=1)
    files.append(path + '.json')
    return files


def slc_doppler(meta, grid, height=0.0, step=(16, 64)):
    """The azimuth spectrum's center of each pixel of a burst on an SLC grid (grid: native_grid's or
    annotation_grid's dict): the Doppler (Hz, ESA's sign: positive approaching) of the pixel at the pulse where the
    steered beam center crosses it, every step-th line and sample, and per sample its straight-line fit against
    zero-Doppler time about the burst's middle line, the deramp of ESA's TOPS products (S1-TN-MDA-52-7445):
    phase -pi kt (t - t_ref)^2 - 2 pi fdc (t - t_ref). -> dict(lines, samples, doppler [l, s], t_ref, kt [s], fdc [s])."""
    L, N = len(grid['times']), len(grid['ranges'])
    li = np.unique(np.r_[np.arange(0, L, step[0]), L - 1])
    si = np.unique(np.r_[np.arange(0, N, step[1]), N - 1])
    pts = zero_doppler_grid(meta, grid['times'][li], grid['ranges'][si], height=height)
    beam = s1.tops_beam(meta, antenna_length=None, moving_receiver=False, doppler_shift=False)
    pc, _ = _crossing(meta, beam, pts.reshape(-1, 3))
    apc = 0.5 * (np.asarray(meta['tx'], np.float64) + np.asarray(meta['rcv'], np.float64))
    t = np.asarray(meta['tx_time'], np.float64)
    vel = np.gradient(apc, t, axis=0)
    P = len(t)
    k = np.clip(np.nan_to_num(pc, nan=-1.0), 0, P - 1)
    a = np.stack([np.interp(k, np.arange(P), apc[:, c]) for c in range(3)], -1)
    v = np.stack([np.interp(k, np.arange(P), vel[:, c]) for c in range(3)], -1)
    w = pts.reshape(-1, 3) - a
    lam = C / s1.F_CARRIER
    fd = (2.0 / lam) * np.sum(v * w, 1) / np.linalg.norm(w, axis=1)
    fd = np.where(np.isfinite(pc), fd, np.nan).reshape(len(li), len(si))
    t_ref = float(grid['times'][L // 2])
    tt = grid['times'][li] - t_ref
    kt, fdc = np.full(len(si), np.nan), np.full(len(si), np.nan)
    for j in range(len(si)):
        ok = np.isfinite(fd[:, j])
        if ok.sum() >= 2:
            kt[j], fdc[j] = np.polyfit(tt[ok], fd[ok, j], 1)
    return dict(lines=li, samples=si, doppler=fd, t_ref=t_ref, kt=kt, fdc=fdc)


def write_slc(result, path, *, meta=None, height=0.0):
    """Write one burst of form_sentinel1(grid='slc') (an element of its list): the complex image as a GeoTIFF
    (path + '.tif', complex64, lines down the rows, samples across, with ground control points at the grid's
    zero-Doppler points every 64 lines and 256 samples at `height`) and a JSON sidecar (path + '.json': the grid's
    first zero-Doppler time (GPS s), line interval, first two-way slant range time, sampling rate, the burst and its
    ID, the processing, and with meta (the burst's reader meta) the deramp of slc_doppler). Needs rasterio.
    -> list of the files written."""
    import json
    from . import _deps
    from .io import ecf_to_geodetic, local_to_ecf
    _deps.require('rasterio')
    import rasterio
    from rasterio.control import GroundControlPoint
    img = np.asarray(result['image'], np.complex64)
    g = result['grid']
    gcps = []
    if meta is not None:
        L, N = img.shape
        li = np.unique(np.r_[np.arange(0, L, 64), L - 1])
        si = np.unique(np.r_[np.arange(0, N, 256), N - 1])
        pts = local_to_ecf(zero_doppler_grid(meta, g['times'][li], g['ranges'][si], height=height), meta)
        lat, lon, h = ecf_to_geodetic(pts.reshape(-1, 3))
        I, J = np.meshgrid(li, si, indexing='ij')
        gcps = [GroundControlPoint(row=float(i) + 0.5, col=float(j) + 0.5, x=float(x), y=float(y), z=float(z))
                for i, j, x, y, z in zip(I.ravel(), J.ravel(), np.ravel(lon), np.ravel(lat), np.ravel(h))]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', rasterio.errors.NotGeoreferencedWarning)     # located by its control points
        with rasterio.open(path + '.tif', 'w', driver='GTiff', height=img.shape[0], width=img.shape[1], count=1, dtype='complex64',
                           compress='deflate') as dst:
            dst.write(img[None])
            if gcps:
                dst.gcps = (gcps, 'EPSG:4979')
    b = result['burst']
    side = dict(product='FastSAR Sentinel-1 TOPS SLC burst', subswath=b['name'], burst_index=b['index'], burst_id=g.get('burst_id'),
                first_line_time_gps=float(g['times'][0]), line_interval=float(g['dt']), lines=int(img.shape[0]),
                first_sample_two_way_time=float(g['taus'][0]), sampling_rate=float(g['fs']), samples=int(img.shape[1]),
                phase_convention='ESA: pixel times exp(-j 4 pi R0 / lambda), R0 the slant range of its sample',
                processing=dict(zip(('azimuth_band_hz', 'azimuth_window', 'range_window'), s1.ESA_PROCESSING[b['name']])),
                notes=result.get('notes'))
    if meta is not None:
        d = slc_doppler(meta, g, height=height)
        side['deramp'] = dict(t_ref_gps=d['t_ref'], samples=d['samples'].tolist(), kt_hz_per_s=d['kt'].tolist(),
                              fdc_hz=d['fdc'].tolist(), grid_lines=d['lines'].tolist(),
                              doppler_hz=np.where(np.isfinite(d['doppler']), d['doppler'], None).tolist(),
                              formula='phase(t, sample) = -pi kt (t - t_ref)^2 - 2 pi fdc (t - t_ref), kt and fdc linear between samples')
    with open(path + '.json', 'w') as fh:
        json.dump(side, fh, indent=1)
    return [path + '.tif', path + '.json']
