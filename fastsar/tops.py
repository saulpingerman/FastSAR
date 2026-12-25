"""Sentinel-1 TOPS bursts formed by exact backprojection: one burst on a ground grid or on an SLC grid of
zero-Doppler lines and slant-range samples, the selection of bursts and subswaths for a wide-area image, its
radiometric normalization to beta nought, and the product writers.

    col, meta = fastsar.io.read_sentinel1(safe, swath='IW2', burst=7, meta=True, orbit=poeorb)
    former = tops.BurstFormer(col, meta, backend='cuda')                  # range profiles kept on the device
    img = former.plane(origin, nx, ny, spx, spy, e1, e2)                  # any part of a ground plane
    slc = tops.slc_burst(col, meta, points, backend='cuda')               # points [lines, samples, 3]
    out = fastsar.form_sentinel1(safe, orbit=poeorb, aux_cal=cal, aux_ins=ins)        # a whole datatake

Each pulse weighs a pixel by the pixel's place in the pulse's steered beam over a band of look angles
(sentinel1.tops_beam), in the kernel: the window over the processed Doppler band (a rectangle for FastSAR's
unweighted ground product; ESA's Hamming window on the SLC grid), divided by the azimuth antenna pattern, with the
receiver at each pixel's own delay and the chirp's Doppler range shift. A step at the band's edge costs exact
backprojection nothing, and since a TOPS pixel is seen by about an eighth of its burst's pulses the kernels skip the
rest by block of pixels. On the SLC grid the image is in ESA's phase convention (exp(-j 4 pi R0 / lambda) applied)
and compares with ESA's SLC pixel by pixel."""
import numpy as np

from . import _warnings
from . import sentinel1 as s1

__all__ = ['form_sentinel1', 'BurstFormer', 'ground_burst', 'slc_burst', 'native_grid', 'annotation_grid',
           'zero_doppler_grid', 'grid_heights', 'radiometry', 'noise_floor', 'slc_doppler', 'slc_sicd',
           'write_ground', 'write_slc']

C = 299792458.0
BACKENDS = ('auto', 'cpu', 'cuda')      # the backends Sentinel-1 bursts form on


def _burst_backend(backend, what):
    """The backend of a burst former, 'cpu' or 'cuda': 'auto' takes the GPU where CuPy has one, else the CPU (a TPU
    host's included). The jax and tpu backends have no burst former in this release (planned for 1.1), and are
    refused with a ValueError that says so."""
    from .api import _resolved, BACKENDS as ALL
    if backend in ('jax', 'tpu'):
        raise ValueError(f"{what}: Sentinel-1 bursts form on the 'cpu' and 'cuda' backends only; the {backend} backend "
                         "has no burst former in this release (planned for FastSAR 1.1). On a TPU VM use backend='cpu'")
    if backend == 'metal' or backend not in ALL:
        raise ValueError(f"{what}: backend must be one of {', '.join(map(repr, BACKENDS))}, not {backend!r}")
    b = _resolved(backend)
    return b if b in ('cpu', 'cuda') else 'cpu'


def _on_threads(fn, n, chunk, align=1, offset=0):
    """fn(a, b) for the rows [0, n) in pieces of about `chunk` rows on the threads the process may use (NumPy's
    loops release the interpreter), the pieces' edges at rows r with (offset + r) a multiple of `align`."""
    from concurrent.futures import ThreadPoolExecutor
    from .exact import _threads
    chunk = max(int(align), int(chunk) // int(align) * int(align))
    first = (-offset) % align
    edges = sorted({0, n} | set(range(first, n, chunk)))
    pieces = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    nt = min(_threads(), len(pieces))
    if nt <= 1:
        for a, b in pieces:
            fn(a, b)
        return
    with ThreadPoolExecutor(nt) as pool:
        list(pool.map(lambda ab: fn(*ab), pieces))


def _range_hamming(S, coefficient):
    """S [P, K] weighted by a generalized Hamming window over the band (coefficient a; None: unweighted)."""
    if coefficient is None:
        return np.asarray(S, np.complex64)
    K = S.shape[1]
    k = np.arange(K)
    w = (coefficient - (1 - coefficient) * np.cos(2 * np.pi * k / (K - 1))).astype(np.float32)
    return (S * w[None]).astype(np.complex64)


def _hamming(window):
    """The coefficient a of an azimuth window a + (1 - a) cos(2 pi u): None or 'uniform' 1 (a rectangle),
    ('hamming', a) or a number a."""
    if window is None or window == 'uniform':
        return 1.0
    return float(window[1] if isinstance(window, (tuple, list)) else window)


class BurstFormer:
    """One TOPS burst (io.read_sentinel1(..., burst=k, meta=True)) prepared for exact backprojection on 'cpu' or
    'cuda', with everything in the kernel (sentinel1.tops_beam): the azimuth window over the processed band, the
    antenna pattern's inverse, the receiver at each pixel's own delay and the chirp's Doppler range shift. The
    kernel skips the pulses whose beam misses a block of pixels (a TOPS pixel is seen by about an eighth of its
    burst's pulses), and the range profiles of each 256 pulses are computed once, at first use, and kept (on the
    device for 'cuda') until release(). Both devices work in single precision by block of 256 pixels (block centers
    and their terms per pulse in float64, the pixels' offsets in float32; about -65 dB of float64);
    precision='float64' on 'cpu' is backproject's reference kernel. plane() forms any part of a plane grid; window: the azimuth window (None a
    rectangle, FastSAR's unweighted product; ('hamming', 0.75) ESA's); range_hamming a Hamming coefficient for the
    range band (None: unweighted); bandwidth the processed Doppler band (Hz; default ESA's for the subswath)."""
    CHUNK = 256

    def __init__(self, col, meta, *, backend='auto', bandwidth=None, window=None, range_hamming=None, antenna_length=12.3,
                 moving_receiver=True, doppler_shift=True, upsample=8, precision='float32'):
        from . import bp
        backend = _burst_backend(backend, 'BurstFormer')
        if precision not in ('float32', 'float64') or (precision == 'float64' and backend != 'cpu'):
            raise ValueError("precision is 'float32', or 'float64' on 'cpu'")
        self.backend, self.precision, self._device = backend, precision, None
        if backend == 'cuda':
            import cupy
            self._device = int(cupy.cuda.Device().id)              # where its calls run
        P, K = col['S'].shape
        self.P = P
        self.beam = bp._beam(s1.tops_beam(meta, bandwidth=bandwidth, window=_hamming(window), antenna_length=antenna_length,
                                          moving_receiver=moving_receiver, doppler_shift=doppler_shift), P)
        self.S = _range_hamming(col['S'], range_hamming)
        self.tx = np.ascontiguousarray(meta['tx'], np.float64)
        self.rcv = np.ascontiguousarray(meta['rcv'], np.float64)
        self.ref = np.ascontiguousarray(meta['ref'], np.float64)
        self.trop = meta.get('troposphere')        # the reader's removed delay: each block takes its own (plane())
        self.nfft = 1 << int(np.ceil(np.log2(upsample * K)))
        self.inv_dr = 2.0 * float(col['df']) * self.nfft / C
        self.kcyc = 2.0 * (float(col['fmin']) + (K // 2) * float(col['df'])) / C
        self._rc = {}
        self.seconds = dict(profiles=0.0, kernel=0.0)

    def release(self):
        """Drop the range profiles (and the device's copies). To be called when no other thread's plane() is under way."""
        self._rc.clear()

    def _chunk(self, c):
        """The pulses [256 c, 256 (c + 1)) ready for the kernel: their range profiles, positions and beam."""
        import time
        from . import bp
        if c not in self._rc:
            t0 = time.perf_counter()
            sl = slice(c * self.CHUNK, min(self.P, (c + 1) * self.CHUNK))
            b = self.beam
            mv = b['rcv_vel'] is not None
            if self.backend == 'cuda':
                import cupy as cp
                f8 = lambda v: cp.asarray(v, cp.float64)
                rc = bp.range_compress(cp.asarray(self.S[sl], cp.complex64), self.nfft, xp=cp).astype(cp.complex64)
                cp.cuda.Device().synchronize()
                self._rc[c] = (rc, np.int32(sl.stop - sl.start), f8(self.tx[sl]), f8(self.rcv[sl]), f8(self.ref[sl]), f8(b['d'][sl]),
                               f8(b['s'][sl]), f8(b['rcv_vel'][sl]) if mv else cp.uint64(0),
                               f8(b['rcv_delay'][sl]) if mv else cp.uint64(0),
                               f8(b['range_shift'][sl]) if b['range_shift'] is not None else cp.uint64(0))
            else:
                rc = np.ascontiguousarray(bp.range_compress(self.S[sl], self.nfft), np.complex64)
                c8 = lambda v: None if v is None else np.ascontiguousarray(v[sl])
                if self.precision == 'float64':                 # the reference kernel takes the two parts apart
                    rc = (np.ascontiguousarray(rc.real), np.ascontiguousarray(rc.imag))
                self._rc[c] = (rc, sl.stop - sl.start, c8(self.tx), c8(self.rcv), c8(self.ref), c8(b['d']), c8(b['s']),
                               c8(b['rcv_vel']), c8(b['rcv_delay']), c8(b['range_shift']))
            self.seconds['profiles'] += time.perf_counter() - t0
        return self._rc[c]

    def plane(self, origin, n0, n1, sp0, sp1, e1, e2, mask=None):
        """The burst's image [n0, n1] (complex64; a CuPy array on 'cuda') at the points origin + i sp0 e1 + j sp1 e2
        (local frame). mask [n0, n1] (bool, NumPy or CuPy): only the blocks of 256 pixels that hold a True pixel are
        formed; the others stay zero. On 'cuda' the work runs on the GPU the former was made on, and the image is there."""
        from ._xp import here, on_device
        with on_device(self._device):
            return self._plane(origin, n0, n1, sp0, sp1, e1, e2, here(mask))

    def _plane(self, origin, n0, n1, sp0, sp1, e1, e2, mask):
        import os
        import time
        from . import bp
        xp = np
        if self.backend == 'cuda':
            import cupy as xp
        origin, e1, e2 = (np.asarray(v, np.float64) for v in (origin, e1, e2))
        a = min((2 ** k for k in range(9)), key=lambda a: max(a * sp0, (256 // a) * sp1))
        b = 256 // a
        nb0, nb1 = -(-n0 // a), -(-n1 // b)
        if mask is None:
            sel = np.arange(nb0 * nb1)
        else:
            m = xp.zeros((nb0 * a, nb1 * b), bool)
            m[:n0, :n1] = xp.asarray(mask)
            sel = xp.nonzero(m.reshape(nb0, a, nb1, b).any(axis=(1, 3)).ravel())[0]
            sel = sel.get() if xp is not np else sel
        cpu32 = self.backend == 'cpu' and self.precision != 'float64'
        full = None if cpu32 else xp.zeros((nb0 * nb1, 256), np.complex64)
        if self.backend == 'cpu' and len(sel):
            # along the track within a column of blocks: neighbours along the track read the same samples of the same
            # pulses' profiles (a megabyte a block), which then stay in the cache from one block to the next; across
            # the track every block's megabyte came from memory
            sel = sel[np.lexsort((sel // nb1, sel % nb1))]
        if len(sel):
            ci = (np.arange(nb0) * a + (a - 1) / 2.0) * sp0
            cj = (np.arange(nb1) * b + (b - 1) / 2.0) * sp1
            cen = origin + ci[sel // nb1, None] * e1 + cj[sel % nb1, None] * e2
            if self.trop is not None:
                # the troposphere delay of each block of 256 pixels (a few tens of meters across, over which it
                # changes by well under a millimeter) in place of the one the reader removed at mid swath: the
                # block is formed where its echoes put it (io._troposphere_offset)
                from .io import _troposphere_offset
                off, los = _troposphere_offset(self.trop, self.tx, cen, self.rcv)
                cen = cen + off[:, None] * los
            ia, jb = np.meshgrid((np.arange(a) - (a - 1) / 2.0) * sp0, (np.arange(b) - (b - 1) / 2.0) * sp1, indexing='ij')
            pat = ia.reshape(-1, 1) * e1 + jb.reshape(-1, 1) * e2
            if os.environ.get('FASTSAR_BEAM_GATE', '1') != '0':
                blo, bhi = bp._beam_span(self.beam, self.tx, self.rcv, cen, np.full(len(cen), float(np.linalg.norm(pat, axis=1).max())),
                                         xp=xp)
            else:
                blo, bhi = np.zeros(len(cen), np.int64), np.full(len(cen), self.P, np.int64)
            t0 = time.perf_counter()
            chunks = [c for c in range(-(-self.P // self.CHUNK))
                      if ((blo < min(self.P, (c + 1) * self.CHUNK)) & (bhi > c * self.CHUNK)).any()]
            res = (self._cuda if self.backend == 'cuda' else self._cpu)(cen, pat, blo.astype(np.int32), bhi.astype(np.int32), chunks)
            if xp is not np:
                xp.cuda.Device().synchronize()            # the kernel's time, for seconds
            self.seconds['kernel'] += time.perf_counter() - t0
            if not cpu32:
                full[sel] = res
        if cpu32:
            # the kernel's blocks (real and imaginary parts, in the order formed) into the image, a few rows of
            # blocks at a time on threads
            img = np.empty((nb0 * a, nb1 * b), np.complex64)
            if len(sel):
                ore, oim = res
                order = np.argsort(sel, kind='stable')
                rows = sel[order] // nb1
            else:
                order = rows = np.zeros(0, np.int64)

            def put(i0, i1):
                ks = order[np.searchsorted(rows, i0):np.searchsorted(rows, i1)]
                tmp = np.zeros((i1 - i0, nb1, a, b), np.complex64)
                if len(ks):
                    br, bc = sel[ks] // nb1 - i0, sel[ks] % nb1
                    tmp.real[br, bc] = ore[ks].reshape(-1, a, b)
                    tmp.imag[br, bc] = oim[ks].reshape(-1, a, b)
                img[i0 * a:i1 * a] = tmp.transpose(0, 2, 1, 3).reshape((i1 - i0) * a, nb1 * b)
            _on_threads(put, nb0, max(1, 32 // a))
            return img[:n0, :n1]
        return full.reshape(nb0, nb1, a, b).transpose(0, 2, 1, 3).reshape(nb0 * a, nb1 * b)[:n0, :n1]

    def _cuda(self, cen, pat, blo, bhi, chunks):
        import cupy as cp
        from . import bp
        k = cp.RawKernel(bp._CUDA_BEAM_SRC, 'bp_blocks_beam', options=('-use_fast_math',))
        b = self.beam
        nb = len(cen)
        out = cp.zeros(nb * 256, cp.complex64)
        cen_d = cp.asarray(cen, cp.float64)
        d_d = cp.tile(cp.asarray(pat, cp.float32).reshape(-1), nb)
        blo_d, bhi_d = cp.asarray(blo), cp.asarray(bhi)
        for c in chunks:
            rc, n, tx, rcv, ref, d, sb, rv, rd, rs = self._chunk(c)
            k((nb,), (256,), (rc, n, np.int32(self.nfft), tx, rcv, ref, cen_d, d_d, np.float64(self.inv_dr), np.float64(self.kcyc),
                              d, sb, np.float64(b['w0']), np.float64(b['w1']), np.float64(b['a']), np.float64(b['antenna']), rv, rd, rs,
                              np.float64(b['edge']), blo_d, bhi_d, np.int32(c * self.CHUNK), out))
        return out.reshape(nb, 256)

    def _cpu(self, cen, pat, blo, bhi, chunks):
        from . import bp
        b = self.beam
        ptr = lambda v: None if v is None else v.ctypes.data
        if self.precision == 'float64':                         # the reference kernel, point by point
            L = bp._cpu()
            pts = np.ascontiguousarray((cen[:, None, :] + pat[None]).reshape(-1, 3))
            N = len(pts)
            plo, phi = np.repeat(blo, 256), np.repeat(bhi, 256)
            ore, oim = np.zeros(N), np.zeros(N)
            for c in chunks:
                (re, im), n, tx, rcv, ref, d, sb, rv, rd, rs = self._chunk(c)
                L.bp_points_beam(re, im, n, self.nfft, tx, ptr(rcv), ref, pts, N, self.inv_dr, self.kcyc, d, sb, b['w0'], b['w1'],
                                 b['a'], b['antenna'], ptr(rv), ptr(rd), ptr(rs), b['edge'], plo.ctypes.data, phi.ctypes.data,
                                 c * self.CHUNK, ore, oim)
            return (ore + 1j * oim).astype(np.complex64).reshape(len(cen), 256)
        L = bp._cpu_blocks()
        nb = len(cen)
        cen = np.ascontiguousarray(cen, np.float64)
        d = np.ascontiguousarray(pat, np.float32)
        ore, oim = np.zeros(nb * 256, np.float32), np.zeros(nb * 256, np.float32)
        for c in chunks:
            rc, n, tx, rcv, ref, dv, sb, rv, rd, rs = self._chunk(c)
            L.bp_blocks_beam_f32(rc, n, self.nfft, tx, ptr(rcv), ref, cen, d, 1, nb, self.inv_dr, self.kcyc, dv, sb, b['w0'],
                                 b['w1'], b['a'], b['antenna'], ptr(rv), ptr(rd), ptr(rs), b['edge'], blo.ctypes.data,
                                 bhi.ctypes.data, c * self.CHUNK, ore, oim)
        return ore.reshape(nb, 256), oim.reshape(nb, 256)


def ground_burst(col, meta, origin, nx, ny, spx, spy, e1, e2, *, backend='auto', window=None, range_hamming=None,
                 bandwidth=None, antenna_length=12.3, moving_receiver=True, doppler_shift=True):
    """One burst (io.read_sentinel1(..., burst=k, meta=True)) on the ground grid origin + i spx e1 + j spy e2 (local
    frame, e1 along the track) by exact backprojection (BurstFormer, whose keywords these are) -> image [nx, ny]
    complex64."""
    f = BurstFormer(col, meta, backend=backend, bandwidth=bandwidth, window=window, range_hamming=range_hamming,
                    antenna_length=antenna_length, moving_receiver=moving_receiver, doppler_shift=doppler_shift)
    img = f.plane(origin, nx, ny, spx, spy, e1, e2)
    f.release()
    return img.get() if hasattr(img, 'get') else img


def slc_burst(col, meta, points, *, ranges=None, backend='auto', bandwidth=None, window=0.75, range_hamming=0.75,
              antenna_length=12.3, moving_receiver=True, doppler_shift=True, wavelength=None, aux_cal=None, aux_ins=None,
              aux_pp1=None, nadir=None):
    """One burst by exact backprojection on the points [..., 3] (local frame) of an SLC grid of zero-Doppler lines
    and slant-range samples (sentinel1's native grid or an ESA annotation's), with ESA's processing by default:
    Hamming 0.75 over the processed band in azimuth (in the kernel) and over the chirp's band in range, the antenna
    pattern divided out; the pixels in ESA's phase convention, multiplied by exp(-j 4 pi R0 / lambda) with R0 the
    distance of each point from the antenna at its zero-Doppler time (the slant range of its sample): ranges, which
    broadcasts against the points' shape (an SLC grid's samples, [samples]), or computed from the orbit. aux_cal and
    aux_ins (ESA's AUX_CAL and AUX_INS products): the image in ESA's digital numbers, |DN|^2 = beta nought times
    sentinel1.DN_SCALE^2 (237 in IW, 543 in EW: the dn and, at absoluteCalibrationConstant 1, the betaNought of
    ESA's calibration annotation), by radiometry (aux_pp1, ESA's AUX_PP1: the processor's gain of each beam; nadir:
    sentinel1.range_gain's); otherwise the image keeps the elevation pattern and its own gain.
    Either way the loss of the steered beam toward the burst's ends is taken out (radiometry: descalloping).
    backend: 'cpu', 'cuda' or 'auto' (the jax and tpu backends are refused: no burst former in this release)."""
    from .bp import backproject
    backend = _burst_backend(backend, 'slc_burst')
    beam = s1.tops_beam(meta, bandwidth=bandwidth, window=window, antenna_length=antenna_length,
                        moving_receiver=moving_receiver, doppler_shift=doppler_shift)
    S = _range_hamming(col['S'], range_hamming)
    pts = np.asarray(points, np.float64)
    none = ~np.isfinite(pts).all(-1)
    if none.any():                                       # pixels without a point (zero_doppler_grid): left 0
        if none.all():
            raise ValueError('slc_burst: no point of the grid has a position')
        pts = np.where(none[..., None], pts[~none][len(pts[~none]) // 2], pts)
    img = backproject(S, meta['tx'], col['fmin'], col['df'], pts, rcv=meta['rcv'], ref=meta['ref'], backend=backend,
                      window=False, beam=beam, troposphere=meta.get('troposphere'))
    lam = C / s1.F_CARRIER if wavelength is None else float(wavelength)
    R0 = _zero_doppler_range(meta, pts) if ranges is None else np.asarray(ranges, np.float64)
    img = img * np.exp(-4j * np.pi * R0 / lam)
    img = img * ((s1.DN_SCALE[meta['burst']['name'][:2]] if aux_cal is not None else 1.0) *
                 _radiometry_map(meta, pts, aux_cal, aux_ins, bandwidth=bandwidth, window=window, range_hamming=range_hamming,
                                 aux_pp1=aux_pp1, nadir=nadir))
    if none.any():
        img[none] = 0
    return img.astype(np.complex64)


def _radiometry_map(meta, pts, aux_cal=None, aux_ins=None, step=16, **kw):
    """radiometry on a grid of points [n0, n1, 3] (every step-th point, bilinear between: the factor changes
    slowly) or on points of any shape."""
    pts = np.asarray(pts, np.float64)
    if pts.ndim != 3 or min(pts.shape[:2]) < 2 * step:
        return radiometry(meta, pts, aux_cal, aux_ins, **kw).reshape(pts.shape[:-1])
    n0, n1 = pts.shape[:2]
    i = np.arange(0, n0 + step - 1, step)
    j = np.arange(0, n1 + step - 1, step)
    g = radiometry(meta, pts[np.ix_(i.clip(max=n0 - 1), j.clip(max=n1 - 1))], aux_cal, aux_ins, **kw).reshape(len(i), len(j))
    # the last node of each axis stands for the grid's last point: nodes at multiples of step, the last one clamped
    fi, fj = np.arange(n0) / float(step), np.arange(n1) / float(step)
    a, b = np.minimum(fi.astype(int), len(i) - 2), np.minimum(fj.astype(int), len(j) - 2)
    wi = ((np.arange(n0) - i[a]) / np.maximum(i.clip(max=n0 - 1)[a + 1] - i[a], 1)).astype(np.float32)
    wj = ((np.arange(n1) - j[b]) / np.maximum(j.clip(max=n1 - 1)[b + 1] - j[b], 1)).astype(np.float32)
    rows = g[a] * (1 - wi)[:, None] + g[a + 1] * wi[:, None]
    return (rows[:, b] * (1 - wj)[None, :] + rows[:, b + 1] * wj[None, :]).astype(np.complex64)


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


# ------------------------------------------------------------------------------------------------- grids

def zero_doppler_grid(meta, times, ranges, height=0.0, step=32):
    """Points [L, N, 3] (local frame of meta) at zero-Doppler times [L] (GPS s) and slant ranges [N] (m) from the
    reader's orbit (meta['orbit']), right-looking, at a height above the WGS-84 ellipsoid: a number, an array
    [L, N] (m, a height for every pixel), or a function dem(lat, lon) -> height (degrees; products.read_dem's).
    For one height: exact every step-th range and at the last, cubic splines between (the zero-Doppler circle is
    smooth: under a micrometre over 32 samples). For heights per pixel: those points at the heights' median, each
    then moved along its zero-Doppler circle to its own height: four steps on the look angle, which settle gentle ground
    (a surface function's slope is not in them), and from there, for the points not yet on the surface to 2 mm,
    geolocate's search. Where a surface lays over itself one of its points is returned. A pixel without a height (off a
    DEM, in a gap of it: over the sea many DEMs have no tile), one that the height given does not reach, and one that shows
    the face of a vertical step are NaN, with a FastSARWarning that counts them; a function that returns the sea's height
    where the DEM has none fills them."""
    from scipy.interpolate import CubicSpline
    from .raw import hermite_orbit, zero_doppler_points
    from .io import ecf_to_local, ecf_to_geodetic
    orb = hermite_orbit(*meta['orbit'])
    times, ranges = np.atleast_1d(np.asarray(times, np.float64)), np.atleast_1d(np.asarray(ranges, np.float64))
    pos, vel = orb(times)
    L, N = len(times), len(ranges)
    per_pixel = callable(height) or np.ndim(height) > 0
    if callable(height):
        mid = zero_doppler_points(pos[[L // 2]], vel[[L // 2]], ranges[N // 2], 'right', height=0.0)
        la, lo, _ = ecf_to_geodetic(mid[0])
        h0 = float(np.nan_to_num(np.asarray(height(np.array([la]), np.array([lo])), np.float64).ravel()[0]))
    elif per_pixel:
        height = np.asarray(height, np.float64)
        if height.shape != (L, N):
            raise ValueError(f'heights per pixel must be [{L}, {N}], got {height.shape}')
        h0 = float(np.nanmedian(height))
    else:
        h0 = float(height)
    kk = np.unique(np.r_[np.arange(0, N, step), N - 1])
    if len(kk) < 4:
        kk = np.arange(N)                                # few ranges: every one exactly
    out = np.empty((L, N, 3))
    nk = len(kk)
    for i0 in range(0, L, 512):                          # the lines' nodes in one call (its bisection is 60 passes)
        sl = slice(i0, min(L, i0 + 512))
        n = sl.stop - sl.start
        P = zero_doppler_points(np.repeat(pos[sl], nk, 0), np.repeat(vel[sl], nk, 0), np.tile(ranges[kk], n), 'right',
                                height=h0).reshape(n, nk, 3)
        out[sl] = CubicSpline(ranges[kk], P, axis=1)(ranges) if nk < N else P
    if per_pixel:
        # p = a + r (cos q down + sin q right) on each line's zero-Doppler circle: q moved until the point's height
        # is the pixel's (dh / dq = up . dp / dq; the start is within the relief of the heights' median)
        from .products import _nan_note, _settle, _H_TOL
        bare = step = 0
        for i0 in range(0, L, 64):
            sl = slice(i0, min(L, i0 + 64))
            a = pos[sl][:, None, :]
            w = w0 = out[sl] - a
            r = np.linalg.norm(w, axis=-1)
            q = np.zeros(r.shape)                                # the angle from the start
            for _ in range(4):
                lat, lon, h = ecf_to_geodetic((a + w).reshape(-1, 3))
                want = (np.asarray(height(lat, lon), np.float64) if callable(height) else height[sl].ravel())
                last = q.copy(), h - want
                want = np.where(np.isfinite(want), want, h0)
                la, lo = np.radians(lat), np.radians(lon)
                up = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1).reshape(w.shape)
                v = vel[sl][:, None, :] / np.linalg.norm(vel[sl], axis=1)[:, None, None]
                t = np.cross(v, w)                               # dp / dq, of length r, in the zero-Doppler plane
                dh = np.einsum('lnk,lnk->ln', up, t)
                dq = (want.reshape(r.shape) - h.reshape(r.shape)) / np.where(np.abs(dh) > 1e-3, dh, 1e-3)
                w = np.cos(dq)[..., None] * w + np.sin(dq)[..., None] * t
                q += dq
            out[sl] = a + w
            lat, lon, h = ecf_to_geodetic(out[sl].reshape(-1, 3))
            want = (np.asarray(height(lat, lon), np.float64) if callable(height) else height[sl].ravel())
            k = np.flatnonzero(~(np.abs(h - want) <= _H_TOL))
            if len(k):
                ak = np.broadcast_to(a, w.shape).reshape(-1, 3)[k]
                wk = w0.reshape(-1, 3)[k]
                tk = np.cross(np.broadcast_to(v, w.shape).reshape(-1, 3)[k], wk)
                at = lambda m, s: ak[m] + np.cos(s)[:, None] * wk[m] + np.sin(s)[:, None] * tk[m]

                def above(m, s):
                    la, lo, hm = ecf_to_geodetic(at(m, s))
                    return hm - (np.asarray(height(la, lo), np.float64) if callable(height) else want[k[m]]), hm
                s, none = _settle(above, r.ravel()[k], q.ravel()[k], (h - want)[k], h[k], (last[0].ravel()[k], last[1][k]),
                                  where=(lambda m, s: ecf_to_geodetic(at(m, s)), height) if callable(height) else None)
                gone = ~np.isfinite(s)
                bare, step = bare + int(np.count_nonzero(gone & none)), step + int(np.count_nonzero(gone & ~none))
                o = out[sl].reshape(-1, 3)
                o[k] = at(np.arange(len(k)), s)
                out[sl] = o.reshape(w.shape)
        why = _nan_note(L * N, bare, step, None if callable(height) else 'the height given is out of reach at their range')
        if why:
            _warnings.warn(f'zero_doppler_grid: {why}')
    return ecf_to_local(out, meta)


def _place(beam, tx, rcv, idx, pts):
    """u [len(idx), m]: the place of points [m, 3] in the band of each pulse idx of a tops_beam (|u| <= 1/2 inside),
    as backproject's beam kernels find it (without the receiver's move)."""
    d, sb = np.asarray(beam['d'], np.float64)[idx], np.asarray(beam['s'], np.float64)[idx]
    w0, w1 = beam['width']
    wt = pts[None] - np.asarray(tx, np.float64)[idx][:, None]
    r = np.linalg.norm(wt, axis=-1)
    sn = np.einsum('pmk,pk->pm', wt, d) / r
    wr = pts[None] - np.asarray(rcv, np.float64)[idx][:, None]
    r2 = np.linalg.norm(wr, axis=-1)
    sn = 0.5 * (sn + np.einsum('pmk,pk->pm', wr, d) / r2)
    return (sn - sb[:, None]) / (w0 + w1 * 0.5 * (r + r2))


def _crossing(meta, beam, pts, step=4):
    """For points [M, 3] (local frame): the fractional pulse index at which the burst's steered beam center crosses
    each (u = 0), and the half width of its processed band in pulses (np.nan where the beam never crosses); u is
    evaluated on every step-th pulse and taken linear between."""
    P = len(meta['tx'])
    idx = np.unique(np.r_[np.arange(0, P, step), P - 1])
    n = len(idx)
    pc, hw = np.full(len(pts), np.nan), np.full(len(pts), np.nan)
    for a in range(0, len(pts), 8192):
        g = _place(beam, meta['tx'], meta['rcv'], idx, pts[a:a + 8192])     # [n, m], decreasing with the pulse
        neg = g < 0
        first = np.argmax(neg, axis=0)
        ok = neg.any(0) & (first > 0)
        i = np.where(ok, first - 1, 0)
        col = np.arange(g.shape[1])
        g0, g1 = g[i, col], g[np.minimum(i + 1, n - 1), col]
        dp = (idx[np.minimum(i + 1, n - 1)] - idx[i]).astype(np.float64)
        f = np.where(ok, g0 / np.where(g0 != g1, g0 - g1, 1.0), np.nan)
        pc[a:a + 8192] = np.where(ok, idx[i] + f * dp, np.nan)
        hw[a:a + 8192] = np.where(ok, 0.5 * dp / np.maximum(g0 - g1, 1e-12), np.nan)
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
    dt, fs, burst_id, terrain_height (the height ESA focused the burst at, m), heights (the geolocation grid's points
    over the burst: lines, samples, heights; grid_heights makes the pixels' heights of them))."""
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
    # the geolocation grid's heights over the burst (lines counted through the subswath's bursts)
    gp = r.findall('geolocationGrid/geolocationGridPointList/geolocationGridPoint')
    gl = np.array([float(p.find('line').text) for p in gp]) - int(burst) * L
    gs = np.array([float(p.find('pixel').text) for p in gp])
    gh = np.array([float(p.find('height').text) for p in gp])
    times = gps_seconds(b.find('azimuthTime').text) + np.arange(L) * dt
    # the terrain height ESA focused the burst at (one per azimuth block), at the burst's middle
    th = r.findall('generalAnnotation/terrainHeightList/terrainHeight')
    terrain = (float(np.interp(times[L // 2], [gps_seconds(e.find('azimuthTime').text) for e in th],
                               [float(e.find('value').text) for e in th])) if th else float(np.median(gh)))
    return dict(times=times, taus=taus, ranges=C * taus / 2, dt=dt, fs=fs,
                burst_id=int(bid.text) if bid is not None else None, heights=(gl, gs, gh), terrain_height=terrain)


def grid_heights(g):
    """The heights [L, N] of an annotation_grid's pixels: its geolocation grid's, linear between the grid's points
    (and held beyond them)."""
    from scipy.interpolate import RegularGridInterpolator
    gl, gs, gh = g['heights']
    ul, us = np.unique(gl), np.unique(gs)
    H = np.full((len(ul), len(us)), np.nan)
    H[np.searchsorted(ul, gl), np.searchsorted(us, gs)] = gh
    H = np.where(np.isfinite(H), H, np.nanmedian(gh))
    L, N = len(g['times']), len(g['ranges'])
    f = RegularGridInterpolator((ul, us), H, bounds_error=False, fill_value=None)
    li, si = np.clip(np.arange(L), ul[0], ul[-1]), np.clip(np.arange(N), us[0], us[-1])
    rows = f(np.stack(np.meshgrid(li, us, indexing='ij'), -1))                  # [L, grid samples]
    j = np.clip(np.searchsorted(us, si, side='right') - 1, 0, len(us) - 2)
    w = (si - us[j]) / (us[j + 1] - us[j])
    return (rows[:, j] * (1 - w) + rows[:, j + 1] * w).astype(np.float32)


# ------------------------------------------------------------------------------------------------- wide area

def _maps(meta, pts, bandwidth=None, step=4):
    """For points [M, 3] (local frame) and a burst: dict(az, rg (scores's), pc (the pulse at which the beam center
    crosses the point), hw (half the pulses that hold it inside the processed band), R (its range from the antenna
    at the crossing; at the burst's middle where the beam never crosses), psi (the angle the beam is steered to at
    the crossing, rad from the antenna's broadside))."""
    b = meta['burst']
    beam = s1.tops_beam(meta, bandwidth=bandwidth, antenna_length=None, moving_receiver=False, doppler_shift=False)
    pc, hw = _crossing(meta, beam, pts, step)
    P = len(meta['tx'])
    half = 0.5 * (P - 1)
    az = np.abs(pc - half) / np.maximum(half - hw, 1.0)
    apc = 0.5 * (np.asarray(meta['tx'], np.float64) + np.asarray(meta['rcv'], np.float64))
    k = np.clip(np.nan_to_num(pc, nan=half), 0, P - 1)
    at = np.stack([np.interp(k, np.arange(P), apc[:, c]) for c in range(3)], -1)
    Rm = np.linalg.norm(pts - apc[P // 2], axis=1)
    r0 = C * b['window'][0] / 2
    r1 = r0 + C * (b['samples'] / b['fs'] - b['chirp_length']) / 2
    rg = np.abs(Rm - 0.5 * (r0 + r1)) / (0.5 * (r1 - r0))
    bm = meta['beam']
    psi = (float(bm['rate']) * (np.interp(k, np.arange(P), np.asarray(bm['t'], np.float64)) - float(bm['t_c']))
           if 't' in bm and 't_c' in bm else np.zeros(len(pts)))
    return dict(az=np.where(np.isfinite(az), az, np.inf), rg=rg, pc=pc, hw=hw, R=np.linalg.norm(pts - at, axis=1), psi=psi)


def scores(meta, pts):
    """How central points [M, 3] (local frame) lie in a burst: (azimuth, range) scores, 0 at the middle and 1 where
    the burst's pulses just hold the whole processed band (azimuth) or at the edge of the swath's window less the
    chirp (range); np.inf where the beam never crosses. A pixel takes the burst whose larger score is least."""
    m = _maps(meta, np.asarray(pts, np.float64))
    return m['az'], m['rg']


R_REF = 800e3


def _ground_speed(meta, height=0.0):
    """The speed (m/s) of the burst's zero-Doppler point along the ground at mid swath."""
    b = meta['burst']
    t = float(np.median(meta['tx_time']))
    R = C * (b['window'][0] + 0.5 * (b['samples'] / b['fs'] - b['chirp_length'])) / 2
    p = zero_doppler_grid(meta, [t - 0.5, t + 0.5], [R], height=height)[:, 0]
    return float(np.linalg.norm(p[1] - p[0]))


def _band_gain(meta, pattern, bandwidth, a, R, antenna_length=12.3):
    """The power clutter takes through an azimuth band of `bandwidth` Hz weighted by a + (1 - a) cos(2 pi u) when
    the antenna's two-way pattern is `pattern` (AUX_CAL's azimuthAntennaPattern: angles deg, power dB) and the
    kernel divides by that of a uniform aperture: mean((W rho)^2) / mean(W^2), rho the true amplitude pattern over
    the model's, at the ranges R [M] (the band's width in angle grows a little with range)."""
    c0, c1 = meta['beam']['band']
    ang, db = pattern
    u = np.linspace(-0.5, 0.5, 1001)
    W = a + (1.0 - a) * np.cos(2.0 * np.pi * u)
    R = np.asarray(R, np.float64)
    rr = np.linspace(float(np.nanmin(R)), float(np.nanmax(R)), 5) if np.ptp(R) > 0 else np.array([float(R.flat[0])])
    out = []
    for r in rr:
        ds = u * float(bandwidth) * (c0 + c1 * r)
        true = 10.0 ** ((np.interp(np.degrees(np.arcsin(ds)), ang, db) - np.max(db)) / 20.0)
        rho = true / np.sinc(antenna_length * s1.F_CARRIER / C * ds) ** 2
        out.append(np.mean((W * rho) ** 2) / np.mean(W ** 2))
    return np.interp(R, rr, out) if len(rr) > 1 else np.full(R.shape, out[0])


def radiometry(meta, pts, aux_cal=None, aux_ins=None, *, bandwidth=None, window=None, range_hamming=None, maps=None, height=None,
               aux_pp1=None, nadir=None):
    """The factor [M] (complex64) that takes a burst's backprojected image (BurstFormer, slc_burst with the same
    bandwidth and windows) at points [M, 3] (local frame) to beta nought: |image factor|^2 is the radar brightness,
    as |DN|^2 / A_beta^2 of ESA's SLC with its calibration annotation's betaNought. The image of a point is the sum
    of its echoes: N_az pulses (those that hold it in the processed band, 2 hw of _maps) of chirps of L samples
    compressed over the window's n samples (L n per pulse), through the elevation pattern g (two way; ESA's AUX_CAL
    at the look angle less the roll, sentinel1.range_gain), the pattern e of the antenna's elements at the angle
    the beam is steered to when it crosses the point (two way; sentinel1.element_gain with AUX_CAL's pattern), the
    receiver's gain setting and 1 / R^2. Per unit of slant area the image of clutter then has the power of a
    point's times the cell B_az / v_g by 2 B_r / c (the processed bands in cycles/m along the track and in slant
    range) over the windows' mean squares. The factor undoes all of it:

        K (R / 800 km)^2 exp(-j arg g) / sqrt(|g| e) / (g_rx L n N_az) sqrt(B_az / v_g  2 B_r / c / (<W_a^2> <W_r^2>)),

    K = sentinel1.beta_constant of the mission and mode (found against ESA's SLCs), times with aux_pp1 (ESA's
    AUX_PP1, a path or sentinel1.read_aux_pp1's dict) sentinel1.beam_gain: ESA's calibration of the beam and
    polarisation relative to its mode, without which the subswaths of a mission sit up to 0.5 dB apart. nadir:
    sentinel1.range_gain's.
    The constants were found under ESA's band and window of each subswath; for another band or window the factor
    also takes out what the antenna's azimuth pattern (AUX_CAL's) lets through beyond the uniform aperture's that
    the kernel divides by (_band_gain: 0.3 dB for an unweighted EW1 band, 0.1 dB in IW).
    height: the surface's height for the elevation pattern's angle where the points are not on the surface
    (a ground plane's): a number or a function dem(lat, lon) (sentinel1.range_gain). Zero where the burst's pulses
    never hold the point.
    Without aux_cal the factor is 1 / sqrt(e) alone, with the uniform element of sentinel1.ELEMENT_LENGTH: the
    image keeps its elevation pattern and its own gain, but not the scalloping along the track (0.5 dB from the
    middle of an IW burst to where the next takes over, 0.9 dB in EW1)."""
    b = meta['burst']
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    B = float(s1.AZIMUTH_BANDWIDTH[b['name']] if bandwidth is None else bandwidth)
    m = _maps(meta, pts, B) if maps is None else maps
    pol = str(meta.get('polarization', 'VV')).upper()
    if aux_cal is None:
        f = 1.0 / np.sqrt(s1.element_gain(m['psi']))
        return np.where(np.isfinite(m['pc']), f, 0).astype(np.complex64)
    az = aux_cal.get(('azimuth', b['name'], pol)) if isinstance(aux_cal, dict) else None
    if not isinstance(aux_cal, dict):
        aux_cal = s1.read_aux_cal(aux_cal)
        az = aux_cal.get(('azimuth', b['name'], pol))
    el = s1.range_gain(meta, pts, aux_cal, aux_ins, pol, spreading=False, height=height, nadir=nadir)
    el = el / np.sqrt(s1.element_gain(m['psi'], None if az is None else az.get('element')))
    aw, rw = _hamming(window), 1.0 if range_hamming is None else float(range_hamming)
    if az is not None and az.get('array') is not None and b['name'] in s1.ESA_PROCESSING:
        # the kernel divides the band by a uniform aperture's pattern, and the antenna's is a little wider: the
        # constants were found under ESA's band and window, so a different band or window takes the difference
        be, ae, _ = s1.ESA_PROCESSING[b['name']]
        el = el / np.sqrt(_band_gain(meta, az['array'], B, aw, m['R']) / _band_gain(meta, az['array'], be, ae, m['R']))
    w2 = (aw ** 2 + (1 - aw) ** 2 / 2) * (rw ** 2 + (1 - rw) ** 2 / 2)
    Br = abs(float(b['chirp_rate'])) * float(b['chirp_length'])
    cal = s1.beta_constant(meta.get('collector', ''), b['name'][:2])[0]
    if aux_pp1 is not None:
        cal = cal * s1.beam_gain(aux_pp1 if isinstance(aux_pp1, dict) else s1.read_aux_pp1(aux_pp1), b['name'], pol)
    const = cal * np.sqrt(B / _ground_speed(meta) * 2.0 * Br / C / w2) / (10.0 ** (b['rx_gain_db'] / 20.0) * b['chirp_samples'] * b['samples'])
    f = const * (m['R'] / R_REF) ** 2 / (2.0 * m['hw']) * el
    return np.where(np.isfinite(f), f, 0).astype(np.complex64)


def noise_floor(meta, maps, factor, *, bandwidth=None, window=None, range_hamming=None, antenna_length=12.3):
    """The receiver's noise in a burst's image, as mean power per pixel after `factor` (radiometry's, at the points
    of `maps`; in beta nought with the AUX files: the noise-equivalent beta nought), [M] float32. The burst's own
    noise-only windows give the power of a raw sample (meta['burst']['noise_power'], the first RANK packets); a
    sample of a range profile carries n times the sum of the range compression's power spectrum over the band
    (noise_spectrum, with the range window's squares) of it; a pixel sums N_az pulses with the squares of the
    kernel's weights, the window over the antenna pattern, whose mean over the band grows with the band's width
    (11 dB of pattern at the edge of an unweighted IW1 band). None where the reader found no noise packets."""
    b = meta['burst']
    if b.get('noise_power') is None or b.get('noise_spectrum') is None:
        return None
    B = float(s1.AZIMUTH_BANDWIDTH[b['name']] if bandwidth is None else bandwidth)
    spec = np.asarray(b['noise_spectrum'], np.float64)
    K = len(spec)
    wr = np.ones(K) if range_hamming is None else float(range_hamming) - (1 - float(range_hamming)) * np.cos(2 * np.pi * np.arange(K) / (K - 1))
    profile = float(b['noise_power']) * float(b['samples']) * float(np.sum(spec * wr ** 2))
    a = _hamming(window)
    c0, c1 = meta['beam']['band']
    u = np.linspace(-0.5, 0.5, 1001)
    W = a + (1.0 - a) * np.cos(2.0 * np.pi * u)
    R = np.asarray(maps['R'], np.float64)
    rr = np.linspace(float(np.nanmin(R)), float(np.nanmax(R)), 5) if np.ptp(R) > 0 else np.array([float(R.flat[0])] * 2)
    ant = (antenna_length or 0.0) * s1.F_CARRIER / C
    mean_w2 = np.array([np.mean((W / np.sinc(ant * u * B * (c0 + c1 * r)) ** 2) ** 2) for r in rr])
    nz = profile * 2.0 * np.asarray(maps['hw'], np.float64) * np.interp(R, rr, mean_w2) * np.abs(np.asarray(factor)) ** 2
    return np.where(np.isfinite(nz), nz, 0).astype(np.float32)


def _fine(xp, coarse, g0, h0, step, r0, r1, c0, c1):
    """coarse [a, b] at the nodes g0 + step i, h0 + step j (pixels), bilinear at the pixels [r0, r1) x [c0, c1)
    inside them -> [r1 - r0, c1 - c0] on xp (NumPy or CuPy)."""
    c = xp.asarray(coarse)
    fi = (xp.arange(r0, r1) - g0) / float(step)
    i = xp.clip(xp.floor(fi), 0, c.shape[0] - 2).astype(xp.int64)
    wi = (fi - i).astype(xp.float32)
    fj = (xp.arange(c0, c1) - h0) / float(step)
    j = xp.clip(xp.floor(fj), 0, c.shape[1] - 2).astype(xp.int64)
    wj = (fj - j).astype(xp.float32)
    rows = c[i] * (1 - wi)[:, None] + c[i + 1] * wi[:, None]
    return rows[:, j] * (1 - wj)[None, :] + rows[:, j + 1] * wj[None, :]


def _looks(xp, p, r0, c0, la, lr):
    """Sums of p [n0, n1] (pixels [r0, r0 + n0) x [c0, c0 + n1) of the image) over the image's looks of la by lr
    pixels -> (sums [l0, l1] (host), first look row, first look column)."""
    n0, n1 = p.shape
    er = np.nonzero(np.diff(np.arange(r0, r0 + n0) // la))[0]
    ec = np.nonzero(np.diff(np.arange(c0, c0 + n1) // lr))[0]
    er, ec = np.r_[er, n0 - 1], np.r_[ec, n1 - 1]
    a = xp.cumsum(p.astype(xp.float64), axis=0)[xp.asarray(er)]
    a = xp.diff(a, axis=0, prepend=xp.zeros((1, n1)))
    a = xp.cumsum(a, axis=1)[:, xp.asarray(ec)]
    a = xp.diff(a, axis=1, prepend=xp.zeros((len(er), 1)))
    return (a.get() if xp is not np else a), r0 // la, c0 // lr


def _footprint(meta, height=0.0, dt=0.05, plane=None):
    """The corners [4, 3] (local frame) of the part of the ground a burst images with its whole processed band:
    the zero-Doppler times (to dt s) whose mid-range point the burst's pulses hold whole, at the window's near and
    far ranges, on the surface at `height`; or with plane=z where those times and ranges meet the plane of local
    height z (an image's plane leaves the surface by kilometres across a wide swath or a long datatake, and a
    range there lies kilometres across the track from the same range on the surface)."""
    b = meta['burst']
    r0 = C * b['window'][0] / 2
    r1 = r0 + C * (b['samples'] / b['fs'] - b['chirp_length']) / 2
    beam = s1.tops_beam(meta, antenna_length=None, moving_receiver=False, doppler_shift=False)
    t = np.asarray(meta['tx_time'], np.float64)
    cand = np.arange(t[0] - 3.0, t[-1] + 3.0, dt)
    pc, hw = _crossing(meta, beam, zero_doppler_grid(meta, cand, [0.5 * (r0 + r1)], height=height)[:, 0])
    full = (pc - hw >= 0) & (pc + hw <= len(t) - 1)
    if not full.any():
        raise ValueError(f"burst {b['name']} {b['index']}: no zero-Doppler time at mid range holds the whole processed band")
    times, ranges = [cand[full][0] - dt, cand[full][-1] + dt], [r0, r1]
    p = zero_doppler_grid(meta, times, ranges, height=height)
    if plane is not None:
        # each corner along its zero-Doppler circle to the plane: a metre of height above the ellipsoid is a metre
        # of local height to a part in a thousand, so the iteration on the height converges at once
        h = np.full((2, 2), float(height))
        for _ in range(4):
            h = h + (float(plane) - p[..., 2])
            p = zero_doppler_grid(meta, times, ranges, height=h)
    return p.reshape(-1, 3)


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
    if meta.get('troposphere') is not None:
        m['troposphere'] = dict(meta['troposphere'], origin=ob, R=Rb)
    c = dict(col, ant=pos(col['ant']))
    return c, m


def form_sentinel1(path, *, orbit=None, polarization=None, swaths=None, bursts=None, grid='ground', spacing=(10.0, 5.0),
                   height=None, backend='auto', window=None, range_hamming=None, troposphere='auto', annotation=None, quicklook=None,
                   keep_image=True, image=None, progress=None, aux_cal=None, aux_ins=None, overlap='select', strip=1024,
                   dem=None, aux_pp1=None, nadir=None, noise=False):
    """Sentinel-1 IW or EW bursts from a Level-0 product (path as io.read_sentinel1) formed by exact backprojection
    (BurstFormer; 'cpu' or 'cuda'). polarization: 'HH', 'HV', 'VV' or 'VH'; None: the product's co-polarized one, VV of a VV
    and VH product and HH of an HH and HV one.

    grid 'slc': each burst on its SLC grid of zero-Doppler lines and slant-range samples (native_grid, by ESA's
    definitions; or the matching burst of an ESA SLC annotation file given as annotation=, matched by sensing time),
    with ESA's processing of the subswath (slc_burst) -> list of dict(image, grid, burst, notes, meta, points). The
    pixels lie at `height`: a number, a function dem(lat, lon) (products.read_dem's), 'grid' for the annotation's
    geolocation-grid heights per pixel, or None for the one terrain height ESA focused the burst at (0 on the native
    grid). Where on its zero-Doppler circle a pixel is taken changes its phase a little under a steered beam (the
    orbit's curvature over the squint: about 0.1 rad per 150 m at a burst's edge); one height per burst is what
    ESA's SLCs have.

    grid 'ground': the bursts on one ground plane (e1 along the track, e2 across it away from the radar, at
    `height` (a number, default 0), spacing (along, across) m) over their union. Each pixel comes from the burst and subswath it lies most
    centrally in (scores: ESA's deburst and merge at the middle of overlaps, per pixel; overlap='sum' instead adds
    every burst whose whole processed band covers the pixel, coherently). The bursts are formed one after the other,
    each over the pixels it supplies, in strips of `strip` lines along the track; window: the azimuth window over
    ESA's processed band (None: unweighted; 'esa': ESA's Hamming window of each subswath, sentinel1.ESA_PROCESSING;
    ('hamming', a) one coefficient for all), range_hamming a Hamming coefficient for the range band (None:
    unweighted; 'esa' each subswath's). With aux_cal and aux_ins (ESA's AUX_CAL and AUX_INS products) the image is
    in beta nought (radiometry), seamless across bursts and subswaths, and the receiver's gain variation is taken
    out of the raw samples (io.read_sentinel1's aux_ins); with aux_pp1 too (ESA's AUX_PP1) each beam takes ESA's
    calibration of it (without it the subswaths of a mission can sit up to 0.5 dB apart). nadir: where the elevation
    angle into the pattern is counted from ('geodetic' or 'geocentric', sentinel1.range_gain; default AUX_PP1's flag,
    or for a file without one the mission's convention, sentinel1.elevation_nadir). dem: a function dem(lat, lon) ->
    height above the ellipsoid (products.read_dem's) for the surface under each pixel, at which the elevation
    pattern is read (default the plane's height everywhere: 0.08 dB at a subswath's edge per 100 m of relief).
    Without the AUX products the image keeps each subswath's elevation pattern and gain, and the notes say so; the
    scalloping along the track is taken out either way. noise=True (with quicklook=): also the receiver's noise in the
    image on the quicklook's looks, `noise_quicklook` (noise_floor: from each burst's own noise-only packets and the
    gains of its processing; in beta nought the noise-equivalent beta nought), so that quicklook - noise_quicklook is
    the scene's; unweighted, the noise differs across a subswath seam by 2 dB in IW and up to 8 dB in EW.
    -> dict(image [nx, ny] complex64 (None with keep_image=False; with image=<path> a memory map of that .npy file,
    Fortran order, so a datatake's image never has to fit in memory), quicklook (power in quicklook = (la, lr)
    looks, if asked (with overlap='sum' and no image kept, the sum of the bursts' looks); quicklook_burst the burst,
    as an index into bursts, at each look's center, -1 for none),
    origin, e1, e2, spx, spy, meta (all bursts' pulses in one local frame), band, bandwidth, window, mode 'TOPS',
    timing (seconds: read, grid, maps (each burst's scores and factors on a coarse grid), formation (the bursts'
    loop, of which select, profiles, kernel, gain, assemble)), bursts, burst_ids, regions (each burst's pixel box
    and seconds), notes).
    swaths: subswath names (default all); bursts: (name, index) pairs (default every complete burst).
    troposphere: 'auto' (default) removes a standard atmosphere's delay on the ground grid and none on the SLC grid
    (ESA's SLCs keep it); 'model' removes it on both, False on neither.
    backend: 'cpu', 'cuda' or 'auto' (the GPU where CuPy has one, else the CPU). The jax and tpu backends have no
    burst former in this release (planned for 1.1) and are refused with a ValueError; on a TPU VM use 'cpu'."""
    backend = _burst_backend(backend, 'form_sentinel1')
    if troposphere not in ('auto', 'model', False):
        raise ValueError(f"troposphere must be 'auto', 'model' or False for Sentinel-1 (Level-0 states no delay of its "
                         f"own), not {troposphere!r}")
    if aux_cal is not None and not isinstance(aux_cal, dict):
        aux_cal = s1.read_aux_cal(aux_cal)
    if aux_ins is not None and not isinstance(aux_ins, dict):
        aux_ins = s1.read_aux_ins(aux_ins)
    if aux_cal is not None and aux_ins is None:
        raise ValueError('aux_cal needs aux_ins (the roll steering law and the receiver gain variation)')
    if aux_pp1 is not None and not isinstance(aux_pp1, dict):
        aux_pp1 = s1.read_aux_pp1(aux_pp1)
    # the windows of a burst: ESA's of its subswath, or the ones given
    win = lambda name: ('hamming', s1.ESA_PROCESSING[name][1]) if isinstance(window, str) and window == 'esa' else window
    rwin = lambda name: s1.ESA_PROCESSING[name][2] if isinstance(range_hamming, str) and range_hamming == 'esa' else range_hamming
    import time
    from . import io
    from .api import _backend
    if grid not in ('ground', 'slc'):
        raise ValueError(f"grid must be 'ground' or 'slc', got {grid!r}")
    if overlap not in ('select', 'sum'):
        raise ValueError(f"overlap must be 'select' or 'sum', got {overlap!r}")
    tropo = ('model' if grid == 'ground' else False) if troposphere == 'auto' else troposphere
    listing = [b for b in io.sentinel1_bursts(path, polarization) if b['name'] in s1.ESA_PROCESSING and b['complete']
               and (swaths is None or b['name'] in swaths) and (bursts is None or (b['name'], b['index']) in set(map(tuple, bursts)))]
    if not listing:
        raise ValueError('no complete IW or EW burst selected')
    timing = dict(read=0.0, grid=0.0, maps=0.0, formation=0.0, select=0.0, profiles=0.0, kernel=0.0, gain=0.0, assemble=0.0)
    notes = []
    if nadir is None and aux_pp1 is not None:      # ESA's convention for the mode where its AUX_PP1 says; a file made
        mode_ = listing[0]['name'][:2]             # before the flag leaves the mission's (range_gain's default)
        if aux_pp1['geodetic'].get(mode_) is not None:
            nadir = s1.elevation_nadir(None, aux_pp1, mode_)
        else:
            notes.append("the AUX_PP1 has no geodeticElevationAnglesFlag (made before ESA's IPF 003.92): the "
                         "elevation angle counted by the mission's convention (sentinel1.elevation_nadir; ESA's "
                         "products of that time counted it from the Earth's center)")
    if noise and (grid != 'ground' or not quicklook):
        raise ValueError("noise=True gives the noise on the quicklook's looks of the ground image: pass quicklook=(la, lr)")
    if grid == 'slc':
        results = []
        for b in listing:
            t0 = time.perf_counter()
            col, meta = io.read_sentinel1(path, polarization=polarization, swath=b['name'], burst=b['index'], meta=True, orbit=orbit,
                                          troposphere=tropo, aux_ins=aux_ins)
            t1 = time.perf_counter()
            if annotation is not None:
                g = _annotation_match(annotation, meta)
                hts = g['terrain_height'] if height is None else grid_heights(g) if isinstance(height, str) else height
            else:
                g = native_grid(meta, height=0.0 if (height is None or callable(height)) else float(np.nanmedian(height)))
                hts = 0.0 if height is None else height
            pts = zero_doppler_grid(meta, g['times'], g['ranges'], height=hts)
            t2 = time.perf_counter()
            band, aw, rw = s1.ESA_PROCESSING[b['name']]
            img = slc_burst(col, meta, pts, ranges=g['ranges'], backend=backend, bandwidth=band, window=aw, range_hamming=rw,
                            aux_cal=aux_cal, aux_ins=aux_ins, aux_pp1=aux_pp1, nadir=nadir)
            t3 = time.perf_counter()
            results.append(dict(image=img, grid=g, burst=meta['burst'], notes=meta['notes'], meta=meta, points=pts,
                                radiometry='dn' if aux_cal is not None else None,
                                timing=dict(read=t1 - t0, grid=t2 - t1, formation=t3 - t2)))
            if progress:
                progress(f"{b['name']} burst {b['index']}: {img.shape}, formation {t3 - t2:.1f} s")
        io.sentinel1_release()
        return results
    backend = _backend(backend)
    height = 0.0 if height is None else float(height)
    xp = np
    if backend == 'cuda':
        import cupy as xp
    sync = (lambda: xp.cuda.Device().synchronize()) if xp is not np else (lambda: None)       # for the stage times
    from concurrent.futures import ThreadPoolExecutor
    from .exact import _threads
    host_threads = max(1, _threads())
    if isinstance(orbit, (str, bytes)) or hasattr(orbit, '__fspath__'):
        orbit = s1.orbit_from_file(orbit)                 # parsed once for all the bursts
    # ground: every burst read once, in the first burst's frame
    cols, metas = [], []
    for b in listing:
        t0 = time.perf_counter()
        col, meta = io.read_sentinel1(path, polarization=polarization, swath=b['name'], burst=b['index'], meta=True, orbit=orbit,
                                      troposphere=tropo, block=128, aux_ins=aux_ins)
        if metas:
            col, meta = _reframe(col, meta, metas[0])
        cols.append(col)
        metas.append(meta)
        timing['read'] += time.perf_counter() - t0
    io.sentinel1_release()
    frame = metas[0]
    t0 = time.perf_counter()
    tx_all = np.concatenate([m['tx'] for m in metas])
    e1 = np.r_[metas[0]['tx'][-1, :2] - metas[0]['tx'][0, :2], 0.0]
    e1 /= np.linalg.norm(e1)
    e2 = np.array([-e1[1], e1[0], 0.0])
    mid = tx_all[len(tx_all) // 2]
    with ThreadPoolExecutor(host_threads) as pool:        # the bursts' footprints side by side
        boxes = list(pool.map(lambda m: _footprint(m, height), metas))
    corners = np.concatenate(boxes)
    if np.mean((corners - mid) @ e2) < 0:
        e2 = -e2
    zc = float(np.median(corners[:, 2]))
    # the bursts' boxes on the image's plane, not on the surface: the plane touches the surface near the first burst
    # and is kilometres from it at the far end of a datatake and at the edges of an EW swath, where the same range
    # lies kilometres across the track (boxes from the surface left strips between the subswaths unformed there)
    with ThreadPoolExecutor(host_threads) as pool:
        boxes = list(pool.map(lambda m: _footprint(m, height, plane=zc), metas))
    corners = np.concatenate(boxes)
    a1, a2 = (corners - mid) @ e1, (corners - mid) @ e2
    spx, spy = (float(v) for v in spacing)
    nx = int(np.ceil((a1.max() - a1.min()) / spx)) + 1
    ny = int(np.ceil((a2.max() - a2.min()) / spy)) + 1
    origin = mid + a1.min() * e1 + a2.min() * e2
    origin[2] = zc
    timing['grid'] += time.perf_counter() - t0
    # each burst on a coarse grid of nodes over its footprint: its score, and its radiometric factor
    t0 = time.perf_counter()
    step = 32

    def coarse(mc):
        m, c = mc
        b1_, b2_ = (c - origin) @ e1 / spx, (c - origin) @ e2 / spy
        i0, i1 = max(0, int(np.floor(b1_.min())) - 3 * step), min(nx, int(np.ceil(b1_.max())) + 3 * step + 1)
        j0, j1 = max(0, int(np.floor(b2_.min())) - step), min(ny, int(np.ceil(b2_.max())) + step + 1)
        gi, gj = np.arange(i0, i1 + step, step), np.arange(j0, j1 + step, step)
        pts = (origin + gi[:, None, None] * spx * e1 + gj[None, :, None] * spy * e2).reshape(-1, 3)
        band = s1.ESA_PROCESSING[m['burst']['name']][0]
        mp = _maps(m, pts, band, step=16)
        sc = np.maximum(mp['az'], mp['rg'])
        sc = np.where(np.isfinite(sc), sc, 10.0).astype(np.float32).reshape(len(gi), len(gj))
        gain = radiometry(m, pts, aux_cal, aux_ins, bandwidth=band, window=win(m['burst']['name']),
                          range_hamming=rwin(m['burst']['name']), maps=mp, aux_pp1=aux_pp1, nadir=nadir,
                          height=height if dem is None else dem).reshape(len(gi), len(gj))
        nz = None
        if noise:
            nz = noise_floor(m, mp, gain.ravel(), bandwidth=band, window=win(m['burst']['name']),
                             range_hamming=rwin(m['burst']['name']))
            nz = None if nz is None else nz.reshape(len(gi), len(gj))
        return dict(i0=i0, i1=i1, j0=j0, j1=j1, gi=int(gi[0]), gj=int(gj[0]), score=sc, gain=gain, noise=nz)
    with ThreadPoolExecutor(host_threads) as pool:        # the bursts' maps side by side on the host, then to the device
        cm = list(pool.map(coarse, zip(metas, boxes)))
    for c in cm:
        c['score'], c['gain'] = xp.asarray(c['score']), xp.asarray(c['gain'])
        c['noise'] = None if c['noise'] is None else xp.asarray(c['noise'])
    if noise and any(c['noise'] is None for c in cm):
        raise ValueError('noise=True: a burst has no noise-only packets (its first RANK packets) to take the noise from')
    timing['maps'] += time.perf_counter() - t0
    if image is not None:
        image = np.lib.format.open_memmap(str(image), mode='w+', dtype=np.complex64, shape=(nx, ny), fortran_order=True)
    elif keep_image:
        image = np.zeros((nx, ny), np.complex64)
    la, lr = quicklook if quicklook else (0, 0)
    ql = np.zeros((-(-nx // la), -(-ny // lr)), np.float64) if quicklook else None
    qn = np.zeros(ql.shape, np.float64) if noise else None
    qk = np.full(ql.shape, -1, np.int16) if quicklook else None
    regions = []
    for k in np.argsort([m['burst']['t_mid'] for m in metas]):
        k = int(k)
        c = cm[k]
        tb = time.perf_counter()
        name_k = metas[k]['burst']['name']
        former = BurstFormer(cols[k], metas[k], backend=backend, bandwidth=s1.ESA_PROCESSING[name_k][0],
                             window=win(name_k), range_hamming=rwin(name_k))
        nbrs = [j for j in range(len(cm)) if j != k and cm[j]['i0'] < c['i1'] and cm[j]['i1'] > c['i0']
                and cm[j]['j0'] < c['j1'] and cm[j]['j1'] > c['j0']]
        npix = 0
        for r0 in range(c['i0'], c['i1'], int(strip)):
            r1, c0, c1 = min(c['i1'], r0 + int(strip)), c['j0'], c['j1']
            t0 = time.perf_counter()

            def select(ra, rb):                              # the pixels of rows [ra, rb) this burst supplies
                v = _fine(xp, c['score'], c['gi'], c['gj'], step, ra, rb, c0, c1)
                m = v <= 1.0
                if overlap == 'select':
                    for j in nbrs:
                        o = cm[j]
                        q0, q1, s0_, s1_ = max(ra, o['i0']), min(rb, o['i1']), max(c0, o['j0']), min(c1, o['j1'])
                        if q0 >= q1 or s0_ >= s1_:
                            continue
                        vj = _fine(xp, o['score'], o['gi'], o['gj'], step, q0, q1, s0_, s1_)
                        sub = (slice(q0 - ra, q1 - ra), slice(s0_ - c0, s1_ - c0))
                        m[sub] &= (v[sub] < vj) | ((v[sub] == vj) & (k < j))
                return m
            if xp is np:                                     # on the host the passes over a strip run on threads
                mask = np.empty((r1 - r0, c1 - c0), bool)
                piece = max(8, (r1 - r0) // (2 * host_threads))

                def fill(a, b):
                    mask[a:b] = select(r0 + a, r0 + b)
                _on_threads(fill, r1 - r0, piece)
            else:
                mask = select(r0, r1)
            n_k = int(mask.sum())
            timing['select'] += time.perf_counter() - t0
            if not n_k:
                continue
            npix += n_k
            img = former.plane(origin + r0 * spx * e1 + c0 * spy * e2, r1 - r0, c1 - c0, spx, spy, e1, e2, mask=mask)
            t0 = time.perf_counter()
            if xp is np:
                def gain(a, b):
                    g = _fine(np, c['gain'], c['gi'], c['gj'], step, r0 + a, r0 + b, c0, c1)
                    img[a:b] = np.where(mask[a:b], img[a:b] * g, 0)
                _on_threads(gain, r1 - r0, piece)
            else:
                img = img * _fine(xp, c['gain'], c['gi'], c['gj'], step, r0, r1, c0, c1)
                img = xp.where(mask, img, 0).astype(xp.complex64)
            sync()
            timing['gain'] += time.perf_counter() - t0
            t0 = time.perf_counter()
            if ql is not None and xp is np:
                def looks(a, b):                             # pieces that end on look rows: no look is shared
                    s_, l0, l1 = _looks(np, img[a:b].real ** 2 + img[a:b].imag ** 2, r0 + a, c0, la, lr)
                    ql[l0:l0 + s_.shape[0], l1:l1 + s_.shape[1]] += s_
                    if qn is not None:
                        nz_ = np.where(mask[a:b], _fine(np, c['noise'], c['gi'], c['gj'], step, r0 + a, r0 + b, c0, c1), 0)
                        s_, l0, l1 = _looks(np, nz_, r0 + a, c0, la, lr)
                        qn[l0:l0 + s_.shape[0], l1:l1 + s_.shape[1]] += s_
                _on_threads(looks, r1 - r0, piece, align=la, offset=r0)
            if ql is not None:
                if xp is not np:
                    a, l0, l1 = _looks(xp, img.real ** 2 + img.imag ** 2, r0, c0, la, lr)
                    ql[l0:l0 + a.shape[0], l1:l1 + a.shape[1]] += a
                    if qn is not None:
                        nz_ = xp.where(mask, _fine(xp, c['noise'], c['gi'], c['gj'], step, r0, r1, c0, c1), 0)
                        qn[l0:l0 + a.shape[0], l1:l1 + a.shape[1]] += _looks(xp, nz_, r0, c0, la, lr)[0]
                else:
                    l0, l1 = r0 // la, c0 // lr
                    a = ql[l0:(r1 - 1) // la + 1, l1:(c1 - 1) // lr + 1]
                ci_ = np.arange(l0, l0 + a.shape[0]) * la + la // 2 - r0
                cj_ = np.arange(l1, l1 + a.shape[1]) * lr + lr // 2 - c0
                ii, jj = np.nonzero((ci_ >= 0) & (ci_ < r1 - r0))[0], np.nonzero((cj_ >= 0) & (cj_ < c1 - c0))[0]
                mk = mask[xp.asarray(ci_[ii])[:, None], xp.asarray(cj_[jj])[None, :]]
                mk = mk.get() if xp is not np else mk
                tgt = qk[l0 + ii[:, None], l1 + jj[None, :]]
                qk[l0 + ii[:, None], l1 + jj[None, :]] = np.where(mk, k, tgt)
            if image is not None and xp is np:
                def put(a, b):
                    if overlap == 'sum':
                        image[r0 + a:r0 + b, c0:c1] += img[a:b]
                    else:
                        np.copyto(image[r0 + a:r0 + b, c0:c1], img[a:b], where=mask[a:b])
                _on_threads(put, r1 - r0, piece)
            elif image is not None:
                ih = img.get()
                if overlap == 'sum':
                    image[r0:r1, c0:c1] += ih
                else:
                    np.copyto(image[r0:r1, c0:c1], ih, where=mask.get())
            timing['assemble'] += time.perf_counter() - t0
        timing['profiles'] += former.seconds['profiles']
        timing['kernel'] += former.seconds['kernel'] - former.seconds['profiles']
        former.release()
        sync()
        timing['formation'] += time.perf_counter() - tb
        regions.append(dict(burst=(listing[k]['name'], listing[k]['index']), i0=c['i0'], i1=c['i1'], j0=c['j0'], j1=c['j1'],
                            pixels=npix, seconds=time.perf_counter() - tb))
        if progress:
            progress(f"{listing[k]['name']} burst {listing[k]['index']}: {npix} pixels of {nx}x{ny}, {regions[-1]['seconds']:.1f} s")
    if ql is not None:
        if overlap == 'sum' and image is not None:      # the looks of the coherent sum, not the sum of the bursts' looks
            ql[:] = 0
            for r0 in range(0, nx, la * 64):
                blk = np.asarray(image[r0:r0 + la * 64])
                a, l0, l1 = _looks(np, blk.real ** 2 + blk.imag ** 2, r0, 0, la, lr)
                ql[l0:l0 + a.shape[0], l1:l1 + a.shape[1]] += a
        cnt = np.outer(np.bincount(np.arange(nx) // la), np.bincount(np.arange(ny) // lr))
        ql = (ql / cnt).astype(np.float32)
        qn = None if qn is None else (qn / cnt).astype(np.float32)
    bw = _ground_bandwidth(metas, origin + (nx / 2.0) * spx * e1 + (ny / 2.0) * spy * e2, e1, e2, height)
    order = np.argsort(np.concatenate([m['tx_time'] for m in metas]))
    meta = dict(frame)
    for key in ('tx', 'rcv', 'tx_time'):
        meta[key] = np.concatenate([m[key] for m in metas])[order]
    meta['mode'] = 'TOPS'
    K = cols[0]['S'].shape[1]
    band = (float(cols[0]['fmin']), float(cols[0]['fmin'] + (K - 1) * cols[0]['df']))
    notes = notes + [f'{b["name"]} burst {b["index"]}: ' + '; '.join(m['notes'][1:]) for b, m in zip(listing, metas)]
    src = s1.beta_constant(frame.get('collector', ''), listing[0]['name'][:2])[1]
    notes.append('beta nought: elevation and element antenna patterns, range, processing and receiver gains normalized '
                 '(AUX_CAL, AUX_INS' + (", AUX_PP1's gain of each beam" if aux_pp1 is not None else '') + '; '
                 + (f'the constant of {src})' if src else 'no constant for this mission: relative radiometry only)')
                 + ('; the elevation pattern read at the DEM\'s surface' if dem is not None else '')
                 if aux_cal is not None else
                 'not calibrated: each subswath keeps its elevation antenna pattern and its own gain (no AUX_CAL and AUX_INS '
                 'given); the element pattern (scalloping) is taken out by a model')
    if isinstance(window, str) and window == 'esa':
        used = sorted({m['burst']['name']: s1.ESA_PROCESSING[m['burst']['name']][1] for m in metas}.items())
        notes.append("azimuth window: ESA's Hamming coefficients, " + ', '.join(f'{n} {a:.2f}' for n, a in used))
        window = ('hamming', float(np.median([a for _, a in used])))
    if isinstance(image, np.memmap):
        image.flush()
    return dict(image=image, quicklook=ql, quicklook_burst=qk, noise_quicklook=qn, origin=origin, e1=e1, e2=e2, spx=spx, spy=spy,
                meta=meta, band=band,
                bandwidth=bw, window=(window, None), mode='TOPS', timing=timing, regions=regions,
                bursts=[(b['name'], b['index']) for b in listing], burst_ids=[m['burst'].get('burst_id') for m in metas],
                notes=notes, overlap=overlap, troposphere=tropo, radiometry='beta0' if aux_cal is not None else None)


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


def write_ground(path, out, *, formats=('sicd',), geotiff_spacing=None, crs=None):
    """Write form_sentinel1's ground product `out` (grid 'ground', keep_image=True): 'sicd' a SICD of the complex image on
    its plane (fastsar.products.write_sicd: Grid.Type PLANE; one center of aperture time for the image, so SICD's
    range-Doppler projection is exact on the plane and approximate off it), 'geotiff' the amplitude resampled to a
    north-up map (products.geocode_image; crs default the scene's UTM zone), and always a JSON sidecar (path +
    '.json') with the bursts, the tiles' burst choice, the corrections and the notes. path without extension; it
    comes first, as in the other writers.
    -> list of the files written."""
    import json
    import os
    from . import products
    path = os.fspath(path)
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
                burst_ids=out.get('burst_ids'), overlap=out.get('overlap'),
                origin_local=np.asarray(out['origin']).tolist(), e1=np.asarray(out['e1']).tolist(), e2=np.asarray(out['e2']).tolist(),
                spacing=[out['spx'], out['spy']], shape=list(np.shape(out['image'])), frame=dict(
                    origin_ecef=np.asarray(out['meta']['origin']).tolist(), R=np.asarray(out['meta']['R']).tolist()),
                band_hz=list(out['band']), bandwidth_cycles_per_m=list(out['bandwidth']), window=list(out.get('window') or []),
                troposphere=out.get('troposphere'), radiometry=out.get('radiometry'),
                regions=[dict(burst=list(r['burst']), i0=r['i0'], i1=r['i1'], j0=r['j0'], j1=r['j1'], pixels=r['pixels'])
                         for r in out['regions']],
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


def _polyfit2(x, y, v, n0, n1):
    """Least-squares coefficients c [n0 + 1, n1 + 1] of v [a, b] ~ sum c_ij x_i^i y_j^j on the grid x [a], y [b],
    and the largest misfit."""
    A = np.stack([(x[:, None] ** i * y[None, :] ** j).ravel() for i in range(n0 + 1) for j in range(n1 + 1)], 1)
    sc = np.abs(A).max(0)
    c = np.linalg.lstsq(A / sc, v.ravel(), rcond=None)[0] / sc
    return c.reshape(n0 + 1, n1 + 1), float(np.abs(A @ c - v.ravel()).max())


def slc_sicd(result):
    """SICD metadata (io.SICDMetadata) of one burst of form_sentinel1(grid='slc'), and its image as the SICD
    array [rows, cols] = [samples, lines]: Grid.Type RGZERO with the RMA block's INCA parameters. Rows run along
    slant range, columns along zero-Doppler time (the view from above for a right-looking radar). The center of
    aperture time of a pixel is when the steered beam center crosses it (TimeCOAPoly), its Doppler centroid then the
    column's spectral center (DopCentroidPoly, DeltaKCOAPoly: the TOPS ramp, far beyond the line rate), and the
    Doppler rate scale factor comes from the orbit's range history about each pixel, so SICD's own projection
    returns the grid's points. Times count from the burst's first pulse (the zero-Doppler times of a TOPS burst's
    lines reach before it and after its last pulse). The aperture reference is the orbit the grid was laid on (meta['orbit']).
    -> (metadata, array, the polynomials' largest misfits: dict(time_coa_s, doppler_hz, drsf))."""
    from datetime import datetime, timezone
    from . import _sicdxml, __version__
    from .raw import hermite_orbit
    from .io import local_to_ecf
    meta, g = result['meta'], result['grid']
    b = meta['burst']
    img = np.asarray(result['image'])
    L, N = img.shape
    orb = hermite_orbit(*meta['orbit'])
    times, ranges = np.asarray(g['times'], np.float64), np.asarray(g['ranges'], np.float64)
    txt = np.asarray(meta['tx_time'], np.float64)
    tref = float(txt[0])                                        # SICD's collection start: the first pulse, GPS s
    dur = float(txt[-1] - txt[0] + np.median(np.diff(txt)))     # to one pulse interval after the last
    l0, s0 = L // 2, N // 2
    li = np.unique(np.linspace(0, L - 1, 33).round().astype(int))
    si = np.unique(np.linspace(0, N - 1, 41).round().astype(int))
    pts = np.asarray(result['points'], np.float64) if result.get('points') is not None else \
        zero_doppler_grid(meta, times, ranges)
    P = pts[np.ix_(li, si)]
    X = local_to_ecf(P, meta)
    scp = local_to_ecf(pts[l0, s0], meta)
    a_ca, v_ca = orb(times)
    dt = float(g['dt'])
    ss_r = C / (2.0 * float(g['fs']))
    ss_c = float(np.linalg.norm(local_to_ecf(pts[min(l0 + 1, L - 1), s0], meta) - local_to_ecf(pts[max(l0 - 1, 0), s0], meta))
                 / (min(l0 + 1, L - 1) - max(l0 - 1, 0)))
    x, y = (si - s0) * ss_r, (li - l0) * ss_c
    # center of aperture: the pulse at which the beam center crosses each point, at the echo's two-way mid time
    band, aw, rw = s1.ESA_PROCESSING[b['name']]
    beam = s1.tops_beam(meta, antenna_length=None, moving_receiver=False, doppler_shift=False)
    pc, _ = _crossing(meta, beam, P.reshape(-1, 3), step=1)
    k = np.clip(np.nan_to_num(pc, nan=0.5 * (len(txt) - 1)), 0, len(txt) - 1)
    t_coa = (np.interp(k, np.arange(len(txt)), txt) + ranges[si][None, :].repeat(len(li), 0).ravel() / C).reshape(len(li), len(si))
    a_coa, v_coa = orb(t_coa.ravel())
    w = X.reshape(-1, 3) - a_coa
    fd = ((2.0 * s1.F_CARRIER / C) * np.sum(v_coa * w, 1) / np.linalg.norm(w, axis=1)).reshape(len(li), len(si))
    # Doppler rate scale factor: R(t)^2 = R_ca^2 + drsf |v_ca|^2 (t - t_ca)^2 through the center of aperture where
    # that is far enough from closest approach, and through a second on either side elsewhere
    r_ca = np.linalg.norm(X - a_ca[li][:, None, :], axis=-1)
    v2 = np.sum(v_ca[li] ** 2, -1)[:, None]
    tca = times[li][:, None]
    side = [np.linalg.norm(X - orb(times[li] + d)[0][:, None, :], axis=-1) ** 2 for d in (-1.0, 1.0)]
    drsf = (0.5 * (side[0] + side[1]) - r_ca ** 2) / v2
    far = np.abs(t_coa - tca) > 0.3
    r_coa2 = np.sum(w * w, 1).reshape(len(li), len(si))
    drsf = np.where(far, (r_coa2 - r_ca ** 2) / (v2 * np.where(far, t_coa - tca, 1.0) ** 2), drsf)
    # polynomials in the row coordinate (x, m of slant range) and the column coordinate (y, m along the track)
    tcoa_p, e_t = _polyfit2(x, y, (t_coa - tref).T, 2, 3)
    dop_p, e_f = _polyfit2(x, y, fd.T, 2, 3)
    drsf_p, e_d = _polyfit2(x, y, drsf.T, 2, 2)
    tsec = lambda t: t - tref
    to = np.linspace(min(times[0], txt[0]) - 0.5, max(times[-1], txt[-1]) + 0.5, 64)
    ao = orb(to)[0]
    tc = 0.5 * (tsec(to[0]) + tsec(to[-1]))
    shift = np.polynomial.Polynomial([-tc, 1.0])
    arp = [np.polynomial.Polynomial(np.polynomial.Polynomial.fit(tsec(to) - tc, ao[:, i], 5).convert().coef)(shift).coef for i in range(3)]
    u_row = (scp - a_ca[l0]) / np.linalg.norm(scp - a_ca[l0])
    u_col = v_ca[l0] - (v_ca[l0] @ u_row) * u_row
    u_col /= np.linalg.norm(u_col)
    Br = abs(float(b['chirp_rate'])) * float(b['chirp_length'])
    bw_r, bw_c = 2.0 * Br / C, band * dt / ss_c
    wid = _sicdxml.hamming_width
    half = 0.5 / ss_c
    leap = 16.0 if tref < 1119744016 else 17.0 if tref < 1167264017 else 18.0
    utc = np.datetime64('1980-01-06T00:00:00', 'ns') + np.timedelta64(int(round((tref - leap) * 1e9)), 'ns')
    pol = meta.get('polarization')
    sm = _sicdxml.build_rgzero(dict(
        collector=meta.get('collector') or 'UNKNOWN', core_name=f"{meta.get('core_name') or 'UNKNOWN'}_{b['name']}_{b['index']}",
        mode='DYNAMIC STRIPMAP', application=f'FastSAR {__version__}',
        created=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ'), rows=N, cols=L, scp_pixel=(s0, l0), scp=scp,
        start=str(np.datetime64(utc, 'us')) + 'Z', duration=dur, arp=arp,
        f0=float(s1.F_CARRIER - Br / 2), f1=float(s1.F_CARRIER + Br / 2), pol=f'{pol[0]}:{pol[1]}' if pol else 'UNKNOWN',
        t0=0.0, t1=dur, t_coa=tcoa_p,
        row=dict(u=u_row, ss=ss_r, wid=wid(rw) / bw_r, bw=bw_r, kctr=2.0 * s1.F_CARRIER / C, k1=-bw_r / 2, k2=bw_r / 2, dk=0.0,
                 window=None if rw >= 1 else ('hamming', rw)),
        col=dict(u=u_col, ss=ss_c, wid=wid(aw) / bw_c, bw=bw_c, kctr=0.0, k1=-half, k2=half, dk=dop_p * dt / ss_c,
                 window=None if aw >= 1 else ('hamming', aw)),
        r_ca=float(np.linalg.norm(scp - a_ca[l0])), t_ca=[float(tsec(times[l0])), dt / ss_c], drsf=drsf_p, doppler=dop_p,
        freq_zero=float(s1.F_CARRIER), beam='SV' if result.get('radiometry') else 'NO',
        ipp=(0.0, dur, len(txt)),
        beta=(1.0 / s1.DN_SCALE[b['name'][:2]] ** 2) if result.get('radiometry') == 'dn' else None))
    return sm, img.T, dict(time_coa_s=e_t, doppler_hz=e_f, drsf=e_d)


def write_slc(path, result, *, formats=('sicd',), meta=None, height=0.0):
    """Write one burst of form_sentinel1(grid='slc') (`result`, an element of its list) to `path` without extension.
    'sicd': path + '.nitf', a SICD on the
    burst's grid of slant range by zero-Doppler time (slc_sicd; RGZERO with the INCA parameters and the TOPS Doppler
    centroid as DeltaKCOAPoly). 'geotiff': path + '.tif', the complex image (complex64, lines down the rows, samples
    across) with ground control points at the grid's points every 64 lines and 256 samples; needs rasterio. Always a
    JSON sidecar (path + '.json': the grid's first zero-Doppler time (GPS s), line interval, first two-way slant
    range time, sampling rate, the burst and its ID, the processing, the radiometry, and the deramp of slc_doppler).
    meta: the burst's reader meta when the result does not carry it. -> list of the files written."""
    import json
    import os
    from .io import ecf_to_geodetic, local_to_ecf
    path = os.fspath(path)
    img = np.asarray(result['image'], np.complex64)
    g = result['grid']
    meta = result.get('meta') if meta is None else meta
    files = []
    if 'sicd' in formats:
        from . import _nitf, _sicdxml
        sm, a, _ = slc_sicd(dict(result, meta=meta))
        _nitf.write_sicd(path + '.nitf', a, sm.to_xml_bytes(), corners=sm.GeoData.ImageCorners.get_array(),
                         spec=_sicdxml.specification(sm))
        files.append(path + '.nitf')
    if 'geotiff' in formats:
        from . import _deps
        _deps.require('rasterio')
        import rasterio
        import warnings
        from rasterio.control import GroundControlPoint
        L, N = img.shape
        li = np.unique(np.r_[np.arange(0, L, 64), L - 1])
        si = np.unique(np.r_[np.arange(0, N, 256), N - 1])
        pl = (np.asarray(result['points'])[np.ix_(li, si)] if result.get('points') is not None else
              zero_doppler_grid(meta, g['times'][li], g['ranges'][si], height=height))
        lat, lon, h = ecf_to_geodetic(local_to_ecf(pl, meta).reshape(-1, 3))
        I, J = np.meshgrid(li, si, indexing='ij')
        gcps = [GroundControlPoint(row=float(i) + 0.5, col=float(j) + 0.5, x=float(x), y=float(y), z=float(z))
                for i, j, x, y, z in zip(I.ravel(), J.ravel(), np.ravel(lon), np.ravel(lat), np.ravel(h)) if np.isfinite(z)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', rasterio.errors.NotGeoreferencedWarning)     # located by its control points
            with rasterio.open(path + '.tif', 'w', driver='GTiff', height=img.shape[0], width=img.shape[1], count=1,
                               dtype='complex64', compress='deflate') as dst:
                dst.write(img[None])
                dst.gcps = (gcps, 'EPSG:4979')
        files.append(path + '.tif')
    b = result['burst']
    side = dict(product='FastSAR Sentinel-1 TOPS SLC burst', subswath=b['name'], burst_index=b['index'], burst_id=g.get('burst_id'),
                first_line_time_gps=float(g['times'][0]), line_interval=float(g['dt']), lines=int(img.shape[0]),
                first_sample_two_way_time=float(g['taus'][0]), sampling_rate=float(g['fs']), samples=int(img.shape[1]),
                phase_convention='ESA: pixel times exp(-j 4 pi R0 / lambda), R0 the slant range of its sample',
                processing=dict(zip(('azimuth_band_hz', 'azimuth_hamming', 'range_hamming'), s1.ESA_PROCESSING[b['name']])),
                radiometry=('ESA digital numbers: |DN|^2 = beta nought times %g^2' % s1.DN_SCALE[b['name'][:2]]
                            if result.get('radiometry') == 'dn' else 'not calibrated'),
                notes=result.get('notes'))
    if meta is not None:
        d = slc_doppler(meta, g, height=height)
        side['deramp'] = dict(t_ref_gps=d['t_ref'], samples=d['samples'].tolist(), kt_hz_per_s=d['kt'].tolist(),
                              fdc_hz=d['fdc'].tolist(), grid_lines=d['lines'].tolist(),
                              doppler_hz=np.where(np.isfinite(d['doppler']), d['doppler'], None).tolist(),
                              formula='phase(t, sample) = -pi kt (t - t_ref)^2 - 2 pi fdc (t - t_ref), kt and fdc linear between samples')
    with open(path + '.json', 'w') as fh:
        json.dump(side, fh, indent=1)
    return files + [path + '.json']
