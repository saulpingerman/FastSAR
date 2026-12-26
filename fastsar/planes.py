"""The slant plane of a spotlight image, and resampling between it and the ground plane.

    out = fastsar.form_cphd('scene_CPHD.cphd', axes='los', window=False)     # ground plane, axes along the line of sight
    slant = fastsar.planes.to_slant(out, spacing=(0.25, 0.30))               # azimuth, range (m)

Planes. FastSAR forms a spotlight image on a ground plane, where backprojection is exact for any track. The slant
plane is the plane through the scene center point (SCP) that holds the antenna's position and velocity at the
center of aperture (COA, the mid-aperture pulse): e2 along the line of sight from the antenna to the SCP, e1 = e2 x
normal along azimuth, the normal on the upward side. A pixel at azimuth a and range r of the slant image shows the
ground point that has, at the COA, the range and the range rate of the point SCP + a e1 + r e2 of the slant plane.
That is the projection of a SICD with Grid.Type PLANE and ImagePlane SLANT, so a SICD reader's own projection of a
slant product is the map used here (ground_to_slant, slant_to_ground: closed forms).

Baseband. Backprojection leaves each scatterer's image on a carrier, exp(j 4 pi fc (R - R0) / c) in the range R to
the COA antenna position. deramp removes it, exactly at every pixel: the image's spectrum is then centered at zero
on both axes, and a scatterer's phase is -4 pi fc / c times its range less the SCP's (SICD's convention, Sgn -1).

Resampling. On ground axes along the line of sight (form_cphd(axes='los')) the baseband spectrum is a
parallelogram: its extent along e1 (across the line of sight) is the azimuth band's alone, and each line along e1
is therefore band limited however the spectrum wraps along e2. to_slant interpolates along e1 first, to the
azimuth positions of the slant grid, which leaves a spectrum that is a rectangle in azimuth and ground range, then
along e2 to the slant ranges (resample.warp: FFT oversampling by two and a Kaiser sinc). sampling gives the
spacings this takes from the exact spectrum of the collection at points of the scene. to_ground is the reverse,
for complex images or, with a cubic kernel, detected ones.

Squint. The slant rectangle that bounds a ground rectangle is larger than its outline wherever the collection is
squinted: lines across the line of sight on the ground keep their range and so lie along the slant azimuth, while
lines along it cross the slant plane's range lines at an angle. to_slant leaves the slant pixels whose ground point
lies outside the ground image at 0. footprint gives the ground rectangle on the same axes that holds the whole
outline of a slant rectangle, the image to form when those corners are wanted (process_cphd(fill=True)), and
unambiguous the extents about the scene center past which a backprojected image repeats the scene (its azimuth
ambiguities, from the pulse spacing), where a fill stops.

Detected products. regrid moves a slant-plane image to another sampling of its own plane (the same axes and scene
center point; square pixels for a display product), with a cubic kernel for a detected image.

Devices. deramp, to_slant, to_ground and regrid work where the image is: a NumPy array on the host, a CuPy array
on its GPU (kernels in double: resample_cuda; their blocks are sized to the free device memory, _xp.cuda_block,
and the intermediate image of a resampling is kept on the host when the device cannot hold it), a JAX array on
JAX's device (float32 throughout, as a TPU needs: resample_jax), and the product holds an array of the same kind.
The maps are computed on the host at the knots.
"""
import numpy as np

from . import _xp, resample

C = 299792458.0

__all__ = ['coa', 'slant_frame', 'ground_to_slant', 'slant_to_ground', 'sampling', 'support', 'deramp', 'to_slant',
           'to_ground', 'regrid', 'footprint', 'unambiguous']


def _unit(v):
    return v / np.linalg.norm(v)


def coa(meta, pulses=None):
    """Center of aperture: the mid-aperture pulse's time (s), and the antenna's position and velocity then (local
    frame), from the polynomial fit of position against time that products.sicd_meta writes as ARPPoly. pulses:
    (first, last + 1) of the pulses the image used (form_cphd's output entry), default all of them."""
    ant = 0.5 * (np.asarray(meta['tx'], np.float64) + np.asarray(meta['rcv'], np.float64))
    t = np.asarray(meta['tx_time'], np.float64)
    lo, hi = (0, len(t)) if pulses is None else pulses
    m, tc = (int(lo) + int(hi)) // 2, 0.5 * (t[0] + t[-1])
    fit = [np.polynomial.Polynomial.fit(t - tc, ant[:, k], int(min(5, len(t) - 1))) for k in range(3)]
    return float(t[m]), np.array([f(t[m] - tc) for f in fit]), np.array([f.deriv()(t[m] - tc) for f in fit])


def slant_frame(meta, scp, pulses=None):
    """The slant plane at the scene center point scp [3] (local): dict(scp, arp, vel, t (COA), r0 (range of the
    SCP), e1 (azimuth), e2 (range, the line of sight), normal (e1 x e2, upward), v1, v2 (the velocity along e1, e2)).
    pulses: as coa's."""
    t, arp, vel = coa(meta, pulses)
    scp = np.asarray(scp, np.float64)
    r0 = float(np.linalg.norm(scp - arp))
    e2 = (scp - arp) / r0
    n = _unit(np.cross(e2, vel))
    if n[2] < 0:
        n = -n
    e1 = np.cross(e2, n)
    return dict(scp=scp, arp=arp, vel=vel, t=t, r0=r0, e1=e1, e2=e2, normal=n, v1=float(vel @ e1), v2=float(vel @ e2))


def ground_to_slant(fr, g):
    """Slant-plane coordinates (a, r) (m from the SCP along azimuth and range) of points g [..., 3] (local): the
    point of the slant plane with the same range and range rate at the COA."""
    w = np.asarray(g, np.float64) - fr['arp']
    R, c = np.linalg.norm(w, axis=-1), w @ fr['vel']
    v1, v2 = fr['v1'], fr['v2']
    v = np.hypot(v1, v2)
    al = c / v                                                    # along the velocity
    pe = np.sqrt(np.maximum(R * R - al * al, 0.0)) * np.sign(v1)   # across it, on the SCP's side
    return (al * v1 - pe * v2) / v, (al * v2 + pe * v1) / v - fr['r0']


def slant_to_ground(fr, a, r, hz):
    """The points [..., 3] (local) at height z = hz (one value, or one per point) that slant-plane coordinates
    (a, r) show."""
    a, r, hz = np.broadcast_arrays(np.asarray(a, np.float64), np.asarray(r, np.float64), np.asarray(hz, np.float64))
    arp, vel = fr['arp'], fr['vel']
    q2 = fr['r0'] + r
    c = a * fr['v1'] + q2 * fr['v2']
    wz = hz - arp[2]
    vh = np.hypot(vel[0], vel[1])
    al = (c - wz * vel[2]) / vh
    s = np.sign((fr['scp'][0] - arp[0]) * -vel[1] + (fr['scp'][1] - arp[1]) * vel[0])
    pe = s * np.sqrt(np.maximum(a * a + q2 * q2 - wz * wz - al * al, 0.0))
    return np.stack([arp[0] + (al * vel[0] - pe * vel[1]) / vh, arp[1] + (al * vel[1] + pe * vel[0]) / vh,
                     hz], -1)


def _grid(out):
    nx, ny = np.shape(out['image'])[:2]
    return (nx, ny, np.asarray(out['origin'], np.float64), np.asarray(out['e1'], np.float64),
            np.asarray(out['e2'], np.float64), float(out['spx']), float(out['spy']))


def _scp(out):
    if out.get('scp') is not None:
        return np.asarray(out['scp'], np.float64)
    nx, ny, o, e1, e2, spx, spy = _grid(out)
    return o + (nx // 2) * spx * e1 + (ny // 2) * spy * e2            # the center pixel, as products.sicd_meta


def sampling(fr, ant, band, points, e1, e2):
    """The spectrum of the baseband ground image at points [n, 3] of the scene, from the collection itself: pulse
    p at frequency f contributes the spatial frequency (2 f / c) u_p - (2 fc / c) u_coa, u the horizontal part of
    the unit vector from the antenna to the point. ant [P, 3]: the pulses used; band: first and last frequency.

    -> dict of the largest full widths (cycles/m; twice the largest offset from zero) over the points: bx along e1;
    by along e2 of the image resampled to the slant azimuths (to_slant's second pass); by_full along e2 of the
    ground image itself (wider than by under squint: the spacing 1 / by wraps the spectrum along e2 without
    aliasing it, which to_slant undoes, while an image to be used as it is needs 1 / by_full); ba, br of the slant image
    along azimuth and range; ba_min: the azimuth width at the first frequency (the rectangle inscribed in the
    slant spectrum, whose azimuth width grows with frequency)."""
    pts = np.atleast_2d(np.asarray(points, np.float64))
    e1, e2 = np.asarray(e1, np.float64), np.asarray(e2, np.float64)
    ant = np.asarray(ant, np.float64)
    ant = ant[np.unique(np.round(np.linspace(0, len(ant) - 1, 129)).astype(int))]
    u = pts[:, None] - ant[None]
    u /= np.linalg.norm(u, axis=-1, keepdims=True)                    # [n, p, 3]
    uc = pts - fr['arp']
    uc /= np.linalg.norm(uc, axis=-1, keepdims=True)
    f = np.array([band[0], band[1]], np.float64)
    K = (2 / C) * (f[None, None, :, None] * u[:, :, None, :] - f.mean() * uc[:, None, None, :])     # [n, p, 2, 3]
    kx, ky = K @ e1, K @ e2
    a, r = ground_to_slant(fr, pts)
    hz, h = pts[:, 2], 1.0
    ga = (slant_to_ground(fr, a + h, r, hz) - slant_to_ground(fr, a - h, r, hz)) / (2 * h)       # dg/da [n, 3]
    gr = (slant_to_ground(fr, a, r + h, hz) - slant_to_ground(fr, a, r - h, hz)) / (2 * h)
    gax, gay, grx, gry = (v[:, None, None] for v in (ga @ e1, ga @ e2, gr @ e1, gr @ e2))
    ka, kr = kx * gax + ky * gay, kx * grx + ky * gry
    full = lambda k: float(2 * np.abs(k).max())
    return dict(bx=full(kx), by=full(kx * (grx / gry) + ky), by_full=full(ky), ba=full(ka), br=full(kr),
                ba_min=full(ka[:, :, 0]))


def _frame(out):
    return slant_frame(out['meta'], _scp(out), out.get('pulses'))


def _used(out):
    """The antenna positions [P, 3] (local) of the pulses an image used."""
    ant = 0.5 * (np.asarray(out['meta']['tx'], np.float64) + np.asarray(out['meta']['rcv'], np.float64))
    lo, hi = out.get('pulses') or (0, len(ant))
    return ant[int(lo):int(hi)]


def support(fr, ant, band, d1, d2):
    """The baseband spectrum at the scene center along two directions of the ground d1, d2 [3] (an image's axes;
    for a slant image the ground displacement of a meter of azimuth and of range): pulse p at frequency f lies at
    (2 f / c) u_p - (2 fc / c) u_coa, u the unit vector from the antenna to the scene center.
    -> dict(k1, k2: (least, greatest) spatial frequency along each (cycles/m), over the pulses and the band;
    k1_mid, k1_min: the same along d1 at the center frequency and at the first frequency alone)."""
    u = fr['scp'] - np.asarray(ant, np.float64)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    f = np.array([band[0], 0.5 * (band[0] + band[1]), band[1]], np.float64)
    K = (2 / C) * (f[None, :, None] * u[:, None, :] - f[1] * fr['e2'])                     # [p, 3, 3]
    k1, k2 = K @ np.asarray(d1, np.float64), K @ np.asarray(d2, np.float64)
    lim = lambda k: (float(k.min()), float(k.max()))
    return dict(k1=lim(k1), k2=lim(k2), k1_mid=lim(k1[:, 1]), k1_min=lim(k1[:, 0]))


def _center_band(fr, ant, band, d1, d2):
    """The band at the center of the aperture, as SICD's ImpRespBW means it ("Spatial bandwidth ... used to form the impulse
    response ... Measured at the center of support for the SCP"). Two lines cross at the center of the baseband spectrum (support):
    the center pulse over the whole band, and the center frequency over all pulses. Along d1 and along d2 the longer of
    their projections: on axes along the line of sight, the azimuth band at the center frequency and 2 B cos(graze) / c.
    -> ((least, greatest) along d1, (least, greatest) along d2), cycles/m. Under squint the ground spectrum is sheared, and its
    extents (support) are wider than these, by up to 1.8 on real spotlights."""
    u = fr['scp'] - np.asarray(ant, np.float64)
    u = u[np.unique(np.round(np.linspace(0, len(u) - 1, 513)).astype(int))]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    fc = 0.5 * (band[0] + band[1])
    pulse, line = (2 / C) * np.outer([band[0] - fc, band[1] - fc], fr['e2']), (2 * fc / C) * (u - fr['e2'])
    out = []
    for d in (d1, d2):
        k = [v @ np.asarray(d, np.float64) for v in (pulse, line)]
        out.append(max(((float(v.min()), float(v.max())) for v in k), key=lambda q: q[1] - q[0]))
    return tuple(out)


def _stated(fr, ant, band, d1, d2, window=None):
    """What a spotlight product states of its resolution along d1 and d2: dict(bandwidth, center_band, impulse_width).
    center_band: the band at the center of the aperture (_center_band), (least, greatest) along each; bandwidth: its widths
    (cycles/m), SICD's ImpRespBW. impulse_width: the image's own -3 dB widths (m) at the scene center, the response cut along
    each axis and summed over the pulses and the frequencies with the image's window (out['window']: names along azimuth and range,
    or None; 'sva' counts as the uniform aperture it starts from). It is the transform of the whole support projected on
    the axis: on a support that squint shears it is finer than the center band gives. On axes turned from the line of sight it
    is coarser, and there the band stated is the one that gives the image's width, so that no product claims more than it has."""
    from .cphd import _taylor
    ant, t, x = np.asarray(ant, np.float64), np.arange(len(ant)), (np.arange(256) + 0.5) / 256        # the middles of equal parts
    u = fr['scp'] - np.stack([np.interp(x * (len(ant) - 1), t, ant[:, i]) for i in range(3)], 1)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    f = band[0] + (band[1] - band[0]) * (np.arange(64) + 0.5) / 64
    K = (2 / C) * (f[None, :, None] * u[:, None] - 0.5 * (band[0] + band[1]) * fr['e2'])

    def weights(w, n):
        if w == 'taylor':
            return np.asarray(_taylor(n), np.float64)
        if w in (None, 'uniform', 'sva'):
            return np.ones(n)
        a = 0.5 if w == 'hann' else float(w[1] if isinstance(w, (tuple, list)) else w)
        return a - (1 - a) * np.cos(2 * np.pi * (np.arange(n) + 0.5) / n)

    def width(k, w, x):                                         # of the transform of the support projected on the axis
        h, e = np.histogram(k, 512, weights=w)
        c = 0.5 * (e[1:] + e[:-1])
        z = np.exp(2j * np.pi * np.outer(x, c - c.mean())) @ h
        p = np.abs(z) ** 2                                       # (the same on either side of the peak: the weights are real)
        m = int(np.argmax(p < 0.5 * p[0]))
        return 2 * float(x[m - 1] + (p[m - 1] - 0.5 * p[0]) / (p[m - 1] - p[m]) * (x[m] - x[m - 1])) if m else np.nan
    window = window or (None, None)
    one, w = np.ones(K.shape[:2]).ravel(), np.outer(weights(window[0], len(u)), weights(window[1], len(f))).ravel()
    cen, own = [], []
    for d, (lo, hi) in zip((d1, d2), _center_band(fr, ant, band, d1, d2)):
        if not hi - lo > 1e-6:                                    # one pulse, or a train that does not move: no resolution
            cen.append((-5e-7, 5e-7))
            own.append(np.nan)
            continue
        k, x = (K @ np.asarray(d, np.float64)).ravel(), np.linspace(0.0, 2.0 / (hi - lo), 401)
        b, mid = 0.8859 / width(k, one, x), 0.5 * (lo + hi)
        if b < 0.995 * (hi - lo):
            lo, hi = mid - b / 2, mid + b / 2
        cen.append((lo, hi))
        own.append(width(k, w, x))
    return dict(bandwidth=tuple(hi - lo for lo, hi in cen), center_band=tuple(cen), impulse_width=tuple(own))


def _slant_resolution(out):
    """The resolution (range, azimuth) (m) of a spotlight product's aperture in the slant plane, uniformly weighted: 0.886 over the
    band at the center of the aperture (_stated) on the slant image's own axes, whatever axes the product lies on. (Carried back
    from a ground product's axes the two mix where the aperture is wide, the scene steep and the view squinted.) None for the
    product of a moving beam, or of another former."""
    from ._siddxml import _HALF_POWER
    if out.get('mode') != 'spotlight' or out.get('dsin') is not None or out.get('band') is None:
        return None
    fr = _frame(out)
    az, rg = _stated(fr, _used(out), out['band'], *_slant_axes(fr, float(fr['scp'][2])))['bandwidth']
    return _HALF_POWER / rg, _HALF_POWER / az


def _folded(fr, ant, band, d1, d2, spacing, window=None):
    """The share of a spotlight's spectrum (energy, with the image's window 'taylor' or None) at the scene center that a grid of this
    spacing along d1 and d2 folds: the part beyond 1 / (2 spacing) from the spectrum's center on either axis."""
    from .cphd import _taylor
    ant, x = np.asarray(ant, np.float64), (np.arange(256) + 0.5) / 256
    u = fr['scp'] - np.stack([np.interp(x * (len(ant) - 1), np.arange(len(ant)), ant[:, i]) for i in range(3)], 1)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    f = band[0] + (band[1] - band[0]) * x
    K = (2 / C) * (f[None, :, None] * u[:, None] - 0.5 * (band[0] + band[1]) * fr['e2'])
    w = np.asarray(_taylor(256), np.float64) ** 2 if window else np.ones(256)
    out = (np.abs(K @ np.asarray(d1, np.float64)) * spacing[0] > 0.5) | (np.abs(K @ np.asarray(d2, np.float64)) * spacing[1] > 0.5)
    return float(w @ out @ w / w.sum() ** 2)


def _slant_axes(fr, hz, h=1.0):
    """The ground displacement [3] of a meter of azimuth and of a meter of range at the scene center."""
    return ((slant_to_ground(fr, h, 0.0, hz) - slant_to_ground(fr, -h, 0.0, hz)) / (2 * h),
            (slant_to_ground(fr, 0.0, h, hz) - slant_to_ground(fr, 0.0, -h, hz)) / (2 * h))


def deramp(out, sign=-1):
    """Bring a ground-plane spotlight image to baseband, in place: multiplied by exp(sign j 4 pi fc (R - R0) / c),
    R each pixel's range to the COA antenna position, R0 the scene center's, fc the center frequency. out['baseband']
    records it (products.sicd_meta reads it); sign=+1 puts the carrier back. A JAX image is replaced in out by the
    new array (computed in float32, to under 1e-3 rad: resample_jax.deramp)."""
    return _deramp(out, sign)


def _deramp(out, sign=-1, *, _cuda=False, _jax=False):
    """deramp's work. _cuda, _jax: the image is on the cuda or jax device of process_cphd's placement."""
    from .patches import _rows
    if bool(out.get('baseband')) == (sign < 0):
        return out
    nx, ny, o, e1, e2, spx, spy = _grid(out)
    img = out['image']
    fr = _frame(out)
    k = sign * 4 * np.pi * 0.5 * (out['band'][0] + out['band'][1]) / C
    dev = resample._device(img)
    if dev is None and _cuda:                                        # a host image through the GPU in blocks of rows
        from . import resample_cuda as dev
    if dev is None and _jax:                                         # or through JAX's device, written in place
        from . import resample_jax as dev
    if dev is not None:
        if _xp.kind(img) == 'cupy' or _cuda:
            dev.deramp(img, o - fr['arp'], spx * e1, spy * e2, fr['r0'], k)
        else:                                                        # the image is given up: freed as blocks are made
            out['image'], img = None, [img]
            out['image'] = dev.deramp(img, o - fr['scp'], spx * e1, spy * e2, fr['e2'], fr['r0'], k)
        out['baseband'] = sign < 0
        return out
    w = (o - fr['arp'])[:, None] + (np.arange(ny) * spy)[None] * e2[:, None]          # [3, ny]: row 0 less the antenna

    def work(sl):
        s = (np.arange(sl.start, sl.stop) * spx)[:, None]
        d = (w[0][None] + s * e1[0]) ** 2
        d += (w[1][None] + s * e1[1]) ** 2
        d += (w[2][None] + s * e1[2]) ** 2
        np.sqrt(d, out=d)
        d -= fr['r0']
        d *= k
        img[sl] *= np.exp(1j * d)
    _rows(work, nx, int(max(1, min(64, (1 << 17) // max(ny, 1)))))
    out['baseband'] = sign < 0
    return out


def _knots(n, step):
    return np.unique(np.round(np.linspace(0, n - 1, max(2, int(np.ceil((n - 1) / step)) + 1))))


def _solve(f, x, iterations=8, h=1.0):
    """Newton's iteration for f(x) = 0 on arrays, the derivative by central differences."""
    for _ in range(iterations):
        x = x - f(x) * (2 * h) / (f(x + h) - f(x - h))
    return x


def _slant_bounds(out, margin=0):
    """The outline of a ground image (less `margin` pixels at each edge) in the slant plane: (a0, a1, r0, r1), m."""
    nx, ny, o, e1, e2, spx, spy = _grid(out)
    mg = int(margin)
    ti, tj = np.linspace(mg, nx - 1 - mg, 65), np.linspace(mg, ny - 1 - mg, 65)
    ij = np.concatenate([np.stack([ti, np.full(65, v)], -1) for v in (mg, ny - 1 - mg)]
                        + [np.stack([np.full(65, v), tj], -1) for v in (mg, nx - 1 - mg)])
    a, r = ground_to_slant(_frame(out), o + ij[:, :1] * spx * e1 + ij[:, 1:] * spy * e2)
    return a.min(), a.max(), r.min(), r.max()


def _outline(bounds, n=129):
    """Points [4 n, 2] along the edges of a rectangle (lo1, hi1, lo2, hi2)."""
    a0, a1, b0, b1 = (float(v) for v in bounds)
    t = np.linspace(0.0, 1.0, n)
    return np.concatenate([np.stack([a0 + (a1 - a0) * t, np.full(n, b0)], -1),
                           np.stack([np.full(n, a1), b0 + (b1 - b0) * t], -1),
                           np.stack([a1 - (a1 - a0) * t, np.full(n, b1)], -1),
                           np.stack([np.full(n, a0), b1 - (b1 - b0) * t], -1)])


def unambiguous(ant, center, e1, e2, f_hi, df):
    """The extents (m) on the ground about center [3] that the sampling of a spotlight collection leaves
    unambiguous: (across, along) the line of sight, along horizontal axes e1 (across) and e2 (along). ant [P, 3]:
    the antenna positions of the pulses used, in order; f_hi: the highest frequency; df: the frequency step.

    Across: the spatial frequency along e1 steps by (2 f / c) d(u.e1) from one pulse to the next (u the unit vector
    from the antenna to center), so an image along e1 repeats every c / (2 f_hi d(u.e1)): a ground point farther
    than half of that from the center shows the scene's azimuth ambiguities, as brightly as the scene itself,
    defocused (backprojection reproduces the aliased history it samples there). The step is the 99th percentile
    of the pulses' steps: a pulse missing here and there (two of 5,202 in an Umbra collection, a step twice the
    others) adds no repetition of its own. Along: the frequency step does the same in range, every
    c / (2 df max|u.e2|)."""
    u = np.asarray(center, np.float64) - np.asarray(ant, np.float64)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    ux = u @ np.asarray(e1, np.float64)
    step = float(np.quantile(np.abs(np.diff(ux)), 0.99)) if len(ux) > 1 else 0.0
    across = C / (2 * float(f_hi) * step) if step > 0 else np.inf
    return across, C / (2 * float(df) * float(np.abs(u @ np.asarray(e2, np.float64)).max()))


def footprint(fr, center, e1, e2, bounds, pad=0.0):
    """The slant rectangle of a ground rectangle, and the ground rectangle that holds the first's whole outline.

    fr: the slant frame (slant_frame). center, e1, e2 [3]: a point of the ground plane (local, its height the
    plane's) and horizontal orthonormal axes in it (form_cphd(axes='los')'s). bounds: (x0, x1, y0, y1), m from
    center along e1 and e2. pad: m added to the slant rectangle on each side for the second (to_slant's grid
    reaches up to a pixel past its bounds).
    -> (slant, ground): slant = (a0, a1, r0, r1), the bounding rectangle of the ground rectangle in the slant plane
    (m from the SCP along azimuth and range, to_slant's bounds); ground = (x0, x1, y0, y1), the bounding rectangle,
    on the same ground axes, of the ground points that the slant rectangle (padded) shows, which holds the ground
    rectangle given. A ground image formed over the second (and its interpolation margin) leaves no pixel of the
    first at 0 in to_slant. The map between the planes carries edges to edges, so the outlines decide both."""
    c, e1, e2 = (np.asarray(v, np.float64) for v in (center, e1, e2))
    xy = _outline(bounds)
    a, r = ground_to_slant(fr, c + xy[:, :1] * e1 + xy[:, 1:] * e2)
    slant = (float(a.min()), float(a.max()), float(r.min()), float(r.max()))
    ar = _outline((slant[0] - pad, slant[1] + pad, slant[2] - pad, slant[3] + pad))
    g = slant_to_ground(fr, ar[:, 0], ar[:, 1], c[2]) - c
    x, y = g @ e1, g @ e2
    b = [float(v) for v in bounds]
    return slant, (min(b[0], float(x.min())), max(b[1], float(x.max())), min(b[2], float(y.min())),
                   max(b[3], float(y.max())))


def _slant_shape(spacing, bounds):
    """The SCP's pixel (i0, j0) and the shape (na, nr) of the slant grid of to_slant."""
    sa, sr = (float(v) for v in np.broadcast_to(np.asarray(spacing, np.float64), (2,)))
    a0, a1, r0, r1 = (float(v) for v in bounds)
    i0, j0 = int(np.ceil(-a0 / sa)), int(np.ceil(-r0 / sr))
    return (i0, j0), (i0 + int(np.ceil(a1 / sa)) + 1, j0 + int(np.ceil(r1 / sr)) + 1)


def to_slant(out, spacing, bounds=None, *, margin=0, valid=None, taps=8, knots=32):
    """A ground-plane spotlight image on axes along the line of sight, resampled to the slant plane.

    out: form_cphd(axes='los')'s output, sampled as sampling asks (spx <= 1 / bx, spy <= 1 / by, with a few
    percent to spare); brought to baseband in place if it is not (deramp). spacing: (azimuth, range) of the slant
    grid (m). bounds: (a0, a1, r0, r1), the slant grid's extent in meters from the SCP; default the bounding
    rectangle of the ground image. margin: pixels at each edge of the ground image that are used but not shown
    (the interpolation is poor within some twenty pixels of where the data end). valid: a mask [nx, ny] of the
    ground pixels to show. A slant pixel whose ground point is outside the image less its margin, or not valid, is 0.
    taps: of the interpolation kernel. knots: spacing (pixels) of the points where the maps are computed exactly
    (bilinear between them).

    -> a product dict as form_cphd's, on the slant plane: image [na, nr] complex64 (azimuth, range), origin, e1
    (azimuth), e2 (range), spx, spy (azimuth and range spacing), plane 'slant', scp (the scene center point, the
    ground image's), scp_pixel, baseband True, support (the spectrum's limits along azimuth and range at the scene
    center, cycles/m: planes.support), bandwidth (along azimuth at the center frequency, and along range), and the
    ground image's other entries."""
    return _to_slant(out, spacing, bounds, margin=margin, valid=valid, taps=taps, knots=knots)


def _to_slant(out, spacing, bounds=None, *, margin=0, valid=None, taps=8, knots=32, _cuda=None, _jax=None):
    """to_slant's work. _cuda, _jax: process_cphd's placement of the stages' blocks (memory.cuda_plan):
    dict(mid, out)."""
    from .patches import _rows
    if out.get('plane', 'ground') != 'ground':
        raise ValueError('to_slant takes a ground-plane image')
    _deramp(out, _cuda=_cuda is not None, _jax=_jax is not None)
    nx, ny, o, e1, e2, spx, spy = _grid(out)
    scp = _scp(out)
    fr = _frame(out)
    hz = float(o[2])
    if abs(e1[2]) > 1e-9 or abs(e2[2]) > 1e-9:
        raise ValueError('to_slant takes an image on a horizontal plane of the local frame')
    sa, sr = (float(v) for v in np.broadcast_to(np.asarray(spacing, np.float64), (2,)))
    mg = int(margin)
    if bounds is None:                                               # the ground rectangle's outline in the slant plane
        bounds = _slant_bounds(out, mg)
    (i0, j0), (na, nr) = _slant_shape((sa, sr), bounds)                # the SCP's pixel
    if na < 2 or nr < 2:
        raise ValueError(f'slant bounds {bounds} hold no image')
    ak, rk, yk = _knots(na, knots), _knots(nr, knots), _knots(ny, knots)
    # pass 1, along e1 at each ground column: the x index where the azimuth is that of slant row i
    xs, ys = (scp - o) @ e1, (scp - o) @ e2
    h = 1.0
    al = (ground_to_slant(fr, scp + h * e1)[0] - ground_to_slant(fr, scp - h * e1)[0]) / (2 * h)
    be = (ground_to_slant(fr, scp + h * e2)[0] - ground_to_slant(fr, scp - h * e2)[0]) / (2 * h)
    if abs(al) < 0.05:
        raise ValueError('the azimuth of the slant plane does not vary across the line of sight on the ground '
                         f'(d azimuth / d x = {al:.3f}): the squint is too large for this resampling')
    A, Y = np.meshgrid((ak - i0) * sa, yk * spy, indexing='ij')        # [nak, nyk]
    X = _solve(lambda x: ground_to_slant(fr, o + x[..., None] * e1 + Y[..., None] * e2)[0] - A,
               xs + (A - be * (Y - ys)) / al)
    pos0 = resample.KnotMap(yk, ak, np.ascontiguousarray(X.T) / spx, na)
    # pass 2, along e2 at each slant row: the y index of the ground point of slant pixel (i, j)
    G = slant_to_ground(fr, ((ak - i0) * sa)[:, None], ((rk - j0) * sr)[None], hz) - o       # [nak, nrk, 3]
    pos1 = resample.KnotMap(ak, rk, (G @ e2) / spy, nr)
    dev = resample._device(out['image'])
    masked = mg > 0 or valid is not None
    kw = {}
    if _cuda is not None:                                            # process_cphd's placement (memory.cuda_plan)
        from . import resample_cuda as dev
        kw = dict(place=(_cuda['mid'], _cuda['out']))
    if _jax is not None:                                             # the same, on JAX's device
        from . import resample_jax as dev
        kw = dict(place=(_jax['mid'], _jax['out']))
    if dev is not None:
        posx = resample.KnotMap(ak, rk, (G @ e1) / spx, nr)
        mask = (posx, (mg, nx - 1 - mg), (mg, ny - 1 - mg), valid) if masked else None
        src = out['image']
        if _cuda is not None or _jax is not None:                    # the ground image is given up: freed after pass 1
            src, out['image'] = [src], None
        img = dev.warp(src, pos0, pos1, (na, nr), taps=taps, mask=mask, **kw)
        del src
    else:
        img = resample.warp(out['image'], pos0, pos1, (na, nr), taps=taps)
    if masked and dev is None:
        posx = resample.KnotMap(ak, rk, (G @ e1) / spx, nr)
        v = None if valid is None else np.asarray(_xp.host(valid), bool)

        def mask(sl):
            x, y = posx(sl), pos1(sl)
            ok = (x >= mg) & (x <= nx - 1 - mg) & (y >= mg) & (y <= ny - 1 - mg)
            if v is not None:
                ok &= v[np.clip(np.rint(x), 0, nx - 1).astype(np.intp), np.clip(np.rint(y), 0, ny - 1).astype(np.intp)]
            img[sl][~ok] = 0
        _rows(mask, na, int(max(1, min(64, (1 << 17) // nr))))
    axes = _slant_axes(fr, hz)
    sup = support(fr, _used(out), out['band'], *axes)
    res = {k: v for k, v in out.items() if k not in ('image', 'valid')}
    res.update(image=img, origin=scp - i0 * sa * fr['e1'] - j0 * sr * fr['e2'], e1=fr['e1'], e2=fr['e2'], spx=sa, spy=sr,
               plane='slant', scp=scp, scp_pixel=(i0, j0), baseband=True, support=(sup['k1'], sup['k2']),
               **_stated(fr, _used(out), out['band'], *axes, out.get('window')),
               ground=dict(origin=o, e1=e1, e2=e2, spx=spx, spy=spy, shape=(nx, ny), margin=mg))
    return res


def _regrid_shape(spacing, bounds):
    """The scene center point's pixel (k0, l0) and the shape (m0, m1) of regrid's grid: the pixels of that spacing,
    one of them on the scene center point, within the bounds."""
    pa, pr = (float(v) for v in np.broadcast_to(np.asarray(spacing, np.float64), (2,)))
    a0, a1, r0, r1 = (float(v) for v in bounds)
    eps = 1e-9
    k0, l0 = int(np.floor(-a0 / pa + eps)), int(np.floor(-r0 / pr + eps))
    m0, m1 = k0 + int(np.floor(a1 / pa + eps)) + 1, l0 + int(np.floor(r1 / pr + eps)) + 1
    if m0 < 2 or m1 < 2:
        raise ValueError(f'bounds {tuple(bounds)} hold no pixel at spacing {pa} x {pr} m')
    return (k0, l0), (m0, m1)


def regrid(out, spacing, bounds=None, *, kernel=None, taps=8, pad=None):
    """A slant-plane image (to_slant's output, or one derived from it on the same grid: detected, apodized) on
    another grid of its plane: the same axes and scene center point, the spacing given.

    spacing: (azimuth, range) in m, or one number for square pixels. bounds: (a0, a1, r0, r1), the extent in m
    from the scene center point; default the image's own. The grid holds the scene center point as a pixel and only
    pixels within the bounds (rounded inward). kernel: 'cubic' (default for a real image), 'linear' or 'sinc'
    (default for a complex one, which the new spacing must then sample); taps, pad: resample.lines's. Each axis is
    one pass of the resampler, along azimuth at each range sample and then along range, with positions linear in
    the pixel index. Pixels whose source is outside the image are 0.
    -> the product dict on the new grid (plane 'slant', scp_pixel the scene center point's pixel)."""
    return _regrid(out, spacing, bounds, kernel=kernel, taps=taps, pad=pad)


def _regrid(out, spacing, bounds=None, *, kernel=None, taps=8, pad=None, _cuda=None, _jax=None):
    """regrid's work. _cuda, _jax: process_cphd's placement of the stages' blocks (memory.cuda_plan):
    dict(mid, out)."""
    if out.get('plane') != 'slant':
        raise ValueError('regrid takes a slant-plane image')
    img = out['image']
    dev = resample._device(img)
    kw_dev = {}
    if _cuda is not None:                                            # process_cphd's placement (memory.cuda_plan)
        from . import resample_cuda as dev
        kw_dev = dict(place=(_cuda['mid'], _cuda['out']))
    elif _jax is not None:
        from . import resample_jax as dev
        kw_dev = dict(place=(_jax['mid'], _jax['out']))
    if dev is None:
        img = np.asarray(img)
    na, nr = img.shape
    (i0, j0), sa, sr = out['scp_pixel'], float(out['spx']), float(out['spy'])
    pa, pr = (float(v) for v in np.broadcast_to(np.asarray(spacing, np.float64), (2,)))
    if not (pa > 0 and pr > 0):
        raise ValueError(f'spacing must be positive lengths in meters, got {spacing!r}')
    if bounds is None:
        bounds = (-i0 * sa, (na - 1 - i0) * sa, -j0 * sr, (nr - 1 - j0) * sr)
    (k0, l0), (m0, m1) = _regrid_shape((pa, pr), bounds)
    if kernel is None:
        kernel = 'cubic' if np.isrealobj(img) else 'sinc'
    # source index = (new index - new SCP pixel) x new spacing / old spacing + old SCP pixel, on each axis
    sx, sy = pa / sa, pr / sr
    pos0 = resample.KnotMap(np.array([0.0, max(nr - 1, 1)]), np.array([0.0, m0 - 1.0]),
                            np.tile(np.array([i0 - k0 * sx, i0 + (m0 - 1 - k0) * sx]), (2, 1)), m0)
    pos1 = resample.KnotMap(np.array([0.0, m0 - 1.0]), np.array([0.0, m1 - 1.0]),
                            np.tile(np.array([j0 - l0 * sy, j0 + (m1 - 1 - l0) * sy]), (2, 1)), m1)
    kw = dict(kernel=kernel, pad=pad) if kernel != 'sinc' else dict(kernel='sinc', taps=taps, pad=pad)
    res = {k: v for k, v in out.items() if k != 'image'}
    if _cuda is not None or _jax is not None:                        # the image is given up: freed after pass 1
        img, out['image'] = [img], None
    img = dev.warp(img, pos0, pos1, (m0, m1), **kw, **kw_dev) if dev is not None else \
        resample.warp(img, pos0, pos1, (m0, m1), **kw)
    scp = np.asarray(out['scp'], np.float64)
    e1, e2 = np.asarray(out['e1'], np.float64), np.asarray(out['e2'], np.float64)
    res.update(image=img, origin=scp - k0 * pa * e1 - l0 * pr * e2, spx=pa, spy=pr, scp_pixel=(k0, l0))
    return res


def to_ground(out, origin, e1, e2, spacing, shape, *, kernel=None, taps=8, pad=None, knots=32):
    """A slant-plane image (to_slant's output, or one derived from it on the same grid: detected, apodized)
    resampled to a ground-plane grid: pixel (i, j) at origin + i spacing[0] e1 + j spacing[1] e2 (local frame, e1
    and e2 horizontal and orthonormal, e1 x e2 up), shape (nx, ny).

    kernel: 'sinc' (default for a complex image, which the ground grid must then sample as sampling asks, on axes
    along the line of sight), 'cubic' (default for a real one) or 'linear'; taps, pad: resample.lines's. A detected
    image is band limited as power (twice the complex image's band, so from a slant image at half the spacing):
    the sinc kernel then places a point within a few hundredths of a pixel, the cubic one within a quarter. Ground
    pixels the slant image does not cover are 0.
    -> the product dict on the ground plane (plane 'ground')."""
    return _to_ground(out, origin, e1, e2, spacing, shape, kernel=kernel, taps=taps, pad=pad, knots=knots)


def _to_ground(out, origin, e1, e2, spacing, shape, *, kernel=None, taps=8, pad=None, knots=32, _cuda=None,
               _jax=None):
    """to_ground's work. _cuda, _jax: process_cphd's placement of the stages' blocks (memory.cuda_plan):
    dict(mid, out)."""
    if out.get('plane') != 'slant':
        raise ValueError('to_ground takes a slant-plane image')
    dev = resample._device(out['image'])
    if _cuda is not None:                                            # process_cphd's placement (memory.cuda_plan)
        from . import resample_cuda as dev
        kw_dev = dict(place=(_cuda['mid'], _cuda['out']))
    elif _jax is not None:
        from . import resample_jax as dev
        kw_dev = dict(place=(_jax['mid'], _jax['out']))
    else:
        kw_dev = {}
    img = out['image'] if dev is not None else np.asarray(out['image'])
    na, nr = img.shape
    o, e1, e2 = (np.asarray(v, np.float64) for v in (origin, e1, e2))
    spx, spy = (float(v) for v in np.broadcast_to(np.asarray(spacing, np.float64), (2,)))
    nx, ny = (int(v) for v in shape)
    scp = np.asarray(out['scp'], np.float64)
    fr = _frame(out)
    (i0, j0), sa, sr, hz = out['scp_pixel'], float(out['spx']), float(out['spy']), float(o[2])
    if kernel is None:
        kernel = 'cubic' if np.isrealobj(img) else 'sinc'
    ak, yk, xk = _knots(na, knots), _knots(ny, knots), _knots(nx, knots)
    # pass 1, along range at each slant row: the range index that shows ground column j
    ys = (scp - o) @ e2
    h = 1.0
    gr = (slant_to_ground(fr, 0.0, h, hz) - slant_to_ground(fr, 0.0, -h, hz)) / (2 * h)
    A, Y = np.meshgrid((ak - i0) * sa, yk * spy, indexing='ij')        # [nak, nyk]
    R = _solve(lambda r: (slant_to_ground(fr, A, r, hz) - o) @ e2 - Y, (Y - ys) / (gr @ e2))
    pos0 = resample.KnotMap(ak, yk, R / sr + j0, ny)
    # pass 2, along azimuth at each ground column: the azimuth index of ground pixel (i, j)
    g = o + (xk * spx)[None, :, None] * e1 + (yk * spy)[:, None, None] * e2                  # [nyk, nxk, 3]
    pos1 = resample.KnotMap(yk, xk, ground_to_slant(fr, g)[0] / sa + i0, nx)
    kw = dict(kernel=kernel, pad=pad) if kernel != 'sinc' else dict(kernel='sinc', taps=taps, pad=pad)
    res = {k: v for k, v in out.items()
           if k not in ('image', 'scp_pixel', 'ground', 'support', 'bandwidth', 'center_band', 'impulse_width')}
    if _cuda is not None or _jax is not None:                        # the slant image is given up: freed after pass 1
        img, out['image'] = [img], None
    img = dev.warp(img, pos0, pos1, (ny, nx), transposed=True, **kw, **kw_dev) if dev is not None else \
        resample.warp(img.T, pos0, pos1, (ny, nx), **kw).T
    res.update(image=img, origin=o, e1=e1, e2=e2, spx=spx, spy=spy,
               plane='ground', scp=scp)
    return res
