"""Point-target quality of a complex SAR image: 3 dB resolution, peak and integrated sidelobe ratios and the peak
position, measured on a band-limited upsampling of the impulse response.

    m = fastsar.quality.point_target(img, (i, j), d_az=0.31, d_rg=1.2)

Axis 0 of the image is azimuth and axis 1 range. The band of a SAR image is generally off center (Doppler centroid,
range carrier), and in a squinted zero-Doppler image the range band moves with azimuth frequency. A patch around the
peak is therefore transformed in azimuth, each azimuth-frequency row is upsampled in range about its own band (the
circular run of bins with the least energy is taken as the gap, along one line through all rows where clutter would
move it from row to row), and the azimuth band is upsampled the same way. In a squinted image on axes along the track the
azimuth band moves with the range frequency too; where one gap for all range frequencies would cut it, both are upsampled at
once, each bin at its place in the turned band. This is exact for an image whose band, per azimuth frequency, is narrower
than the sampling rate in both directions, which a band sampled at 0.96 no longer is on axes 16 degrees or more off its own.

Resolution, PSLR and the one-dimensional ISLR are taken on cuts through the peak along the image axes; the main lobe
of a cut runs between the first minima on either side of the peak. The two-dimensional ISLR takes as main lobe the
rectangle spanned by the two cuts' main lobes, and the whole patch as the window.
"""
import functools

import numpy as np
from . import _warnings

__all__ = ['point_target', 'upsample']

LINE = 2e-3            # the fraction of the energy that a gap found by itself may cut off its band before the line of gaps serves
TURN = 1.2e-2          # what upsampling azimuth and range one after the other may cut off a turned band before its cell serves: a lone
                       # Taylor-weighted point loses up to 1.0% (at 45 degrees), an unweighted one 1.8% or more from 9 degrees on, at 0.96


def _gap_shift(e):
    """Circular shift that moves the least-energy run of bins of e to index n/2."""
    n = len(e)
    k = max(1, n // 16)
    sm = np.convolve(np.concatenate([e[-k:], e, e[:k]]), np.ones(2 * k + 1), 'valid')
    return n // 2 - int(np.argmin(sm))


def _gap_line(e):
    """The line of least energy through the rows of e [m, n] (each row's energy per bin, circular): the gap of every row's
    band where the band's center moves linearly with the row. -> [m] bin indices, not reduced modulo n. A window of n / 8
    bins finds the line among all offsets and slopes up to 4 bins per row, one of 3 bins then places it."""
    m, n = e.shape
    r = np.arange(m) - m // 2
    at = lambda sl: (np.arange(n) + np.round(np.multiply.outer(sl, r)).astype(np.int64)[..., None]) % n     # [slopes, m, n]
    best = 0, 0.0
    wide = max(1, n // 16)
    for k, slopes in ((wide, np.arange(-4 * m, 4 * m + 1, 4) / m), (wide, np.arange(-8, 9) / (2 * m)), (0, np.arange(-8, 9) / (4 * m))):
        near, k = k == 0, max(k, 1)
        w = np.concatenate([np.zeros((m, 1)), np.concatenate([e[:, -k:], e, e[:, :k]], 1).cumsum(1)], 1)
        w = w[:, 2 * k + 1:] - w[:, :-2 * k - 1]                                   # energy of the 2 k + 1 bins about each
        slopes = slopes + best[1]
        t = np.stack([w[np.arange(m)[:, None], at(sl)].sum(0) for sl in slopes])   # [slopes, offsets]
        if near:                                                                   # beside the line found, not elsewhere
            t[:, np.abs((np.arange(n) - best[0] + n // 2) % n - n // 2) > wide] = np.inf
        i, o = np.unravel_index(np.argmin(t), t.shape)
        best = int(o), float(slopes[i])
    return best[0] + np.round(best[1] * r).astype(np.int64)


def _or_level(e, line):
    """The line of gaps found, or a level one where the energy in 3 bins about it is less than 1.25 times as much: a band as wide as
    the sampling rate has no gap, and the slope found is then one of chance."""
    m, n = e.shape
    w = sum(np.roll(e, k, 1) for k in (-1, 0, 1))                                  # energy of the 3 bins about each
    level = w.sum(0)
    best = int(np.argmin(level))
    return np.full(m, best, np.int64) if level[best] < 1.25 * w[np.arange(m), line % n].sum() + 1e-12 * e.sum() else line


def _cut_off(e, own, line):
    """The fraction of the energy e [m, n] in the bins between each row's two gaps, own and line [m], the short way round."""
    n = e.shape[1]
    d = ((own - line + n // 2) % n - n // 2)[:, None]
    b = (np.arange(n) - line[:, None]) % n
    b = np.where(b > n // 2, b - n, b)
    return e[np.where(d > 0, (b >= 0) & (b < d), (b < 0) & (b >= d))].sum() / max(e.sum(), 1e-300)


def _azimuth_shift(e):
    """The one shift of the azimuth band, from its energy per bin e: the least energy of n / 8 bins, which a gap of 4% of the
    rate leaves a bin or two off, and there that of 3 bins."""
    m = len(e)
    s, line = _gap_shift(e), _gap_line(e[None])
    return m // 2 - int(line[0]) if _cut_off(e[None], np.array([m // 2 - s]), line) > LINE else s


def _row_shifts(G, s_az):
    """Per-row range shifts, unwrapped along azimuth frequency starting from the azimuth gap. A band is known only
    modulo the sampling rate; rows that pick different aliases would be modulated differently between samples.

    Each row's own gap serves where it is as good as the line of gaps through all of them, as in the response of a lone
    scatterer. In clutter a row's least energy lies anywhere in its band where the gap is narrow (4% of the sampling rate
    in an unweighted image at 0.96 of its band), and a band cut there gives a response up to five times too narrow: the
    line serves where the rows' own gaps would cut more than LINE of the patch's energy off its side of the band."""
    m, n = G.shape
    order = np.argsort((np.arange(m) + s_az - m // 2) % m)
    c = np.array([-_gap_shift(np.abs(g) ** 2) for g in G], np.float64)[order]
    e = np.abs(G[order]) ** 2
    line = _gap_line(e)
    out = np.empty(m, np.int64)
    if _cut_off(e, c.astype(np.int64) + n // 2, line) > LINE:
        out[order] = n // 2 - _or_level(e, line)
        return out
    c = np.unwrap(c * 2 * np.pi / n) * n / (2 * np.pi)
    out[order] = -np.round(c).astype(np.int64)
    return out


@functools.lru_cache(1024)
def _cell(m, n, a, b):
    """The cell of a band about zero whose range center moves by a per azimuth frequency and its azimuth center by b per range
    frequency: the alias (p, q) that puts each bin of [m, n] inside it, and the transform of the mean over its border, 1.5 bins."""
    x, y = np.meshgrid(np.fft.fftfreq(m), np.fft.fftfreq(n), indexing='ij')
    x, y = x + np.arange(-1, 2)[:, None, None, None], y + np.arange(-1, 2)[:, None, None]
    d = np.maximum(np.abs(x - b * y), np.abs(y - a * x)).reshape(9, m, n)
    p, q = np.divmod(d.argmin(0), 3)
    border = d.min(0) > 0.5 - 1.5 / min(m, n)
    return p - 1, q - 1, np.conj(np.fft.rfft2(border / border.sum()))


def _turned(e, s_az, shifts):
    """The rows and columns, unwrapped, of the bins of a patch's spectrum (energy e [m, n]) whose band is turned on the frequency axes, as
    in a squinted image on axes along the track. Both gaps are then lines, broken where they meet, and are found together: the cell
    with the least energy on its border, over its center and both slopes. None where s_az and shifts (one azimuth gap, a range gap
    per row) have not 1.25 times the energy on theirs, or cut no more than TURN of all the energy off."""
    m, n = e.shape
    E, best = np.fft.rfft2(e), (np.inf, 0.0, 0.0, 0)
    for step, reach in ((0.1, 6), (0.05, 1), (0.025, 1)):
        a0, b0 = best[1:3]
        for a, b in np.ndindex(2 * reach + 1, 2 * reach + 1):
            a, b = round(a0 + (a - reach) * step, 3), round(b0 + (b - reach) * step, 3)
            t = np.fft.irfft2(E * _cell(m, n, a, b)[2], (m, n))
            best = min(best, (t.min(), a, b, int(t.argmin())))
    own = np.zeros((m, n), bool)
    own[(m // 2 - s_az + np.arange(-1, 2)) % m] = True
    own[np.arange(m)[:, None], (n // 2 - shifts[:, None] + np.arange(-1, 2)) % n] = True
    t, a, b, k = best
    if not 1.25 * t < e[own].mean():
        return None
    i, j = np.meshgrid(np.arange(m), np.arange(n), indexing='ij')
    ki, kj = divmod(k, n)
    p, q, _ = (np.roll(v, (ki, kj), (0, 1)) for v in _cell(m, n, a, b))
    wrap = lambda v, n: (v + n // 2) % n - n // 2
    row, col = ki + wrap(i - ki, m) + m * p, kj + wrap(j - kj, n) + n * q
    dr, dc = row - wrap(i + s_az, m) + s_az, col - wrap(j + shifts[:, None], n) + shifts[:, None]
    moved = (dr != np.median(dr)) | (dc != np.median(dc))                          # (all of them by one alias is no change)
    return (row, col) if e[moved].sum() > TURN * e.sum() else None


def _up_axis1(G, up, shifts):
    """Rows of G are spectra (along axis 1); upsample each about its band and return fine time samples."""
    m, n = G.shape
    k = np.arange(n * up)
    out = np.empty((m, n * up), np.complex128)
    for i in range(m):
        g = np.roll(G[i], shifts[i])
        g = np.concatenate([g[:n // 2], np.zeros(n * (up - 1)), g[n // 2:]])
        out[i] = np.fft.ifft(g) * up * np.exp(-2j * np.pi * shifts[i] * k / (n * up))
    return out


def upsample(patch, up=16):
    """Band-limited upsampling of a complex patch [m, n] (even sizes) by `up` in both directions."""
    A = np.fft.fft(np.asarray(patch, np.complex128), axis=0)
    G = np.fft.fft(A, axis=1)
    s = _azimuth_shift(np.sum(np.abs(G) ** 2, 1))
    r = _row_shifts(G, s)
    bins = _turned(np.abs(G) ** 2, s, r)
    if bins is not None:
        F = np.zeros((G.shape[0] * up, G.shape[1] * up), np.complex128)
        F[bins] = G
        return np.fft.ifft2(F) * up ** 2
    A = _up_axis1(G, up, r)                                                # [azimuth frequency, fine range]
    return _up_axis1(A.T, up, [s] * A.shape[1]).T


def _cut(P, c, d):
    """3 dB width, PSLR (dB), ISLR (dB) and main-lobe bounds of a power cut P with its peak at index c. All three are NaN where P
    does not fall by 3 dB on both sides of the peak, and the two ratios where the main lobe runs off an end of P."""
    lo = c
    while lo > 0 and P[lo - 1] < P[lo]:
        lo -= 1
    hi = c
    while hi < len(P) - 1 and P[hi + 1] < P[hi]:
        hi += 1
    if not (P[c:] < 0.5 * P[c]).any() or not (P[:c + 1] < 0.5 * P[c]).any():
        return np.nan, np.nan, np.nan, lo, hi
    a = c + np.argmax(P[c:] < 0.5 * P[c])
    b = c - np.argmax(P[c::-1] < 0.5 * P[c])
    yr = a - 1 + (P[a - 1] - 0.5 * P[c]) / (P[a - 1] - P[a])
    yl = b + 1 - (P[b + 1] - 0.5 * P[c]) / (P[b + 1] - P[b])
    if lo == 0 or hi == len(P) - 1:
        return (yr - yl) * d, np.nan, np.nan, lo, hi
    side = np.concatenate([P[:lo], P[hi + 1:]])
    return ((yr - yl) * d, 10 * np.log10(side.max() / P[c]), 10 * np.log10(side.sum() / P[lo:hi + 1].sum()), lo, hi)


def point_target(img, ij, d_az=1.0, d_rg=1.0, *, half=32, up=16):
    """Metrics of the point target whose peak is near pixel ij = (i, j). d_az, d_rg: pixel spacings (m).
    -> dict(i, j: fractional peak position in pixels; res_az, res_rg (m); pslr_az, pslr_rg, islr_az, islr_rg,
    islr_2d (dB); peak: amplitude at the peak). A width is NaN where the response does not fall by 3 dB inside the patch of
    2 half pixels, as beside a brighter one at its edge, and so are the ratios that need the main lobe's ends. The upsampled
    phase is not returned: the band of a sampled image is known only up to a multiple of the sampling rate, which leaves the
    phase between samples open."""
    i, j = (int(v) for v in ij)
    patch = img[i - half:i + half, j - half:j + half]
    if patch.shape != (2 * half, 2 * half):
        raise ValueError('target too close to the image edge for this patch size')
    U = upsample(patch, up)
    P = np.abs(U) ** 2
    a, b = np.unravel_index(np.argmax(P), P.shape)

    def vertex(y0, y1, y2):
        den = y0 - 2 * y1 + y2
        return 0.5 * (y0 - y2) / den if den != 0 else 0.0
    da = vertex(*P[a - 1:a + 2, b]) if 0 < a < P.shape[0] - 1 else 0.0
    db = vertex(*P[a, b - 1:b + 2]) if 0 < b < P.shape[1] - 1 else 0.0
    res_az, pslr_az, islr_az, alo, ahi = _cut(P[:, b], a, d_az / up)
    res_rg, pslr_rg, islr_rg, rlo, rhi = _cut(P[a, :], b, d_rg / up)
    main = P[alo:ahi + 1, rlo:rhi + 1].sum() if np.isfinite(islr_az + islr_rg) else np.nan
    return dict(i=i - half + (a + da) / up, j=j - half + (b + db) / up, res_az=res_az, res_rg=res_rg,
                pslr_az=pslr_az, pslr_rg=pslr_rg, islr_az=islr_az, islr_rg=islr_rg,
                islr_2d=10 * np.log10((P.sum() - main) / main), peak=float(np.abs(U[a, b])))
