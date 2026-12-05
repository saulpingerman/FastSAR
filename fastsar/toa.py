"""Time-of-arrival (TOA) CPHD: the signal vectors of a file whose Global.DomainType is TOA, taken to the frequency
(FX) domain the formers work in, and back.

    S, f0, df = fastsar.toa.to_fx(x, sc0, scss, fx1, fx2)     # x [P, N]: NumPy, CuPy or JAX, S of the same kind
    x, sc0, scss = fastsar.toa.from_fx(S, fmin, df)           # what sim.write_cphd(domain='TOA') writes

io.read_cphd applies to_fx's transform to a TOA file as it reads it (in blocks of pulses on all cores, or on the
GPU for the CUDA quick look), so form_cphd, process_cphd and quicklook take a TOA file as they take an FX one.

What the standard fixes (NGA.STND.0068-1, CPHD 1.0.1; 1.1.0 words the same sections alike). Sample s of vector v of
a TOA array lies at the delay dTOA(v, s) = SC0(v) + SCSS(v) s, in seconds relative to the echo of the scene
reference point (SRP), with SCSS > 0 (table 2-2, section 4.2); the vector "will ALWAYS have a sample at dTOA = 0
which is the peak of the SRP compressed signal response" (4.2). The two domains are related by "the Discrete
Fourier Transform (DFT)" (1.2, 4.2), and the document gives no formula for it. Its kernel follows from the phase
model, which is stated for both domains (1.3, 4.5, table 11-2), in cycles:

    FX domain            Phase(fx) = SGN fx dTOA_tgt                 for fx_1(v) < fx < fx_2(v)
    TOA domain           Phase at the mainlobe's peak = SGN fx_C(v) dTOA_tgt,   the peak at dTOA = dTOA_tgt
    fx_C(v) = (fx_1(v) + fx_2(v)) / 2        (4.2; per vector, from the PVPs FX1 and FX2)

and from 4.2: "The FX domain response will be centered at fx = fx_C(v)", "The TOA domain response will be
nominally centered at dTOA = 0". A transform that carries exp(2 pi j SGN fx T) on the band into a response that
peaks at T with the phase SGN fx_C T there is, up to a real factor,

    x(tau) = sum over fx of X(fx) exp(-2 pi j SGN (fx - fx_C) tau)                                    (FX -> TOA)
    X(fx)  = (1 / N) sum over s of x(tau_s) exp(+2 pi j SGN (fx - fx_C) tau_s)                        (TOA -> FX)

so the frequency at the transform's zero bin is fx_C(v), the sign of the exponent is SGN's, and the delay origin
is the sample at dTOA = 0, wherever SC0 puts it in the vector. The N samples of a vector give N frequencies
SCSS-periodic in delay, fx_C + (m - N // 2) / (N SCSS); the ones outside fx_1 .. fx_2 are the "FX guard band", which
"may contain aliased or corrupted signal data and should be discarded" (4.2), and are dropped here. A file must
sample at 1 / SCSS >= 1.1 FX_BW (TOA_OSR, 4.2); one whose band does not fit in 1 / SCSS is refused.

What it leaves open. The transform's normalization: 7.1.1 says only that "more coherent gain has been applied in
forming the TOA domain data", and the reference levels are defined per domain (PTRef is "the power at the peak of
the compressed signal mainlobe at dTOA = 0" for TOA, 7.2.9). The pair above is the one in which a TOA sample is
the plain sum of the frequency samples: a scatterer whose compressed peak has the amplitude a in the file gives K
in-band frequency samples of amplitude a / K, and the image, which the formers build as the sum of the weighted
samples, is the sum over the pulses of the file's own range profiles at the scatterer's delay. An FX file and a
TOA file of one collection then give one image when the producer formed the TOA vectors without a factor.

The micro parameters. With aFDOP, aFRR1 and aFRR2 (4.5, 4.7) the precise phase of a vector grows as
SGN fx (1 + aFDOP) dTOA, while the peak stays at dTOA: the delay axis is conjugate to the received frequency
(1 + aFDOP) fx, a factor within 1e-5 of one. FastSAR images FX files by the simple model (the tx and rcv positions
of each pulse carry the geometry), and the TOA transform does the same: the factor is not applied to the frequency
step, which misplaces a scatterer at the swath's edge by aFDOP times its delay offset (under 0.1 m for an orbital
spotlight).

Per-vector grids. SC0, SCSS, FX1 and FX2 may differ from vector to vector (TOAFixed and FXFixed false). Each
vector then gets its own frequency grid, f0(v) + k df(v), over one common run of transform bins, and the samples
outside its own band are zeroed; io.read_cphd resamples such grids onto one, as it does an FX file's.
"""
import numpy as np

__all__ = ['grid', 'to_fx', 'from_fx']


def grid(sc0, scss, fx1, fx2, N, tol=1e-6):
    """The frequency grid of TOA vectors of N samples, from the per-vector parameters SC0 and SCSS (s) and FX1 and
    FX2 (Hz), each one number or [P] -> dict:

    K          frequency samples kept of each vector's N: the transform bins first .. first + K - 1, counted with
               bin N // 2 at fx_C; the run that holds every vector's band FX1 .. FX2
    f0, df     [P] the frequency of sample 0 and the step, f0 + k df, k = 0 .. K - 1 (df = 1 / (N SCSS))
    fxc        [P] (FX1 + FX2) / 2, the frequency of the transform's zero bin
    lo, hi     [P] the samples lo .. hi - 1 of the K lie in the vector's own band
    fixed      whether every vector has the same grid and band (to a millionth of a sample)
    valid      [P] False for a vector whose parameters are not finite (its grid is the median of the others')

    A band edge within tol of a bin counts as on it. ValueError when no vector has finite parameters, when a
    spacing is not positive or a band is empty, or when a band is wider than 1 / SCSS (TOA_OSR below 1)."""
    sc0, scss, fx1, fx2 = np.broadcast_arrays(*(np.atleast_1d(np.asarray(a, np.float64)) for a in (sc0, scss, fx1, fx2)))
    N = int(N)
    if N < 2:
        raise ValueError(f'a time-of-arrival vector of {N} samples cannot be transformed')
    ok = np.isfinite(sc0) & np.isfinite(scss) & np.isfinite(fx1) & np.isfinite(fx2)
    if not ok.any():
        raise ValueError('no vector has finite SC0, SCSS, FX1 and FX2')
    if np.any(scss[ok] <= 0):
        raise ValueError(f'time-of-arrival sample spacing SCSS must be positive (CPHD 1.0.1 table 2-2), found '
                         f'{scss[ok].min():.6g} s')
    if np.any(fx2[ok] <= fx1[ok]) or np.any(fx1[ok] <= 0):
        raise ValueError('FX1 and FX2 must be positive frequencies with FX1 < FX2 on every vector')
    h = N // 2
    with np.errstate(invalid='ignore', divide='ignore'):
        df = 1.0 / (N * scss)
        half = 0.5 * (fx2 - fx1) / df                       # half the band, in transform bins
    fxc = 0.5 * (fx1 + fx2)
    lo = np.where(ok, np.ceil(-half - tol), 0).astype(np.int64) + h
    hi = np.where(ok, np.floor(half + tol), 0).astype(np.int64) + h + 1
    if lo[ok].min() < 0 or hi[ok].max() > N:
        osr = float((1.0 / (scss[ok] * (fx2[ok] - fx1[ok]))).min())
        raise ValueError(f'the band FX1 to FX2 is wider than the vectors sample: 1 / SCSS is {osr:.3f} of FX2 - FX1 '
                         '(TOA_OSR; the standard requires at least 1.1), so the samples do not hold the band')
    first, last = int(lo[ok].min()), int(hi[ok].max())
    f0 = fxc + (first - h) * df
    if not ok.all():                                        # (a vector without parameters is read as zeros)
        f0, df, fxc = (np.where(ok, a, np.median(a[ok])) for a in (f0, df, fxc))
        lo, hi = np.where(ok, lo, first), np.where(ok, hi, first)
    K = last - first
    if K < 2:
        raise ValueError(f'the band FX1 to FX2 holds {K} of the {N} frequencies of a vector: nothing to image')
    off = np.abs((f0[ok] - np.median(f0[ok])) / np.median(df[ok])).max() + K * np.abs(df[ok] / np.median(df[ok]) - 1).max()
    fixed = bool(off < 1e-6 and np.ptp(lo[ok]) == 0 and np.ptp(hi[ok]) == 0)
    return dict(N=N, K=int(K), first=first, f0=f0, df=df, fxc=fxc, lo=lo - first, hi=hi - first, fixed=fixed, valid=ok)


def _ramp(g, sc0, rows, cols):
    """exp(-2 pi j (fx - fx_C) SC0) for the vectors `rows` (a slice) and the samples cols[0] .. cols[1] - 1 of
    grid g, complex128 [rows, cols], or [1, cols] when the vectors share it: the delay of sample 0, which a
    transform that starts at that sample leaves out."""
    k = np.arange(cols[0], cols[1], dtype=np.float64)
    a, b = (g['f0'][rows] - g['fxc'][rows]) * sc0[rows], g['df'][rows] * sc0[rows]     # cycles: a + k b
    if len(a) > 1 and np.ptp(a) == 0 and np.ptp(b) == 0:
        a, b = a[:1], b[:1]
    ph = a[:, None] + k[None, :] * b[:, None]
    ph -= np.rint(ph)
    return np.exp(-2j * np.pi * ph)


def to_fx(x, sc0, scss, fx1, fx2, *, sgn=-1, samples=None, block=64 << 20):
    """TOA vectors x [P, N] (complex; a NumPy, CuPy or JAX array) -> (S [P, K] of the same kind and precision, f0
    [P], df [P]): the frequency samples of each vector's band FX1 .. FX2 at f0 + k df (see the module docstring and
    grid), in the convention of form_image (a later echo has the phase exp(-2 pi j f delay)): a file with SGN = +1
    is conjugated first. sc0, scss, fx1, fx2: the vectors' PVPs, one number each or [P]. samples: (first, last + 1)
    of the K to return (default all; f0 is then the first one's). The transform runs in blocks of pulses of about
    `block` bytes, on all cores for a NumPy array and on the array's device otherwise; S is scaled so that x is the
    plain sum of the frequency samples (to_fx(from_fx(S, ...)) returns S)."""
    from . import _xp
    kind, xp, fft = _xp.kind(x), _xp.module(x), _xp.fft(x)
    if x.ndim != 2 or 'complex' not in str(x.dtype):
        raise ValueError(f'time-of-arrival vectors must be a complex array [pulses, samples], got {x.dtype} {tuple(x.shape)}')
    P, N = (int(v) for v in x.shape)
    g = grid(sc0, scss, fx1, fx2, N)
    for k in ('f0', 'df', 'fxc', 'lo', 'hi', 'valid'):
        g[k] = np.ascontiguousarray(np.broadcast_to(g[k], (P,)))
    sc0 = np.where(g['valid'], np.broadcast_to(np.asarray(sc0, np.float64), (P,)), 0.0)
    ka, kb = (0, g['K']) if samples is None else (int(samples[0]), int(samples[1]))
    if not 0 <= ka < kb <= g['K']:
        raise ValueError(f'samples=({ka}, {kb}): (first, last + 1) among the {g["K"]} frequency samples')
    m0, m1 = g['first'] + ka - N // 2, g['first'] + kb - N // 2        # transform bins, the zero bin at 0
    cdtype = np.complex128 if str(x.dtype) == 'complex128' else np.complex64
    rows = int(max(1, block // (2 * np.dtype(cdtype).itemsize * N)))
    banded = bool(np.any(g['lo'] > ka) or np.any(g['hi'] < kb) or not g['valid'].all())
    kw = {}
    if kind == 'numpy':
        from .quick import _workers
        kw = dict(workers=_workers())
    parts = []
    out = None if kind == 'jax' else xp.empty((P, kb - ka), cdtype)
    for r0 in range(0, P, rows):
        sl = slice(r0, min(P, r0 + rows))
        b = x[sl]
        if sgn > 0:
            b = xp.conj(b)
        F = fft.fft(b, axis=1, **kw)
        # the bins m0 .. m1 - 1 about the zero bin: the negative ones lie at the end of the transform
        cut = xp.concatenate([F[:, N + m0:N + min(m1, 0)], F[:, max(m0, 0):max(m1, 0)]], axis=1) if m0 < 0 else F[:, m0:m1]
        w = _ramp(g, sc0, sl, (ka, kb)) / N
        if banded:
            kk = np.arange(ka, kb)
            w = w * ((kk[None, :] >= g['lo'][sl, None]) & (kk[None, :] < g['hi'][sl, None]) & g['valid'][sl, None])
        cut = cut * xp.asarray(w.astype(cdtype))
        if out is None:
            parts.append(cut.astype(cdtype))
        else:
            out[sl] = cut
    if out is None:
        out = parts[0] if len(parts) == 1 else xp.concatenate(parts, axis=0)
    return out, g['f0'] + ka * g['df'], g['df'].copy()


def from_fx(S, fmin, df, *, osr=1.25, n=None, sgn=-1, band=None):
    """Frequency samples S [P, K] at fmin + k df (form_image's convention) -> (x [P, N] complex128, sc0, scss): the
    TOA vectors a CPHD file of DomainType TOA holds for them, by the transform of the module docstring with the
    zero bin at fx_C = (FX1 + FX2) / 2, FX1 and FX2 = band, default the first and the last sample's frequencies
    (sim.write_cphd's). The vector spans one period 1 / df of the frequency samples, N = n samples (default the
    least even number that makes the oversampling ratio 1 / (SCSS FX_BW) at least osr, and at least K) spaced
    SCSS = 1 / (N df), with sample N // 2 at dTOA = 0 (SC0 = -(N // 2) SCSS). Each TOA sample is the plain sum of
    the frequency samples, conjugated for sgn = +1. With an odd K, to_fx(x, sc0, scss, fmin, fmin + (K - 1) df)
    returns S on its own grid; with an even K the band's center lies between two samples and to_fx returns the
    K - 1 frequencies half a sample from them."""
    S = np.asarray(S)
    P, K = S.shape
    fx1, fx2 = (float(fmin), float(fmin) + (K - 1) * float(df)) if band is None else (float(band[0]), float(band[1]))
    if n is None:
        n = int(np.ceil(max(K, osr * (fx2 - fx1) / df) - 1e-9))
        n += n % 2
    n = int(n)
    if n < K:
        raise ValueError(f'n = {n} time-of-arrival samples cannot hold {K} frequency samples')
    scss = 1.0 / (n * float(df))
    h = n // 2
    kc = (0.5 * (fx1 + fx2) - float(fmin)) / float(df)              # the band's center, in samples (may be fractional)
    k, s = np.arange(K, dtype=np.float64), np.arange(n, dtype=np.float64)
    # x_s = sum_k S_k exp(2 pi j (k - kc)(s - h) / n) = exp(-2 pi j kc (s - h) / n) sum_k [S_k exp(-2 pi j k h / n)] exp(2 pi j k s / n)
    pad = np.zeros((P, n), np.complex128)
    pad[:, :K] = S * np.exp(-2j * np.pi * ((k * h / n) % 1.0))[None, :]
    import scipy.fft as sf
    x = sf.ifft(pad, axis=1, workers=-1) * n
    x *= np.exp(-2j * np.pi * ((kc * (s - h) / n) % 1.0))[None, :]
    if sgn > 0:
        x = np.conj(x)
    return x, -h * scss, scss
