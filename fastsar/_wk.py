"""The engine of stripmap.omegak, stripmap.rda and stripmap.focus_orbit on every backend.

One azimuth FFT of the input, the range processing of each block of columns (a range block of focus_orbit, or the
whole swath) one block of Doppler rows at a time, written into the range-Doppler image, and one inverse azimuth FFT.
The range processing is per Doppler row: omega-k's range FFT, matched filter and bulk compression (H), Stolt
interpolation with the windows, Jacobian and stationary-phase amplitude (W), inverse range FFT and azimuth
compression (post); RDA's range FFT, filter (windows, amplitude, secondary range compression), upsampling by two,
inverse range FFT, RCMC interpolation and azimuth compression.

Backends: 'cpu' (scipy.fft on the process's cores and the C++ kernels of stripmap_cpu.cpp), 'cuda' (cuFFT through
CuPy and the same element math compiled for the GPU), 'jax' and 'tpu' (one jitted program per block shape; on a TPU
it reads the samples of its interpolations through shifted windows and static slices, _jax_reads).

Precision (stripmap_cpu.cpp's header): the phases that depend on one axis only come from the host in float64,
modulo one cycle; the kernels evaluate the two-axis remainders, written without cancellation, in double; the JAX
program evaluates them in float32 with exact phase ramps on GPUs and TPUs (whose float64 is slow or absent) and in
float64 on a CPU and for a float64 image (pdt= overrides, which the tests use to compare both on one device). Interpolation positions are an integer index and an
offset of a few samples. Transforms and the image are complex64 for dtype 'float32' and complex128 for 'float64'.
"""
import ctypes
import functools
import os
import threading
from dataclasses import dataclass, field

import numpy as np

from . import _warnings

C = 299792458.0
TAB = 8192                 # intervals of a window's table over [-1, 1]
KTAB = 2048                # intervals per sample of the Kaiser table over [-h, h]


# ------------------------------------------------------------------------------------------------ the plan

@dataclass
class Block:
    """One block of columns: the effective straight track it is focused with (speed v, zero-Doppler reference range
    r_ref, squint sq and antenna length La, as stripmap.StripParams has them), its input columns jin0 .. jin0 + nin
    of the data (zero outside it), its output columns c0 .. c0 + nc of the image, the range by which its focused
    columns are moved (roff: output column c holds the block's range r_c + roff, and its azimuth compression uses
    r_c + roff + rsig (r_c + roff - rb)) and its azimuth shift (dt, s: the image row i holds the block's time
    t_i + dt + sig (r - rb) at the column of range r)."""
    v: float
    r_ref: float
    sq: float
    La: float
    jin0: int
    nin: int
    c0: int
    nc: int
    roff: float = 0.0
    dt: float = 0.0
    sig: float = 0.0
    rb: float = 0.0
    rsig: float = 0.0
    tl: int = 0
    tr: int = 0
    info: dict = field(default_factory=dict)

    def taper(self):
        """The weights [nin] of the block's input columns: raised-cosine tapers over its first tl and last tr columns
        (an abrupt edge of the input would ring through the frequency-domain delays of the range processing, about
        -53 dB on the columns 32 beyond it), else None."""
        if not (self.tl or self.tr):
            return None
        w = np.ones(self.nin)
        for n, sl in ((self.tl, slice(0, self.tl)), (self.tr, slice(self.nin - self.tr, self.nin))):
            if n:
                t = (np.arange(n) + 0.5) / n
                w[sl] = 0.5 * (1 - np.cos(np.pi * (t if sl.start == 0 else t[::-1])))
        return w


def _window_table(spec):
    from .stripmap import window
    t = np.linspace(-1.0, 1.0, TAB + 1)
    return np.ascontiguousarray(window(spec)(t), np.float64)


def _window_key(spec):
    """A hashable description of stripmap.window(spec) that the JAX program evaluates in closed form: ('rect',),
    ('hann',), ('kaiser', beta), ('taylor', (m...), (F_m...), w(0)), or ('table',) for a callable, which the program
    reads from _window_table (a gather the program keeps out of the fused products: XLA's fusion of it with them
    cost the CPU's float32 image 20 dB of accuracy)."""
    from .stripmap import _taylor_coefficients
    if spec is None or (isinstance(spec, str) and spec == 'none'):
        return ('rect',)
    if callable(spec):
        return ('table',)
    name, *arg = (spec,) if isinstance(spec, str) else tuple(spec)
    if name == 'hann':
        return ('hann',)
    if name == 'kaiser':
        return ('kaiser', float(arg[0] if arg else 2.5))
    if name == 'taylor':
        ma, F = _taylor_coefficients(*arg)
        return ('taylor', tuple(int(m) for m in ma), tuple(float(f) for f in F), float(1 + 2 * F.sum()))
    raise ValueError(f'unknown window {spec!r}')


@functools.lru_cache(maxsize=8)
def _kaiser_table(h, beta):
    d = np.linspace(-h, h, 2 * h * KTAB + 1)
    return np.i0(beta * np.sqrt(np.clip(1 - (d / h) ** 2, 0, 1))) / np.i0(beta)


def _cis(ph):
    """exp(j ph) of float64 phases, reduced modulo one cycle first."""
    ph = np.mod(np.asarray(ph, np.float64), 2 * np.pi)
    return np.cos(ph) + 1j * np.sin(ph)


def _ntp(p):
    return int(np.floor(p.Tp / 2 * p.fs)) * 2 + 1


def _fast(n):
    from scipy.fft import next_fast_len
    return next_fast_len(int(n))


def _doppler(p, v, sq, na):
    fdc = 2 * v * np.sin(sq) / (C / p.fc)
    f = np.fft.fftfreq(na, 1 / p.prf)
    return fdc + np.mod(f - fdc + p.prf / 2, p.prf) - p.prf / 2


def fft_size(p, nin, algorithm, compressed):
    """The range transform's length: omega-k's twice-oversampled spectrum, RDA's linear-convolution length."""
    m = nin + _ntp(p)
    return _fast(2 * m) if algorithm == 'omegak' else _fast(m)


def _split_cycles(s, jmax):
    """A phase ramp of s cycles per index (float64 [rows]) for integer indices |j| <= jmax, as three parts that
    float32 multiplies by j exactly enough: hi and mid are fixed-point numbers with b bits (hi * j and mid * j are
    exact in float32 for |j| < 2^(24 - b)), lo the rest (|lo j| <= 1/2 cycle). The JAX program reduces hi j and mid j
    modulo one cycle, exactly, and adds lo j. -> [3, rows] float64."""
    b = 24 - int(np.ceil(np.log2(jmax + 1)))
    if b < 8:
        raise ValueError(f'a phase ramp over {jmax} indices is beyond the float32 ramp (at most 65535)')
    s = np.mod(np.asarray(s, np.float64) + 0.5, 1.0) - 0.5
    hi = np.round(s * 2.0 ** b) / 2.0 ** b
    mid = np.round((s - hi) * 2.0 ** (2 * b)) / 2.0 ** (2 * b)
    return np.stack([hi, mid, s - hi - mid])


def _band(p, a, D, ka, sin_s, n, algorithm):
    """The first and last signed range-frequency index (kp, the output bin of omega-k's Stolt map, the input bin of
    RDA's filter) of each Doppler row at which the windows are not zero: |La (s - sin_s) / (lambda umax)| <= 1 with
    s = a / (fc + x), and for omega-k also |fin| <= B / 2 (x = fin for omega-k, f for RDA). Solved on the host in
    float64, so that the JAX program decides the band edges as the float64 evaluation does whatever its own
    precision. Rows with no bin get klo > khi. -> (klo, khi) int64 [na]."""
    fc = p.fc
    lo = np.full(a.shape, -np.inf)                       # bounds on y = fc + x
    hi = np.full(a.shape, np.inf)
    empty = np.zeros(a.shape, bool)
    if ka > 0:
        s_lo, s_hi = sin_s - 1 / ka, sin_s + 1 / ka
        with np.errstate(divide='ignore', invalid='ignore'):
            for s_b, upper in ((s_lo, False), (s_hi, True)):
                # s >= s_lo  <=>  a >= s_lo y;  s <= s_hi  <=>  a <= s_hi y   (y > 0)
                if s_b == 0:
                    empty |= (a < 0) if not upper else (a > 0)
                    continue
                y = a / s_b
                if (s_b > 0) != upper:                    # y <= a / s_b
                    hi = np.minimum(hi, y)
                else:                                     # y >= a / s_b
                    lo = np.maximum(lo, y)
    if algorithm == 'omegak':
        lo = np.maximum(lo, fc - p.B / 2)
        hi = np.minimum(hi, fc + p.B / 2)
        a2 = a * a
        flo = np.sqrt(np.maximum(lo * lo - a2, 0)) - fc * D      # f' at the bound (monotone in fin)
        fhi = np.sqrt(np.maximum(hi * hi - a2, 0)) - fc * D
    else:
        flo, fhi = lo - fc, hi - fc
    half = n // 2
    klo = np.ceil(np.clip(flo * n / p.fs, -half - 1, half + 1)).astype(np.int64)
    khi = np.floor(np.clip(fhi * n / p.fs, -half - 1, half + 1)).astype(np.int64)
    klo[empty | (lo > hi)] = 1
    khi[empty | (lo > hi)] = 0
    return klo, khi


def vectors(p, b, algorithm, na, n, *, compressed, rwin, src, umax=1.0, band=False):
    """The one-axis factors (host, float64 and complex128) of block b: a dict of arrays and scalars; with band, also
    the band edges of each Doppler row (_band) for the JAX program."""
    from .stripmap import matched_filter, window
    lam = C / p.fc
    fe = _doppler(p, b.v, b.sq, na)
    a = C * fe / (2 * b.v)
    D = np.sqrt(1 - (a / p.fc) ** 2)
    omD = (a / p.fc) ** 2 / (1 + D)                          # 1 - D without cancellation
    fr = np.fft.fftfreq(n, 1 / p.fs)
    t0b = p.t0 + b.jin0 / p.fs
    rsb = C * t0b / 2
    dR = C / (2 * p.fs)
    rp = C * p.t0 / 2 + (b.c0 + np.arange(b.nc)) * dR + b.roff     # the block's range of each output column
    if b.rsig:
        rp = rp + b.rsig * (rp - b.rb)
    kap = 4 * np.pi * p.fc * omD / C
    out = dict(av=a, Dv=D, fr=fr, kap=kap, ka=b.La / lam, sin_s=float(np.sin(b.sq)), fe=fe)
    dr = np.concatenate([rp - b.r_ref, b.sig * (rp - b.rb)])
    out['dr'] = dr
    out['az'] = 2 * np.pi * fe if b.sig != 0 else np.zeros(na)
    tq = b.r_ref * np.tan(b.sq) / b.v
    if algorithm == 'omegak':
        eb = _cis(4 * np.pi * b.r_ref * fr / C - 2 * np.pi * fr * t0b)
        if not compressed:
            eb = eb * matched_filter(p, n)
        out.update(ea=_cis(4 * np.pi * b.r_ref * p.fc * D / C + 2 * np.pi * fe * tq), eb=eb, kR=4 * np.pi * b.r_ref / C,
                   wb=_cis(4 * np.pi * fr * (rsb - b.r_ref + b.roff) / C + np.pi / 4),
                   rtab=_window_table(rwin if not compressed else None), kr=1 / (p.B / 2),
                   pr=_cis(4 * np.pi * p.fc * (rp - b.r_ref) / C) * np.sqrt(rp),
                   ez=_cis(2 * np.pi * fe * b.dt))
    else:
        eb = window(rwin if not compressed else None)(fr / (p.B / 2)).astype(np.complex128)
        if not compressed:
            eb = eb * matched_filter(p, n)
        ks = (np.pi * b.r_ref * C * fe * fe / (2 * b.v ** 2 * p.fc ** 3 * D ** 3)) if src else np.zeros(na)
        mu = omD / D
        G0 = 4 * p.fs * b.r_ref / C
        mg = mu * G0
        ip = np.floor(mg)
        out.update(ea=_cis(2 * np.pi * fe * tq + np.pi / 4), eb=eb, ks=ks, mu=mu,
                   ip=ip.astype(np.int64), fpv=(mg - ip) + 2 * b.roff / dR,
                   q=4 * p.fs * (rp - b.r_ref) / C,
                   pin=(2 * (b.c0 + np.arange(b.nc) - b.jin0)).astype(np.int64),
                   pr=_cis(4 * np.pi * p.fc * rp / C) * np.sqrt(rp),
                   ez=_cis(2 * np.pi * fe * b.dt - kap * b.r_ref))
    klo, khi = _band(p, a, D, out['ka'] / umax, out['sin_s'], n, algorithm)
    out['live'] = (klo <= khi).astype(np.uint8)          # rows with a bin inside the processed band
    if band:
        # the JAX program's further splits: band edges, and the products of a row's and a column's quantity as exact
        # ramps of cycles over integer indices (omega-k's mu f term of the bulk phase over the range-frequency bins,
        # the azimuth compression's kap (r - r_ref) over the output columns)
        out['klo'], out['khi'] = klo, khi
        mu = omD / D
        out['mu'] = mu
        step = float(rp[1] - rp[0]) if b.nc > 1 else dR                # rp is linear in the column
        out['s2'] = _split_cycles(-kap * step / (2 * np.pi), max(b.nc, 1))
        out['ezj'] = out['ez'] * _cis(-kap * (rp[0] - b.r_ref))
        if algorithm == 'omegak':
            out['s1'] = _split_cycles(out['kR'] * mu * (p.fs / n) / (2 * np.pi), n // 2 + 1)
    return out


# ------------------------------------------------------------------------------------------------ cpu

_LIB = []
_LIB_LOCK = threading.Lock()


def _src_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stripmap_cpu.cpp')


def _lib():
    """The C++ kernels (stripmap_cpu.cpp), compiled on first use as the other CPU kernels."""
    if not _LIB:
        with _LIB_LOCK:
            if not _LIB:
                from ._build import shared_object, default_flags
                with open(_src_path()) as fh:
                    src = fh.read()
                L = ctypes.CDLL(shared_object('stripmap_cpu', src, default_flags() + ['-std=c++17']))
                p, lg, d, i = ctypes.c_void_p, ctypes.c_long, ctypes.c_double, ctypes.c_int
                for s in ('c64', 'c128'):
                    getattr(L, f'omk_h_{s}').argtypes = [p, lg, lg, lg, p, p, p, d, d, p, p, p]
                    getattr(L, f'omk_stolt_{s}').argtypes = [p, p, lg, lg, lg, d, d, p, p, d, d, d, d, d, p, p, i, p, i, i, p]
                    getattr(L, f'omk_post_{s}').argtypes = [p, lg, lg, lg, lg, p, lg, lg, lg, p, p, p, p, p, p]
                    getattr(L, f'rda_h_{s}').argtypes = [p, lg, lg, lg, p, d, p, d, d, d, d, p, i, p, p, p]
                    getattr(L, f'rda_pad_{s}').argtypes = [p, p, lg, lg]
                    getattr(L, f'rda_rcmc_{s}').argtypes = [p, lg, lg, lg, p, lg, lg, lg, p, p, p, p, p, p, i, i, p, p,
                                                            p, p, p, p]
                    for nm in ('omk_h', 'omk_stolt', 'omk_post', 'rda_h', 'rda_pad', 'rda_rcmc'):
                        getattr(L, f'{nm}_{s}').restype = None
                _LIB.append(L)
    return _LIB[0]


def _ptr(a):
    return ctypes.c_void_p(a.ctypes.data)


def _c(a, dt):
    return np.ascontiguousarray(a, dt)


def _cpu_rows(n, cdt, algorithm):
    """Doppler rows per block of the cpu backend: about 256 MB of working arrays."""
    per = n * np.dtype(cdt).itemsize * (4 if algorithm == 'rda' else 2)
    return max(1, int((256 << 20) // per))


def _cpu_run(Xa, Ya, p, blocks, algorithm, *, compressed, rwin, awin, umax, src, cdt, taps):
    import scipy.fft as sf
    from .exact import _threads
    L = _lib()
    s = 'c128' if cdt == np.complex128 else 'c64'
    na, nr = Xa.shape
    nt = _threads()
    h = taps // 2
    ktab = _kaiser_table(h, 2.2 * h)
    atab = _window_table(awin)
    for b in blocks:
        n = fft_size(p, b.nin, algorithm, compressed)
        v = vectors(p, b, algorithm, na, n, compressed=compressed, rwin=rwin, src=src, umax=umax)
        f64 = {k: _c(v[k], np.float64) for k in ('av', 'Dv', 'fr', 'kap', 'dr', 'az')}
        live = _c(v['live'], np.uint8)
        cx = {k: _c(v[k], cdt) for k in ('ea', 'eb', 'pr', 'ez') + (('wb',) if algorithm == 'omegak' else ())}
        ka = v['ka'] / umax
        lo, hi = max(b.jin0, 0), min(b.jin0 + b.nin, nr)
        rows = min(na, _cpu_rows(n, cdt, algorithm))
        tap = b.taper()
        tap = None if tap is None else tap.astype(np.float64 if cdt == np.complex128 else np.float32)
        for r0 in range(0, na, rows):
            r1 = min(na, r0 + rows)
            m = r1 - r0
            x = np.zeros((m, b.nin), cdt)
            if hi > lo:
                x[:, lo - b.jin0:hi - b.jin0] = Xa[r0:r1, lo:hi]
            if tap is not None:
                x *= tap
            X = np.ascontiguousarray(sf.fft(x, n, axis=1, workers=nt, overwrite_x=True), cdt)
            del x
            if algorithm == 'omegak':
                getattr(L, f'omk_h_{s}')(_ptr(X), m, n, r0, _ptr(f64['fr']), _ptr(f64['av']), _ptr(f64['Dv']), p.fc,
                                         v['kR'], _ptr(cx['ea']), _ptr(cx['eb']), _ptr(live))
                Y = np.empty_like(X)
                getattr(L, f'omk_stolt_{s}')(_ptr(X), _ptr(Y), m, n, r0, p.fs, p.fc, _ptr(f64['av']), _ptr(f64['Dv']),
                                             p.prf, b.v, v['sin_s'], ka, v['kr'], _ptr(atab), _ptr(v['rtab']), TAB,
                                             _ptr(ktab), 2 * h * KTAB, h, _ptr(cx['wb']))
                del X
                Y = np.ascontiguousarray(sf.ifft(Y, axis=1, workers=nt, overwrite_x=True), cdt)
                getattr(L, f'omk_post_{s}')(_ptr(Y), m, n, r0, b.c0 - b.jin0, _ptr(Ya), Ya.shape[1], b.c0, b.nc,
                                            _ptr(f64['kap']), _ptr(f64['dr']), _ptr(cx['pr']), _ptr(cx['ez']),
                                            _ptr(f64['az']), _ptr(live))
            else:
                ks = _c(v['ks'], np.float64)
                getattr(L, f'rda_h_{s}')(_ptr(X), m, n, r0, _ptr(f64['fr']), p.fc, _ptr(f64['av']), p.prf, b.v,
                                         v['sin_s'], ka, _ptr(atab), TAB, _ptr(ks), _ptr(cx['ea']), _ptr(cx['eb']))
                Z = np.empty((m, 2 * n), cdt)
                getattr(L, f'rda_pad_{s}')(_ptr(X), _ptr(Z), m, n)
                del X
                Z = np.ascontiguousarray(sf.ifft(Z, axis=1, workers=nt, overwrite_x=True), cdt)
                g = {k: _c(v[k], np.float64) for k in ('fpv', 'mu', 'q')}
                ii = {k: _c(v[k], np.int64) for k in ('pin', 'ip')}
                getattr(L, f'rda_rcmc_{s}')(_ptr(Z), m, 2 * n, r0, _ptr(Ya), Ya.shape[1], b.c0, b.nc, _ptr(ii['pin']),
                                            _ptr(ii['ip']), _ptr(g['fpv']), _ptr(g['mu']), _ptr(g['q']), _ptr(ktab),
                                            2 * h * KTAB, h, _ptr(f64['kap']), _ptr(f64['dr']), _ptr(cx['pr']),
                                            _ptr(cx['ez']), _ptr(f64['az']), _ptr(live))


def _cpu(data, p, blocks, algorithm, nout, **kw):
    import scipy.fft as sf
    from .exact import _threads
    cdt = kw['cdt']
    x = np.asarray(data)
    own = x.dtype != cdt                                # a converted copy may be overwritten, the caller's array not
    Xa = sf.fft(x.astype(cdt) if own else x, axis=0, workers=_threads(), overwrite_x=own)
    del x
    Ya = np.zeros((Xa.shape[0], nout), cdt)
    _cpu_run(Xa, Ya, p, blocks, algorithm, **kw)
    del Xa
    return sf.ifft(Ya, axis=0, workers=_threads(), overwrite_x=True)


# ------------------------------------------------------------------------------------------------ cuda

_CUDA_DRIVERS = r'''
#define IDX const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (idx >= rows * n) return; \
  const long long i = idx / n, k = idx - i * n, g = row0 + i;

template <typename T>
__device__ void omk_h_t(T* X, long long rows, long long n, long long row0, const double* fr, const double* av,
                        const double* Dv, double fc, double kR, const T* ea, const T* eb, const unsigned char* live)
{
  IDX
  if (!live[g]) return;
  wk_omk_h(X + 2 * i * n, k, fr[k], av[g], Dv[g], fc, kR, (double)ea[2 * g], (double)ea[2 * g + 1], eb);
}

template <typename T>
__device__ void omk_stolt_t(const T* X, T* Y, long long rows, long long n, long long row0, double fs, double fc,
                            const double* av, const double* Dv, double prf, double v, double sin_s, double ka,
                            double kr, const double* atab, const double* rtab, int M, const double* ktab, int kM,
                            int h, const T* wb)
{
  IDX
  wk_omk_stolt(X + 2 * i * n, Y + 2 * i * n, n, k, fs, fc, av[g], Dv[g], prf, v, sin_s, ka, kr, atab, rtab, M, ktab,
               kM, h, wb);
}

template <typename T>
__device__ void omk_post_t(const T* Yt, long long rows, long long n, long long row0, long long j0, T* out,
                           long long ldo, long long c0, const double* kap, const double* dr, const T* pr, const T* ez,
                           const double* az, long long nc, const unsigned char* live)
{
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * nc) return;
  const long long i = idx / nc, c = idx - i * nc, g = row0 + i;
  const T* y = Yt + 2 * (i * n + j0 + c);
  double orr = 0.0, oi = 0.0;
  if (live[g])
  wk_post((double)y[0], (double)y[1], (double)pr[2 * c], (double)pr[2 * c + 1], (double)ez[2 * g],
          (double)ez[2 * g + 1], az[g] * dr[nc + c] - kap[g] * dr[c], orr, oi);
  T* o = out + 2 * (g * ldo + c0 + c);
  o[0] = (T)orr;
  o[1] = (T)oi;
}

template <typename T>
__device__ void rda_h_t(T* X, long long rows, long long n, long long row0, const double* fr, double fc,
                        const double* av, double prf, double v, double sin_s, double ka, const double* atab, int M,
                        const double* ks, const T* ea, const T* eb)
{
  IDX
  wk_rda_h(X + 2 * i * n, k, fr[k], fc, av[g], prf, v, sin_s, ka, atab, M, ks[g], (double)ea[2 * g],
           (double)ea[2 * g + 1], eb);
}

template <typename T>
__device__ void rda_rcmc_t(const T* Yt, long long rows, long long n2, long long row0, T* out, long long ldo,
                           long long c0, long long nc, const long long* pin, const long long* ip, const double* fpv,
                           const double* mu, const double* q, const double* ktab, int kM, int h, const double* kap,
                           const double* dr, const T* pr, const T* ez, const double* az, const unsigned char* live)
{
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * nc) return;
  const long long i = idx / nc, c = idx - i * nc, g = row0 + i;
  if (!live[g]) {
    T* o = out + 2 * (g * ldo + c0 + c);
    o[0] = 0;
    o[1] = 0;
    return;
  }
  const double del = fpv[g] + mu[g] * q[c];
  const double fl = floor(del);
  double yr, yi;
  wk_interp(Yt + 2 * i * n2, n2, pin[c] + ip[g] + (long long)fl, del - fl, h, ktab, kM, yr, yi);
  double orr, oi;
  wk_post(yr, yi, (double)pr[2 * c], (double)pr[2 * c + 1], (double)ez[2 * g], (double)ez[2 * g + 1],
          az[g] * dr[nc + c] - kap[g] * dr[c], orr, oi);
  T* o = out + 2 * (g * ldo + c0 + c);
  o[0] = (T)orr;
  o[1] = (T)oi;
}

#define WK_CUDA_EXPORT(T, S) \
extern "C" __global__ void omk_h_##S(T* X, long long rows, long long n, long long row0, const double* fr, \
  const double* av, const double* Dv, double fc, double kR, const T* ea, const T* eb, const unsigned char* live) \
{ omk_h_t(X, rows, n, row0, fr, av, Dv, fc, kR, ea, eb, live); } \
extern "C" __global__ void omk_stolt_##S(const T* X, T* Y, long long rows, long long n, long long row0, double fs, \
  double fc, const double* av, const double* Dv, double prf, double v, double sin_s, double ka, double kr, \
  const double* atab, const double* rtab, int M, const double* ktab, int kM, int h, const T* wb) \
{ omk_stolt_t(X, Y, rows, n, row0, fs, fc, av, Dv, prf, v, sin_s, ka, kr, atab, rtab, M, ktab, kM, h, wb); } \
extern "C" __global__ void omk_post_##S(const T* Y, long long rows, long long n, long long row0, long long j0, T* out, \
  long long ldo, long long c0, const double* kap, const double* dr, const T* pr, const T* ez, const double* az, \
  long long nc, const unsigned char* live) \
{ omk_post_t(Y, rows, n, row0, j0, out, ldo, c0, kap, dr, pr, ez, az, nc, live); } \
extern "C" __global__ void rda_h_##S(T* X, long long rows, long long n, long long row0, const double* fr, double fc, \
  const double* av, double prf, double v, double sin_s, double ka, const double* atab, int M, const double* ks, \
  const T* ea, const T* eb) \
{ rda_h_t(X, rows, n, row0, fr, fc, av, prf, v, sin_s, ka, atab, M, ks, ea, eb); } \
extern "C" __global__ void rda_rcmc_##S(const T* Y, long long rows, long long n2, long long row0, T* out, \
  long long ldo, long long c0, long long nc, const long long* pin, const long long* ip, const double* fpv, \
  const double* mu, const double* q, const double* ktab, int kM, int h, const double* kap, const double* dr, \
  const T* pr, const T* ez, const double* az, const unsigned char* live) \
{ rda_rcmc_t(Y, rows, n2, row0, out, ldo, c0, nc, pin, ip, fpv, mu, q, ktab, kM, h, kap, dr, pr, ez, az, live); }

WK_CUDA_EXPORT(float, c64)
WK_CUDA_EXPORT(double, c128)
'''

_CUDA_MOD = []


def _cuda_module():
    if not _CUDA_MOD:
        with _LIB_LOCK:
            if not _CUDA_MOD:
                import cupy as cp
                with open(_src_path()) as fh:
                    text = fh.read()
                shared = text.split('// SHARED-BEGIN', 1)[1].split('// SHARED-END', 1)[0]
                _CUDA_MOD.append(cp.RawModule(code=shared + _CUDA_DRIVERS, options=('--std=c++14',)))
    return _CUDA_MOD[0]


def _cuda(data, p, blocks, algorithm, nout, *, compressed, rwin, awin, umax, src, cdt, taps):
    import cupy as cp
    import cupyx.scipy.fft as cf
    from . import _xp
    mod = _cuda_module()
    s = 'c128' if cdt == np.complex128 else 'c64'
    rdt = np.float64 if cdt == np.complex128 else np.float32
    na, nr = data.shape
    Xa = cp.asarray(np.asarray(data).astype(cdt, copy=False))
    Xa = cf.fft(Xa, axis=0, overwrite_x=True)
    Ya = cp.zeros((na, nout), cdt)
    h = taps // 2
    ktab = cp.asarray(_kaiser_table(h, 2.2 * h))
    atab = cp.asarray(_window_table(awin))
    TB = 256
    i64, f64, i32 = np.int64, np.float64, np.int32
    for b in blocks:
        n = fft_size(p, b.nin, algorithm, compressed)
        v = vectors(p, b, algorithm, na, n, compressed=compressed, rwin=rwin, src=src, umax=umax)
        live = cp.asarray(np.ascontiguousarray(v['live'], np.uint8))
        d = {k: cp.asarray(np.ascontiguousarray(v[k], np.float64)) for k in ('av', 'Dv', 'fr', 'kap', 'dr', 'az')}
        cx = {k: cp.asarray(np.ascontiguousarray(v[k], cdt).view(rdt))
              for k in ('ea', 'eb', 'pr', 'ez') + (('wb',) if algorithm == 'omegak' else ())}
        ka = v['ka'] / umax
        lo, hi = max(b.jin0, 0), min(b.jin0 + b.nin, nr)
        tap = b.taper()
        tap = None if tap is None else cp.asarray(tap.astype(rdt))
        per = n * np.dtype(cdt).itemsize * (5 if algorithm == 'rda' else 3)
        rows = _xp.cuda_rows(na, per, 'omega-k' if algorithm == 'omegak' else 'RDA')
        if algorithm == 'rda':
            ks = cp.asarray(np.ascontiguousarray(v['ks'], np.float64))
            g = {k: cp.asarray(np.ascontiguousarray(v[k], np.float64)) for k in ('fpv', 'mu', 'q')}
            ii = {k: cp.asarray(np.ascontiguousarray(v[k], np.int64)) for k in ('pin', 'ip')}
        for r0 in range(0, na, rows):
            r1 = min(na, r0 + rows)
            m = r1 - r0
            x = cp.zeros((m, b.nin), cdt)
            if hi > lo:
                x[:, lo - b.jin0:hi - b.jin0] = Xa[r0:r1, lo:hi]
            if tap is not None:
                x *= tap
            X = cf.fft(x, n, axis=1, overwrite_x=True)
            del x
            grid = ((m * n + TB - 1) // TB,)
            if algorithm == 'omegak':
                mod.get_function(f'omk_h_{s}')(grid, (TB,), (X, i64(m), i64(n), i64(r0), d['fr'], d['av'], d['Dv'],
                                                             f64(p.fc), f64(v['kR']), cx['ea'], cx['eb'], live))
                Y = cp.empty_like(X)
                mod.get_function(f'omk_stolt_{s}')(grid, (TB,), (X, Y, i64(m), i64(n), i64(r0), f64(p.fs), f64(p.fc),
                                                                 d['av'], d['Dv'], f64(p.prf), f64(b.v), f64(v['sin_s']),
                                                                 f64(ka), f64(v['kr']), atab, cp.asarray(v['rtab']),
                                                                 i32(TAB), ktab, i32(2 * h * KTAB), i32(h), cx['wb']))
                del X
                Y = cf.ifft(Y, axis=1, overwrite_x=True)
                grid2 = ((m * b.nc + TB - 1) // TB,)
                mod.get_function(f'omk_post_{s}')(grid2, (TB,), (Y, i64(m), i64(n), i64(r0), i64(b.c0 - b.jin0), Ya,
                                                                i64(nout), i64(b.c0), d['kap'], d['dr'], cx['pr'],
                                                                cx['ez'], d['az'], i64(b.nc), live))
                del Y
            else:
                mod.get_function(f'rda_h_{s}')(grid, (TB,), (X, i64(m), i64(n), i64(r0), d['fr'], f64(p.fc), d['av'],
                                                             f64(p.prf), f64(b.v), f64(v['sin_s']), f64(ka), atab,
                                                             i32(TAB), ks, cx['ea'], cx['eb']))
                hn = n // 2
                Z = cp.zeros((m, 2 * n), cdt)
                Z[:, :hn] = X[:, :hn] * 2
                Z[:, n + hn:] = X[:, hn:] * 2
                del X
                Z = cf.ifft(Z, axis=1, overwrite_x=True)
                grid2 = ((m * b.nc + TB - 1) // TB,)
                mod.get_function(f'rda_rcmc_{s}')(grid2, (TB,), (Z, i64(m), i64(2 * n), i64(r0), Ya, i64(nout),
                                                                i64(b.c0), i64(b.nc), ii['pin'], ii['ip'], g['fpv'],
                                                                g['mu'], g['q'], ktab, i32(2 * h * KTAB), i32(h),
                                                                d['kap'], d['dr'], cx['pr'], cx['ez'], d['az'], live))
                del Z
    del Xa
    img = cf.ifft(Ya, axis=0, overwrite_x=True)
    out = cp.asnumpy(img)
    del img, Ya
    return out


# ------------------------------------------------------------------------------------------------ jax: the reads

# How the JAX program reads the samples of its interpolations (Stolt's, RCMC's): 'auto' (windows on a TPU, element
# gathers elsewhere), 'gather' (16 element gathers, take_along_axis), 'window' (shifted windows, falling back to the
# gathers where a block's reads exceed the windows), 'window-only' (the windows without the fallback, for the tests).
JAX_READ = 'auto'
# How the windows are shifted per row: 'auto' (as 'barrel'), 'barrel' (static slices and selects, one per bit of the
# shift), 'slice' (a dynamic slice per row).
JAX_SHIFT = 'auto'
DCAP = 32                  # widest spread of the read index within a tile that the windows take
RCAP = 4096                # widest range of a tile's shift over the rows
TILES = (512, 256, 128)    # output columns of a tile, after the whole row


def _read_mode(plat):
    mode = JAX_READ
    if mode not in ('auto', 'gather', 'window', 'window-only'):
        raise ValueError(f"_wk.JAX_READ: 'auto', 'gather', 'window' or 'window-only', got {mode!r}")
    if mode == 'auto':
        mode = 'window' if plat == 'tpu' else 'gather'
    return mode


def _read_bounds(p, v, algorithm, n, nout, T):
    """Where the reads of a block's interpolation fall on the tiles of T output columns. Output column j reads the
    samples around i0 = stride j + e of its Doppler row (stride 1 for omega-k, whose output bin j reads bin
    j + floor(del) of the spectrum, modulo n; 2 for RDA, whose column j reads the twice-upsampled row at
    pin[j] + ip + floor(del) with pin[j] = pin[0] + 2 j). del is monotone along the row (omega-k's falls with the
    signed bin, RDA's is linear in the column), so its extremes on a tile are at the tile's ends, cut to the row's band
    for omega-k (the program weights the bins outside it by zero). Evaluated on the host in float64 as the program
    does, with a margin eps for the program's float32: -> (lo, hi, shi, ok) [na, nt], the least and greatest e the
    program can compute on the columns of tile t that matter, the greatest value of its least e, and whether the tile
    has such columns on the row (rows with no band have none)."""
    nt = -(-nout // T)
    j0 = np.arange(nt) * T
    j1 = np.minimum(j0 + T, nout) - 1
    if algorithm == 'omegak':
        klo, khi = v['klo'][:, None], v['khi'][:, None]
        J = (n - 1) // 2                                    # the last nonnegative signed bin
        alo, ahi = np.maximum(j0, klo), np.minimum(np.minimum(j1, J), khi)              # bins j <= J: kp = j
        blo, bhi = np.maximum(np.maximum(j0, J + 1) - n, klo), np.minimum(j1 - n, khi)  # bins j > J: kp = j - n
        aok, bok = alo <= ahi, blo <= bhi
        ok = aok | bok
        kmin = np.where(bok, blo, alo).astype(np.float64)
        kmax = np.where(aok, ahi, bhi).astype(np.float64)
        a = v['av'][:, None]
        D = v['Dv'][:, None]
        fc, fs = p.fc, p.fs

        def dl(kp):
            fp = kp * (fs / n)
            u = fc * D + fp
            S2 = np.sqrt(u * u + a * a)
            return -(fp * a * a * (1 / (u + S2) + 1 / (fc * (1 + D))) / (S2 + fc)) * (n / fs)
        dmax, dmin = dl(kmin), dl(kmax)
        base = 0
    else:
        dl0 = v['fpv'][:, None] + v['mu'][:, None] * v['q'][j0][None, :]
        dl1 = v['fpv'][:, None] + v['mu'][:, None] * v['q'][j1][None, :]
        dmin, dmax = np.minimum(dl0, dl1), np.maximum(dl0, dl1)
        ok = np.broadcast_to((v['klo'] <= v['khi'])[:, None], dmin.shape)
        base = (int(v['pin'][0]) + v['ip'])[:, None]
    with np.errstate(invalid='ignore'):
        eps = 1e-4 + 1e-5 * np.maximum(np.abs(dmin), np.abs(dmax))
        ok = ok & np.isfinite(dmin) & np.isfinite(dmax) & (np.abs(dmax) < 2 ** 30) & (np.abs(dmin) < 2 ** 30)
        lo = np.where(ok, np.floor(dmin - eps), 0).astype(np.int64) + base
        hi = np.where(ok, np.floor(dmax + eps), 0).astype(np.int64) + base
        shi = np.where(ok, np.floor(dmin + eps), 0).astype(np.int64) + base
    return lo, hi, shi, ok


def _pow2(x):
    return 1 << max(int(x) - 1, 0).bit_length()


def _read_cost(T, D, R, stride, h):
    """Relative work per output sample of the windowed read: the selects of the tap weights and the products, and
    the windows' shifts."""
    nd = D + 2 * h - 1
    return 1.5 * D * nd + 4 * nd + 3 * (stride + (nd - 1 + R) / T) * (1 + np.log2(R))


def _read_plan(p, v, algorithm, n, nout, h):
    """The windows of a block's reads (host): the tile width T, the spread D (a power of two) of the read index within
    a tile and its bounds (_read_bounds) for the origins of each block of rows (_read_origins), or None where no
    tiling keeps D within DCAP and the shift within RCAP."""
    stride = 1 if algorithm == 'omegak' else 2
    best = None
    for T in (nout,) + tuple(t for t in TILES if t < nout):
        lo, hi, shi, ok = _read_bounds(p, v, algorithm, n, nout, T)
        D = R = 1
        if ok.any():
            D = _pow2(int((hi - lo)[ok].max()) + 1)
            big = np.iinfo(np.int64).max
            has = ok.any(0)
            span = np.max(np.where(ok, shi, -big), 0) - np.min(np.where(ok, lo, big), 0)
            R = _pow2(int(span[has].max()) + 1)
        c = _read_cost(T, D, R, stride, h)
        if D <= DCAP and R <= RCAP and (best is None or c < best[0]):
            best = (c, T, D, lo, shi, ok)
        if D <= 2:
            break                                           # narrower tiles would only add shifts
    if best is None:
        return None
    return dict(T=best[1], D=best[2], lo=best[3], shi=best[4], ok=best[5], stride=stride)


def _read_origins(plan, r0, m):
    """The origins (int32 [nt]: the least read index offset e of each tile over rows r0 .. r0 + m) and the range R (a
    power of two) of the tiles' shifts on those rows."""
    lo, shi, ok = plan['lo'][r0:r0 + m], plan['shi'][r0:r0 + m], plan['ok'][r0:r0 + m]
    big = np.iinfo(np.int64).max
    has = ok.any(0)
    org = np.where(has, np.min(np.where(ok, lo, big), 0), 0)
    span = np.max(np.where(ok, shi - org[None, :], 0)) if ok.any() else 0
    return org.astype(np.int32), _pow2(int(span) + 1)


# ------------------------------------------------------------------------------------------------ jax

def _jax_reads():
    """The JAX program's reads of x [m, nx] (complex) for a Kaiser-windowed sinc of 2h taps (beta 2.2 h, the kernels'
    wk_interp) at i0 [m, k] + fr (fr in [0, 1)), modulo nx:

    - gather: one take_along_axis per tap. A TPU gathers elements some hundred times slower than it streams them, so
      on a TPU these reads were the whole time of omega-k and RDA.
    - window: the reads by static slices. With i0 = stride j + e (stride 1 for omega-k, 2 for RDA) and output
      columns in tiles of T, e = s + d with s the least e of the row on the tile and d in [0, D): each (row, tile)
      takes one window of stride (T - 1) + D + 2h - 1 samples from stride t T + s - h + 1 (a dynamic slice per tile
      at the tile's origin over the rows, then the row's shift s - origin in [0, R) by a barrel of static slices and
      selects, or by a dynamic slice per row), and out = sum over o of W_o y[o + stride j'] with W_o the weight of the
      tap o - d (zero outside 0 .. 2h - 1). The taps reach each output in the order of the gathers, with the same
      weights, and the other terms add zeros, so both reads give the same sums. The read reports whether every
      column that matters (valid) had d < D and every shift was within [0, R)."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    def taps(fr, h, beta, i0b):
        rdt = fr.dtype
        out = []
        for k in range(-h + 1, h + 1):
            d = fr - k
            out.append((jnp.sinc(d) * jnp.i0(beta * jnp.sqrt(jnp.clip(1 - (d / h) ** 2, 0, 1))) / i0b).astype(rdt))
        return out

    def gather(x, i0, fr, h, beta, i0b):
        n = x.shape[1]
        out = jnp.zeros(i0.shape, x.dtype)
        for k, w in zip(range(-h + 1, h + 1), taps(fr, h, beta, i0b)):
            out = out + jnp.take_along_axis(x, jnp.mod(i0 + k, n), axis=1) * w
        return out

    def window(x, e, fr, valid, org, h, beta, i0b, *, stride, T, D, R, shift):
        m, nx = x.shape
        nout = e.shape[1]
        nt = -(-nout // T)
        pad = nt * T - nout
        if pad:
            e = jnp.pad(e, ((0, 0), (0, pad)), mode='edge')
            fr = jnp.pad(fr, ((0, 0), (0, pad)))
            valid = jnp.pad(valid, ((0, 0), (0, pad)))

        def tiles(a):                                       # [m, nt T] -> [nt m, T], tile-major
            return a.reshape(m, nt, T).transpose(1, 0, 2).reshape(nt * m, T)
        E, V, F = tiles(e), tiles(valid), tiles(fr)
        big = jnp.iinfo(jnp.int32).max
        orgr = jnp.repeat(org.astype(jnp.int32), m)        # [nt m]
        has = jnp.any(V, axis=1)
        s = jnp.where(has, jnp.min(jnp.where(V, E, big), axis=1), orgr)
        sh = s - orgr
        d = E - s[:, None]
        ok = jnp.all(jnp.where(V, d < D, True)) & jnp.all((sh >= 0) & (sh < R))
        d = jnp.clip(d, 0, D - 1)
        sh = jnp.clip(sh, 0, R - 1)
        Lw = stride * (T - 1) + D + 2 * h - 1
        W = Lw + R - 1
        need = nx - 1 + W                                   # the windows start in [0, nx): x continued periodically
        xe = x if need <= nx else jnp.concatenate([x] * (need // nx) + [x[:, :need % nx]] * (need % nx > 0), axis=1)
        st =jnp.mod(stride * T * jnp.arange(nt, dtype=jnp.int32) + org.astype(jnp.int32) - (h - 1), nx)
        G = jnp.concatenate([lax.dynamic_slice_in_dim(xe, st[t], W, axis=1) for t in range(nt)], axis=0)
        if R > 1:
            if shift == 'slice':
                G = jax.vmap(lambda g, k: lax.dynamic_slice_in_dim(g, k, Lw))(G, sh)
            else:
                for b in reversed(range((R - 1).bit_length())):
                    step = 1 << b
                    L = Lw + step - 1
                    G = jnp.where(((sh >> b) & 1).astype(bool)[:, None], G[:, step:step + L], G[:, :L])
        parts = [G] if stride == 1 else [G[:, q::stride] for q in range(stride)]
        w = taps(F, h, beta, i0b)
        out = jnp.zeros((nt * m, T), x.dtype)
        for o in range(D + 2 * h - 1):
            Wo = 0
            for dv in range(max(0, o - 2 * h + 1), min(D - 1, o) + 1):
                Wo = jnp.where(d == dv, w[o - dv], Wo)
            y = parts[o % stride][:, o // stride:o // stride + T]
            out = out + y * Wo
        out = out.reshape(nt, m, T).transpose(1, 0, 2).reshape(m, nt * T)
        return (out[:, :nout] if pad else out), ok

    def read(x, i0, e, fr, valid, org, h, beta, i0b, plan):
        """plan: None (gather) or (stride, T, D, R, shift). -> (out, whether the windows held every read)."""
        if plan is None:
            return gather(x, i0, fr, h, beta, i0b), jnp.bool_(True)
        stride, T, D, R, shift = plan
        return window(x, e, fr, valid, org, h, beta, i0b, stride=stride, T=T, D=D, R=R, shift=shift)

    return gather, window, read


def _jax_kernels():
    import jax
    import jax.numpy as jnp
    from jax import lax

    def table(key, tab, t, edge=True):
        """stripmap.window of key (_window_key) at t, zero for |t| > 1 (edge=False: t clipped to [-1, 1], the band
        edge being the caller's)."""
        tc = jnp.clip(t, -1, 1)
        if key[0] == 'rect':
            val = jnp.ones_like(t)
        elif key[0] == 'hann':
            val = 0.5 * (1 + jnp.cos(np.pi * tc))
        elif key[0] == 'kaiser':
            val = jnp.i0(key[1] * jnp.sqrt(jnp.clip(1 - tc * tc, 0, 1))) / float(np.i0(key[1]))
        elif key[0] == 'taylor':
            val = 1.0
            for m, F in zip(key[1], key[2]):
                val = val + 2 * F * jnp.cos((np.pi * m) * tc)
            val = val / key[3]
        else:
            M = tab.shape[0] - 1
            x = (tc + 1) * (0.5 * M)
            i = jnp.clip(jnp.floor(x), 0, M - 1)
            w = x - i
            i = i.astype(jnp.int32)
            val = lax.optimization_barrier(tab[i] * (1 - w) + tab[i + 1] * w)
        return jnp.where((t >= -1) & (t <= 1), val, 0) if edge else val

    read = _jax_reads()[2]

    def cis(ph, cdt):
        return lax.complex(jnp.cos(ph), jnp.sin(ph)).astype(cdt)

    def cols(Xc, jin0, nin, nr, tap):
        """Input columns jin0 .. jin0 + nin of Xc (zero outside 0 .. nr) times the taper: a dynamic slice of the rows
        padded with nin zeros at each end (a column gather costs a TPU seconds)."""
        Xz = jnp.pad(Xc, ((0, 0), (nin, nin)))
        return lax.dynamic_slice_in_dim(Xz, jnp.clip(jin0, -nin, nr) + nin, nin, axis=1) * tap[None, :]

    def rows_of(v, r0, m):
        return lax.dynamic_slice_in_dim(v, r0, m, axis=0)

    def ramp(sp, r0, m, j, pdt):
        """2 pi s j (rad) of the rows' ramps sp [3, na] (_split_cycles) at integer indices j [k]: [m, k]."""
        jj = j.astype(pdt)[None, :]
        cyc = 0
        for t in range(3):
            x = rows_of(sp[t], r0, m).astype(pdt)[:, None] * jj
            cyc = cyc + (x - jnp.round(x) if t < 2 else x)
        return (2 * np.pi) * cyc

    @functools.partial(jax.jit, static_argnames=('m', 'n', 'nin', 'nc', 'h', 'pdt', 'akey', 'rkey', 'rd'))
    def omk(Xr, Xi, r0, jin0, j0, tap, av, Dv, fr, ea, eb, wb, s1, s2, dr, pr, ez, az, klo, khi, atab, rtab, sc, org=None,
            *, m, n, nin, nc, h, pdt, akey, rkey, rd=None):
        rdt = Xr.dtype
        cdt = jnp.result_type(rdt, jnp.complex64)
        na, nr = Xr.shape
        fc, fs, kR, prf, v, sin_s, ka, kr, beta, i0b = (sc[i] for i in range(10))
        Xc = lax.complex(lax.dynamic_slice_in_dim(Xr, r0, m, axis=0), lax.dynamic_slice_in_dim(Xi, r0, m, axis=0))
        X = jnp.fft.fft(cols(Xc, jin0, nin, nr, tap), n, axis=1)
        a = rows_of(av, r0, m).astype(pdt)[:, None]
        D = rows_of(Dv, r0, m).astype(pdt)[:, None]
        f = fr.astype(pdt)[None, :]
        fcp = fc.astype(pdt)
        # the bulk phase's two-axis part kR (sqrt((fc + f)^2 - a^2) - fc D - f) = kR mu f + kR R2: the first an exact
        # ramp over the bins, R2 = -f^2 (a / fc)^2 / (D^2 (S + fc D + f / D)) of second order (a few rad at most)
        S = jnp.sqrt((fcp + f - a) * (fcp + f + a))
        R2 = -f * f * (a / fcp) ** 2 / (D * D * (S + fcp * D + f / D))
        k = jnp.arange(n)
        kp = jnp.where(k <= (n - 1) // 2, k, k - n)
        X = X * (rows_of(ea, r0, m)[:, None] * eb[None, :]) * cis(kR.astype(pdt) * R2 + ramp(s1, r0, m, kp, pdt), cdt)
        # Stolt map: output bin k (signed index kp) reads the spectrum at kp + del, del = -Q n / fs
        fp = (kp.astype(pdt) * (fs.astype(pdt) / n))[None, :]
        u = fcp * D + fp
        S2 = jnp.sqrt(u * u + a * a)
        Q = fp * a * a * (1 / (u + S2) + 1 / (fcp * (1 + D))) / (S2 + fcp)
        fin = fp - Q
        s = a / (fcp + fin)
        dl = -Q * (n / fs.astype(pdt))
        fl = jnp.floor(dl)
        inb = (kp[None, :] >= rows_of(klo, r0, m)[:, None]) & (kp[None, :] <= rows_of(khi, r0, m)[:, None])
        wgt = (table(akey, atab, ka.astype(pdt) * (s - sin_s.astype(pdt)), False)
               * table(rkey, rtab, kr.astype(pdt) * fin, False) * inb)
        q = 1 - s * s
        amp = wgt * (fcp * D + fp) / (fcp + fin) * prf * jnp.sqrt(C / (2 * (fcp + fin) * v * v * q * jnp.sqrt(q)))
        e = fl.astype(jnp.int32)
        Y, ok = read(X, kp[None, :] + e, e, (dl - fl).astype(rdt), inb, org, h, beta.astype(rdt), i0b.astype(rdt), rd)
        Y = Y * amp.astype(rdt) * wb[None, :]
        y = lax.dynamic_slice_in_dim(jnp.fft.ifft(Y, axis=1), j0, nc, axis=1)
        ph = (rows_of(az, r0, m).astype(pdt)[:, None] * dr[nc:].astype(pdt)[None, :]
              + ramp(s2, r0, m, jnp.arange(nc), pdt))
        y = lax.optimization_barrier(y * (pr[None, :] * rows_of(ez, r0, m)[:, None]) * cis(ph, cdt))
        return jnp.real(y), jnp.imag(y), ok             # (the barrier: XLA's CPU fused the read into both planes)

    @functools.partial(jax.jit, static_argnames=('m', 'n', 'nin', 'nc', 'h', 'pdt', 'akey', 'rd'))
    def rda(Xr, Xi, r0, jin0, tap, av, fr, ea, eb, ks, mu, ip, fpv, q, pin, s2, dr, pr, ez, az, klo, khi, atab, sc, org=None,
            *, m, n, nin, nc, h, pdt, akey, rd=None):
        rdt = Xr.dtype
        cdt = jnp.result_type(rdt, jnp.complex64)
        na, nr = Xr.shape
        fc, prf, v, sin_s, ka, beta, i0b = (sc[i] for i in range(7))
        Xc = lax.complex(lax.dynamic_slice_in_dim(Xr, r0, m, axis=0), lax.dynamic_slice_in_dim(Xi, r0, m, axis=0))
        X = jnp.fft.fft(cols(Xc, jin0, nin, nr, tap), n, axis=1)
        a = rows_of(av, r0, m).astype(pdt)[:, None]
        f = fr.astype(pdt)[None, :]
        fcp = fc.astype(pdt)
        s = a / (fcp + f)
        q2 = 1 - s * s
        k = jnp.arange(n)
        kp = jnp.where(k <= (n - 1) // 2, k, k - n)
        inb = (kp[None, :] >= rows_of(klo, r0, m)[:, None]) & (kp[None, :] <= rows_of(khi, r0, m)[:, None])
        amp = (table(akey, atab, ka.astype(pdt) * (s - sin_s.astype(pdt)), False) * inb
               * prf * jnp.sqrt(C / (2 * (fcp + f) * v * v * q2 * jnp.sqrt(q2))))
        src_ph = -rows_of(ks, r0, m).astype(pdt)[:, None] * f * f
        X = X * (rows_of(ea, r0, m)[:, None] * eb[None, :]) * amp.astype(rdt) * cis(src_ph, cdt)
        hn = n // 2
        X = jnp.concatenate([X[:, :hn], jnp.zeros_like(X), X[:, hn:]], axis=1)
        Z = jnp.fft.ifft(X, axis=1) * 2
        dl = rows_of(fpv, r0, m).astype(pdt)[:, None] + rows_of(mu, r0, m).astype(pdt)[:, None] * q.astype(pdt)[None, :]
        fl = jnp.floor(dl)
        i0 = pin[None, :] + rows_of(ip, r0, m)[:, None] + fl.astype(jnp.int32)
        e = i0 - 2 * jnp.arange(nc, dtype=jnp.int32)[None, :]                  # pin[j] = pin[0] + 2 j
        live = jnp.broadcast_to((rows_of(klo, r0, m) <= rows_of(khi, r0, m))[:, None], (m, nc))
        y, ok = read(Z, i0, e, (dl - fl).astype(rdt), live, org, h, beta.astype(rdt), i0b.astype(rdt), rd)
        ph = (rows_of(az, r0, m).astype(pdt)[:, None] * dr[nc:].astype(pdt)[None, :]
              + ramp(s2, r0, m, jnp.arange(nc), pdt))
        y = lax.optimization_barrier(y * (pr[None, :] * rows_of(ez, r0, m)[:, None]) * cis(ph, cdt))
        return jnp.real(y), jnp.imag(y), ok             # (the barrier: XLA's CPU fused the read into both planes)

    @functools.partial(jax.jit, donate_argnums=(0, 1))
    def put(Yr, Yi, pr, pi, r0, c0):
        return (lax.dynamic_update_slice(Yr, pr.astype(Yr.dtype), (r0, c0)),
                lax.dynamic_update_slice(Yi, pi.astype(Yi.dtype), (r0, c0)))

    return omk, rda, put


def _jax_planes():
    """The azimuth transforms at the ends of the JAX program, from the host's complex array (uploaded as its real
    view [na, nr, 2], as quick_jax uploads) to the real and imaginary planes the blocks' programs take, and back. A
    TPU has no complex arrays of its own and converts a complex argument or result at every call
    (resample_jax._planes): the image and the range-Doppler array, handed whole to the program of every block of
    rows, would be converted that many times."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    @jax.jit
    def first(x):
        X = jnp.fft.fft(lax.complex(x[..., 0], x[..., 1]), axis=0)
        return jnp.real(X), jnp.imag(X)

    @functools.partial(jax.jit, donate_argnums=(0, 1))
    def last(Yr, Yi):
        y = jnp.fft.ifft(lax.complex(Yr, Yi), axis=0)
        return jnp.real(y), jnp.imag(y)
    return first, last


_JAX = []


def _jax_x64(on):
    import contextlib
    import jax
    if not on:
        return contextlib.nullcontext()
    if hasattr(jax, 'enable_x64'):
        return jax.enable_x64(True)
    from jax.experimental import enable_x64
    return enable_x64()


def _jax(data, p, blocks, algorithm, nout, *, compressed, rwin, awin, umax, src, cdt, taps, pdt=None, device=None):
    """The jax/tpu path. pdt: the float type of the two-axis remainders (default: 'float64' on a CPU and for a
    complex128 image, else 'float32'); device: a JAX device (default JAX's default)."""
    import contextlib
    import jax
    import jax.numpy as jnp
    from . import _xp
    if device is None:
        from .api import _default_device_platform
        plat = _default_device_platform(jax) or jax.devices()[0].platform
    else:
        plat = device.platform
    if pdt is None:
        # float64 where the device runs it at full rate (a CPU) or the image is float64; float32 with the exact
        # ramps on GPUs and TPUs, whose float64 is slow or absent (within -127 dB of float64's image)
        pdt = 'float64' if plat == 'cpu' or cdt == np.complex128 else 'float32'
    if pdt not in ('float32', 'float64'):
        raise ValueError("pdt: 'float32' or 'float64'")
    if cdt == np.complex128 and plat == 'tpu':
        device = jax.devices('cpu')[0]                   # no complex128 FFT on a TPU (stripmap._x64)
        pdt = 'float64'
    x64 = pdt == 'float64' or cdt == np.complex128
    ctx = contextlib.ExitStack()
    ctx.enter_context(_jax_x64(x64))
    if device is not None:
        ctx.enter_context(jax.default_device(device))
    with ctx:
        if not _JAX:
            _JAX.append(_jax_kernels() + _jax_planes())
        omk, rda, put, first, last = _JAX[0]
        fdt = jnp.float64 if x64 else jnp.float32
        rdt = np.float64 if cdt == np.complex128 else np.float32
        jp = jnp.float64 if pdt == 'float64' else jnp.float32
        na, nr = data.shape
        x = np.ascontiguousarray(data, cdt)
        Xp = first(jnp.asarray(x.view(rdt).reshape(na, nr, 2)))                # the planes of the image's spectrum
        del x
        Y = (jnp.zeros((na, nout), rdt), jnp.zeros((na, nout), rdt))
        h = taps // 2
        beta = 2.2 * h
        atab = jnp.asarray(_window_table(awin), fdt)
        akey = _window_key(awin)

        def F(a):
            return jnp.asarray(np.asarray(a, np.float64), fdt)

        def X(a):
            return jnp.asarray(np.asarray(a).astype(cdt))
        mode = _read_mode(device.platform if device is not None else plat)        # the device that runs it
        shift = 'barrel' if JAX_SHIFT == 'auto' else JAX_SHIFT
        if shift not in ('barrel', 'slice'):
            raise ValueError(f"_wk.JAX_SHIFT: 'auto', 'barrel' or 'slice', got {JAX_SHIFT!r}")

        def block(Y, Xp, b, windows):
            """Block b's columns of the range-Doppler image Y (real planes), one block of rows at a time: -> (Y, the
            windowed reads' checks, one device scalar per block of rows)."""
            n = fft_size(p, b.nin, algorithm, compressed)
            v = vectors(p, b, algorithm, na, n, compressed=compressed, rwin=rwin, src=src, umax=umax, band=True)
            ka = v['ka'] / umax
            kb = (jnp.asarray(v['klo'], jnp.int32), jnp.asarray(v['khi'], jnp.int32))
            tap = b.taper()
            tapj = jnp.asarray(np.ones(b.nin) if tap is None else tap, rdt)
            nk = n if algorithm == 'omegak' else b.nc                 # the read's output columns
            plan = _read_plan(p, v, algorithm, n, nk, h) if windows else None
            per = n * np.dtype(cdt).itemsize * (12 if algorithm == 'rda' else 8)
            if plan is None:                                          # the gathers' indices and weights
                per += 16 * h * nout
            else:                                                     # the windows and a shifted copy (the weights
                nt = -(-nk // plan['T'])                              # are fused with the read)
                Rg = _read_origins(plan, 0, na)[1]
                per += 2 * np.dtype(cdt).itemsize * nt * (plan['stride'] * plan['T'] + plan['D'] + 2 * h + Rg)
            m = _xp.jax_rows(na, per, 'omega-k' if algorithm == 'omegak' else 'RDA')
            if plat == 'cpu':
                m = min(m, max(1, int((512 << 20) // per)))
            starts = sorted({min(r, na - m) for r in range(0, na, m)})
            if algorithm == 'omegak':
                fn = omk
                args = (b.jin0, b.c0 - b.jin0, tapj, F(v['av']), F(v['Dv']), F(v['fr']), X(v['ea']), X(v['eb']),
                        X(v['wb']), F(v['s1']), F(v['s2']), F(v['dr']), X(v['pr']), X(v['ezj']), F(v['az']), *kb, atab,
                        jnp.asarray(v['rtab'], fdt), F([p.fc, p.fs, v['kR'], p.prf, b.v, v['sin_s'], ka, v['kr'],
                                                        beta, np.i0(beta)]))
                static = dict(rkey=_window_key(rwin if not compressed else None))
            else:
                fn = rda
                args = (b.jin0, tapj, F(v['av']), F(v['fr']), X(v['ea']), X(v['eb']), F(v['ks']), F(v['mu']),
                        jnp.asarray(v['ip'], jnp.int32), F(v['fpv']), F(v['q']), jnp.asarray(v['pin'], jnp.int32),
                        F(v['s2']), F(v['dr']), X(v['pr']), X(v['ezj']), F(v['az']), *kb, atab,
                        F([p.fc, p.prf, b.v, v['sin_s'], ka, beta, np.i0(beta)]))
                static = {}
            checks = []
            for r0 in starts:
                rd, org = None, None
                if plan is not None:
                    org, R = _read_origins(plan, r0, m)
                    rd = (plan['stride'], plan['T'], plan['D'], R, shift)
                    org = jnp.asarray(org)
                pr, pi, ok = fn(*Xp, r0, *args, org, m=m, n=n, nin=b.nin, nc=b.nc, h=h, pdt=jp, akey=akey, rd=rd,
                                **static)
                Y = put(*Y, pr, pi, r0, b.c0)
                if plan is not None:
                    checks.append(ok)
            return Y, checks

        checks = []
        for i, b in enumerate(blocks):
            Y, ck = block(Y, Xp, b, mode != 'gather')
            checks += [(i, c) for c in ck]
        if checks and mode == 'window':
            # one transfer after all blocks are queued; a block whose reads left the windows (the host's bounds were
            # wrong) is formed again with the gathers, its columns being its own
            ok = np.asarray(jnp.stack([c for _, c in checks]))
            for i in sorted({i for (i, _), good in zip(checks, ok) if not good}):
                Y = block(Y, Xp, blocks[i], False)[0]
        del Xp
        re, im = last(*Y)
        del Y
        out = np.empty((na, nout), cdt)
        out.real[...] = np.asarray(re)                # the planes: a TPU hands a complex array over far slower
        out.imag[...] = np.asarray(im)
        return out


# ------------------------------------------------------------------------------------------------ entry

def resolve(backend):
    """'auto' as form_image's: tpu, cuda, else cpu."""
    if backend == 'metal':
        raise ValueError("backend 'metal' runs ExactFormer only; omega-k and RDA run on 'cpu', 'cuda', 'jax' or 'tpu'")
    from .api import _backend
    return _backend(backend)


def run(data, p, blocks, algorithm, nout, *, compressed, rwin, awin, umax, src, dtype, taps, backend, pdt=None):
    """The image [na, nout] (complex64, or complex128 for dtype 'float64') of the blocks on the resolved backend."""
    if dtype not in ('float32', 'float64'):
        raise ValueError("dtype: 'float32' or 'float64'")
    if taps < 2 or taps % 2:
        raise ValueError('taps must be an even number of at least 2')
    cdt = np.complex128 if dtype == 'float64' else np.complex64
    kw = dict(compressed=compressed, rwin=rwin, awin=awin, umax=umax, src=src, cdt=cdt, taps=taps)
    b = resolve(backend)
    if b == 'cpu':
        return _cpu(data, p, blocks, algorithm, nout, **kw)
    if b == 'cuda':
        return _cuda(data, p, blocks, algorithm, nout, **kw)
    if b == 'tpu':
        import jax
        return _jax(data, p, blocks, algorithm, nout, pdt=pdt, device=jax.devices('tpu')[0], **kw)
    return _jax(data, p, blocks, algorithm, nout, pdt=pdt, **kw)


# ------------------------------------------------------------------------------------------------ orbits

GUARD = 16                 # columns of a range block's input beyond its output and its range migration, at full weight
TAPER = 32                 # and beyond them the columns of its raised-cosine edges
MIN_BLOCK = 32             # fewest output columns of a range block


class Track:
    """A track given by antenna positions ant [P, 3] at times t [P]: a polynomial in time (least squares) of the
    lowest degree from 3 to 7 that fits the positions to tol (10 nanometers), else of degree 7; the residual is
    fit_residual_m and the degree deg. The degree matters where the track is evaluated beyond the pulses (the
    zero-Doppler times of a squinted collection, seconds away): extrapolated 4.6 half spans, a degree-7 fit turned
    rounding into centimeters and a degree-3 fit of an orbit (3e-8 m within the span) was 36 micrometers off, while
    degrees 4 and 5 stayed within 50 nanometers."""

    def __init__(self, t, ant, deg=None, tol=1e-8):
        P = len(t)
        self.tc, self.ts = float(np.mean(t)), float(max(np.ptp(t) / 2, 1e-9))
        x = (np.asarray(t, np.float64) - self.tc) / self.ts
        ant = np.asarray(ant, np.float64)
        P_ = np.polynomial.polynomial
        top = int(min(7, max(P - 1, 1)))
        for d in ([int(min(deg, top))] if deg is not None else range(min(3, top), top + 1)):
            self.coef = [P_.polyfit(x, ant[:, k], d) for k in range(3)]
            self.fit_residual_m = float(np.abs(self.pos(t) - ant).max())
            self.deg = d
            if self.fit_residual_m <= tol:
                break
        self.dcoef = [P_.polyder(c) for c in self.coef]
        self.ddcoef = [P_.polyder(c, 2) for c in self.coef]

    def _ev(self, cs, eta, scale):
        x = (np.asarray(eta, np.float64) - self.tc) / self.ts
        return np.stack([np.polynomial.polynomial.polyval(x, c) for c in cs], -1) / scale

    def pos(self, eta):
        return self._ev(self.coef, eta, 1.0)

    def vel(self, eta):
        return self._ev(self.dcoef, eta, self.ts)

    def acc(self, eta):
        return self._ev(self.ddcoef, eta, self.ts ** 2)

    def zero_doppler_point(self, eta, r, height=0.0, side=1.0, iters=12):
        """Points of the plane z = height at slant range r from the track at time eta, at zero Doppler, on the side
        `side` (+1: left of the velocity, -1: right). Arrays of equal shape -> [..., 3]."""
        eta, r = np.broadcast_arrays(np.asarray(eta, np.float64), np.asarray(r, np.float64))
        shp = eta.shape
        eta, r = eta.ravel(), r.ravel()
        S, V = self.pos(eta), self.vel(eta)
        Vh = V / np.linalg.norm(V, axis=1, keepdims=True)
        dz = height - S[:, 2]
        g = np.sqrt(np.maximum(r * r - dz * dz, 0))
        hz = np.stack([-Vh[:, 1], Vh[:, 0]], 1)
        hz /= np.linalg.norm(hz, axis=1, keepdims=True)
        X = S[:, 0] + side * g * hz[:, 0]
        Y = S[:, 1] + side * g * hz[:, 1]
        for _ in range(iters):
            dx, dy = X - S[:, 0], Y - S[:, 1]
            f1 = Vh[:, 0] * dx + Vh[:, 1] * dy + Vh[:, 2] * dz
            f2 = 0.5 * (dx * dx + dy * dy + dz * dz - r * r)
            det = Vh[:, 0] * dy - Vh[:, 1] * dx
            X = X - (dy * f1 - Vh[:, 1] * f2) / det
            Y = Y - (-dx * f1 + Vh[:, 0] * f2) / det
        return np.stack([X, Y, np.full_like(X, height)], -1).reshape(shp + (3,))

    def sin_look(self, eta, T):
        """sin of the look angle from zero Doppler (the direction cosine of T - S with the velocity) [len(eta), m]."""
        S, V = self.pos(eta), self.vel(eta)
        Vh = V / np.linalg.norm(V, axis=-1, keepdims=True)
        w = np.asarray(T, np.float64)[None] - S[:, None]
        return (w * Vh[:, None]).sum(-1) / np.linalg.norm(w, axis=-1)

    def sin_pairs(self, eta, T):
        """sin of the look angle of point T[k] at time eta[k]: [m]."""
        S, V = self.pos(eta), self.vel(eta)
        w = T - S
        return (w * V).sum(-1) / (np.linalg.norm(w, axis=-1) * np.linalg.norm(V, axis=-1))

    def crossing(self, T, s, guess, iters=40):
        """Times at which sin of the look angle of each point T [m, 3] is s (Newton from guess [m])."""
        eta = np.array(guess, np.float64)
        h = 1e-3
        for _ in range(iters):
            s0 = self.sin_pairs(eta, T)
            d = (s0 - s) / ((self.sin_pairs(eta + h, T) - s0) / h)
            eta = eta - d
            if np.abs(d).max() < 1e-12:
                break
        return eta


def _fit(track, T, eta_c, sin_s, half, win, nfit=1201, v=None):
    """The effective straight track of each point T [m, 3]: the hyperbola R^2 = r^2 + V^2 (eta - e0)^2 fitted by
    least squares, weighted by the azimuth window, to its true range history over its processed aperture (look
    angles with |sin - sin_s| <= half); with v [m], V held at v (where a block's velocity focuses the point: its apex
    then moves with the velocity's error, by that error times the time from the aperture to the apex, centimeters
    per 40 m of range offset at 2 degrees of squint). -> dict(v, e0, r, T (aperture, s), rmax (largest range over
    it))."""
    a = track.crossing(T, sin_s + half, eta_c)              # the look angle falls with time
    b = track.crossing(T, sin_s - half, eta_c)
    out = dict(v=[], e0=[], r=[], T=[], rmax=[], mt2=[])
    for k in range(len(T)):
        e = np.linspace(a[k], b[k], nfit)
        u = (track.sin_look(e, T[k][None])[:, 0] - sin_s) / half
        w = win(np.clip(u, -1, 1))
        w = np.where(w > 0, w, 0.0)
        if not np.any(w > 0):
            w = np.ones_like(e)
        R2 = ((T[k][None] - track.pos(e)) ** 2).sum(-1)
        ec = np.average(e, weights=w)
        t = e - ec
        sw = np.sqrt(w)
        if v is None:
            A = np.stack([np.ones_like(t), t, t * t], 1) * sw[:, None]
            c = np.linalg.lstsq(A, (R2 - R2.mean()) * sw, rcond=None)[0]
            c0, c1, v2 = c[0] + R2.mean(), c[1], c[2]
        else:                                             # R^2 - V^2 t^2 = (r^2 + V^2 t0^2) - 2 V^2 t0 t
            v2 = float(v[k]) ** 2
            y = R2 - v2 * t * t
            A = np.stack([np.ones_like(t), t], 1) * sw[:, None]
            c = np.linalg.lstsq(A, (y - y.mean()) * sw, rcond=None)[0]
            c0, c1 = c[0] + y.mean(), c[1]
        t0 = -c1 / (2 * v2)
        out['v'].append(np.sqrt(v2))
        out['e0'].append(ec + t0)
        out['r'].append(np.sqrt(c0 - v2 * t0 * t0))
        out['T'].append(b[k] - a[k])
        out['rmax'].append(np.sqrt(R2.max()))
        out['mt2'].append(float(np.sum(w * t * t) / np.sum(w)))
    return {k: np.array(v) for k, v in out.items()}


def _var_t2(awin):
    """The variance of t^2 over t in [-1, 1] weighted by the squared azimuth window (the error model's factor)."""
    from .stripmap import window
    t = np.linspace(-1, 1, 20001)
    w = window(awin)(t) ** 2
    w = w / w.sum()
    return float(np.sum(w * t ** 4) - np.sum(w * t ** 2) ** 2)


def model_error_db(lam, grad, r, T, h, var):
    """The quadratic-phase model of the error of one effective velocity at a range offset h from its fit point:
    20 log10(phi) + 10 log10(var), phi = pi / (2 lambda) |d(V^2)/dr| / r * h * T^2 (the analysis of
    results/trs_analyses/omegak, validated to 0.3 dB from 300 m to 5 km and from 0.55 to 4.4 s of aperture)."""
    phi = np.pi / (2 * lam) * abs(grad) / r * abs(h) * T * T
    return 20 * np.log10(np.maximum(phi, 1e-300)) + 10 * np.log10(var)


def orbit_plan(p, ant, *, algorithm, velocity, target_db, block, height, awin, umax, guard=None, taper=None):
    """The blocks of focus_orbit: dict(blocks, eta (the image rows' zero-Doppler times), r (columns' slant ranges),
    track, notes, predicted_error_db, velocity_gradient, aperture_s, side)."""
    from .stripmap import window
    guard = GUARD if guard is None else int(guard)
    taper = TAPER if taper is None else int(taper)
    na, nr = p.na, p.nr
    if not (np.isfinite(target_db) and target_db < 0):
        raise ValueError(f'target_db must be a negative number of dB, got {target_db!r}')
    if block is not None and not (float(block) == int(block) and int(block) >= 1):
        raise ValueError(f'block must be a positive number of columns, got {block!r}')
    if np.shape(ant) != (na, 3):
        raise ValueError(f'ant must hold one antenna position [3] per pulse: shape ({na}, 3), got {np.shape(ant)}')
    if not np.isfinite(umax) or umax <= 0:
        raise ValueError('focus_orbit needs a finite processed band: umax > 0 and finite')
    if velocity not in ('block', 'scene'):
        raise ValueError("velocity must be 'block' or 'scene'")
    eta = p.eta
    track = Track(eta, ant)
    lam = C / p.fc
    half = umax * lam / p.La                                     # half the processed band in sin(look angle)
    sin_s = float(np.sin(p.squint))
    tmid = float(eta[(na - 1) // 2] + (eta[na // 2] - eta[(na - 1) // 2]) / 2)
    Vs = float(np.linalg.norm(track.vel(tmid)))
    tq = np.tan(p.squint) / Vs
    S0 = track.pos(tmid)
    V0 = track.vel(tmid)
    side = 1.0 if (V0[0] * (0 - S0[1]) - V0[1] * (0 - S0[0])) >= 0 else -1.0     # the scene origin's side
    dR = C / (2 * p.fs)
    rs = C * p.t0 / 2
    r_cols = rs + np.arange(nr) * dR
    win = window(awin)
    var = _var_t2(awin)

    def fit(r, v=None):
        r = np.atleast_1d(np.asarray(r, np.float64))
        ec = tmid + r * tq
        T = track.zero_doppler_point(ec, r, height, side)
        f = _fit(track, T, ec, sin_s, half, win, v=v)
        f['eta_c'] = ec
        f['T_pts'] = T
        return f

    # the velocity gradient and the aperture from fits at the swath's ends and middle
    r_lo, r_hi = r_cols[0], r_cols[-1]
    rc = 0.5 * (r_lo + r_hi)
    span = max(r_hi - r_lo, 4 * dR)
    g3 = fit([rc - span / 2, rc, rc + span / 2])
    grad = float((g3['v'][2] ** 2 - g3['v'][0] ** 2) / span)
    Tap = float(g3['T'].max())
    notes = []
    if tmid - 0.5 * Tap < eta[0] - 0.05 * Tap or tmid + 0.5 * Tap > eta[-1] + 0.05 * Tap:     # centered on tmid
        notes.append(f'the processed aperture ({Tap:.3f} s) reaches beyond the pulses ({eta[-1] - eta[0]:.3f} s): the '
                     'effective velocities are fitted to the track extrapolated there')
    if track.fit_residual_m > lam / 100:
        off = (f'the antenna positions depart from a smooth track (degree-{track.deg} fit) by {track.fit_residual_m:.3g} m, '
               'more than a hundredth of a wavelength; effective velocities model a smooth orbit only, and '
               'predicted_error_db does not include the departure')
        notes.append(off)
        _warnings.warn(f'focus_orbit: {off}. The usual cause is pulses that are not evenly spaced in time, as in some '
                       'Capella files, whose pulse interval changes within the collection: focus_orbit takes pulse i to '
                       'leave at eta0 + i / prf, so resample the echoes and the antenna positions to even times first')
    zd = float(np.max(np.abs(tmid + np.array([r_cols[0], r_cols[-1]]) * tq - tmid)))
    if zd > (eta[-1] - eta[0]) / 2:
        notes.append(f'the zero-Doppler times lie up to {zd:.2f} s from the middle pulse, beyond the pulses: the track '
                     f'(degree {track.deg}) is extrapolated there')
    if velocity == 'scene':
        edges = [(0, nr)]
    else:
        if block is not None:
            wc = int(block)
        else:
            hmax = 10 ** ((target_db - 10 * np.log10(var)) / 20) / (np.pi / (2 * lam) * abs(grad) / rc * Tap * Tap) \
                if grad != 0 else np.inf
            wc = int(np.floor(2 * hmax / dR)) if np.isfinite(hmax) else nr
        wc = max(MIN_BLOCK, min(nr, wc))
        nb = int(np.ceil(nr / wc))
        wc = int(np.ceil(nr / nb))
        edges = [(c, min(nr, c + wc)) for c in range(0, nr, wc)]
    blocks, worst = [], -np.inf
    r_ref0 = p.r0
    centers = np.array([rs + (c0 + c1 - 1) / 2 * dR for c0, c1 in edges]) if velocity == 'block' else np.array([r_ref0])
    lo_r = np.array([rs + c0 * dR for c0, _ in edges])
    hi_r = np.array([rs + (c1 - 1) * dR for _, c1 in edges])
    fc_ = fit(centers)
    flo, fhi = fit(lo_r, fc_['v']), fit(hi_r, fc_['v'])          # the edges' apexes under the block's velocity
    far = np.ceil((fhi['rmax'] - hi_r) / dR).astype(int)
    nin = max(c1 - c0 for c0, c1 in edges) + 2 * (guard + taper) + int(far.max())
    for k, (c0, c1) in enumerate(edges):
        v, rref = float(fc_['v'][k]), float(fc_['r'][k])
        e_off = float(fc_['e0'][k] - fc_['eta_c'][k])
        roff = rref - float(centers[k])
        # the apex's departure from the true zero-Doppler time across the block: one slope per block
        eo_lo, eo_hi = flo['e0'][k] - flo['eta_c'][k], fhi['e0'][k] - fhi['eta_c'][k]
        sig = float((eo_hi - eo_lo) / (hi_r[k] - lo_r[k])) if hi_r[k] > lo_r[k] else 0.0
        # and of the fitted range from the true one (a fraction of a millimeter across a block, but tenths of a
        # radian of the carrier at 2 degrees of squint). Under the block's velocity the fitted range departs by
        # (V^2 - V_b^2) (tau^2 + <t^2>) / (2 r), tau the time from the aperture to the apex: the tau^2 part is the
        # geometry's and is kept; the <t^2> part depends on how the image weights the aperture (window, antenna,
        # the scene), is left out, and with the window's weights alone made a distributed scene 1 dB worse
        ro = []
        for f_, r_e in ((flo, lo_r[k]), (fhi, hi_r[k])):
            ro.append(f_['r'][k] - r_e - grad * (r_e - centers[k]) * f_['mt2'][k] / (2 * r_e))
        rsig = float((ro[1] - ro[0]) / (hi_r[k] - lo_r[k])) if hi_r[k] > lo_r[k] else 0.0
        sq = float(np.arcsin(np.clip(Vs * sin_s / v, -1, 1)))
        dt = float(r_ref0 * tq - rref * np.tan(sq) / v + e_off)
        hw = max(abs(centers[k] - lo_r[k]), abs(hi_r[k] - centers[k]))
        err = float(model_error_db(lam, grad, centers[k], Tap, hw, var)) if grad != 0 else -np.inf
        worst = max(worst, err)
        j0, ni, tp = (0, nr, 0) if velocity == 'scene' else (c0 - guard - taper, nin, taper)   # one pass: the data
        blocks.append(Block(v=v, r_ref=rref, sq=sq, La=p.La * v / Vs, jin0=j0, nin=ni, c0=c0, nc=c1 - c0, tl=tp, tr=tp,
                            roff=roff, dt=dt, sig=sig, rsig=rsig, rb=float(centers[k]) + roff,
                            info=dict(columns=(c0, c1), v=v, r_ref=rref, e_off_s=e_off, r_off_m=roff, sig_s_per_m=sig,
                                      rsig=rsig, predicted_error_db=err)))
    rows_eta = p.eta0 + r_ref0 * tq + np.arange(na) / p.prf
    if velocity == 'block':
        w0 = edges[0][1] - edges[0][0]
        notes.append(f'{algorithm}: one effective velocity per range block (the default for orbital data): {len(blocks)} '
                     f'blocks of {w0} columns ({w0 * dR:.0f} m of slant range), '
                     f'{min(b.v for b in blocks):.3f} to {max(b.v for b in blocks):.3f} m/s; predicted error at the '
                     f'block edges {worst:.1f} dB (quadratic-phase model: d(V^2)/dr {grad:.4g} m/s^2, aperture '
                     f'{Tap:.3f} s)')
    else:
        notes.append(f'{algorithm}: one effective velocity ({blocks[0].v:.3f} m/s) fitted at {r_ref0:.1f} m; predicted '
                     f'error at the swath edges {worst:.1f} dB (quadratic-phase model); velocity="block" keeps it at '
                     f'{target_db:.0f} dB')
    return dict(blocks=blocks, eta=rows_eta, r=r_cols, track=track, notes=notes, predicted_error_db=worst,
                velocity_gradient=grad, aperture_s=Tap, side=side, height=height)


def compress(data, p, rwin, backend, cdt):
    """Range compression (stripmap.range_compress: the matched filter and the window W_r(f / (B / 2))) of raw
    echoes on the resolved backend, on the same fast-time grid. -> NumPy array."""
    from .stripmap import matched_filter, window
    na, nr = data.shape
    n = _fast(nr + _ntp(p))
    f = np.fft.fftfreq(n, 1 / p.fs)
    H = (matched_filter(p, n) * window(rwin)(f / (p.B / 2))).astype(cdt)
    b = resolve(backend)
    if b == 'cuda':
        import cupy as cp
        import cupyx.scipy.fft as cf
        out = np.empty((na, nr), cdt)
        rows = max(1, int((512 << 20) // (n * np.dtype(cdt).itemsize * 2)))
        Hd = cp.asarray(H)
        for r0 in range(0, na, rows):
            x = cp.asarray(np.asarray(data[r0:r0 + rows]).astype(cdt))
            out[r0:r0 + rows] = cp.asnumpy(cf.ifft(cf.fft(x, n, axis=1) * Hd, axis=1)[:, :nr])
        return out
    if b in ('jax', 'tpu'):
        import jax
        import jax.numpy as jnp
        dev = jax.devices('tpu')[0] if b == 'tpu' else None
        if cdt == np.complex128 and (b == 'tpu' or jax.devices()[0].platform == 'tpu'):
            dev = jax.devices('cpu')[0]                  # no complex128 FFT on a TPU
        import contextlib
        with (jax.default_device(dev) if dev is not None else contextlib.nullcontext()), _jax_x64(cdt == np.complex128):
            X = jnp.fft.fft(jnp.asarray(np.asarray(data).astype(cdt)), n, axis=1) * jnp.asarray(H)
            return np.asarray(jnp.fft.ifft(X, axis=1)[:, :nr])
    import scipy.fft as sf
    from .exact import _threads
    out = np.empty((na, nr), cdt)
    rows = max(1, int((512 << 20) // (n * np.dtype(cdt).itemsize * 2)))
    for r0 in range(0, na, rows):
        X = sf.fft(np.asarray(data[r0:r0 + rows]).astype(cdt), n, axis=1, workers=_threads())
        X *= H
        out[r0:r0 + rows] = sf.ifft(X, axis=1, workers=_threads(), overwrite_x=True)[:, :nr]
    return out
