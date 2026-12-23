"""Stripmap SAR on a straight, constant-velocity track: a point-target simulator of raw echoes, range compression,
the range-Doppler algorithm (RDA), omega-k with exact Stolt interpolation, and time-domain backprojection as the
float64 reference; and omega-k or RDA along an orbit with an effective velocity per block of slant range
(focus_orbit).

    from fastsar import stripmap as sm
    p = sm.make_params(squint_deg=5.0)
    raw = sm.simulate(p, targets)                        # [pulses, fast-time samples] complex128
    img, r, x = sm.focus_stripmap(raw, p, algorithm='omegak', awin='taylor', rwin='taylor')

Geometry. The platform moves along x at speed v; pulse p leaves at slow time eta_p = eta0 + p/prf from x = v eta_p. A
target is given by its zero-Doppler coordinates (x_n, r_n), the along-track position and slant range at closest
approach, so R_n(eta) = sqrt(r_n^2 + (v eta - x_n)^2). The look angle theta is measured from zero Doppler, positive
forward: sin(theta) = (x_n - v eta)/R, and the Doppler frequency is f = 2 v sin(theta)/lambda, so forward squint gives
a positive Doppler centroid f_dc = 2 v sin(theta_s)/lambda.

Signal. The transmitted pulse is the up-chirp exp(+j pi Kr t^2), |t| <= Tp/2, Kr = B/Tp > 0, and the echo is
demodulated with exp(-j 2 pi fc t), so fast-time sample tau_k = t0 + k/fs of pulse p holds
    sum_n amp_n G(u) exp(j pi Kr (tau_k - 2R/c)^2) exp(-j 4 pi R/lambda)    for |tau_k - 2R/c| <= Tp/2,
with t0 the near-range start time and G the two-way amplitude pattern of an antenna of length La steered to the
squint: u = La (sin(theta) - sin(theta_s))/lambda, G = sinc(u)^2 ('sinc2') or exp(-ln 2 (u/0.443)^2) ('gauss'), both
with the one-way 3 dB beamwidth 0.886 lambda/La. Since f - f_dc = 2 v u/La exactly, u is also the normalized Doppler.
FFTs use exp(-j 2 pi f t).

Images are on the zero-Doppler grid: column k at slant range r_k = c t0/2 + k c/(2 fs), row i at zero-Doppler time
eta0 + r_ref tan(theta_s)/v + i/prf (x = v eta). The azimuth processing is circular over the pulses (no padding), so
rows within half an aperture of either end are incomplete. Every algorithm images a target at (x_n, r_n) with phase
arg(amp_n) and the complex scale of backprojection,
    I(x, r) = sum_p W_a(u_p/umax) s_rc(2 R_p/c, eta_p) exp(+j 4 pi R_p/lambda),
where s_rc is the range-compressed echo (matched filter normalized to unit peak gain, range window W_r over |f| <= B/2)
and W_a the azimuth window over the processed band |u| <= umax (default 1: the main lobe of the sinc^2 pattern). The
frequency-domain algorithms apply W_a in the two-dimensional spectrum as a function of the look angle,
sin(theta) = c f_eta/(2 v (fc + f_tau)), which is the stationary-phase counterpart of backprojection's per-pulse
weight, together with the stationary-phase factor prf sqrt(c r/(2 (fc + f_tau) v^2 cos^3(theta))) exp(j pi/4), so
the three can be compared sample by sample. What remains between them comes mostly from the band edge, cut on pulses
in backprojection and on Doppler bins in the frequency domain: -60 to -65 dB where the weighting falls to zero there
(sinc^2 pattern, umax = 1) and -44 dB for a Gaussian pattern cut at -31 dB.

Backends and precision. omegak and rda run on 'cpu' (C++ kernels with OpenMP), 'cuda' (CuPy), 'jax' or 'tpu'
(backend=, default 'auto'), in float32 (default) or float64 (dtype=). Phases (4 pi r fc/c reaches 10^8 rad) and
interpolation positions are split: what depends on one axis comes from the host in float64, modulo one cycle, and
the device computes small two-axis remainders, written without cancellation, in double on 'cpu' and 'cuda' (and by
JAX on a CPU or for dtype='float64') and in float32 with exact phase ramps by JAX on a GPU or TPU
(docs/precision.md).
"""
import contextlib
from dataclasses import dataclass

import numpy as np
from . import _warnings

__all__ = ['StripParams', 'make_params', 'pattern', 'simulate', 'window', 'matched_filter', 'range_compress',
           'doppler', 'axes', 'omegak', 'rda', 'backproject', 'focus_stripmap', 'focus_orbit', 'irf_width',
           'resolution']

C = 299792458.0
_U3 = 0.4429                    # sinc(u)^2 = 1/2: one-way 3 dB point of a uniform aperture


@dataclass
class StripParams:
    """A straight-track stripmap collection's parameters (make_params builds them; the fields' comments give their
    units), with the derived quantities as properties."""
    fc: float           # carrier (Hz)
    B: float            # chirp bandwidth (Hz)
    Tp: float           # pulse length (s)
    fs: float           # complex sampling rate (Hz)
    prf: float          # Hz
    v: float            # platform speed (m/s)
    r0: float           # zero-Doppler slant range of the swath center (m)
    La: float           # antenna length (m)
    squint: float       # rad, positive forward
    na: int             # pulses
    nr: int             # fast-time samples
    t0: float           # fast time of sample 0 (s)
    eta0: float         # slow time of pulse 0 (s)
    pattern: str = 'sinc2'
    extent: float = 1.0  # simulated |u|

    @property
    def lam(self):
        return C / self.fc

    @property
    def Kr(self):
        return self.B / self.Tp

    @property
    def beamwidth(self):
        """One-way 3 dB azimuth beamwidth (rad)."""
        return 2 * _U3 * self.lam / self.La

    @property
    def fdc(self):
        return 2 * self.v * np.sin(self.squint) / self.lam

    @property
    def eta(self):
        return self.eta0 + np.arange(self.na) / self.prf

    @property
    def tau(self):
        return self.t0 + np.arange(self.nr) / self.fs


def make_params(*, fc=9.6e9, B=100e6, Tp=2e-6, fs=125e6, prf=650.0, v=200.0, r0=5e3, La=1.5, beamwidth_deg=None,
                squint_deg=0.0, swath=200.0, na=1024, pattern='sinc2', extent=None):
    """Airborne X-band defaults: nominal resolution c/(2B) = 1.5 m in range and La/2 = 0.75 m in azimuth; the PRF
    exceeds the Doppler bandwidth of the pattern's main lobe, 4 v/La = 533 Hz. The fast-time window covers zero-Doppler
    ranges r0 +- swath/2 over the simulated beam, pulse na/2 sees the swath center at beam center, and beamwidth_deg
    (one-way 3 dB), when given, sets La = 0.886 lambda/beamwidth. extent: simulated |u|, by default the main lobe of
    the sinc^2 pattern (up to its first null, so the cut is smooth) or 1.6 for the Gaussian one (-69 dB)."""
    lam = C / fc
    if beamwidth_deg is not None:
        La = 2 * _U3 * lam / np.deg2rad(beamwidth_deg)
    if extent is None:
        extent = 1.0 if pattern == 'sinc2' else 1.6
    sq = np.deg2rad(squint_deg)
    s = np.sin(sq) + np.array([-1.0, 1.0]) * extent * lam / La
    cmin = np.sqrt(1 - s ** 2).min()
    cmax = 1.0 if s[0] < 0 < s[1] else np.sqrt(1 - s ** 2).max()
    t0 = 2 * (r0 - swath / 2) / (C * cmax) - Tp / 2
    t1 = 2 * (r0 + swath / 2) / (C * cmin) + Tp / 2
    nr = 32 * int(np.ceil((t1 - t0) * fs / 32))
    eta0 = -r0 * np.tan(sq) / v - (na // 2) / prf
    return StripParams(fc, B, Tp, fs, prf, v, r0, La, sq, na, nr, t0, eta0, pattern, extent)


def pattern(p, u):
    """Two-way amplitude pattern at normalized Doppler u."""
    u = np.asarray(u, np.float64)
    if p.pattern == 'sinc2':
        return np.sinc(u) ** 2
    if p.pattern == 'gauss':
        return np.exp(-np.log(2) * (u / _U3) ** 2)
    raise ValueError(f'unknown pattern {p.pattern!r}')


def simulate(p, targets, amp=None):
    """Raw echoes [na, nr] complex128 of point targets [n, 2] = (x_n, r_n), computed per target in the time domain."""
    targets = np.atleast_2d(np.asarray(targets, np.float64))
    amp = np.ones(len(targets), np.complex128) if amp is None else np.asarray(amp, np.complex128)
    eta, tau = p.eta, p.tau
    out = np.zeros((p.na, p.nr), np.complex128)
    for (x, r), a in zip(targets, amp):
        dx = x - p.v * eta
        R = np.sqrt(r * r + dx * dx)
        u = p.La * (dx / R - np.sin(p.squint)) / p.lam
        on = np.abs(u) <= p.extent
        d = tau[None, :] - 2 * R[on, None] / C
        out[on] += np.where(np.abs(d) <= p.Tp / 2, (a * pattern(p, u[on]))[:, None]
                            * np.exp(1j * (np.pi * p.Kr * d * d - 4 * np.pi * R[on, None] / p.lam)), 0)
    return out


# ------------------------------------------------------------------ windows and filters

def _taylor_coefficients(sll=35.0, nbar=4):
    """(m, F_m) of the Taylor window 1 + 2 sum F_m cos(pi m t), m = 1 .. nbar - 1 (not normalized)."""
    A = np.arccosh(10 ** (sll / 20)) / np.pi
    s2 = nbar ** 2 / (A ** 2 + (nbar - 0.5) ** 2)
    ma = np.arange(1, nbar)
    F = np.array([(-1) ** (m + 1) * np.prod(1 - m * m / s2 / (A ** 2 + (ma - 0.5) ** 2))
                  / (2 * np.prod([1 - m * m / (n * n) for n in ma if n != m])) for m in ma])
    return ma, F


def _taylor_fn(sll=35.0, nbar=4):
    ma, F = _taylor_coefficients(sll, nbar)

    def w(t):
        return 1 + 2 * np.sum(F[:, None] * np.cos(np.pi * ma[:, None] * np.ravel(t)[None]), 0).reshape(np.shape(t))
    return lambda t: w(t) / w(0.0)


def window(spec):
    """Window as a function of t in [-1, 1] (zero outside): None, 'taylor' (35 dB, nbar 4), ('taylor', sll, nbar),
    'hann', 'kaiser' (beta 2.5), ('kaiser', beta), or a callable."""
    if spec is None or spec == 'none':
        fn = lambda t: np.ones_like(t)
    elif callable(spec):
        fn = spec
    else:
        name, *arg = (spec,) if isinstance(spec, str) else spec
        if name == 'taylor':
            fn = _taylor_fn(*arg)
        elif name == 'hann':
            fn = lambda t: 0.5 * (1 + np.cos(np.pi * np.clip(t, -1, 1)))
        elif name == 'kaiser':
            beta = arg[0] if arg else 2.5
            fn = lambda t: np.i0(beta * np.sqrt(np.clip(1 - t * t, 0, 1))) / np.i0(beta)
        else:
            raise ValueError(f'unknown window {spec!r}')
    return lambda t: np.where(np.abs(t) <= 1, fn(np.clip(np.asarray(t, np.float64), -1, 1)), 0.0)


def _echoes(data):
    """data as an array of echoes: complex samples, or a TypeError as form_image's (real samples were focused as the real part
    of a signal, with a mirrored second image)."""
    if not hasattr(data, 'dtype'):
        data = np.asarray(data)
    if data.dtype.kind != 'c':
        raise TypeError(f'echoes must be complex (complex64 or complex128), got {data.dtype}: an I/Q pair interleaved along the last '
                        'axis is data[..., 0] + 1j * data[..., 1]')
    return data


def _range_window(compressed, rwin):
    """The range window a focuser applies: rwin, or None for range-compressed data, where the window belongs to the
    compression already done; a window given there is warned about."""
    if not compressed or rwin is None or (isinstance(rwin, str) and rwin == 'none'):
        return None if compressed else rwin
    from . import _warnings
    _warnings.warn(f'rwin={rwin!r} is not applied to range-compressed data (compressed=True): the image has the range sidelobes of '
                   'the compression that was done. Pass the raw echoes with rwin, or compress them with '
                   'stripmap.range_compress(raw, p, rwin=...) first')
    return None


def _ntp(p):
    return int(np.floor(p.Tp / 2 * p.fs)) * 2 + 1


def _fast(n):
    from scipy.fft import next_fast_len
    return next_fast_len(int(n))


def matched_filter(p, n):
    """Range matched filter on the n-point FFT grid: conj(FFT(replica centered at t = 0)), unit peak gain."""
    m = np.arange(_ntp(p)) - _ntp(p) // 2
    t = m / p.fs
    rep = np.zeros(n, np.complex128)
    rep[m % n] = np.exp(1j * np.pi * p.Kr * t * t)
    return np.conj(np.fft.fft(rep)) / _ntp(p)


def range_compress(raw, p, rwin=None, dtype='float32'):
    """Matched filter and range window W_r(f/(B/2)) in the frequency domain; same fast-time grid as raw. Runs in JAX on its
    default device, whatever backend the focuser takes."""
    raw = _echoes(raw)
    import jax.numpy as jnp
    cdt = np.complex128 if dtype == 'float64' else np.complex64
    n = _fast(raw.shape[1] + _ntp(p))
    f = np.fft.fftfreq(n, 1 / p.fs)
    H = matched_filter(p, n) * window(rwin)(f / (p.B / 2))
    with _x64(dtype):
        X = jnp.fft.fft(jnp.asarray(np.asarray(raw).astype(cdt)), n, axis=1) * jnp.asarray(H.astype(cdt))
        return np.asarray(jnp.fft.ifft(X, axis=1)[:, :raw.shape[1]])


def doppler(p, n):
    """Unwrapped Doppler frequencies of an n-point azimuth FFT: within prf/2 of the centroid."""
    f = np.fft.fftfreq(n, 1 / p.prf)
    return p.fdc + np.mod(f - p.fdc + p.prf / 2, p.prf) - p.prf / 2


def axes(p, r_ref=None, nr=None, na=None):
    """Zero-Doppler slant range of each column and along-track position of each row (x = v eta)."""
    r_ref = p.r0 if r_ref is None else r_ref
    r = C * p.t0 / 2 + np.arange(p.nr if nr is None else nr) * C / (2 * p.fs)
    x = p.v * (p.eta0 + r_ref * np.tan(p.squint) / p.v) + np.arange(p.na if na is None else na) * p.v / p.prf
    return r, x


# ------------------------------------------------------------------ JAX

def _x64(dtype):
    """Context for the JAX steps at dtype: float64 enables x64 and, on a TPU (which has no complex128 FFT), runs
    the steps on the host CPU."""
    if dtype == 'float64':
        import jax
        stack = contextlib.ExitStack()
        if hasattr(jax, 'enable_x64'):
            stack.enter_context(jax.enable_x64(True))
        else:
            from jax.experimental import enable_x64
            stack.enter_context(enable_x64())
        if jax.default_backend() == 'tpu':
            stack.enter_context(jax.default_device(jax.devices('cpu')[0]))
        return stack
    if dtype != 'float32':
        raise ValueError("dtype: 'float32' or 'float64'")
    return contextlib.nullcontext()


# ------------------------------------------------------------------ algorithms


def _straight(data, p, algorithm, r_ref, kw):
    from . import _wk
    data = _echoes(data)
    na, nr = np.shape(data)
    r_ref = p.r0 if r_ref is None else r_ref
    blk = _wk.Block(v=p.v, r_ref=r_ref, sq=p.squint, La=p.La, jin0=0, nin=nr, c0=0, nc=nr)
    img = _wk.run(data, p, [blk], algorithm, nr, **kw)
    r, x = axes(p, r_ref, nr, na)
    return img, r, x


def omegak(data, p, *, compressed=False, rwin=None, awin=None, umax=1.0, r_ref=None, dtype='float32', taps=16,
           backend='auto'):
    """Omega-k: 2-D FFT, matched filter and bulk compression at r_ref with the exact 2-D phase
    4 pi r_ref sqrt((fc + f_tau)^2 - (c f_eta/2v)^2)/c, Stolt interpolation along range frequency onto
    fc + f' = sqrt((fc + f_tau)^2 - (c f_eta/2v)^2) (Kaiser-windowed sinc on a twice-oversampled spectrum, the
    output band of each Doppler row demodulated by fc cos(theta)), then the windows and the Jacobian at the mapped
    frequency, and the 2-D inverse FFT. From raw echoes the range window is applied after the mapping, on a smooth
    spectrum; from range-compressed input the window's band edge is interpolated as it stands.
    backend: 'auto' (default: tpu, else cuda, else cpu, as form_image), 'cpu', 'cuda', 'jax' (any device JAX has)
    or 'tpu' (Precision in the module docstring). -> (image [na, nr], r, x)."""
    rwin = _range_window(compressed, rwin)
    kw = dict(compressed=compressed, rwin=rwin, awin=awin, umax=umax, src=False, dtype=dtype, taps=taps, backend=backend)
    return _straight(data, p, 'omegak', r_ref, kw)


def rda(data, p, *, compressed=False, rwin=None, awin=None, umax=1.0, r_ref=None, src=True, dtype='float32', taps=16,
        backend='auto'):
    """Range-Doppler algorithm: 2-D FFT, matched filter, windows and stationary-phase amplitude (as in omega-k),
    optional secondary range compression exp(-j pi f_tau^2/Ksrc) with Ksrc = 2 v^2 fc^3 D^3/(c r_ref f_eta^2) and
    D = cos(theta) = sqrt(1 - (c f_eta/2 v fc)^2), range IFFT to twice the sampling rate, RCMC by Kaiser-windowed
    sinc interpolation of each Doppler row at the exact migration r/D (r the output column's range), azimuth matched
    filter exp(+j 4 pi fc D r/c), azimuth IFFT. backend: as omegak. -> (image [na, nr], r, x)."""
    rwin = _range_window(compressed, rwin)
    kw = dict(compressed=compressed, rwin=rwin, awin=awin, umax=umax, src=src, dtype=dtype, taps=taps, backend=backend)
    return _straight(data, p, 'rda', r_ref, kw)


def backproject(data, p, x, r, *, compressed=False, rwin=None, awin=None, umax=1.0, up=16, taps=8):
    """Exact time-domain backprojection in float64 (numpy) at zero-Doppler points (x, r) (any equal shapes). Each
    pulse's range-compressed echo is upsampled by FFT zero padding (by `up`) and read with a Kaiser-windowed sinc,
    which reproduces the band-limited signal to about -120 dB."""
    data = np.asarray(_echoes(data))
    x, r = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(r, np.float64))
    shape, x, r = x.shape, x.ravel(), r.ravel()
    na, nr = data.shape
    n = _fast(nr + _ntp(p))
    f = np.fft.fftfreq(n, 1 / p.fs)
    X = np.fft.fft(np.asarray(data, np.complex128), n, axis=1)
    rwin = _range_window(compressed, rwin)
    if not compressed:
        X *= matched_filter(p, n) * window(rwin)(f / (p.B / 2))
    wa = window(awin)
    h = taps // 2
    k = np.arange(-h + 1, h + 1)
    out = np.zeros(x.size, np.complex128)
    for i, eta in enumerate(p.eta):
        dx = x - p.v * eta
        R = np.sqrt(r * r + dx * dx)
        u = p.La * (dx / R - np.sin(p.squint)) / p.lam
        m = np.abs(u) <= umax
        if not m.any():
            continue
        s = np.fft.ifft(np.concatenate([X[i, :n // 2], np.zeros(n * (up - 1)), X[i, n // 2:]])) * up
        pos = (2 * R[m] / C - p.t0) * up * p.fs
        i0 = np.floor(pos)
        d = (pos - i0)[:, None] - k[None]
        w = np.sinc(d) * np.i0(2.2 * h * np.sqrt(np.clip(1 - (d / h) ** 2, 0, 1))) / np.i0(2.2 * h)
        val = np.sum(s[(i0.astype(np.int64)[:, None] + k[None]) % s.size] * w, 1)
        out[m] += wa(u[m] / umax) * val * np.exp(1j * 4 * np.pi * R[m] / p.lam)
    return out.reshape(shape)


def focus_orbit(data, p, ant, *, algorithm='omegak', compressed=False, rwin=None, awin=None, umax=1.0,
                velocity='block', target_db=-70.0, block=None, height=0.0, src=True, dtype='float32', taps=16,
                backend='auto'):
    """Omega-k or RDA ('omegak', 'rda') of a stripmap collected along a curved track such as an orbit, with an
    effective straight track (speed, reference range and squint of a hyperbola fitted to the true range history)
    per block of slant range.

    data [na, nr]: echoes, raw or range compressed (compressed=True), on the fast-time grid of p. p: a StripParams
    for the radar and the timing: fc, B, Tp, fs, prf, La (the processed band is |u| <= umax, u = La (sin(theta) -
    sin(squint)) / lambda), squint (the beam's, from the velocity), na, nr, t0, eta0 (pulse i leaves at eta0 + i / prf)
    and r0, the slant range of the scene's reference; p.v is not used. ant [na, 3]: the antenna phase center of each
    pulse in a local Earth-fixed frame (meters, z up, the scene near the origin, as io.read_cphd gives it), so that
    Earth rotation is part of the track. The image surface is the plane z = height.

    velocity 'block' (default): the swath is cut into blocks of columns, each focused with the effective velocity
    fitted at its center. Their width keeps the quadratic-phase error of one velocity, predicted from the fitted
    velocities' gradient and the aperture, at target_db at a block's edges (-70 dB: about the straight-track
    algorithms' own level; -60 dB halves the blocks' count of extra columns); block= sets the width in columns
    instead. 'scene': one velocity fitted at p.r0 for the whole swath (FastSAR 0.5's single pass, whose error grows
    as the square of the aperture and linearly with the distance in range from p.r0; the note gives the prediction).
    Each block's image is moved onto one grid (linear phases in its spectrum): row i at the true zero-Doppler time
    eta[i] = eta0 + r0 tan(squint) / |V| + i / prf, column j at the slant range r[j] = c t0 / 2 + j c / (2 fs); the
    small difference between each block's fitted hyperbola and the orbit there (apex time, range, and the apex time's
    drift across the block) is removed. Raw echoes are range compressed first (matched filter and rwin).

    Other keywords as omegak and rda. -> dict(image [na, nr], eta [na], r [nr], points (function of row and column
    indices, broadcast, -> the pixels' points [..., 3] of the local frame on the plane), velocity, blocks (per block:
    columns, v, r_ref, e_off_s, r_off_m, sig_s_per_m, predicted_error_db), predicted_error_db (the model's worst),
    velocity_gradient (d(V^2)/dr, m/s^2), aperture_s, track_residual_m (of the polynomial fit of ant: the lowest
    degree from 3 to 7 within 10 nanometers), notes). predicted_error_db is the velocity model's error alone. It does
    not hold where track_residual_m is above a hundredth of a wavelength, which a FastSARWarning and a note then say:
    usually the pulses are not evenly spaced in time (some Capella files change their pulse interval within the
    collection), and the echoes and ant must be resampled to even times first."""
    from . import _wk
    if algorithm not in ('omegak', 'rda'):
        raise ValueError("algorithm must be 'omegak' or 'rda'")
    data = np.asarray(_echoes(data))
    if data.shape != (p.na, p.nr):
        raise ValueError(f'data must be [p.na, p.nr] = [{p.na}, {p.nr}], got {data.shape}')
    plan = _wk.orbit_plan(p, ant, algorithm=algorithm, velocity=velocity, target_db=target_db, block=block,
                          height=height, awin=awin, umax=umax)
    cdt = np.complex128 if dtype == 'float64' else np.complex64
    rwin = _range_window(compressed, rwin)
    if not compressed:
        data = _wk.compress(data, p, rwin, backend, cdt)
    # the echoes are band limited now: the range band is not cut again at B / 2 (a cut at the data's own band edge
    # does not commute with cutting the swath into blocks; measured on simulated targets, against float64
    # backprojection, blocks of 64 columns lost up to 15 dB with it and none without)
    from dataclasses import replace
    img = _wk.run(data, replace(p, B=np.inf), plan['blocks'], algorithm, p.nr, compressed=True, rwin=None, awin=awin,
                  umax=umax, src=src, dtype=dtype, taps=taps, backend=backend)
    eta, r, track, side = plan['eta'], plan['r'], plan['track'], plan['side']

    def points(rows, cols):
        rows, cols = np.broadcast_arrays(np.asarray(rows), np.asarray(cols))
        return track.zero_doppler_point(eta[rows], r[cols], height, side)
    return dict(image=img, eta=eta, r=r, points=points, velocity=velocity, blocks=[b.info for b in plan['blocks']],
                predicted_error_db=plan['predicted_error_db'], velocity_gradient=plan['velocity_gradient'],
                aperture_s=plan['aperture_s'], track_residual_m=track.fit_residual_m, notes=plan['notes'])


def focus_stripmap(data, p, algorithm='omegak', *, compressed=False, rows=None, cols=None, **kw):
    """Focus raw echoes (or range-compressed ones, compressed=True) [na, nr] with 'omegak', 'rda' or 'bp'.
    -> (complex image [rows, columns], slant range of each column (m), along-track position of each row (m)).
    Keywords: rwin, awin (see window), umax, r_ref, dtype, taps, backend; src for RDA. For 'bp', rows and cols
    (index arrays into the full grid) restrict the output, which otherwise covers all na x nr points; it runs in
    float64 NumPy whatever the backend."""
    if algorithm == 'omegak':
        return omegak(data, p, compressed=compressed, **kw)
    if algorithm == 'rda':
        return rda(data, p, compressed=compressed, **kw)
    if algorithm != 'bp':
        raise ValueError("algorithm must be 'omegak', 'rda' or 'bp'")
    r, x = axes(p, kw.pop('r_ref', None), data.shape[1], data.shape[0])
    kw.pop('dtype', None)
    kw.pop('backend', None)
    r = r if cols is None else r[cols]
    x = x if rows is None else x[rows]
    return backproject(data, p, x[:, None], r[None, :], compressed=compressed, **kw), r, x


# ------------------------------------------------------------------ theory

def irf_width(w, n=4096, pad=64):
    """3 dB width of |integral of w(t) exp(j 2 pi t y) dt| over t in [-1/2, 1/2], in units of y."""
    t = (np.arange(n) - (n - 1) / 2) / n
    P = np.abs(np.fft.fft(w(t), n * pad)) ** 2
    P = np.fft.fftshift(P) / P.max()
    c = int(np.argmax(P))
    hi = c + np.argmax(P[c:] < 0.5)
    lo = c - np.argmax(P[c::-1] < 0.5)
    yr = hi - 1 + (P[hi - 1] - 0.5) / (P[hi - 1] - P[hi])
    yl = lo + 1 - (P[lo + 1] - 0.5) / (P[lo + 1] - P[lo])
    return (yr - yl) / pad


def resolution(p, rwin=None, awin=None, umax=1.0):
    """Expected 3 dB resolution (m): slant range c/(2B) times the range window's broadening, and along-track
    (La/2)/umax times the broadening of the antenna pattern times the azimuth window over |u| <= umax (Doppler
    f - f_dc = 2 v u/La). Both are for the principal axes; a squinted zero-Doppler image is sheared."""
    rw, aw = window(rwin), window(awin)
    rho_r = C / (2 * p.B) * irf_width(lambda t: rw(2 * t))
    rho_a = p.La / (4 * umax) * irf_width(lambda t: aw(2 * t) * pattern(p, 2 * t * umax))
    return rho_r, rho_a
