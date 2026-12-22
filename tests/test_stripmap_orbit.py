"""stripmap.focus_orbit on a simulated orbit: a Capella-like X-band stripmap (9.65 GHz, 50 MHz, PRF 10,124 Hz, 644 km
slant range) on a circular Keplerian orbit at 525 km over a non-rotating sphere, point targets at slant-range offsets
of -2.5, 0, 1.2 and 2.5 km from the scene center, all at zero-Doppler time 0, a sinc^2 antenna of 4 m and Hann
over the processed band 0.012 in the sine of the look angle (1.1 s of aperture). The echoes are range compressed and
exactly band limited, with a Hann window over the band (smooth at the band edge: omega-k's Stolt map interpolates
a window's step there as it stands, about -57 dB on these point targets with a 35 dB Taylor window). Each target's 32 by 32 pixel patch is compared with a float64
backprojection of the same echoes at the pixels' points (focus_orbit's geolocation): one effective velocity per range
block keeps every target at the straight-track level; one velocity for the scene fails away from its fit point as
the quadratic-phase model predicts. Also: the backends give the same image."""
import time

import numpy as np
import pytest

from fastsar import stripmap as sm

C = 299792458.0
GM = 3.986004418e14
FC, B, PRF, D, LA_PHYS = 9.65e9, 50e6, 10124.19, 0.012, 4.0
R0, RS, RE = 644035.2, 6896392.2, 6370169.1
LAM = C / FC
OFFSETS = (-2500.0, 0.0, 1200.0, 2500.0)
HP = 16                                                          # patch half-size (pixels)


class Orbit:
    """S(eta) = E + Rs (cos(W eta) u + sin(W eta) x): the scene center O at the origin on the ground (z up), x along
    the track at O's zero-Doppler time 0."""

    def __init__(self):
        cg = (RS * RS + RE * RE - R0 * R0) / (2 * RS * RE)
        g = np.arccos(cg)
        self.u = np.array([0.0, -np.sin(g), np.cos(g)])
        self.E = np.array([0.0, 0.0, -RE])
        self.W = np.sqrt(GM / RS ** 3)

    def pos(self, eta):
        a = self.W * np.asarray(eta, np.float64)[..., None]
        return self.E + RS * (np.cos(a) * self.u + np.sin(a) * np.array([1.0, 0, 0]))

    def vel(self, eta):
        a = self.W * np.asarray(eta, np.float64)[..., None]
        return RS * self.W * (-np.sin(a) * self.u + np.cos(a) * np.array([1.0, 0, 0]))

    def point(self, r):
        """The ground point at zero-Doppler time 0 and slant range r (in the plane x = 0)."""
        S = self.pos(0.0)
        return np.array([0.0, S[1] + np.sqrt(r * r - S[2] ** 2), 0.0])


def _range_window(n):
    return np.hanning(n)


def pulse_times(eta, step, at):
    """The times eta of an even train with its mean rate and its first pulse kept, the interval longer by step (s) from
    pulse at * P on."""
    if step == 0:
        return eta
    d = np.where(np.arange(len(eta) - 1) < int(at * len(eta)), 0.0, step)
    return eta + np.concatenate([[0.0], np.cumsum(d - d.mean())])


@pytest.fixture(scope='module')
def scene():
    return make_scene()


def make_scene(step=0.0, at=0.35):
    """step, at: pulse_times' (0: the even train that focus_orbit is given in p in any case)."""
    orb = Orbit()
    tg = np.array([orb.point(R0 + d) for d in OFFSETS])
    Vs = float(np.linalg.norm(orb.vel(0.0)))
    T = 1.2 * D * R0 / (Vs * 0.96)                               # the data's span of time per target, with margin
    P = int(sm._fast(int(np.ceil((T + 0.4) * PRF))))
    eta0 = -(P // 2) / PRF
    eta = eta0 + np.arange(P) / PRF
    eta_tx = pulse_times(eta, step, at)
    ant = orb.pos(eta_tx)
    vh = orb.vel(eta_tx)
    vh /= np.linalg.norm(vh, axis=1, keepdims=True)
    fs = 1.28 * B
    lo, hi = R0 + min(OFFSETS) - 300.0, R0 + max(OFFSETS) + 300.0
    N = int(sm._fast(int(np.ceil((hi - lo) * 2 * fs / C))))
    t0 = 2 * lo / C
    f = np.fft.fftfreq(N, 1 / fs)
    wr = np.where(np.abs(f) <= B / 2, np.interp(f, np.linspace(-B / 2, B / 2, 4097), _range_window(4097)), 0.0)
    amp = np.exp(2j * np.pi * np.array([0.1, 0.35, 0.6, 0.85]))
    data = np.empty((P, N), np.complex64)
    for p0 in range(0, P, 1024):
        sl = slice(p0, min(P, p0 + 1024))
        X = np.zeros((sl.stop - sl.start, N), np.complex128)
        for t, a in zip(tg, amp):
            w = t[None] - ant[sl]
            R = np.linalg.norm(w, axis=1)
            u = LA_PHYS * ((w * vh[sl]).sum(1) / R) / LAM
            G = np.where(np.abs(u) <= 1, np.sinc(u) ** 2, 0.0)
            X += (a * G * np.exp(-4j * np.pi * FC * R / C))[:, None] * np.exp(-2j * np.pi * f[None] * (2 * R[:, None] / C - t0))
        data[sl] = np.fft.ifft(X * wr[None], axis=1)
    # the band-limited pulse h(tau) = (1/N) sum_k W(f_k) exp(j 2 pi f_k tau), tabulated 256 times finer than the
    # sampling over +-64 samples, for the reference
    up = 256
    tau = np.arange(-64 * up, 64 * up + 1) / (up * fs)
    h = (wr[None, :] * np.exp(2j * np.pi * f[None, :] * tau[:, None])).sum(1) / N
    p = sm.StripParams(fc=FC, B=B, Tp=1e-12, fs=fs, prf=PRF, v=Vs, r0=R0, La=2 * LAM / D, squint=0.0, na=P, nr=N,
                       t0=t0, eta0=eta0)
    return dict(orb=orb, tg=tg, amp=amp, ant=ant, vh=vh, data=data, p=p, h=h, tau=tau, up=up)


def reference(sc, pts):
    """float64 backprojection of the simulated echoes at points pts [..., 3] with Hann over the processed band: the
    sum over pulses and targets of the band-limited pulse (cubic interpolation of its fine table) at the pixel's range
    difference, as focus_orbit's images are scaled."""
    p, ant, vh = sc['p'], sc['ant'], sc['vh']
    pts = pts.reshape(-1, 3)
    out = np.zeros(len(pts), np.complex128)
    fs, up = p.fs, sc['up']
    for p0 in range(0, p.na, 2048):
        sl = slice(p0, min(p.na, p0 + 2048))
        w = pts[None] - ant[sl][:, None]
        Rp = np.linalg.norm(w, axis=-1)
        u = ((w * vh[sl][:, None]).sum(-1) / Rp) / (D / 2)
        Wa = np.where(np.abs(u) <= 1, 0.5 * (1 + np.cos(np.pi * np.clip(u, -1, 1))), 0.0)
        s = np.zeros(Rp.shape, np.complex128)
        for t, a in zip(sc['tg'], sc['amp']):
            wt = t[None] - ant[sl]
            Rt = np.linalg.norm(wt, axis=1)
            ut = LA_PHYS * ((wt * vh[sl]).sum(1) / Rt) / LAM
            G = np.where(np.abs(ut) <= 1, np.sinc(ut) ** 2, 0.0)
            x = (2 * (Rp - Rt[:, None]) / C) * up * fs + (len(sc['tau']) - 1) / 2
            i = np.floor(x).astype(np.int64)
            fr = x - i
            ok = (i >= 1) & (i < len(sc['tau']) - 2)
            i = np.clip(i, 1, len(sc['tau']) - 3)
            hh = sc['h']
            c = [-fr * (fr - 1) * (fr - 2) / 6, (fr + 1) * (fr - 1) * (fr - 2) / 2, -(fr + 1) * fr * (fr - 2) / 2,
                 (fr + 1) * fr * (fr - 1) / 6]
            hv = sum(cc * hh[i + k - 1] for k, cc in enumerate(c)) * ok
            s += (a * G)[:, None] * hv * np.exp(4j * np.pi * FC * (Rp - Rt[:, None]) / C)
        out += (Wa * s).sum(0)
    return out


def patches(sc, res):
    """Each target's patch of res's image and its pixels' points: [(image patch, points)]."""
    p = sc['p']
    dR = C / (2 * p.fs)
    out = []
    for t in sc['tg']:
        # the target's true zero-Doppler time is 0 and its range |t - S(0)|
        rz = np.linalg.norm(t - sc['orb'].pos(0.0))
        i = int(round((0.0 - res['eta'][0]) * p.prf))
        j = int(round((rz - res['r'][0]) / dR))
        rows, cols = np.arange(i - HP, i + HP), np.arange(j - HP, j + HP)
        out.append((res['image'][np.ix_(rows, cols)], res['points'](rows[:, None], cols[None, :])))
    return out


def err_db(x, ref):
    x, ref = np.asarray(x, np.complex128).ravel(), np.asarray(ref, np.complex128).ravel()
    g = np.vdot(x, ref) / np.vdot(x, x).real
    return float(10 * np.log10(np.sum(np.abs(g * x - ref) ** 2) / np.sum(np.abs(ref) ** 2)))


@pytest.fixture(scope='module')
def refs(scene):
    res = sm.focus_orbit(scene['data'], scene['p'], scene['ant'], compressed=True, awin='hann', backend='cpu')
    return [reference(scene, pts) for _, pts in patches(scene, res)], res


@pytest.mark.parametrize('algorithm', ['omegak', 'rda'])
def test_orbit_block_velocity(scene, refs, algorithm):
    """velocity='block' (the default): every target at the straight-track level; velocity='scene': the error at the
    targets 1.2 and 2.5 km from the fit point within 1 dB of the quadratic-phase model's prediction."""
    ref, res0 = refs
    out = {}
    for vel in ('block', 'scene'):
        t = time.perf_counter()
        res = sm.focus_orbit(scene['data'], scene['p'], scene['ant'], algorithm=algorithm, compressed=True,
                             awin='hann', velocity=vel, backend='cpu')
        dt = time.perf_counter() - t
        # the same grid whatever the velocity
        assert np.array_equal(res['eta'], res0['eta']) and np.array_equal(res['r'], res0['r'])
        e = [err_db(img, r) for (img, _), r in zip(patches(scene, res), ref)]
        out[vel] = e
        print(f'\n{algorithm} velocity={vel}: {len(res["blocks"])} block(s), {dt:.2f} s; errors at '
              + ', '.join(f'{d:+.0f} m {x:.1f} dB' for d, x in zip(OFFSETS, e)) + '\n  ' + '\n  '.join(res['notes']))
    for d, x in zip(OFFSETS, out['block']):
        assert x < -60, (algorithm, d, x)
    # the scene's single velocity, fitted at 0 m: the model 20 log10(pi/(2 lambda) Omega^2 |dr| T^2) + 10 log10(var)
    # with var the variance of t^2 under the squared spectral weight, Hann times the antenna's sinc^2 as the analysis
    # has it (focus_orbit's plan, which does not know the antenna, leaves the pattern out: 3.5 dB more conservative)
    t = np.linspace(-1, 1, 20001)
    w = (0.5 * (1 + np.cos(np.pi * t)) * np.sinc((D / 2) / (LAM / LA_PHYS) * t) ** 2) ** 2
    w /= w.sum()
    var = np.sum(w * t ** 4) - np.sum(w * t ** 2) ** 2
    W2 = GM / RS ** 3
    T = res0['aperture_s']
    for d, x in zip(OFFSETS, out['scene']):
        if abs(d) >= 1200:
            model = 20 * np.log10(np.pi / (2 * LAM) * W2 * abs(d) * T * T) + 10 * np.log10(var)
            print(f'  {algorithm} scene at {d:+.0f} m: {x:.1f} dB, model {model:.1f} dB')
            assert x > out['block'][OFFSETS.index(d)] + 15, (algorithm, d, x)
            assert abs(x - model) < 1.0, (algorithm, d, x, model)


def test_orbit_plan(scene):
    """The block plan: the model's predicted error meets the target at the block edges, the blocks tile the swath,
    and the fitted velocities follow the circular orbit's gradient d(V^2)/dr = -Omega^2 r."""
    from fastsar import _wk
    p = scene['p']
    for target in (-60.0, -70.0):
        plan = _wk.orbit_plan(p, scene['ant'], algorithm='omegak', velocity='block', target_db=target, block=None,
                              height=0.0, awin='hann', umax=1.0)
        bl = plan['blocks']
        assert plan['predicted_error_db'] <= target + 0.5, (target, plan['predicted_error_db'])
        assert bl[0].c0 == 0 and bl[-1].c0 + bl[-1].nc == p.nr
        assert all(a.c0 + a.nc == b.c0 for a, b in zip(bl, bl[1:]))
        g = plan['velocity_gradient']
        assert abs(-g / (GM / RS ** 3 * R0) - 1) < 0.01, g        # V^2 falls with range: d(V^2)/dr = -Omega^2 r
        print(f'target {target:.0f} dB: {len(bl)} blocks of {bl[0].nc} columns, predicted {plan["predicted_error_db"]:.1f} dB, '
              f'd(V^2)/dr {g:.4g} (-Omega^2 r {-GM / RS ** 3 * R0:.4g})')


def test_orbit_backends(scene):
    """cpu, jax (and cuda where there is a GPU) form the same orbital image."""
    from fastsar.api import available_backends
    kw = dict(compressed=True, awin='hann', block=400)
    ref = sm.focus_orbit(scene['data'], scene['p'], scene['ant'], backend='cpu', **kw)['image']
    for b in ['jax'] + (['cuda'] if 'cuda' in available_backends() else []):
        img = sm.focus_orbit(scene['data'], scene['p'], scene['ant'], backend=b, **kw)['image']
        e = 10 * np.log10(np.sum(np.abs(img - ref) ** 2) / np.sum(np.abs(ref) ** 2))
        print(f'{b} against cpu: {e:.1f} dB')
        assert e < -100, (b, e)


def test_orbit_uneven_pulses_warn(scene):
    """An even pulse train does not warn. One whose interval grows by 5.3 ns partway, as a 2024 Capella stripmap's does,
    warns once at the caller's line, with the departure in meters, and the note says what the prediction leaves out;
    the image is far from the prediction."""
    import warnings

    import fastsar
    kw = dict(compressed=True, awin='hann', backend='cpu')
    with warnings.catch_warnings():
        warnings.simplefilter('error', fastsar.FastSARWarning)
        even = sm.focus_orbit(scene['data'], scene['p'], scene['ant'], **kw)
    assert even['track_residual_m'] < LAM / 100 and not any('smooth track' in n for n in even['notes'])
    sc = make_scene(step=5.3e-9)
    with pytest.warns(fastsar.FastSARWarning, match='not evenly spaced in time') as w:
        res = sm.focus_orbit(sc['data'], sc['p'], sc['ant'], **kw)
    w = [x for x in w if issubclass(x.category, fastsar.FastSARWarning)]
    assert len(w) == 1 and w[0].filename == __file__
    assert f"{res['track_residual_m']:.3g} m" in str(w[0].message) and res['track_residual_m'] > LAM / 100
    assert any('predicted_error_db does not include the departure' in n for n in res['notes'])
    e = max(err_db(img, reference(sc, pts)) for img, pts in patches(sc, res))
    print(f"departure {res['track_residual_m'] * 1e3:.2f} mm: worst error {e:.1f} dB, predicted {res['predicted_error_db']:.1f} dB")
    assert e > res['predicted_error_db'] + 10


@pytest.mark.parametrize('algorithm', ['omegak', 'rda'])
def test_orbit_jax_reads(scene, algorithm):
    """The JAX engine (on JAX's default device) forms the same orbital image with its windowed reads (a TPU's) as
    with its gathers, to more than 120 dB: blocks of 400 columns with their tapers, guards and inputs beyond the
    data, each with its own effective track."""
    from fastsar import _wk
    kw = dict(algorithm=algorithm, compressed=True, awin='hann', block=400)
    imgs = {}
    old = _wk.JAX_READ
    try:
        for mode in ('gather', 'window-only'):
            _wk.JAX_READ = mode
            imgs[mode] = sm.focus_orbit(scene['data'], scene['p'], scene['ant'], backend='jax', **kw)['image']
    finally:
        _wk.JAX_READ = old
    e = 10 * np.log10(np.sum(np.abs(imgs['window-only'] - imgs['gather']) ** 2) / np.sum(np.abs(imgs['gather']) ** 2))
    print(f'{algorithm}: windowed reads against gathers {e:.1f} dB')
    assert e < -120, (algorithm, e)
