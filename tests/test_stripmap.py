"""Stripmap focusing on a simulated X-band scene of five point targets (swath edges, center, two between), broadside
and at 5 degrees of squint: omega-k and RDA (with and without secondary range compression) against float64
time-domain backprojection. Prints, per target, resolution against the expected value, PSLR, ISLR, position error
and the complex image error against backprojection on a 64 by 64 pixel patch around the target."""
import time

import numpy as np
import pytest

from fastsar import stripmap as sm
from fastsar.quality import point_target

H = 32                                                       # patch half-size (pixels)
RWIN, AWIN = 'taylor', None                                  # azimuth weighting: the two-way sinc^2 pattern alone


def rel_db(a, b):
    return 10 * np.log10(np.sum(np.abs(a - b) ** 2) / np.sum(np.abs(b) ** 2))


def run(squint):
    p = sm.make_params(squint_deg=squint)
    r0 = p.r0
    tg = np.array([[-24.3, r0 - 88.6], [11.7, r0 - 41.2], [0.37, r0 + 0.41], [-9.8, r0 + 46.9], [22.6, r0 + 89.3]])
    t = time.perf_counter()
    raw = sm.simulate(p, tg)
    print(f'\nsquint {squint:.0f} deg: {p.na} pulses x {p.nr} samples, f_dc {p.fdc:.0f} Hz, prf {p.prf:.0f} Hz, '
          f'simulated in {time.perf_counter() - t:.2f} s')
    rr, ra = sm.resolution(p, RWIN, AWIN)
    print(f'expected resolution: range {rr:.3f} m (c/2B = {sm.C / 2 / p.B:.3f} m, Taylor), '
          f'azimuth {ra:.3f} m (La/2 = {p.La / 2:.3f} m, two-way pattern over |u| <= 1)')
    r, x = sm.axes(p)
    dr, dx = r[1] - r[0], x[1] - x[0]
    ij = [(int(round((xt - x[0]) / dx)), int(round((rt - r[0]) / dr))) for xt, rt in tg]
    t = time.perf_counter()
    bp = [sm.backproject(raw, p, x[i - H:i + H, None], r[None, j - H:j + H], rwin=RWIN, awin=AWIN) for i, j in ij]
    print(f'backprojection on {len(tg)} patches of {2 * H}x{2 * H}: {time.perf_counter() - t:.1f} s')
    imgs = {}
    for name, alg, kw in (('omega-k', 'omegak', {}), ('omega-k f64', 'omegak', dict(dtype='float64')),
                          ('RDA+SRC', 'rda', dict(src=True)), ('RDA', 'rda', dict(src=False))):
        sm.focus_stripmap(raw, p, alg, rwin=RWIN, awin=AWIN, **kw)            # compile
        t = time.perf_counter()
        imgs[name] = sm.focus_stripmap(raw, p, alg, rwin=RWIN, awin=AWIN, **kw)[0]
        print(f'{name:12s} {time.perf_counter() - t:.2f} s')
    e64 = rel_db(imgs['omega-k'], imgs['omega-k f64'])
    print(f'omega-k float32 against float64, whole image: {e64:.1f} dB')
    assert e64 < -70, e64
    i, j = ij[2]
    b, _, _ = sm.focus_stripmap(raw, p, 'bp', rows=np.arange(i - 2, i + 2), cols=np.arange(j - 2, j + 2), rwin=RWIN, awin=AWIN)
    assert np.allclose(b, bp[2][H - 2:H + 2, H - 2:H + 2], rtol=1e-12, atol=0)
    out = {}
    print('target (x, r - r0) m | algorithm | res az, rg (m) | PSLR az, rg (dB) | ISLR az, rg, 2-D (dB) | '
          'position error az, rg (m) | error vs BP (dB)')
    for n, ((xt, rt), (i, j)) in enumerate(zip(tg, ij)):
        for name, im in [('BP', None)] + list(imgs.items()):
            patch = bp[n] if im is None else im[i - H:i + H, j - H:j + H]
            m = point_target(patch, (H, H), dx, dr, half=24)
            ex = x[i - H] + m['i'] * dx - xt
            er = r[j - H] + m['j'] * dr - rt
            e = None if im is None else rel_db(patch, bp[n])
            out[n, name] = dict(m, ex=ex, er=er, err=e)
            print(f'({xt:6.2f}, {rt - r0:6.2f}) {name:12s} {m["res_az"]:.3f} {m["res_rg"]:.3f} | '
                  f'{m["pslr_az"]:6.1f} {m["pslr_rg"]:6.1f} | {m["islr_az"]:6.1f} {m["islr_rg"]:6.1f} {m["islr_2d"]:6.1f} | '
                  f'{ex:+.4f} {er:+.4f}' + ('' if e is None else f' | {e:6.1f}'))
    return p, (rr, ra), out


@pytest.mark.parametrize('squint', [0.0, 5.0], ids=['broadside', 'squint5'])
def test_stripmap(squint):
    p, (rr, ra), out = run(squint)
    for (n, name), m in out.items():
        assert abs(m['ex']) < 0.05 * ra and abs(m['er']) < 0.05 * rr, (squint, n, name, m['ex'], m['er'])
        assert abs(m['res_az'] / out[n, 'BP']['res_az'] - 1) < 0.03, (squint, n, name, m['res_az'])
        assert abs(m['res_rg'] / out[n, 'BP']['res_rg'] - 1) < 0.03, (squint, n, name, m['res_rg'])
        if name in ('omega-k', 'omega-k f64'):
            assert m['err'] < -30, (squint, n, name, m['err'])
        if name == 'RDA+SRC':
            assert m['err'] < -30, (squint, n, name, m['err'])
    if squint == 0:
        for n in range(5):
            assert abs(out[n, 'BP']['res_az'] / ra - 1) < 0.03 and abs(out[n, 'BP']['res_rg'] / rr - 1) < 0.03, out[n, 'BP']


# ------------------------------------------------------------------------------------------------ backends

C = sm.C


def trs_problem(P, N, seed=1):
    """The T-RS timing problem (a straight-track Capella-like stripmap: 9.65 GHz, 200 MHz sampled at 256 MHz, PRF
    10,124 Hz, 7,301 m/s, 644 km, the processed band 0.012 in the sine of the look angle) with random range-compressed
    echoes [P, N]."""
    fc, fs, D, r0 = 9.65e9, 256e6, 0.012, 644035.2
    t0 = 2 * (r0 - (N / 2) * C / (2 * fs)) / C
    p = sm.StripParams(fc=fc, B=200e6, Tp=1e-12, fs=fs, prf=10124.19, v=7300.98, r0=r0, La=2 * C / fc / D, squint=0.0,
                       na=P, nr=N, t0=t0, eta0=-(P // 2) / 10124.19)
    rng = np.random.default_rng(seed)
    return p, ((rng.standard_normal((P, N)) + 1j * rng.standard_normal((P, N))) / np.sqrt(2)).astype(np.complex64)


def _cases():
    p5 = sm.make_params(squint_deg=5.0)
    raw = sm.simulate(p5, [[0.37, p5.r0 + 0.41], [-9.8, p5.r0 + 46.9]])
    p, x = trs_problem(1024, 384)
    return [('airborne raw, 5 deg squint', raw, p5, dict(compressed=False, rwin='taylor', awin=None)),
            ('Capella-like compressed', x, p, dict(compressed=True, awin='hann'))]


def _run(alg, x, p, backend, kw, pdt=None):
    from fastsar import _wk
    blk = _wk.Block(v=p.v, r_ref=p.r0, sq=p.squint, La=p.La, jin0=0, nin=p.nr, c0=0, nc=p.nr)
    return _wk.run(x, p, [blk], alg, p.nr, src=alg == 'rda', dtype='float32', taps=16, backend=backend, pdt=pdt,
                   umax=1.0, **dict(dict(rwin=None), **kw))


@pytest.mark.parametrize('alg', ['omegak', 'rda'])
def test_backends_agree(alg, jax_cpu):
    """The cpu backend (C++ kernels), the JAX program (on the CPU here), and the JAX program with its two-axis phase
    remainders in float32 (a TPU's arithmetic) form the same image to float32 rounding: the energy of the difference
    is more than 110 dB below the image's. The same against float64 (dtype='float64')."""
    for name, x, p, kw in _cases():
        ref = _run(alg, x, p, 'cpu', kw)
        f64 = getattr(sm, alg)(x, p, dtype='float64', backend='cpu', **kw)[0]
        out = {'float64': rel_db(ref, f64)}
        for tag, b, pdt in (('jax', 'jax', None), ('jax, float32 remainders', 'jax', 'float32')):
            out[tag] = rel_db(_run(alg, x, p, b, kw, pdt=pdt), ref)
        print(f'\n{alg} {name}: ' + ', '.join(f'{k} {v:.1f} dB' for k, v in out.items()))
        for k, v in out.items():
            assert v < -110, (alg, name, k, v)


def _read_case(case, rng):
    """Rows x [m, nx] and the read index i0 = stride j + e [m, nout] of a constructed structure, with the columns that
    matter (valid): omega-k's small spread (e in {-1, 0}); RDA's large per-row shifts on a stride of two; reads that
    wrap at both ends of short rows, more than a row's length; tiles of a squint's slope with columns that do not
    matter (and read anywhere)."""
    m = 48
    if case == 'spread':
        stride, nx, nout, T = 1, 257, 257, 257
        e = np.where(np.arange(nout)[None, :] < rng.integers(0, nout, (m, 1)), 0, -1)
        valid = np.ones((m, nout), bool)
    elif case == 'shifts':
        stride, nx, nout, T = 2, 320, 150, 150
        e = 3 + rng.integers(0, 200, (m, 1)) + (np.arange(nout)[None, :] >= rng.integers(0, nout, (m, 1)))
        valid = np.ones((m, nout), bool)
    elif case == 'wrap':
        stride, nx, nout, T = 1, 13, 13, 13
        e = rng.integers(-40, 40, (m, 1)) + (np.arange(nout)[None, :] >= rng.integers(0, nout, (m, 1)))
        valid = np.ones((m, nout), bool)
    else:                                                    # 'tiles'
        stride, nx, nout, T = 1, 1000, 1000, 128
        e = np.floor(rng.uniform(0.02, 0.05, (m, 1)) * np.arange(nout)[None, :]).astype(np.int64) - 7
        valid = rng.uniform(size=(m, nout)) > 0.2
        e = np.where(valid, e, rng.integers(-10 ** 6, 10 ** 6, (m, nout)))
    x = (rng.standard_normal((m, nx)) + 1j * rng.standard_normal((m, nx))).astype(np.complex64)
    fr = rng.uniform(0, 1, (m, nout)).astype(np.float32)
    return x, e.astype(np.int32), fr, valid, stride, T


def _read_plan_exact(e, valid, T):
    """Origins, spread D and shift range R (powers of two) of e on tiles of T columns, from e itself."""
    m, nout = e.shape
    nt = -(-nout // T)
    big = np.iinfo(np.int64).max
    E = np.pad(e.astype(np.int64), ((0, 0), (0, nt * T - nout)), mode='edge').reshape(m, nt, T)
    V = np.pad(valid, ((0, 0), (0, nt * T - nout))).reshape(m, nt, T)
    s = np.min(np.where(V, E, big), 2)
    has = V.any(2)
    org = np.where(has.any(0), np.min(np.where(has, s, big), 0), 0)
    d = int(np.max(np.where(V, E - s[:, :, None], 0)))
    r = int(np.max(np.where(has, s - org[None, :], 0)))
    return org.astype(np.int32), 1 << d.bit_length(), 1 << r.bit_length()


@pytest.mark.parametrize('case, shift', [('spread', 'barrel'), ('shifts', 'barrel'), ('shifts', 'slice'),
                                         ('wrap', 'barrel'), ('tiles', 'barrel'), ('tiles', 'slice')])
def test_window_read(case, shift):
    """The JAX engine's windowed read (static slices of shifted windows, the TPU's) against its gathers on rows with
    constructed index structures: the same sums on the columns that matter (more than 120 dB below the energy), and
    the read's check reports a spread or a shift beyond the windows."""
    import jax
    import jax.numpy as jnp
    from fastsar import _wk
    gather, window, _ = _wk._jax_reads()
    h, beta = 8, jnp.float32(17.6)
    i0b = jnp.float32(np.i0(17.6))
    x, e, fr, valid, stride, T = _read_case(case, np.random.default_rng(7))
    i0 = stride * np.arange(e.shape[1], dtype=np.int32)[None, :] + e
    org, D, R = _read_plan_exact(e, valid, T)
    g = np.asarray(jax.jit(lambda *a: gather(*a, h, beta, i0b))(x, i0, fr))

    def win(D, R, org):
        f = jax.jit(lambda *a: window(*a, h, beta, i0b, stride=stride, T=T, D=D, R=R, shift=shift))
        y, ok = f(x, e, fr, valid, org)
        return np.asarray(y), bool(ok)
    y, ok = win(D, R, org)
    err = rel_db(y[valid], g[valid])
    print(f'\n{case} ({shift}): T {T} D {D} R {R}: window against gathers {err:.1f} dB, max |diff| '
          f'{np.abs(y - g)[valid].max():.2g}')
    assert ok and err < -120, (case, err)
    if D > 1:
        assert not win(D // 2, R, org)[1]                    # a spread above the windows' D
    if R > 1:
        assert not win(D, R // 2, org)[1]                    # shifts beyond R
    assert not win(D, R, org + 1)[1]                         # origins above the least read


def _engine_paths(alg, x, p, kw, modes=('gather', 'window-only', 'window')):
    from fastsar import _wk
    out = {}
    old = _wk.JAX_READ
    try:
        for mode in modes:
            _wk.JAX_READ = mode
            out[mode] = _run(alg, x, p, 'jax', kw)
    finally:
        _wk.JAX_READ = old
    return out


@pytest.mark.parametrize('alg', ['omegak', 'rda'])
def test_jax_reads_agree(alg):
    """The JAX engine (on JAX's default device) forms the same image with the windowed reads as with the gathers, to
    more than 120 dB, on the airborne raw and the Capella-like cases; the host's plan takes the windows there."""
    from fastsar import _wk
    for name, x, p, kw in _cases():
        blk = _wk.Block(v=p.v, r_ref=p.r0, sq=p.squint, La=p.La, jin0=0, nin=p.nr, c0=0, nc=p.nr)
        n = _wk.fft_size(p, p.nr, alg, kw['compressed'])
        v = _wk.vectors(p, blk, alg, p.na, n, compressed=kw['compressed'], rwin=kw.get('rwin'), src=alg == 'rda',
                        umax=1.0, band=True)
        plan = _wk._read_plan(p, v, alg, n, n if alg == 'omegak' else p.nr, 8)
        assert plan is not None and plan['D'] <= 4, (alg, name)
        imgs = _engine_paths(alg, x, p, kw)
        out = {k: rel_db(imgs[k], imgs['gather']) for k in ('window-only', 'window')}
        print(f'\n{alg} {name}: tiles of {plan["T"]}, spread {plan["D"]}; ' +
              ', '.join(f'{k} against gathers {v:.1f} dB' for k, v in out.items()))
        for k, v in out.items():
            assert v < -120, (alg, name, k, v)


def test_jax_reads_fallback(monkeypatch):
    """Host bounds that miss the reads (origins three samples high): the windows' check fails, 'window' forms the
    block again with the gathers (the gathers' image), and without that fallback the image is wrong. A spread above
    DCAP leaves the plan to the gathers."""
    from fastsar import _wk
    name, x, p, kw = _cases()[1]
    ref = _engine_paths('omegak', x, p, kw, ('gather',))['gather']
    bounds = _wk._read_bounds

    def high(*a, **k):
        lo, hi, shi, ok = bounds(*a, **k)
        return lo + 3, hi + 3, shi + 3, ok
    monkeypatch.setattr(_wk, '_read_bounds', high)
    imgs = _engine_paths('omegak', x, p, kw, ('window', 'window-only'))
    e_fb, e_wrong = rel_db(imgs['window'], ref), rel_db(imgs['window-only'], ref)
    print(f'\nwrong bounds: window (fallback) against gathers {e_fb:.1f} dB, window-only {e_wrong:.1f} dB')
    assert e_fb < -120 and e_wrong > -60, (e_fb, e_wrong)
    monkeypatch.setattr(_wk, '_read_bounds', bounds)
    monkeypatch.setattr(_wk, 'DCAP', 1)
    blk = _wk.Block(v=p.v, r_ref=p.r0, sq=p.squint, La=p.La, jin0=0, nin=p.nr, c0=0, nc=p.nr)
    n = _wk.fft_size(p, p.nr, 'omegak', True)
    v = _wk.vectors(p, blk, 'omegak', p.na, n, compressed=True, rwin=None, src=False, umax=1.0, band=True)
    assert _wk._read_plan(p, v, 'omegak', n, n, 8) is None


@pytest.mark.cuda
@pytest.mark.parametrize('alg', ['omegak', 'rda'])
def test_backends_cuda(alg):
    """The cuda backend (CuPy, the cpu backend's element math) against the cpu backend: below -110 dB."""
    for name, x, p, kw in _cases():
        e = rel_db(getattr(sm, alg)(x, p, backend='cuda', **kw)[0], getattr(sm, alg)(x, p, backend='cpu', **kw)[0])
        print(f'\n{alg} {name}: cuda against cpu {e:.1f} dB')
        assert e < -110, (alg, name, e)


@pytest.mark.parametrize('alg, limit', [('omegak', 25), ('rda', 20)])
def test_speed_guard(alg, limit):
    """Speed guard: on 4096 x 1024 samples the cpu backend takes less than `limit` times a 2-D FFT of the same array
    zero-padded to twice its columns, with the same threads (measured 4.6 for omega-k and 3.0 for RDA on four cores
    of an AMD EPYC; FastSAR 0.5.0's host-side phases took about 250)."""
    import scipy.fft as sf
    from fastsar.exact import _threads
    p, x = trs_problem(4096, 1024)
    fn = getattr(sm, alg)

    def best(f, k=3):
        f()
        ts = []
        for _ in range(k):
            t = time.perf_counter()
            f()
            ts.append(time.perf_counter() - t)
        return min(ts)
    tf = best(lambda: sf.fft2(x, (p.na, 2 * p.nr), workers=_threads()))
    ta = best(lambda: fn(x, p, compressed=True, awin='hann', backend='cpu'))
    print(f'\n{alg}: {ta:.3f} s, 2-D FFT {tf:.4f} s, ratio {ta / tf:.1f} ({_threads()} threads)')
    assert ta < limit * tf, (alg, ta, tf)


def test_a_range_window_on_compressed_data_warns():
    """rwin= with compressed=True: every focuser says once that the window is not applied and how to get it, and forms the
    image it forms without. Without a window, or with one on raw echoes, nothing is said; compressing with the window
    gives the image of the raw echoes with it."""
    import warnings
    import fastsar
    from fastsar import burst as bm, patches as pt
    p = sm.make_params(na=128, swath=60.0)
    tg = np.array([[0.0, p.r0]])
    raw = sm.simulate(p, tg)
    r, x = sm.axes(p)
    X, R = x[60:68, None], r[None, 40:48]
    line = pt.straight_track(p)
    track = line + np.array([0.0, -p.r0 * np.cos(0.6), p.r0 * np.sin(0.6)])
    b = bm.make_bursts('scansar', nburst=1, n=64, swath=60.0)[0]
    be = bm.simulate(b, tg)
    rb, _ = sm.axes(b)
    pts = np.stack([np.zeros(4), r[40:44], np.zeros(4)], 1)
    calls = dict(
        omegak=lambda d, **k: sm.omegak(d, p, backend='cpu', **k)[0], rda=lambda d, **k: sm.rda(d, p, backend='cpu', **k)[0],
        focus_stripmap=lambda d, **k: sm.focus_stripmap(d, p, 'omegak', backend='cpu', **k)[0],
        backproject=lambda d, **k: sm.backproject(d, p, X, R, **k),
        focus_orbit=lambda d, **k: sm.focus_orbit(d, p, track, src=False, backend='cpu', **k)['image'],
        patches=lambda d, **k: pt.backproject(d, p, line, pts, **k),
        echoes_to_fx=lambda d, **k: pt.echoes_to_fx(d, p, **k)['S'],
        form_stripmap=lambda d, **k: pt.form_stripmap(d, p, rows=(48, 80), backend='cpu', **k)[0],
        focus_burst=lambda d, **k: bm.focus_burst(d, b, backend='cpu', **k)[0],
        burst_backproject=lambda d, **k: bm.backproject(d, b, np.zeros((1, 4)), rb[None, 40:44], **k))
    for name, f in calls.items():
        d, q = (be, b) if 'burst' in name else (raw, p)
        rc = sm.range_compress(d, q)
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter('always')
            bare, plain = f(rc, compressed=True), f(d, rwin='taylor')
            assert not [w for w in said if 'rwin' in str(w.message)], name
            got = f(rc, compressed=True, rwin='taylor')
        said = [w for w in said if 'rwin' in str(w.message)]
        assert len(said) == 1 and said[0].category is fastsar.FastSARWarning and said[0].filename == __file__, name
        assert "rwin='taylor' is not applied" in str(said[0].message) and 'range_compress(raw, p, rwin=' in str(said[0].message)
        assert np.array_equal(got, bare), name
        assert rel_db(f(sm.range_compress(d, q, 'taylor'), compressed=True), plain) < -30, name


def test_real_valued_echoes_are_refused():
    """The focusers and the exact references take complex echoes: real or integer samples (an I/Q pair left interleaved, one channel alone) raise a
    TypeError that says how to make them complex, and the same echoes as complex numbers form."""
    from fastsar import burst as bm, patches as pt
    p = sm.make_params(na=128, swath=60.0)
    raw = sm.simulate(p, [[0.0, p.r0]])
    b = bm.make_bursts('scansar', nburst=1, n=64, swath=60.0)[0]
    echo = bm.simulate(b, [[0.0, b.r0]])
    track = pt.straight_track(p) + np.array([0.0, -p.r0 * np.cos(0.6), p.r0 * np.sin(0.6)])
    calls = dict(omegak=(raw, lambda d: sm.omegak(d, p, backend='cpu')), rda=(raw, lambda d: sm.rda(d, p, backend='cpu')),
                 focus_stripmap=(raw, lambda d: sm.focus_stripmap(d, p, 'rda', backend='cpu')),
                 focus_orbit=(raw, lambda d: sm.focus_orbit(d, p, track, src=False, backend='cpu')),
                 focus_burst=(echo, lambda d: bm.focus_burst(d, b, backend='cpu')),
                 range_compress=(raw, lambda d: sm.range_compress(d, p)),
                 backproject=(raw, lambda d: sm.backproject(d, p, np.zeros((1, 4)), p.r0 + np.arange(4.0)[None])),
                 burst_backproject=(echo, lambda d: bm.backproject(d, b, np.zeros((1, 4)), b.r0 + np.arange(4.0)[None])),
                 echoes_to_fx=(raw, lambda d: pt.echoes_to_fx(d, p)),
                 form_stripmap=(raw, lambda d: pt.form_stripmap(d, p, rows=(48, 80), backend='cpu')),
                 patches_backproject=(raw, lambda d: pt.backproject(d, p, pt.straight_track(p), np.array([[0.0, p.r0, 0.0]]))))
    for name, (d, f) in calls.items():
        for bad in (d.real, d.real.astype(np.float32), np.round(d.real * 100).astype(np.int16)):
            with pytest.raises(TypeError, match=r'echoes must be complex .*data\[..., 0\]'):
                f(bad)
        f(d.astype(np.complex64))
        if 'burst' not in name:
            f(d.tolist())


def test_a_real_phase_history_of_a_mosaic_is_refused():
    """patches.form_mosaic refuses a real phase history as form_image does."""
    from fastsar import patches as pt
    p = sm.make_params(na=128, swath=60.0)
    fx = pt.echoes_to_fx(sm.simulate(p, [[0.0, p.r0]]), p)
    with pytest.raises(TypeError, match='must be complex'):
        pt.form_mosaic(dict(fx, S=fx['S'].real), pt.straight_track(p), (0.0, p.r0, 0.0), 32, 32, 1.0, 1.0, backend='cpu')
