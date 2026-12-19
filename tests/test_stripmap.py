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
