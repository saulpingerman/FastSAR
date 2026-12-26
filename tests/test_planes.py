"""fastsar.planes: the slant plane's maps, the baseband image, and resampling between the planes, on a simulated
spotlight collection with squint and a curved track, for both look sides."""
import dataclasses

import numpy as np
import pytest

import fastsar
from fastsar import io, planes, quality, sim

C = 299792458.0
LAT, LON, H0, HEADING = 40.79, -77.86, 351.0, 30.0
TG = np.array([[0, 0, 0], [50, 35, 0], [-55, 45, 0], [40, -60, 0], [-45, -50, 0], [65, 0, 0], [0, -70, 0.]])
AMP = np.exp(1j * np.arange(len(TG)))


def test_maps():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 10, 501)
    for sign in (1, -1):                                             # right and left looking
        ant = np.stack([-4e5 + 30 * t ** 2 - 0.5 * t ** 3, sign * (-3e4 + 7500 * t - 8 * t ** 2),
                        5e5 - 20 * t - 3 * t ** 2], 1)
        scp = np.array([120.0, -340.0, 15.0])
        fr = planes.slant_frame(dict(tx=ant, rcv=ant, tx_time=t), scp)
        assert np.allclose(np.cross(fr['e1'], fr['e2']), fr['normal']) and fr['normal'][2] > 0
        assert abs(fr['vel'] @ fr['normal']) < 1e-9 * np.linalg.norm(fr['vel'])
        assert np.sign(fr['v1']) == -sign                            # azimuth runs against the velocity when right looking
        assert np.allclose(planes.ground_to_slant(fr, scp), 0, atol=1e-9)
        g = np.c_[rng.uniform(-6e3, 6e3, (500, 2)) + scp[:2], rng.uniform(-50, 80, 500)]
        a, r = planes.ground_to_slant(fr, g)
        assert np.abs(planes.slant_to_ground(fr, a, r, g[:, 2]) - g).max() < 1e-6
        p = scp + a[:, None] * fr['e1'] + r[:, None] * fr['e2']       # same range and range rate at the COA
        R1, R2 = np.linalg.norm(p - fr['arp'], axis=1), np.linalg.norm(g - fr['arp'], axis=1)
        assert np.abs(R1 - R2).max() < 1e-6
        assert np.abs((p - fr['arp']) @ fr['vel'] / R1 - (g - fr['arp']) @ fr['vel'] / R2).max() < 1e-9


def _collect(squint, left):
    col = sim.make_collect(res=0.35, scene=170.0, r0=10e3, graze_deg=35.0)
    y = col.ant[:, 1] / np.ptp(col.ant[:, 1])
    ant = col.ant.copy()
    ant[:, 1] -= 10e3 * np.cos(np.radians(35)) * np.tan(np.radians(squint))
    ant[:, 0] += 160.0 * y ** 2 + 120.0 * y ** 3                      # a curved track
    ant[:, 2] += -100.0 * y ** 2 + 6.0 * y
    return dataclasses.replace(col, ant=ant[::-1].copy() if left else ant)


@pytest.fixture(scope='module', params=[(20.0, False), (-25.0, True)], ids=['right', 'left'])
def scene(request, tmp_path_factory):
    squint, left = request.param
    col = _collect(squint, left)
    path = str(tmp_path_factory.mktemp('planes') / 'c.cphd')
    sim.write_cphd(path, col, sim.simulate(col, TG, AMP), LAT, LON, H0, heading=HEADING, scene=160.0)
    got = {}

    def plan(g):
        fr = planes.slant_frame(g['meta'], g['center'])
        t = np.linspace(-85, 85, 5)
        pts = g['center'] + (t[:, None, None] * g['e1'] + t[None, :, None] * g['e2']).reshape(-1, 3)
        got['b'] = planes.sampling(fr, g['ant'], (g['fmin'], g['fmin'] + (g['S'].shape[1] - 1) * g['df']), pts,
                                   g['e1'], g['e2'])
        return dict(spacing=(0.96 / got['b']['bx'], 0.96 / got['b']['by']), bounds=(-85, 85, -85, 85))
    out = fastsar.cphd._form_cphd(path, axes='los', window=False, backend='cpu', _plan=plan)
    tg = io.ecf_to_local(sim.to_ecf(TG, LAT, LON, H0, HEADING), out['meta'])
    return dict(out=out, b=got['b'], tg=tg, left=left, fr=planes._frame(out))


def test_los_axes(scene):
    out, fr = scene['out'], scene['fr']
    assert out['axes'] == 'los' and out['plane'] == 'ground'
    e1, e2, up = out['e1'], out['e2'], np.array([0.0, 0.0, 1.0])
    los = fr['scp'] - fr['arp']
    assert abs(e1[2]) < 1e-12 and abs(e2[2]) < 1e-12 and np.allclose(np.cross(e1, e2), up)
    assert e2 @ los > 0 and abs(e1 @ los) < 1e-3 * np.linalg.norm(los)     # e2: the line of sight on the ground
    nx, ny = out['image'].shape
    assert abs(nx * out['spx'] - 170) < 2 * out['spx'] and abs(ny * out['spy'] - 170) < 2 * out['spy']
    assert np.abs(out['center'] - fr['scp']).max() < max(out['spx'], out['spy'])


def test_deramp(scene):
    out = scene['out']
    raw = out['image'].copy()
    planes.deramp(out)
    assert out['baseband'] and np.array_equal(planes.deramp(out)['image'], out['image'])     # once only
    # along e1 the baseband image lies in the band sampling gives; on its carrier it does not
    w = np.hanning(raw.shape[0])[:, None] * np.hanning(raw.shape[1])[None]
    k = np.abs(np.fft.fftfreq(raw.shape[0])) > 0.5 * scene['b']['bx'] * out['spx'] + 0.01
    share = lambda im: (lambda p: p[k].sum() / p.sum())((np.abs(np.fft.fft2(im * w)) ** 2).sum(1))
    assert share(out['image']) < 2e-5 < 2e-4 < share(raw), (share(out['image']), share(raw))
    planes.deramp(out, sign=+1)
    assert not out['baseband'] and np.abs(out['image'] - raw).max() < 2e-5 * np.abs(raw).max()
    planes.deramp(out)


def _measure(img, ie, je, si, sj, half=16):
    m = quality.point_target(img, (int(round(ie)), int(round(je))), si, sj, half=half)
    ii, jj = int(round(ie)), int(round(je))
    U = quality.upsample(img[ii - half:ii + half, jj - half:jj + half], 16)
    return m, U.flat[np.argmax(np.abs(U))]


def test_to_slant(scene):
    out, b, tg, fr = scene['out'], scene['b'], scene['tg'], scene['fr']
    sl = planes.to_slant(out, (0.8 / b['ba'], 0.8 / b['br']), margin=24)
    assert sl['plane'] == 'slant' and sl['baseband'] and sl['image'].dtype == np.complex64
    i0, j0 = sl['scp_pixel']
    assert np.allclose(sl['origin'] + i0 * sl['spx'] * sl['e1'] + j0 * sl['spy'] * sl['e2'], sl['scp'])
    assert np.allclose(sl['e2'], fr['e2']) and np.allclose(np.cross(sl['e1'], sl['e2']), fr['normal'])
    fc = 0.5 * (out['band'][0] + out['band'][1])
    a, r = planes.ground_to_slant(fr, tg)
    res = []
    for k in range(len(tg)):
        ie, je = a[k] / sl['spx'] + i0, r[k] / sl['spy'] + j0
        m, peak = _measure(sl['image'], ie, je, sl['spx'], sl['spy'])
        assert abs(m['i'] - ie) < 0.03 and abs(m['j'] - je) < 0.03, (k, m['i'] - ie, m['j'] - je)
        # SICD's phase: -4 pi fc / c times the target's range less the scene center's, at the COA
        ph = np.angle(peak * np.conj(AMP[k]) * np.exp(4j * np.pi * fc / C * (np.linalg.norm(tg[k] - fr['arp']) - fr['r0'])))
        assert abs(ph) < 0.01, (k, ph)
        assert -14.0 < m['pslr_az'] < -12.0 and -14.0 < m['pslr_rg'] < -12.6, (k, m['pslr_az'], m['pslr_rg'])
        res.append((m['res_az'], m['res_rg']))
    res = np.array(res)
    assert np.ptp(res, axis=0).max() < 0.02 * res.mean()              # one impulse response across the image
    assert abs(res[:, 1].mean() - 0.886 * C / (2 * (out['band'][1] - out['band'][0]))) < 0.01
    # outside the ground image less its margin: exactly zero
    ii, jj = np.meshgrid(np.arange(sl['image'].shape[0]), np.arange(sl['image'].shape[1]), indexing='ij')
    g = planes.slant_to_ground(fr, (ii - i0) * sl['spx'], (jj - j0) * sl['spy'], out['origin'][2]) - out['origin']
    x, y = g @ out['e1'] / out['spx'], g @ out['e2'] / out['spy']
    nx, ny = out['image'].shape
    outside = (x < 23) | (x > nx - 24) | (y < 23) | (y > ny - 24)
    assert outside.any() and not sl['image'][outside].any()
    inside = (x > 26) & (x < nx - 27) & (y > 26) & (y < ny - 27)
    assert np.count_nonzero(sl['image'][inside]) > 0.999 * inside.sum()


def test_valid_mask(scene):
    out, b = scene['out'], scene['b']
    nx, ny = out['image'].shape
    valid = np.zeros((nx, ny), bool)
    valid[: nx // 2] = True
    sl = planes.to_slant(out, (0.8 / b['ba'], 0.8 / b['br']), valid=valid)
    i0, j0 = sl['scp_pixel']
    ii, jj = np.meshgrid(np.arange(sl['image'].shape[0]), np.arange(sl['image'].shape[1]), indexing='ij')
    g = planes.slant_to_ground(scene['fr'], (ii - i0) * sl['spx'], (jj - j0) * sl['spy'], out['origin'][2]) - out['origin']
    x = g @ out['e1'] / out['spx']
    y = g @ out['e2'] / out['spy']
    assert not sl['image'][x > nx // 2 + 1].any()
    assert sl['image'][(x > 30) & (x < nx // 2 - 2) & (y > 30) & (y < out['image'].shape[1] - 31)].all()


def test_bounds(scene):
    out, b = scene['out'], scene['b']
    sl = planes.to_slant(out, (0.8 / b['ba'], 0.8 / b['br']), bounds=(-30.0, 40.0, -20.0, 25.0))
    i0, j0 = sl['scp_pixel']
    na, nr = sl['image'].shape
    assert abs(i0 * sl['spx'] - 30) < sl['spx'] and abs((na - 1 - i0) * sl['spx'] - 40) < sl['spx']
    assert abs(j0 * sl['spy'] - 20) < sl['spy'] and abs((nr - 1 - j0) * sl['spy'] - 25) < sl['spy']
    with pytest.raises(ValueError):
        planes.to_slant(sl, (0.3, 0.3))


def test_to_ground(scene):
    out, b, tg = scene['out'], scene['b'], scene['tg']
    sl = planes.to_slant(out, (0.8 / b['ba'], 0.8 / b['br']))
    g = sl['ground']
    back = planes.to_ground(sl, g['origin'], g['e1'], g['e2'], (g['spx'], g['spy']), g['shape'])
    assert back['plane'] == 'ground' and back['image'].shape == out['image'].shape
    d = (back['image'] - out['image'])[40:-40, 40:-40]
    assert 20 * np.log10(np.abs(d).max() / np.abs(out['image']).max()) < -45
    # a detected image (power), from a slant image sampled for its doubled band
    s2 = planes.to_slant(out, (0.48 / b['ba'], 0.48 / b['br']))
    det = dict(s2, image=np.abs(s2['image']) ** 2)
    px = 0.15
    n = (int(g['shape'][0] * g['spx'] / px), int(g['shape'][1] * g['spy'] / px))
    for kernel, tol in (('cubic', 0.25), ('sinc', 0.05)):
        gd = planes.to_ground(det, g['origin'], g['e1'], g['e2'], px, n, kernel=kernel)
        assert gd['image'].dtype == np.float32 and gd['image'].shape == n
        for k in range(len(tg)):
            ie, je = (tg[k] - g['origin']) @ g['e1'] / px, (tg[k] - g['origin']) @ g['e2'] / px
            m = quality.point_target(gd['image'], (int(round(ie)), int(round(je))), px, px, half=16)
            assert abs(m['i'] - ie) < tol and abs(m['j'] - je) < tol, (kernel, k, m['i'] - ie, m['j'] - je)
    with pytest.raises(ValueError):
        planes.to_ground(out, g['origin'], g['e1'], g['e2'], px, n)


def test_footprint(scene):
    """The slant rectangle of a ground rectangle (to_slant's bounds) and the ground rectangle that shows all of it:
    under squint the first holds ground outside the second, and the second holds every ground point of the first."""
    out, fr = scene['out'], scene['fr']
    nx, ny, o, e1, e2, spx, spy = planes._grid(out)
    c = planes._scp(out)
    b = ((o - c) @ e1, (o - c) @ e1 + (nx - 1) * spx, (o - c) @ e2, (o - c) @ e2 + (ny - 1) * spy)
    sb, gb = planes.footprint(fr, c, e1, e2, b)
    assert np.allclose(sb, planes._slant_bounds(out), atol=1e-3)
    A, R = np.meshgrid(np.linspace(sb[0], sb[1], 301), np.linspace(sb[2], sb[3], 301), indexing='ij')
    g = planes.slant_to_ground(fr, A, R, c[2]) - c
    x, y = g @ e1, g @ e2
    assert x.min() >= gb[0] - 1e-6 and x.max() <= gb[1] + 1e-6 and y.min() >= gb[2] - 1e-6 and y.max() <= gb[3] + 1e-6
    assert max(abs(x.min() - gb[0]), abs(x.max() - gb[1])) < 0.05 * spx      # and no larger than that
    outside = (x < b[0]) | (x > b[1]) | (y < b[2]) | (y > b[3])
    assert 0.05 < outside.mean() < 0.5 and gb[0] < b[0] - 5 and gb[1] > b[1] + 5
    sp, gp = planes.footprint(fr, c, e1, e2, b, pad=2.0)                 # the padded rectangle's ground
    assert sp == sb and gp[0] < gb[0] and gp[1] > gb[1] and gp[2] < gb[2] and gp[3] > gb[3]


def test_unambiguous_extent(tmp_path):
    """The pulse spacing's unambiguous extent across the line of sight: a backprojected image that reaches past it
    repeats each target there (defocused), and nowhere closer."""
    col = sim.make_collect(res=0.5, scene=60.0, r0=6e3, graze_deg=35.0)
    tg = np.array([[0.0, 0.0, 0.0], [10.0, 12.0, 0.0]])
    path = str(tmp_path / 'c.cphd')
    sim.write_cphd(path, col, sim.simulate(col, tg, np.ones(2)), LAT, LON, H0, heading=HEADING, scene=60.0)
    got = {}

    def plan(g):
        got.update(g)
        return dict(spacing=(0.4, 0.4), bounds=(-150.0, 150.0, -30.0, 30.0))
    o = fastsar.cphd._form_cphd(path, axes='los', window=False, backend='cpu', _plan=plan)
    K = got['S'].shape[1]
    ua, ur = planes.unambiguous(got['ant'], got['center'], got['e1'], got['e2'], got['fmin'] + (K - 1) * got['df'],
                                got['df'])
    assert 90 < ua < 120 and ur > 100                                # make_collect: 1.77 times the scene
    a = np.abs(o['image'])
    for t in io.ecf_to_local(sim.to_ecf(tg, LAT, LON, H0, HEADING), o['meta']):
        x, y = (t - o['origin']) @ o['e1'] / o['spx'], (t - o['origin']) @ o['e2'] / o['spy']
        i, j = int(round(x)), int(round(y))
        for k in (-1, 1):
            xe = x + k * ua / o['spx']
            w = a[int(round(xe)) - 12:int(round(xe)) + 13, j - 6:j + 7]
            u = np.unravel_index(np.argmax(w), w.shape)[0] + int(round(xe)) - 12
            assert abs(u - xe) < 0.03 * ua / o['spx'] and w.max() > 0.1 * a[i, j], (k, u - xe, w.max() / a[i, j])
            h = int(round(x + k * 0.5 * ua / o['spx']))
            mid = a[h - 12:h + 13, j - 6:j + 7]
            assert mid.max() < 0.01 * a[i, j]                        # half way: nothing


def test_regrid(scene):
    """A detected slant image on square pixels of its plane (cubic): the targets where the slant plane's map puts
    them; a complex image on its own grid (sinc) is itself; bounds keep the pixels within them."""
    out, b, tg, fr = scene['out'], scene['b'], scene['tg'], scene['fr']
    s2 = planes.to_slant(out, (0.48 / b['ba'], 0.48 / b['br']), margin=24)
    det = dict(s2, image=np.abs(s2['image']))
    px = 0.2
    sq = planes.regrid(det, px)
    assert sq['plane'] == 'slant' and sq['spx'] == sq['spy'] == px and sq['image'].dtype == np.float32
    k0, l0 = sq['scp_pixel']
    assert np.allclose(sq['origin'] + k0 * px * sq['e1'] + l0 * px * sq['e2'], sq['scp'])
    assert np.allclose(sq['e1'], s2['e1']) and np.allclose(sq['e2'], s2['e2'])
    i0, j0 = s2['scp_pixel']
    extent = np.array([-i0 * s2['spx'], (s2['image'].shape[0] - 1 - i0) * s2['spx'],
                       -j0 * s2['spy'], (s2['image'].shape[1] - 1 - j0) * s2['spy']])
    got = np.array([-k0 * px, (sq['image'].shape[0] - 1 - k0) * px, -l0 * px, (sq['image'].shape[1] - 1 - l0) * px])
    assert np.all(got[[0, 2]] >= extent[[0, 2]] - 1e-9) and np.all(got[[1, 3]] <= extent[[1, 3]] + 1e-9)
    assert np.all(np.abs(got - extent) < px)
    a, r = planes.ground_to_slant(fr, tg)
    for k in range(len(tg)):
        ie, je = a[k] / px + k0, r[k] / px + l0
        m = quality.point_target(sq['image'], (int(round(ie)), int(round(je))), px, px, half=16)
        assert abs(m['i'] - ie) < 0.25 and abs(m['j'] - je) < 0.25, (k, m['i'] - ie, m['j'] - je)
    same = planes.regrid(s2, (s2['spx'], s2['spy']))
    assert same['image'].shape == s2['image'].shape and same['scp_pixel'] == s2['scp_pixel']
    assert np.abs(same['image'] - s2['image']).max() < 1e-4 * np.abs(s2['image']).max()
    cut = planes.regrid(det, px, bounds=(-30.0, 40.0, -20.0, 25.0))
    k0, l0 = cut['scp_pixel']
    assert (k0, l0) == (150, 100) and cut['image'].shape == (351, 226)
    with pytest.raises(ValueError, match='slant-plane'):
        planes.regrid(out, px)
    with pytest.raises(ValueError, match='no pixel'):
        planes.regrid(det, px, bounds=(0.01, 0.02, 0.0, 1.0))


DEVICES = [pytest.param('cupy', marks=pytest.mark.cuda), 'jax', 'jax-blocks']


@pytest.fixture
def jax_path(monkeypatch):
    """resample_jax's interpolation for a device name: 'jax' the gather path, 'jax-blocks' the path a TPU runs."""
    def choose(lib):
        if lib.startswith('jax'):
            monkeypatch.setenv('FASTSAR_RESAMPLE_JAX', 'blocks' if 'blocks' in lib else 'gather')
        return lib.split('-')[0]
    return choose


def _close(got, ref, lib, tol, rms, flips=0):
    """A device result against the CPU's: the same kind of array as the input, the same zeros (but `flips` pixels at
    the edge of a mask), and differences under tol (largest) and rms of the largest sample."""
    from fastsar import _xp
    assert _xp.kind(got) == lib
    got = _xp.host(got)
    assert got.dtype == ref.dtype and got.shape == ref.shape
    same = (got == 0) == (ref == 0)
    assert np.count_nonzero(~same) <= flips
    d, s = np.abs(got - ref)[same], np.abs(ref).max()
    assert d.max() < tol * s and np.sqrt((d ** 2).mean()) < rms * s, (d.max() / s, np.sqrt((d ** 2).mean()) / s)


def _product(nx, ny, spx, spy, r0, turn, squint, wavelength=0.031):
    """A ground-plane product without its image: a track at range r0 and 35 degrees of grazing, squinted, and axes
    along the line of sight turned by `turn` (deg), the scene center at pixel (nx // 2, 2 ny // 5)."""
    t = np.linspace(-1.5, 1.5, 301)
    gr, sq = np.radians(35.0), np.radians(squint)
    scp = np.array([30.0, -20.0, 5.0])
    los = np.array([np.cos(gr) * np.sin(sq), np.cos(gr) * np.cos(sq), -np.sin(gr)])
    ant = scp - r0 * los + t[:, None] * np.array([7500.0, 300.0, -20.0])
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    e2 = np.array([c * los[0] - s * los[1], s * los[0] + c * los[1], 0.0]) / np.hypot(los[0], los[1])
    e1 = np.cross(e2, [0.0, 0.0, 1.0])
    fc = C / wavelength
    return dict(meta=dict(tx=ant, rcv=ant, tx_time=t), origin=scp - (nx // 2) * spx * e1 - (2 * ny // 5) * spy * e2,
                e1=e1, e2=e2, spx=spx, spy=spy, band=(fc - 1e8, fc + 1e8), plane='ground', scp=scp)


@pytest.mark.parametrize('lib', DEVICES)
def test_on_device(lib, need, jax_path):
    """deramp, to_slant (margin and mask) and to_ground on a CuPy and on a JAX image give the CPU's results. CuPy
    computes positions and phases in double as the CPU does; JAX in float32 about exact integers, which moves a
    sample in a hundred to the next row of the interpolation table (5e-4 of the largest sample)."""
    lib = jax_path(lib)
    xp, tol, rms, flips = (need('cupy'), 5e-6, 5e-6, 0) if lib == 'cupy' else (need('jax.numpy'), 2e-3, 2e-4, 2)
    nx, ny = 520, 610
    rng = np.random.default_rng(6)
    ref = _product(nx, ny, 0.5, 0.35, 10e3, 0.0, 20.0)
    ref['image'] = (rng.normal(size=(nx, ny)) + 1j * rng.normal(size=(nx, ny))).astype(np.complex64)
    # a copy: JAX before 0.7 can keep the host buffer of an array on its CPU device, and deramp writes ref's in place
    dev = dict(ref, image=xp.asarray(ref['image'].copy()))
    planes.deramp(ref), planes.deramp(dev)
    assert dev['baseband']
    _close(dev['image'], ref['image'], lib, 5e-6, 5e-6)
    valid = np.ones((nx, ny), bool)
    valid[: nx // 3, : ny // 2] = False
    sl, sd = (planes.to_slant(o, (0.45, 0.25), margin=24, valid=valid) for o in (ref, dev))
    assert 0.1 < (sl['image'] == 0).mean() < 0.9
    _close(sd['image'], sl['image'], lib, tol, rms, flips)
    sl, sd = (planes.to_slant(o, (0.45, 0.25)) for o in (ref, dev))
    _close(sd['image'], sl['image'], lib, tol, rms, flips)
    g = sl['ground']
    bk, bd = (planes.to_ground(o, g['origin'], g['e1'], g['e2'], (g['spx'], g['spy']), g['shape']) for o in (sl, sd))
    assert bk['image'].shape == (nx, ny)
    _close(bd['image'], bk['image'], lib, tol, rms)
    det, dd = dict(sl, image=np.abs(sl['image']) ** 2), dict(sd, image=abs(sd['image']) ** 2)
    for kernel in ('cubic', 'sinc'):
        bk, bd = (planes.to_ground(o, g['origin'], g['e1'], g['e2'], 0.3, (800, 700), kernel=kernel) for o in (det, dd))
        assert bk['image'].dtype == np.float32
        _close(bd['image'], bk['image'], lib, tol, rms)
    for kernel, img in (('cubic', (det, dd)), ('sinc', (sl, sd))):  # regrid: square pixels of the slant plane
        bk, bd = (planes.regrid(o, 0.2, kernel=kernel) for o in img)
        assert bk['image'].shape == bd['image'].shape and bk['scp_pixel'] == bd['scp_pixel']
        _close(bd['image'], bk['image'], lib, tol, rms)
    planes.deramp(ref, sign=+1), planes.deramp(dev, sign=+1)
    assert not dev['baseband']
    _close(dev['image'], ref['image'], lib, 5e-6, 5e-6)


@pytest.mark.parametrize('lib', DEVICES)
@pytest.mark.parametrize('turn, squint', [(0.0, 12.0), (33.0, -20.0)])
def test_deramp_phase_on_device(lib, need, turn, squint):
    """The phase deramp applies on a device against the CPU's in float64, over 12 km at 600 km and 31 mm: JAX works
    in float32 (a TPU has no fast float64), where the range itself holds to 0.03 m, 12 rad."""
    from fastsar import _xp
    xp = need('cupy') if lib == 'cupy' else need('jax.numpy')
    nx, ny, spx, spy = 1200, 1500, 10.0, 8.0
    assert nx * spx == ny * spy == 12e3
    out = _product(nx, ny, spx, spy, 600e3, turn, squint)
    ref = planes.deramp(dict(out, image=np.ones((nx, ny), np.complex128)))
    dev = planes.deramp(dict(out, image=xp.ones((nx, ny), xp.complex64)))
    err = np.angle(_xp.host(dev['image']) * np.conj(ref['image']))
    assert np.abs(err).max() < (1e-6 if lib == 'cupy' else 1e-3), np.abs(err).max()


@pytest.mark.parametrize('lib', DEVICES)
def test_blocks_on_device(lib, need, monkeypatch, jax_path):
    """Device memory that holds a few lines at a time gives the same image: many blocks, the last one short (CuPy)
    or moved back to keep its size (JAX), on an image that is a view."""
    lib = jax_path(lib)
    if lib == 'cupy':
        xp, tol, rms, flips = need('cupy'), 5e-6, 5e-6, 0
        monkeypatch.setenv('FASTSAR_CUDA_BLOCK_MB', '12')
    else:
        xp, tol, rms, flips = need('jax.numpy'), 2e-3, 2e-4, 2
        from fastsar import resample_jax
        monkeypatch.setattr(resample_jax, 'BLOCK', 1 << 16)
        monkeypatch.setattr(resample_jax, 'BLOCK_ROWS', 1 << 18)
    nx, ny = 310, 270
    rng = np.random.default_rng(7)
    ref = _product(nx, ny, 0.5, 0.35, 10e3, 0.0, -15.0)
    ref['image'] = (rng.normal(size=(nx, ny)) + 1j * rng.normal(size=(nx, ny))).astype(np.complex64)
    dev = dict(ref, image=xp.asarray(np.ascontiguousarray(ref['image'].T)).T)
    planes.deramp(ref), planes.deramp(dev)
    _close(dev['image'], ref['image'], lib, 5e-6, 5e-6)
    valid = np.ones((nx, ny), bool)
    valid[: nx // 3, : ny // 2] = False
    sl, sd = (planes.to_slant(o, (0.45, 0.25), margin=10, valid=valid) for o in (ref, dev))
    _close(sd['image'], sl['image'], lib, tol, rms, flips)
    g = sl['ground']
    bk, bd = (planes.to_ground(o, g['origin'], g['e1'], g['e2'], (g['spx'], g['spy']), g['shape']) for o in (sl, sd))
    _close(bd['image'], bk['image'], lib, tol, rms)


@pytest.mark.cuda
def test_small_gpu_gives_the_same_images(need, monkeypatch):
    """With a quarter of a megabyte of device memory to count on (FASTSAR_CUDA_BLOCK_MB), deramp, to_slant and
    to_ground give the images of a device with room, value for value: on a CuPy image, whose intermediate image
    then stays on the host, and for every placement process_cphd may ask for (source, intermediate and result each
    on the host or on the device), the host arrays crossing in blocks of a few lines."""
    cp = need('cupy')
    from fastsar import _xp
    nx, ny = 310, 270
    rng = np.random.default_rng(8)
    base = _product(nx, ny, 0.5, 0.35, 10e3, 0.0, -15.0)
    img = (rng.normal(size=(nx, ny)) + 1j * rng.normal(size=(nx, ny))).astype(np.complex64)
    valid = np.ones((nx, ny), bool)
    valid[: nx // 3, : ny // 2] = False

    def chain(put, cuda=None):
        """(baseband image, slant image, ground image, detected ground image), as host arrays."""
        o = dict(base, image=put(img.copy()))
        planes._deramp(o, _cuda=cuda is not None)
        bb = _xp.host(o['image']).copy()
        kw = {} if cuda is None else dict(_cuda=dict(mid=cuda[0], out=cuda[1]))
        sl = planes._to_slant(o, (0.45, 0.25), margin=10, valid=valid, **kw)
        where = None if cuda is None else 'cupy' if cuda[1] == 'device' else 'numpy'
        assert cuda is None or (o['image'] is None and _xp.kind(sl['image']) == where)
        g = sl['ground']
        slant = _xp.host(sl['image']).copy()
        det = abs(cp.asarray(sl['image']))                           # the device's amplitude in every case
        det = dict(sl, image=det if _xp.kind(sl['image']) == 'cupy' else det.get())
        bk = planes._to_ground(dict(sl), g['origin'], g['e1'], g['e2'], (g['spx'], g['spy']), g['shape'], **kw)
        gd = planes._to_ground(det, g['origin'], g['e1'], g['e2'], 0.3, (400, 350), **kw)
        return bb, slant, _xp.host(bk['image']), _xp.host(gd['image'])
    ref = chain(cp.asarray)
    assert planes._deramp(dict(base, image=img.copy()), _cuda=True)['image'].dtype == np.complex64
    monkeypatch.setenv('FASTSAR_CUDA_BLOCK_MB', '0.25')
    assert _xp.cuda_block() == 1 << 16
    cases = [(cp.asarray, None)] + [(put, (mid, out)) for put in (cp.asarray, np.asarray)
                                    for mid in ('host', 'device') for out in ('host', 'device')]
    for put, cuda in cases:
        for got, want in zip(chain(put, cuda), ref):
            assert got.dtype == want.dtype and np.array_equal(got, want), (put.__module__, cuda)
    monkeypatch.setenv('FASTSAR_CUDA_BLOCK_MB', '0.001')                 # not one line: said, with the sizes
    with pytest.raises(MemoryError, match='one line takes .* MB of device memory'):
        planes.to_slant(planes.deramp(dict(base, image=cp.asarray(img))), (0.45, 0.25))


def test_jax_joins_few_blocks_at_a_time(need, monkeypatch):
    """With little device memory an image's columns come in blocks of a few, and one program joined them all: JAX's compiler for a processor
    of two cores or more took 37 s over the 290 of the test below (0.02 s for 32), in which a suite once stood for ten minutes. At
    most 64 are joined at a time, and the image is that of the same blocks written to the host, bit for bit."""
    jnp = need('jax.numpy')
    from fastsar import _xp, autofocus, moving
    join, most = jnp.concatenate, []

    def concatenate(parts, axis=0, **kw):
        if axis:
            most.append(len(parts))
            assert len(parts) <= 64, 'too many blocks for one program'
        return join(parts, axis, **kw)
    monkeypatch.setattr(jnp, 'concatenate', concatenate)
    monkeypatch.setenv('FASTSAR_RESAMPLE_JAX', 'blocks')
    monkeypatch.setenv('FASTSAR_JAX_BLOCK_MB', '2')
    rng = np.random.default_rng(3)
    img = (rng.normal(size=(330, 290)) + 1j * rng.normal(size=(330, 290))).astype(np.complex64)
    o = planes.deramp(dict(_product(330, 290, 0.5, 0.35, 10e3, 0.0, 20.0), image=jnp.asarray(img)))
    a, b = (planes._to_slant(dict(o), (0.45, 0.25), margin=10, _jax=dict(mid=k, out=k))['image'] for k in ('device', 'host'))
    assert _xp.kind(a) == 'jax' and _xp.kind(b) == 'numpy' and np.array_equal(np.asarray(a), b)
    # the azimuth corrections, a column at a time
    monkeypatch.setenv('FASTSAR_JAX_BLOCK_MB', '0.02')
    img, phi = img[:64, :200], np.linspace(0.0, 2.0, 64)
    st, coef = np.array([0, 20]), rng.normal(size=(2, 200)).astype(np.float32)
    strips = (st, 40, 4, np.ones((2, 40), np.float32), np.linspace(-1.0, 1.0, 48).astype(np.float32), coef)
    with autofocus._via_jax():
        b = autofocus._apply(img, phi)
    assert np.array_equal(np.asarray(autofocus._apply(jnp.asarray(img), phi)), b)
    assert np.array_equal(np.asarray(moving._strips_jax(jnp.asarray(img), *strips)), moving._strips_jax(img, *strips))
    assert len(most) > 6 and max(most) == 64


@pytest.mark.parametrize('path', ['gather', 'blocks'])
def test_jax_images_on_the_host(path, need, monkeypatch):
    """deramp, to_slant and to_ground through JAX's device for images on the host (process_cphd's placement when
    the device cannot hold them): the source, the intermediate image and the result each on the host or on the
    device give the on-device result, with its zeros, whatever the block budget."""
    jnp = need('jax.numpy')
    from fastsar import _xp
    monkeypatch.setenv('FASTSAR_RESAMPLE_JAX', path)
    nx, ny = 330, 290
    rng = np.random.default_rng(41)
    base = _product(nx, ny, 0.5, 0.35, 10e3, 0.0, 20.0)
    img = (rng.normal(size=(nx, ny)) + 1j * rng.normal(size=(nx, ny))).astype(np.complex64)
    valid = np.ones((nx, ny), bool)
    valid[: nx // 3, : ny // 2] = False
    ref = planes.deramp(dict(base, image=jnp.asarray(img)))
    sl = planes.to_slant(dict(ref), (0.45, 0.25), margin=10, valid=valid)
    g = sl['ground']
    det = dict(sl, image=abs(sl['image']))
    gd = planes.to_ground(dict(det), g['origin'], g['e1'], g['e2'], 0.3, (500, 440))

    def same(got, want, kind):
        assert _xp.kind(got) == kind
        got, want = _xp.host(got), _xp.host(want)
        assert got.dtype == want.dtype and np.array_equal(got == 0, want == 0)
        assert np.abs(got - want).max() < 1e-5 * np.abs(want).max()
    for mb in (None, '2'):
        if mb:
            monkeypatch.setenv('FASTSAR_JAX_BLOCK_MB', mb)
        host = planes._deramp(dict(base, image=np.ascontiguousarray(img.T).T), _jax=True)       # a view, as a former's
        same(host['image'], ref['image'], 'numpy')
        for src in ('numpy', 'jax'):
            for mid in ('host', 'device'):
                for out in ('host', 'device'):
                    kind = 'numpy' if out == 'host' else 'jax'
                    o = dict(ref, image=_xp.host(ref['image']).copy() if src == 'numpy' else ref['image'])
                    s2 = planes._to_slant(o, (0.45, 0.25), margin=10, valid=valid, _jax=dict(mid=mid, out=out))
                    same(s2['image'], sl['image'], kind)
                    assert o['image'] is None                        # given up, so that the device can free it
                    o = dict(det, image=_xp.host(det['image']).copy() if src == 'numpy' else det['image'])
                    g2 = planes._to_ground(o, g['origin'], g['e1'], g['e2'], 0.3, (500, 440),
                                           _jax=dict(mid=mid, out=out))
                    same(g2['image'], gd['image'], kind)


def test_jax_line_too_long_for_the_device(need, monkeypatch):
    """A device that cannot hold one line of a resampling says what the line takes and what there is."""
    jnp = need('jax.numpy')
    from fastsar import resample
    monkeypatch.setenv('FASTSAR_JAX_BLOCK_MB', '0.01')
    src = np.ones((4, 3000), np.complex64)
    with pytest.raises(MemoryError, match='one line takes .* MB of device memory and 0.0 MB are available'):
        resample.lines(jnp.asarray(src), np.tile(np.arange(100.0), (4, 1)))
