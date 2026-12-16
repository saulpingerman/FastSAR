"""The range window of a collection's samples (io.range_window): frequency samples df apart hold one period
c / (2 df) of slant range about each pulse's scene reference point (SRP) and repeat it beyond. A 2022 Capella
dynamic stripmap's file holds 1.3 km of the 2.4 km its vendor imaged, and before the window was modelled form_cphd
painted the 1.3 km again over the rest. On the simulated moving-beam collections of moving_sim.py, cut as that
file is (each pulse holds the echoes of one period about its SRP and nothing of what lies beyond) and stating a
delay window their samples cannot hold:

(a) read_cphd reports the stated window and gives the period (meta['range_window'], meta['range_period']); a window that starts at the
    reference point, as ICEYE's files state theirs, is no reason for a note.
(b) form_cphd over an area wider than the period: the targets inside are where they are and as bright as in an
    image of the period alone; the area beyond is empty (zeros), where the mosaic without the window (form_mosaic
    on the periodic samples) shows the targets again one period away; a target at the window's edge, whose echo
    the file holds for part of its aperture, has no ghost one period nearer; the product states the window and
    the part of the grid it holds. The cuda and jax backends give the cpu image.
(c) A sliding spotlight (the SRPs move at a third of the platform's speed) the same.
(d) patch_history takes the same bins of each pulse with shared range profiles and without, and lays a gate
    longer than the period among zeros.
(e) A spotlight formed beyond its period is cut there too.
(f) Where the period's center moves with the pulses, the product's edge follows the exact pulse of each pixel's
    beam center.
"""
import numpy as np
import pytest

import fastsar
from fastsar import io, patches, quality, sim

import moving_sim as ms

C = ms.C
EXT = (60.0, 190.0)
pytestmark = pytest.mark.filterwarnings('ignore:the delay window the file states')     # (a) checks it; the rest read on


@pytest.fixture(scope='module', autouse=True)
def stand_in_reader():
    """io._open_cphd replaced by the simulator's reader while this module runs."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(io, '_open_cphd', ms.Reader)
        yield
    ms.FILES.clear()


def ground(dr, r0=5e3, graze=np.radians(30.0)):
    """Ground range (simulator x) of the point on the ground whose slant range exceeds the SRP line's by dr."""
    return np.sqrt((r0 + dr) ** 2 - (r0 * np.sin(graze)) ** 2) - r0 * np.cos(graze)


def scene(path, slide=1.0, **kw):
    """Targets by their slant range from the SRP line (the period is 99.93 m: +-49.97): the center, two inside, one
    beyond (which the cut file does not hold) and one 0.9 m inside the far edge, which leaves the window toward the
    ends of its aperture."""
    dr = np.array([0.0, 34.0, -38.0, 66.0, 49.05])
    y = np.array([0.0, 5.0, -8.0, 3.0, 12.0])
    tg = np.stack([ground(dr), y, np.zeros(5)], 1)
    amp = np.array([1.0, 0.8j, -0.6, 1.0, 0.9])
    c = ms.collection(path, tg, amp, slide=slide, crop=True, toa_stated=(2.77e-5, 4.74e-5), **kw)
    c.dr = dr
    return c


@pytest.fixture(scope='module')
def strip():
    return scene('window_strip.cphd')


def peak(out, c, n, half=12):
    """(peak amplitude over the target's own, distance of the peak from the target in pixels) of target n."""
    i, j = ms.to_pixels(out, out['meta'], c.tg[n:n + 1])[0]
    m = quality.point_target(out['image'], (round(i), round(j)), out['spx'], out['spy'], half=half)
    return m['peak'] / abs(c.amp[n]), float(np.hypot(m['i'] - i, m['j'] - j))


def at(out, c, n, dr, box=4):
    """The largest pixel within `box` pixels of where target n would lie `dr` m farther in slant range."""
    x = c.tg[n].copy()
    x[0] = ground(c.dr[n] + dr)
    i, j = np.round(ms.to_pixels(out, out['meta'], x[None])[0]).astype(int)
    return float(np.abs(out['image'][i - box:i + box + 1, j - box:j + box + 1]).max())


def test_reader_states_the_window(strip):
    period = C / (2 * strip.df)
    with pytest.warns(UserWarning, match='wider than the 100 m its frequency spacing holds'):
        col, meta = io.read_cphd('window_strip.cphd', meta=True)
    cen, width = meta['range_window'], meta['range_period']
    lo, hi = meta['pulses']                                          # (pulses without an echo at the ends are trimmed)
    assert abs(width - period) < 1e-9 and np.allclose(cen, strip.ref[lo:hi], atol=1e-6)     # about each pulse's SRP
    assert sum('wider than' in n for n in meta['notes']) == 1
    # the fields alone do not place the period: a window from the reference point on (ICEYE), one about it (Umbra)
    for t1, t2 in ((0.0, 0.92 / strip.df), (-0.45 / strip.df, 0.45 / strip.df)):
        off, note = io.range_window(np.full(7, t1), np.full(7, t2), strip.df, 7)
        assert note is None and not off.any()
    off, note = io.range_window(None, None, strip.df, 7)
    assert note is None and off.shape == (7,)


def check_image(out, c, ref, name):
    period = C / (2 * c.df)
    img = out['image']
    assert out['mode'] == 'moving'
    assert sum('range window' in n and 'left empty' in n for n in out['notes']) == 1, out['notes']
    rw = out['range_window']
    wide = EXT[1] * np.cos(c.graze)                                  # the grid's extent in slant range, about
    assert abs(rw['width'] - period) < 1e-9 and abs(rw['held'] - period / wide) < 0.03, (rw, period / wide)
    # inside: as in the image of the period alone
    for n in (0, 1, 2):
        a, d = peak(out, c, n)
        a0, d0 = peak(ref, c, n)
        print(f'  {name}: target {n} ({c.dr[n]:+.0f} m): peak {a:.4f} (the period alone {a0:.4f}), {d:.3f} px from its place')
        assert abs(a / a0 - 1) < 0.02 and abs(d - d0) < 0.05, (n, a, a0, d, d0)
    # beyond: empty, where the periodic samples would show the targets again
    for n, sign in ((1, -1), (2, +1), (4, -1)):
        assert at(out, c, n, sign * period, box=4 if n < 4 else 1) == 0.0, (n, sign)
    assert at(out, c, 3, 0.0) == 0.0                                 # the target beyond the window: not in the file
    i = np.arange(img.shape[0])[:, None]
    j = np.arange(img.shape[1])[None, :]
    x = out['origin'] + (i * out['spx'])[..., None] * out['e1'] + (j * out['spy'])[..., None] * out['e2']
    mid = 0.5 * (out['meta']['tx'] + out['meta']['rcv'])
    k = np.argmin(np.abs((x @ out['e1'])[..., None] - (mid @ out['e1'])[None, None, ::20]), axis=-1) * 20
    dr = np.linalg.norm(x - mid[k], axis=-1) - out['meta']['range_window'][k]
    far = np.abs(dr) > 0.5 * period + 1.0
    near = np.abs(dr) < 0.5 * period - 1.0
    assert far.any() and not np.abs(img[far]).any()
    assert np.count_nonzero(img[near]) > 0.999 * near.sum()
    # the edge target: at its place, with no ghost a period nearer
    a, d = peak(out, c, 4)
    ghost = at(out, c, 4, -period, box=1) / (a * abs(c.amp[4]))
    part = a / peak(out, c, 0)[0]                                    # of a target the file holds on every pulse
    print(f'  {name}: edge target: peak {part:.3f} of a whole aperture\'s, {d:.3f} px from its place; a period nearer '
          f'{20 * np.log10(max(ghost, 1e-9)):.0f} dB')
    assert 0.5 < part < 0.99 and d < 0.6 and ghost < 10 ** (-40 / 20), (part, d, ghost)


def test_moving_beam_beyond_the_period(strip):
    with pytest.warns(UserWarning, match='wider than'):
        out = fastsar.form_cphd('window_strip.cphd', backend='cpu', extent=EXT, patch=64)
        ref = fastsar.form_cphd('window_strip.cphd', backend='cpu', extent=(60.0, 110.0), patch=64)
    assert ref['range_window']['held'] == 1.0 and not any('left empty' in n for n in ref['notes'])
    check_image(out, strip, ref, 'cpu')
    # without the window the mosaic reads the period again: the targets a period away, as bright
    col, meta = io.read_cphd('window_strip.cphd', meta=True)
    fx = dict(S=col['S'], fmin=col['fmin'], df=col['df'], ref=meta['ref'])
    nx, ny = out['image'].shape
    period = C / (2 * strip.df)
    rep = dict(out, image=patches.form_mosaic(fx, col['ant'], out['origin'], nx, ny, out['spx'], out['spy'], out['e1'],
                                              out['e2'], patch=(64, 64), backend='cpu'))
    win = dict(out, image=patches.form_mosaic(dict(fx, window=(np.zeros(len(meta['ref'])), period)), col['ant'],
                                              out['origin'], nx, ny, out['spx'], out['spy'], out['e1'], out['e2'],
                                              patch=(64, 64), backend='cpu'))
    for n, sign in ((1, -1), (2, +1), (4, -1)):
        own, box = at(rep, strip, n, 0.0), 4 if n < 4 else 1
        r, w = at(rep, strip, n, sign * period, box) / own, at(win, strip, n, sign * period, box) / own
        print(f'  target {n}: a period away {20 * np.log10(r):+.1f} dB of the target without the window, '
              f'{20 * np.log10(max(w, 1e-9)):+.1f} dB with it')
        assert r > 0.2 and w < 10 ** (-35 / 20), (n, r, w)


@pytest.mark.parametrize('backend', [pytest.param('cuda', marks=pytest.mark.cuda), 'jax'])
def test_backends(strip, backend, request):
    if backend == 'jax':
        request.getfixturevalue('jax_cpu')
    with pytest.warns(UserWarning, match='wider than'):
        cpu = fastsar.form_cphd('window_strip.cphd', backend='cpu', extent=EXT, patch=64)
        out = fastsar.form_cphd('window_strip.cphd', backend=backend, extent=EXT, patch=64)
        ref = fastsar.form_cphd('window_strip.cphd', backend='cpu', extent=(60.0, 110.0), patch=64)
    check_image(out, strip, ref, backend)
    a, b = out['image'], cpu['image']
    err = 10 * np.log10(np.sum(np.abs(a - b) ** 2) / np.sum(np.abs(b) ** 2))
    print(f'  {backend} against cpu: {err:.1f} dB')
    assert err < -45 and np.array_equal(a == 0, b == 0)


def test_sliding_spotlight():
    c = scene('window_slide.cphd', slide=3.0, P=2000)
    with pytest.warns(UserWarning, match='wider than'):
        out = fastsar.form_cphd('window_slide.cphd', backend='cpu', extent=EXT, patch=64)
        ref = fastsar.form_cphd('window_slide.cphd', backend='cpu', extent=(60.0, 110.0), patch=64)
    check_image(out, c, ref, 'sliding spotlight')


def test_gate_paths(strip):
    """A patch that straddles the far edge of the window, gated from the shared profiles and from the samples
    themselves, and one longer than the period: the same history, zero where the file holds nothing."""
    col, meta = io.read_cphd('window_strip.cphd', meta=True)
    period = C / (2 * strip.df)
    P = len(meta['ref'])
    fx = dict(S=col['S'], fmin=col['fmin'], df=col['df'], ref=meta['ref'], window=(np.zeros(P), period))
    e2 = np.array([0.0, 1.0, 0.0])                                   # read_cphd's frame: y along ground range
    c = ground(45.0) * e2
    pts = c + np.linspace(-12, 12, 9)[:, None] * e2
    lo, hi = 300, 1100
    a = patches.patch_history(fx, col['ant'], c, pts, lo, hi)
    b = patches.patch_history(fx, col['ant'], c, pts, lo, hi, prof=patches.range_profiles(fx))
    plain = patches.patch_history({k: v for k, v in fx.items() if k != 'window'}, col['ant'], c, pts, lo, hi)
    assert a[0].shape == b[0].shape == plain[0].shape and a[2:] == b[2:] == plain[2:]
    err = 10 * np.log10(np.sum(np.abs(a[0] - b[0]) ** 2) / np.sum(np.abs(a[0]) ** 2))
    cut = 10 * np.log10(np.sum(np.abs(a[0] - plain[0]) ** 2) / np.sum(np.abs(plain[0]) ** 2))
    print(f'  the gate from the profiles against the gate from the samples: {err:.1f} dB; against no window {cut:.1f} dB')
    assert err < -50 and cut > -20                                   # the window took the far part of the gate away
    # the profile of the gated history: the edge target inside the window, nothing past it
    q = np.fft.ifft(a[0], axis=1)
    n = q.shape[1]
    r = (np.fft.fftfreq(n) * n) * C / (2 * n * a[3]) + 45.0          # slant range from the SRP line, about
    p = (np.abs(q) ** 2).mean(0)
    q0 = np.fft.ifft(plain[0], axis=1)
    p0 = (np.abs(q0) ** 2).mean(0)
    edge = p[(r > 47) & (r < 50)].max()
    print(f'  past the window\'s edge, over the edge target: {10 * np.log10(p[(r > 58) & (r < 66)].max() / edge):.1f} dB with the '
          f'window, {10 * np.log10(p0[(r > 58) & (r < 66)].max() / edge):.1f} dB without')
    assert p[(r > 58) & (r < 66)].max() < 0.02 * edge < 0.2 * p0[(r > 58) & (r < 66)].max()
    # a gate longer than the period: laid among zeros, on a finer frequency grid
    c0 = np.zeros(3)
    wide = c0 + np.linspace(-80, 80, 9)[:, None] * e2
    w = patches.patch_history(fx, col['ant'], c0, wide, lo, hi)
    assert w[3] < col['df'] and patches.window_cover(fx, col['ant'], wide, lo, hi) == 1.0
    q = np.fft.ifft(w[0], axis=1)
    n = q.shape[1]
    r = (np.fft.fftfreq(n) * n) * C / (2 * n * w[3])
    p = (np.abs(q) ** 2).mean(0)
    inside = p[np.abs(r) < 0.5 * period - 2].max()
    assert p[np.abs(r) > 0.5 * period + 4].max() < 1e-2 * inside
    assert patches.window_cover(fx, col['ant'], ground(120.0) * e2 + np.linspace(-10, 10, 9)[:, None] * e2, lo, hi) == 0.0


def test_window_edge_of_a_long_collection():
    """The window's edge in the product where the period's center moves with the pulses, as a sliding spotlight's
    scene reference points make it (a centimeter of range a pulse on a 2022 Capella dynamic stripmap): the pulse of
    a pixel's beam center is found between the few hundred pulses the beam is evaluated at, and the edge lies where
    the exact pulse puts it. Taken at the nearest of those pulses it would lie up to 2 m off."""
    from fastsar import cphd
    P, dy, R = 120000, 0.75, 5.5e5
    y = (np.arange(P) - P / 2) * dy
    ant = np.stack([y, np.full(P, -R), np.zeros(P)], 1)              # a straight track; the ground along x and y
    wcen = R + 0.018 * (np.arange(P) - P / 2)                        # the period's center: 1.8 cm of range a pulse
    width = 1300.0
    beam = lambda idx, pts: (np.asarray(pts)[None, :, 0] - 0.2 * y[idx][:, None]) / 50.0      # the center at x = 0.2 y
    ksub = np.unique(np.linspace(0, P - 1, 513).astype(np.int64))
    x = np.linspace(-8000.0, 8000.0, 41)
    k = cphd._center_pulse(beam, ksub, np.stack([x, 0 * x, 0 * x], 1))
    exact = x / 0.2 / dy + P / 2
    assert np.abs(k - exact).max() < 0.01, np.abs(k - exact).max()   # pulses; the subset is 234 pulses apart
    # the mask's edge on a grid: where the range from the beam-center pulse leaves the period
    nx, ny, spx, spy = 20000, 2000, 0.8, 1.0                         # 16 km of track at a real pixel's size
    origin, e1, e2 = np.array([-8000.0, -1000.0, 0.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    img = np.ones((nx, ny), np.int8)
    notes = []
    held = cphd._range_window(img, wcen, width, ant, origin, nx, ny, spx, spy, e1, e2, lambda p: cphd._center_pulse(beam, ksub, p), notes)
    xi = origin[0] + spx * np.arange(nx)
    ke = xi / 0.2 / dy + P / 2
    yk = (ke - P / 2) * dy
    # |(x, yg, 0) - (yk, -R, 0)| = wcen(ke) -+ width / 2 on each row: the two edges' ground coordinates, in pixels
    edges = [(np.sqrt((0.018 * (ke - P / 2) + R + sgn * width / 2) ** 2 - (xi - yk) ** 2) - R - origin[1]) / spy for sgn in (-1, +1)]
    rows = [i for i in range(0, nx, 50) if (img[i] != 0).any()]
    lo = np.array([np.flatnonzero(img[i] != 0)[0] for i in rows])             # the first pixel held, and the one past the last
    hi = np.array([np.flatnonzero(img[i] != 0)[-1] + 1 for i in rows])
    checked = 0
    for found, edge in ((lo, edges[0][rows]), (hi, edges[1][rows])):
        inside = (edge > 2) & (edge < ny - 2)
        checked += int(inside.sum())
        assert np.abs(found - edge)[inside].max() < 1.0, np.abs(found - edge)[inside].max()
    assert checked > 200
    assert 0 < held < 1 and len(notes) == 1


def test_spotlight_beyond_the_period():
    """A spotlight's samples are as periodic: form_cphd over more than the period leaves the rest empty and says
    so, and the part inside is the image as formed."""
    col = sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    period = C / (2 * col.df)
    rng = np.random.default_rng(3)
    tg = np.stack([rng.uniform(-15, 15, 6), rng.uniform(-15, 15, 6), np.zeros(6)], 1)
    S = sim.simulate_brute(col, tg, np.ones(6)).astype(np.complex64)
    P, K = S.shape
    t = np.arange(P) / 1000.0
    ant = ms.ecf(col.ant)
    srp = np.repeat(ms.SRP0[None], P, 0)
    r = np.linalg.norm(ant - srp, axis=1)
    NS = ms.NS
    pvp = dict(TxPos=ant, RcvPos=ant, SRPPos=srp, SC0=np.full(P, col.fmin), SCSS=np.full(P, col.df), TxTime=t,
               RcvTime=t + 2 * r / C)
    meta = NS(Data=NS(Channels=[NS(NumVectors=P, NumSamples=K, Identifier='VV')]),
              Channel=NS(Parameters=[NS(Polarization=NS(TxPol='V', RcvPol='V'))]),
              Global=NS(DomainType='FX', SGN=-1), CollectionID=NS(CollectorName='SIMULATED', RadarMode=NS(ModeType='SPOTLIGHT')),
              SceneCoordinates=NS(IARP=NS(ECF=ms.XYZ(ms.SRP0)), ImageArea=None, ReferenceSurface=None))
    ms.FILES['window_spot.cphd'] = dict(meta=meta, pvp=pvp, S=S)
    kw = dict(backend='cpu', spacing=0.4, axes='los', aperture='full')
    graze = np.arcsin(col.ant[P // 2, 2] / np.linalg.norm(col.ant[P // 2]))
    side = 3.0 * period / np.cos(graze)                              # three periods of slant range on the ground
    wide = fastsar.form_cphd('window_spot.cphd', extent=(40.0, side), **kw)
    own = fastsar.form_cphd('window_spot.cphd', extent=(40.0, 0.6 * period / np.cos(graze)), **kw)
    assert own['range_window']['held'] == 1.0 and not any('range window' in n for n in own['notes'])
    assert abs(wide['range_window']['held'] - 1 / 3) < 0.03
    assert sum('range window' in n and 'left empty' in n for n in wide['notes']) == 1
    img = wide['image']
    j = np.arange(img.shape[1])
    x = wide['origin'] + (img.shape[0] // 2) * wide['spx'] * wide['e1'] + (j * wide['spy'])[:, None] * wide['e2']
    a0 = 0.5 * (wide['meta']['tx'] + wide['meta']['rcv'])[P // 2]
    dr = np.linalg.norm(x - a0, axis=1) - wide['meta']['range_window'][P // 2]
    assert not np.abs(img[:, np.abs(dr) > 0.5 * period + 0.5]).any()
    assert np.abs(img[:, np.abs(dr) < 0.5 * period - 0.5]).all()
    assert abs(np.abs(img).max() / np.abs(own['image']).max() - 1) < 0.06     # (the brightest pixel of two lattices)
    # the SICD states the part held as its ValidData polygon (ImageData in pixels, GeoData in latitude and
    # longitude): every pixel outside it is 0 and all but its edges inside it are not; a grid the samples hold
    # whole states none
    from fastsar import products, rgiqe
    sm, a = products.sicd_meta(wide)
    rc = np.asarray(sm.ImageData.ValidData.get_array(), np.float64)
    ll = sm.GeoData.ValidData.get_array()
    assert 3 <= len(rc) <= 100 and ll.shape == (len(rc), 2) and rc[0, 0] == rc[:, 0].min()
    rows, cols = np.meshgrid(np.arange(a.shape[0]), np.arange(a.shape[1]), indexing='ij')
    px = np.stack([rows, cols], -1).reshape(-1, 2).astype(float)
    grow = rc + np.sign(rc - rc.mean(0))                            # (the vertices are pixel centers: one pixel out)
    inside = rgiqe._in_polygon(px, rc).reshape(a.shape)
    assert not np.abs(a[~rgiqe._in_polygon(px, grow).reshape(a.shape)]).any() and np.mean(a[inside] != 0) > 0.98
    assert products.sicd_meta(own)[0].ImageData.ValidData is None
