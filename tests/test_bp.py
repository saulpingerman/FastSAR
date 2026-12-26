"""Exact backprojection onto points: each backend against a float64 NumPy reference that range compresses at 64x
and interpolates linearly, monostatic and bistatic, at airborne and orbital range; and agreement with factorized
backprojection on its own grid."""
from types import SimpleNamespace

import numpy as np
import pytest

import fastsar
from fastsar import sim, bp
from fastsar.api import _window

C = 299792458.0
BACKENDS = ['cpu', 'jax', pytest.param('cuda', marks=pytest.mark.cuda)]
GRID = dict(nx=128, ny=128, spx=0.5, spy=0.5, e1=(0.0, 1.0, 0.0), e2=(1.0, 0.0, 0.0))


def rel_db(a, b):
    g = np.vdot(a.ravel(), b.ravel()) / np.vdot(a.ravel(), a.ravel())
    return 10 * np.log10(np.sum(np.abs(g * a - b) ** 2) / np.sum(np.abs(b) ** 2))


def reference(S, tx, rcv, fmin, df, pts, os_=64):
    P, K = S.shape
    nfft = 1 << int(np.ceil(np.log2(os_ * K)))
    rc = bp.range_compress(S.astype(np.complex128), nfft)
    out = np.zeros(len(pts), complex)
    for p in range(P):
        dR = np.linalg.norm(pts - tx[p], axis=1) - np.linalg.norm(tx[p])
        if rcv is not None:
            dR = 0.5 * (dR + np.linalg.norm(pts - rcv[p], axis=1) - np.linalg.norm(rcv[p]))
        t = dR * 2 * df * nfft / C + nfft // 2
        i = np.floor(t).astype(int); w = t - i
        out += (rc[p, i] * (1 - w) + rc[p, i + 1] * w) * np.exp(2j * np.pi * 2 * (fmin + (K // 2) * df) / C * dR)
    return out


@pytest.fixture(scope='module')
def draws():
    """The random scenes of every check, drawn in the order of the original script from one generator."""
    rng = np.random.default_rng(3)
    cases = []
    for r0 in (5e3, 600e3):
        tg = np.stack([rng.uniform(-15, 15, 12), rng.uniform(-15, 15, 12), rng.uniform(-3, 3, 12)], 1)
        amp = rng.standard_normal(12) + 1j * rng.standard_normal(12)
        for bistatic in (False, True):
            pts = np.concatenate([tg + rng.normal(0, 0.3, tg.shape), rng.uniform(-20, 20, (500, 3))])
            cases.append((r0, bistatic, tg, amp, pts))
    tg30 = np.stack([rng.uniform(-25, 25, 30), rng.uniform(-25, 25, 30), np.zeros(30)], 1)
    amp30 = rng.standard_normal(30) + 1j * rng.standard_normal(30)
    amp8 = rng.standard_normal(8) + 1j
    return SimpleNamespace(cases=cases, tg30=tg30, amp30=amp30, amp8=amp8)


@pytest.fixture(scope='module')
def point_cases(draws):
    """Monostatic and bistatic phase histories at 5 and 600 km with their float64 references."""
    out = []
    for r0, bistatic, tg, amp, pts in draws.cases:
        col = sim.make_collect(res=0.5, scene=40.0, r0=r0)
        tx = col.ant
        rcv = None
        if bistatic:
            rcv = col.ant + np.array([0.0, 0.0, 0.02 * r0]) + np.array([0.0, 1.0, 0.0]) * np.linspace(-0.01, 0.01, len(col.ant))[:, None] * r0
        # phase history for the actual geometry (bistatic delays in the CPHD convention)
        f = col.freqs
        S = np.zeros((col.Np, col.K), complex)
        for x, a in zip(tg, amp):
            dR = np.linalg.norm(x - tx, axis=1) - np.linalg.norm(tx, axis=1)
            if rcv is not None:
                dR = 0.5 * (dR + np.linalg.norm(x - rcv, axis=1) - np.linalg.norm(rcv, axis=1))
            S += a * np.exp(-4j * np.pi * f[None, :] / C * dR[:, None])
        wp, wk = _window(*S.shape)
        ref = reference(S * wp[:, None] * wk[None, :], tx, rcv, col.fmin, col.df, pts)
        out.append(SimpleNamespace(r0=r0, bistatic=bistatic, col=col, tx=tx, rcv=rcv, S=S, pts=pts, ref=ref))
    return out


@pytest.mark.parametrize('b', BACKENDS)
def test_against_reference(point_cases, b):
    bad = []
    for c in point_cases:
        img = fastsar.backproject(c.S, c.tx, c.col.fmin, c.col.df, c.pts, rcv=c.rcv, backend=b, upsample=16)
        e = rel_db(img, c.ref)
        print(f'{b}: range {c.r0 / 1e3:.0f} km, {"bistatic" if c.bistatic else "monostatic"}: {e:.1f} dB', flush=True)
        if not e < -50:
            bad.append((c.r0, c.bistatic, b, e))
    assert not bad, bad


@pytest.fixture(scope='module')
def ffbp_exact(draws):
    """Factorized and exact backprojection on the same grid."""
    col = sim.make_collect(res=0.5, scene=60.0, r0=20e3)
    S = sim.simulate_brute(col, draws.tg30, draws.amp30).astype(np.complex64)
    ff = fastsar.form_image(S, col.ant, col.fmin, col.df, **GRID, backend='cpu')
    ex = fastsar.backproject(S, col.ant, col.fmin, col.df, fastsar.plane_points(**GRID), backend='cpu', upsample=16)
    return ff, ex


def test_ffbp_vs_exact(ffbp_exact):
    ff, ex = ffbp_exact
    e = rel_db(ff, ex)
    print(f'ffbp vs exact backprojection on the ffbp grid: {e:.1f} dB')
    assert e < -40, e


@pytest.fixture(scope='module')
def moving(draws):
    """A moving reference point: each pulse compensated to its own point along the track."""
    col = sim.make_collect(res=0.5, scene=60.0, r0=8e3)
    srp = np.zeros((col.Np, 3)); srp[:, 1] = np.linspace(-20, 20, col.Np)
    f = col.freqs
    S0 = np.zeros((col.Np, col.K), complex); S1 = np.zeros_like(S0)
    for x, a in zip(draws.tg30[:8], draws.amp8):
        r = np.linalg.norm(x - col.ant, axis=1)
        S0 += a * np.exp(-4j * np.pi * f[None, :] / C * (r - np.linalg.norm(col.ant, axis=1))[:, None])
        S1 += a * np.exp(-4j * np.pi * f[None, :] / C * (r - np.linalg.norm(col.ant - srp, axis=1))[:, None])
    pts = fastsar.plane_points(64, 64, 0.5, 0.5, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    fixed = fastsar.backproject(S0, col.ant, col.fmin, col.df, pts, backend='cpu')
    return SimpleNamespace(col=col, srp=srp, S1=S1, pts=pts, fixed=fixed)


@pytest.mark.parametrize('b', BACKENDS)
def test_moving_reference(moving, b):
    """Backprojection with the per-pulse reference ranges gives the image of the fixed-reference data."""
    col = moving.col
    e = rel_db(fastsar.backproject(moving.S1, col.ant, col.fmin, col.df, moving.pts,
                                   ref=np.linalg.norm(col.ant - moving.srp, axis=1), backend=b), moving.fixed)
    print(f'{b}: moving reference point vs fixed: {e:.1f} dB')
    assert e < -55, e


def test_gain(ffbp_exact):
    """backproject has the gain of form_image (the plain sum over pulses and samples)."""
    ff, ex = ffbp_exact
    g = np.vdot(ff.ravel(), ex.ravel()) / np.vdot(ff.ravel(), ff.ravel())
    print(f'backproject / form_image gain: {abs(g):.4f}')
    assert abs(abs(g) - 1) < 0.02, g


def test_range_periodic():
    """A frequency-domain phase history is periodic in range: a scatterer 0.7 of the unambiguous range c / (2 df)
    from the reference range focuses as well as one at the reference point."""
    col = sim.make_collect(res=1.0, scene=30.0, r0=5e3)
    L = C / (2 * col.df)
    for off in (0.0, 0.7 * L):
        x = np.array([[off * np.cos(np.deg2rad(30)), 0.0, 0.0]])     # along ground range; slant offset about 0.7 L
        S = sim.simulate_brute(col, x, np.ones(1))
        v = fastsar.backproject(S, col.ant, col.fmin, col.df, x, backend='cpu')[0]
        if off == 0.0:
            v0 = v
        print(f'scatterer {off:6.1f} m from the reference in ground range: |image| / |image at the reference| = {abs(v) / abs(v0):.4f}')
    assert abs(abs(v) / abs(v0) - 1) < 0.02


def test_blocks_of_points_far_apart():
    """bp._order with a reach: every point once, every block within the reach, and a compact set's blocks as without it."""
    rng = np.random.default_rng(3)
    far = np.concatenate([rng.uniform(-4e4, 4e4, (300, 3)) * [1, 1, 0.02], rng.uniform(-50, 50, (700, 3)), np.full((600, 3), 9e3)])
    for reach in (300.0, 2000.0):
        index, mask, cen, d = bp._order(far, reach)
        assert np.array_equal(np.sort(index[mask]), np.arange(len(far)))
        assert np.linalg.norm(d, axis=-1).max() <= reach * 1.001
        np.testing.assert_allclose(cen[:, None] + d, far[index].reshape(-1, 256, 3), atol=1e-3)
    x, y = np.meshgrid(np.arange(96) * 2.0, np.arange(130) * 1.5, indexing='ij')
    grid = np.stack([x, y, 0 * x], -1)
    for pts in (grid, grid.reshape(-1, 3), rng.uniform(-100, 100, (3000, 3))):
        for a, b in zip(bp._order(pts), bp._order(pts, bp._reach(64.0))):
            assert np.array_equal(a, b)


@pytest.mark.parametrize('b', ['jax', pytest.param('cuda', marks=pytest.mark.cuda)])
@pytest.mark.parametrize('trop', [False, True])
def test_scattered_points_against_the_cpu(b, trop):
    """Few points over 60 km, 600 km from the antenna: the phase of the cpu backend's float64 to a degree, with a troposphere too."""
    rng = np.random.default_rng(8)
    P, K, f0, df = 64, 256, 9.6e9 if not trop else 1.25e9, 2e3
    ant = np.stack([np.linspace(-2e3, 2e3, P), np.full(P, -4.2e5), np.full(P, 4.3e5)], 1)
    S = (rng.normal(size=(P, K)) + 1j * rng.normal(size=(P, K))).astype(np.complex64)
    pts = rng.uniform(-3e4, 3e4, (25, 3)) * [1, 1, 0]
    pts[:, 2] = rng.uniform(0, 1000, 25)
    kw = {}
    if trop:
        from fastsar import io
        o = io.geodetic_to_ecf(35.0, -106.0, 0.0)
        la, lo = np.radians(35.0), np.radians(-106.0)
        R = np.array([[-np.sin(lo), np.cos(lo), 0], [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                      [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])
        a = ant @ R + o
        kw = dict(troposphere=dict(delay=io.troposphere_delay(a, a, np.broadcast_to(o, a.shape)), origin=o, R=R))
    ref, got = (bp.backproject(S, ant, f0, df, pts, backend=x, **kw) for x in ('cpu', b))
    strong = np.abs(ref) > 0.3 * np.abs(ref).max()
    ph = np.degrees(np.angle(got * np.conj(ref)))[strong]
    assert strong.sum() > 5 and np.abs(ph).max() < 1.5, np.abs(ph).max()


def test_troposphere_over_relief_within_a_block():
    """Points a few hundred meters apart in height at C band with a troposphere, whose offset is not linear in height: the phase of
    the cpu backend's float64 to a degree. (Points that shared a block were up to 5 degrees off.)"""
    from fastsar import io, sim
    P, K, f0, df, R0, g = 64, 128, 5.405e9, 5e5, 9e5, np.radians(55.0)
    th = np.radians(np.linspace(-0.15, 0.15, P))
    ant = R0 * np.stack([np.cos(g) * np.sin(th), -np.cos(g) * np.cos(th), np.full(P, np.sin(g))], 1)
    kw = dict(troposphere=dict(delay=np.full(P, 2 * 2.4 / np.sin(g) / 299792458.0), origin=io.geodetic_to_ecf(35.0, -118.0, 0.0),
                               R=sim.enu_axes(35.0, -118.0)))
    f, worst = f0 + df * np.arange(K), []
    for dh in (50.0, 150.0, 300.0):
        q = np.array([[0.0, 0.0, 0.0], [50.0, 85.0, dh]])
        ref = np.linalg.norm(ant - q[0], axis=1)
        S = sum(np.exp(-4j * np.pi / 299792458.0 * (np.linalg.norm(ant - p, axis=1) - ref)[:, None] * f) for p in q).astype(np.complex64)
        a, b = (bp.backproject(S, ant, f0, df, q, ref=ref, backend=x, window=False, **kw) for x in ('cpu', 'jax'))
        worst.append(np.abs(np.degrees(np.angle(b / a))).max())
    print('worst phase against the cpu, 50, 150 and 300 m of relief: ' + ', '.join(f'{w:.2f}' for w in worst), 'degrees')
    assert max(worst) < 1.0


def _hills(f0, n=70):
    """A 150-pulse collection of random echoes at f0 and a grid of n x n points a meter apart over ground of 3 m relief."""
    rng, P, K = np.random.default_rng(6), 150, 128
    th = np.radians(np.linspace(-1.0, 1.0, P))
    ant = 1e4 * np.stack([np.sin(th), -0.8 * np.cos(th), np.full(P, 0.6)], 1)
    df = 150e6 / K * min(1.0, f0 / 1e9)
    S = (rng.normal(size=(P, K)) + 1j * rng.normal(size=(P, K))).astype(np.complex64)
    i = np.arange(n)[:, None]
    return S, ant, f0, df, fastsar.plane_points(n, n, 1.0, 1.0, height=3 * np.sin(i / 9.0) * np.cos(i.T / 7.0))


@pytest.mark.parametrize('beam', [False, True], ids=['window', 'beam'])
@pytest.mark.parametrize('shape', ['grid', 'list'])
@pytest.mark.parametrize('b', BACKENDS)
def test_points_without_a_height(b, shape, beam):
    """A point whose height is NaN or infinite is NaN, and every other point has the value it has beside a finite one, to the
    rounding of its block's float32 offsets. (On jax and cuda, and on the cpu under a beam, its 256 neighbors were lost; one at
    the grid's center also set the shape of all blocks.) A grid keeps its blocks, so its two images are compared. A list's points are
    put into other blocks, whose own rounding is all that differs, by 5e-4 to 1.1e-3 of the peak at worst with their order and the
    machine: there the image is held to the cpu's, in double precision, from which it is no farther than the one without gaps (6e-4
    at worst, 3e-4 rms)."""
    S, ant, f0, df, pts = _hills(9.6e9)
    kw = dict(backend=b)
    if beam:
        kw['beam'] = dict(d=np.tile([1.0, 0.0, 0.0], (len(ant), 1)), s=-ant[:, 0] / 1e4, width=0.02, window=0.5)
    gone = np.zeros(pts.shape[:2], bool)
    gone[3, 5] = gone[35, 35] = gone[36, 35] = gone[69, 0] = True
    gone[16:32, 32:48] = True                                    # (a whole block among them)
    if shape == 'list':
        order = np.random.default_rng(1).permutation(gone.size)
        pts, gone = pts.reshape(-1, 3)[order], gone.ravel()[order]
    ref = fastsar.backproject(S, ant, f0, df, pts, **(dict(kw, backend='cpu') if shape == 'list' else kw))
    assert np.isfinite(ref).all()
    for v in (np.nan, np.inf):
        q = pts.copy()
        q[gone, 2] = v
        got = fastsar.backproject(S, ant, f0, df, q, **kw)
        assert np.isnan(got[gone]).all() and np.isfinite(got[~gone]).all()
        off = np.abs(got - ref)[~gone]
        if shape == 'list':
            assert off.max() < 2e-3 * np.abs(ref).max() and (off ** 2).mean() < 5e-4 ** 2 * (np.abs(ref) ** 2).mean()
        else:
            assert off.max() < 1e-3 * np.abs(ref).max()
    assert np.isnan(fastsar.backproject(S, ant, f0, df, pts[:3] * np.nan, **kw)).all()


@pytest.mark.parametrize('b', BACKENDS)
def test_a_point_without_a_height_under_a_troposphere(b):
    """The same with troposphere=, which moves every point by its own delay: the point is NaN, the others keep their values. (On the cpu
    the delay at a point that is nowhere was an IndexError.)"""
    from fastsar import io
    S, ant, f0, df, pts = _hills(9.6e9)
    o = io.geodetic_to_ecf(35.0, -118.0, 0.0)
    up = o / np.linalg.norm(o)
    east = np.array([-up[1], up[0], 0.0]) / np.hypot(*up[:2])
    kw = dict(backend=b, troposphere=dict(delay=np.full(len(ant), 2.6e-8), origin=o, R=np.stack([east, np.cross(up, east), up])))
    ref = fastsar.backproject(S, ant, f0, df, pts, **kw)
    for v in (np.nan, np.inf):
        q = pts.copy()
        q[3, 5, 2] = q[35, 35, 2] = q[69, 0, 0] = v
        gone = ~np.isfinite(q).all(-1)
        got = fastsar.backproject(S, ant, f0, df, q, **kw)
        assert gone.sum() == 3 and np.isnan(got[gone]).all()
        assert np.abs(got - ref)[~gone].max() < 1e-3 * np.abs(ref).max()
        assert np.isnan(fastsar.backproject(S, ant, f0, df, q[3, 5], **kw))
        assert np.isfinite(fastsar.backproject(S, ant, f0, df, q[3, 6], **kw))


@pytest.mark.parametrize('b', BACKENDS)
def test_a_jump_along_the_ground_at_the_center(b):
    """Two parts of a scene 3 km apart in one grid that meet at its center column or row, where the shape of the blocks is measured: the
    jump is no void, and the blocks end at it. (Taken for one, they ran across it, and the image was off by -34 dB at 1.27 GHz.)"""
    S, ant, f0, df, pts = _hills(1.27e9, 85)
    for axis in (0, 1):
        q = pts[:71] if axis else pts[:, :71]
        q = q.copy()
        half = [slice(None), slice(None)]
        half[axis] = slice(q.shape[axis] // 2 + 1, None)
        q[tuple(half) + (1,)] += 3000.0
        ref = fastsar.backproject(S, ant, f0, df, q, backend='cpu')
        got = fastsar.backproject(S, ant, f0, df, q, backend=b)
        assert np.abs(got - ref).max() < 1e-3 * np.abs(ref).max(), axis


@pytest.mark.parametrize('shape', ['grid', 'list'])
@pytest.mark.parametrize('b', BACKENDS)
def test_voids_leave_their_neighbors(b, shape):
    """Points whose height is a void's code (-9999, -32768) do not degrade those that share their block, at 435 MHz too, where a
    block may reach 8 km: the others' values as beside ground. (They differed by up to -46 dB of the image's peak.)"""
    S, ant, f0, df, pts = _hills(435e6)
    void = np.zeros(pts.shape[:2], bool)
    void[3, 5] = void[35, 35] = void[36, 35] = void[69, 0] = void[20:29, 35:60] = True
    if shape == 'list':
        order = np.random.default_rng(1).permutation(void.size)
        pts, void = pts.reshape(-1, 3)[order], void.ravel()[order]
    ref = fastsar.backproject(S, ant, f0, df, pts, backend=b)
    for code in (-9999.0, -32768.0, np.random.default_rng(2).choice([-9999.0, -32768.0], void.sum())):
        q = pts.copy()
        q[void, 2] = code
        got = fastsar.backproject(S, ant, f0, df, q, backend=b)
        assert np.abs(got - ref)[~void].max() < 1e-4 * np.abs(ref).max()


def test_blocks_beside_voids():
    """bp._order with voids and points that are not finite: every point once, the ground's points as near their block's center as
    without them, and the same blocks as before where there are none, whatever the relief."""
    rng = np.random.default_rng(3)
    i, j = np.arange(130)[:, None], np.arange(200)[None]
    grids = [bp.plane_points(130, 200, 2.0, 3.0, height=h * np.sin(i / 11.0) * np.cos(j / 17.0)) for h in (0.0, 30.0, 800.0)]
    for pts in grids + [rng.uniform(-100, 100, (3000, 3)), rng.uniform(-3e3, 3e3, (3000, 3)) * [1, 1, 0.03]]:
        plain = bp._order(pts, 5e3)
        assert bp._voids(pts[..., :3].reshape(-1, 3)[plain[0]].reshape(-1, 256, 3),
                         np.ptp(pts.reshape(-1, 3)[plain[0]].reshape(-1, 256, 3), axis=1)) == (None, None)
        bad = rng.random(pts.shape[:-1]) < 0.02
        if pts.ndim == 3:
            bad[60:90, 90:140] = True
        for code in (np.nan, -9999.0, rng.choice([-9999.0, np.nan, -32768.0], bad.sum())):
            q = pts.copy()
            q[bad, 2] = code
            index, mask, cen, d = bp._order(q, 5e3)
            f = q.reshape(-1, 3)[index]
            ok = np.isfinite(f).all(1)
            assert np.array_equal(np.sort(index[mask]), np.arange(bad.size))
            assert np.isfinite(cen).all() and np.isfinite(d).all()
            np.testing.assert_allclose((cen[:, None] + d).reshape(-1, 3)[ok], f[ok], atol=5e-3)
            ground = ok & (f[:, 2] > -5e3)
            reach = np.linalg.norm(d.reshape(-1, 3)[ground], axis=1).max()
            assert reach <= (1.001 if pts.ndim == 3 else 2.5) * np.linalg.norm(plain[3], axis=-1).max()
