"""Subimage polar format: form_image(..., algorithm='pfa', pfa_subimages=..., pfa_read=...) (fastsar._subimage).

A squinted spotlight seen from 2.5 km (20 degrees of squint, 35 of grazing, 0.5 m resolution) over a 173 m scene
of distributed clutter (a scatterer per 2 square meters, over the scene and 10 m beyond) and 40 bright points 30 dB
over a clutter scatterer, on the slant plane with e2 along the mid-aperture line of sight. Its planar-wavefront
residual reaches -37 dB at the corners: polar format about the scene's center leaves 3 degrees of phase error at
the bright scatterers and 0.34 dB of amplitude error, and the tiles of pfa_subimages='auto' bring both under the
interferometric grade (the brightest 1 percent of the pixels within 2.3 degrees, the brighter half within 0.1 dB,
99th percentiles) against exact backprojection of the same history. The seams between the tiles leave no step;
the layout's blend weights add to one; the backends give the cpu backend's image; the options are checked. On a
small grid seen from orbit in clutter that continues past it, 'auto' keeps one tile, whose window reaches beyond
the grid; 'auto' takes the residual on the parts' edges, where a near broadside collection has its worst; and it
keeps the tiles' windows within the unambiguous azimuth extent.
"""
import numpy as np
import pytest

import fastsar
from fastsar import _subimage, quick, sim
from fastsar.sim import Collect

N, SP = 384, 0.45


def rel_db(a, b):
    g = np.vdot(a.ravel(), b.ravel()) / np.vdot(a.ravel(), a.ravel())
    return float(10 * np.log10(np.sum(np.abs(g * a - b) ** 2) / np.sum(np.abs(b) ** 2)))


def squinted(r0, scene, res=0.5, graze=35.0, squint=20.0):
    """sim.make_collect's track moved along itself for a squinted look, and the slant-plane grid axes."""
    base = sim.make_collect(res=res, scene=scene, r0=r0, graze_deg=graze)
    ant = base.ant.copy()
    ant[:, 1] += r0 * np.cos(np.radians(graze)) * np.tan(np.radians(squint))
    col = Collect(fmin=base.fmin, df=base.df, K=base.K, ant=ant, res=res)
    P = len(ant)
    e2 = -ant[P // 2] / np.linalg.norm(ant[P // 2])
    n = np.cross(e2, ant[P // 2 + 1] - ant[P // 2 - 1])
    n *= np.sign(n[2]) / np.linalg.norm(n)
    return col, np.cross(e2, n), e2


@pytest.fixture(scope='module')
def scene():
    pytest.importorskip('finufft')
    rng = np.random.default_rng(7)
    half = N * SP / 2
    col, e1, e2 = squinted(2.5e3, 2 * half + 20)
    nc = int((2 * half + 20) ** 2 / 2.0)
    pos = rng.uniform(-half - 10, half + 10, (nc, 2))
    amp = (rng.standard_normal(nc) + 1j * rng.standard_normal(nc)) / np.sqrt(2)
    bpos = rng.uniform(-half + 5, half - 5, (40, 2))
    pos = np.concatenate([pos, bpos])
    amp = np.concatenate([amp, 31.6 * np.exp(2j * np.pi * rng.uniform(size=40))])
    S = sim.simulate(col, pos[:, 0:1] * e1 + pos[:, 1:2] * e2, amp).astype(np.complex64)
    grid = dict(nx=N, ny=N, spx=SP, spy=SP, e1=tuple(e1), e2=tuple(e2))
    ref = fastsar.form_image(S, col.ant, col.fmin, col.df, **grid, algorithm='bp', backend='cpu', upsample=8)
    return col, S, grid, ref


def grade(img, ref):
    """The paper's statistics: the whole image's real energy gain; the amplitude ratio's 99th percentile over the
    pixels brighter than the reference's median, in dB; the phase's 99th percentile over the brightest 1 percent,
    with a real gain fitted there, in degrees; and the error (dB) with that whole-image gain."""
    pw = np.abs(ref) ** 2
    x = img * np.sqrt(pw.sum() / np.sum(np.abs(img) ** 2))
    half = pw >= np.median(pw)
    amp = float(np.percentile(np.abs(20 * np.log10(np.abs(x[half]) / np.abs(ref[half]))), 99))
    b = pw >= np.percentile(pw, 99)
    g = np.real(np.vdot(x[b], ref[b])) / np.real(np.vdot(x[b], x[b]))
    ph = float(np.percentile(np.degrees(np.abs(np.angle(g * x[b] * np.conj(ref[b])))), 99))
    return float(10 * np.log10(np.sum(np.abs(x - ref) ** 2) / pw.sum())), amp, ph


def form(scene, **kw):
    col, S, grid, _ = scene
    return fastsar.form_image(S, col.ant, col.fmin, col.df, **grid, algorithm='pfa', **kw)


def test_grade_on_a_squinted_scene(scene):
    """The single picture, with either read, misses the grade by its residual curvature; 'auto' takes the fewest
    tiles whose residual is under CURVATURE_DB on every tile's part's edges, and its image makes the grade with a
    margin. More tiles than 'auto' gain little more."""
    col, S, grid, ref = scene
    released, read = grade(form(scene, backend='cpu'), ref), grade(form(scene, backend='cpu', pfa_read='kaiser'), ref)
    lay, res = _subimage.choose(col.ant, col.fmin, col.df, col.K, N, N, SP, SP, grid['e1'], grid['e2'])
    info = {}
    img = form(scene, backend='cpu', pfa_subimages='auto')
    auto = grade(img, ref)
    four = grade(form(scene, backend='cpu', pfa_subimages=4), ref)
    print(f'released {released}, kaiser read {read}, auto {lay} (residual {res[1]:.1f} dB) {auto}, 4 x 4 {four}')
    assert img.shape == (N, N) and img.dtype == np.complex64 and img.flags.c_contiguous
    assert released[1] > 0.25 and released[2] > 2.3 and read[1] > 0.25
    assert lay[0] * lay[1] > 1 and res[1] <= _subimage.CURVATURE_DB
    assert auto[0] < -55 and auto[1] < 0.09 and auto[2] < 1.0
    assert four[0] < auto[0] + 1.0 and four[0] > auto[0] - 3.0


def test_seams_leave_no_step(scene):
    """At a seam the two tiles are blended over 2 BLEND pixels: the difference image changes across a seam no more
    than between neighbors elsewhere, and the error in a band about the seams stays near that of the tiles'
    corners, where the residual is largest; without the blend the seams step."""
    _, _, _, ref = scene

    def seams(img, k):
        d = img * (np.vdot(img, ref) / np.vdot(img, img)) - ref
        at = np.round(np.linspace(0, N, k + 1)).astype(int)[1:-1]
        step = np.mean([np.mean(np.abs(d[s] - d[s - 1]) ** 2) for s in at] +
                       [np.mean(np.abs(d[:, s] - d[:, s - 1]) ** 2) for s in at])
        typical = 0.5 * (np.mean(np.abs(np.diff(d, axis=0)) ** 2) + np.mean(np.abs(np.diff(d, axis=1)) ** 2))
        band = np.zeros((N, N), bool)
        for s in at:
            band[s - 8:s + 8] = band[:, s - 8:s + 8] = True
        e = lambda m: 10 * np.log10(np.sum(np.abs(d[m]) ** 2) / np.sum(np.abs(ref[m]) ** 2))
        return 10 * np.log10(step / typical), e(band), e(~band)
    blended = seams(form(scene, backend='cpu', pfa_subimages=3), 3)
    old = _subimage.BLEND
    try:
        _subimage.BLEND = 0
        hard = seams(form(scene, backend='cpu', pfa_subimages=3), 3)
    finally:
        _subimage.BLEND = old
    print(f'blended: step {blended[0]:.1f} dB, seam bands {blended[1]:.1f} dB, elsewhere {blended[2]:.1f} dB; '
          f'hard seams: {hard[0]:.1f}, {hard[1]:.1f}, {hard[2]:.1f}')
    assert blended[0] < 0.5 and blended[1] < blended[2] + 5.0 and blended[1] < -50
    assert hard[0] > blended[0]


@pytest.mark.parametrize('n,k,margin,blend', [(384, 3, 128, 16), (1000, 4, 64, 16), (12207, 5, 128, 16), (99, 2, 32, 0),
                                              (512, 1, 128, 16)])
def test_layout(n, k, margin, blend):
    """The tiles' parts cover the axis once, every window has the same width and is centered on its part, and the
    blend weights add to one at every pixel."""
    lay = _subimage.layout(n, k, margin)
    assert lay[0][0] == 0 and lay[-1][1] == n and all(a[1] == b[0] for a, b in zip(lay, lay[1:]))
    assert len({hi - lo for _, _, lo, hi in lay}) == 1
    assert all(abs((lo + hi) - (a + b)) <= 1 for a, b, lo, hi in lay)
    tot = np.zeros(n)
    for part in lay:
        s, e, w = _subimage.weights(n, part, blend) if k > 1 else (0, n, np.ones(n))
        assert part[2] <= s and e <= part[3]
        tot[s:e] += w
    assert np.allclose(tot, 1.0, atol=1e-6)


def test_auto_and_residual():
    """'auto' keeps one tile where the residual is small (a far collection) and the residual falls with the tiles;
    the chosen layout is the fewest tiles under the bound."""
    col, e1, e2 = squinted(400e3, 120.0)
    assert _subimage.choose(col.ant, col.fmin, col.df, col.K, 256, 256, SP, SP, e1, e2)[0] == (1, 1)
    col, e1, e2 = squinted(2.5e3, N * SP + 20)
    r = [_subimage.residual(col.ant, col.fmin, col.df, col.K, N, N, SP, SP, e1, e2, k, k)[1] for k in (1, 2, 3, 4)]
    assert all(a > b for a, b in zip(r, r[1:]))
    lay, res = _subimage.choose(col.ant, col.fmin, col.df, col.K, N, N, SP, SP, e1, e2)
    assert res[1] <= _subimage.CURVATURE_DB
    for kx in range(1, 5):
        for ky in range(1, 5):
            if kx * ky < lay[0] * lay[1]:
                assert _subimage.residual(col.ant, col.fmin, col.df, col.K, N, N, SP, SP, e1, e2, kx, ky)[1] > _subimage.CURVATURE_DB


@pytest.fixture(scope='module')
def far():
    """A squinted spotlight seen from 600 km over a grid of 192 pixels (58 m) in clutter that continues 128 pixels
    beyond it on every side, as a real scene continues past a grid: its residual curvature is negligible."""
    pytest.importorskip('finufft')
    n, sp, border = 192, 0.3, 128
    scene = (n + 2 * border) * sp
    col, e1, e2 = squinted(600e3, scene)
    rng = np.random.default_rng(3)
    nc = int(scene ** 2 / 2.0)
    pos = rng.uniform(-scene / 2, scene / 2, (nc, 2))
    amp = (rng.standard_normal(nc) + 1j * rng.standard_normal(nc)) / np.sqrt(2)
    S = sim.simulate(col, pos[:, 0:1] * e1 + pos[:, 1:2] * e2, amp, nthreads=1).astype(np.complex64)
    grid = dict(nx=n, ny=n, spx=sp, spy=sp, e1=tuple(e1), e2=tuple(e2))
    ref = fastsar.form_image(S, col.ant, col.fmin, col.df, **grid, algorithm='bp', backend='cpu', upsample=8)
    return col, S, grid, ref


def test_auto_on_a_small_grid(far, monkeypatch):
    """'auto' takes one tile where the residual curvature is negligible, and that tile's window reaches MARGIN
    pixels beyond the grid as every tile's does: polar format's gates pass the window only, so without the margin
    the picture's edges lack the sidelobes that the clutter beyond the grid leaves there in exact backprojection
    (the edges' error falls as the inverse of the distance to the gate), which costs the grade (the amplitude ratio's
    p99 0.19 dB); with it the image makes the grade with room."""
    col, S, grid, ref = far
    lay, res = _subimage.choose(col.ant, col.fmin, col.df, col.K, grid['nx'], grid['ny'], grid['spx'], grid['spy'],
                                grid['e1'], grid['e2'])
    pfa = lambda: fastsar.form_image(S, col.ant, col.fmin, col.df, **grid, algorithm='pfa', backend='cpu',
                                     pfa_subimages='auto')
    new = grade(pfa(), ref)
    with monkeypatch.context() as m:
        m.setattr(_subimage, 'MARGIN', 0)             # the lone tile of 1.0's first 'auto': no margin
        old = grade(pfa(), ref)
    print(f"far, small grid: auto {lay} (residual {res[1]:.1f} dB) {new}; without the margin {old}")
    assert lay == (1, 1) and res[1] < -90
    assert old[1] > 0.12
    assert new[0] < -58 and new[1] < 0.05 and new[2] < 0.5


@pytest.mark.parametrize('r0,n,sp,res,squint,tiles', [(600e3, 1024, 0.3, 0.5, 20.0, (1, 1)), (20e3, 1024, 0.3, 0.5, 20.0, (2, 2)),
                                                      (10e3, 512, 0.3, 0.5, 20.0, (2, 2)), (5e3, 1024, 0.3, 0.5, 20.0, (4, 4)),
                                                      (2.5e3, N, SP, 0.5, 20.0, (3, 3)), (2.5e3, 512, 0.6, 1.0, 0.0, (3, 3))])
def test_auto_layouts(r0, n, sp, res, squint, tiles):
    """The layouts 'auto' takes (as form_image calls it) on collections from 600 km to 2.5 km."""
    col, e1, e2 = squinted(r0, n * sp + 20, res=res, squint=squint)
    ext = fastsar.api._pfa_unambiguous(col.ant, col.fmin + (col.K - 1) * col.df, e1, e2)
    lay, r = _subimage.choose(col.ant, col.fmin, col.df, col.K, n, n, sp, sp, e1, e2, extent=ext)
    assert lay == tiles and r[1] <= _subimage.CURVATURE_DB


def test_residual_on_the_edges():
    """Broadside and near (2.5 km, 1 m resolution, a 307 m grid) the residual's two quadratic terms have opposite
    signs: one tile forms a scatterer at the grid's corner within -50 dB of exact backprojection, and one at the
    middle of its edge only within -37 dB, as the residual's estimate (point_error, quick._corner_error's at any
    point) predicts at each. 'auto' takes the residual on the parts' edges, so it takes tiles here where the corners
    alone (quick._corner_error) would leave one, and the scatterer at the middle of the edge comes within -48 dB."""
    n, sp = 512, 0.6
    col, e1, e2 = squinted(2.5e3, n * sp + 20, res=1.0, squint=0.0)
    g = dict(nx=n, ny=n, spx=sp, spy=sp, e1=tuple(e1), e2=tuple(e2))
    h = n * sp / 2

    def err(f, **kw):
        S = sim.simulate_brute(col, (f[0] * h) * e1[None] + (f[1] * h) * e2[None], np.ones(1)).astype(np.complex64)
        img = fastsar.form_image(S, col.ant, col.fmin, col.df, **g, algorithm='pfa', backend='cpu', **kw)
        ref = fastsar.form_image(S, col.ant, col.fmin, col.df, **g, algorithm='bp', backend='cpu', upsample=8)
        i, j = int(round(f[0] * h / sp + n / 2)), int(round(f[1] * h / sp + n / 2))
        sl = (slice(i - 24, i + 25), slice(j - 24, j + 25))
        return rel_db(img[sl], ref[sl])
    corner, edge = err((0.9, 0.9), pfa_subimages=1), err((0.9, 0.0), pfa_subimages=1)
    model = [_subimage.point_error(col.ant, col.fmin, col.df, col.K, n, n, sp, sp, e1, e2, at=[a])[1]
             for a in ((0.45, 0.45), (0.45, 0.0))]
    lay, res = _subimage.choose(col.ant, col.fmin, col.df, col.K, n, n, sp, sp, e1, e2)
    auto = err((0.9, 0.0), pfa_subimages='auto')
    print(f'one tile: corner {corner:.1f} dB (model {model[0]:.1f}), middle of the edge {edge:.1f} dB (model '
          f'{model[1]:.1f}); the corners of the grid {quick._corner_error(col.ant, col.fmin, col.df, col.K, n, n, sp, sp, e1, e2)[1]:.1f} dB; '
          f'auto {lay} ({res[1]:.1f} dB): {auto:.1f} dB')
    assert corner < -50 and edge > -40 and abs(edge - model[1]) < 2 and abs(corner - model[0]) < 2
    assert quick._corner_error(col.ant, col.fmin, col.df, col.K, n, n, sp, sp, e1, e2)[1] < _subimage.CURVATURE_DB
    assert lay[0] * lay[1] > 1 and auto < -48


def old_default(S, col, g):
    """form_image's polar format as 0.5.0 formed it by default: a cubic displacement polynomial and a raster cut at
    the band's edges (the image's scale aside, which rel_db fits)."""
    return quick._pfa(S, col.ant, col.fmin, col.df, g['nx'], g['ny'], g['spx'], g['spy'], np.array(g['e1']),
                      np.array(g['e2']), backend='cpu', layout='azimuth', poly=3, edge=0, borrowed=True)


def test_reads_and_raster():
    """The Kaiser read's error over the band a padding of 2 leaves is 20 dB under the Lanczos read's. The raster of
    form_image's polar format (since 1.0, by default) keeps the gated data beyond the band's edges, which 0.5.0's
    cut: a point at the center of a small collection is formed within -55 dB of exact backprojection with either
    read, where the cut raster leaves -45 dB."""
    lan, kai = quick._read_error('lanczos', 6, 2, 1.0), quick._read_error('kaiser', 8, 2, 1.0)
    assert lan[0] > -50 and kai[0] < -65 and kai[1] < -55
    col, e1, e2 = squinted(100e3, 164.0, squint=0.0)
    g = dict(nx=320, ny=320, spx=SP, spy=SP, e1=tuple(e1), e2=tuple(e2))
    S = sim.simulate_brute(col, np.zeros((1, 3)), np.ones(1)).astype(np.complex64)
    ref = fastsar.form_image(S, col.ant, col.fmin, col.df, **g, algorithm='bp', backend='cpu', upsample=8)
    old = old_default(S, col, g)
    default = fastsar.form_image(S, col.ant, col.fmin, col.df, **g, algorithm='pfa', backend='cpu')
    new = fastsar.form_image(S, col.ant, col.fmin, col.df, **g, algorithm='pfa', backend='cpu', pfa_read='kaiser')
    print(f'reads: lanczos {lan}, kaiser {kai}; one point: 0.5.0 default {rel_db(old, ref):.1f} dB, default '
          f'{rel_db(default, ref):.1f} dB, Kaiser read {rel_db(new, ref):.1f} dB')
    assert rel_db(default, ref) < -55 and rel_db(new, ref) < -55 and rel_db(old, ref) > rel_db(default, ref) + 8


def test_default_on_a_squinted_scene(scene):
    """The default polar format (one picture, the Lanczos read) on the 2.5 km scene: the displacement polynomial of
    the degree the fit needs (4 here) and the widened raster against 0.5.0's cubic and cut raster, whose carrier
    phase is off by degrees this near."""
    col, S, grid, ref = scene
    old, new = old_default(S, col, grid), form(scene, backend='cpu')
    print(f'default: 0.5.0 {grade(old * (np.vdot(old, ref) / np.vdot(old, old)), ref)}, now {grade(new, ref)}')
    assert rel_db(new, ref) < rel_db(old, ref) - 10 and grade(new, ref)[2] < grade(old, ref)[2] / 2


def test_polynomial_degree():
    """The displacement polynomial's degree grows until its error moves the carrier phase by POSITION_RAD at most:
    a cubic suffices far away, a short-range scene needs more."""
    for r0, deg in ((400e3, 3), (2.5e3, 4)):
        col, e1, e2 = squinted(r0, N * SP + 20)
        kr = 4 * np.pi * (col.fmin + (col.K - 1) * col.df) / 299792458.0
        d = quick._distortion(col.ant[::4], N, N, SP, SP, e1, e2, deg='auto', kr=kr)
        assert d['deg'] >= deg and max(d['max_err_m']) * kr <= quick.POSITION_RAD


def test_options(scene):
    """The options are checked before any work; they apply to polar format's stages only; the history is left as
    it was; pfa_read='lanczos' on one tile is the default image bit for bit."""
    col, S, grid, ref = scene
    for bad in (0, 17, (2,), (2, 0), 'all', 2.5, True):
        with pytest.raises(ValueError, match='pfa_subimages'):
            form(scene, backend='cpu', pfa_subimages=bad)
    with pytest.raises(ValueError, match='fewer tiles'):
        form(scene, backend='cpu', pfa_subimages=(16, 2))
    for bad in ('cubic', ('lanczos', 7, 2), ('kaiser', 8, 5), ('sinc', 8, 2), 3):
        with pytest.raises(ValueError, match='pfa_read'):
            form(scene, backend='cpu', pfa_read=bad)
    for kw in (dict(pfa_subimages=2), dict(pfa_read='kaiser')):
        with pytest.raises(ValueError, match='polar format'):
            fastsar.form_image(S, col.ant, col.fmin, col.df, **grid, algorithm='ffbp', backend='cpu', **kw)
    before = S.copy()
    a = form(scene, backend='cpu', pfa_subimages=(2, 3))
    assert np.array_equal(S, before)
    one, default = form(scene, backend='cpu', pfa_read='lanczos'), form(scene, backend='cpu')
    assert np.array_equal(one, default)
    assert rel_db(form(scene, backend='cpu', pfa_subimages=(2, 3), pfa_read=('lanczos', 8, 4)), a) < -45


def test_jax_matches_cpu(scene, request):
    """The tiles on JAX's CPU device (the stages as a TPU runs them, the history kept on the device for all the
    tiles) give the cpu backend's image."""
    request.getfixturevalue('jax_cpu')
    a, b = form(scene, backend='jax', pfa_subimages=2), form(scene, backend='cpu', pfa_subimages=2)
    e = rel_db(a, b)
    print(f'subimages on jax against cpu: {e:.1f} dB')
    assert a.dtype == np.complex64 and a.shape == (N, N) and e < -55


@pytest.mark.cuda
def test_cuda_matches_cpu(scene, monkeypatch):
    """The tiles on cuda (the history on the device for all of them) give the cpu backend's image: to rounding on
    the cpu stages' transform lengths, as close to exact backprojection on their own."""
    _, _, _, ref = scene
    a, b = form(scene, backend='cuda', pfa_subimages='auto'), form(scene, backend='cpu', pfa_subimages='auto')
    with monkeypatch.context() as m:
        m.setattr(quick, '_fft_cuda', fastsar.pfa2._fft_size)
        e0 = rel_db(form(scene, backend='cuda', pfa_subimages='auto'), b)
    print(f'subimages on cuda against cpu: {rel_db(a, b):.1f} dB ({e0:.1f} dB on its lengths); against backprojection '
          f'{rel_db(a, ref):.1f} dB, cpu {rel_db(b, ref):.1f} dB')
    assert isinstance(a, np.ndarray) and a.dtype == np.complex64 and e0 < -60 and rel_db(a, ref) < rel_db(b, ref) + 1


def test_warns_beyond_the_unambiguous_azimuth_extent():
    """A grid wider in azimuth than the pulse train's unambiguous extent (the wavelength times the range over twice
    the pulse spacing: 177 m for this collection) gets a DataWarning that names the extent; a narrower grid, or
    tiles whose windows fit within it, get none. A lone tile's window reaches MARGIN pixels beyond the grid, so one
    tile over a 160 m grid spans 224 m and warns, while 'auto' takes the fewest tiles whose windows fit (2 by 1)."""
    import warnings
    col, e1, e2 = squinted(20e3, 100.0, squint=0.0)
    ext = fastsar.api._pfa_unambiguous(col.ant, col.fmin + (col.K - 1) * col.df, e1, e2)
    S = sim.simulate_brute(col, np.zeros((1, 3)), np.ones(1)).astype(np.complex64)
    g = lambda nx: dict(nx=nx, ny=96, spx=0.25, spy=0.25, e1=tuple(e1), e2=tuple(e2))
    pfa = lambda nx, **kw: fastsar.form_image(S, col.ant, col.fmin, col.df, **g(nx), algorithm='pfa', backend='cpu', **kw)
    assert 170.0 < ext < 185.0
    with pytest.warns(fastsar.DataWarning, match=rf'unambiguous azimuth extent of {ext / 1e3:.2f} km'):
        pfa(1200)
    with pytest.warns(fastsar.DataWarning, match=r"a tile's window \(896 pixels"):
        pfa(640, pfa_subimages=1)
    with warnings.catch_warnings():
        warnings.simplefilter('error', fastsar.DataWarning)
        pfa(640)
        pfa(1200, pfa_subimages=(4, 1))
        pfa(640, pfa_subimages='auto')
        pfa(1200, pfa_subimages='auto')
    assert _subimage.choose(col.ant, col.fmin, col.df, col.K, 640, 96, 0.25, 0.25, e1, e2, extent=ext)[0] == (2, 1)
    assert _subimage.choose(col.ant, col.fmin, col.df, col.K, 640, 96, 0.25, 0.25, e1, e2)[0] == (1, 1)
