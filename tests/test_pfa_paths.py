"""Polar format on a simulated scene: the stages that form on every backend against exact backprojection; the stages
on a JAX device against the C++ stages, with the device's memory held small; what keeps a scatterer outside the grid
out of the image. ExactFormer's float16 profiles against its float32 ones on cuda."""
import warnings

import numpy as np
import pytest

import fastsar
from fastsar import sim

GRID = dict(nx=128, ny=128, spx=0.5, spy=0.5, e1=(0.0, 1.0, 0.0), e2=(1.0, 0.0, 0.0))


def rel_db(a, b):
    g = np.vdot(a.ravel(), b.ravel()) / np.vdot(a.ravel(), a.ravel())
    return 10 * np.log10(np.sum(np.abs(g * a - b) ** 2) / np.sum(np.abs(b) ** 2))


@pytest.fixture(scope='module')
def scene():
    rng = np.random.default_rng(11)
    col = sim.make_collect(res=0.5, scene=70.0, r0=20e3)
    tg = np.stack([rng.uniform(-28, 28, 40), rng.uniform(-28, 28, 40), np.zeros(40)], 1)
    S = sim.simulate_brute(col, tg, rng.standard_normal(40) + 1j * rng.standard_normal(40)).astype(np.complex64)
    return col, S


def _slant_grid(col, nx=120, ny=100, sp=0.48):
    P = col.Np
    a = col.ant[P // 2]
    e2 = -a / np.linalg.norm(a)
    n = np.cross(e2, col.ant[P // 2 + 1] - col.ant[P // 2 - 1])
    n *= np.sign(n[2]) / np.linalg.norm(n)
    return dict(nx=nx, ny=ny, spx=sp, spy=sp, e1=tuple(np.cross(e2, n)), e2=tuple(e2))


@pytest.mark.parametrize('grid', ['slant', 'ground', 'odd'])
def test_stages_against_exact_backprojection(grid):
    """The cpu backend forms by the stages of fastsar.quick. On a 2,000-pulse aperture the image agrees with exact
    backprojection to -35 dB on a slant-plane grid along the line of sight and on a ground grid, where a meter of
    range is not a meter along the range axis. An odd pixel count forms as an even one does."""
    rng = np.random.default_rng(5)
    col = sim.make_collect(res=0.5, scene=560.0, r0=200e3)
    g = dict(slant=_slant_grid(col), ground=dict(GRID, nx=120, ny=100, spy=0.55), odd=_slant_grid(col, 121, 99))[grid]
    e1, e2 = np.array(g['e1']), np.array(g['e2'])
    tg = rng.uniform(-24, 24, (30, 1)) * e1 + rng.uniform(-20, 20, (30, 1)) * e2
    S = sim.simulate_brute(col, tg, rng.standard_normal(30) + 1j * rng.standard_normal(30)).astype(np.complex64)
    new = fastsar.form_image(S, col.ant, col.fmin, col.df, **g, algorithm='pfa', backend='cpu')
    ex = fastsar.ExactFormer(col.ant, col.fmin, col.df, col.K, **g, backend='cpu', window=True)(S)
    e_new = rel_db(new, ex)
    print(f'{grid}: stages against exact backprojection {e_new:.1f} dB')
    assert new.shape == (g['nx'], g['ny']) and new.dtype == np.complex64
    assert e_new < -35


GRIDS = [(128, 128, 0.4), (256, 128, 0.4), (440, 300, 0.4), (256, 256, 0.2)]


@pytest.mark.parametrize('backend', ['cpu', 'jax', pytest.param('cuda', marks=pytest.mark.cuda)])
@pytest.mark.parametrize('plane', ['slant', 'ground'])
def test_the_scale_is_backprojections(backend, plane, request):
    """A scatterer of amplitude a peaks at a times the window sum, a Np K, in polar format as in backprojection, whatever
    the grid's size, its spacing, the tiles, the read or the window; the image is the exact one without a gain fitted, its
    phase included; and noise has the same power in both. (Through 0.5 the scale followed nx, the spacing and pfa_guard,
    hundreds to hundreds of thousands of times under backprojection's.)"""
    if backend == 'jax':
        request.getfixturevalue('jax_cpu')
    col = sim.make_collect(res=0.5, scene=200.0, r0=2e4, graze_deg=35.0)
    rng, n = np.random.default_rng(3), col.Np * col.K
    e1, e2 = ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0)) if plane == 'ground' else (lambda g: (g['e1'], g['e2']))(_slant_grid(col))
    one = sim.simulate_brute(col, np.zeros((1, 3)), np.ones(1)).astype(np.complex64)
    noise = (rng.standard_normal(one.shape) + 1j * rng.standard_normal(one.shape)).astype(np.complex64)
    cases = [(g, {}) for g in GRIDS] + [(GRIDS[2], kw) for kw in (dict(pfa_subimages=(2, 2)), dict(pfa_subimages='auto'),
                                                                 dict(pfa_read='kaiser'), dict(window=False))]
    for (nx, ny, sp), kw in cases:
        form = lambda S, **k: fastsar.form_image(S, col.ant, col.fmin, col.df, nx, ny, sp, sp, e1, e2, **k)
        w = dict(window=kw.get('window', True))
        a, b = form(one, algorithm='pfa', backend=backend, **kw), form(one, algorithm='bp', backend='cpu', **w)
        k = np.vdot(b, a) / np.vdot(b, b)
        err = 10 * np.log10(np.sum(np.abs(a - b) ** 2) / np.sum(np.abs(b) ** 2))
        print(f'{plane} {nx} x {ny} at {sp} m {kw}: peak {abs(a[nx // 2, ny // 2]) / n:.4f} of Np K, gain {k:.4f}, {err:.1f} dB unfitted')
        assert abs(abs(a[nx // 2, ny // 2]) / n - 1) < 0.01 and abs(k - 1) < 0.005 and err < -40
    nx, ny, sp = GRIDS[2]
    p, q = (np.abs(fastsar.form_image(noise, col.ant, col.fmin, col.df, nx, ny, sp, sp, e1, e2, algorithm=alg, backend=be))[40:-40, 40:-40]
            for alg, be in (('pfa', backend), ('bp', 'cpu')))
    assert abs(10 * np.log10(np.mean(p ** 2) / np.mean(q ** 2))) < 0.05


@pytest.mark.parametrize('squint', [0.0, 45.0])
def test_the_scale_under_squint(squint):
    """products.md: the default support's peak is the window sum to 0.2% under squint too; 'inscribed' leaves out the band that
    not every pulse reaches, and its peak is lower by it (under 1% at broadside, 2 to 15% at 45 degrees)."""
    col = sim.make_collect(res=0.5, scene=60.0, r0=2e4, graze_deg=35.0)
    ant = col.ant.copy()
    ant[:, 1] -= 2e4 * np.cos(np.radians(35.0)) * np.tan(np.radians(squint))
    e2 = -ant[len(ant) // 2] * [1, 1, 0]
    e2 /= np.linalg.norm(e2)
    S = sim.simulate_brute(sim.Collect(fmin=col.fmin, df=col.df, K=col.K, ant=ant, res=0.5), np.zeros((1, 3)), np.ones(1)).astype(np.complex64)
    peak = {s: np.abs(fastsar.form_image(S, ant, col.fmin, col.df, 128, 128, 0.3, 0.3, np.cross(e2, [0, 0, 1.0]), e2, algorithm='pfa',
                                         backend='cpu', pfa_support=s)).max() / S.size for s in ('union', 'inscribed')}
    print(squint, peak)
    assert abs(peak['union'] - 1) < 0.002
    assert (0.99 < peak['inscribed'] < 1.0) if squint == 0 else (0.85 < peak['inscribed'] < 0.98)


def test_pfa_guard_does_nothing_and_says_so(scene):
    """form_image's pfa_guard, which set the image's scale through 0.5, is accepted, warns as deprecated and changes no pixel;
    without it nothing is said."""
    col, S = scene
    form = lambda **kw: fastsar.form_image(S, col.ant, col.fmin, col.df, **GRID, backend='cpu', algorithm='pfa', **kw)
    with warnings.catch_warnings():
        warnings.simplefilter('error', fastsar.FastSARDeprecationWarning)
        img = form()
    for guard in (10.0, 300.0):
        with pytest.warns(fastsar.FastSARDeprecationWarning, match='pfa_guard has no effect'):
            assert np.array_equal(form(pfa_guard=guard), img)


def test_stages_on_every_backend(scene, request):
    """form_image(algorithm='pfa') forms by the stages on every backend: the jax image is the cpu image's."""
    request.getfixturevalue('jax_cpu')
    from fastsar import api
    for b in ('cpu', 'jax'):
        assert api._pfa_stages(b, 'union') == b and api._pfa_stages(b, 'inscribed') == b
    col, S = scene
    new = fastsar.form_image(S, col.ant, col.fmin, col.df, **GRID, algorithm='pfa', backend='jax')
    assert new.shape == (GRID['nx'], GRID['ny']) and new.dtype == np.complex64 and new.flags.c_contiguous
    cpu = fastsar.form_image(S, col.ant, col.fmin, col.df, **GRID, algorithm='pfa', backend='cpu')
    assert rel_db(new, cpu) < -65
    with pytest.raises(ValueError, match='support'):
        api._pfa_stages('cpu', 'circumscribed')


def test_auto_takes_the_host_on_a_tpu_host(scene, monkeypatch, request):
    """form_image(algorithm='pfa', backend='auto') chooses by the history's size (api._pfa_auto, the quick look's
    measured model): on a TPU host the host's cores below quick.AUTO_TPU_SAMPLES (they formed every measured
    polar-format image faster than the TPU) and the TPU from there; where CuPy has a GPU, the GPU from where the
    model's host time exceeds the warm GPU's in a process whose CUDA stages have run, and from where it repays the
    device's start before (quick._crossover). On JAX's CPU, a machine that reports a TPU forms the history on the
    host's cores, the cpu backend's image bit for bit."""
    import sys
    import types
    from fastsar import api, quick
    request.getfixturevalue('jax_cpu')
    col, S = scene
    form = lambda **kw: fastsar.form_image(S, col.ant, col.fmin, col.df, **GRID, algorithm='pfa', **kw)
    with monkeypatch.context() as mp:                                   # a TPU host without a GPU
        mp.setattr(quick, '_tpu_host', lambda: True)
        mp.setattr(api, 'available_backends', lambda: ['tpu', 'cpu'])
        mp.setattr(api, '_default_device_platform', lambda jax: None)   # a TPU host: JAX's device is the TPU
        mp.setattr(quick, '_cupy_installed', lambda: False)
        assert api._pfa_stages('auto', 'union', quick.AUTO_TPU_SAMPLES - 1) == 'cpu'
        assert api._pfa_stages('auto', 'union', quick.AUTO_TPU_SAMPLES) == 'tpu'
        assert api._pfa_stages('auto', 'inscribed', S.size) == 'cpu'
        took = []
        real = quick._pfa
        mp.setattr(quick, '_pfa', lambda *a, **k: took.append(k['backend']) or real(*a, **k))
        auto = form()
        assert took == ['cpu'] and np.array_equal(auto, form(backend='cpu'))
    with monkeypatch.context() as mp:                                   # a GPU host (CuPy's probe answered here)
        mp.setattr(quick, '_tpu_host', lambda: False)
        rt = types.SimpleNamespace(getDeviceCount=lambda: 1)
        mp.setitem(sys.modules, 'cupy', types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=rt)))
        mp.setattr(quick, '_NO_GPU', [])
        mp.setattr(quick, '_GPU_CLASS', ['default'])                # the AUTO_ constants on any machine
        # the CUDA stages have run in this process; then a process's first call, CuPy imported
        for started, start in (({'cols': None}, 0.0), ({}, quick.AUTO_CUDA_START_IMPORTED)):
            mp.setattr(quick, '_CUDA', started)
            n = quick._crossover(start)
            if n > 1:
                assert api._pfa_stages('auto', 'union', n - 1) == 'cpu'
            assert api._pfa_stages('auto', 'union', n) == 'cuda'
    with monkeypatch.context() as mp:                                   # any machine, the device not started
        mp.setattr(quick, '_CUDA', {})
        assert api._pfa_stages('auto', 'union', S.size) == 'cpu'
    with pytest.raises(ValueError, match='size'):
        api._pfa_stages('auto', 'union')


@pytest.mark.parametrize('grid', ['slant', 'ground', 'odd'])
def test_stages_on_a_jax_device(grid, request, monkeypatch):
    """backend='jax' (and 'tpu'): the stages as a TPU runs them, on JAX's CPU device. The image is the cpu
    backend's, at its scale, on a slant-plane grid, on a ground grid and for an odd pixel count; with
    pfa_support='inscribed'; and with the device's memory held to a megabyte, where the arrays live on the host and
    cross in blocks."""
    request.getfixturevalue('jax_cpu')
    rng = np.random.default_rng(5)
    col = sim.make_collect(res=0.5, scene=560.0, r0=200e3)
    g = dict(slant=_slant_grid(col), ground=dict(GRID, nx=120, ny=100, spy=0.55), odd=_slant_grid(col, 121, 99))[grid]
    e1, e2 = np.array(g['e1']), np.array(g['e2'])
    tg = rng.uniform(-24, 24, (30, 1)) * e1 + rng.uniform(-20, 20, (30, 1)) * e2
    S = sim.simulate_brute(col, tg, rng.standard_normal(30) + 1j * rng.standard_normal(30)).astype(np.complex64)
    form = lambda backend, **kw: fastsar.form_image(S, col.ant, col.fmin, col.df, **g, algorithm='pfa',
                                                    backend=backend, **kw)
    cpu, dev = form('cpu'), form('jax')
    gain = np.vdot(dev.ravel(), cpu.ravel()) / np.vdot(dev.ravel(), dev.ravel())
    e = rel_db(dev, cpu)
    print(f'{grid}: the stages on jax against cpu {e:.1f} dB, gain {abs(gain):.5f}')
    assert dev.shape == cpu.shape == (g['nx'], g['ny']) and dev.dtype == np.complex64 and dev.flags.c_contiguous
    assert e < -55 and abs(gain) == pytest.approx(1.0, abs=1e-3) and abs(np.angle(gain)) < 1e-3
    if grid == 'slant':
        assert rel_db(form('jax', pfa_support='inscribed'), form('cpu', pfa_support='inscribed')) < -55
        assert rel_db(form('jax', window=False), form('cpu', window=False)) < -55
        cal = np.linalg.norm(col.ant, axis=1) + 3.0                         # a reference range that is not |ant|
        assert rel_db(form('jax', ref=cal), form('cpu', ref=cal)) < -55
    monkeypatch.setenv('FASTSAR_JAX_BLOCK_MB', '1')
    small = form('jax')
    assert rel_db(small, dev) < -90


def test_scatterer_outside_the_grid_stays_out():
    """What keeps wrap-around out of the stages' image is their two gates. Each pulse's range profile
    is cut to the picture's delays and each range wavenumber's azimuth profile to the picture's extent (a raised
    cosine beyond each, of the larger of 8 pixels and 3% of the half extent, in meters), and the raster's periods
    hold the picture, its displacement and a gate's far edge, so what a gate's edge passes wraps to beyond the
    opposite edge of the picture. A scatterer outside the grid, from 3 pixels beyond its edge to where an ungated
    raster would fold it onto the picture's middle, in azimuth and in range: what it adds to the picture, as a
    part of its own peak, is its sidelobes as exact backprojection has them (to 3 dB; just beyond a gate, -49 to
    -51 dB here, which the raster of 1.0 keeps and 0.5.0's, cut at the band's edges, left 3 dB short of), and half a
    period out or more no more than -50 dB anywhere, where a fold would add 0 dB. Within the gate's edge its near sidelobes wrap into the
    far half of the picture at -50 dB (Taylor weights)."""
    rng = np.random.default_rng(12)
    col = sim.make_collect(res=0.3, scene=220.0, r0=30e3)
    g = _slant_grid(col, 256, 256, 0.28)
    e1, e2 = np.array(g['e1']), np.array(g['e2'])
    geo = fastsar.quick._geometry(col.ant, col.fmin, col.df, col.K, g['nx'], g['ny'], g['spx'], g['spy'], e1, e2, True)
    half = (0.5 * g['nx'] * g['spx'], 0.5 * g['ny'] * g['spy'])
    period = (geo['nfx'] * g['spx'], geo['nfy'] * g['spy'])
    shift = geo['shift']
    assert period[0] >= half[0] + shift[0] + geo['Ex'] + geo['gx'] and period[1] >= half[1] + shift[1] + geo['Er'] + geo['gy']
    assert geo['gx'] == pytest.approx(8 * g['spx']) and geo['Ex'] < half[0] + 1.0
    scene = rng.uniform(-30, 30, (30, 1)) * e1 + rng.uniform(-30, 30, (30, 1)) * e2
    S0 = sim.simulate_brute(col, scene, rng.standard_normal(30) + 1j * rng.standard_normal(30)).astype(np.complex64)
    form = lambda S: fastsar.form_image(S, col.ant, col.fmin, col.df, **g, algorithm='pfa', backend='cpu')
    exact = lambda S: fastsar.ExactFormer(col.ant, col.fmin, col.df, col.K, **g, backend='cpu', window=True)(S)
    one = sim.simulate_brute(col, np.zeros((1, 3)), np.array([1.0 + 0j])).astype(np.complex64)
    img0, ex0, peak, peak_ex = form(S0), exact(S0), np.abs(form(one)).max(), np.abs(exact(one)).max()
    db = lambda v: 20 * np.log10(max(float(v), 1e-30))
    for axis, e, edge, guard in ((0, e1, geo['Ex'], geo['gx']), (1, e2, geo['Er'], geo['gy'])):
        for name, d, limit in (('3 pixels beyond the edge', half[axis] + 3 * g['spx'], None),
                               ("in the gate's edge", edge + 0.5 * guard, None), ('beyond the gate', edge + 1.5 * guard, 'exact'),
                               ('half a period out', 0.5 * period[axis] + 5.0, -50), ('a period out', period[axis] - 10.0, -60)):
            for sign in ((1.0, -1.0) if limit is None else (1.0,)):
                Sx = 1000.0 * sim.simulate_brute(col, (sign * d * e)[None], np.array([1.0 + 0j])).astype(np.complex64)
                leak = np.abs(form(S0 + Sx) - img0) / (1000.0 * peak)
                far = leak[:128] if axis == 0 else leak[:, :128]
                far = far if sign > 0 else (leak[128:] if axis == 0 else leak[:, 128:])
                line = f"{'azimuth' if axis == 0 else 'range'}, {name} ({sign * d:+.1f} m): at most {db(leak.max()):.1f} dB of its peak, {db(far.max()):.1f} dB in the far half"
                if limit is None or limit == 'exact':          # its sidelobes, as exact backprojection's
                    true = db((np.abs(exact(S0 + Sx) - ex0) / (1000.0 * peak_ex)).max())
                    print(line + f'; exact backprojection {true:.1f} dB')
                    assert db(leak.max()) < true + 3.0 and db(far.max()) < (-48 if limit is None else -55)
                else:                                          # beyond it: gated out
                    print(line)
                    assert db(leak.max()) < limit and db(far.max()) < -55


def _host_lengths(monkeypatch):
    """The cuda stages on the cpu stages' transform lengths, where their image is the cpu stages' to rounding (on
    their own, quick._cuda_lengths, it differs by the interpolation's error, polar format's accuracy)."""
    monkeypatch.setattr(fastsar.quick, '_fft_cuda', fastsar.pfa2._fft_size)


@pytest.mark.cuda
def test_scatterer_outside_the_grid_stays_out_on_cuda(monkeypatch):
    """The cuda stages take the gates of the same geometry: a scatterer beyond the gate, in azimuth and in range,
    leaves the cpu stages' image on their transform lengths, and as little of itself on their own (60 dB over the
    scene, its residue there is sampled differently)."""
    rng = np.random.default_rng(12)
    col = sim.make_collect(res=0.3, scene=220.0, r0=30e3)
    g = _slant_grid(col, 256, 256, 0.28)
    e1, e2 = np.array(g['e1']), np.array(g['e2'])
    geo = fastsar.quick._geometry(col.ant, col.fmin, col.df, col.K, g['nx'], g['ny'], g['spx'], g['spy'], e1, e2, True)
    scene = rng.uniform(-30, 30, (30, 1)) * e1 + rng.uniform(-30, 30, (30, 1)) * e2
    S0 = sim.simulate_brute(col, scene, rng.standard_normal(30) + 1j * rng.standard_normal(30)).astype(np.complex64)
    alone = fastsar.form_image(S0, col.ant, col.fmin, col.df, **g, algorithm='pfa', backend='cpu')
    for e, d in ((e1, geo['Ex'] + 1.5 * geo['gx']), (e2, geo['Er'] + 1.5 * geo['gy']), (e1, geo['nfx'] * g['spx'] - 10.0)):
        S = S0 + sim.simulate_brute(col, (d * e)[None], np.array([1000.0 + 0j])).astype(np.complex64)
        a = fastsar.form_image(S, col.ant, col.fmin, col.df, **g, algorithm='pfa', backend='cuda')
        b = fastsar.form_image(S, col.ant, col.fmin, col.df, **g, algorithm='pfa', backend='cpu')
        assert rel_db(a, alone) < rel_db(b, alone) + 0.25
        with monkeypatch.context() as m:
            _host_lengths(m)
            a = fastsar.form_image(S, col.ant, col.fmin, col.df, **g, algorithm='pfa', backend='cuda')
        assert rel_db(a, b) < -50


@pytest.mark.tpu
def test_stages_on_a_tpu(scene):
    """On a TPU the stages are form_image's polar format, and its image is the cpu backend's."""
    col, S = scene
    a = fastsar.form_image(S, col.ant, col.fmin, col.df, **GRID, algorithm='pfa', backend='tpu')
    b = fastsar.form_image(S, col.ant, col.fmin, col.df, **GRID, algorithm='pfa', backend='cpu')
    e = rel_db(a, b)
    print(f'polar format, tpu against cpu: {e:.1f} dB')
    assert isinstance(a, np.ndarray) and a.dtype == np.complex64 and e < -55


@pytest.mark.cuda
def test_stages_on_cuda(scene, monkeypatch):
    """The cuda backend's stages give the cpu backend's image: to rounding on the cpu stages' transform lengths, to
    polar format's accuracy on their own, as close to exact backprojection."""
    col, S = scene
    a = fastsar.form_image(S, col.ant, col.fmin, col.df, **GRID, algorithm='pfa', backend='cuda')
    b = fastsar.form_image(S, col.ant, col.fmin, col.df, **GRID, algorithm='pfa', backend='cpu')
    ex = fastsar.form_image(S, col.ant, col.fmin, col.df, **GRID, algorithm='bp', backend='cpu')
    e, ea, eb = rel_db(a, b), rel_db(a, ex), rel_db(b, ex)
    with monkeypatch.context() as m:
        _host_lengths(m)
        e0 = rel_db(fastsar.form_image(S, col.ant, col.fmin, col.df, **GRID, algorithm='pfa', backend='cuda'), b)
    print(f'polar format, cuda against cpu: {e:.1f} dB ({e0:.1f} dB on its lengths); against backprojection {ea:.1f} '
          f'dB, cpu {eb:.1f} dB')
    assert isinstance(a, np.ndarray) and a.dtype == np.complex64 and e < -40 and e0 < -60 and ea < eb + 1


@pytest.mark.cuda
@pytest.mark.parametrize('profiles', ['float16', 'float16-pair'])
def test_exact_float16_profiles(scene, profiles):
    """float16 range profiles against float32 ones (linear interpolation): the rounding is far below the
    interpolation error of the linear kernel."""
    col, S = scene
    K = S.shape[1]
    kw = dict(backend='cuda', interp='linear')
    ref = fastsar.ExactFormer(col.ant, col.fmin, col.df, K, **GRID, **kw)(S)
    img = fastsar.ExactFormer(col.ant, col.fmin, col.df, K, **GRID, profiles=profiles, **kw)(S)
    e = rel_db(img, ref)
    print(f'{profiles} vs float32 profiles: {e:.1f} dB')
    assert e < -60, e


def test_exact_profiles_validation(scene):
    col, S = scene
    with pytest.raises(ValueError, match='profiles'):
        fastsar.ExactFormer(col.ant, col.fmin, col.df, S.shape[1], **GRID, backend='cpu', profiles='float8')
    with pytest.raises(ValueError, match='float16-pair'):
        fastsar.ExactFormer(col.ant, col.fmin, col.df, S.shape[1], **GRID, backend='cpu', profiles='float16-pair')


def test_grid_rotated_from_line_of_sight_warns(scene):
    """The polar raster is taken about e2: a grid whose range axis is rotated from the mid-aperture line of sight
    gets a warning (2 degrees and beyond); the aligned grid does not."""
    import warnings
    col, S = scene
    th = np.radians(10.0)
    rot = dict(GRID, e1=(-np.sin(th), np.cos(th), 0.0), e2=(np.cos(th), np.sin(th), 0.0))
    with pytest.warns(UserWarning, match='line of sight'):
        fastsar.form_image(S, col.ant, col.fmin, col.df, **rot, algorithm='pfa')
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        fastsar.form_image(S, col.ant, col.fmin, col.df, **GRID, algorithm='pfa')


def test_band_wider_than_grid():
    """A grid coarser than the aperture's azimuth resolution: the spectrum is cropped to the raster with a warning,
    and the image still forms (before 0.1.7 the padding to the raster failed with a negative width)."""
    import warnings
    rng = np.random.default_rng(3)
    col = sim.make_collect(res=0.5, scene=70.0, r0=20e3)
    tg = np.stack([rng.uniform(-20, 20, 10), rng.uniform(-20, 20, 10), np.zeros(10)], 1)
    S = sim.simulate_brute(col, tg, rng.standard_normal(10) + 1j * rng.standard_normal(10)).astype(np.complex64)
    grid = dict(nx=48, ny=48, spx=1.5, spy=1.5, e1=(0.0, 1.0, 0.0), e2=(1.0, 0.0, 0.0))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        img = fastsar.form_image(S, col.ant, col.fmin, col.df, **grid, algorithm='pfa')
    assert img.shape == (48, 48) and np.isfinite(img).all()
    assert any('band' in str(x.message) for x in w), [str(x.message) for x in w]
