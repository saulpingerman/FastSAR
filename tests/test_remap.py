"""Remaps: the eight remap functions against the NGA MATLAB SAR Toolbox's own (Visualization/remap/remap_funcs, run in
Octave 9.2 on the pixels stored in tests/data/remap_reference.npz), MATLAB's rounding, the toolbox's spline
percentile, the valid mask that keeps a zero-filled border out of the statistics, the order statistics from
histograms, and the same pixels on a GPU (CuPy) and as JAX arrays."""
import os

import numpy as np
import pytest

from fastsar import _xp, remap

REF = os.path.join(os.path.dirname(__file__), 'data', 'remap_reference.npz')
NAMES = ('density', 'brighter', 'darker', 'highcontrast', 'pedf', 'nrl', 'log')


@pytest.fixture(scope='module')
def ref():
    return dict(np.load(REF))


@pytest.fixture(params=[pytest.param('cupy', marks=pytest.mark.cuda), 'jax', 'jax-count'])
def device(request, monkeypatch):
    """(kind, put): put(a) is the NumPy array a as a CuPy array (needs a GPU), or as a JAX array on JAX's CPU
    device, with the order statistics from histograms ('jax') or from counts, as on a TPU ('jax-count')."""
    if request.param == 'cupy':
        import cupy
        return 'cupy', cupy.asarray
    jnp = pytest.importorskip('jax.numpy')
    request.getfixturevalue('jax_cpu')
    monkeypatch.setenv('FASTSAR_REMAP_JAX', 'count' if request.param.endswith('count') else 'histogram')
    return 'jax', jnp.asarray


def speckle(shape=(700, 900), seed=5):
    """A speckle image (complex64) with bright points and an unprocessed corner of zeros."""
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    i, j = rng.integers(0, shape[0], 300), rng.integers(0, shape[1], 300)
    x[i, j] *= rng.uniform(5.0, 300.0, 300).astype(np.float32)
    x[:shape[0] // 2, :shape[1] // 2] = 0
    return x


@pytest.mark.parametrize('name', NAMES)
def test_matches_toolbox(ref, name):
    y = remap.REMAPS[name](ref['x'])
    assert y.dtype == np.uint8 and y.shape == ref['x'].shape
    assert np.array_equal(y, ref[name]), np.count_nonzero(y != ref[name])
    assert np.array_equal(remap.remap(ref['x'], name + 'remap'), y)


def test_nrl_parameters_and_linear(ref):
    assert np.array_equal(remap.nrl(ref['x'], a=2, c=200), ref['nrl_a2_c200'])
    assert np.allclose(remap.linear(ref['x']), ref['linear'], rtol=1e-12)
    real = np.abs(ref['x'])
    assert np.array_equal(remap.linear(real), real)
    with pytest.raises(ValueError):
        remap.remap(ref['x'], 'gamma')


def test_matlab_rounding():
    x = np.array([-3.0, 0.49, 0.5, 1.5, 2.5, 254.49, 254.5, 300.0, np.nan], np.float32)
    assert remap._uint8(x).tolist() == [0, 0, 1, 2, 3, 254, 255, 255, 0]


def test_percentile_is_the_global_spline():
    from scipy.interpolate import CubicSpline
    v = np.random.default_rng(1).rayleigh(size=5000).astype(np.float32)
    n = v.size
    full = CubicSpline((np.arange(n) + 0.5) / n, np.sort(v).astype(np.float64), bc_type='not-a-knot')
    for p in (0.001, 1, 50, 99, 99.999):
        assert abs(remap.percentile(v, p) - full(p / 100)) < 2e-6 * abs(full(p / 100)) + 1e-7, p
    assert remap.percentile(np.array([3.0]), 99) == 3.0
    assert np.isclose(remap.percentile(np.array([1.0, 2.0]), 50), 1.5)


def test_valid_mask(ref):
    x = ref['x']
    big = np.zeros((x.shape[0] + 20, x.shape[1] + 30), x.dtype)
    big[5:5 + x.shape[0], 7:7 + x.shape[1]] = x
    valid = np.zeros(big.shape, bool)
    valid[5:5 + x.shape[0], 7:7 + x.shape[1]] = True
    for name in NAMES:
        y = remap.REMAPS[name](big, valid=valid)
        assert np.array_equal(y[valid].reshape(x.shape), ref[name]), name     # the border leaves the statistics alone
        assert not y[~valid].any(), name
    assert np.any(remap.density(big)[valid].reshape(x.shape) != ref['density'])   # without the mask it does not


def test_row_blocks_and_shapes(monkeypatch):
    """The host takes the image in row blocks on threads: the result is that of one block, whatever the shape."""
    x = speckle()                                                                 # 630,000 pixels: three blocks
    valid = x != 0
    got = {(name, m is None): remap.REMAPS[name](x, valid=m) for name in NAMES + ('linear',) for m in (None, valid)}
    monkeypatch.setattr(remap, '_each', lambda x, work: work(slice(0, x.shape[0])))
    for (name, whole), y in got.items():
        one = remap.REMAPS[name](x, valid=None if whole else valid)
        assert one.dtype == y.dtype and np.array_equal(one, y), (name, whole)
    monkeypatch.undo()
    for name in NAMES:
        y = got[name, False]
        assert np.array_equal(remap.REMAPS[name](x.ravel(), valid=valid.ravel()).reshape(x.shape), y), name
        assert np.array_equal(remap.REMAPS[name](np.abs(x), valid=valid), y), name       # a detected image
        assert not remap.REMAPS[name](x, valid=valid)[~valid].any(), name
        with np.errstate(invalid='ignore'):                                       # one pixel has no span for log
            assert remap.REMAPS[name](x[3, 500]).shape == (), name
    with pytest.raises(ValueError):
        remap.nrl(x, valid=np.zeros(x.shape, bool))


def test_order_statistics_from_histograms():
    """remap._ranks: the order statistics a sort gives, from two passes of histograms over the values' bit patterns,
    when the ranks asked for lie in one first-pass bin, in two far apart, or in more bins than a pass resolves."""
    rng = np.random.default_rng(2)
    n = 300_000
    for v in (rng.rayleigh(size=n), np.exp(12 * rng.standard_normal(n)), np.where(rng.random(n) < 0.9899999, 1.0, 5.0),
              rng.standard_normal(n), np.full(n, 2.5), np.r_[rng.rayleigh(size=n - 2), np.inf, 0.0]):
        v = v.astype(np.float32)
        s = np.sort(v)
        m, take = remap._ranks(lambda lut: remap._hist(v, None, lut, amp=False))
        ranges = ((0, 1), (n - 1, n), (n - 64, n), (n // 2 - 32, n // 2 + 32), (int(0.99 * n) - 32, int(0.99 * n) + 32))
        assert m == n
        for (lo, hi), got in zip(ranges, take(*ranges)):
            assert got.dtype == np.float32 and np.array_equal(got, s[lo:hi]), (lo, hi)
    mask = rng.random(n) < 0.3                                                    # over the valid values only
    m, take = remap._ranks(lambda lut: remap._hist(v, mask, lut))
    assert m == mask.sum() and np.array_equal(take((5, 70))[0], np.sort(v[mask])[5:70])


def test_devices(ref, device):
    """CuPy and JAX arrays: the NumPy counts but for values on a rounding boundary (never more than one count, on at
    most one pixel in 1,000), as arrays of the same kind; the same percentile; zeros outside the mask."""
    kind, put = device

    def close(got, want, what):
        assert _xp.kind(got) == kind and got.dtype == np.uint8 and got.shape == want.shape, what
        d = np.abs(_xp.host(got).astype(int) - want)
        assert d.max() <= 1 and np.count_nonzero(d) <= 1e-3 * d.size, (what, d.max(), np.count_nonzero(d))
    for x in (ref['x'], speckle()):
        valid = (x != 0) if not x.all() else np.abs(x) > 0.3
        for name in NAMES:
            close(remap.REMAPS[name](put(x)), remap.REMAPS[name](x), name)
            y = remap.remap(put(x), name, valid=put(valid))
            close(y, remap.REMAPS[name](x, valid=valid), name)
            assert not _xp.host(y)[~valid].any(), name
        close(remap.nrl(put(x), a=2, c=200, valid=valid), remap.nrl(x, a=2, c=200, valid=valid), 'nrl parameters')
        close(remap.density(put(x), mean=0.7), remap.density(x, mean=0.7), 'density of a known mean')
        close(remap.log(put(x), span_db=40.0), remap.log(x, span_db=40.0), 'log span')
        lin = remap.linear(put(x), valid=put(valid))
        assert _xp.kind(lin) == kind and lin.dtype == (np.float64 if kind == 'cupy' else np.float32)
        assert np.allclose(_xp.host(lin), remap.linear(x, valid=valid), rtol=1e-6)
        d = remap.amplitude_to_density(put(x), valid=valid)
        assert _xp.kind(d) == kind and d.dtype == np.float32
        assert np.allclose(_xp.host(d), remap.amplitude_to_density(x, valid=valid), atol=1e-3)
        v = np.abs(x)[valid]
        for p in (1, 50, 99, 99.99):                                              # the same order statistics
            assert remap.percentile(put(v), p) == remap.percentile(v, p), p
        assert remap.percentile(put(x.real.ravel()), 30) == remap.percentile(x.real.ravel(), 30)
    with pytest.raises(ValueError):
        remap.remap(put(x), 'gamma')


def _with_nan(x, seed=7):
    """x with NaN in five pixels and a patch, as the real, the imaginary or both parts and of either sign -> (image, the mask of
    the pixels that are known)."""
    x, rng = x.copy(), np.random.default_rng(seed)
    at = np.array([0, x.size - 1, *rng.integers(1, x.size - 1, 3)])
    x.ravel()[at] = [complex(np.nan, 1), complex(1, -np.nan), complex(-np.nan, 0), complex(np.nan, np.nan), complex(-np.nan, -np.nan)]
    x[40:60, -50:] = np.nan
    return x, ~np.isnan(x)


def test_nan_pixels_are_black_and_leave_the_rest(monkeypatch):
    """A NaN pixel comes out black and enters no statistic: every other pixel has the value it has in the picture of the known
    pixels alone. (One such pixel made the whole picture of nrl and log black.)"""
    x, ok = _with_nan(speckle())
    valid = x != 0                                                                # (a NaN is not zero: the mask lets it in)
    for name in NAMES:
        fn = remap.REMAPS[name]
        for im, step in ((x, 1), (np.abs(x), 1), (np.abs(x)[:, ::2], 2)):         # (a view: the host's NumPy pass)
            for v in (None, valid[:, ::step]):
                y, use = fn(im, valid=v), ok[:, ::step] if v is None else ok[:, ::step] & v
                assert y.dtype == np.uint8 and not y[~use].any(), name
                assert np.array_equal(y[use], fn(im[use])), name
                assert y[use].max() > 200, name
        assert not fn(np.full((4, 5), np.nan, np.float32)).any(), name            # nothing known: black
        with np.errstate(invalid='ignore'):
            assert fn(np.complex64(np.nan)) == 0, name
    monkeypatch.setattr(remap, '_HOST', [None])                                   # without the compiled passes
    for name in ('nrl', 'log'):
        y = remap.REMAPS[name](np.abs(x))
        assert not y[~ok].any() and np.array_equal(y[ok], remap.REMAPS[name](np.abs(x)[ok])), name


def test_nan_pixels_on_devices(device):
    """The same on a CuPy and a JAX array: the host's counts but for values on a rounding boundary."""
    kind, put = device
    x, ok = _with_nan(speckle())
    for name in NAMES:
        for im in (x, np.abs(x)):
            for v in (None, x != 0):
                got = remap.REMAPS[name](put(im), valid=None if v is None else put(v))
                want = remap.REMAPS[name](im, valid=v)
                assert _xp.kind(got) == kind and got.dtype == np.uint8 and got.shape == im.shape, name
                d = np.abs(_xp.host(got).astype(int) - want)
                assert not _xp.host(got)[~ok].any() and d.max() <= 1 and np.count_nonzero(d) <= 1e-3 * d.size, name
        assert not _xp.host(remap.REMAPS[name](put(np.full((4, 5), np.nan, np.float32)))).any(), name


def test_nan_pixels_through_jax_and_in_blocks(monkeypatch):
    """The same for a host image whose steps run on JAX's device, and for a JAX image taken in blocks."""
    jnp = pytest.importorskip('jax.numpy')
    x, ok = _with_nan(speckle((301, 257)))
    im = np.abs(x)
    monkeypatch.setenv('FASTSAR_JAX_BLOCK_MB', '3.6')
    assert remap._blocked(remap._nrl_u8, jnp.asarray(im), None) is not None
    for name in NAMES:
        want = remap.REMAPS[name](im)
        with remap._via_jax():
            got = remap.REMAPS[name](im)
        for y in (got, np.asarray(remap.REMAPS[name](jnp.asarray(im)))):
            d = np.abs(y.astype(int) - want)
            assert not y[~ok].any() and d.max() <= 1 and np.count_nonzero(d) <= 1e-3 * d.size, name


def test_ranks_from_counts():
    """Order statistics from counts below thresholds (a TPU's search) are the sorted values: neighboring ranks, the
    ends, ties, negative values, infinities and NaN (last), and one value."""
    rng = np.random.default_rng(8)
    v = np.concatenate([rng.standard_normal(5000), np.full(40, 0.25), [0.0, -0.0, np.inf, -np.inf, np.nan, np.nan]])
    v = v.astype(np.float32)
    rng.shuffle(v)
    calls = []

    def below(thr):
        calls.append(len(thr))
        return np.array([np.count_nonzero(remap._key(np, v) < t) for t in thr], np.int64)
    n, take = remap._ranks_count(below, v.size)
    s = np.sort(v)
    got = take((0, 1), (2500, 2564), (v.size - 4, v.size), (0, v.size))
    want = (s[:1], s[2500:2564], s[-4:], s)
    assert n == v.size and all(np.array_equal(g, w, equal_nan=True) for g, w in zip(got, want))
    assert set(calls) <= {16, 48}
    calls.clear()
    assert np.array_equal(take((2500, 2564))[0], s[2500:2564]) and len(calls) < 150
    one = np.array([3.5], np.float32)
    count = lambda thr: np.array([np.count_nonzero(remap._key(np, one) < t) for t in thr])
    assert remap._ranks_count(count, 1)[1]((0, 1))[0][0] == 3.5


def test_fastsar_remap_jax_is_checked(monkeypatch):
    pytest.importorskip('jax')
    monkeypatch.setenv('FASTSAR_REMAP_JAX', 'sorted')
    with pytest.raises(ValueError):
        remap._jax_statistics()
    monkeypatch.delenv('FASTSAR_REMAP_JAX')
    assert remap._jax_statistics() in ('count', 'histogram')


def test_infinite_pixels_are_white_and_leave_the_rest(device):
    """An infinite pixel comes out white and enters no statistic, as in the density family since the start. (One made log's picture black,
    and in nrl's gave every pixel over the 99th percentile one value, itself 0.)"""
    kind, put = device
    x = speckle()
    x[0, 0], x[300, 500] = complex(np.inf, 0), complex(3, -np.inf)
    y, ok = x.copy(), np.isfinite(x)
    y[10, 20:30] = np.nan
    for name in NAMES:
        fn = remap.REMAPS[name]
        for im in (x, y, np.abs(y)):
            use = np.isfinite(im)
            got = fn(im)
            assert (got[~ok] == 255).all() and not got[np.isnan(im)].any(), name
            assert np.array_equal(got[use], fn(im[use])), name
            dev = _xp.host(fn(put(im)))
            d = np.abs(dev.astype(int) - got)
            assert (dev[~ok] == 255).all() and d.max() <= 1 and np.count_nonzero(d) <= 1e-3 * d.size, name
        assert _xp.host(fn(put(np.array([[np.inf, np.nan]], np.float32)))).tolist() == [[255, 0]] == fn(np.array([[np.inf, np.nan]])).tolist(), name


def test_an_infinite_pixel_beside_few_or_equal_ones(device):
    """White as well where the known pixels share one value, are few, or `a` puts the threshold over them all. (nrl's logarithm has no
    white there, and the pixel was black.)"""
    kind, put = device
    y = np.random.default_rng(0).exponential(size=(300, 300)).astype(np.float32)
    for im, kw in ((np.full((4, 4), 7, np.float32), {}), (y[:4, :5].copy(), {}), (y[:5, :8].copy(), {}), (y.copy(), {}), (y.copy(), dict(a=2.0)),
                   (y.copy(), dict(a=10.0)), (y.astype(np.complex64), dict(a=10.0)), (np.zeros((4, 4), np.float32), {})):
        ref = remap.nrl(im[1:], **kw)
        im[0, 0], im[0, 1] = np.inf, np.nan
        for name in NAMES if ref.any() else ('nrl', 'log'):                          # (the density family has no scale for zeros alone)
            fn = remap.REMAPS[name]
            opt = kw if name == 'nrl' else {}
            for a in (im, put(im)):
                got = _xp.host(fn(a, **opt))
                assert got[0, 0] == 255 and got[0, 1] == 0, (name, im.shape, kw)
        valid = np.ones(im.shape, bool)
        valid[0] = False                                                             # (left out, it is black, and the rest as without it)
        for a, v in ((im, valid), (put(im), put(valid))):
            got = _xp.host(remap.nrl(a, valid=v, **kw))
            assert not got[0].any() and np.abs(got[1:].astype(int) - ref).max() <= 1


def test_percentile_of_subnormal_values(device):
    """Values too small for a normal float32 (under 1.2e-38) have the percentile of the same values on the host. (A comparison of
    floats on the GPU takes them for zero.)"""
    kind, put = device
    v = (np.abs(speckle((301, 257))).ravel() * np.float32(1e-30)) * np.float32(1e-9)
    assert 0 < np.median(v) < 1.2e-38
    if kind == 'cupy':
        assert remap.percentile(put(v), 90) == remap.percentile(v, 90) > 0
    n, take = remap._order(put(v), None, amp=False)
    assert np.array_equal(take((n // 2, n // 2 + 64))[0], np.sort(v)[n // 2:n // 2 + 64])


def test_nan_sorts_last_on_devices(device):
    """The order statistics of values that hold NaN, of either sign, are those of NumPy's sort (a GPU counted a NaN as zero)."""
    kind, put = device
    x, _ = _with_nan(speckle((301, 257)))
    for v in (np.abs(x).ravel(), x.imag.ravel()):
        n, take = remap._order(put(v), None, amp=False)
        s = np.sort(v)
        for lo, hi in ((0, 64), (n // 2, n // 2 + 64), (n - 1100, n)):
            assert np.array_equal(take((lo, hi))[0], s[lo:hi], equal_nan=True)
        assert remap.percentile(put(v), 90) == remap.percentile(v, 90)


@pytest.mark.parametrize('statistics', ['count', 'histogram'])
def test_jax_in_blocks(statistics, monkeypatch):
    """A JAX image larger than the device's block budget is remapped in blocks of pixels: the counts, the
    statistics and the percentile of the whole-image programs exactly, with and without a mask."""
    jnp = pytest.importorskip('jax.numpy')
    monkeypatch.setenv('FASTSAR_REMAP_JAX', statistics)
    x = speckle((301, 257))
    valid = jnp.asarray(x != 0)

    def run():
        out = [np.asarray(remap.REMAPS[name](jnp.asarray(im), valid=v)) for name in NAMES for v in (None, valid)
               for im in (x, np.abs(x))]
        out += [np.asarray(remap.linear(jnp.asarray(x), valid=valid)),
                np.asarray(remap.amplitude_to_density(jnp.asarray(x))),
                remap.percentile(jnp.asarray(np.abs(x).ravel()), 99), remap.percentile(jnp.asarray(x.real), 30)]
        return out
    monkeypatch.delenv('FASTSAR_JAX_BLOCK_MB', raising=False)
    ref = run()
    for mb in ('3.6', '3.04'):                                      # blocks of 2^14 pixels: 5, the last short, and 4
        monkeypatch.setenv('FASTSAR_JAX_BLOCK_MB', mb)
        assert remap._blocked(remap._nrl_u8, jnp.asarray(x), None) is not None
        assert all(np.array_equal(g, r) for g, r in zip(run(), ref))


@pytest.mark.cuda
def test_small_gpu_gives_the_same_values(monkeypatch):
    """With little device memory to count on (FASTSAR_CUDA_BLOCK_MB), the remaps that hold temporary arrays run in
    blocks of rows on a CuPy image: the same display values (log's mean is then a sum of block sums, which can
    move a value on a rounding boundary by a count)."""
    cp = pytest.importorskip('cupy')
    x = speckle()
    valid = x != 0
    names = [k for k in remap.REMAPS if k != 'linear']
    refs = {k: _xp.host(remap.REMAPS[k](cp.asarray(x), valid=cp.asarray(valid))) for k in names}
    lin, dens = (_xp.host(f(cp.asarray(x), valid=cp.asarray(valid)))
                 for f in (remap.linear, remap.amplitude_to_density))
    monkeypatch.setenv('FASTSAR_CUDA_BLOCK_MB', '1')
    assert len(remap._cupy_rows(remap._log_u8, cp.asarray(x))) > 100                # log in blocks of rows,
    assert remap._cupy_rows(remap._nrl_u8, cp.asarray(x)) is None                   # the fused kernels whole
    for k in names:
        got = _xp.host(remap.REMAPS[k](cp.asarray(x), valid=cp.asarray(valid)))
        d = np.abs(got.astype(int) - refs[k])
        assert got.dtype == np.uint8 and d.max() <= (k == 'log') and np.count_nonzero(d) <= 1e-4 * d.size, k
        assert not got[~valid].any(), k
    assert np.array_equal(_xp.host(remap.linear(cp.asarray(x), valid=cp.asarray(valid))), lin)
    assert np.array_equal(_xp.host(remap.amplitude_to_density(cp.asarray(x), valid=cp.asarray(valid))), dens)


def test_host_image_through_jax(monkeypatch):
    """The per-pixel step of a remap of a host image on JAX's device, in blocks (process_cphd's, for an image the
    device cannot hold): a host array with the display values of the image on the device; nrl's exactly (its
    statistics are order statistics), the others' but for a value on a rounding boundary."""
    jnp = pytest.importorskip('jax.numpy')
    x = np.abs(speckle((301, 257))).astype(np.float32)
    valid = x != 0
    for mb in (None, '3.6'):
        if mb:
            monkeypatch.setenv('FASTSAR_JAX_BLOCK_MB', mb)
        for name in NAMES:
            for v in (None, valid):
                ref = np.asarray(remap.REMAPS[name](jnp.asarray(x), valid=None if v is None else jnp.asarray(v)))
                with remap._via_jax():
                    got = remap.REMAPS[name](x, valid=v)
                assert isinstance(got, np.ndarray) and got.dtype == np.uint8
                d = np.abs(got.astype(int) - ref)
                assert d.max() <= (0 if name == 'nrl' else 1) and np.count_nonzero(d) <= 1e-3 * d.size, name
    assert not remap._VIA
