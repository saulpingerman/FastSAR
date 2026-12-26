"""The order of the device work on cuda: every copy that runs on a stream of its own waits for the work already queued on
the memory it writes, and no memory is given up while a copy still uses it. CuPy's pool hands out a freed block while
kernels queued earlier (another thread's, or the caller's own) may still run in it, which is in order on their stream
alone."""
import threading

import numpy as np
import pytest

import fastsar
from fastsar import patches, quick, stripmap as sm

pytestmark = pytest.mark.cuda
P, K, F0 = 600, 1024, 9.6e9
DF = 150e6 / K
GRID = (256, 192, 0.6, 0.7)


def _load(cp, ms=10):
    """Work that keeps the device busy for about `ms` milliseconds, queued on the current stream; it allocates nothing."""
    import time
    if not _BUSY:
        k = cp.ElementwiseKernel('int32 n', 'float32 x', 'for (int q = 0; q < n; ++q) x = x * 0.999f + 1.0f;', 'fastsar_test_busy')
        a = cp.zeros(1 << 20, cp.float32)
        k(1000, a)
        cp.cuda.Device().synchronize()
        t = time.perf_counter()
        k(200000, a)
        cp.cuda.Device().synchronize()
        _BUSY.extend((k, a, 200000 / (time.perf_counter() - t) / 1e3))
    k, a, per_ms = _BUSY
    k(int(ms * per_ms), a)


_BUSY = []


@pytest.fixture(scope='module', autouse=True)
def _nothing_kept():
    """The device memory of _load goes with this module: a later one may count what is in use."""
    yield
    _BUSY.clear()


@pytest.fixture(scope='module')
def scene():
    rng = np.random.default_rng(4)
    th = np.radians(np.linspace(-1.5, 1.5, P))
    ant = np.stack([30e3 * np.sin(th), -30e3 * np.cos(th), np.full(P, 15e3)], 1)
    return ant, (rng.normal(size=(P, K)) + 1j * rng.normal(size=(P, K))).astype(np.complex64)


@pytest.fixture
def busy_blocks(monkeypatch):
    """cupy.empty gives, for every array of 4 KB or more, a block that a queued kernel is still to write: what the pool
    gives when the block's last owner freed it with its work queued."""
    import cupy as cp
    empty = cp.empty
    _load(cp)

    def busy(shape, dtype=float, order='C'):
        a = empty(shape, dtype, order)
        if a.nbytes >= 4096:
            _load(cp)
            a.view(cp.uint8).fill(77)
        return a
    return lambda: monkeypatch.setattr(cp, 'empty', busy)


def _mosaic(ant, S, **kw):
    # a history padded in range, re-referenced to each patch: the profiles are gathered on worker threads
    fx = dict(S=S, fmin=F0, df=DF, ref=np.linalg.norm(ant, axis=1))
    return patches.form_mosaic(fx, ant, np.array([-40.0, -40.0, 0.0]), 128, 128, 0.6, 0.6, patch=(64, 64), backend='cuda', **kw)


def _omegak(ant, S):
    p = sm.make_params()
    return sm.omegak(sm.simulate(p, [[0.0, p.r0]]), p, backend='cuda')[0]


def _blocks(img):
    from fastsar import process, resample_cuda
    resample_cuda.deramp(img, np.array([3e4, 0.0, 1e4]), np.array([0.5, 0, 0]), np.array([0, 0.5, 0]), 3e4, 200.0)
    return process._detect(img, 'host')


CALLS = {
    'exact': lambda ant, S: fastsar.ExactFormer(ant, F0, DF, K, *GRID, backend='cuda')(S),
    'exact float16': lambda ant, S: fastsar.ExactFormer(ant, F0, DF, K, *GRID, backend='cuda', profiles='float16')(S),
    'factorized': lambda ant, S: fastsar.ImageFormer(ant, F0, DF, K, *GRID, backend='cuda')(S),
    'gated': lambda ant, S: fastsar.form_image(S, ant, F0, DF, *GRID, backend='cuda', range_gate=True),
    'polar': lambda ant, S: fastsar.form_image(S, ant, F0, DF, *GRID, backend='cuda', algorithm='pfa'),
    'polar subimages': lambda ant, S: fastsar.form_image(S, ant, F0, DF, 512, 512, 0.3, 0.3, backend='cuda', algorithm='pfa',
                                                         pfa_subimages=2),
    'points': lambda ant, S: fastsar.backproject(S, ant, F0, DF, np.random.default_rng(1).uniform(-40, 40, (3000, 3)) * [1, 1, 0],
                                                 backend='cuda'),
    'mosaic': _mosaic,
    'omegak': _omegak,
    'host image in blocks': lambda ant, S: _blocks(S.copy()),
}


@pytest.mark.parametrize('own', [False, True], ids=['default stream', "the caller's stream"])
@pytest.mark.parametrize('name', CALLS)
def test_blocks_still_in_use(scene, busy_blocks, name, own):
    """Every way to form gives the same image when the memory it takes from the pool is still written by queued work."""
    import contextlib
    import cupy as cp
    ref = CALLS[name](*scene)
    cp.cuda.Device().synchronize()
    busy_blocks()
    with cp.cuda.Stream(non_blocking=True) if own else contextlib.nullcontext():
        got = CALLS[name](*scene)
    np.testing.assert_array_equal(got, ref)


def _slow_links(monkeypatch, cp):
    """Every stream made from here on starts behind some 200 ms of work, so that its first copies are still under way
    when the call that asked for them goes on. Returns the list of the streams made."""
    made, plain = [], cp.cuda.Stream

    class Slow(plain):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)
            other = plain.null
            _load(cp, 200)
            self.wait_event(other.record())
    monkeypatch.setattr(cp.cuda, 'Stream', Slow)
    return made


def test_staging_released_after_the_copies(scene, monkeypatch):
    """The page-locked buffers of the subimages' upload go back to their pool once the copies are complete: the next
    owner writes them at once."""
    import cupy as cp
    from fastsar import _subimage, memory
    _load(cp)
    S = scene[1]
    _slow_links(monkeypatch, cp)
    d = _subimage._cuda_resident(S)
    blocks = [np.frombuffer(memory._pinned_reused(1, 'staging'), np.uint8) for _ in range(3)]
    for b in blocks:
        b[:] = 77
    np.testing.assert_array_equal(d.get(), S)


def test_nothing_under_way_after_an_error(scene, monkeypatch):
    """A call that raises leaves no copy running into blocks it has given back."""
    import cupy as cp
    from fastsar import ffbp_cuda
    ant, S = scene
    _load(cp)
    stop = RuntimeError('stop')

    def fail(*a, **k):
        raise stop
    made = _slow_links(monkeypatch, cp)
    f = fastsar.ExactFormer(ant, F0, DF, K, *GRID, backend='cuda')
    f._k_pad = fail
    with pytest.raises(RuntimeError, match='stop'):
        f._form_cuda(S)
    assert made and all(s.done for s in made)
    with monkeypatch.context() as m:
        m.setattr(ffbp_cuda, '_host_peak', fail)
        m.setattr(ffbp_cuda, '_copy_rows', lambda d, s, n, c=ffbp_cuda._copy_rows, k=[]: (k.append(1), c(d, s, n) if len(k) < 2 else fail()))
        m.setattr(ffbp_cuda, '_block_rows', lambda K: 200)
        re, im = (cp.zeros((P, K), cp.float32) for _ in range(2))
        with pytest.raises(RuntimeError, match='stop'):
            ffbp_cuda._upload_planes(S, re, im, None, False, False)
    assert all(s.done for s in made)
    with monkeypatch.context() as m:
        from fastsar import _subimage
        link, copy = quick._Link, quick._copy_parts
        m.setattr(quick, '_Link', lambda size, timed: link(1 << 18, timed))
        m.setattr(quick, '_copy_parts', lambda d, s, k=[]: (k.append(1), copy(d, s) if len(k) < 2 else fail()))
        with pytest.raises(RuntimeError, match='stop'):
            _subimage._cuda_resident(S)
    assert all(s.done for s in made)
    with monkeypatch.context() as m:
        m.setattr(quick, '_cuda_fft', fail)
        with pytest.raises(RuntimeError, match='stop'):
            CALLS['polar'](ant, S)
    assert len(made) > 2 and all(s.done for s in made)
    # the last block of a stage whose output the device has no room for fails on its way down, another copy behind it
    with monkeypatch.context() as m:
        m.setenv('FASTSAR_CUDA_BLOCK_MB', '1')
        calls, fetch, last = [], quick._Link.fetch, [None]

        def down(self, src, host, after=None):
            calls.append(1)
            if len(calls) == last[0]:
                other = cp.cuda.Event()
                _load(cp, 200)
                other.record()
                self.up.wait_event(other)
                self.send(64, lambda b: None, cp.empty(64, cp.uint8).data)
                fail()
            return fetch(self, src, host, after)
        m.setattr(quick._Link, 'fetch', down)
        CALLS['polar'](ant, S)
        assert calls
        last[0], calls[:] = len(calls), []
        with pytest.raises(RuntimeError, match='stop'):
            CALLS['polar'](ant, S)
    assert all(s.done for s in made)


# a stream of the caller's own, and CUDA's per-thread default stream, which CUPY_CUDA_PER_THREAD_DEFAULT_STREAM=1 makes the
# current one: another stream in every thread, by one name
STREAMS = {"the caller's stream": lambda cp: cp.cuda.Stream(non_blocking=True), 'per-thread default stream': lambda cp: cp.cuda.Stream.ptds}


@pytest.mark.parametrize('stream', STREAMS)
def test_helper_threads_join_the_callers_stream(scene, monkeypatch, stream):
    """What a mosaic's worker threads prepare is complete, or in order, for a caller on a stream of its own and on the per-thread
    default stream; the caller's stream is the current one again afterwards, also when the call raises."""
    import cupy as cp
    ant, S = scene
    ref = _mosaic(ant, S)
    _load(cp)
    fft = cp.fft.fft

    def late(*a, **k):
        if threading.current_thread() is not threading.main_thread():
            _load(cp, 30)
        return fft(*a, **k)
    with STREAMS[stream](cp) as own:
        with monkeypatch.context() as m:
            m.setattr(cp.fft, 'fft', late)
            _load(cp, 200)                                   # what the threads read is still on its way when they start
            got = _mosaic(ant, S)
        assert cp.cuda.get_current_stream() == own
        bad = S.copy()
        bad[:] = np.nan
        with pytest.raises(ValueError, match='non-finite'):
            _mosaic(ant, bad)
        assert cp.cuda.get_current_stream() == own
    np.testing.assert_array_equal(got, ref)


def test_scansar_on_the_per_thread_default_stream(tmp_path):
    """The threads that make the map's rows read what the caller's thread sends to the device: complete there first."""
    import cupy as cp
    from fastsar import sim
    d = str(tmp_path)
    sim.write_palsar_scansar(d, np.zeros((1, 3)), np.ones(1), 40.79, -77.86, 351.0, heading=30.0, cycles=2)
    kw = dict(spacing=100.0, height=351.0, backend='cuda')
    ref = fastsar.form_scansar(d, **kw)['data']
    _load(cp)
    with cp.cuda.Stream.ptds:
        _load(cp, 300)
        got = fastsar.form_scansar(d, **kw)['data']
    assert np.isfinite(ref).any()
    np.testing.assert_array_equal(got, ref)


def test_surface_rows_on_the_callers_stream():
    """The multilook grid's rows, made on worker threads, are those of the host when the caller has a stream of its own
    with work queued."""
    import cupy as cp
    from fastsar import scansar
    args = (0.0, 100.0, 1.0, 1.0, 300, 200, lambda x, y: (np.asarray(x) * 1e-5, np.asarray(y) * 1e-5),
            lambda lat, lon: np.zeros(np.shape(lat)))
    _load(cp)
    out = []
    for own in (False, True):
        with cp.cuda.Stream(non_blocking=True) if own else cp.cuda.Stream.null:
            if own:
                _load(cp, 200)
            g = scansar._GridRows(*args, device=True)
            g.rows(0, 300)
            cp.cuda.Device().synchronize()
            out.append(g.off.get())
            g.close()
    np.testing.assert_array_equal(out[0], out[1])


def test_a_former_runs_on_its_own_device(scene, monkeypatch):
    """A former's calls run on the GPU it was made on, whichever is current (with another one current, its kernels met another
    device's memory and the process lost its GPU); a CuPy history of another GPU is copied there. With one GPU: the device
    asked for; with two: the images."""
    import cupy as cp
    ant, S = scene
    makes = {'ImageFormer': lambda: fastsar.ImageFormer(ant, F0, DF, K, *GRID, backend='cuda'),
             'ExactFormer': lambda: fastsar.ExactFormer(ant, F0, DF, K, *GRID, backend='cuda')}
    here = cp.cuda.Device().id
    n = cp.cuda.runtime.getDeviceCount()
    for name, make in makes.items():
        f = make()
        want = f(S)
        assert f._device == here
        if n > 1:
            with cp.cuda.Device((here + 1) % n):
                np.testing.assert_array_equal(f(S), want)
                np.testing.assert_array_equal(f(cp.asarray(S)), want)
                assert cp.cuda.Device().id != here
        seen, device = [], cp.cuda.Device

        def asked(*a):
            seen.append(a)
            return device(*a)
        with monkeypatch.context() as m:
            m.setattr(cp.cuda, 'Device', asked)
            np.testing.assert_array_equal(f(S), want)
        assert seen[0] == (here,), (name, seen[:2])


def test_uploads_are_whole_on_a_stream_of_the_callers(scene):
    """resample_cuda.upload and ffbp_cuda._to_device_now from ordinary memory: a kernel of any stream that starts right after them
    meets the whole array. (The copy could return before its last part had arrived.)"""
    import cupy as cp
    from fastsar import ffbp_cuda, resample_cuda
    turn = cp.ElementwiseKernel('raw T x, int64 n', 'T y', 'y = x[n - 1 - i];', 'fastsar_test_turn')     # the last bytes first
    n = 15 << 10                                       # (60 KB: every second copy was short)
    a, bad = np.empty(n, np.float32), 0

    def into(a):
        d = cp.empty(n, cp.float32)
        ffbp_cuda._to_device_now(d, a)
        return d
    with cp.cuda.Stream(non_blocking=True):
        y = cp.empty(n, cp.float32)
        for k in range(300):
            a[:] = k + 1
            turn((resample_cuda.upload if k % 2 else into)(a), np.int64(n), y)
            bad += bool((y.get() != k + 1).any())
    assert bad == 0
