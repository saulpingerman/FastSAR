"""The jax backend's streamed first level: a phase history whose planes and one first-level child do not fit in the
device memory JAX reports is formed from host memory, in blocks of pulses, as the cuda backend streams it.

  budget       a device limit below the history's planes (memory._jax_stats patched): the former streams, says so
               in a MemoryWarning, and its image matches the in-memory one and the cpu former's, float32 and float16
  passes       blocks of one output pulse and groups over several passes give the same image
  forced       FASTSAR_JAX_STREAM=1 streams a history that fits, and nothing else changes
  stage        former.stage() of a history that streams keeps it on the host, and former(staged) streams it
  reactive     an in-memory program that runs out of device memory: the former streams instead
  MemoryError  a limit below one block of Dp pulses and one child; a streamed program that keeps running out of memory
               halves its groups and blocks, then raises at one child in blocks of Dp pulses
  GPU (cuda)   a JAX process whose GPU memory XLA_PYTHON_CLIENT_MEM_FRACTION holds below the history's planes forms it
               streamed, within the levels of test_api.py of the cuda and cpu images

The levels: the jax backends' images within -60 dB of each other and the cpu former's at float32 (test_api.py's
test_backend_vs_jax), float16 within -45 dB of float32 (test_cuda_float16); the streamed image within -100 dB of the
in-memory one at float32 and -70 dB at float16 (the blocks change only the order of the filters' sums)."""
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

import fastsar
from fastsar import memory as fmem, sim, ffbp2

GRID = dict(nx=128, ny=128, spx=0.5, spy=0.5, e1=(0.0, 1.0, 0.0), e2=(1.0, 0.0, 0.0))
LIM = dict(float32=-100.0, float16=-70.0)        # streamed against in-memory
CPU = dict(float32=-60.0, float16=-45.0)         # against the cpu former's float32 image
PMAX = 0.6        # one plan for every backend compared here (their defaults differ by device class: precision.md)


def rel_db(a, b):
    return 10 * np.log10(np.sum(np.abs(a - b) ** 2) / np.sum(np.abs(b) ** 2))


@pytest.fixture(scope='module')
def scene():
    rng = np.random.default_rng(5)
    col = sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    pos = np.stack([rng.uniform(-25, 25, 30), rng.uniform(-25, 25, 30), np.zeros(30)], 1)
    S = sim.simulate_brute(col, pos, rng.standard_normal(30) + 1j * rng.standard_normal(30)).astype(np.complex64)
    cpu = fastsar.ImageFormer(col.ant, col.fmin, col.df, col.K, **GRID, backend='cpu', levels=2, pmax=PMAX)(S)
    return col, S, cpu


def former(col, precision, **kw):
    return fastsar.ImageFormer(col.ant, col.fmin, col.df, col.K, **GRID, backend='jax', precision=precision, levels=2,
                               **dict(dict(pmax=PMAX), **kw))


def limit(mp, nbytes):
    """JAX's device as reporting nbytes free."""
    mp.setattr(fmem, '_jax_stats', lambda: dict(bytes_limit=float(nbytes), bytes_in_use=0.0))


def streamed_call(f, S):
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        img = f(S)
    return img, [str(w.message) for w in wl if issubclass(w.category, fastsar.MemoryWarning)]


@pytest.mark.parametrize('precision', ['float32', 'float16'])
def test_streams_below_the_planes(scene, precision, monkeypatch):
    col, S, cpu = scene
    monkeypatch.delenv('FASTSAR_JAX_STREAM', raising=False)
    f = former(col, precision)
    plain = f(S)
    assert getattr(f, '_streamed', None) is None
    need = fmem.full_speed(f._plan, f._Kf, 'jax')[0]
    planes = 8.0 * S.size
    lv = f._plan['levels'][0]
    budget = f._stream_need(ffbp2.stream_layout(f._plan, 4), lv['C'] // 4, 1)      # about 4 passes of short blocks
    assert budget < need
    with monkeypatch.context() as mp:
        limit(mp, budget)
        img, msgs = streamed_call(f, S)
        st = f._streamed
    print(f'  {precision}: planes {planes / 1e6:.2f} MB, budget {budget / 1e6:.2f} MB: {st}')
    print(f'  streamed vs in-memory {rel_db(img, plain):.1f} dB, vs cpu {rel_db(img, cpu):.1f} dB '
          f'(in-memory vs cpu {rel_db(plain, cpu):.1f} dB)')
    assert len(msgs) == 1 and 'streams' in msgs[0] and 'host memory' in msgs[0], msgs
    assert st['passes'] > 1 and st['blocks'] > 1
    assert np.isfinite(img).all() and f.fallback is None
    assert rel_db(img, plain) < LIM[precision]
    assert rel_db(img, cpu) < CPU[precision]


@pytest.mark.parametrize('m,n', [(1, 1), (1, 5), (3, 16), (None, None)])
def test_blocks_and_passes(scene, m, n, monkeypatch):
    """One output pulse per block (R = Dp rows), groups that do not divide the children, one pass of one block."""
    col, S, cpu = scene
    monkeypatch.setenv('FASTSAR_JAX_STREAM', '1')
    f = former(col, 'float32')
    real = f._stream_sizes
    monkeypatch.setattr(f, '_stream_sizes', lambda avail: real(float('inf'), m=m, n=n))
    img = f(S)
    st = f._streamed
    monkeypatch.delenv('FASTSAR_JAX_STREAM')
    plain = former(col, 'float32')(S)
    print(f'  m {m} n {n}: {st}: vs in-memory {rel_db(img, plain):.1f} dB')
    if m is None:
        assert st['blocks'] == 1 and st['passes'] == 1
    else:
        assert st['m'] == m and st['children'] <= n
    assert rel_db(img, plain) < LIM['float32']


def test_forced_and_staged(scene, monkeypatch):
    """FASTSAR_JAX_STREAM=1 streams a history that fits, without a warning; a staged history that streams stays on the
    host (no device planes) and forms the same image; a former of a history that fits is unchanged by the module."""
    col, S, cpu = scene
    monkeypatch.delenv('FASTSAR_JAX_STREAM', raising=False)
    plain = former(col, 'float32')(S)
    monkeypatch.setenv('FASTSAR_JAX_STREAM', '1')
    f = former(col, 'float32')
    img, msgs = streamed_call(f, S)
    assert msgs == [] and f._streamed['passes'] >= 1
    staged = f.stage(S)
    assert staged.hre is None and staged.raw
    again = f(staged)
    assert np.array_equal(img, again)
    assert rel_db(img, plain) < LIM['float32']


def test_window_off_and_complex128(scene, monkeypatch):
    col, S, cpu = scene
    monkeypatch.delenv('FASTSAR_JAX_STREAM', raising=False)
    S2 = S.astype(np.complex128) * (1 + 1e-7j)
    plain = former(col, 'float32', window=False)(S2)
    monkeypatch.setenv('FASTSAR_JAX_STREAM', '1')
    img = former(col, 'float32', window=False)(S2)
    assert rel_db(img, plain) < LIM['float32']


def test_non_finite_samples(scene, monkeypatch):
    col, S, cpu = scene
    monkeypatch.setenv('FASTSAR_JAX_STREAM', '1')
    bad = S.copy()
    bad[57, 3] = np.nan
    with pytest.raises(ValueError, match='first in pulse 57'):
        former(col, 'float32')(bad)


def test_out_of_memory_in_memory_streams(scene, monkeypatch):
    """The in-memory program raising RESOURCE_EXHAUSTED (at once, or when its result is read): the former streams the
    history instead, with a MemoryWarning that says why."""
    from jax.errors import JaxRuntimeError
    col, S, cpu = scene
    monkeypatch.delenv('FASTSAR_JAX_STREAM', raising=False)
    f = former(col, 'float32')
    plain = f(S)
    real = f._fn

    class Stub:
        def __init__(self, later):
            self.stages, self.pad, self.stream, self.later = real.stages, real.pad, real.stream, later

        def __call__(self, hre, him, arrs):
            if not self.later:
                raise JaxRuntimeError('RESOURCE_EXHAUSTED: Out of memory while trying to allocate 2.0G')

            class Pending:
                def block_until_ready(self):
                    raise JaxRuntimeError('RESOURCE_EXHAUSTED: Out of memory while trying to allocate 2.0G')
            return Pending(), Pending()

    for later in (False, True):
        f._fn = Stub(later)
        try:
            img, msgs = streamed_call(f, S)
        finally:
            f._fn = real
        assert len(msgs) == 1 and 'ran out of device memory' in msgs[0], msgs
        assert rel_db(img, plain) < LIM['float32']


def test_memory_error(scene, monkeypatch):
    """A device that cannot hold one block of Dp pulses and one child even streamed: the documented MemoryError, at
    once from the sizes, and after the halvings from a streamed program that keeps running out of memory."""
    from jax.errors import JaxRuntimeError
    col, S, cpu = scene
    monkeypatch.delenv('FASTSAR_JAX_STREAM', raising=False)
    f = former(col, 'float32')
    one = f._stream_need(ffbp2.stream_layout(f._plan, 1), 1, 1)
    with monkeypatch.context() as mp:
        limit(mp, 0.9 * one)
        with pytest.raises(MemoryError, match='does not fit in device memory.*streamed from host memory'):
            f(S)
    # a block function that runs out of memory above the smallest block (one output pulse) or 1 child a pass, then
    # always
    real = f._fn
    for floor in (ffbp2.stream_layout(f._plan, 1)['R'], 0):
        seen = []

        def block(x, c0p, slp, b, carry, z, arrs, m, cb, floor=floor, seen=seen):
            seen.append((x.shape[1], c0p.shape[0]))
            if x.shape[1] > floor or c0p.shape[0] > 1:
                raise JaxRuntimeError('RESOURCE_EXHAUSTED: Out of memory while trying to allocate 1.0G')
            return real.stream['block'](x, c0p, slp, b, carry, z, arrs, m=m, cb=cb)

        class Stub:
            def __init__(self):
                self.stages, self.pad, self.stream = real.stages, real.pad, dict(real.stream, block=block)

            def __call__(self, *a):
                raise AssertionError('the in-memory program ran')
        monkeypatch.setenv('FASTSAR_JAX_STREAM', '1')
        f._fn = Stub()
        try:
            if floor:
                img, msgs = streamed_call(f, S)
                print(f'  out of memory above {floor} rows and 1 child: tried {sorted(set(seen), reverse=True)}; {f._streamed}')
                assert f._streamed['R'] <= floor and f._streamed['children'] == 1
                assert msgs and all('ran out of memory' in m for m in msgs)
                assert rel_db(img, former(col, 'float32')(S)) < LIM['float32']
            else:
                with pytest.raises(MemoryError, match='does not fit in device memory'):
                    f(S)
        finally:
            f._fn = real
            monkeypatch.delenv('FASTSAR_JAX_STREAM')


def test_memory_model_streams_where_the_planes_do_not_fit():
    """full_speed('jax') holds the history's planes and one child; streamed, one child a pass in blocks of the
    in-memory program's length needs a small part of a long history's planes (242,865 by 12,800 samples, the 2024
    Capella spotlight's shape)."""
    col = sim.Collect(fmin=9.4e9, df=1.2e5, K=12800, ant=np.stack([np.full(242865, -6e5), np.linspace(-6e3, 6e3, 242865),
                                                                    np.full(242865, 4e5)], 1), res=0.5)
    plan = ffbp2.make_plan(col, 1024, 1024, 0.18, 0.18, T=32, nlev=3)
    need, parts = fmem.full_speed(plan, col.K, 'jax')
    assert parts['history'] == 8.0 * 242865 * 12800 and need > parts['history'] + parts['first_level']
    lay = ffbp2.stream_layout(plan, max(1, fmem.JAX_STREAM_SAMPLES // (col.K * plan['levels'][0]['Dp'])))
    one = fmem.jax_stream_bytes(plan, col.K, lay, 1, 1)
    lv = plan['levels'][0]
    print(f'  first level C {lv["C"]} Dk {lv["Dk"]} Dp {lv["Dp"]} Po {lv["Po"]} Ko {lv["Ko"]}; in memory {need / 1e9:.1f} GB; '
          f'streamed, one child a pass, {one / 1e9:.2f} GB')
    assert one < 0.25 * parts['history']


@pytest.mark.cuda
def test_gpu_limited_by_xla(tmp_path):
    """On a GPU, in a process whose JAX may take less memory than the history's planes (XLA_PYTHON_CLIENT_MEM_FRACTION):
    the jax former streams, at float32 and float16, and its images agree with the cuda and cpu formers' as test_api.py
    requires of the backends."""
    import cupy
    total = cupy.cuda.Device().mem_info[1]
    P, K = 6000, 20000                                       # 0.96 GB of float32 planes, beside a 0.5 GB limit
    rng = np.random.default_rng(7)
    ant = np.stack([np.full(P, -5e5), np.linspace(-3e3, 3e3, P), np.full(P, 4e5)], 1)
    S = (rng.standard_normal((P, K), np.float32) + 1j * rng.standard_normal((P, K), np.float32)).astype(np.complex64)
    path = tmp_path / 'h.npz'
    np.savez(path, S=S, ant=ant)
    sp = 0.6 * 299792458.0 / (2 * K * 2e4)                    # 400 MHz of band, pixels at 0.6 of the resolution (K21's)
    grid = dict(nx=512, ny=512, spx=sp, spy=sp)
    args = (ant, 9.5e9, 2e4, K)
    code = f'''
import sys, warnings, numpy as np
sys.path.insert(0, {os.path.dirname(os.path.dirname(fastsar.__file__))!r})
import fastsar, jax
d = np.load({str(path)!r})
out = {{}}
for prec in ('float32', 'float16'):
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        f = fastsar.ImageFormer(d['ant'], 9.5e9, 2e4, {K}, {grid['nx']}, {grid['ny']}, {grid['spx']!r}, {grid['spy']!r}, backend='jax', precision=prec, pmax={PMAX!r})
        out[prec] = f(d['S'])
    assert any('streams' in str(w.message) for w in wl), [str(w.message) for w in wl]
    print(prec, f._streamed, jax.devices()[0].memory_stats()['bytes_limit'])
np.savez({str(tmp_path / 'out.npz')!r}, **out)
'''
    env = dict(os.environ, XLA_PYTHON_CLIENT_MEM_FRACTION=f'{0.5e9 / total:.5f}', XLA_PYTHON_CLIENT_PREALLOCATE='false')
    env.pop('FASTSAR_JAX_STREAM', None)
    r = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=900)
    print(r.stdout[-2000:], r.stderr[-3000:])
    assert r.returncode == 0
    got = np.load(tmp_path / 'out.npz')
    cuda32 = fastsar.ImageFormer(*args, **grid, backend='cuda', pmax=PMAX)(S)
    cpu = fastsar.ImageFormer(*args, **grid, backend='cpu', pmax=PMAX)(S)
    for prec in ('float32', 'float16'):
        e_cuda, e_cpu = rel_db(got[prec], cuda32), rel_db(got[prec], cpu)
        print(f'  jax {prec} streamed: vs cuda float32 {e_cuda:.1f} dB, vs cpu {e_cpu:.1f} dB')
        assert e_cuda < CPU[prec] and e_cpu < CPU[prec]
