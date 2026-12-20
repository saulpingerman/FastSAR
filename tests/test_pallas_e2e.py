"""End-to-end check of the TPU kernels (level kernel and fused final stage) in interpret mode on the CPU: the pallas2
image against the dense image on the simulated scene. FFBP_FORCE_TPU_KERNELS and the interpret-mode wrappers are
set for this module only; FASTSAR_TEST_NLEV (default 2) sets the number of levels."""
import os

import numpy as np
import pytest

from fastsar import sim, ffbp2, pallas_ffbp

pytestmark = pytest.mark.usefixtures('jax_cpu')


@pytest.fixture(scope='module', autouse=True)
def tpu_kernels_interpreted():
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv('FFBP_FORCE_TPU_KERNELS', '1')
        for name in ('fused_rotate_dec_k2', 'fused_rotate_dec_k3', 'fused_final', 'fused_final2', 'fused_final3'):
            _o = getattr(pallas_ffbp, name)
            mp.setattr(pallas_ffbp, name, (lambda o: lambda *a, **k: o(*a, **{**k, 'interpret': True}))(_o))
        yield


@pytest.fixture(scope='module')
def scene():
    rng = np.random.default_rng(1)
    col = sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    pos = np.stack([rng.uniform(-25, 25, 40), rng.uniform(-25, 25, 40), np.zeros(40)], 1)
    amp = rng.standard_normal(40) + 1j * rng.standard_normal(40)
    S = sim.simulate_brute(col, pos, amp).astype(np.complex64)
    n = 128
    nlev = int(os.environ.get('FASTSAR_TEST_NLEV', '2'))
    plan = ffbp2.make_plan(col, n, n, 0.5, 0.5, T=16, nlev=nlev, pmax=0.4)
    print('levels', nlev)
    return S, plan, ffbp2.collection_arrays(plan, col.ant)


# thresholds about 5 dB above the values measured on the CPU (interpret mode) when they were set
@pytest.mark.parametrize('pol', ['fp32_fast', 'fp32_high'])
def test_tpu_kernels_vs_dense(scene, pol, monkeypatch):
    S, plan, coll = scene
    bad = []
    hre, him, _ = ffbp2.prepare(pol, S)
    out = {}
    dense_rule, tqp = ffbp2.dense_pulse_filter, ffbp2.FINAL_VMEM_TQP
    for key, filt, kw in (('dense', 'dense', {}), ('pallas2', 'pallas2', dict(pallas_pb=128, pallas_nc=4, pallas_ng=2)),
                          ('banded', 'pallas2', dict(pallas_pb=128, pallas_nc=4, pallas_ng=2)),
                          ('qchunks', 'pallas2', dict(pallas_pb=128, pallas_nc=4, pallas_ng=2)),
                          ('capped', 'pallas2', dict(pallas_pb=128, pallas_nc=4, pallas_ng=2, pallas_win_cap=1))):
        with monkeypatch.context() as mp:
            mp.setattr(ffbp2, 'dense_pulse_filter', (lambda lv: False) if key == 'banded' else dense_rule)   # banded: the long-aperture form
            mp.setattr(ffbp2, 'FINAL_VMEM_TQP', 8 * 16 * 128 if key == 'qchunks' else tqp)                   # final stage in chunks of 8 rows
            static = ffbp2.static_arrays(pol, plan, filt)
            arrs = ffbp2.device_arrays(pol, plan, coll, static)
            fn = ffbp2.make_ffbp(pol, plan, filt, 1 << 24, 'direct', **kw)
            re, im = fn(*fn.pad(hre, him), arrs)          # the history padded once, as ImageFormer passes it
        out[key] = np.asarray(re) + 1j * np.asarray(im)
        if key == 'banded':
            assert any('Wp' in la for la in arrs['levels']), 'the banded pulse filter was not used'
    for key in ('pallas2', 'banded', 'qchunks', 'capped'):
        d = out[key] - out['dense']
        e = 10 * np.log10(np.sum(np.abs(d) ** 2) / np.sum(np.abs(out['dense']) ** 2))
        lim = -40 if pol == 'fp32_fast' else -90
        if not e < lim:
            bad.append(f'{pol} {key}: {e:.1f} dB (limit {lim} dB)')
        print(pol, '%s (tpu kernels, interpret) vs dense: %.1f dB' % (key, e))
    assert not bad, 'FAILED: ' + '; '.join(bad)


def test_prepare_bounds_the_blocks_in_flight(scene, monkeypatch):
    """prepare's block-wise upload waits for the oldest block once more than UPLOAD_INFLIGHT are on their way (the
    device holds every block it has been handed while the host fills the next): every block waited for in order but the
    last UPLOAD_INFLIGHT, none waited for before its turn; the planes those of the upload without waits."""
    import warnings
    import jax
    S, plan, coll = scene
    fn = ffbp2.make_ffbp('fp32_high', plan, 'pallas2', 1 << 24, 'direct', pallas_pb=128, pallas_nc=4, pallas_ng=2)
    monkeypatch.setattr(ffbp2, '_blocked_upload', lambda: True)
    monkeypatch.setattr(ffbp2, 'UPLOAD_ROWS', 32)
    monkeypatch.setattr(ffbp2, 'UPLOAD_MIN_BYTES', 0)
    nblk, k = -(-S.shape[0] // 32), ffbp2.UPLOAD_INFLIGHT
    puts, waits = [], []
    real_put, real_wait = jax.device_put, jax.block_until_ready
    monkeypatch.setattr(jax, 'device_put', lambda x, *a, **k: (puts.append(id(x)), real_put(x, *a, **k))[1])

    def wait(x):
        waits.append(len(puts) // 2)              # blocks handed over when the oldest is waited for
        return real_wait(x)
    monkeypatch.setattr(jax, 'block_until_ready', wait)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Some donated buffers were not usable')
        a = ffbp2.prepare('fp32_high', S, fn.layout)
        monkeypatch.setattr(ffbp2, 'UPLOAD_INFLIGHT', 10 ** 9)
        b = ffbp2.prepare('fp32_high', S, fn.layout)
    print(f'  {nblk} blocks: waited for {len(waits[:nblk - k])} of them, after blocks {waits[:nblk - k]}')
    assert len(puts) == 4 * nblk
    assert waits[:nblk - k] == list(range(k + 1, nblk + 1))
    for x, y in zip(a[:2], b[:2]):
        assert np.array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize('pol', ['fp32_high', 'bf16'])
def test_prepare_into_layout(scene, pol, monkeypatch):
    """prepare's block-wise upload into the first-level kernel's padded planes (form.layout) gives the planes that
    form.pad makes from the unpadded ones, and form.pad passes them unchanged."""
    import warnings
    S, plan, coll = scene
    fn = ffbp2.make_ffbp(pol, plan, 'pallas2', 1 << 24, 'direct', pallas_pb=128, pallas_nc=4, pallas_ng=2)
    assert fn.layout is not None
    a = fn.pad(*ffbp2.prepare(pol, S)[:2])
    monkeypatch.setattr(ffbp2, '_blocked_upload', lambda: True)
    monkeypatch.setattr(ffbp2, 'UPLOAD_ROWS', 100)
    monkeypatch.setattr(ffbp2, 'UPLOAD_MIN_BYTES', 0)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Some donated buffers were not usable')
        hre, him, _ = ffbp2.prepare(pol, S, fn.layout)
    b = fn.pad(hre, him)
    assert b[0] is hre and b[1] is him
    for x, y in zip(a, b):
        assert x.shape == y.shape and x.dtype == y.dtype and np.array_equal(np.asarray(x), np.asarray(y))
    print(f'  prepare {pol}: planes uploaded into the padded layout equal form.pad\'s')


def test_vmem_retry(scene, monkeypatch):
    """ImageFormer(backend='tpu') whose level kernel runs out of vector memory (simulated for pulse blocks of more than
    a quarter of the first cap) retries with smaller pulse blocks, remembers the cap for the plan, and forms the image
    of the jax backend."""
    import jax
    import fastsar
    from fastsar import api, sim as fsim
    col = fsim.make_collect(res=0.5, scene=60.0, r0=5e3)
    S = scene[0]
    seen = []
    k3 = pallas_ffbp.fused_rotate_dec_k3

    def tight(*a, **k):
        pb, win = k['pb'], a[4]['win']
        seen.append(pb * win)
        if pb * win > lim[0]:
            seen.append('raised')
            raise jax.errors.JaxRuntimeError('RESOURCE_EXHAUSTED: XLA:TPU compile permanent error. Ran out of memory in memory space vmem.')
        return k3(*a, **k)

    lim = [None]
    monkeypatch.setattr(pallas_ffbp, 'fused_rotate_dec_k3', tight)
    monkeypatch.setattr(api, '_WIN_CAPS', {})
    # one plan for both formers (pmax given): the default plans may differ by device class (a release may give the
    # TPU v5e a wider plan than jax's common one), and this test compares the images
    f = fastsar.ImageFormer(col.ant, col.fmin, col.df, S.shape[1], 128, 128, 0.5, 0.5, backend='tpu', pmax=0.6)
    wmax = max(b['win'] for b in f._fn.stages['bands'].values())
    lim[0] = 32 * wmax                       # the third cap (128, 64, 32 times the widest window) fits
    with pytest.warns(UserWarning, match='vector memory'):
        img = f(S)
    assert list(api._WIN_CAPS.values()) == [32 * wmax] and f._fn.stages['win_cap'] == 32 * wmax
    last = seen[len(seen) - seen[::-1].index('raised'):]                 # the kernel calls of the attempt that formed
    assert last and max(last) <= 32 * wmax
    ref = fastsar.ImageFormer(col.ant, col.fmin, col.df, S.shape[1], 128, 128, 0.5, 0.5, backend='jax', pmax=0.6)(S)
    e = 10 * np.log10(np.sum(np.abs(img - ref) ** 2) / np.sum(np.abs(ref) ** 2))
    print(f'  vmem retry: cap {32 * wmax} samples, image vs jax backend {e:.1f} dB')
    assert e < -80


def test_vmem_retry_segments(scene, monkeypatch):
    """A level kernel whose band's block of the decimation matrix alone exceeds the vector memory (simulated: an
    unsegmented first-level band raises at any pulse block, as a Capella spotlight's 29,952 by 512 block did on a v6e
    at 4,096 pixels) is retried with smaller pulse blocks down to the smallest, then with the range line cut into
    segments (a MemoryWarning saying so, the cap kept for the plan) and pulse blocks from the largest again; the image
    is the jax backend's."""
    import jax
    import fastsar
    from fastsar import api, sim as fsim
    col = fsim.make_collect(res=0.5, scene=60.0, r0=5e3)
    S = scene[0]
    seen = []
    k3 = pallas_ffbp.fused_rotate_dec_k3

    def tight(*a, **k):
        band = a[4]
        seen.append((k['pb'], band['ns']))
        if band['K'] == big[0] and band['ns'] == 1:
            raise jax.errors.JaxRuntimeError('RESOURCE_EXHAUSTED: XLA:TPU compile permanent error. Ran out of memory in '
                                             'memory space vmem. Used 185.82M of 127.94M vmem.')
        return k3(*a, **k)

    big = [None]
    monkeypatch.setattr(pallas_ffbp, 'fused_rotate_dec_k3', tight)
    monkeypatch.setattr(api, '_WIN_CAPS', {})
    monkeypatch.setattr(api, '_SEG_CAPS', {})
    monkeypatch.setattr(api, '_JAX_PROGRAMS', {})          # (programs of the same plan, traced by earlier tests)
    # one plan for both formers (pmax given), as test_vmem_retry
    f = fastsar.ImageFormer(col.ant, col.fmin, col.df, S.shape[1], 128, 128, 0.5, 0.5, backend='tpu', pmax=0.6)
    lv0 = f._plan['levels'][0]
    band0 = f._fn.stages['bands'][(lv0['P'], lv0['K'], lv0['Dk'])]
    assert band0['nb'] == 1 and band0['ns'] == 1
    big[0] = band0['K']
    with pytest.warns(UserWarning, match='segments') as rec:
        img = f(S)
    msgs = [str(w.message) for w in rec]
    cap = min(api._SEG_FIRST, band0['win'] * band0['kob'] // 2)
    band1 = f._fn.stages['bands'][(lv0['P'], lv0['K'], lv0['Dk'])]
    print(f'  {len(msgs)} warnings; first-level band {band0["win"]} x {band0["kob"]} -> {band1["ns"]} segments of '
          f'{band1["seg"]} (cap {cap}); kernel calls (pulse block, segments) {seen}')
    assert sum('pulse blocks of at most' in m for m in msgs) >= 1 and sum('segments' in m for m in msgs) == 1
    assert list(api._SEG_CAPS.values()) == [cap] and f._fn.stages['seg_cap'] == cap and not api._WIN_CAPS
    assert band1['ns'] > 1 and band1['seg'] * band1['kob'] <= cap
    ref = fastsar.ImageFormer(col.ant, col.fmin, col.df, S.shape[1], 128, 128, 0.5, 0.5, backend='jax', pmax=0.6)(S)
    e = 10 * np.log10(np.sum(np.abs(img - ref) ** 2) / np.sum(np.abs(ref) ** 2))
    print(f'  vmem retry with segments: image vs jax backend {e:.1f} dB')
    assert e < -80


@pytest.mark.parametrize('pol', ['fp32_high', 'fp32_fast'])
def test_banded_first_level_holds_its_pulses(scene, pol, monkeypatch):
    """A first level with a banded pulse filter (the long-aperture form, forced here) holds the history's rows up to its
    last pulse's block on the device, not the filter's blocks of zeros after it, which the level kernel writes itself:
    form.layout's rows are the pulses and the filter's leading zeros rounded to the pulse block, fewer than the
    kernel's output rows, and memory.tpu_need counts those planes. The image equals, bit for bit, the one of the
    layout that held every row (1.0.0's first candidates')."""
    from fastsar import memory as fmem
    S, plan, coll = scene
    monkeypatch.setattr(ffbp2, 'dense_pulse_filter', lambda lv: False)
    lv0 = plan['levels'][0]
    kw = dict(pallas_pb=128, pallas_nc=4, pallas_ng=2)
    imgs, lays = {}, {}
    real = ffbp2.tpu_first_level
    for name in ('rows', 'all'):
        with monkeypatch.context() as mp:
            if name == 'all':                     # the old layout: the history holds the kernel's rows
                mp.setattr(ffbp2, 'tpu_first_level', lambda *a, **k: dict(real(*a, **k), rows=real(*a, **k)['out']))
            static = ffbp2.static_arrays(pol, plan, 'pallas2')
            arrs = ffbp2.device_arrays(pol, plan, coll, static)
            fn = ffbp2.make_ffbp(pol, plan, 'pallas2', 1 << 24, 'direct', **kw)
            hre, him, _ = ffbp2.prepare(pol, S)
            re, im = fn(*fn.pad(hre, him), arrs)
            imgs[name], lays[name] = np.asarray(re) + 1j * np.asarray(im), fn.layout
    first = real(plan, 2, pallas_pb=128, pallas_nc=4)
    bf = ffbp2.banded_fir(lv0['fir_p'], lv0['Dp'], lv0['P'])
    pb = first['pb']
    print(f'  {pol}: {lv0["P"]} pulses, Dp {lv0["Dp"]}, front {first["front"]}: history rows {lays["rows"]["Pp"]} '
          f'(1.0.0: {lays["all"]["Pp"]}), kernel rows {first["out"]}, banded blocks {bf["nb"]} x {bf["block"]}')
    assert first['banded'] and lays['rows']['Pp'] == -(-(lv0['P'] + bf['pl']) // pb) * pb == first['rows']
    assert first['rows'] < first['out'] == lays['all']['Pp'] == -(-max(lv0['P'] + bf['pl'], bf['nb'] * bf['block']) // pb) * pb
    assert np.array_equal(imgs['rows'], imgs['all'])
    need = fmem.tpu_need(plan, lv0['K'], 2, )
    assert need['history'] == 8.0 * first['rows'] * first['band']['Kpad']


def test_upload_memory_error(scene, monkeypatch):
    """A device out of memory during the upload raises MemoryError whatever class the runtime used (a TPU buffer
    allocation that failed surfaced as a ValueError carrying RESOURCE_EXHAUSTED)."""
    import fastsar
    from fastsar import ffbp2 as f2, sim as fsim
    col = fsim.make_collect(res=0.5, scene=60.0, r0=5e3)
    S = scene[0]
    f = fastsar.ImageFormer(col.ant, col.fmin, col.df, S.shape[1], 128, 128, 0.5, 0.5, backend='tpu')
    for exc in (ValueError, RuntimeError):
        def boom(*a, exc=exc, **k):
            raise exc('RESOURCE_EXHAUSTED: E0100: RuntimeBufferAllocationFailure: Error allocating device buffer')
        monkeypatch.setattr(f2, 'prepare', boom)
        with pytest.raises(MemoryError, match='does not fit in device memory'):
            f(S)
    monkeypatch.setattr(f2, 'prepare', lambda *a, **k: (_ for _ in ()).throw(ValueError('something else')))
    with pytest.raises(ValueError, match='something else'):
        f(S)
    print('  upload: RESOURCE_EXHAUSTED as ValueError and RuntimeError -> MemoryError; other errors pass through')


def test_tpu_image_with_empty_first_filter_columns():
    """ImageFormer(backend='tpu') at pmax 0.7 on a collection whose first-level range filter has all-zero first columns
    and a margin beyond the lane-aligned filter length (Dk 9, 127 taps, pl 131: Iowa's first level at pmax 0.7, on a
    row of 4,800 samples cut into three output blocks). 1.0.0's first candidates raised an AssertionError building
    it; the image matches the cpu and jax backends' at the same pmax."""
    import math
    import fastsar
    from fastsar import sim as fsim
    C = 299792458.0
    fc, r0, n, sp, P, K, df = 9.6e9, 5e3, 128, 0.5, 128, 4800, 405e3
    psi = math.radians(30.0)
    dy = C / fc * r0 / (2 * 1.5 * n * sp)
    ant = np.stack([np.full(P, -r0 * math.cos(psi)), (np.arange(P) - (P - 1) / 2) * dy, np.full(P, r0 * math.sin(psi))], 1)
    fmin = fc - K // 2 * df
    rng = np.random.default_rng(3)
    pos = np.stack([rng.uniform(-28, 28, 30), rng.uniform(-28, 28, 30), np.zeros(30)], 1)
    amp = rng.standard_normal(30) + 1j * rng.standard_normal(30)
    S = fsim.simulate_brute(fsim.Collect(fmin=fmin, df=df, K=K, ant=ant, res=0.5), pos, amp).astype(np.complex64)
    f = fastsar.ImageFormer(ant, fmin, df, K, n, n, sp, sp, backend='tpu', pmax=0.7)
    lv = f._plan['levels'][0]
    band = f._fn.stages['bands'][(lv['P'], lv['K'], lv['Dk'])]
    L, pl = lv['fir_k']['L'], lv['fir_k']['pl']
    assert (lv['Dk'], L, pl) == (9, 127, 131) and band['nb'] > 1 and pl > 128 * -(-L // 128), (lv['Dk'], L, pl, band['nb'])
    img = f(S)
    for be, lim in (('cpu', -80), ('jax', -90)):
        ref = fastsar.ImageFormer(ant, fmin, df, K, n, n, sp, sp, backend=be, pmax=0.7)(S)
        e = 10 * np.log10(np.sum(np.abs(img - ref) ** 2) / np.sum(np.abs(ref) ** 2))
        print(f'  empty first columns (pad {band["pl_pad"]}, window {band["win"]}): tpu (interpret) vs {be} {e:.1f} dB')
        assert e < lim, (be, e)
