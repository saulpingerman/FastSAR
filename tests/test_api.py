"""form_image on a simulated spotlight scene: every available backend against the plain JAX program, and polar
format against factorized backprojection (amplitude, since polar format's residual is larger)."""
import os
import re
import time
from types import SimpleNamespace

import numpy as np
import pytest

import fastsar
from fastsar import sim

# the backends fastsar.available_backends() can return; those this machine lacks are skipped (or fail with --require)
BACKENDS = [pytest.param('tpu', marks=pytest.mark.tpu), pytest.param('cuda', marks=pytest.mark.cuda), 'cpu']
GRID = dict(nx=128, ny=128, spx=0.5, spy=0.5, e1=(0.0, 1.0, 0.0), e2=(1.0, 0.0, 0.0))   # the simulator's track runs along y, looking along +x


def rel_db(a, b):
    return 10 * np.log10(np.sum(np.abs(a - b) ** 2) / np.sum(np.abs(b) ** 2))


@pytest.fixture(scope='module')
def scene():
    rng = np.random.default_rng(1)
    col = sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    pos = np.stack([rng.uniform(-25, 25, 40), rng.uniform(-25, 25, 40), np.zeros(40)], 1)
    amp = rng.standard_normal(40) + 1j * rng.standard_normal(40)
    S = sim.simulate_brute(col, pos, amp).astype(np.complex64)
    print('backends here:', fastsar.available_backends())
    return SimpleNamespace(col=col, S=S)


@pytest.fixture(scope='module')
def ref(scene):
    c = scene.col
    return fastsar.form_image(scene.S, c.ant, c.fmin, c.df, **GRID, backend='jax', T=16, levels=2)


@pytest.mark.parametrize('b', BACKENDS)
def test_backend_vs_jax(scene, ref, b):
    c = scene.col
    img = fastsar.form_image(scene.S, c.ant, c.fmin, c.df, **GRID, backend=b, T=16, levels=2)
    e = rel_db(img, ref)
    print(f'{b:5s} vs jax: {e:.1f} dB')
    assert e < -60, (b, e)


@pytest.mark.cuda
def test_cuda_float16(scene):
    c, S = scene.col, scene.S
    ref32 = fastsar.form_image(S, c.ant, c.fmin, c.df, **GRID, backend='jax', T=32, levels=2)
    img = fastsar.form_image(S, c.ant, c.fmin, c.df, **GRID, backend='cuda', precision='float16', T=32, levels=2)
    e = rel_db(img, ref32)
    print(f'cuda float16 vs jax: {e:.1f} dB')
    assert e < -45, e


def test_pfa(scene, ref):
    c = scene.col
    pf = fastsar.form_image(scene.S, c.ant, c.fmin, c.df, **GRID, algorithm='pfa')
    cc = np.corrcoef(np.abs(pf).ravel(), np.abs(ref).ravel())[0, 1]
    print(f'pfa amplitude correlation with ffbp: {cc:.3f}')
    assert cc > 0.9, cc


def test_former_reuse(scene):
    """A reused former gives the same image as form_image, and the second call skips setup."""
    c, S = scene.col, scene.S
    b0 = fastsar.available_backends()[0]
    former = fastsar.ImageFormer(c.ant, c.fmin, c.df, S.shape[1], **GRID, backend=b0, T=16, levels=2)
    former(S)
    t = time.perf_counter()
    img2 = former(S)
    t2 = time.perf_counter() - t
    ref_b = fastsar.form_image(S, c.ant, c.fmin, c.df, **GRID, backend=b0, T=16, levels=2)
    print(f'ImageFormer ({b0}) vs form_image: {rel_db(img2, ref_b):.1f} dB; second call {t2:.3f} s')
    assert rel_db(img2, ref_b) < -100


def test_stage(scene):
    """former(former.stage(S)) equals former(S): on the JAX backend the staged history is the scaled device planes,
    on the cpu backend stage returns S itself."""
    c, S = scene.col, scene.S
    for b in ('jax', 'cpu'):
        former = fastsar.ImageFormer(c.ant, c.fmin, c.df, S.shape[1], **GRID, backend=b, T=16, levels=2)
        staged = former.stage(S)
        assert (staged is S) == (b == 'cpu')
        img, img_staged = former(S), former(staged)
        assert np.array_equal(img, img_staged), b
        print(f'ImageFormer.stage ({b}): identical images')


@pytest.fixture(scope='module')
def ref4(scene):
    c = scene.col
    return fastsar.form_image(scene.S, c.ant, c.fmin, c.df, **GRID, backend='jax', T=16, levels=4)


@pytest.mark.parametrize('b', BACKENDS)
def test_four_levels(scene, ref4, b):
    """Four levels (a grid that three cannot split falls back to more): every backend against the JAX program."""
    c = scene.col
    e = rel_db(fastsar.form_image(scene.S, c.ant, c.fmin, c.df, **GRID, backend=b, T=16, levels=4), ref4)
    print(f'{b:5s} four levels vs jax: {e:.1f} dB')
    assert e < -60, (b, e)


def test_four_levels_chosen(scene):
    c = scene.col
    assert fastsar.ImageFormer(c.ant, c.fmin, c.df, scene.S.shape[1], 128, 128 * 600, 0.5, 0.5, GRID['e1'], GRID['e2'],
                               backend='cpu', T=16).levels == 4


def test_pfa_support(scene):
    """Polar format on the inscribed rectangle: a narrower raster than the union of the pulses' bands, and an
    image that still matches backprojection to the reference's level."""
    from fastsar import quick
    c = scene.col
    geo = lambda support: quick._geometry(c.ant, c.fmin, c.df, c.K, GRID['nx'], GRID['ny'], GRID['spx'], GRID['spy'],
                                          np.array(GRID['e1']), np.array(GRID['e2']), True, support=support)
    gu, gi = geo('union'), geo('inscribed')
    assert gi['nkr'] <= gu['nkr'] and gi['nka'] <= gu['nka'] and (gi['nkr'] < gu['nkr'] or gi['nka'] < gu['nka'])
    img = fastsar.form_image(scene.S, c.ant, c.fmin, c.df, **GRID, algorithm='pfa', pfa_support='inscribed')
    ref = fastsar.form_image(scene.S, c.ant, c.fmin, c.df, **GRID, algorithm='pfa')
    assert img.shape == ref.shape and np.isfinite(img).all()
    e = rel_db(img, ref)
    print(f'pfa inscribed against union: raster {gi["nkr"]} x {gi["nka"]} vs {gu["nkr"]} x {gu["nka"]}, difference {e:.1f} dB')
    assert e < -15
    with pytest.raises(ValueError, match='support'):
        fastsar.form_image(scene.S, c.ant, c.fmin, c.df, **GRID, algorithm='pfa', pfa_support='circumscribed')


@pytest.fixture(scope='module')
def wide_band():
    """An image narrow in range from a wide-band collection (24,000 samples for an image of 40 m): points in the
    image, and clutter over 3 km of range around it."""
    rng = np.random.default_rng(3)
    res, r0, K, P = 0.5, 30e3, 24000, 384
    df = sim.C / (2 * res) / K
    y = (np.arange(P) - (P - 1) / 2) * (r0 * sim.C / 9.6e9 / (2 * res) / P)
    psi = np.radians(40.0)
    ant = np.stack([np.full(P, -r0 * np.cos(psi)), y, np.full(P, r0 * np.sin(psi))], 1)
    col = sim.Collect(fmin=9.6e9 - (K // 2) * df, df=df, K=K, ant=ant, res=res)
    pts = np.array([[0.0, 0.0, 0], [11.3, -7.1, 0], [-14.2, 12.4, 0], [15.1, 16.2, 0], [-9.3, -15.7, 0]])
    cl = np.stack([(rng.random(4000) - 0.5) * 3000, (rng.random(4000) - 0.5) * 60, np.zeros(4000)], 1)
    amp = np.concatenate([np.full(5, 30.0), (rng.standard_normal(4000) + 1j * rng.standard_normal(4000)) / np.sqrt(2)])
    S = sim.simulate(col, np.concatenate([pts, cl]), amp).astype(np.complex64)
    return SimpleNamespace(col=col, S=S, grid=dict(nx=96, ny=96, spx=0.4, spy=0.4, e1=(0.0, 1.0, 0.0), e2=(1.0, 0.0, 0.0)))


@pytest.mark.needs('finufft')
def test_simulate_tolerance(monkeypatch):
    """sim.simulate asks of the NUFFT the tolerance given (1e-12 by default), raised to the samples times machine
    epsilon where that is larger: a transform of 24,000 samples cannot give 1e-12 (finufft 2.5 returned 2e-12,
    finufft 2.6 refuses the request), and its history is the direct sum's to the sum's own rounding (2.6e-11 with
    finufft 2.5.1 and 2.6.0, before and after); a narrow band keeps its 1e-12."""
    import finufft
    rng = np.random.default_rng(3)
    asked = []
    real = finufft.nufft1d1
    monkeypatch.setattr(finufft, 'nufft1d1', lambda *a, **k: asked.append(k['eps']) or real(*a, **k))
    for K, df, span, limit in ((24000, sim.C / 24000, 3000.0, 1e-10), (354, sim.C / 212.0, 50.0, 2e-11)):
        y = (np.arange(6) - 2.5) * 40.0
        ant = np.stack([np.full(6, -30e3 * np.cos(0.7)), y, np.full(6, 30e3 * np.sin(0.7))], 1)
        col = sim.Collect(fmin=9.6e9 - (K // 2) * df, df=df, K=K, ant=ant, res=0.5)
        pos = np.stack([(rng.random(60) - 0.5) * span, (rng.random(60) - 0.5) * 60, np.zeros(60)], 1)
        amp = rng.standard_normal(60) + 1j * rng.standard_normal(60)
        del asked[:]
        S, ref = sim.simulate(col, pos, amp), sim.simulate_brute(col, pos, amp)
        e = float(np.linalg.norm(S - ref) / np.linalg.norm(ref))
        print(f'{K} samples: tolerance asked {asked[0]:.2e}; against the direct sum {e:.1e}')
        assert asked == [max(1e-12, K * np.finfo(np.float64).eps)] * 6 and e < limit
    assert asked[0] == 1e-12                                          # the narrow band's, as given
    del asked[:]
    sim.simulate(col, pos, amp, eps=1e-6)
    assert asked == [1e-6] * 6


@pytest.mark.needs('finufft')
@pytest.mark.parametrize('window', [True, False])
def test_range_gate(wide_band, window):
    """The phase history gated in range to the image's swath: fewer samples, a first level that decimates less,
    and the image of the whole history to the former's accuracy."""
    c = wide_band.col
    args = (c.ant, c.fmin, c.df, c.K)
    full = fastsar.ImageFormer(*args, **wide_band.grid, backend='cpu', window=window, range_gate=False)
    gated = fastsar.ImageFormer(*args, **wide_band.grid, backend='cpu', window=window, range_gate=True)
    assert full.range_gate is None and fastsar.ImageFormer(*args, **wide_band.grid, backend='cpu').range_gate is None
    g = gated.range_gate
    assert g['K'] == c.K and g['kept'] < c.K // 20 and 'range gate' in g['note']
    assert gated._plan['levels'][0]['Dk'] < 4 < full._plan['levels'][0]['Dk']
    a, b = full(wide_band.S), gated(wide_band.S)
    db = rel_db(b, a)
    print(f'window {window}: gated to {g["kept"]} of {c.K} samples; against the whole history {db:.1f} dB')
    assert db < -55                                                  # measured -68 dB
    assert np.array_equal(fastsar.form_image(wide_band.S, *args[:3], **wide_band.grid, backend='cpu', window=window, range_gate=True), b)
    with pytest.raises(ValueError, match='range_gate'):
        fastsar.ImageFormer(*args, **wide_band.grid, backend='cpu', range_gate='yes')
    bad = wide_band.S.copy()
    bad[7, 100] = np.nan
    with pytest.raises(ValueError, match='non-finite'):
        gated(bad)
    with pytest.raises(ValueError, match='phase history must be'):
        gated(wide_band.S[:, :-1])
    # an image that fills the swath is not gated
    small = sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    assert fastsar.ImageFormer(small.ant, small.fmin, small.df, small.K, **GRID, backend='cpu', range_gate=True).range_gate is None


@pytest.mark.cuda
@pytest.mark.needs('finufft')
def test_cuda_first_level_window(wide_band, monkeypatch):
    """A range decimation whose filter window no variant of the cuda first-level kernel can hold in shared memory
    (an image narrow in range from a wide-band collection: refused through 0.2.0): the history is gated in range
    first, and the image is the cpu backend's of the whole history."""
    from fastsar import ffbp_cuda
    c = wide_band.col
    args = (c.ant, c.fmin, c.df, c.K)
    monkeypatch.setenv('FASTSAR_CUDA_SMEM_KB', '99')                 # the shared memory of an Ada-generation card
    with pytest.raises(ValueError, match='first-level window'):
        fastsar.ImageFormer(*args, **wide_band.grid, backend='cuda', range_gate=False)(wide_band.S)
    former = fastsar.ImageFormer(*args, **wide_band.grid, backend='cuda')
    assert not ffbp_cuda.first_level_fits(fastsar.ImageFormer(*args, **wide_band.grid, backend='cpu')._plan)
    assert former.range_gate is not None and 'shared memory' in former.range_gate['note']
    img = former(wide_band.S)
    ref = fastsar.ImageFormer(*args, **wide_band.grid, backend='cpu', range_gate=False)(wide_band.S)
    db = rel_db(img, ref)
    print(f'cuda, gated to {former.range_gate["kept"]} of {c.K} samples, against the cpu image of the whole history: {db:.1f} dB')
    assert db < -55                                                  # measured -68 dB
    import cupy as cp
    assert np.allclose(former(cp.asarray(wide_band.S)), img, rtol=1e-4, atol=1e-4 * np.abs(img).max())       # a device history
    bad = wide_band.S.copy()
    bad[7, 100] = np.inf
    with pytest.raises(ValueError, match='non-finite'):
        former(bad)
    # where the window fits, nothing is gated
    monkeypatch.delenv('FASTSAR_CUDA_SMEM_KB')
    small = sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    assert fastsar.ImageFormer(small.ant, small.fmin, small.df, small.K, **GRID, backend='cuda').range_gate is None


@pytest.mark.cuda
def test_cuda_range_gate_transfer(monkeypatch):
    """The device range gate with small blocks and a stream that is behind (work queued ahead of every block):
    every gated history is the cpu's and the same bits each time, on the default stream and on a caller's. The gate
    first staged its blocks in two page-locked buffers that it rewrote while the asynchronous copy of the block
    before last was still queued, and then formed an image from the wrong pulses; and a transfer that delivers
    other samples is refused, not imaged."""
    import cupy as cp
    from fastsar import ffbp_cuda
    rng = np.random.default_rng(8)
    res, r0, K, P = 0.5, 30e3, 6000, 768
    df = sim.C / (2 * res) / K
    y = (np.arange(P) - (P - 1) / 2) * (r0 * sim.C / 9.6e9 / (2 * res) / P)
    ant = np.stack([np.full(P, -r0 * np.cos(np.radians(40.0))), y, np.full(P, r0 * np.sin(np.radians(40.0)))], 1)
    grid = dict(nx=96, ny=96, spx=0.4, spy=0.4, e1=(0.0, 1.0, 0.0), e2=(1.0, 0.0, 0.0))
    args = (ant, 9.6e9 - (K // 2) * df, df, K)
    S = (rng.standard_normal((P, K), np.float32) + 1j * rng.standard_normal((P, K), np.float32)).astype(np.complex64)
    ref = fastsar.ImageFormer(*args, **grid, backend='cpu', range_gate=True)._gate(S)
    former = fastsar.ImageFormer(*args, **grid, backend='cuda', range_gate=True)
    monkeypatch.setattr(ffbp_cuda, 'BLOCK_BYTES', 4 << 20)           # 34 pulses a block: 23 blocks
    heavy = cp.random.standard_normal((3000, 3000), dtype=cp.float32)
    copy_rows = ffbp_cuda._copy_rows

    def behind(dst, src, nth):                                       # the device still busy when the host moves on
        heavy @ heavy
        return copy_rows(dst, src, nth)
    monkeypatch.setattr(ffbp_cuda, '_copy_rows', behind)
    first, worst = None, -np.inf
    for k in range(24):
        if k % 2:
            with cp.cuda.Stream(non_blocking=True) as stream:        # a caller that works on a stream of its own
                out = former._gate(S)
                stream.synchronize()
        else:
            out = former._gate(S)
        out = cp.asnumpy(out)
        first = out if first is None else first
        worst = max(worst, rel_db(out, ref))
        assert np.array_equal(out, first), k
    print(f'cuda range gate, 24 times in 23 blocks behind a busy stream: at worst {worst:.1f} dB from the cpu gate')
    assert worst < -90
    img, cpu = former(S), fastsar.ImageFormer(*args, **grid, backend='cpu', range_gate=True)(S)
    assert rel_db(img, cpu) < -55
    # the check across the transfer: a block that arrives as other samples
    def torn(dst, src):
        dst.data.copy_from_host(src.ctypes.data, src.nbytes)
        dst[-1] = dst[0]                                              # a pulse of another place in the block
    monkeypatch.setattr(ffbp_cuda, '_to_device_now', torn)
    with pytest.raises(RuntimeError, match='did not reach the GPU'):
        former(S)


@pytest.mark.cuda
def test_cuda_range_gate_within_the_device_budget(monkeypatch):
    """The device range gate sized to what the device has free (FASTSAR_CUDA_BLOCK_MB stands in for a GPU that other
    work has filled). With room for the result and a few pulses it runs in blocks of that many and gives the gate
    of a free device. With less than the result and one pulse's block take, or when an allocation fails all the
    same, nothing is raised: the history is gated on the host on all cores, the former takes it from there, the
    image is the one of a free device, and the gate's note says where it ran."""
    import cupy as cp
    from fastsar import ffbp_cuda
    rng = np.random.default_rng(8)
    res, r0, K, P = 0.5, 30e3, 6000, 768
    df = sim.C / (2 * res) / K
    y = (np.arange(P) - (P - 1) / 2) * (r0 * sim.C / 9.6e9 / (2 * res) / P)
    ant = np.stack([np.full(P, -r0 * np.cos(np.radians(40.0))), y, np.full(P, r0 * np.sin(np.radians(40.0)))], 1)
    grid = dict(nx=96, ny=96, spx=0.4, spy=0.4, e1=(0.0, 1.0, 0.0), e2=(1.0, 0.0, 0.0))
    args = (ant, 9.6e9 - (K // 2) * df, df, K)
    S = (rng.standard_normal((P, K), np.float32) + 1j * rng.standard_normal((P, K), np.float32)).astype(np.complex64)
    make = lambda: fastsar.ImageFormer(*args, **grid, backend='cuda', range_gate=True)
    monkeypatch.delenv('FASTSAR_CUDA_BLOCK_MB', raising=False)
    free = make()
    ref, img = cp.asnumpy(free._gate(S)), free(S)
    g = free.range_gate
    assert 'on the host' not in g['note']
    result, row = 8 * P * g['kept'], ffbp_cuda.range_gate_bytes(g, K)
    # room for the result and five pulses: blocks of five
    blocks, inner = [], ffbp_cuda._range_gate
    monkeypatch.setattr(ffbp_cuda, '_range_gate', lambda S, g, win, nb: (blocks.append(nb), inner(S, g, win, nb))[1])
    monkeypatch.setenv('FASTSAR_CUDA_BLOCK_MB', repr((result + 5.5 * row) / 2 ** 20))
    former = make()
    out = former._gate(S)
    assert blocks == [5] and isinstance(out, cp.ndarray) and 'on the host' not in former.range_gate['note']
    assert rel_db(cp.asnumpy(out), ref) < -90
    del out
    # less than the result and one pulse take: on the host, and the image all the same
    monkeypatch.setenv('FASTSAR_CUDA_BLOCK_MB', '1')
    former = make()
    out = former._gate(S)
    assert blocks == [5] and isinstance(out, np.ndarray) and out.dtype == np.complex64
    assert rel_db(out, ref) < -90 and former.range_gate['note'].count('gated on the host') == 1
    small = former(S)
    assert former.range_gate['note'].count('gated on the host') == 1 and rel_db(small, img) < -55
    assert isinstance(former._gate(cp.asarray(S)), np.ndarray)       # a device history comes to the host for it
    # room by the budget, and an allocation that fails all the same (the device filled in between)
    monkeypatch.delenv('FASTSAR_CUDA_BLOCK_MB')

    def full(S, g, win, nb):
        cp.empty((1 << 20,), cp.complex64)
        raise cp.cuda.memory.OutOfMemoryError(1 << 30, 0)
    monkeypatch.setattr(ffbp_cuda, '_range_gate', full)
    former = make()
    out = former._gate(S)
    assert isinstance(out, np.ndarray) and rel_db(out, ref) < -90 and 'gated on the host' in former.range_gate['note']
    bad = S.copy()
    bad[5, 17] = np.nan
    with pytest.raises(ValueError, match='non-finite'):               # the host gate checks the samples as well
        former._gate(bad)
    # a gated history on the device whose planes the former would stream from the host (a 24 GB device and a
    # 150,000-pulse wide-band collection): the former takes it from the host instead of copying it into planes beside
    # it, the image is the device's to the bit, and the note says so
    monkeypatch.undo()
    from fastsar import memory as fmem
    streams = fmem.cuda_streams
    monkeypatch.setattr(fmem, 'cuda_streams', lambda planes, free: True)
    former = make()
    moved = former(S)
    assert former.range_gate['note'].count('left the GPU for the former') == 1 and np.array_equal(moved, img)
    monkeypatch.setattr(fmem, 'cuda_streams', streams)


@pytest.mark.cuda
@pytest.mark.needs('finufft')
def test_form_cphd_notes_a_range_gate_on_the_host(wide_band, monkeypatch, tmp_path):
    """form_cphd on a GPU without room for the range gate: the product is the one of a free device and its notes
    say that the gate ran on the host."""
    path = str(tmp_path / 'wide.cphd')
    sim.write_cphd(path, wide_band.col, wide_band.S, 40.79, -77.86, 351.0, scene=40.0)
    kw = dict(backend='cuda', range_gate=True, extent=(38.0, 38.0), spacing=0.4)
    monkeypatch.delenv('FASTSAR_CUDA_BLOCK_MB', raising=False)
    ref = fastsar.form_cphd(path, **kw)
    assert sum('range gate' in n for n in ref['notes']) == 1 and not any('on the host' in n for n in ref['notes'])
    monkeypatch.setenv('FASTSAR_CUDA_BLOCK_MB', '1')
    out = fastsar.form_cphd(path, **kw)
    assert sum('range gate' in n and 'gated on the host' in n for n in out['notes']) == 1
    assert out['image'].shape == ref['image'].shape and rel_db(out['image'], ref['image']) < -55


@pytest.mark.cuda
def test_device_copy_is_complete_when_it_returns(scene):
    """_xp.device on the image a cuda former returns (page-locked host memory) while the device is busy: the copy is
    complete when the call returns, so the host image written right afterwards does not reach it, on the default
    stream and on a caller's (cupy.asarray reads a page-locked source after it returns: through 0.2.0 the device
    copy then took what the host wrote)."""
    import contextlib
    import cupy as cp
    from fastsar import _xp
    from fastsar.resample_cuda import host_empty
    c = scene.col
    heavy = cp.random.standard_normal((4000, 4000), dtype=cp.float32)
    rng = np.random.default_rng(2)
    big = (rng.standard_normal((1024, 1024), np.float32) + 1j * rng.standard_normal((1024, 1024), np.float32)).astype(np.complex64)
    for own in (False, True):
        for k in range(4):
            if k % 2:
                img = fastsar.form_image(scene.S, c.ant, c.fmin, c.df, **GRID, backend='cuda')
            else:
                img = host_empty(big.shape, big.dtype)
                img[:] = big
            want = img.copy()
            with cp.cuda.Stream(non_blocking=True) if own else contextlib.nullcontext():
                for _ in range(3):
                    heavy @ heavy                                    # work queued ahead of the copy
                dev = _xp.device(img, 'cuda')
                img[:] = 0
                assert np.array_equal(cp.asnumpy(dev), want), (own, k)
    assert _xp.device(dev, 'cuda') is dev
    assert np.array_equal(cp.asnumpy(_xp.device(want[::2, 1::3], 'cuda')), want[::2, 1::3])      # any layout


@pytest.mark.cuda
def test_auto_takes_the_cpu_where_the_cuda_final_stage_cannot(monkeypatch, tmp_path):
    """A plan whose final-stage tables the GPU's shared memory cannot hold (a short cut of a wide-band collection:
    more than about 200 frequency samples per final tile; here a card of 8 KB stands in): backend='cuda' refuses it
    with the documented error, backend='auto' forms the cpu backend's image and says so (former.fallback, and a note
    of form_cphd)."""
    from fastsar import ffbp_cuda
    c = sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    rng = np.random.default_rng(5)
    pts = np.c_[rng.uniform(-20, 20, (6, 2)), np.zeros(6)]
    S = sim.simulate_brute(c, pts, np.ones(6)).astype(np.complex64)
    args = (c.ant, c.fmin, c.df, c.K)
    monkeypatch.setenv('FASTSAR_CUDA_SMEM_KB', '8')
    assert not ffbp_cuda.final_fits(fastsar.ImageFormer(*args, **GRID, backend='cpu')._plan)
    with pytest.raises(ValueError, match="final stage's tables .* use backend='cpu' or 'jax'"):
        fastsar.ImageFormer(*args, **GRID, backend='cuda')
    for precision in ('float32', 'float16'):
        auto = fastsar.ImageFormer(*args, **GRID, backend='auto', precision=precision)
        assert auto.backend == 'cpu' and auto.precision == 'float32'
        assert "backend 'auto'" in auto.fallback and ('at float32' in auto.fallback) == (precision == 'float16')
        assert np.array_equal(auto(S), fastsar.ImageFormer(*args, **GRID, backend='cpu')(S))
    path = str(tmp_path / 'small.cphd')
    sim.write_cphd(path, c, S, 40.79, -77.86, 351.0, scene=40.0)
    out = fastsar.form_cphd(path, backend='auto')
    assert any("backend 'auto': the cuda final stage" in n for n in out['notes'])
    monkeypatch.delenv('FASTSAR_CUDA_SMEM_KB')
    assert fastsar.ImageFormer(*args, **GRID, backend='auto').fallback is None


@pytest.mark.cuda
def test_auto_takes_the_cpu_in_every_product(monkeypatch, tmp_path):
    """The same where 'auto' chose cuda before a former was built: mosaics (form_cphd and process_cphd of a moving beam,
    patches.form_mosaic) and process_stack raised cuda's error. Each now has the cpu's image and says so in a note; the plans that
    fit are formed on the GPU, patch by patch."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'examples'))
    import _simulate
    from fastsar import ffbp_cuda, patches
    strip, spot = _simulate.stripmap(str(tmp_path / 'strip.cphd')), str(tmp_path / 'spot.cphd')
    c = sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    sim.write_cphd(spot, c, sim.simulate_brute(c, np.array([[3.0, -8.0, 0.0]]), np.ones(1)).astype(np.complex64), 40.79, -77.86, 351.0, scene=40.0)
    grid = fastsar.stack.ground_grid((40.79, -77.86, 351.0), extent=(40.0, 40.0), spacing=0.5)
    calls = {
        'form_cphd': lambda b, **k: fastsar.form_cphd(strip, backend=b, **k),
        'form_cphd, whole band': lambda b, **k: fastsar.form_cphd(strip, backend=b, azimuth_window='uniform', **k),
        'process_cphd': lambda b, **k: fastsar.process_cphd(strip, backend=b, **k),
        'form_cphd autofocus': lambda b, **k: fastsar.form_cphd(spot, backend=b, autofocus=True, **k),
        'process_stack': lambda b, **k: fastsar.process_stack([spot, spot], grid=grid, backend=b, register=False, **k)}
    whole = {n: f('cuda') for n, f in calls.items()}
    assert not any("backend 'auto'" in t for out in whole.values() for t in out['notes'])
    monkeypatch.setenv('FASTSAR_CUDA_SMEM_KB', '2')
    for name, f in calls.items():
        with pytest.raises(ValueError, match="shared memory"):
            f('cuda')
        for kw in ({}, dict(precision='float16')):
            got = f('auto', **kw)
            notes = got['notes'] + [t for i in got.get('inputs', []) for t in i['notes']]
            said = [t for t in notes if "backend 'auto'" in t]
            assert said and all('cpu backend' in t and ('at float32' in t) == bool(kw) for t in said), (name, notes)
            np.testing.assert_allclose(got['image'], f('cpu')['image'], atol=2e-3 * np.abs(got['image']).max(), err_msg=name)
    monkeypatch.delenv('FASTSAR_CUDA_SMEM_KB')
    fits, asked = ffbp_cuda.final_fits, []
    monkeypatch.setattr(ffbp_cuda, 'final_fits', lambda plan: asked.append(1) or (len(asked) % 3 != 0 and fits(plan)))
    ref, got = (fastsar.form_cphd(strip, backend=b, patch=64) for b in ('cuda', 'auto'))
    note, = [t for t in got['notes'] if "backend 'auto'" in t]
    moved = [tuple(int(v) for v in q) for q in re.findall(r'\((\d+), (\d+)\)', note)]
    apart = np.zeros(ref['image'].shape, bool)
    for i, j in moved:
        assert i % 64 == 0 == j % 64
        apart[i:i + 64, j:j + 64] = True
    assert f'{len(moved)} of its' in note and len(asked) > 5 and len(moved) >= 2                      # the note names the patches that moved,
    assert np.array_equal(got['image'][~apart], ref['image'][~apart])                              # the others are the GPU's, bit for bit,
    d = np.abs(got['image'] - ref['image']).max() / np.abs(ref['image']).max()                      # and the seams are the backends' difference
    assert 0 < d < 1e-3 and rel_db(got['image'], ref['image']) < -50, 20 * np.log10(d)


@pytest.mark.cuda
@pytest.mark.needs('finufft')
def test_auto_takes_the_cpu_where_the_cuda_first_level_cannot(wide_band, monkeypatch):
    """A first level whose filter window the GPU cannot hold and no range gate cuts (range_gate=False, an aperture weight, the
    patches of a mosaic): 'auto' takes the cpu, 'cuda' raises."""
    c = wide_band.col
    args = (c.ant, c.fmin, c.df, c.K)
    monkeypatch.setenv('FASTSAR_CUDA_SMEM_KB', '99')
    for kw in (dict(range_gate=False), dict(aperture_weight=lambda x, p: np.ones((len(p), len(x))))):
        with pytest.raises(ValueError, match='first-level window'):
            fastsar.ImageFormer(*args, **wide_band.grid, backend='cuda', **kw)(wide_band.S)
        f = fastsar.ImageFormer(*args, **wide_band.grid, backend='auto', **kw)
        assert f.backend == 'cpu' and 'first level' in f.fallback and 'shared memory' in f.fallback
        assert np.array_equal(f(wide_band.S), fastsar.ImageFormer(*args, **wide_band.grid, backend='cpu', **kw)(wide_band.S))


def _f16_case(backend, **grid):
    c = sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    S = sim.simulate_brute(c, np.array([[3.0, -2.0, 0.0], [-7.0, 4.0, 0.0]]), np.array([1.0, 0.5j])).astype(np.complex64)
    args = (c.ant, c.fmin, c.df, c.K)
    return S, args, fastsar.ImageFormer(*args, **dict(GRID, **grid), backend=backend, precision='float16')


@pytest.mark.parametrize('backend', ['jax', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_float16_overflow_is_formed_again_at_float32(backend, monkeypatch):
    """A float16 image that overflows (non-finite pixels: on cuda the former's own test on the device and its
    ValueError, raised after it scales the history to its whole peak; on jax and tpu the test of the program's parts
    on the device, _jax_image) is formed again at float32 on the same backend, with the same tiles, and
    former.fallback says so; float32 formers and float16 ones that do not overflow are untouched. The overflows are
    forced here, through the device tests themselves: a history near the top of the float32 range (the image times
    the history's scale overflows: the float32 image does too, and the call returns it), the float16 planes of the
    jax program made to overflow the half range, and the cuda former's ValueError. A 2024 Capella spotlight met the
    overflow on a grid of 8192."""
    S, args, f16 = _f16_case(backend)
    plain = f16(S)
    assert np.isfinite(plain).all() and f16.fallback is None

    def f32(S_):
        return fastsar.ImageFormer(*args, **GRID, backend=backend, precision='float32', T=f16.T, levels=f16.levels)(S_)
    big = S * np.float32(1e36)                       # the image times this scale overflows float32 (its peak is ~3e4)
    img = f16(big)
    assert 'formed again at float32' in f16.fallback and not np.isfinite(img).all()
    assert np.array_equal(img, f32(big), equal_nan=True)
    ref = f32(S)
    assert rel_db(plain, ref) < -40                                  # (the float16 image it stands in for)
    if backend == 'jax':
        from fastsar import ffbp2
        real = ffbp2.prepare

        def planes(policy, S_, layout=None):         # the float16 planes past the half range: inf on the device
            hre, him, scale = real(policy, S_, layout)
            return (hre * 1e5, him * 1e5, scale) if policy == 'f16' else (hre, him, scale)
        monkeypatch.setattr(ffbp2, 'prepare', planes)
    else:
        real = fastsar.ImageFormer._form_image

        def planes(self, S_):
            if self.precision != 'float16':
                return real(self, S_)
            raise ValueError("cuda: the float16 image overflowed the half range (non-finite pixels) with the history "
                             "scaled to its peak; use precision='float32'")
        monkeypatch.setattr(fastsar.ImageFormer, '_form_image', planes)
    f16.fallback = None
    img = f16(S)
    assert np.isfinite(img).all() and 'formed again at float32' in f16.fallback
    assert np.array_equal(img, ref)


def test_the_device_test_of_jax_images_is_the_host_test():
    """K32: _jax_image's test of the parts on the device gives the verdict of np.isfinite over the host image (0.5.0's
    test) and leaves the image as it was, bit for bit: parts with inf, -inf or NaN in either, finite parts whose
    product with the scale overflows float32 or just does not, float16 parts, and scales given as a Python float,
    a float32 and a float64."""
    import jax.numpy as jnp
    from fastsar import api
    rng = np.random.default_rng(3)
    top = float(np.finfo(np.float32).max)
    for dtype in (np.float32, np.float16):
        base = (rng.standard_normal((2, 64, 48)) * 100).astype(dtype)
        cases = [(base, 1.0), (base, np.float32(3.5e3)), (base, np.float64(7.25))]
        for v in (np.inf, -np.inf, np.nan):
            for part in (0, 1):
                x = base.copy()
                x[part, 17, 5] = v
                cases.append((x, 2.0))
        m = float(np.abs(base.astype(np.float64)).max())
        for f in (0.999999, 1.0, 1.000001, 2.0):                # about the overflow of the largest part times scale
            for scale in (top / m * f, np.float32(min(top / m * f, top)), np.float64(top / m * f)):
                cases.append((base, scale))
        for x, scale in cases:
            re, im = jnp.asarray(x[0]), jnp.asarray(x[1])
            want = ((np.asarray(re) + 1j * np.asarray(im)) * scale).astype(np.complex64)     # 0.5.0's image
            img, finite = api._jax_image(re, im, scale, True)
            # (bits of contiguous copies: on a TPU host the parts come back in a device layout that NumPy keeps,
            # so the image, like 0.5.0's, need not be C-contiguous, and a view by a narrower dtype needs that)
            assert np.array_equal(np.ascontiguousarray(img).view(np.uint32), np.ascontiguousarray(want).view(np.uint32)), \
                (dtype, scale)
            assert finite == bool(np.isfinite(want).all()), (dtype, scale, finite)
            assert api._jax_image(re, im, scale, False)[1] is None


@pytest.mark.parametrize('backend', ['jax', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_float16_call_tests_its_image_on_the_device(backend, monkeypatch):
    """K32: a float16 call makes no pass over the image on the host after its formation (0.5.0 ran np.isfinite over
    every float16 image, 0.1 to 0.15 s per 100 Mpixels: an H100's cuda call of the factorized former took about 20%
    longer), and, a small timing guard, the call's own time beyond the formation (on jax and tpu: beyond the
    formation and the parts' transfer, the device test included, on a GPU or TPU) is under a quarter (cuda) or half
    (jax: the device test's dispatch and its number's transfer, 1 to 3 ms on a shared GPU) of one host pass of
    np.isfinite over its image."""
    import jax
    from fastsar import api
    nx, ny = 1030, 1018                                       # a pixel count no array of the history has
    S, args, f16 = _f16_case(backend, nx=nx, ny=ny)
    seen = []
    real_isfinite = np.isfinite

    def isfinite(x, *a, **k):
        if np.size(x) == nx * ny:
            seen.append(np.shape(x))
        return real_isfinite(x, *a, **k)
    img = f16(S)
    with monkeypatch.context() as mp:
        mp.setattr(np, 'isfinite', isfinite)
        img = f16(S)
    assert np.isfinite(img).all() and f16.fallback is None and not seen, seen
    host = min(_timed(lambda: bool(np.isfinite(img).all())) for _ in range(5))
    if backend == 'cuda':
        real, inside = fastsar.ImageFormer._form_image, []

        def timed_form(self, S_):
            t = time.perf_counter()
            try:
                return real(self, S_)
            finally:
                inside.append(time.perf_counter() - t)
        monkeypatch.setattr(fastsar.ImageFormer, '_form_image', timed_form)
        extra = []
        for _ in range(5):
            total = _timed(lambda: f16(S))
            extra.append(total - inside[-1])
        own = min(extra)
    else:
        if jax.devices()[0].platform == 'cpu':
            return                                   # (JAX's CPU device: the device test is a host pass itself)
        # parts of 33.6 Mpixels made on the device: the device test against the host pass over their image
        re, im = jax.block_until_ready(jax.random.normal(jax.random.PRNGKey(0), (2, 8192, 4096), 'float32'))
        img = api._jax_image(re, im, 1.0, False)[0]
        host = min(_timed(lambda: bool(np.isfinite(img).all())) for _ in range(5))
        own = (min(_timed(lambda: api._jax_image(re, im, 1.0, True)) for _ in range(5))
               - min(_timed(lambda: api._jax_image(re, im, 1.0, False)) for _ in range(5)))
    print(f'  {backend}: the call beyond the formation {own * 1e3:.3f} ms, a host np.isfinite pass {host * 1e3:.3f} ms')
    assert own < (0.25 if backend == 'cuda' else 0.5) * host, (own, host)


def _timed(fn):
    t = time.perf_counter()
    fn()
    return time.perf_counter() - t


def test_auto_leaves_the_tpu_when_jax_is_put_on_its_cpu(monkeypatch):
    """On a TPU VM a caller who puts JAX on its CPU (jax.default_device) gets 'auto' off the TPU: the TPU programs run
    on JAX's default device, where Pallas kernels cannot run. Without such a setting the TPU is 'auto''s first
    choice. The machine still offers the TPU, and an explicit backend='tpu' is still taken. (JAX's device list stands
    in for a TPU VM's here, so this runs on any machine.)"""
    import jax
    from types import SimpleNamespace
    from fastsar import api
    real = jax.devices
    monkeypatch.setattr(jax, 'devices', lambda *a: [SimpleNamespace(platform='tpu')] if not a else real(*a))
    assert api.available_backends()[0] == 'tpu' and api._resolved('auto') == 'tpu'
    for dev in (real('cpu')[0], 'cpu'):
        with jax.default_device(dev):
            assert api.available_backends()[0] == 'tpu'                 # the machine has a TPU
            assert 'tpu' not in api._auto_backends() and api._resolved('auto') != 'tpu'
            assert api._resolved('tpu') == 'tpu'                        # asked for by name: taken
    assert api._resolved('auto') == 'tpu'


@pytest.mark.parametrize('backend', ['cpu', 'jax', pytest.param('cuda', marks=pytest.mark.cuda)])
@pytest.mark.parametrize('kind', ['ffbp', 'float16', 'gated', 'exact'])
def test_one_former_called_from_threads(kind, backend, request):
    """One former, two histories, called from two threads at once, many times: every image is the one a call alone gives,
    bit for bit. The calls take turns, since they share the former's work buffers; stage(), which prepares the next
    history, runs beside a call."""
    from concurrent.futures import ThreadPoolExecutor
    if backend == 'jax':
        request.getfixturevalue('jax_cpu')
    if kind == 'float16' and backend == 'cpu':
        pytest.skip('the cpu backend forms in float32')
    c = sim.make_collect(res=0.5, scene=100.0, r0=1e4, graze_deg=35.0)
    S = [sim.simulate_brute(c, np.array([[x, 2.0, 0.0]]), np.ones(1)).astype(np.complex64) for x in (-10.0, 10.0)]
    a = (c.ant, c.fmin, c.df, c.K, 256, 256, 0.4, 0.4, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    f = fastsar.ExactFormer(*a, backend=backend) if kind == 'exact' else fastsar.ImageFormer(
        *a, backend=backend, **dict(ffbp={}, float16=dict(precision='float16'), gated=dict(range_gate=True))[kind])
    alone = [np.array(f(s)) for s in S]
    assert not np.array_equal(*alone)
    call, stage = f, getattr(f, 'stage', None)
    if backend == 'jax':                     # JAX's default device holds for the thread that set it: the workers take this one's
        import jax
        dev = jax.config.jax_default_device

        def on_dev(g):
            def run(s):
                with jax.default_device(dev):
                    return g(s)
            return run
        call, stage = on_dev(f), on_dev(stage)
    with ThreadPoolExecutor(2) as ex:
        for _ in range(12 if backend != 'jax' else 4):
            for got, want in zip(ex.map(call, S), alone):
                assert np.array_equal(got, want)
        if kind != 'exact':                                          # staged on one thread while the other forms
            for k in range(6 if backend != 'jax' else 3):
                now, ahead = ex.submit(call, S[k % 2]), ex.submit(stage, S[(k + 1) % 2])
                assert np.array_equal(now.result(), alone[k % 2]) and np.array_equal(f(ahead.result()), alone[(k + 1) % 2])


def test_staging_does_not_wait_for_a_call(monkeypatch):
    """former.stage() returns while a call of the same former is under way on another thread, which a second call waits
    for: a mosaic stages its next patches while one forms."""
    import threading
    c = sim.make_collect(res=0.5, scene=30.0, r0=5e3)
    S = sim.simulate_brute(c, np.zeros((1, 3)), np.ones(1)).astype(np.complex64)
    f = fastsar.ImageFormer(c.ant, c.fmin, c.df, c.K, 64, 64, 0.5, 0.5, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), backend='cpu')
    inside, go, order = threading.Event(), threading.Event(), []
    real = f._form_image

    def slow(S):
        inside.set()
        assert go.wait(30)
        order.append('formed')
        return real(S)
    monkeypatch.setattr(f, '_form_image', slow)
    first = threading.Thread(target=f, args=(S,))
    first.start()
    assert inside.wait(30)
    f.stage(S)
    order.append('staged')
    second = threading.Thread(target=f, args=(S,))
    second.start()
    second.join(0.2)
    assert second.is_alive() and order == ['staged']
    go.set()
    first.join(30), second.join(30)
    assert order == ['staged', 'formed', 'formed']


def _messages(f, *a, **k):
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        out = f(*a, **k)
    return out, [str(x.message) for x in w if issubclass(x.category, fastsar.FastSARWarning)]


def test_a_grid_deeper_than_the_range_period_warns(tmp_path):
    """A factorized image on a grid that spans more than c / (2 df) of range repeats each scatterer one period away: a
    warning gives the span and the period. A grid within it says nothing, and form_cphd, which zeroes the pixels beyond
    the period, neither."""
    c = sim.make_collect(res=0.5, scene=60.0, r0=1e4, graze_deg=35.0)
    S = sim.simulate_brute(c, np.array([[20.0, 0.0, 0.0]]), np.ones(1)).astype(np.complex64)
    period = 299792458.0 / (2 * c.df)
    form = lambda ny, **kw: fastsar.form_image(S, c.ant, c.fmin, c.df, 64, ny, 0.5, 0.4, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), **kw)
    ny = int(2.2 * period / np.cos(np.radians(35.0)) / 0.4)
    img, said = _messages(form, ny, backend='cpu')
    assert len(said) == 1 and 'without ambiguity' in said[0] and f'the {period:.1f} m' in said[0] and 'smaller grid' in said[0]
    row, j = np.abs(img[32]), ny // 2 + 50
    ghost = j - int(round(period / np.cos(np.radians(35.0)) / 0.4))
    assert row[ghost - 3:ghost + 4].max() > 0.5 * row[j - 1:j + 2].max()               # the ghost it speaks of
    assert _messages(form, int(0.9 * period / 0.4), backend='cpu')[1] == []
    path = str(tmp_path / 'deep.cphd')
    sim.write_cphd(path, c, S, 40.0, -77.0, 100.0, 0.0)
    for kw in ({}, dict(autofocus=True)):
        out, said = _messages(fastsar.form_cphd, path, backend='cpu', extent=(30.0, 2.2 * period), spacing=0.5, **kw)
        assert not any('ambiguity' in m for m in said) and out['range_window']['held'] < 0.9


def test_polar_format_on_a_grid_deeper_than_the_range_period_warns():
    """Polar format on such a grid can show a scatterer one period from its place and nothing at its place: the warning
    says so, once, for one picture and for tiles, and a grid within the period says nothing."""
    c = sim.make_collect(res=0.5, scene=60.0, r0=1e4, graze_deg=35.0)
    S = sim.simulate_brute(c, np.array([[80.0, 0.0, 0.0]]), np.ones(1)).astype(np.complex64)
    period = 299792458.0 / (2 * c.df)
    form = lambda ny, **kw: fastsar.form_image(S, c.ant, c.fmin, c.df, 48, ny, 0.5, 0.4, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), algorithm='pfa',
                                               backend='cpu', **kw)
    img, said = _messages(form, 600)
    said = [m for m in said if 'ambiguity' in m]
    assert len(said) == 1 and said[0].startswith('polar format: the grid spans') and f'{period:.1f} m' in said[0]
    assert 'not at its place' in said[0] and 'smaller grid' in said[0]
    row, true = np.abs(img[24]), 300 + 200
    shown = int(np.argmax(row))
    assert abs(shown - (true - round(period / np.cos(np.radians(35.0)) / 0.4))) < 4 and row[true - 4:true + 5].max() < 0.1 * row[shown]
    assert len([m for m in _messages(form, 600, pfa_subimages=(1, 2))[1] if 'resolve without ambiguity' in m]) == 1
    assert not [m for m in _messages(form, int(0.9 * period / 0.4))[1] if 'resolve without ambiguity' in m]


def test_polar_format_on_an_uneven_train_warns(tmp_path):
    """Polar format says so where the pulse train makes its error larger than the documented one: more than a twentieth of the
    slots empty, or pulses unevenly spaced. The estimate is within 6 dB of the measured error. An even train, one with a few
    pulses missing, a train whose rate changes smoothly and empty pulses put into the slots say nothing."""
    c = sim.make_collect(res=0.5, scene=60.0, r0=1e4, graze_deg=35.0)
    P, k = c.Np, np.arange(c.Np)
    rng = np.random.default_rng(1)
    pos = np.c_[rng.uniform(-15, 15, (12, 2)), np.zeros(12)]
    smooth = [np.polynomial.Polynomial.fit(k, c.ant[:, i], 5) for i in range(3)]
    at = lambda n: np.stack([f(n) for f in smooth], 1)
    u = k / (P - 1)

    def form(ant, S, **kw):
        return fastsar.form_image(S, ant, c.fmin, c.df, 96, 96, 0.4, 0.4, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), backend='cpu', **kw)

    def error(ant):
        S = sim.simulate_brute(sim.Collect(fmin=c.fmin, df=c.df, K=c.K, ant=ant, res=0.5), pos, np.ones(12)).astype(np.complex64)
        img, said = _messages(form, ant, S, algorithm='pfa')
        ref = form(ant, S, algorithm='bp')
        return 10 * np.log10(np.sum(np.abs(img - ref) ** 2) / np.sum(np.abs(ref) ** 2)), said, S
    gap = np.r_[0:80, 134:P]
    for ant, word in ((c.ant[gap], '25% of the pulse slots are empty'), (c.ant[k % 7 != 0], '14% of the pulse slots are empty'),
                      (at(np.clip(k + 0.12 * rng.standard_normal(P), 0, P - 1)), 'not evenly spaced')):
        db, said, _ = error(ant)
        assert len(said) == 1 and word in said[0] and "algorithm='bp'" in said[0], said
        assert abs(float(said[0].split('error of about ')[1].split(' dB')[0]) - db) < 6 and db > -32, (db, said)
    for ant in (c.ant, np.delete(c.ant, rng.choice(np.arange(5, P - 5), 6, False), 0), at((P - 1) * (u + 0.05 * (u * u - u)))):
        db, said, _ = error(ant)
        assert said == [] and db < -40, (db, said)
    _, _, S = error(c.ant)
    S[80:134] = 0                                                       # the slots there, their pulses empty
    img, said = _messages(form, c.ant, S, algorithm='pfa')
    ref = form(c.ant, S, algorithm='bp')
    assert said == [] and np.linalg.norm(img - ref) / np.linalg.norm(ref) < 0.01


def test_the_uneven_train_estimate_stays_small():
    """The estimate behind the uneven-train warning holds a few arrays of the pulse train whatever the geometry: a grid that
    polar format refuses (the look angle not monotonic, a range axis toward the radar) and a gap of most of the train."""
    import tracemalloc
    from fastsar import quick
    c = sim.make_collect(res=0.5, scene=60.0, r0=1e4, graze_deg=35.0)
    X, Y = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    split = np.concatenate([c.ant[:20], c.ant[-20:]])
    for ant, e1, e2, says in ((c.ant, X, Y, False), (c.ant, Y, -X, False), (split, Y, X, True)):
        tracemalloc.start()
        found = quick._uneven(ant, c.fmin, c.df, c.K, 4096, 0.4, e1, e2)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < 1e8 and bool(found) == says, (peak, found)


def test_staging_keeps_to_one_program(jax_cpu, monkeypatch):
    """A call that replaces the former's program (for lack of device memory) while another thread stages a history: the staged
    history is padded for, and says it is for, the program it began with, so that the next call lays it out anew."""
    from fastsar import ffbp2
    c = sim.make_collect(res=0.5, scene=30.0, r0=5e3)
    S = sim.simulate_brute(c, np.zeros((1, 3)), np.ones(1)).astype(np.complex64)
    f = fastsar.ImageFormer(c.ant, c.fmin, c.df, c.K, 64, 64, 0.5, 0.5, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), backend='jax')
    want, first = f(S), f._fn
    real, padded = ffbp2.prepare, []

    class Other:                                 # another program of the same former
        def pad(self, *a):
            padded.append('other')
            return first_pad(*a)

        def __call__(self, *a):
            return first(*a)

        def __getattr__(self, name):
            return getattr(first, name)
    first_pad, other = first.pad, Other()
    monkeypatch.setattr(first, 'pad', lambda *a: padded.append('first') or first_pad(*a))

    def swapped(*a, **k):                        # the other thread's call, between the scaling and the padding
        f._fn = other
        return real(*a, **k)
    monkeypatch.setattr(ffbp2, 'prepare', swapped)
    staged = f.stage(S)
    monkeypatch.setattr(ffbp2, 'prepare', real)
    assert staged.fn is first and padded == ['first']
    assert np.linalg.norm(f(staged) - want) < 1e-5 * np.linalg.norm(want)


def _peak_in_a_worker(k):
    c = sim.make_collect(res=0.5, scene=30.0, r0=5e3)
    S = sim.simulate_brute(c, np.array([[float(k), 0.0, 0.0]]), np.ones(1)).astype(np.complex64)
    out = [fastsar.form_image(S, c.ant, c.fmin, c.df, 64, 64, 0.5, 0.5, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), algorithm=a, backend='cpu')
           for a in ('ffbp', 'bp', 'pfa')]
    return [float(np.abs(v).max()) for v in out]


def test_spawned_workers_form_after_the_parent_has():
    """platforms.md: workers started with 'spawn' or 'forkserver' form images after the parent process has formed one (a
    forked one hangs), and give its images."""
    import multiprocessing as mp
    want = [_peak_in_a_worker(k) for k in range(2)]
    for method in ('spawn', 'forkserver'):
        if method in mp.get_all_start_methods():
            with mp.get_context(method).Pool(1) as pool:
                got = pool.map_async(_peak_in_a_worker, range(2)).get(timeout=180)
            assert np.allclose(got, want, rtol=1e-6), method


def test_the_docs_say_what_threads_and_processes_may_share():
    """platforms.md states the start method and every former's sharing, and no page still calls a former unsafe."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs')
    with open(os.path.join(root, 'platforms.md')) as f:
        section = f.read().split('## Threads and processes\n')[1].split('\n## ')[0]
    assert '`io.read_cphd`' in section and 'before the process has called FastSAR' in section and 'before the first image' not in section
    assert all(v in section for v in ("get_context('spawn')", 'fork', '`ImageFormer`', '`ExactFormer`', '`tops.BurstFormer`', 'release'))
    with open(os.path.join(root, 'api.md')) as f:
        assert 'not safe to call from two threads' not in f.read()
