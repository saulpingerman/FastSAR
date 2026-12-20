"""Checks of the planning that runs before or around image formation, on the CPU (JAX on its CPU device):

  patches.choose_buckets       against an exhaustive search over bucket sets; empty, single and equal inputs, zero
                               counts, the compile-cost trade-off, and its time for thousands of distinct lengths
  memory (CUDA sizing)         full_speed('cuda') is the least free memory at which ffbp_cuda's sizing (streaming
                               threshold, group size, image) runs at full speed, for float32 and float16 storage
  memory (TPU sizing)          _jax_group from the device's limit, not its free memory; full_speed('tpu'); the need's
                               history part is the program's planes as laid out (dense and banded pulse filters)
  TPU memory limit             a history whose planes and one first-level child exceed the device's limit (patched)
                               raises MemoryError when the tpu former is built, before a program is compiled or an
                               array uploaded, through ImageFormer, form_image, form_cphd and process_cphd; the mosaic's
                               patch formers take the same check; at the limit nothing is refused; the jax backend
                               (which streams) is not refused
  ImageFormer.memory()        full_speed against the free memory reported for cuda and tpu (patched)
  TPU out-of-memory retry      a program that raises RESOURCE_EXHAUSTED (at once, or when its result is read) is
                               rebuilt for half its effective group, with a MemoryWarning; groups of 1 raise
                               MemoryError; other errors pass through
  program cache                formers built on several threads at once build one program per signature
  memory.cuda_plan             where process_cphd keeps a product's images, for device memory from ample to none
  environment variables        integer and float FASTSAR_* settings below their minimum or not numbers raise ValueError

Each check prints its value and limit; a test fails if any of its checks fails."""
import itertools
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

import fastsar
from fastsar import patches as pt
from fastsar import memory as fmem, api, ffbp2, sim


def check(bad, name, value, limit, fmt='{:.0f}'):
    ok = value <= limit
    print(f'  {name:66s} {fmt.format(value):>10s}  (limit {fmt.format(limit)})' + ('' if ok else '  FAIL'))
    if not ok:
        bad.append(name)


def done(bad):
    assert not bad, 'FAILED: ' + '; '.join(bad)


# ---------------------------------------------------------------------------------------------- choose_buckets

def cost(buckets, counts, cc, step):
    c = step * -(-np.asarray(counts, np.int64) // step)
    b = np.asarray(buckets)
    return cc * len(b) + float(np.sum(b[np.searchsorted(b, c)] / c - 1.0))


def brute(counts, cc, step):
    """The cheapest bucket set by enumeration: any subset of the distinct counts that holds the largest."""
    u = np.unique(step * -(-np.asarray(counts, np.int64) // step))
    best = None
    for r in range(len(u)):
        for sub in itertools.combinations(u[:-1], r):
            b = list(sub) + [u[-1]]
            c = cost(b, counts, cc, step)
            if best is None or c < best - 1e-12:
                best = c
    return best


def test_choose_buckets():
    print('choose_buckets')
    bad = []
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(300):
        n, step = int(rng.integers(1, 30)), int(rng.choice([1, 2, 256]))
        counts = rng.integers(1, int(rng.choice([20, 3000])), n)
        cc = float(rng.choice([0.0, 0.3, 3.0, 11.0, rng.uniform(0, 5)]))
        if len(np.unique(step * -(-counts // step))) > 9:
            continue
        worst = max(worst, cost(pt.choose_buckets(counts, cc, step), counts, cc, step) - brute(counts, cc, step))
    check(bad, 'cost above the exhaustive optimum (random inputs)', worst, 1e-9, '{:.1e}')
    check(bad, 'empty input: no buckets', len(pt.choose_buckets([], 11)), 0)
    check(bad, 'zero and negative counts are ignored', abs(len(pt.choose_buckets([0, -3, 0], 11))), 0)
    check(bad, 'a single count: one bucket, rounded up to the step', abs(pt.choose_buckets([1000], 11)[0] - 1024), 0)
    check(bad, 'equal counts: one bucket', abs(len(pt.choose_buckets([5000] * 40, 11)) - 1), 0)
    check(bad, 'zero compile cost: a bucket per distinct count', abs(len(pt.choose_buckets([256, 512, 768, 1024], 0.0)) - 4), 0)
    check(bad, 'large compile cost: one bucket at the largest count', abs(len(pt.choose_buckets([256, 512, 768, 1024], 1e9)) - 1), 0)
    c = rng.integers(1000, 7000, 4000)
    t = time.perf_counter()
    pt.choose_buckets(c, 11.0, step=2)
    dt = time.perf_counter() - t
    print(f'  ({len(np.unique(2 * -(-c // 2)))} distinct gate lengths planned in {dt:.3f} s)')
    check(bad, 'time for thousands of distinct gate lengths (s)', dt, 10.0, '{:.3f}')
    done(bad)


# ---------------------------------------------------------------------------------------------- CUDA sizing

def fake_plan(P, K, Ko, Po, C, Nx, Ny):
    return dict(levels=[dict(P=P, K=K, Ko=Ko, Po=Po, C=C)], Nx=Nx, Ny=Ny)


def cuda_run(plan, K, isz, free_total):
    """The sizing steps of ffbp_cuda's form for a device with free_total bytes free: -> (stream, children per group)."""
    lv0 = plan['levels'][0]
    planes = isz * lv0['P'] * K
    free = free_total - 8.0 * plan['Nx'] * plan['Ny']          # the image, allocated first
    stream = fmem.cuda_streams(planes, free)
    return stream, fmem.cuda_group(lv0, K, isz, free - (0 if stream else planes), stream)


def test_cuda_sizing():
    print('\nCUDA memory model (memory.full_speed, cuda_streams, cuda_group)')
    bad = []
    nbad, ncase = 0, 0
    for P, K, Ko, Po, C, Nx, Ny in ((2000, 2000, 500, 250, 16, 2048, 2048), (74203, 17282, 2200, 9300, 64, 20000, 20000),
                                    (52000, 12000, 3000, 6500, 8, 12207, 8808), (40000, 30000, 600, 5000, 4, 1000, 1000),
                                    (8000, 4000, 1000, 1000, 2, 30000, 30000)):
        plan = fake_plan(P, K, Ko, Po, C, Nx, Ny)
        for isz in (8, 4):
            ncase += 1
            need = fmem.full_speed(plan, K, 'cuda', isz)[0]
            full = cuda_run(plan, K, isz, need * 1.0001) == (False, min(fmem.CUDA_GROUP, C))
            short = cuda_run(plan, K, isz, need * 0.995) != (False, min(fmem.CUDA_GROUP, C))
            if not (full and short):
                nbad += 1
                print(f'    P {P} K {K} isz {isz}: need {need / 1e9:.2f} GB, at need {cuda_run(plan, K, isz, need * 1.0001)}, '
                      f'below {cuda_run(plan, K, isz, need * 0.995)}')
    check(bad, f'full_speed is the threshold of the sizing ({ncase} plans and storage types)', nbad, 0)
    # a 10.3 GB history with 4 GB of groups fits 16 GB as planes plus groups, but streams (10.3 GB > half of 16 GB)
    plan = fake_plan(74203, 17282, 470, 9300, 64, 4000, 4000)
    need, parts = fmem.full_speed(plan, 17282, 'cuda')
    print(f'  (history {parts["history"] / 1e9:.1f} GB, groups {parts["first_level"] / 1e9:.1f} GB: full speed needs '
          f'{need / 1e9:.1f} GB; with 16 GB free the sizing streams: {cuda_run(plan, 17282, 8, 16e9)[0]})')
    check(bad, 'a history above half the free memory is not reported as full speed', float(need <= 16e9), 0)
    check(bad, 'float16 storage halves the history part', abs(fmem.full_speed(plan, 17282, 'cuda', 4)[1]['history'] * 2 - parts['history']), 0)
    done(bad)


# ---------------------------------------------------------------------------------------------- TPU sizing

TPU_PLAN = fake_plan(74203, 17282, 2200, 9300, 64, 20000, 20000)


def test_tpu_sizing(small, monkeypatch):
    print('\nTPU memory model (api._jax_group, memory.full_speed)')
    bad = []
    fj = fastsar.ImageFormer(*small.args, backend='jax')
    plan, K = fj._plan, fj._Kf
    need = fmem.full_speed(plan, K, 'tpu')[0]
    with monkeypatch.context() as mp:
        mp.setattr(fmem, 'device_available', lambda b: (_ for _ in ()).throw(AssertionError('sized from the free memory')))
        mp.setattr(fmem, 'tpu_capacity', lambda: need * 1.0001)
        g_full = api._jax_group(plan, K)
        mp.setattr(fmem, 'tpu_capacity', lambda: need * (1 - 1e-6))
        g_short = api._jax_group(plan, K)
        mp.setattr(fmem, 'tpu_capacity', lambda: 1e6)
        g_none = api._jax_group(plan, K)
    print(f'  (full speed needs {need / 1e9:.3f} GB; groups at that limit {g_full}, just below {g_short}, at 1 MB {g_none})')
    check(bad, 'groups of TPU_GROUP at the full-speed limit', abs(g_full - fmem.TPU_GROUP), 0)
    check(bad, 'smaller groups below it', float(g_short >= fmem.TPU_GROUP), 0)
    check(bad, 'groups of 1 when nothing fits', abs(g_none - 1), 0)
    n4, n2 = fmem.tpu_need(plan, K, 4), fmem.tpu_need(plan, K, 2)
    check(bad, 'full speed is the need of groups of TPU_GROUP', abs(need - n4['total']), 0)
    check(bad, 'a smaller group has smaller first-level temporaries', float(n2['first_level'] >= n4['first_level']), 0)
    check(bad, 'and needs no more in all', float(n2['total'] > n4['total']), 0)
    done(bad)


def test_tpu_need_is_the_layout(small, monkeypatch):
    """memory.tpu_need counts the history's planes as make_ffbp lays them out on the device (form.layout: rows by
    padded columns), for a dense and a banded first-level pulse filter (the banded one holds the pulses up to the last
    one's block, not the filter's blocks after it); 1.0.0's first candidates counted 1.2 times the bare planes."""
    print('\nTPU memory model: the history part is the program\'s planes')
    bad = []
    monkeypatch.setenv('FFBP_FORCE_TPU_KERNELS', '1')
    # pmax 0.6: a plan whose first level has a padded range band (layout); at 0.4 this small scene's program holds the
    # bare planes (no layout), which the need counts as they are
    fj = fastsar.ImageFormer(*small.args, backend='jax', pmax=0.6)
    plan, K = fj._plan, fj._Kf
    for name, rule in (('dense', ffbp2.dense_pulse_filter), ('banded', lambda lv: False)):
        with monkeypatch.context() as mp:
            mp.setattr(ffbp2, 'dense_pulse_filter', rule)
            for ng in (1, 2, 4):
                fn = ffbp2.make_ffbp('fp32_high', plan, 'pallas2', 1 << 26, 'direct', pallas_pb=256, pallas_nc=8, pallas_ng=ng)
                lay = fn.layout
                n = fmem.tpu_need(plan, K, ng)
                planes = 8.0 * lay['Pp'] * lay['Kpad']
                print(f'  {name} pulse filter, groups of {ng}: layout {lay["Pp"]} x {lay["Kpad"]} = {planes / 1e6:.2f} MB, '
                      f'need history {n["history"] / 1e6:.2f} MB, first level {n["first_level"] / 1e6:.2f} MB, total '
                      f'{n["total"] / 1e6:.1f} MB (bare planes {8.0 * plan["levels"][0]["P"] * K / 1e6:.2f} MB)')
                check(bad, f'{name}, groups of {ng}: the need\'s history is the layout\'s planes', abs(n['history'] - planes), 0)
                check(bad, f'{name}, groups of {ng}: the total holds the parts',
                      abs(n['total'] - (n['history'] + n['arrays'] + max(max(n['first_level'], n['later_levels'])
                                                                       + n['image'], n['upload']) + n['reserve'])), 1.0)
    done(bad)


# ---------------------------------------------------------------------------------------------- TPU memory limit

@pytest.fixture
def tpu_calls(monkeypatch):
    """backend='tpu' on this machine (FFBP_FORCE_TPU_KERNELS, as the interpret-mode tests take it), the programs made
    here not kept, and the calls that size, build a TPU program or put arrays on the device recorded: -> that list."""
    monkeypatch.setenv('FFBP_FORCE_TPU_KERNELS', '1')
    monkeypatch.setattr(api, '_JAX_PROGRAMS', {})
    calls = []
    for mod, name in ((ffbp2, 'make_ffbp'), (ffbp2, 'static_arrays'), (ffbp2, 'device_arrays'), (ffbp2, 'prepare'),
                      (api, '_jax_group')):
        real = getattr(mod, name)
        monkeypatch.setattr(mod, name, lambda *a, _r=real, _n=name, **k: (calls.append(_n), _r(*a, **k))[1])
    return calls


@pytest.fixture(scope='module')
def small():
    col = sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    tg = np.array([[0.0, 0.0, 0.0], [10.0, -5.0, 0.0]])
    S = sim.simulate_brute(col, tg, np.ones(2)).astype(np.complex64)
    return SimpleNamespace(col=col, S=S, args=(col.ant, col.fmin, col.df, col.K, 128, 128, 0.5, 0.5))


def test_tpu_memory_limit(small, tpu_calls, monkeypatch):
    print('\nthe tpu backend refuses a history beyond the device limit when the former is built')
    bad = []
    # the tpu former's plan is the jax former's (the same tile and levels; no range gate off cuda) at one passband
    # given to both (the default plans may differ by device class: a release may give the TPU v5e a plan of its own)
    fj = fastsar.ImageFormer(*small.args, backend='jax', pmax=0.6)
    need = fmem.tpu_need(fj._plan, fj._Kf, 1)['total']
    tpu_calls.clear()
    for cap, refused in ((need * (1 - 1e-9), True), (need / 2, True), (need, False), (16e9, False)):
        monkeypatch.setattr(fmem, 'tpu_capacity', lambda cap=cap: cap)
        monkeypatch.setattr(api, '_JAX_PROGRAMS', {})            # (each limit builds its own program)
        del tpu_calls[:]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', fastsar.MemoryWarning)     # (groups of 1 at the limit itself)
                f = fastsar.ImageFormer(*small.args, backend='tpu', pmax=0.6)
            got, msg = False, ''
        except MemoryError as e:
            got, msg = True, str(e)
        print(f'  limit {cap / 1e9:.6f} GB (need {need / 1e9:.6f} GB): {"MemoryError" if got else "built"}; '
              f'calls {tpu_calls}')
        check(bad, f'limit {cap / need:.9f} of the need: refused as expected', float(got != refused), 0)
        if refused:
            named = ('as float32 planes', 'do not fit in device memory', fmem._gb(need), fmem._gb(cap), 'cuda or cpu backend')
            check(bad, '  nothing sized, compiled or put on the device before the refusal', len(tpu_calls), 0)
            check(bad, '  the message names the planes, the need and the limit',
                  float(not all(s in msg for s in named) or not msg.startswith('tpu:')), 0)
        else:
            check(bad, '  a former that fits builds its program',
                  float('make_ffbp' not in tpu_calls or f.backend != 'tpu'), 0)
    # the jax backend streams what does not fit: the limit does not apply to it
    monkeypatch.setattr(fmem, 'tpu_capacity', lambda: 1e8)
    try:
        fastsar.ImageFormer(*small.args, backend='jax')
        r = 'built'
    except MemoryError:
        r = 'MemoryError'
    check(bad, "backend='jax' with a limit under the need is not refused", float(r != 'built'), 0)
    done(bad)


def test_tpu_memory_limit_entry_points(small, tpu_calls, monkeypatch, tmp_path):
    """form_image, form_cphd and process_cphd on a spotlight reach the check through ImageFormer before anything is
    put on the device; a mosaic's patches (form_cphd of a moving beam) are formed by formers that take it as well."""
    print('\nthe tpu memory limit through the public calls')
    bad = []
    monkeypatch.setattr(fmem, 'tpu_capacity', lambda: 1e8)            # under memory.TPU_RESERVE alone: nothing fits
    path = str(tmp_path / 'spot.cphd')
    sim.write_cphd(path, small.col, small.S, 40.79, -77.86, 351.0, scene=40.0)
    for name, run in (('form_image', lambda: fastsar.form_image(small.S, *small.args[:3], *small.args[4:],
                                                                backend='tpu')),
                      ('form_cphd', lambda: fastsar.form_cphd(path, backend='tpu')),
                      ('process_cphd', lambda: fastsar.process_cphd(path, str(tmp_path / 'p.nitf'), backend='tpu'))):
        del tpu_calls[:]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', fastsar.FastSARWarning)
                run()
            r = 'no error'
        except MemoryError as e:
            r = 'MemoryError' if 'do not fit in device memory' in str(e) else f'another MemoryError: {e}'
        print(f'  {name}: {r}; calls before it {tpu_calls}')
        check(bad, f'{name}: the documented MemoryError', float(r != 'MemoryError'), 0)
        check(bad, f'{name}: nothing sized, compiled or put on the device first', len(tpu_calls), 0)
    # a moving beam forms by patches: each patch former takes the check (stopped at the first, which would form)
    seen = []

    def stop(P, K, plan):
        seen.append((P, K))
        raise MemoryError('stop: the check was reached')
    monkeypatch.setattr(api, '_tpu_refuse', stop)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', fastsar.FastSARWarning)
            fastsar.form_cphd(path, backend='tpu', mode='moving', extent=(30.0, 30.0), patch=64)
        r = 'no error'
    except MemoryError as e:
        r = str(e)
    print(f'  form_cphd(mode="moving"): {r}; patch histories checked (pulses, samples) {seen}, the whole '
          f'{small.S.shape}')
    check(bad, 'a mosaic patch former takes the check', float(not seen or 'the check was reached' not in r), 0)
    done(bad)


# ---------------------------------------------------------------------------------------------- ImageFormer.memory()

@pytest.fixture(scope='module')
def jax_former():
    """A JAX former of a small scene, shared in order by the tests below as one former was in the script."""
    rng = np.random.default_rng(3)
    col = sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    tg = np.stack([rng.uniform(-25, 25, 20), rng.uniform(-25, 25, 20), np.zeros(20)], 1)
    S = sim.simulate_brute(col, tg, rng.standard_normal(20) + 1j * rng.standard_normal(20)).astype(np.complex64)
    grid = (128, 128, 0.5, 0.5, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    fj = fastsar.ImageFormer(col.ant, col.fmin, col.df, col.K, *grid, backend='jax', window=False)
    return SimpleNamespace(S=S, fj=fj)


def test_former_memory(jax_former, monkeypatch):
    print('\nImageFormer.memory() on cuda and tpu (patched free memory)')
    bad = []
    fj = jax_former.fj
    try:
        with monkeypatch.context() as mp:
            fj.backend = 'cuda'                    # the bookkeeping of a cuda former, without a GPU
            need32 = fmem.full_speed(fj._plan, fj.K, 'cuda')[0]
            mp.setattr(fmem, 'cuda_free', lambda: need32)
            m_at = fj.memory()
            mp.setattr(fmem, 'cuda_free', lambda: need32 * 0.99)
            m_below = fj.memory()
            fj.precision = 'float16'
            m16 = fj.memory()
            fj.backend, fj.precision = 'tpu', 'float32'
            need_t = fmem.full_speed(fj._plan, fj.K, 'tpu')[0]
            mp.setattr(fmem, '_jax_stats', lambda: dict(bytes_limit=need_t + 1e9, bytes_in_use=0.5e9))
            m_tpu = fj.memory()
            mp.setattr(fmem, '_jax_stats', lambda: dict(bytes_limit=need_t + 1e9, bytes_in_use=2e9))
            m_tpu_busy = fj.memory()
    finally:
        fj.backend, fj.precision = 'jax', 'float32'
    check(bad, 'cuda: full speed with exactly the memory it needs', float(not m_at['full_speed']), 0)
    check(bad, 'cuda: not full speed 1% below it', float(m_below['full_speed']), 0)
    check(bad, 'cuda float16: needs less than float32', float(m16['needed'] >= m_at['needed']), 0)
    check(bad, 'tpu: full speed when the free memory covers the need', float(not m_tpu['full_speed']), 0)
    check(bad, 'tpu: not full speed when other arrays take the margin', float(m_tpu_busy['full_speed']), 0)
    done(bad)


# ---------------------------------------------------------------------------------------------- TPU retry

def test_tpu_out_of_memory_retry(jax_former):
    print('\nout-of-memory retry of the JAX/TPU former (stub programs)')
    from jax.errors import JaxRuntimeError
    bad = []
    fj, S = jax_former.fj, jax_former.S
    img_ref = fj(S)
    real = fj._fn

    class Stub:
        """A program that runs the real one, reporting group size ng, failing as told: 'now' at the call, 'later'
        when its result is read (asynchronous dispatch), or with another error."""

        def __init__(self, ng, fail=None, msg='RESOURCE_EXHAUSTED: Out of memory while trying to allocate 2.0G'):
            self.stages, self.pad, self.fail, self.msg = dict(real.stages, ng=ng), real.pad, fail, msg

        def __call__(self, hre, him, arrs):
            if self.fail == 'now':
                raise JaxRuntimeError(self.msg)
            if self.fail == 'later':
                msg = self.msg

                class Pending:
                    def block_until_ready(self):
                        raise JaxRuntimeError(msg)
                return Pending(), Pending()
            return real(hre, him, arrs)

    def run(first, next_fail=None):
        """fj(S) with fj._fn = first and every rebuilt program a Stub failing as next_fail says (by its group): ->
        (image or exception, groups asked for, MemoryWarning messages)."""
        asked = []

        def program(ng):
            asked.append(ng)
            return Stub(ng, (next_fail or {}).get(ng)), None
        fj._fn, fj._program = first, program
        try:
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter('always')
                try:
                    out = fj(S)
                except Exception as e:
                    out = e
        finally:
            fj._fn = real
            del fj._program
        return out, asked, [str(w.message) for w in wl if issubclass(w.category, fastsar.MemoryWarning)]

    out, asked, msgs = run(Stub(4, 'now'))
    print(f'  groups of 4 out of memory: rebuilt for {asked}; {msgs}')
    check(bad, 'retried once, for half the group', float(asked != [2]), 0)
    check(bad, 'one MemoryWarning naming groups of 2', float(len(msgs) != 1 or 'groups of 2' not in msgs[0]), 0)
    check(bad, 'the retried image equals the image', float(np.abs(out - img_ref).max()) if isinstance(out, np.ndarray) else 1.0, 0, '{:.1e}')
    out, asked, msgs = run(Stub(4, 'later'))
    check(bad, 'an error raised when the result is read is retried too', float(asked != [2] or not isinstance(out, np.ndarray)), 0)
    out, asked, msgs = run(Stub(3, 'now'), {1: 'now'})
    print(f'  effective group of 3 out of memory, then 1: rebuilt for {asked}; {type(out).__name__}')
    check(bad, 'halves the effective group (3 -> 1), then MemoryError at 1', float(asked != [1] or not isinstance(out, MemoryError)), 0)
    out, asked, msgs = run(Stub(1, 'now'))
    check(bad, 'groups of 1 out of memory: MemoryError, no rebuild', float(asked != [] or not isinstance(out, MemoryError)), 0)
    out, asked, msgs = run(Stub(4, 'now', 'RESOURCE_EXHAUSTED: Ran out of memory in memory space vmem'))
    check(bad, 'a VMEM error passes through, no rebuild', float(asked != [] or not isinstance(out, JaxRuntimeError)), 0)
    out, asked, msgs = run(Stub(4, 'now', 'INTERNAL: something else'))
    check(bad, 'another runtime error passes through', float(asked != [] or not isinstance(out, JaxRuntimeError)), 0)
    done(bad)


# ---------------------------------------------------------------------------------------------- program cache

def test_program_cache_threads(jax_former, monkeypatch):
    print('\nJAX program cache under concurrent formers')
    bad = []
    fj = jax_former.fj
    calls = []
    real_make = ffbp2.make_ffbp

    def slow_make(*a, **k):
        calls.append(1)
        time.sleep(0.2)                       # a build long enough for the other threads to look up the same key
        return real_make(*a, **k)

    api._JAX_PROGRAMS.clear()
    with monkeypatch.context() as mp:
        mp.setattr(ffbp2, 'make_ffbp', slow_make)
        with ThreadPoolExecutor(4) as ex:
            got = list(ex.map(lambda _: fj._program(1)[0], range(4)))
    check(bad, '4 threads, one signature: programs built', abs(len(calls) - 1), 0)
    check(bad, 'every thread got the same program', float(any(g is not got[0] for g in got)), 0)
    done(bad)


# ---------------------------------------------------------------------------------------------- environment

def test_environment_variables(monkeypatch):
    print('\nenvironment variables')
    bad = []
    nbad = 0
    for name, value, least, kind, ok in (('FASTSAR_TPU_GROUP', '0', 1, int, False), ('FASTSAR_TPU_GROUP', '2', 1, int, True),
                                         ('FASTSAR_CUDA_GROUP', 'eight', 1, int, False),
                                         ('FASTSAR_MOSAIC_PREFETCH', '-1', 0, int, False),
                                         ('FASTSAR_MOSAIC_PREFETCH', '0', 0, int, True),
                                         ('FASTSAR_PULSE_SLACK', '-0.1', 0.0, float, False),
                                         ('FASTSAR_CPU_GROUP_GB', '1.5', 0.0, float, True)):
        with monkeypatch.context() as mp:
            mp.setenv(name, value)
            try:
                fmem._env_number(name, least, kind)
                res = 'accepted'
            except ValueError as e:
                res = f'ValueError: {e}'
        nbad += (res == 'accepted') != ok
        print(f'    {name}={value}: {res}')
    check(bad, 'settings outside their range raise ValueError, others are accepted', nbad, 0)
    with monkeypatch.context() as mp:
        mp.setenv('FASTSAR_TPU_GROUP', '0')
        try:
            api._jax_group(TPU_PLAN, 17282)
            r = 'no error'
        except ValueError:
            r = 'ValueError'
    check(bad, 'FASTSAR_TPU_GROUP=0 raises ValueError in the TPU sizing', float(r != 'ValueError'), 0)
    done(bad)


def test_env_choice(monkeypatch):
    """Settings with fixed choices: the default when unset or empty, a ValueError naming the variable otherwise."""
    from fastsar import memory
    monkeypatch.delenv('FASTSAR_TEST_CHOICE', raising=False)
    assert memory._env_choice('FASTSAR_TEST_CHOICE', 'a', {'a', 'b'}) == 'a'
    monkeypatch.setenv('FASTSAR_TEST_CHOICE', 'b')
    assert memory._env_choice('FASTSAR_TEST_CHOICE', 'a', {'a', 'b'}) == 'b'
    monkeypatch.setenv('FASTSAR_TEST_CHOICE', 'c')
    with pytest.raises(ValueError, match='FASTSAR_TEST_CHOICE'):
        memory._env_choice('FASTSAR_TEST_CHOICE', 'a', {'a', 'b'})


def test_cuda_full_speed_counts_later_levels():
    """The CUDA full-speed estimate includes one first-level child carried through the later levels, as the CUDA
    former's group sizing reserves it."""
    from fastsar import memory, ffbp2
    col = fastsar.sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    plan = ffbp2.make_plan(col, 128, 128, 0.5, 0.5, T=16, nlev=3, pmax=0.4)
    total, parts = memory.full_speed(plan, col.K, 'cuda')
    assert parts['later_levels'] == memory.cuda_rest(plan, 8) > 0
    assert total >= parts['image'] + parts['history'] + parts['first_level'] + parts['later_levels'] - 1


def test_pinned_size():
    """Pinned-pool size classes: never smaller than asked, at most 1/8 larger, and sizes a few percent apart share one."""
    from fastsar.memory import _pinned_size
    rng = np.random.default_rng(0)
    for n in list(range(1, 300)) + [int(x) for x in rng.integers(1, 1 << 34, 2000)]:
        c = _pinned_size(n)
        assert n <= c <= n + n // 8 + 1 and _pinned_size(c) == c
    sizes = {_pinned_size(int(1.0e8 * (1 + 0.003 * k))) for k in range(10)}
    assert len(sizes) <= 2


def test_pinned_reused(monkeypatch):
    """Blocks of one kind of crossing: a size within a factor of two of the largest asked for so far takes the
    largest's block (the pool hands one back only at its own size), a smaller one its own class, but for the
    staging buffers, which take the largest; kinds are apart."""
    from fastsar import memory
    asked = []
    monkeypatch.setattr(memory, '_pinned', lambda n: asked.append(n) or bytearray(0))
    monkeypatch.setattr(memory, '_REUSED', {})
    for n in (64 << 20, 40 << 20, 33 << 20, 30 << 20, 96 << 20, 64 << 20):
        memory._pinned_reused(n, 'test')
    memory._pinned_reused(1 << 20, 'other')
    memory._pinned_reused(64 << 20, 'staging')
    memory._pinned_reused(1 << 20, 'staging')                                   # staging takes the largest
    assert asked == [64 << 20, 64 << 20, 64 << 20, 30 << 20, 96 << 20, 96 << 20, 1 << 20, 64 << 20, 64 << 20]


def test_cuda_plan_places_the_images_of_a_product():
    """memory.cuda_plan: everything on the device when its stages fit, else the placement that moves the fewest
    bytes, down to every image on the host; the sizes are those of a 430-megapixel spotlight SIDD."""
    from fastsar import memory
    G = 1e9
    sidd = dict(ground=2 * G, mid=3.8 * G, slant=6 * G, detected=3 * G, ground_mid=2.4 * G, product=1.7 * G,
                display=0.43 * G)
    sicd = {k: sidd[k] for k in ('ground', 'mid', 'slant')}
    dev = lambda p: sorted(k for k, v in p['place'].items() if v == 'device')
    p = memory.cuda_plan(sidd, 20 * G, autofocus=True, sva=True)
    assert p['fits'] and len(dev(p)) == 6 and p['budget'] == 20 * G
    assert p['need'] == pytest.approx(9.8 * G + 20 * G / 8)          # the slant resampling, and the stages' blocks
    # 11 GB: the two images of the slant resampling do not fit together; its intermediate image goes to the host
    p = memory.cuda_plan(sidd, 11 * G, autofocus=True, sva=True)
    assert not p['fits'] and dev(p) == ['detected', 'ground', 'ground_mid', 'product', 'slant']
    # 7.2 GB: nor does autofocus (the ground image twice and blocks of 1 GiB), nor the slant image with its detection
    p = memory.cuda_plan(sidd, 7.2 * G, autofocus=True, sva=True)
    assert dev(p) == ['ground_mid', 'product', 'slant']
    p = memory.cuda_plan(sidd, 7.2 * G, autofocus=False, sva=True)
    assert dev(p) == ['ground', 'ground_mid', 'product', 'slant']
    assert dev(memory.cuda_plan(sicd, 7.2 * G, sva=True)) == ['ground', 'slant']
    assert dev(memory.cuda_plan(sicd, 6.7 * G, sva=True)) == ['ground', 'mid']         # the slant image and blocks: no
    p = memory.cuda_plan(sidd, 1e6, autofocus=True, sva=True)
    assert not p['fits'] and dev(p) == []
    assert memory.cuda_plan(dict(ground=2 * G), 2.5 * G)['fits']
    assert not memory.cuda_plan(dict(ground=2 * G), 2.5 * G, autofocus=True)['fits']
    assert not memory.cuda_plan(dict(ground=2 * G, valid=0.25 * G, display=0.25 * G), 3 * G)['fits']
    for budget in np.geomspace(1e6, 30 * G, 60):                     # fits: exactly when the need is within the budget
        for sizes in (sidd, sicd, dict(ground=2 * G)):
            p = memory.cuda_plan(sizes, budget, autofocus=True, sva='slant' in sizes)
            assert p['fits'] == (p['need'] <= budget) == (len(dev(p)) == len(p['place'])), (budget, p)


def test_plan_of_a_jax_device_counts_the_join():
    """memory.cuda_plan(joined=True), the JAX path's: an array written on the device is there as its blocks and as
    their join (2.4 times a complex one), beside what the stage reads; autofocus and the display work in blocks
    wherever the image is; the last image of a complex product goes to the host as it is made."""
    from fastsar import memory
    G = 1e9
    sidd = dict(ground=2 * G, mid=3.8 * G, slant=6 * G, detected=3 * G, ground_mid=2.4 * G, product=1.7 * G,
                display=0.43 * G)
    sicd = {k: sidd[k] for k in ('ground', 'mid', 'slant')}
    dev = lambda p: sorted(k for k, v in p['place'].items() if v == 'device')
    p = memory.cuda_plan(sidd, 31 * G, autofocus=True, sva=True, joined=True)
    assert p['fits'] and len(dev(p)) == 6
    assert p['need'] == pytest.approx(20.4 * G + 31 * G / 8)         # apodization: the slant image and 2.4 times it
    assert p['need'] > memory.cuda_plan(sidd, 31 * G, autofocus=True, sva=True)['need']
    p = memory.cuda_plan(sicd, 31 * G, joined=True)                 # room for all: the slant image made on the host,
    assert p['fits'] and dev(p) == ['ground', 'mid']                # unless apodization reads it again
    assert dev(memory.cuda_plan(sicd, 31 * G, sva=True, joined=True)) == ['ground', 'mid', 'slant']
    p = memory.cuda_plan(sidd, 16 * G, autofocus=True, sva=True, joined=True)
    assert not p['fits'] and 'slant' not in dev(p) and 'ground' in dev(p)
    assert dev(memory.cuda_plan(sidd, 1e6, autofocus=True, sva=True, joined=True)) == []
    # a gigapixel slant image (9.2 GB) and its neighbors on a 31 GB device: on the host
    big = dict(ground=2.7 * G, mid=5 * G, slant=9.2 * G, detected=4.6 * G, ground_mid=3 * G, product=2 * G,
               display=0.5 * G)
    p = memory.cuda_plan(big, 0.9 * 31 * G, sva=True, joined=True)
    assert not p['fits'] and 'slant' not in dev(p)
    for budget in np.geomspace(1e6, 60 * G, 40):
        p = memory.cuda_plan(sidd, budget, autofocus=True, sva=True, joined=True)
        assert p['fits'] == (p['need'] <= budget) == (len(dev(p)) == len(p['place'])), (budget, p)
