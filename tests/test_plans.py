"""The factorized former's default plan per device class (ImageFormer(pmax='auto'); docs/precision.md, the default
plan): the device classes, the table's entry or the common plan, 0.5.0's plan (0.4) for a former with an aperture
weight and where the device's passband would decimate the pulses less in all (the guard), an explicit passband (0.4
gives the images of 0.5.0's plan) that neither overrides, the cuda former's fallback to the cpu backend with the
cpu's entry, the float32 former of a float16 overflow with the passband already taken, pmax through form_cphd,
process_cphd, process_stack and form_mosaic, and the error for a pmax that is neither 'auto' nor a passband. The
table is replaced in these tests (monkeypatch), so that they check the lookup whatever numbers it holds. The
passbands make_plan is given include the guard's look at 0.5.0's plan wherever 'auto' takes a passband wider than
0.4, so the tests read the first or check the former's plan."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import fastsar
from fastsar import api, ffbp2, patches, sim, stack

GRID = dict(nx=128, ny=128, spx=0.5, spy=0.5, e1=(0.0, 1.0, 0.0), e2=(1.0, 0.0, 0.0))
LAT, LON, H0 = 40.79, -77.86, 351.0
LISTED = ('cpu-x86_64', 'cpu-arm64', 'cuda-8.0', 'cuda-8.9', 'cuda-9.0', 'tpu-v5e', 'tpu-v6e')


@pytest.fixture(scope='module')
def scene():
    c = sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    rng = np.random.default_rng(11)
    pts = np.c_[rng.uniform(-25, 25, (12, 2)), np.zeros(12)]
    S = sim.simulate_brute(c, pts, rng.standard_normal(12) + 1j * rng.standard_normal(12)).astype(np.complex64)
    return SimpleNamespace(col=c, S=S, args=(c.ant, c.fmin, c.df, c.K))


@pytest.fixture(scope='module')
def spotlight(scene, tmp_path_factory):
    path = str(tmp_path_factory.mktemp('plans') / 'spot.cphd')
    sim.write_cphd(path, scene.col, scene.S, LAT, LON, H0, scene=40.0)
    return path


@pytest.fixture
def passbands(monkeypatch):
    """The passbands make_plan is given while the test runs."""
    seen, real = [], ffbp2.make_plan

    def spy(*a, **k):
        seen.append(k.get('pmax', 0.4))
        return real(*a, **k)
    monkeypatch.setattr(ffbp2, 'make_plan', spy)         # (form_mosaic imports it from ffbp2 at each call)
    return seen


def bits(img):
    return np.ascontiguousarray(img).view(np.uint64)


# ------------------------------------------------------------------------------------------------ device classes

def test_device_classes(monkeypatch):
    """The class strings: the host's architecture, the GPU's compute capability, the TPU's device kind, the jax
    backend's platform; detected once per process (per CUDA device); 'metal' takes the cpu's, 'auto' its backend's."""
    import jax
    import platform
    calls = []
    for machine, want in (('x86_64', 'cpu-x86_64'), ('AMD64', 'cpu-x86_64'), ('aarch64', 'cpu-arm64'),
                          ('arm64', 'cpu-arm64'), ('riscv64', 'cpu-riscv64')):
        monkeypatch.setattr(api, '_DEVICE_CLASSES', {})
        monkeypatch.setattr(platform, 'machine', lambda m=machine: calls.append(m) or m)
        assert api._device_class('cpu') == want and api._device_class('metal') == want
        assert calls == [machine], calls                                   # detected once
        calls.clear()
    monkeypatch.undo()

    # CuPy's compute capability (a stand-in module; the class is kept per device)
    props = {0: dict(major=8, minor=9), 1: dict(major=12, minor=0)}
    current = [0]
    fake = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(
        getDevice=lambda: current[0], getDeviceProperties=lambda d: props[d])))
    monkeypatch.setitem(sys.modules, 'cupy', fake)
    monkeypatch.setattr(api, '_DEVICE_CLASSES', {})
    assert api._device_class('cuda') == 'cuda-8.9'
    current[0] = 1
    assert api._device_class('cuda') == 'cuda-12.0'
    for d, (major, minor) in ((0, (8, 0)), (0, (9, 0))):
        monkeypatch.setattr(api, '_DEVICE_CLASSES', {})
        current[0], props[0] = d, dict(major=major, minor=minor)
        assert api._device_class('cuda') == f'cuda-{major}.{minor}'
    monkeypatch.undo()

    # JAX's TPU device kind
    real = jax.devices
    for kind, want in (('TPU v5 lite', 'tpu-v5e'), ('TPU v6 lite', 'tpu-v6e'), ('TPU v5e', 'tpu-v5e'),
                       ('TPU v4', 'tpu-v4'), ('TPU v5p', 'tpu-v5p')):
        monkeypatch.setattr(api, '_DEVICE_CLASSES', {})
        monkeypatch.setattr(jax, 'devices', lambda *a, k=kind: [SimpleNamespace(platform='tpu', device_kind=k)])
        assert api._device_class('tpu') == want, kind

    def no_tpu(*a):
        if a:
            raise RuntimeError('no tpu backend')
        return real()
    monkeypatch.setattr(api, '_DEVICE_CLASSES', {})
    monkeypatch.setattr(jax, 'devices', no_tpu)
    assert api._device_class('tpu') == f'tpu-on-{real()[0].platform}'
    monkeypatch.undo()

    # the jax backend: the platform of JAX's default device
    monkeypatch.setattr(api, '_DEVICE_CLASSES', {})
    with jax.default_device(jax.devices('cpu')[0]):
        assert api._device_class('jax') == 'jax-cpu'
    monkeypatch.setattr(api, '_default_device_platform', lambda jax_: None)
    for plat in ('gpu', 'cuda', 'tpu'):
        monkeypatch.setattr(jax, 'devices', lambda *a, p=plat: [SimpleNamespace(platform=p)])
        assert api._device_class('jax') == ('jax-tpu' if plat == 'tpu' else 'jax-gpu')
    monkeypatch.undo()

    assert api._device_class('auto') == api._device_class(api._resolved('auto'))
    with pytest.raises(ValueError, match='unknown backend'):
        api._device_class('opencl')


def test_the_table_lists_the_record_device_classes():
    """The table's classes are those the docs list, each with a passband between 0 and 1, and the common plan too
    (whatever numbers the 1.0 timings put there)."""
    assert set(ffbp2._DEFAULT_PLANS) == set(LISTED)
    assert all(isinstance(v, float) and 0 < v < 1 for v in ffbp2._DEFAULT_PLANS.values())
    assert isinstance(ffbp2._COMMON_PLAN, float) and 0 < ffbp2._COMMON_PLAN < 1 and ffbp2._PLAN_ATTEN == 70.0
    assert ffbp2._BASE_PLAN == 0.4


def test_1_0_keeps_0_5_plan_on_every_class(scene):
    """1.0's table: every listed class and the common plan take 0.4, 0.5.0's plan (a wider passband was faster on the
    record scenes at their grids but slower on other spotlights and grids), so 'auto' forms 0.5.0's images: the
    default former's image equals pmax=0.4's bit for bit, its plan resolved from the table."""
    assert all(v == ffbp2._BASE_PLAN == 0.4 for v in ffbp2._DEFAULT_PLANS.values()) and ffbp2._COMMON_PLAN == 0.4
    d = fastsar.ImageFormer(*scene.args, **GRID, backend='cpu')
    assert d.plan['source'] in ('table', 'common') and d.pmax == 0.4
    p04 = fastsar.ImageFormer(*scene.args, **GRID, backend='cpu', pmax=0.4)
    assert np.array_equal(bits(d(scene.S)), bits(p04(scene.S)))


# ------------------------------------------------------------------------------------------------ resolution

@pytest.mark.parametrize('cls', LISTED + ('cuda-12.0', 'tpu-v4', 'jax-gpu', 'jax-cpu', 'cpu-riscv64'))
def test_auto_takes_the_class_entry_or_the_common_plan(monkeypatch, cls):
    table = {c: 0.41 + 0.01 * k for k, c in enumerate(LISTED)}
    monkeypatch.setattr(ffbp2, '_DEFAULT_PLANS', table)
    monkeypatch.setattr(ffbp2, '_COMMON_PLAN', 0.5)
    monkeypatch.setattr(api, '_device_class', lambda backend: cls)
    plan = api._resolve_plan('cpu', 'auto')
    listed = cls in table
    assert plan == dict(pmax=table[cls] if listed else 0.5, atten=70.0, device_class=cls,
                        source='table' if listed else 'common')
    note = api._plan_note(plan)
    assert note.startswith(f"plan: passband {plan['pmax']:g}, 70 dB filters (")
    assert ('default of this device class' in note) == listed and ('common default' in note) == (not listed)
    assert api._resolve_plan('cpu', 0.4) == dict(pmax=0.4, atten=70.0, device_class=cls, source='explicit')
    # with an aperture weight 'auto' keeps 0.5.0's plan; a number stays as given
    assert api._resolve_plan('cpu', 'auto', weighted=True) == dict(pmax=0.4, atten=70.0, device_class=cls,
                                                                   source='weighted')
    assert api._resolve_plan('cpu', 0.55, weighted=True)['source'] == 'explicit'
    assert "0.5.0's plan, the default with an aperture weight" in api._plan_note(api._resolve_plan('cpu', weighted=True))


def test_the_former_takes_its_plan(scene, monkeypatch, passbands):
    """ImageFormer(pmax='auto'): the class's entry, or the common plan for a class not listed, reaches make_plan;
    former.pmax, .plan and .plan_note say so; the plan is the one the same passband given as a number makes."""
    cls = api._device_class('cpu')
    monkeypatch.setattr(ffbp2, '_DEFAULT_PLANS', {cls: 0.55, 'cuda-8.9': 0.7})
    monkeypatch.setattr(ffbp2, '_COMMON_PLAN', 0.45)
    f = fastsar.ImageFormer(*scene.args, **GRID, backend='cpu')
    assert passbands[0] == 0.55 and set(passbands) <= {0.55, 0.4} and f.pmax == 0.55
    assert f.plan == dict(pmax=0.55, atten=70.0, device_class=cls, source='table')
    assert 'passband 0.55, 70 dB filters (cpu, ' in f.plan_note and 'default of this device class' in f.plan_note
    g = fastsar.ImageFormer(*scene.args, **GRID, backend='cpu', pmax=0.55)
    assert g.plan == dict(f.plan, source='explicit') and 'pmax given' in g.plan_note
    assert ffbp2.plan_signature(f._plan) == ffbp2.plan_signature(g._plan)
    monkeypatch.setattr(ffbp2, '_DEFAULT_PLANS', {'cuda-8.9': 0.7})
    h = fastsar.ImageFormer(*scene.args, **GRID, backend='cpu')
    assert h.plan == dict(pmax=0.45, atten=70.0, device_class=cls, source='common') and 0.45 in passbands
    # a wider passband decimates more: the plan differs from 0.5.0's
    assert ffbp2.plan_signature(h._plan) != ffbp2.plan_signature(
        fastsar.ImageFormer(*scene.args, **GRID, backend='cpu', pmax=0.7)._plan)


def test_an_explicit_passband_is_taken_as_given(scene, monkeypatch, passbands):
    """pmax=<number>: that passband and the 70 dB filters, whatever the table says; a NumPy scalar as its value."""
    monkeypatch.setattr(ffbp2, '_DEFAULT_PLANS', {api._device_class('cpu'): 0.6})
    for given in (0.5, np.float64(0.5), np.float32(0.5)):
        f = fastsar.ImageFormer(*scene.args, **GRID, backend='cpu', pmax=given)
        assert f.pmax == 0.5 and type(f.pmax) is float
        assert f.plan == dict(pmax=0.5, atten=70.0, device_class=api._device_class('cpu'), source='explicit')
    assert passbands == [0.5] * 3 and all(type(v) is float for v in passbands)


@pytest.mark.parametrize('backend', ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_pmax_0_4_is_auto_where_the_entry_is_0_4(scene, monkeypatch, passbands, backend):
    """With the device's entry at 0.4 (0.5.0's plan), 'auto' and pmax=0.4 make one plan and the same image, bit for
    bit; and whatever the shipped table holds, 'auto' gives the image of its passband given as a number."""
    shipped = fastsar.ImageFormer(*scene.args, **GRID, backend=backend)
    pinned = fastsar.ImageFormer(*scene.args, **GRID, backend=backend, pmax=shipped.pmax)
    assert np.array_equal(bits(shipped(scene.S)), bits(pinned(scene.S)))
    monkeypatch.setattr(ffbp2, '_DEFAULT_PLANS', {api._device_class(backend): 0.4})
    del passbands[:]
    auto = fastsar.ImageFormer(*scene.args, **GRID, backend=backend)
    old = fastsar.ImageFormer(*scene.args, **GRID, backend=backend, pmax=0.4)
    assert passbands == [0.4, 0.4] and all(type(v) is float for v in passbands)
    assert (auto.plan['source'], old.plan['source']) == ('table', 'explicit') and auto.pmax == old.pmax == 0.4
    assert ffbp2.plan_signature(auto._plan) == ffbp2.plan_signature(old._plan)
    assert np.array_equal(bits(auto(scene.S)), bits(old(scene.S)))
    img = fastsar.form_image(scene.S, *scene.args[:3], **GRID, backend=backend)
    assert np.array_equal(bits(img), bits(fastsar.form_image(scene.S, *scene.args[:3], **GRID, backend=backend,
                                                             pmax=0.4)))


# ------------------------------------------------------------------------------------------------ split, guard

def test_an_aperture_weight_keeps_0_4(scene, monkeypatch, passbands):
    """A former with an aperture weight (a mosaic's patch) takes 0.5.0's plan for 'auto', whatever the device's entry:
    the weight is applied per final subaperture, whose span in pulses a wider passband lengthens. A number given is
    taken as it is."""
    cls = api._device_class('cpu')
    monkeypatch.setattr(ffbp2, '_DEFAULT_PLANS', {cls: 0.6})
    monkeypatch.setattr(ffbp2, '_COMMON_PLAN', 0.6)

    def weight(points, pulses):
        return np.ones((len(pulses), len(points)))
    w = fastsar.ImageFormer(*scene.args, **GRID, backend='cpu', aperture_weight=weight)
    assert w.plan == dict(pmax=0.4, atten=70.0, device_class=cls, source='weighted') and passbands == [0.4]
    assert w.plan_note.startswith('plan: passband 0.4, 70 dB filters (cpu, ') and 'aperture weight' in w.plan_note
    assert w._rebuild[1]['pmax'] == 0.4
    plain = fastsar.ImageFormer(*scene.args, **GRID, backend='cpu')
    assert plain.plan['source'] in ('table', 'guard')
    del passbands[:]
    e = fastsar.ImageFormer(*scene.args, **GRID, backend='cpu', aperture_weight=weight, pmax=0.6)
    assert e.plan == dict(pmax=0.6, atten=70.0, device_class=cls, source='explicit') and passbands == [0.6]


@pytest.fixture(scope='module')
def short_aperture():
    """A pulse train dense for its grid (1 m resolution over a 2.4 km scene, 4,244 pulses, a 256-pixel grid at T=16):
    0.5.0's plan decimates its pulses by 26, 2 and 2 at the three levels; at 0.6 the first level takes 39 and the
    third level's pulse filter is then longer than its axis, so make_plan leaves that level undecimated."""
    c = sim.make_collect(res=1.0, scene=2400.0, r0=5e3)
    return c, dict(nx=256, ny=256, spx=1.0, spy=1.0, e1=(0.0, 1.0, 0.0), e2=(1.0, 0.0, 0.0), T=16)


def test_the_short_aperture_guard(short_aperture, monkeypatch):
    """Where the device's passband (the table's or the common plan) would decimate the pulses less in all than 0.5.0's
    plan (here 39 x 2 x 1 = 78 against 26 x 2 x 2 = 104: the third level's pulse filter is longer than its axis),
    the former takes 0.5.0's plan, decided when it plans, and says so; a number given is not overridden, and a former
    whose passband keeps every level's decimation takes it."""
    c, G = short_aperture
    args = (c.ant, c.fmin, c.df, c.K)
    cls = api._device_class('cpu')
    wide = fastsar.ImageFormer(*args, **G, backend='cpu', pmax=0.6)
    base = fastsar.ImageFormer(*args, **G, backend='cpu', pmax=0.4)
    dp = [lv['Dp'] for lv in wide._plan['levels']], [lv['Dp'] for lv in base._plan['levels']]
    assert dp == ([39, 2, 1], [26, 2, 2]), dp
    assert wide.plan['source'] == 'explicit' and wide.pmax == 0.6               # a number: not overridden
    for table, common, source in (({cls: 0.6}, 0.5, 'table'), ({}, 0.6, 'common')):
        monkeypatch.setattr(ffbp2, '_DEFAULT_PLANS', table)
        monkeypatch.setattr(ffbp2, '_COMMON_PLAN', common)
        f = fastsar.ImageFormer(*args, **G, backend='cpu')
        assert f.plan == dict(pmax=0.4, atten=70.0, device_class=cls, source='guard'), (source, f.plan)
        assert ffbp2.plan_signature(f._plan) == ffbp2.plan_signature(base._plan) and f._rebuild[1]['pmax'] == 0.4
        assert f.plan_note.startswith('plan: passband 0.4, 70 dB filters (cpu, ')
        assert "this device's passband, 0.6" in f.plan_note and "multiply to 78 against 0.4's 104" in f.plan_note, \
            f.plan_note
    # a passband that keeps every level's decimation here is taken (0.45: [26, 2, 2] as well)
    monkeypatch.setattr(ffbp2, '_DEFAULT_PLANS', {cls: 0.45})
    g = fastsar.ImageFormer(*args, **G, backend='cpu')
    assert g.plan['source'] == 'table' and g.pmax == 0.45 and min(lv['Dp'] for lv in g._plan['levels']) > 1
    # and the guard's former forms 0.5.0's image, bit for bit (noise for a history: 144 MB)
    monkeypatch.setattr(ffbp2, '_DEFAULT_PLANS', {cls: 0.6})
    f = fastsar.ImageFormer(*args, **G, backend='cpu')
    rng = np.random.default_rng(3)
    S = (rng.standard_normal((len(c.ant), c.K), np.float32)
         + 1j * rng.standard_normal((len(c.ant), c.K), np.float32)).astype(np.complex64)
    assert f.plan['source'] == 'guard' and np.array_equal(bits(f(S)), bits(base(S)))


def _track(P):
    """A straight 6 km track of P pulses 640 km from a 512-pixel grid with 400 MHz of band (test_jax_stream's
    test_gpu_limited_by_xla geometry, with 500 frequency samples): the pulse plan depends on the band's top and the
    geometry, not on K. The tile is given (T=32), since the cpu backend's own choice depends on the machine (16 on
    64-bit ARM), and with it the levels' decimations."""
    ant = np.stack([np.full(P, -5e5), np.linspace(-3e3, 3e3, P), np.full(P, 4e5)], 1)
    sp = 0.6 * 299792458.0 / (2 * 20000 * 2e4)
    return (ant, 9.5e9, 8e5, 500), dict(nx=512, ny=512, spx=sp, spy=sp, T=32)


@pytest.mark.parametrize('P, wide, base, source', [
    (4000, [134, 1, 3], [89, 2, 1], 'table'),       # a level undecimated at 0.6, more in all (402 against 178): kept
    (3000, [100, 2, 1], [67, 1, 3], 'guard'),       # less in all (200 against 201): 0.4
])
def test_the_guard_decides_on_the_product_of_the_pulse_decimations(monkeypatch, P, wide, base, source):
    """The guard compares the products of the levels' pulse decimations (the input pulses a final subaperture spans),
    not the levels one by one: a plan that leaves one level's pulses undecimated where 0.4 decimates them, but
    decimates more in all, is taken; a plan whose product is below 0.4's, by however little, is not."""
    args, G = _track(P)
    cls = api._device_class('cpu')
    plans = {pm: fastsar.ImageFormer(*args, **G, backend='cpu', pmax=pm)._plan for pm in (0.6, 0.4)}
    assert [[lv['Dp'] for lv in plans[pm]['levels']] for pm in (0.6, 0.4)] == [wide, base]
    monkeypatch.setattr(ffbp2, '_DEFAULT_PLANS', {cls: 0.6})
    f = fastsar.ImageFormer(*args, **G, backend='cpu')
    assert f.plan['source'] == source and f.pmax == (0.6 if source == 'table' else 0.4)
    assert ffbp2.plan_signature(f._plan) == ffbp2.plan_signature(plans[f.pmax])
    if source == 'guard':
        assert "multiply to 200 against 0.4's 201" in f.plan_note, f.plan_note
    else:
        assert f.plan_note.endswith('the default of this device class)'), f.plan_note
    # the rule itself, on the plans' records
    rec = dict(pmax=0.6, atten=70.0, device_class=cls, source='table')
    got, prods = api._guarded_plan(rec, plans[0.6], plans[0.4])
    assert (got['source'], prods) == ((rec['source'], None) if source == 'table'
                                      else ('guard', (int(np.prod(wide)), int(np.prod(base)))))


# ------------------------------------------------------------------------------------------------ fallback, rebuild

def test_the_cuda_fallback_takes_the_cpu_entry(scene, monkeypatch, passbands):
    """backend='auto' on a GPU whose final stage cannot hold the plan forms on the cpu backend: the cuda former's
    checks run on the cuda entry's plan, and the cpu former takes the cpu entry (an explicit number stays). A
    stand-in GPU (the cuda module's two checks and the class of an L4) runs this on any machine."""
    import fastsar as pkg
    cpu = api._device_class('cpu')
    fake = SimpleNamespace(first_level_fits=lambda plan: True, final_fits=lambda plan: False)
    monkeypatch.setitem(sys.modules, 'fastsar.ffbp_cuda', fake)
    monkeypatch.setattr(pkg, 'ffbp_cuda', fake, raising=False)
    real_backend, real_class = api._backend, api._device_class
    monkeypatch.setattr(api, '_backend', lambda b: 'cuda' if b == 'auto' else real_backend(b))
    monkeypatch.setattr(api, '_device_class', lambda b: 'cuda-8.9' if b == 'cuda' else real_class(b))
    monkeypatch.setattr(ffbp2, '_DEFAULT_PLANS', {'cuda-8.9': 0.7, cpu: 0.55})
    for precision in ('float32', 'float16'):
        del passbands[:]
        f = fastsar.ImageFormer(*scene.args, **GRID, backend='auto', precision=precision)
        assert f.backend == 'cpu' and f.precision == 'float32' and "backend 'auto'" in f.fallback
        assert passbands[0] == 0.7 and 0.55 in passbands, passbands           # checked at cuda's, formed at cpu's
        assert f.plan == dict(pmax=0.55, atten=70.0, device_class=cpu, source='table')
        assert 'passband 0.55' in f.plan_note and '(cpu, ' in f.plan_note
        want = fastsar.ImageFormer(*scene.args, **GRID, backend='cpu', T=f.T)
        assert ffbp2.plan_signature(f._plan) == ffbp2.plan_signature(want._plan)
        assert np.array_equal(bits(f(scene.S)), bits(want(scene.S)))
    del passbands[:]
    f = fastsar.ImageFormer(*scene.args, **GRID, backend='auto', pmax=0.5)
    assert f.backend == 'cpu' and set(passbands) == {0.5} and f.plan == dict(pmax=0.5, atten=70.0, device_class=cpu,
                                                                         source='explicit')


@pytest.mark.cuda
def test_the_cuda_fallback_takes_the_cpu_entry_on_a_gpu(scene, monkeypatch, tmp_path):
    """The same on the GPU itself, its shared memory made small (8 KB), through form_cphd's notes as well."""
    from fastsar import ffbp_cuda
    cuda, cpu = api._device_class('cuda'), api._device_class('cpu')
    monkeypatch.setattr(ffbp2, '_DEFAULT_PLANS', {cuda: 0.6, cpu: 0.5})
    monkeypatch.setenv('FASTSAR_CUDA_SMEM_KB', '8')
    assert not ffbp_cuda.final_fits(fastsar.ImageFormer(*scene.args, **GRID, backend='cpu', pmax=0.6)._plan)
    f = fastsar.ImageFormer(*scene.args, **GRID, backend='auto')
    assert f.backend == 'cpu' and f.plan == dict(pmax=0.5, atten=70.0, device_class=cpu, source='table')
    assert np.array_equal(bits(f(scene.S)), bits(fastsar.ImageFormer(*scene.args, **GRID, backend='cpu')(scene.S)))
    path = str(tmp_path / 'small.cphd')
    sim.write_cphd(path, scene.col, scene.S, LAT, LON, H0, scene=40.0)
    out = fastsar.form_cphd(path, backend='auto')
    assert any("backend 'auto': the cuda final stage" in n for n in out['notes'])
    assert sum(n.startswith('plan: passband 0.5, 70 dB filters (cpu, ') for n in out['notes']) == 1, out['notes']
    monkeypatch.delenv('FASTSAR_CUDA_SMEM_KB')
    g = fastsar.ImageFormer(*scene.args, **GRID, backend='auto')
    assert g.backend == 'cuda' and g.fallback is None and g.plan == dict(pmax=0.6, atten=70.0, device_class=cuda,
                                                                         source='table')
    assert f'compute capability {cuda[5:]}' in g.plan_note


@pytest.mark.parametrize('backend', ['jax', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_the_float32_former_of_an_overflow_keeps_the_passband(scene, monkeypatch, backend):
    """A float16 image that overflows is formed again at float32 with the passband the float16 former took, even
    where the table has since changed: the float32 former's plan is the float16 former's."""
    cls = api._device_class(backend)
    monkeypatch.setattr(ffbp2, '_DEFAULT_PLANS', {cls: 0.55})
    monkeypatch.setattr(ffbp2, '_COMMON_PLAN', 0.55)
    f16 = fastsar.ImageFormer(*scene.args, **GRID, backend=backend, precision='float16')
    assert f16.pmax == 0.55 and f16._rebuild[1]['pmax'] == 0.55
    monkeypatch.setattr(ffbp2, '_DEFAULT_PLANS', {cls: 0.65})
    monkeypatch.setattr(ffbp2, '_COMMON_PLAN', 0.65)
    two = sim.simulate_brute(scene.col, np.array([[3.0, -2.0, 0.0], [-7.0, 4.0, 0.0]]), np.array([1.0, 0.5j]))
    img = f16(two.astype(np.complex64) * np.float32(1e36))     # (test_api's case) the image times its scale overflows
    assert 'formed again at float32' in f16.fallback and not np.isfinite(img).all()
    f32 = f16._f32
    assert f32.precision == 'float32' and f32.pmax == 0.55 and (f32.T, f32.levels) == (f16.T, f16.levels)
    assert ffbp2.plan_signature(f32._plan) == ffbp2.plan_signature(f16._plan)
    assert f16.plan['pmax'] == 0.55 and f16.plan['source'] in ('table', 'common')


# ------------------------------------------------------------------------------------------------ entry points

def test_form_cphd_and_process_cphd_take_pmax(spotlight, monkeypatch, passbands):
    """form_cphd (with and without autofocus, and on a grid, whose form_options keep it) and process_cphd give a
    number to the former and note the plan; 'auto' takes the table's entry."""
    out = fastsar.form_cphd(spotlight, backend='cpu', pmax=0.55)
    assert passbands and set(passbands) == {0.55}
    assert sum(n.startswith('plan: passband 0.55, 70 dB filters (cpu, ') and 'pmax given' in n
               for n in out['notes']) == 1, out['notes']
    del passbands[:]
    a = fastsar.form_cphd(spotlight, backend='cpu', autofocus=True, pmax=0.55)
    assert passbands == [0.55] and sum(n.startswith('plan: passband 0.55') for n in a['notes']) == 1
    del passbands[:]
    g = fastsar.form_cphd(spotlight, backend='cpu', grid=stack.ground_grid((LAT, LON, H0), 30.0, 0.5), pmax=0.55)
    assert set(passbands) == {0.55} and g['form_options']['pmax'] == 0.55
    del passbands[:]
    p = fastsar.process_cphd(spotlight, backend='cpu', pmax=0.55)
    assert set(passbands) == {0.55} and sum(n.startswith('plan: passband 0.55') for n in p['notes']) == 1
    monkeypatch.setattr(ffbp2, '_DEFAULT_PLANS', {api._device_class('cpu'): 0.45})
    del passbands[:]
    d = fastsar.form_cphd(spotlight, backend='cpu')
    assert passbands[0] == 0.45 and set(passbands) <= {0.45, 0.4}
    assert sum(n.startswith('plan: passband 0.45') and 'default of this device class' in n for n in d['notes']) == 1


def test_process_stack_takes_pmax(spotlight, passbands):
    grid = stack.ground_grid((LAT, LON, H0), 30.0, 0.5)
    o = fastsar.process_stack([spotlight, spotlight], grid=grid, backend='cpu', register=None, pmax=0.55)
    assert passbands and set(passbands) == {0.55}
    for k in range(2):
        assert sum(n.startswith('plan: passband 0.55') for n in o['inputs'][k]['notes']) == 1, o['inputs'][k]['notes']


def test_form_mosaic_and_moving_beams_take_pmax(scene, monkeypatch, passbands, tmp_path):
    """form_mosaic gives the number to every patch's former and records each patch's plan in info; form_cphd's
    moving beam (a mosaic) passes it on and notes the patches' plan."""
    c = scene.col
    e1, e2 = np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    fx = dict(S=scene.S, fmin=c.fmin, df=c.df, ref=np.linalg.norm(c.ant, axis=1))
    info = []
    patches.form_mosaic(fx, c.ant, -16.0 * e1 - 16.0 * e2, 64, 64, 0.5, 0.5, e1, e2, patch=(32, 32), backend='cpu',
                        pmax=0.55, info=info)
    assert len(info) == 4 and set(passbands) == {0.55}
    assert all(q['plan'] == dict(pmax=0.55, atten=70.0, device_class=api._device_class('cpu'), source='explicit')
               for q in info)
    monkeypatch.setattr(ffbp2, '_DEFAULT_PLANS', {api._device_class('cpu'): 0.45})
    info, passbands[:] = [], []
    patches.form_mosaic(fx, c.ant, -16.0 * e1 - 16.0 * e2, 64, 64, 0.5, 0.5, e1, e2, patch=(32, 32), backend='cpu',
                        info=info)
    assert passbands[0] == 0.45 and all(q['plan'] == dict(pmax=0.45, atten=70.0, device_class=api._device_class('cpu'),
                                                         source='table') for q in info)
    # a moving beam through form_cphd (the scene reference point follows the antenna)
    col = sim.make_collect(res=0.5, scene=60.0, r0=6e3, graze_deg=35.0)
    srp = np.zeros_like(col.ant)
    srp[:, 1] = col.ant[:, 1]
    tg = np.array([[0.0, 0.0, 0.0], [8.0, -6.0, 0.0]])
    dr = np.linalg.norm(tg[None] - col.ant[:, None], axis=-1) - np.linalg.norm(srp - col.ant, axis=1)[:, None]
    S = np.exp(-4j * np.pi / sim.C * col.freqs[None, :, None] * dr[:, None, :]).sum(-1).astype(np.complex64)
    path = str(tmp_path / 'strip.cphd')
    sim.write_cphd(path, col, S, LAT, LON, H0, heading=30.0, srp=srp)
    passbands[:] = []
    o = fastsar.form_cphd(path, backend='cpu', grid=stack.ground_grid((LAT, LON, H0), 30.0, 0.5, azimuth=120.0),
                          pmax=0.55)
    assert o['mode'] == 'moving' and passbands and set(passbands) == {0.55}
    assert sum(n.startswith('plan of every patch: passband 0.55, 70 dB filters') for n in o['notes']) == 1, o['notes']
    # 'auto': a moving beam's patches apply the azimuth window in their final stage, so they keep 0.5.0's plan
    info = []
    w = fastsar.form_cphd(path, backend='cpu', grid=stack.ground_grid((LAT, LON, H0), 30.0, 0.5, azimuth=120.0),
                          info=info)
    assert info and all(q['plan']['source'] == 'weighted' and q['plan']['pmax'] == 0.4 for q in info)
    assert sum(n.startswith('plan of every patch: passband 0.4, 70 dB filters') and 'aperture weight' in n
               for n in w['notes']) == 1, w['notes']
    # on jax with a window that steps at the band's edge, the patch's own pulse plan (form_mosaic's make_plan) is
    # made with the passband the padded former takes (a number given: that number)
    passbands[:] = []
    j = fastsar.form_cphd(path, backend='jax', grid=stack.ground_grid((LAT, LON, H0), 30.0, 0.5, azimuth=120.0),
                          azimuth_window='taylor', pmax=0.55)
    assert j['mode'] == 'moving' and len(passbands) >= 2 and set(passbands) == {0.55}, passbands


def test_pmax_must_be_auto_or_a_passband(scene, tmp_path):
    """A pmax that is neither 'auto' nor a number between 0 and 1 raises a ValueError that says so, before any
    device work or file read."""
    bad = ('fast', None, True, 0, 0.0, 1, 1.0, -0.2, float('nan'), float('inf'), [0.4], '0.4')
    for v in bad:
        with pytest.raises(ValueError, match="pmax must be 'auto' or a passband fraction between 0 and 1"):
            fastsar.ImageFormer(*scene.args, **GRID, backend='cpu', pmax=v)
    missing = str(tmp_path / 'absent.cphd')
    calls = (lambda v: fastsar.form_image(scene.S, *scene.args[:3], **GRID, backend='cpu', pmax=v),
             lambda v: fastsar.form_cphd(missing, pmax=v),
             lambda v: fastsar.process_cphd(missing, pmax=v),
             lambda v: fastsar.process_stack([missing, missing], pmax=v),
             lambda v: patches.form_mosaic({}, np.zeros((2, 3)), (0.0, 0.0, 0.0), 8, 8, 1.0, 1.0, pmax=v))
    for call in calls:
        for v in ('fast', 1.5):
            with pytest.raises(ValueError, match="pmax must be 'auto' or a passband fraction"):
                call(v)
