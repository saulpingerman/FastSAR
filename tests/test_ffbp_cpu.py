"""The C++ (CPU) factorized image against the JAX dense image (float32, highest precision) on the simulated scene."""
import numpy as np
import pytest

from fastsar import sim, ffbp2, ffbp_cpu

pytestmark = pytest.mark.usefixtures('jax_cpu')


@pytest.fixture(scope='module')
def scene():
    rng = np.random.default_rng(1)
    col = sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    pos = np.stack([rng.uniform(-25, 25, 40), rng.uniform(-25, 25, 40), np.zeros(40)], 1)
    amp = rng.standard_normal(40) + 1j * rng.standard_normal(40)
    return col, sim.simulate_brute(col, pos, amp).astype(np.complex64)


# thresholds about 5 dB above the values measured when they were set (-86, -79 dB)
@pytest.mark.parametrize('nlev', [2, 3])
def test_cpu_vs_dense(scene, nlev):
    col, S = scene
    n = 128
    plan = ffbp2.make_plan(col, n, n, 0.5, 0.5, T=16, nlev=nlev, pmax=0.4)
    print('levels', [(l['P'], l['K'], l['Dk'], l['Dp'], l['C']) for l in plan['levels']])
    coll = ffbp2.collection_arrays(plan, col.ant)
    static = ffbp2.static_arrays('fp32', plan, 'dense')
    arrs = ffbp2.device_arrays('fp32', plan, coll, static)
    hre, him, scale = ffbp2.prepare('fp32', S)
    fn = ffbp2.make_ffbp('fp32', plan, 'dense', 1 << 24, 'direct')
    re, im = fn(hre, him, arrs)
    ref = (np.asarray(re) + 1j * np.asarray(im)) * scale
    form = ffbp_cpu.make_ffbp_cpu(plan, coll)
    img = form(S, ng=2)
    d = img - ref
    e = 10 * np.log10(np.sum(np.abs(d) ** 2) / np.sum(np.abs(ref) ** 2))
    print(f'nlev {nlev}: cpu vs dense float32: {e:.1f} dB, peak ratio {np.abs(img).max() / np.abs(ref).max():.4f}')
    assert not (e > -70 or abs(np.abs(img).max() / np.abs(ref).max() - 1) > 1e-3), f'nlev {nlev}: {e:.1f} dB'


def test_device_phases_float32():
    """The rotation phases the JAX and TPU program computes on its device in float32 (levels from HOST_LEVELS on)
    against the float64 ones of the CPU former, at orbital range with child tiles of 32 m: within 1e-4 rad (1.6e-5
    rad when the limit was set). Computed as k0c ddr in float32 (thousands of cycles), they were 6.4e-3 rad off at
    most here, which left a 2023 Umbra spotlight's TPU image at -59.9 dB of the CPU's (round 25b, P4)."""
    col = sim.make_collect(res=1.0, scene=2048.0, r0=600e3)
    n, sp = 2048, 1.0
    plan = ffbp2.make_plan(col, n, n, sp, sp, T=32, nlev=3, pmax=0.4, splits=[(4, 4)] * 3, e1=(0.0, 1.0, 0.0),
                           e2=(1.0, 0.0, 0.0))
    coll = ffbp2.collection_arrays(plan, col.ant)
    arrs = ffbp2.device_arrays('fp32', plan, coll, ffbp2.static_arrays('fp32', plan, 'conv'))
    fn = ffbp2.make_ffbp('fp32', plan, 'conv', 1 << 24, 'direct')
    i = ffbp2.HOST_LEVELS
    lv, cl = plan['levels'][i], coll['levels'][i]
    assert np.abs(lv['d']).max() > 40.0                                 # child offsets of tens of meters
    host = dict(u=cl['u'], r0=cl['r0'], d=np.asarray(lv['d'], np.float64))
    worst = 0.0
    for b in (0, lv['ref'].shape[0] // 3, lv['ref'].shape[0] - 1):    # parents at the center and the corners
        c0, sl = fn.stages['device_phases'](arrs['levels'][i], arrs['levels'][i]['ref'][b], lv)
        r0, s0 = ffbp_cpu._device_phases(host, lv['ref'][b][None], lv)
        e = np.asarray(c0, np.float64) - r0[0]
        worst = max(worst, float(np.abs(2 * np.pi * (e - np.round(e))).max()))
        assert np.abs(np.asarray(sl, np.float64) - s0[0]).max() < 1e-5   # cycles per frequency sample
    print(f'device phases against float64: {worst:.2e} rad at most')
    assert worst < 1e-4, worst
