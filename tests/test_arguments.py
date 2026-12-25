"""Arguments a first user gets wrong: a name where True or False is meant, None for a choice, a file kind that is not written, a height or
an image that does not fit; each is refused or named, not taken for something else."""
import os
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import fastsar
from fastsar import autofocus, memory, patches, products, scansar, sentinel1, sim, stack

LAT, LON, H0 = 40.79, -77.86, 351.0
GRID = dict(nx=64, ny=64, spx=0.5, spy=0.5, e1=(0.0, 1.0, 0.0), e2=(1.0, 0.0, 0.0))


@pytest.fixture(scope='module')
def spot(tmp_path_factory):
    """A small spotlight, in memory and as a CPHD file."""
    c = sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    pts = np.array([[0.0, 0.0, 0.0], [10.0, -8.0, 0.0], [-12.0, 6.0, 0.0]])
    S = sim.simulate_brute(c, pts, np.ones(3)).astype(np.complex64)
    path = str(tmp_path_factory.mktemp('arguments') / 'spot_CPHD.cphd')
    sim.write_cphd(path, c, S, LAT, LON, H0, scene=40.0)
    return SimpleNamespace(col=c, S=S, path=path, args=(c.ant, c.fmin, c.df))


WRONG = ['uniform', 'none', 'taylor', 'hann', '', None, 2, 0.75, [True, False]]


@pytest.mark.parametrize('value', WRONG, ids=repr)
def test_window_is_true_or_false(spot, value):
    """window='uniform' or 'none' counted as True and gave the Taylor window in silence. In every function whose window is a switch, a value
    that is not True or False (NumPy's, 1 and 0 too) is a TypeError that says what each does."""
    points = np.zeros((1, 3))
    former = (*spot.args, spot.S.shape[1])
    calls = dict(form_image=lambda: fastsar.form_image(spot.S, *spot.args, **GRID, window=value),
                 bp=lambda: fastsar.form_image(spot.S, *spot.args, **GRID, algorithm='bp', window=value),
                 pfa=lambda: fastsar.form_image(spot.S, *spot.args, **GRID, algorithm='pfa', window=value),
                 ImageFormer=lambda: fastsar.ImageFormer(*former, **GRID, window=value),
                 ExactFormer=lambda: fastsar.ExactFormer(*former, **GRID, window=value),
                 backproject=lambda: fastsar.backproject(spot.S, *spot.args, points, window=value),
                 autofocus=lambda: autofocus.autofocus(spot.S, *spot.args, **GRID, window=value),
                 form_cphd=lambda: fastsar.form_cphd(spot.path, window=value),
                 form_scansar=lambda: fastsar.form_scansar('no such product', window=value),
                 burst_power=lambda: scansar.burst_power(dict(S=spot.S), {}, points, window=value))
    for name, call in calls.items():
        with pytest.raises(TypeError, match=r'window must be True \(.*Taylor window.*\) or False \(') as e:
            call()
        assert repr(value) in str(e.value), name


def test_window_true_and_false_numpys_and_1_and_0(spot):
    kw = dict(GRID, backend='cpu')
    on, off = (fastsar.form_image(spot.S, *spot.args, **kw, window=v) for v in (True, False))
    assert np.array_equal(on, fastsar.form_image(spot.S, *spot.args, **kw)) and not np.array_equal(on, off)
    for yes, no in ((np.True_, np.False_), (1, 0), (np.int64(1), np.int64(0))):
        assert np.array_equal(on, fastsar.form_image(spot.S, *spot.args, **kw, window=yes))
        assert np.array_equal(off, fastsar.form_image(spot.S, *spot.args, **kw, window=no))
        assert fastsar.form_cphd(spot.path, backend='cpu', window=no)['window'] is None


def test_autofocus_names_its_choices(spot):
    """process_cphd: 'auto' is the default and 'quadratic'; None, which meant that while it means "none applied" in the product, is refused
    with the value for either. form_cphd's autofocus is a switch: 'none' ran it."""
    kw = dict(backend='cpu')
    auto, quad, default = (fastsar.process_cphd(spot.path, **a, **kw) for a in (dict(autofocus='auto'), dict(autofocus='quadratic'), {}))
    assert auto['autofocus_info']['mode'] == quad['autofocus_info']['mode'] == default['autofocus_info']['mode'] == 'quadratic'
    assert np.array_equal(auto['image'], quad['image']) and np.array_equal(auto['image'], default['image'])
    assert fastsar.process_cphd(spot.path, autofocus=False, **kw)['autofocus_info'] is None
    with pytest.raises(ValueError, match=r"autofocus must be 'auto' .*'quadratic'.* or False \(none\), not None"):
        fastsar.process_cphd('not read', autofocus=None)
    with pytest.raises(ValueError, match="autofocus must be one of 'auto', False, 'quadratic'"):
        fastsar.process_cphd('not read', autofocus='none')
    for value in ('none', 'quadratic', None, 2):
        with pytest.raises(TypeError, match=r'autofocus must be True \(phase gradient autofocus\) or False \(none'):
            fastsar.form_cphd('not read', autofocus=value)
    for yes, no in ((np.True_, np.False_), (1, 0)):
        assert fastsar.form_cphd(spot.path, autofocus=yes, **kw)['phase_error'] is not None
        assert fastsar.form_cphd(spot.path, autofocus=no, **kw)['phase_error'] is None


@pytest.mark.parametrize('name', ['x.tif', 'x.TIFF', 'x.png', 'x.jpg', 'x.jpeg'])
@pytest.mark.parametrize('product', ['sicd', 'sidd'])
def test_process_cphd_writes_no_geotiff_or_picture(name, product, tmp_path):
    """A NITF file came out under these names. Refused before the collection is read, with the calls that write the file asked for."""
    with pytest.raises(ValueError, match=r'process_cphd writes a SICD or a SIDD, a NITF file.*write_geotiff.*quicklook'):
        fastsar.process_cphd('not read', tmp_path / name, product=product)
    assert not (tmp_path / name).exists()


def test_other_output_names_are_the_callers(spot, tmp_path):
    for name in ('a.nitf', 'b.ntf', 'c.sicd', 'd'):
        fastsar.process_cphd(spot.path, tmp_path / name, autofocus=False, backend='cpu')
        assert open(tmp_path / name, 'rb').read(4) == b'NITF'


def test_mosaics_take_the_backend_form_image_takes(spot, monkeypatch):
    """patches.form_mosaic and form_stripmap without a backend resolve 'auto' (they took the CPU beside a GPU)."""
    from fastsar import api
    asked = []
    real = api._backend
    monkeypatch.setattr(api, '_backend', lambda b: asked.append(b) or real('cpu'))
    fx = dict(S=spot.S, fmin=spot.col.fmin, df=spot.col.df, ref=np.linalg.norm(spot.col.ant, axis=1))
    a = patches.form_mosaic(fx, spot.col.ant, (-16.0, -16.0, 0.0), 64, 64, 0.5, 0.5, patch=(64, 64))
    assert asked[0] == 'auto'
    assert np.array_equal(a, patches.form_mosaic(fx, spot.col.ant, (-16.0, -16.0, 0.0), 64, 64, 0.5, 0.5, patch=(64, 64), backend='cpu'))
    asked.clear()
    from fastsar import stripmap
    p = stripmap.make_params(na=256)
    patches.form_stripmap(stripmap.simulate(p, [[0.0, p.r0]]), p, rows=(96, 160))
    assert asked[0] == 'auto'


def test_polarization_is_spelled_one_way():
    aux = dict(gain={('IW1', 'VV'): 2.0, ('IW2', 'VV'): 2.0})
    assert sentinel1.beam_gain(aux, 'IW1', polarization='VV') == sentinel1.beam_gain(aux, 'IW1', 'VV')
    with pytest.raises(TypeError, match='polarisation'):
        sentinel1.beam_gain(aux, 'IW1', polarisation='VV')
    with pytest.raises(TypeError, match='polarisation'):
        sentinel1.range_gain({}, np.zeros((1, 3)), {}, {}, polarisation='VV')


def _machine(monkeypatch, total, free):
    monkeypatch.setattr(memory, 'host_total', lambda: total)
    monkeypatch.setattr(memory, 'host_available', lambda: free)


def test_an_image_larger_than_the_memory(spot, monkeypatch):
    """100,000 x 100,000 pixels (80 GB): form_image began, and the process was killed when the machine ran out. A MemoryError with both
    numbers before any plan is made, in the factorized, the exact and the polar-format path and in a mosaic."""
    _machine(monkeypatch, 64e9, 60e9)
    big = dict(GRID, nx=100_000, ny=100_000, spx=1e-3, spy=1e-3)
    fx = dict(S=spot.S, fmin=spot.col.fmin, df=spot.col.df, ref=np.linalg.norm(spot.col.ant, axis=1))
    for call in (lambda: fastsar.form_image(spot.S, *spot.args, **big), lambda: fastsar.form_image(spot.S, *spot.args, **big, algorithm='bp'),
                 lambda: fastsar.form_image(spot.S, *spot.args, **big, algorithm='pfa'),
                 lambda: fastsar.ImageFormer(*spot.args, spot.S.shape[1], **big),
                 lambda: patches.form_mosaic(fx, spot.col.ant, (0.0, 0.0, 0.0), 100_000, 100_000, 1e-3, 1e-3)):
        with pytest.raises(MemoryError, match=r'100000 x 100000 pixel image takes 80.0 GB.* has 64.0 GB of memory.*form_cphd\(grid=\)'):
            call()


def test_an_image_larger_than_the_free_memory_warns(monkeypatch):
    _machine(monkeypatch, 64e9, 4e9)
    with pytest.warns(fastsar.MemoryWarning, match=r'30000 x 30000 pixel image takes 7.2 GB and 4.0 GB of host memory is free'):
        memory.check_image(30_000, 30_000)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        memory.check_image(20_000, 20_000)
        memory.check_image(4000, 4000)


def test_the_memory_of_the_machine(monkeypatch):
    """host_total is the machine's memory, or the least limit of the control groups the process runs under, usage aside."""
    phys = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    monkeypatch.setattr(memory, '_cgroup_available', lambda limit=False: None)
    assert memory.host_total() == phys
    monkeypatch.setattr(memory, '_cgroup_available', lambda limit=False: 2 ** 30 if limit else 2 ** 20)
    assert memory.host_total() == 2 ** 30


def test_a_grid_off_the_scene_warns(spot, tmp_path):
    """The image is all zero, and so was the SICD written from it, with a line in the notes alone."""
    off = stack.ground_grid((LAT + 0.05, LON, H0), 40.0, 0.5)
    for call in (lambda: fastsar.form_cphd(spot.path, grid=off, backend='cpu'),
                 lambda: fastsar.form_cphd(spot.path, height=H0 + 2000.0, backend='cpu'),
                 lambda: fastsar.process_cphd(spot.path, tmp_path / 'off.nitf', grid=off, backend='cpu')):
        with pytest.warns(fastsar.FastSARWarning, match='the grid misses the scene.*all zero.*height'):
            out = call()
        assert not out['image'].any() and out['range_window']['held'] == 0
    with warnings.catch_warnings():
        warnings.simplefilter('error', fastsar.FastSARWarning)
        assert fastsar.form_cphd(spot.path, backend='cpu')['image'].any()


def test_a_coarse_spacing_is_noted(spot):
    """form_cphd(spacing=) says that the image is aliased, as process_cphd does; a spacing the band allows is not noted."""
    aliased = lambda **kw: [n for n in fastsar.form_cphd(spot.path, backend='cpu', **kw)['notes'] if 'the image is aliased' in n]
    for sp in (0.7, (0.45, 0.7), (0.7, 0.45)):
        note, = aliased(spacing=sp)
        assert note.startswith('spacing 0.') and 'coarser than the band of the data allows' in note
    out = fastsar.form_cphd(spot.path, backend='cpu', spacing=0.45)
    assert not aliased(spacing=0.45) and not aliased() and all(0.45 * b < 1 for b in out['bandwidth'])


def test_frequencies_in_ghz_warn(spot):
    ant, fmin, df = spot.args
    for f in (1e-9, 1e-6):                                          # GHz, MHz
        for call in (lambda: fastsar.form_image(spot.S, ant, fmin * f, df * f, **GRID, backend='cpu'),
                     lambda: fastsar.form_image(spot.S, ant, fmin * f, df * f, **GRID, backend='cpu', algorithm='bp'),
                     lambda: fastsar.backproject(spot.S, ant, fmin * f, df * f, np.zeros((1, 3)), backend='cpu')):
            with pytest.warns(fastsar.FastSARWarning, match=r'the band runs from .* Hz: fmin and df are in Hz \(9.6 GHz is 9.6e9\)'):
                call()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fastsar.backproject(spot.S, ant, fmin, df, np.zeros((1, 3)), backend='cpu')


def test_an_autofocus_that_is_not_applied_is_noted(spot):
    out = fastsar.process_cphd(spot.path, backend='cpu')
    info = out['autofocus_info']
    said = [n for n in out['notes'] if n.startswith('autofocus: ')]
    assert (out['autofocus'] is None) == (not info['applied']) and bool(said) == (not info['applied'])
    small = fastsar.process_cphd(spot.path, backend='cpu', extent=(12.0, 12.0))                # an estimate a few pixels cannot give
    assert small['autofocus'] is None and sum('autofocus' in n for n in small['notes']) == 1


def test_messages_that_name_the_mistake(spot, monkeypatch, tmp_path):
    img = np.ones((8, 6), np.complex64)
    for bad in ((0, 2), (2, 0), (-1, 1), (1.5, 1), (9, 1), (1, 7)):
        with pytest.raises(ValueError, match='la and lr must be whole numbers of looks from 1'):
            products.multilook(img, *bad)
    assert products.multilook(img, 2.0, np.int64(3)).shape == (4, 2)
    for wrong in (img, str(tmp_path / 'x.nitf')):
        with pytest.raises(TypeError, match=r'product dict of form_cphd or process_cphd.*write_sicd\(path, out\)'):
            products.write_sicd(str(tmp_path / 'x.nitf'), wrong)
    monkeypatch.setitem(__import__('sys').modules, 'finufft', None)
    with pytest.raises(ImportError, match='pip install finufft.*simulate_brute'):
        sim.simulate(spot.col, np.zeros((1, 3)), np.ones(1))
