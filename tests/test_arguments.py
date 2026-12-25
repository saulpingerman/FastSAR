"""Arguments a first user gets wrong: a name where True or False is meant, None for a choice, a file kind that is not written, a height or
an image that does not fit; each is refused or named, not taken for something else."""
import os
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import fastsar
from fastsar import autofocus, patches, scansar, sentinel1, sim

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


WRONG = ['uniform', 'none', 'taylor', 'hann', None, 1, 0, 0.75]


@pytest.mark.parametrize('value', WRONG, ids=repr)
def test_window_is_true_or_false(spot, value):
    """window='uniform' or 'none' counted as True and gave the Taylor window in silence. In every function whose window is a switch, a value
    that is not True or False (NumPy's too) is a TypeError that says what each does."""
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


def test_window_true_and_false_and_numpys(spot):
    kw = dict(GRID, backend='cpu')
    on, off = (fastsar.form_image(spot.S, *spot.args, **kw, window=v) for v in (True, False))
    assert np.array_equal(on, fastsar.form_image(spot.S, *spot.args, **kw)) and not np.array_equal(on, off)
    assert np.array_equal(on, fastsar.form_image(spot.S, *spot.args, **kw, window=np.True_))
    assert np.array_equal(off, fastsar.form_image(spot.S, *spot.args, **kw, window=np.bool_(False)))
    assert fastsar.form_cphd(spot.path, backend='cpu', window=np.False_)['window'] is None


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
    for value in ('none', 'quadratic', None, 0):
        with pytest.raises(TypeError, match=r'autofocus must be True \(phase gradient autofocus\) or False \(none'):
            fastsar.form_cphd('not read', autofocus=value)
    assert fastsar.form_cphd(spot.path, autofocus=np.True_, **kw)['phase_error'] is not None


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
