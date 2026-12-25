"""Arguments a first user gets wrong: a name where True or False is meant, None for a choice, a file kind that is not written, a height or
an image that does not fit; each is refused or named, not taken for something else."""
import os
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import fastsar
from fastsar import autofocus, scansar, sim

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
