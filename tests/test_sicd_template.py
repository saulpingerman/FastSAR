"""products.write_sicd with a template: the file says of the pixels what holds for the image given, and not what the template
says of its own (a vendor's calibration, spectrum, weighting, valid area, processing)."""
import warnings

import numpy as np
import pytest

from fastsar import _nitf, _sicdxml, io, products, sim, tops
import fastsar

LAT, LON = 35.0, -106.0
CAL = dict(noise_db=-20.0, rcs=[[2.0]], sigma0=[[3.0]], beta0=[[4.0]], gamma0=[[5.0]])


@pytest.fixture(scope='module')
def vendor(tmp_path_factory):
    """A form_cphd image, and a template of its grid dressed as a vendor's: calibration, spectrum, weighting, steps."""
    d = tmp_path_factory.mktemp('template')
    col = sim.make_collect(res=0.5, scene=60.0, r0=15e3)
    p = str(d / 'c.cphd')
    sim.write_cphd(p, col, sim.simulate(col, np.array([[3.0, 4.0, 0.0]]), np.ones(1)), LAT, LON)
    out = fastsar.form_cphd(p, backend='cpu')
    sm, a = products.sicd_meta(out)
    el, poly = _sicdxml.el, _sicdxml.poly
    _sicdxml.insert(sm.element, _sicdxml.radiometric(CAL))
    for ax in ('Row', 'Col'):
        e = sm.element.find('Grid').find(ax)
        _sicdxml.insert(e, poly('DeltaKCOAPoly', [[0.01, 1e-5]]))
        _sicdxml.insert(e, el('WgtType', [el('WindowName', 'TAYLOR')]))
    sm.element.find('ImageFormation').append(el('Processing', [el('Type', 'vendor step'), el('Applied', 'true')]))
    sm.ImageFormation.AzAutofocus = 'GLOBAL'
    sm.ImageFormation.ImageBeamComp = 'SV'
    sm.ImageCreation.Application = 'a vendor'
    _sicdxml.valid_data(sm, np.array([[5, 5], [5, 50], [50, 50], [50, 5]]))
    return dict(dir=d, sm=sm, a=a)


def _text(sm, path):
    e = sm.element.find(path)
    return None if e is None else e.text


def test_what_the_template_says_of_its_pixels_is_left_out(vendor):
    p = str(vendor['dir'] / 'o.nitf')
    with pytest.warns(fastsar.FastSARWarning, match="radiometric='template'") as got:
        products.write_sicd(p, 7.0 * vendor['a'], vendor['sm'], transpose=False)
    assert len(got) == 1
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        products.write_sicd(p, 7.0 * vendor['a'], vendor['sm'], transpose=False, radiometric=None)          # said, so silent
    px, w = io.read_sicd(p)
    np.testing.assert_array_equal(px, (7.0 * vendor['a']).astype(np.complex64))
    for gone in ('Radiometric', 'Grid/Row/DeltaKCOAPoly', 'Grid/Col/DeltaKCOAPoly', 'Grid/Row/WgtType', 'Grid/Col/WgtType',
                 'ImageFormation/Processing', 'ImageData/ValidData', 'GeoData/ValidData', 'PFA', 'RMA', 'RgAzComp'):
        assert vendor['sm'].element.find(gone) is not None or gone in ('PFA', 'RMA', 'RgAzComp')      # the template's is not touched
        assert w.element.find(gone) is None, gone
    for ax in ('Row', 'Col'):
        g = getattr(w.Grid, ax)
        assert float(g.DeltaK1) == -0.5 / float(g.SS) and float(g.DeltaK2) == 0.5 / float(g.SS)
    assert _text(w, 'ImageFormation/AzAutofocus') == _text(w, 'ImageFormation/ImageBeamComp') == 'NO'
    assert _text(w, 'ImageCreation/Application').startswith('FastSAR')
    for kept in ('CollectionInfo', 'Timeline', 'Position', 'RadarCollection', 'SCPCOA', 'GeoData/SCP', 'Grid/TimeCOAPoly',
                 'Grid/Row/UVectECF', 'Grid/Row/ImpRespBW', 'Grid/Col/KCtr', 'ImageFormation/TxFrequencyProc'):
        a, b = ([x.text for x in s.element.find(kept).iter()] for s in (vendor['sm'], w))
        assert a == b, kept


def test_a_calibration_of_the_callers(vendor):
    p = str(vendor['dir'] / 'c.nitf')
    own = dict(CAL, sigma0=[[30.0]])
    for arg, want in ((own, 30.0), ('template', 3.0)):
        products.write_sicd(p, vendor['a'], vendor['sm'], transpose=False, radiometric=arg)
        assert float(np.ravel(io.read_sicd(p)[1].Radiometric.SigmaZeroSFPoly.get_array())[0]) == want
    with pytest.raises(ValueError, match='radiometric'):
        products.write_sicd(p, vendor['a'], vendor['sm'], radiometric=True)
    with pytest.raises(ValueError, match='radiometric'):
        products.write_sicd(p, dict(image=vendor['a']), radiometric=own)


def test_the_valid_area_is_the_images_own(vendor):
    a = vendor['a'].copy()
    a[:20] = 0
    p = str(vendor['dir'] / 'z.nitf')
    products.write_sicd(p, a, vendor['sm'], transpose=False, radiometric=None)
    v = io.read_sicd(p)[1].element.find('ImageData/ValidData')
    assert min(int(r.text) for r in v.iter('Row')) == 20
