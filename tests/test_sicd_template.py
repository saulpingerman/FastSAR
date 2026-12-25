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
    return dict(dir=d, sm=sm, a=a, out=out)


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
    for gone in ('Radiometric', 'Grid/Row/WgtType', 'Grid/Col/WgtType',
                 'ImageFormation/Processing', 'ImageData/ValidData', 'GeoData/ValidData', 'PFA', 'RMA', 'RgAzComp'):
        assert vendor['sm'].element.find(gone) is not None or gone in ('PFA', 'RMA', 'RgAzComp')      # the template's is not touched
        assert w.element.find(gone) is None, gone
    # the place of the spectrum is the image's own: sicd_meta's of the same image, and where the pixels' spectrum lies
    own = products.sicd_meta(vendor['out'])[0]
    for k, ax in enumerate(('Row', 'Col')):
        g, o = getattr(w.Grid, ax), getattr(own.Grid, ax)
        ss = float(g.SS)
        c = float(np.ravel(g.DeltaKCOAPoly.get_array())[0])
        assert abs((c - float(np.ravel(o.DeltaKCOAPoly.get_array())[0]) + 0.5 / ss) % (1 / ss) - 0.5 / ss) < 0.02 / ss
        f = np.fft.fft(vendor['a'], axis=k)
        p = (np.abs(f) ** 2).sum(1 - k)
        at = np.angle((p * np.exp(2j * np.pi * np.fft.fftfreq(len(p)))).sum()) / (2 * np.pi)          # cycles a pixel
        assert abs((-float(g.Sgn) * c * ss - at + 0.5) % 1 - 0.5) < 0.03, (ax, c * ss, at)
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


def test_a_template_that_is_a_chip(vendor):
    """A chip of a larger image (FirstRow, FirstCol): the corners and the valid area lie where the same pixels lie in the whole."""
    whole = str(vendor['dir'] / 'w.nitf')
    chip = str(vendor['dir'] / 'k.nitf')
    a = vendor['a'].copy()
    r0, c0, n, m = 20, 30, 60, 50
    a[:r0 + 6], a[r0 + n - 4:] = 0, 0
    a[:, :c0], a[:, c0 + m:] = 0, 0
    products.write_sicd(whole, a, vendor['sm'], transpose=False, radiometric=None)
    t = vendor['sm'].copy()
    t.ImageData.NumRows, t.ImageData.NumCols, t.ImageData.FirstRow, t.ImageData.FirstCol = n, m, r0, c0
    t.GeoData.ImageCorners = None
    products.write_sicd(chip, a[r0:r0 + n, c0:c0 + m], t, transpose=False, radiometric=None)
    w, k = io.read_sicd(whole)[1], io.read_sicd(chip)[1]
    v = lambda s, p, *q: np.array([[float(e.find(x).text) for x in q] for e in s.element.find(p)])
    np.testing.assert_array_equal(v(w, 'ImageData/ValidData', 'Row', 'Col'), v(k, 'ImageData/ValidData', 'Row', 'Col'))
    np.testing.assert_allclose(v(w, 'GeoData/ValidData', 'Lat', 'Lon'), v(k, 'GeoData/ValidData', 'Lat', 'Lon'), atol=1e-9)
    want = _sicdxml._geodetic(_sicdxml.image_to_ground(w, np.array([[r0, c0], [r0, c0 + m - 1], [r0 + n - 1, c0 + m - 1], [r0 + n - 1, c0]], float)))
    np.testing.assert_allclose(k.GeoData.ImageCorners.get_array(), np.asarray(want)[:, :2], atol=1e-9)


@pytest.mark.needs('sarkit')
def test_sarkit_accepts_the_place_of_the_spectrum(vendor):
    import lxml.etree
    from sarkit.verification import SicdConsistency
    for first in ((0, 0), (300, 700), (30000, 70000)):
        t = vendor['sm'].copy()
        t.ImageData.FirstRow, t.ImageData.FirstCol = first
        t.ImageData.FullImage.NumRows, t.ImageData.FullImage.NumCols = (n + 2 * f for n, f in zip(vendor['a'].shape, first))
        t.ImageData.SCPPixel.Row = int(t.ImageData.SCPPixel.Row) + first[0]
        t.ImageData.SCPPixel.Col = int(t.ImageData.SCPPixel.Col) + first[1]
        t.GeoData.ImageCorners = None
        w = products.write_sicd(str(vendor['dir'] / 's.nitf'), vendor['a'], t, transpose=False, radiometric=None)
        con = SicdConsistency(sicd_xml=lxml.etree.ElementTree(lxml.etree.fromstring(w.to_xml_bytes())))
        con.check()
        bad = [f for f in con.failures() if any(q in f for q in ('deltak', 'corner', 'valid'))]
        assert not bad, bad
        v = w.ImageData.ValidData                           # a chip is valid over the chip, not over the full image
        n0, n1 = vendor['a'].shape
        assert first == (0, 0) or [tuple(p) for p in v.get_array().tolist()] == [
            (first[0] + i, first[1] + j) for i, j in ((0, 0), (0, n1 - 1), (n0 - 1, n1 - 1), (n0 - 1, 0))]
