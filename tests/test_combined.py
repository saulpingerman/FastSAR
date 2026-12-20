"""Features that meet in one call, each of which has a module of its own:

(a) A time-of-arrival (TOA) file under the range window of the samples (test_toa.py, test_range_window.py). A TOA
    vector is the delays it holds, SC0 on, so the period its frequencies repeat lies where SC0 puts it and not
    about the scene reference point: a vector from 70 m before the reference point's echo to 212 m after it holds
    a target 180 m beyond the reference point, which a period of 282 m taken about the reference point would
    leave out and show again 102 m before it. form_cphd of a spotlight and of a moving beam.
(b) A band in the middle of a wider sample array (the layout of ICEYE's files, test_cphd.py) written as a TOA
    file: the reader's rule for a band off its grid has nothing to correct, and the images are the FX file's.
(c) Slant-plane products, filled or not (test_process.py), of a squinted collection whose samples hold less slant
    range than its area spans: the part beyond the period stays empty in every product, through the autofocus and
    the resamplings, and the targets stay where sarpy's projection of the product puts them.
(d) backend='auto' (test_quicklook.py, test_pfa_paths.py) on a TOA file: the rule counts the frequency samples of
    the cut, the FX file's, on a GPU host and on a TPU host.
(e) A ScanSAR burst (test_raw.py) under backproject's beam window (test_sentinel1_tops.py) with a beam that does
    not move: the plain image on the points every pulse's band holds, nothing where no pulse's does.
(f) The collection dispatcher on the burst modes and on a TOA file.

Simulated data throughout."""
import dataclasses
import os
import re
import warnings

import numpy as np
import pytest

import fastsar
from fastsar import _cphdxml, io, quick, scansar, sim
from fastsar.bp import backproject

C = 299792458.0
LAT, LON = 35.0, -106.0
ROUNDING_DB = -110.0            # two float32 images of one collection through different float32 operations


def peak_db(a, b):
    """The largest difference of two arrays against the largest value of the first, dB."""
    a, b = np.asarray(a).astype(np.complex128), np.asarray(b).astype(np.complex128)
    return 20 * np.log10(np.abs(a - b).max() / np.abs(a).max() + 1e-300)


def rewrite(src, dst, xml=None, pvp=None, signal=None):
    """The file src written again as dst with its XML passed through xml(bytes), its per-vector parameters through
    pvp(array) and its samples (as stored) through signal(array)."""
    r = _cphdxml.open_cphd(src)
    x = r.cphd_details.get_cphd_bytes()
    v = r.read_pvp_array(0)
    m = r.signal_map(0)
    s = m[..., 0].astype(np.float64) + 1j * m[..., 1]
    _cphdxml.write_cphd(dst, x if xml is None else xml(x), [v if pvp is None else pvp(v)],
                        [s if signal is None else signal(s)])
    return dst


def odd(col):
    """The collection with an odd number of frequency samples: the band's center on one of them, so that a TOA
    file's frequencies are the FX file's."""
    return col if col.K % 2 else sim.Collect(fmin=col.fmin, df=col.df, K=col.K - 1, ant=col.ant, res=col.res)


def along_range(col, dr, cross):
    """Ground points whose slant range from the mid-aperture antenna exceeds the scene center's by dr [n] (m), cross
    [n] m across the line of sight, in the simulator's frame."""
    mid = col.ant[col.Np // 2]
    r0, h, g0 = np.linalg.norm(mid), mid[2], np.hypot(mid[0], mid[1])
    los = -mid[:2] / g0
    perp = np.array([-los[1], los[0]])
    g = np.sqrt((r0 + np.asarray(dr, np.float64)) ** 2 - h ** 2) - g0
    return np.concatenate([g[:, None] * los + np.asarray(cross, np.float64)[:, None] * perp, np.zeros((len(g), 1))], 1)


# ------------------------------------------------------------------- (a) a TOA file under the range window

DR = np.array([0.0, 60.0, 180.0, -25.0])            # m of slant range from the scene center
AMP = np.array([1.0, 0.8, 1.1, 0.7])


def swath_files(d, moving):
    """A 0.5 m collection at 20 km whose frequency step holds 707 m of slant range, as an FX file and as the TOA
    file of a producer whose swath is not centered on the reference point: 706 of the 1,768 delay samples of the
    whole period, from 70 m before the reference point's echo to 212 m after it. moving: the scene reference
    point moves 60 m along the track over the pulses (a moving beam, formed as a mosaic)."""
    col = odd(sim.make_collect(res=0.5, scene=400.0, r0=20e3, graze_deg=35.0))
    tg = along_range(col, DR, [0.0, 8.0, -6.0, -10.0])
    S = sim.simulate_brute(col, tg, AMP)
    kw = dict(scene=300.0)
    if moving:
        kw['srp'] = np.zeros_like(col.ant)
        kw['srp'][:, 1] = np.linspace(-30.0, 30.0, col.Np)
    fx, whole = os.path.join(d, 'fx.cphd'), os.path.join(d, 'toa.cphd')
    sim.write_cphd(fx, col, S, LAT, LON, **kw)
    sim.write_cphd(whole, col, S, LAT, LON, domain='TOA', **kw)
    r = _cphdxml.open_cphd(whole)
    N = int(r.cphd_meta.Data.Channels[0].NumSamples)
    v = r.read_pvp_array(0)
    scss = float(v['SCSS'][0])
    zero = int(round(-float(v['SC0'][0]) / scss))                  # the sample at zero delay
    n = 2 * int(0.2 * N)
    before = n // 4                                                 # samples kept before the one at zero delay
    lo, hi = (-before - 0.5) * scss * C / 2, (n - before - 0.5) * scss * C / 2      # the delays held, m one way

    def pvp(v):
        v = v.copy()
        v['SC0'] = -before * v['SCSS']
        v['TOA1'], v['TOA2'] = 0.9 * lo * 2 / C, 0.9 * hi * 2 / C
        return v
    cut = rewrite(whole, os.path.join(d, 'cut.cphd'), pvp=pvp, signal=lambda x: x[:, zero - before:zero - before + n],
                  xml=lambda x: re.sub(rb'<NumSamples>\d+</NumSamples>', b'<NumSamples>%d</NumSamples>' % n, x))
    return dict(fx=fx, toa=whole, cut=cut, col=col, tg=tg, lo=lo, hi=hi, period=n * scss * C / 2, n=n, scss=scss,
                before=before, far=float(along_range(col, [230.0], [0.0])[0, 0]))


@pytest.fixture(scope='module')
def swath(tmp_path_factory):
    return swath_files(str(tmp_path_factory.mktemp('swath')), False)


@pytest.fixture(scope='module')
def moving_swath(tmp_path_factory):
    return swath_files(str(tmp_path_factory.mktemp('moving_swath')), True)


def slant_offsets(out):
    """The slant range of every pixel from the mid-aperture antenna, less that pulse's reference range (m)."""
    img = out['image']
    i, j = np.arange(img.shape[0])[:, None], np.arange(img.shape[1])[None, :]
    x = out['origin'] + (i * out['spx'])[..., None] * out['e1'] + (j * out['spy'])[..., None] * out['e2']
    m = out['meta']
    k = len(m['ref']) // 2
    return np.linalg.norm(x - 0.5 * (m['tx'][k] + m['rcv'][k]), axis=-1) - m['ref'][k]


def box(out, s, point, half=4):
    """The largest amplitude within `half` pixels of a ground point (simulator frame)."""
    t = io.ecf_to_local(sim.to_ecf(np.atleast_2d(point), LAT, LON, 0.0, 0.0), out['meta'])[0]
    i, j = (int(round((t - out['origin']) @ e / sp)) for e, sp in ((out['e1'], out['spx']), (out['e2'], out['spy'])))
    assert half <= i < out['image'].shape[0] - half and half <= j < out['image'].shape[1] - half, (i, j)
    return float(np.abs(out['image'][i - half:i + half + 1, j - half:j + half + 1]).max())


def check_swath(out, ref, s, name, margin=1.0):
    """out: the image of the cut TOA file; ref: that of the FX file, which holds the whole scene, on the same grid."""
    lo, hi, period = s['lo'], s['hi'], s['period']
    assert out['image'].shape == ref['image'].shape
    rw = out['range_window']
    assert abs(rw['width'] - period) < 1e-6 and 0.3 < rw['held'] < 0.9, rw
    notes = [n for n in out['notes'] if 'range window' in n and 'left empty' in n]
    assert len(notes) == 1 and f'from {lo:+.0f} to {hi:+.0f} m of each pulse' in notes[0], out['notes']
    assert not any('range window' in n for n in ref['notes']) and ref['range_window']['held'] == 1.0
    # the image holds the delays the vectors hold and nothing else
    dr = slant_offsets(out)
    nz = out['image'] != 0
    assert (dr < lo - margin).any() and (dr > hi + margin).any()
    assert not nz[(dr < lo - margin) | (dr > hi + margin)].any()
    assert nz[(dr > lo + margin) & (dr < hi - margin)].mean() > 0.999
    # every target the vectors hold, the one beyond half a period from the reference point among them, as the FX
    # file has it; nothing where a period about the reference point would have shown that one again
    assert DR[2] > 0.5 * period and lo - margin > DR[2] - period > -0.5 * period
    for k, t in enumerate(s['tg']):
        a, b = box(out, s, t), box(ref, s, t)
        print(f'  {name}: target at {DR[k]:+.0f} m of slant range: {a / b:.4f} of the FX file\'s peak')
        assert abs(a / b - 1) < 0.02, (name, k, a, b)
    ghost = along_range(s['col'], [DR[2] - period], [-6.0])[0]
    assert box(out, s, ghost) == 0.0


def test_toa_vectors_place_the_range_window(swath):
    """The reader: the period is the vectors' span, its center their middle, wherever SC0 puts it; the delay window
    a TOA file states is not compared with it (the vectors are the delays they hold)."""
    s = swath
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        warnings.simplefilter('ignore', fastsar.ExperimentalWarning)    # (TOA files are experimental)
        col, meta = io.read_cphd(s['cut'], meta=True)
        _, whole = io.read_cphd(s['toa'], meta=True)
        _, fx = io.read_cphd(s['fx'], meta=True)
    assert meta['domain'] == 'TOA' and abs(meta['range_period'] - s['period']) < 1e-6
    assert abs(col['df'] - 1.0 / (s['n'] * s['scss'])) < 1e-6 * col['df']
    middle = 0.5 * C * (-s['before'] + 0.5 * (s['n'] - 1)) * s['scss']
    assert abs(middle - 0.5 * (s['lo'] + s['hi'])) < 1e-9 and middle > 0.2 * s['period']
    assert np.allclose(meta['range_window'] - meta['ref'], middle, atol=1e-6)
    # the whole period, the sample at zero delay in the middle of an even count: half a sample from the center
    assert np.allclose(whole['range_window'] - whole['ref'], -0.25 * C * s['scss'], atol=1e-6)
    assert np.allclose(fx['range_window'], fx['ref'], atol=1e-9)
    assert abs(fx['range_period'] - whole['range_period']) < 1e-6


@pytest.mark.parametrize('backend', ['cpu', 'jax', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_spotlight_of_a_toa_swath_off_the_reference_point(swath, backend, request):
    if backend == 'jax':
        request.getfixturevalue('jax_cpu')
    s = swath
    grid = dict(extent=(60.0, 2 * s['far']), spacing=(0.4, 0.4), aperture='full', window=False, axes='los')
    out = fastsar.form_cphd(s['cut'], backend=backend, **grid)
    ref = fastsar.form_cphd(s['fx'], backend=backend, **grid)
    assert out['mode'] == 'spotlight'
    check_swath(out, ref, s, backend)
    if backend != 'cpu':
        cpu = fastsar.form_cphd(s['cut'], backend='cpu', **grid)
        e = 10 * np.log10(np.sum(np.abs(out['image'] - cpu['image']) ** 2) / np.sum(np.abs(cpu['image']) ** 2))
        print(f'  {backend} against cpu: {e:.1f} dB')
        assert e < -45 and np.array_equal(out['image'] == 0, cpu['image'] == 0)


@pytest.mark.parametrize('backend', ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_mosaic_of_a_toa_swath_off_the_reference_point(moving_swath, backend):
    """The same under a moving beam: the patches' range gates take each pulse's bins inside the vector's span."""
    s = moving_swath
    grid = dict(extent=(50.0, 2 * s['far']), patch=128)
    out = fastsar.form_cphd(s['cut'], backend=backend, **grid)
    ref = fastsar.form_cphd(s['fx'], backend=backend, **grid)
    assert out['mode'] == ref['mode'] == 'moving'
    check_swath(out, ref, s, f'moving beam, {backend}', margin=3.0)


# ------------------------------------------------------- (b) a band in the middle of a wider array, as TOA

@pytest.fixture(scope='module')
def band(tmp_path_factory):
    """A 0.4 m spotlight whose 707 frequency samples lie in the middle of an array of 1,177 (zeros beside them), as
    ICEYE's files hold their band: an FX file that states the grid right, one whose SC0 is stated 18% of the center
    frequency too high (FX1 and FX2 as before), the TOA file of the array with the band's FX1 and FX2, and the FX
    file of the band alone."""
    d = str(tmp_path_factory.mktemp('band'))
    col = odd(sim.make_collect(res=0.4, scene=160.0, r0=20e3, graze_deg=35.0))
    tg = np.array([[0.0, 0.0, 0.0], [40.0, 30.0, 0.0], [-40.0, 30.0, 0.0], [40.0, -30.0, 0.0], [-25.0, -35.0, 0.0]])
    S = sim.simulate_brute(col, tg, np.array([1.0, 0.8, 1.2j, -0.9, 0.7 + 0.7j]))
    K = col.K
    start = (K // 3) | 1
    W = np.zeros((col.Np, K + 2 * start), np.complex128)
    W[:, start:start + K] = S
    wide = sim.Collect(fmin=col.fmin - start * col.df, df=col.df, K=W.shape[1], ant=col.ant, res=col.res)
    fx1, fx2 = col.fmin, col.fmin + (K - 1) * col.df

    def stated(sc0=0.0):
        def pvp(v):
            v = v.copy()
            v['FX1'], v['FX2'] = fx1, fx2
            v['SC0'] = v['SC0'] + sc0
            return v
        return pvp
    p = {n: os.path.join(d, n + '.cphd') for n in ('alone', 'wide', 'wide_toa', 'right', 'off', 'toa')}
    sim.write_cphd(p['alone'], col, S, LAT, LON, scene=120.0)
    sim.write_cphd(p['wide'], wide, W, LAT, LON, scene=120.0)
    sim.write_cphd(p['wide_toa'], wide, W, LAT, LON, scene=120.0, domain='TOA')
    rewrite(p['wide'], p['right'], pvp=stated())
    rewrite(p['wide'], p['off'], pvp=stated(0.18 * 0.5 * (fx1 + fx2)))
    rewrite(p['wide_toa'], p['toa'], pvp=stated())
    return dict(p, col=col, wide=wide)


def test_band_in_a_wider_array_as_a_toa_file(band):
    """The TOA file's frequencies are those of the band FX1 to FX2 about its middle, whatever array the vectors
    were made from: nothing for the rule for a band off its grid to correct, and the images of the FX file of the
    band alone. The FX files of the wide array: SC0 stated too high is put right with a warning, and the image is
    that of the file that states it right."""
    col = band['col']
    with warnings.catch_warnings():
        warnings.simplefilter('error')                              # no word about the grid, or the window
        warnings.simplefilter('ignore', fastsar.ExperimentalWarning)    # (TOA files are experimental)
        c, m = io.read_cphd(band['toa'], meta=True)
        right = fastsar.form_cphd(band['right'], backend='cpu')
    assert m['domain'] == 'TOA' and c['S'].shape == (col.Np, col.K)
    assert abs(c['fmin'] - col.fmin) < 1e-3 and abs(c['df'] - col.df) < 1e-9 * col.df
    assert not any('sample grid' in n for n in m['notes'])
    with pytest.warns(UserWarning, match='does not lie on its sample grid'):
        off = fastsar.form_cphd(band['off'], backend='cpu')
    assert np.array_equal(off['image'], right['image']) and np.abs(right['image']).max() > 0
    a, b = (fastsar.form_cphd(band[k], backend='cpu') for k in ('alone', 'toa'))
    e = peak_db(a['image'], b['image'])
    qa, qb = (fastsar.quicklook(band[k], backend='cpu', size=256, complex_image=True) for k in ('alone', 'toa'))
    q = peak_db(qa['image'], qb['image'])
    print(f'the band as a TOA file against the FX file of the band alone: form_cphd {e:.1f} dB, quicklook {q:.1f} dB')
    assert a['image'].shape == b['image'].shape and e < ROUNDING_DB
    assert qa['cut']['samples'] == qb['cut']['samples'] and q < ROUNDING_DB


def test_quicklook_of_a_band_off_its_grid(band):
    """The quick look of a file whose SC0 does not put its band on its samples: the picture of the file that states
    the grid right (quick._plan places the band as the reader does, io.band_on_grid)."""
    a = fastsar.quicklook(band['right'], backend='cpu', size=256, complex_image=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        b = fastsar.quicklook(band['off'], backend='cpu', size=256, complex_image=True)
    assert a['cut'] == b['cut'] and np.array_equal(a['image'], b['image'])


# ------------------------------------------- (c) slant-plane products beyond the period the samples hold

@pytest.fixture(scope='module')
def short_period(tmp_path_factory):
    """The squinted spotlight on a curved track of test_process.py with a frequency step three times as coarse:
    its samples hold 100 m of slant range, 122 m on the ground, under a tasked area of 140 m. Six targets inside."""
    lat, lon, h0, heading = 40.79, -77.86, 351.0, 30.0
    col = sim.make_collect(res=0.35, scene=170.0, r0=10e3, graze_deg=35.0)
    y = col.ant[:, 1] / np.ptp(col.ant[:, 1])
    ant = col.ant.copy()
    ant[:, 1] -= 10e3 * np.cos(np.radians(35)) * np.tan(np.radians(20.0))
    ant[:, 0] += 160.0 * y ** 2 + 120.0 * y ** 3
    ant[:, 2] += -100.0 * y ** 2 + 6.0 * y
    col = dataclasses.replace(col, ant=ant, df=col.df * 3, K=col.K // 3)
    tg = along_range(col, [0.0, 30.0, -35.0, 12.0, -20.0, 40.0], [0.0, 20.0, -25.0, -45.0, 50.0, -10.0])
    d = tmp_path_factory.mktemp('short_period')
    sim.write_cphd(str(d / 'c.cphd'), col, sim.simulate_brute(col, tg, np.ones(len(tg))), lat, lon, h0, heading=heading,
                   scene=140.0)
    return dict(dir=d, path=str(d / 'c.cphd'), ecf=sim.to_ecf(tg, lat, lon, h0, heading), period=C / (2 * col.df))


@pytest.mark.needs('sarpy')
@pytest.mark.parametrize('backend', ['cpu', 'jax', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_slant_products_beyond_the_period(short_period, backend, request):
    """A slant-plane SICD, the same filled, and a slant-plane SIDD filled: each says how much of the ground lies
    beyond the period, holds every target within a pixel of where sarpy's projection of the product puts it, and
    is empty beyond the period: the pixels form_cphd left empty stay so through the autofocus, the resampling to
    the slant plane, the apodization and the projection to the product's pixels, which would each spread their
    response to the cut over them (65 to 77 dB below the brightest target within 15 m of it, as measured before
    the stages kept them empty). fill=True forms no ground past the period: its note gives that extent as what
    stays 0."""
    from sarpy.geometry import point_projection
    from sarpy.io.complex.converter import open_complex
    from sarpy.io.product.converter import open_product
    if backend == 'jax':
        request.getfixturevalue('jax_cpu')
    s = short_period
    half = 0.5 * s['period']
    made = {}
    for name, kw in (('sicd', dict(plane='slant')), ('sicd_fill', dict(plane='slant', fill=True)),
                     ('sicd_fill_autofocus', dict(plane='slant', fill=True, autofocus='quadratic')),
                     ('sidd_fill', dict(product='sidd', plane='slant', fill=True)),
                     ('sicd_ground_autofocus', dict(autofocus='quadratic'))):
        kw.setdefault('autofocus', False)
        o = fastsar.process_cphd(s['path'], str(s['dir'] / f'{name}_{backend}.nitf'), backend=backend, **kw)
        made[name] = o
        notes = [n for n in o['notes'] if 'range window' in n and 'left empty' in n]
        assert len(notes) == 1 and abs(o['range_window']['width'] - s['period']) < 1e-6, o['notes']
        assert 0.4 < o['range_window']['held'] < 0.8, o['range_window']
        fill = [n for n in o['notes'] if n.startswith('fill:')]
        assert len(fill) == ('fill' in name)
        if fill:
            assert 'stays 0' in fill[0] and 'the frequency step leaves unambiguous' in fill[0], fill[0]
        if name.startswith('sidd'):
            rd = open_product(o['path'])
            md = rd.sidd_meta[0] if isinstance(rd.sidd_meta, (tuple, list)) else rd.sidd_meta
            pix = np.asarray(rd[:, :]).astype(np.float64)
            rows = (np.arange(pix.shape[0]) - md.Measurement.PlaneProjection.ReferencePoint.Point.Row) \
                * md.Measurement.PlaneProjection.SampleSpacing.Row
        else:
            rd = open_complex(o['path'])
            md = rd.sicd_meta
            pix = np.abs(rd[:, :]).astype(np.float64)
            # rows along range from the scene center point: slant range, or ground range at the grazing angle
            rows = (np.arange(pix.shape[0]) - md.ImageData.SCPPixel.Row) * md.Grid.Row.SS
            if name.startswith('sicd_ground'):
                rows = rows * np.cos(np.radians(md.SCPCOA.GrazeAng))
        rc, _, _ = point_projection.ground_to_image(s['ecf'], md)
        worst = 0.0
        for r, c in rc:
            r0, c0 = int(round(r)), int(round(c))
            w = pix[r0 - 6:r0 + 7, c0 - 6:c0 + 7]
            a, b = np.unravel_index(np.argmax(w), w.shape)
            worst = max(worst, abs(a - 6 + r0 - r), abs(b - 6 + c0 - c))
            assert w.max() > 0.5 * pix.max(), (name, r, c, w.max(), pix.max())
        beyond, inside = np.abs(rows) > half + 2.0, np.abs(rows) < half - 2.0
        print(f'  {backend}, {name}: {pix.shape}, targets within {worst:.2f} px of sarpy\'s projection; '
              f'{beyond.mean():.0%} of the rows lie beyond the period, {np.count_nonzero(pix[beyond])} of their pixels '
              'are not 0')
        assert worst < 1.5 and beyond.mean() > 0.05
        assert not pix[beyond].any(), (name, np.count_nonzero(pix[beyond]), pix[beyond].max() / pix.max())
        if not name.startswith('sidd'):                             # (a display's dark pixels are 0 anywhere)
            assert np.count_nonzero(pix[inside]) > 0.6 * pix[inside].size, name
    # the filled product keeps the scene center point and the axes, and fills only inside the period
    a, b = made['sicd'], made['sicd_fill']
    assert np.allclose(a['scp'], b['scp'], atol=1e-9)
    assert np.allclose(a['e1'], b['e1']) and np.allclose(a['e2'], b['e2'])
    assert (np.asarray(b['image']) != 0).mean() > (np.asarray(a['image']) != 0).mean()


# ------------------------------------------------------------------------- (d) backend='auto' on a TOA file

def test_auto_backend_counts_the_cut_of_a_toa_file(swath, monkeypatch, request):
    """The quick look's backend='auto' goes by the work of the cut: an FX file's pulses by the samples it keeps, a
    TOA file's also by the samples of their whole vectors, which its read converts and transforms (0.5.0 counted
    those alone, 0.4 the FX file's count; the TPU's threshold still counts so). The cut itself and the picture are
    the FX file's. form_image's polar format goes by the history it is given."""
    from fastsar import api
    request.getfixturevalue('jax_cpu')
    s = swath
    monkeypatch.setattr(quick, '_GPU_CLASS', ['default'])   # the AUTO_ constants: one path for both small cuts
    a = fastsar.quicklook(s['fx'], size=128, complex_image=True)
    b = fastsar.quicklook(s['toa'], size=128, complex_image=True)
    assert a['backend'] == b['backend']
    assert a['cut']['samples'] == b['cut']['samples'] and a['cut']['pulses'] == b['cut']['pulses']
    assert peak_db(a['image'], b['image']) < ROUNDING_DB
    count = (a['cut']['pulses'][1] - a['cut']['pulses'][0]) * (a['cut']['samples'][1] - a['cut']['samples'][0])
    with monkeypatch.context() as mp:                                   # a TPU host without a GPU
        mp.setattr(quick, '_tpu_host', lambda: True)
        mp.setattr(api, 'available_backends', lambda: ['tpu', 'cpu'])
        mp.setattr(quick, '_cupy_installed', lambda: False)
        whole = (a['cut']['pulses'][1] - a['cut']['pulses'][0]) * int(
            io._open_cphd(s['toa']).cphd_meta.Data.Channels[0].NumSamples)
        assert whole > count
        for path, n in ((s['fx'], count), (s['toa'], whole)):
            out = fastsar.quicklook(path, size=128)
            said = [n_ for n_ in out['notes'] if "backend 'auto': formed on the host's cores" in n_]
            assert out['backend'] == 'cpu' and len(said) == 1, out['notes']
            assert f'a cut of {n:.3g} samples' in said[0], said
        took = []
        real = quick._pfa
        mp.setattr(quick, '_pfa', lambda *a_, **k: took.append(k['backend']) or real(*a_, **k))
        imgs = []
        for path in (s['fx'], s['toa']):
            col = io.read_cphd(path)
            imgs.append(fastsar.form_image(col['S'], col['ant'], col['fmin'], col['df'], 96, 96, 0.5, 0.5,
                                           algorithm='pfa', pfa_guard=10.0))
        assert took == ['cpu', 'cpu'] and peak_db(*imgs) < ROUNDING_DB


@pytest.mark.cuda
def test_auto_takes_a_toa_file_to_the_gpu(swath, monkeypatch):
    """Where the model puts the GPU first (here a host made slow), 'auto' forms a TOA file's quick look on the GPU,
    which then transforms the file's own vectors itself: the FX file's picture."""
    monkeypatch.setattr(quick, '_GPU_CLASS', ['default'])           # the AUTO_ constants, whatever the GPU
    monkeypatch.setattr(quick, 'AUTO_HOST_BASE', float('inf'))
    a = fastsar.quicklook(swath['fx'], size=128, complex_image=True)
    b = fastsar.quicklook(swath['toa'], size=128, complex_image=True)
    assert a['backend'] == b['backend'] == 'cuda' and not any('converted on the host' in n for n in b['notes'])
    assert any('time-of-arrival file' in n for n in b['notes'])
    e = peak_db(a['image'], b['image'])
    print(f"backend 'auto' on the GPU, TOA file against FX file: {e:.1f} dB")
    assert e < ROUNDING_DB


# ------------------------------------------------------------- (e) a ScanSAR burst under the beam window

@pytest.fixture(scope='module')
def scansar_dir(tmp_path_factory):
    d = str(tmp_path_factory.mktemp('scansar'))
    tg = np.array([[0.0, 0.0, 0.0], [-4000.0, -900.0, 0.0], [4500.0, -500.0, 0.0], [1000.0, 1400.0, 0.0]])
    sim.write_palsar_scansar(d, tg, np.ones(len(tg)), 40.7934, -77.86, 351.0, heading=30.0, cycles=3)
    return d


@pytest.mark.parametrize('backend', ['cpu', 'jax', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_scansar_burst_under_a_beam_window(scansar_dir, backend, request):
    """form_scansar keeps the pixels whose look angle at mid burst lies in the band the PRF samples and forms them
    from every pulse of the burst; backproject's beam window (a TOPS burst's) asks each pulse whether its band
    holds the pixel. With a beam that does not move and a rectangle over the same band the two are one image on
    the points every pulse's band holds, and the beam window leaves nothing where no pulse's does; they differ
    only on the points that cross the band's edge during the burst."""
    if backend == 'jax':
        request.getfixturevalue('jax_cpu')
    col, meta = io.read_palsar(scansar_dir, burst=2, meta=True)
    P, K = col['S'].shape
    lam = C / (col['fmin'] + K / 2 * col['df'])
    (rn, rf), (ul, uh) = scansar.footprint(meta, lam, 0.8, 0.0)
    v = meta['tx_velocity'] / np.linalg.norm(meta['tx_velocity'], axis=1, keepdims=True)
    mids = 0.5 * (meta['tx'] + meta['rcv'])
    # a line of ground points along the track at mid swath, across 1.4 times the band
    a, m = mids[P // 2], P // 2
    right = np.cross(v[m], [0.0, 0.0, 1.0])
    right *= (np.sign(-(a @ right)) or 1.0) / np.linalg.norm(right)
    r = 0.5 * (rn + rf)
    pts = (np.array([a[0], a[1], 0.0]) + np.sqrt(r * r - a[2] ** 2) * right
           + (r * np.linspace(1.4 * ul, 1.4 * uh, 281))[:, None] * (v[m] * [1.0, 1.0, 0.0]))
    Sw = col['S'] * (scansar._taylor(P)[:, None] * scansar._taylor(K)[None, :])        # as scansar.burst_power
    kw = dict(rcv=meta['rcv'], ref=meta['ref'], window=False, backend=backend)
    plain = backproject(Sw, meta['tx'], col['fmin'], col['df'], pts, **kw)
    gated = backproject(Sw, meta['tx'], col['fmin'], col['df'], pts, beam=dict(d=v, s=np.zeros(P), width=(uh - ul, 0.0),
                                                                              window=1.0), **kw)
    u = np.stack([((pts - mids[p]) @ v[p]) / np.linalg.norm(pts - mids[p], axis=1) for p in range(P)])     # [P, points]
    every, none = (np.abs(u) <= 0.5 * (uh - ul)).all(0), (np.abs(u) > 0.5 * (uh - ul)).all(0)
    kept = (u[m] >= ul) & (u[m] <= uh)                                               # form_scansar's footprint
    print(f'  {backend}: {every.sum()} points in every pulse\'s band, {none.sum()} in none, {(~every & ~none).sum()} '
          f'cross its edge during the burst ({np.ptp(u, axis=0).max() / (uh - ul):.3f} of the band); the footprint '
          f'keeps {kept.sum()}')
    assert every.sum() > 150 and none.sum() > 50 and 0 < (~every & ~none).sum() < 0.1 * len(pts)
    # (bit for bit on x86 with the cpu and jax backends; the two kernels are compiled apart, so: to rounding, which
    # for the cuda kernels' float32 offsets from their block centers is -98 dB here)
    assert np.abs(plain[every]).max() > 0
    worst = np.abs(gated[every] - plain[every]).max() / np.abs(plain[every]).max()
    print(f'  {backend}: under the beam window against the plain image, on those points: {20 * np.log10(worst + 1e-300):.0f} dB')
    assert worst < (1e-3 if backend == 'cuda' else 1e-5)
    assert not gated[none].any() and np.abs(plain[none]).max() > 1e-3 * np.abs(plain).max()
    assert kept[every].all() and not kept[none].any()


# ------------------------------------------------------------------------------------- (f) the dispatcher

def test_dispatch_of_burst_modes_and_toa(scansar_dir, swath, tmp_path):
    """io.read_collection reaches the reader of a ScanSAR and of a TOPS product with burst= (and swath=), and of a
    TOA file; form_cphd, which forms one collection, refuses a product of bursts and says what to call."""
    col, meta = io.read_collection(scansar_dir, burst=2, meta=True)
    assert meta['mode'] == 'SCANSAR' and meta['burst']['index'] == 2 and col['S'].shape[0] > 8
    with pytest.raises(ValueError, match='form_scansar'):
        fastsar.form_cphd(scansar_dir, backend='cpu')
    path = str(tmp_path / 's1z-iw-raw-s-vv-sim.dat')
    sim.write_sentinel1_tops(path, np.array([[20.0, 0.0, 0.0]]), np.ones(1), 34.8, -118.07, 660.0, 193.0,
                             bursts=((10, 160), (11, 200), (12, 160), (10, 160)), range_decimation=0)
    col, meta = io.read_collection(path, swath='IW2', burst=0, meta=True)
    assert meta['burst']['name'] == 'IW2' and 'beam' in meta and col['S'].shape[0] > 8
    with pytest.raises(ValueError, match='one burst at a time'):
        fastsar.form_cphd(path, backend='cpu')
    col, meta = io.read_collection(swath['toa'], meta=True)
    assert meta['domain'] == 'TOA'
    assert {'form_cphd', 'form_scansar', 'form_sentinel1', 'quicklook', 'process_cphd'} <= set(dir(fastsar))
