"""The SICD metadata products.sicd_meta builds, against the rules SICD sets between its fields and against sarkit's
consistency checker (Python 3.11 or later; the rules are also asserted here without it): every product of form_cphd
(track axes and line-of-sight axes, with and without a window) and of process_cphd (its default; slant and ground
plane; Taylor, uniform and SVA weighting; autofocus on and off; with the Radiometric block of a calibrated collection;
focused with a DEM, on both planes, with that block)
of simulated collections flown both ways, one of them squinted
past 45 degrees so that its band is off-center and wraps around the sampling rate; a collection whose first pulse
precedes its stated start; the products of a moving beam (its default, the three weightings, autofocus that was
applied, an area in ground range); and, when the files are on this machine, two real collections with their vendor
SICDs.
Needs sarpy only through sarkit's own dependencies."""
import dataclasses
import io as _io
import os
import re
import sys
import warnings

import numpy as np
import pytest

import fastsar
from fastsar import planes, products, quality, sim, stack, terrain

LAT, LON, H0, HEADING = 40.79, -77.86, 351.0, 30.0
TG = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 15.0, 0.0], [-18.0, -22.0, 0.0], [12.0, -9.0, 0.0]])
# real collections, where a machine has them (FASTSAR_TEST_DATA: the directory of the measurement records' data)
DATA = os.environ.get('FASTSAR_TEST_DATA', os.path.expanduser('~/projects/sar-accel-study/data_local'))
REAL = {'umbra': (f'{DATA}/umbra_untrusted/umb9_northdakot.cphd', f'{DATA}/umbra_sicd_untrusted/umb9_northdakot_SICD.nitf'),
        'capella': (f'{DATA}/capella_untrusted/cap12_c10_sp_hh.cphd',
                    f'{DATA}/capella_sicd_untrusted/cap12_c10_sp_hh_SICD.ntf')}
REAL_GB = 48                    # host memory the real collections need (a 17 GiB phase history and its image)


def sarkit_errors(sm):
    """The names of sarkit's SICD consistency checks that fail as errors on the metadata sm, or None without sarkit."""
    if sys.version_info < (3, 11):
        return None
    try:
        import lxml.etree
        import sarkit.verification as skv
    except ImportError:
        return None
    con = skv.SicdConsistency(lxml.etree.parse(_io.BytesIO(sm.to_xml_bytes())))
    con.check()
    fail = con.failures(omit_passed_sub=True)
    return sorted(k for k, v in fail.items() if any(d['severity'] == 'Error' for d in v['details']))


def check(out, name):
    """The rules between the fields, then sarkit. -> (metadata, array, whether the row and column bands wrap)."""
    sm, a = products.sicd_meta(out)
    g, wraps = sm.Grid, []
    assert a.shape == (sm.ImageData.NumRows, sm.ImageData.NumCols) and a.size == np.asarray(out['image']).size
    for ax in (g.Row, g.Col):
        half, bw, k1, k2, dk = 0.5 / ax.SS, ax.ImpRespBW, ax.DeltaK1, ax.DeltaK2, float(ax.DeltaKCOAPoly[0, 0])
        assert 0 < bw <= 2 * half * (1 + 1e-12), (name, ax.tag)
        assert -half * (1 + 1e-12) <= k1 < k2 <= half * (1 + 1e-12), (name, ax.tag, k1, k2, half)
        assert bw <= (k2 - k1) * (1 + 1e-9) and -half <= dk <= half, (name, ax.tag)
        if dk - bw / 2 < -half * (1 + 1e-9) or dk + bw / 2 > half * (1 + 1e-9):       # the band wraps: all of it
            wraps.append(True)
            assert k1 == pytest.approx(-half, rel=1e-12) and k2 == pytest.approx(half, rel=1e-12), (name, ax.tag)
        else:
            wraps.append(False)
            assert k1 == pytest.approx(dk - bw / 2, abs=1e-9) and k2 == pytest.approx(dk + bw / 2, abs=1e-9)
        # the width follows the stated band for every weighting (a uniform aperture: 0.8859 / ImpRespBW to 1e-4)
        assert ax.ImpRespWid * bw == pytest.approx({'TAYLOR': 1.184, 'HANNING': 1.441}.get(ax.WgtType.WindowName, 0.8859),
                                                   rel=5e-5)
    # shadows down the rows, the view from above, and the processed times within the collection
    los = sm.GeoData.SCP.ECF.get_array() - sm.SCPCOA.ARPPos.get_array()
    urow, ucol = g.Row.UVectECF.get_array(), g.Col.UVectECF.get_array()
    assert urow @ los > abs(ucol @ los), name
    assert np.cross(urow, ucol) @ sm.GeoData.SCP.ECF.get_array() > 0, name
    f = sm.ImageFormation
    assert 0 <= f.TStartProc < f.TEndProc <= sm.Timeline.CollectDuration, name
    assert f.TStartProc <= sm.SCPCOA.SCPTime <= f.TEndProc
    err = sarkit_errors(sm)
    assert not err, (name, err)
    return sm, a, wraps


@pytest.fixture(scope='module', params=[(20.0, False), (-25.0, True), (55.0, False)], ids=['right', 'left', 'squint55'])
def cphd(request, tmp_path_factory):
    squint, left = request.param
    col = sim.make_collect(res=0.35, scene=170.0, r0=10e3, graze_deg=35.0)
    y = col.ant[:, 1] / np.ptp(col.ant[:, 1])
    ant = col.ant.copy()
    ant[:, 1] -= 10e3 * np.cos(np.radians(35)) * np.tan(np.radians(squint))
    ant[:, 0] += 160.0 * y ** 2 + 120.0 * y ** 3                      # a curved track
    ant[:, 2] += -100.0 * y ** 2 + 6.0 * y
    col = dataclasses.replace(col, ant=ant[::-1].copy() if left else ant)
    path = str(tmp_path_factory.mktemp('consistency') / 'c.cphd')
    # with reference levels and an antenna beam, so that the SICDs of process_cphd carry a Radiometric block
    sim.write_cphd(path, col, sim.simulate(col, TG, np.ones(len(TG))), LAT, LON, H0, heading=HEADING, scene=140.0,
                   pt_ref=1.0, pn_ref=1.0e-3, beam=(3.0e4, 2.0e-3, -3.0e-3))
    return path, request.node.callspec.id if hasattr(request.node, 'callspec') else str(squint), squint


def test_form_cphd_products(cphd):
    """Images as formed: on track axes the band is off-center and, past 45 degrees of squint, the range axis is the
    grid's first; the rows of the SICD follow the axis nearer the line of sight either way."""
    path, _, squint = cphd
    seen = []
    for name, kw in (('track', {}), ('line of sight', dict(axes='los')), ('track, no window', dict(window=False)),
                     ('track, fine spacing', dict(spacing=(0.2, 0.2)))):
        out = fastsar.form_cphd(path, backend='cpu', **kw)
        sm, a, wraps = check(out, name)
        seen += wraps
        rows_first_axis = a.shape == out['image'].shape and out['image'].shape[0] != out['image'].shape[1]
        if name == 'track' and squint == 55.0:
            e1 = out['e1'] @ out['meta']['R']
            assert abs(sm.Grid.Row.UVectECF.get_array() @ e1) > 0.99           # rows along the track axis here
        print(f'form_cphd ({name}): rows {"along e1" if rows_first_axis else "along e2 or square"}, '
              f'band wraps {wraps}, DeltaK row {sm.Grid.Row.DeltaK1:.3f} to {sm.Grid.Row.DeltaK2:.3f} of '
              f'+-{0.5 / sm.Grid.Row.SS:.3f}')
    assert any(seen) and not all(seen)          # bands that wrap around the sampling rate, and bands that fit


CASES = {'default (ground, uniform)': {}, 'slant, Taylor': dict(plane='slant', weighting='taylor'),
         'slant, uniform, no autofocus': dict(plane='slant', weighting='uniform', autofocus=False),
         'slant, SVA': dict(plane='slant', weighting='sva'), 'ground, Taylor': dict(plane='ground', weighting='taylor'),
         'ground, uniform, no autofocus': dict(plane='ground', weighting='uniform', autofocus=False),
         'slant, Taylor, phase gradient autofocus': dict(plane='slant', weighting='taylor', autofocus='pga'),
         'default, focused with a DEM': dict(dem=H0 + 25.0),
         'slant, Taylor, focused with a DEM': dict(plane='slant', weighting='taylor', dem=H0 + 25.0)}


def test_process_cphd_products(cphd, tmp_path):
    path, _, squint = cphd
    if squint == 55.0:
        pytest.skip('the processing chain is exercised at moderate squint; form_cphd covers the squinted grid')
    for name, kw in CASES.items():
        with warnings.catch_warnings():                              # the DEM of these cases is off the scene height
            warnings.simplefilter('ignore', terrain.TerrainWarning)
            out = fastsar.process_cphd(path, backend='cpu', **kw)
        sm, a, wraps = check(out, name)
        # the terrain step and the Radiometric block in one SICD
        assert ('dem' in kw) == bool((out.get('terrain') or {}).get('applied')), name
        proc = sm.ImageFormation.Processing
        assert (proc is not None and proc[0].Type == 'TERRAIN PHASE CORRECTION') == ('dem' in kw), name
        assert sm.ImageFormation.AzAutofocus == ('GLOBAL' if out.get('autofocus') else 'NO')
        assert kw.get('autofocus') is not False or sm.ImageFormation.AzAutofocus == 'NO'
        assert sm.Grid.ImagePlane == kw.get('plane', 'ground').upper()
        assert sm.Grid.Row.WgtType.WindowName == kw.get('weighting', 'uniform').upper()
        # the Radiometric block of every linear product, with polynomials that follow the beam, passes with the rest
        rad = sm.Radiometric
        assert (rad is not None) == (kw.get('weighting') != 'sva'), name
        if rad is not None:
            assert rad.NoiseLevel.NoiseLevelType == 'ABSOLUTE' and rad.NoiseLevel.NoisePoly.get_array().shape == (1, 1)
            shapes = {getattr(rad, k).get_array().shape for k in ('RCSSFPoly', 'SigmaZeroSFPoly', 'BetaZeroSFPoly',
                                                                 'GammaZeroSFPoly')}
            assert len(shapes) == 1 and min(shapes.pop()) >= 2, name
    # as written: the file's own XML passes as the metadata did, for the default product and a slant-plane one
    from fastsar import _sicdxml
    for kw in ({}, dict(plane='slant', weighting='taylor')):
        f = str(tmp_path / 'p.nitf')
        sm = fastsar.process_cphd(path, f, backend='cpu', **kw)['metadata']
        back = _sicdxml.read(f)
        assert back.to_xml_bytes() == sm.to_xml_bytes() and not sarkit_errors(back)
        assert back.Radiometric is not None and back.Radiometric.RCSSFPoly[0, 0] > 0


def test_moving_beam_products(monkeypatch, tmp_path):
    """The SICDs of process_cphd on a moving beam, a simulated stripmap read through moving_sim's stand-in for the
    CPHD reader: its default (the ground plane, unweighted), the Taylor window, the apodized image, autofocus that
    was applied (SV) and autofocus off, and an area in ground range. Each passes; none carries a Radiometric block
    or a terrain step; the file written is the metadata checked."""
    import moving_sim as ms
    from fastsar import _sicdxml, io
    monkeypatch.setattr(io, '_open_cphd', ms.Reader)
    P = 2600
    rng = np.random.default_rng(3)
    tg = np.stack([rng.uniform(-13, 13, 36), np.linspace(-105, 105, 36) + rng.uniform(-0.3, 0.3, 36), np.zeros(36)], 1)
    amp = rng.uniform(0.5, 1.0, len(tg)) * np.exp(2j * np.pi * rng.uniform(size=len(tg)))
    ms.collection('focused.cphd', tg, amp, P=P)
    ms.collection('blurred.cphd', tg, amp, P=P, phase=5.0 * ((np.arange(P) - P / 2) / 500.0) ** 2)
    k = 2 * np.cos(np.radians(30.0)) / ms.C
    ms.collection('wide.cphd', tg[::6], amp[::6], antenna=(9600.0, 1.0e5), toa=k * 95.0, toae=k * 120.0, df=0.75e6)
    long, short = (240.0, 50.0), (60.0, 50.0)
    cases = {'default (uniform)': ('blurred.cphd', dict(extent=long)),
             'Taylor': ('blurred.cphd', dict(extent=long, weighting='taylor')),
             'SVA': ('blurred.cphd', dict(extent=long, weighting='sva')),
             'uniform, no autofocus': ('focused.cphd', dict(extent=long, autofocus=False)),
             'spatially variant autofocus': ('blurred.cphd', dict(extent=long, autofocus='spatially_variant')),
             'black area': ('wide.cphd', dict(extent=short, area='black', nesz_db=-20.0, autofocus=False))}
    try:
        for name, (path, kw) in cases.items():
            f = str(tmp_path / 'm.nitf')
            out = fastsar.process_cphd(path, f, backend='cpu', **kw)
            sm = check(out, f'moving beam, {name}')[0]
            assert out['mode'] == 'moving' and sm.Grid.ImagePlane == 'GROUND' and sm.Grid.Type == 'PLANE'
            assert sm.Grid.Row.WgtType.WindowName == kw.get('weighting', 'uniform').upper() == out['weighting'].upper()
            assert sm.ImageFormation.AzAutofocus == ('SV' if out['autofocus'] else 'NO')
            assert bool(out['autofocus']) == (path == 'blurred.cphd'), name
            assert sm.Radiometric is None and out['radiometric'] is None and sm.ImageFormation.Processing is None
            back = _sicdxml.read(f)
            assert back.to_xml_bytes() == out['metadata'].to_xml_bytes() and not sarkit_errors(back)
            if 'area' in kw:
                assert (out['image'] == 0).any() and any('ground range with' in n for n in out['notes'])
    finally:
        ms.FILES.clear()


def test_first_pulse_before_the_start(cphd):
    """Transmit times a few nanoseconds before the stated collection start (as Capella's files have): the SICD's
    start moves to the first pulse, and its times stay within the collection."""
    path, _, _ = cphd
    out = fastsar.form_cphd(path, backend='cpu', axes='los')
    ref = products.sicd_meta(out)[0]
    t = np.asarray(out['meta']['tx_time'], np.float64)
    shift = t[0] + 2.5e-6
    early = dict(out, meta=dict(out['meta'], tx_time=t - shift))                 # the first pulse 2.5 us early
    sm = check(early, 'early')[0]
    assert sm.ImageFormation.TStartProc >= 0 and sm.Timeline.CollectDuration == pytest.approx(t[-1] - t[0], abs=1e-9)
    assert sm.SCPCOA.SCPTime == pytest.approx(ref.SCPCOA.SCPTime - t[0], abs=1e-9)
    assert np.allclose(sm.SCPCOA.ARPPos.get_array(), ref.SCPCOA.ARPPos.get_array(), atol=1e-4)
    d = np.datetime64(sm.Timeline.CollectStart.rstrip('Z')) - np.datetime64(ref.Timeline.CollectStart.rstrip('Z'))
    assert d / np.timedelta64(1, 'us') == pytest.approx(-2.5, abs=1.01)          # the dates carry microseconds


@pytest.mark.cuda
@pytest.mark.parametrize('name', sorted(REAL))
def test_real_collections(name, request):
    """Two real spotlight collections (Umbra, squinted 57 degrees; Capella) through form_cphd and process_cphd on a
    GPU, with and without the vendor's SICD: every product's metadata pass. Runs when the files are present and the
    memory limit of the tests allows their size (--max-rss-gb 0, or at least 48)."""
    cphd_path, sicd_path = REAL[name]
    if not (os.path.exists(cphd_path) and os.path.exists(sicd_path)):
        pytest.skip('the real collection is not on this machine')
    limit = request.config.getoption('max_rss_gb')
    limit = float(os.environ.get('FASTSAR_TEST_MAX_GB', 12)) if limit is None else limit
    if 0 < limit < REAL_GB:
        pytest.skip(f'the real collections need --max-rss-gb {REAL_GB} (or 0)')
    import cupy
    F, P = fastsar.form_cphd, fastsar.process_cphd
    runs = {'form_cphd, track axes': lambda: F(cphd_path, backend='cuda'),
            'form_cphd, line-of-sight axes': lambda: F(cphd_path, backend='cuda', axes='los'),
            'process_cphd': lambda: P(cphd_path, backend='cuda'),
            'process_cphd, slant, Taylor': lambda: P(cphd_path, backend='cuda', plane='slant', weighting='taylor'),
            'process_cphd, vendor SICD': lambda: P(cphd_path, sicd=sicd_path, backend='cuda', plane='slant',
                                                   weighting='taylor'),
            'process_cphd, SVA': lambda: P(cphd_path, backend='cuda', plane='slant', weighting='sva'),
            'process_cphd, ground, uniform': lambda: P(cphd_path, backend='cuda', plane='ground', weighting='uniform',
                                                       autofocus=False)}
    for what, run in runs.items():
        out = run()
        shape = tuple(out['image'].shape)
        out = dict(out, image=np.broadcast_to(np.complex64(0), shape))           # the metadata need the shape alone
        sm = check(out, f'{name}: {what}')[0]
        print(f'{name}, {what}: {shape}, rows SS {sm.Grid.Row.SS:.3f} m, no consistency errors')
        del out
        cupy.get_default_memory_pool().free_all_blocks()


# ------------------------------------------------------------------------------------- stated against measured
def _steep(path, squint, left, graze=65.0):
    """A point at the center of a spotlight seen steeply: under squint its ground spectrum is sheared (at 45 degrees the band
    slides along range by over half of itself during the aperture)."""
    col = sim.make_collect(res=0.35, scene=120.0, r0=10e3, graze_deg=graze)
    ant = col.ant.copy()
    ant[:, 1] -= 10e3 * np.cos(np.radians(graze)) * np.tan(np.radians(squint))
    col = dataclasses.replace(col, ant=ant[::-1].copy() if left else ant)
    sim.write_cphd(path, col, sim.simulate(col, np.zeros((1, 3)), np.ones(1)), LAT, LON, H0, heading=HEADING, scene=100.0)
    return path


def _measured(a, sm):
    """The point's -3 dB widths (m) down the rows and along the columns of the SICD's array."""
    a, g = np.asarray(a), sm.Grid
    k = np.unravel_index(np.abs(a).argmax(), a.shape)
    q = quality.point_target(a.T, (k[1], k[0]), float(g.Col.SS), float(g.Row.SS))
    return q['res_rg'], q['res_az']


@pytest.mark.parametrize('squint,left', [(0, False), (10, False), (20, True), (30, False), (45, False), (45, True)])
def test_stated_resolution_against_a_point(tmp_path, squint, left):
    """process_cphd's SICDs, ground and slant, uniform and Taylor. impulse_width is the width a point has, within 3%. ImpRespWid
    is the window's factor over ImpRespBW, the band at the center of the aperture (2 B cos(graze) / c along range), and never more
    than 1% finer than the point: until 1.0 it came from the extent of the whole spectrum, 31% too fine at worst on real files."""
    p = _steep(str(tmp_path / 's.cphd'), squint, left)
    for plane in ('ground', 'slant'):
        for w in ('uniform', 'taylor'):
            out = fastsar.process_cphd(p, None, plane=plane, weighting=w, backend='cpu', autofocus=False)
            sm, a, _ = check(out, (squint, left, plane, w))
            pt, own, wid = _measured(a, sm), out['impulse_width'][::-1], (sm.Grid.Row.ImpRespWid, sm.Grid.Col.ImpRespWid)
            assert np.allclose(own, pt, rtol=0.03), (plane, w, own, pt)
            assert min(np.divide(wid, pt)) > 0.99, (plane, w, wid, pt)
            f0, f1 = out['band']
            u = sm.GeoData.SCP.ECF.get_array() - sm.SCPCOA.ARPPos.get_array()
            center = 2 * (f1 - f0) / 299792458.0 * abs(u @ sm.Grid.Row.UVectECF.get_array()) / np.linalg.norm(u)
            assert sm.Grid.Row.ImpRespBW == pytest.approx(center, rel=0.01), (plane, w)
    if squint == 45:                                       # the case is one that shears: the image is finer than the band at the center gives
        g = fastsar.process_cphd(p, None, backend='cpu', autofocus=False)
        assert products.sicd_meta(g)[0].Grid.Row.ImpRespWid / g['impulse_width'][1] > 1.1


@pytest.mark.parametrize('squint,left', [(0, False), (20, True), (45, False)])
@pytest.mark.parametrize('graze,plane,weighting', [(35.0, 'ground', None), (65.0, 'ground', 'taylor'), (65.0, 'slant', None), (65.0, 'slant', 'taylor')])
def test_sidd_resolution_is_the_apertures(tmp_path, squint, left, graze, plane, weighting):
    """The resolution a spotlight's SIDD states, of a uniform aperture in the slant plane (SIDD Volume 1): 0.886 c / (2 B) in range and
    0.886 wavelengths over twice the angle in azimuth, within 1%, whatever the squint. In 1.0.0 it came from the widest offset of the
    spectrum over the area, up to 7% too fine on real files. The pixels and their spacing are as they were."""
    p, C = _steep(str(tmp_path / 's.cphd'), squint, left, graze), 299792458.0
    out = fastsar.process_cphd(p, str(tmp_path / 's.nitf'), product='sidd', plane=plane, weighting=weighting, backend='cpu', autofocus=False)
    res = out['metadata'].ExploitationFeatures.Collections[0].Information.Resolution
    (f0, f1), m, (lo, hi) = out['band'], out['meta'], out['pulses']
    u = out['scp'] - 0.5 * (m['tx'] + m['rcv'])[lo:hi]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    angle = np.arccos(np.clip(u[0] @ u[-1], -1, 1))
    assert res.Range == pytest.approx(0.8859 * C / (2 * (f1 - f0)), rel=0.01)
    assert res.Azimuth == pytest.approx(0.8859 * C / (f0 + f1) / angle, rel=0.01)
    if plane == 'ground':
        assert out['bandwidth'][1] == pytest.approx(2 * (f1 - f0) / C * (u[len(u) // 2] @ out['e2']), rel=0.01)
    from fastsar import planes
    fr, b = planes._frame(out), {k: np.ptp(v) for k, v in planes.support(planes._frame(out), planes._used(out), out['band'],
                                                                          *planes._slant_axes(planes._frame(out), out['height'])).items()}
    assert out['spx'] < 0.7 * 0.886 / max(b['k1_mid'], b['k2']) * (1.001 if plane == 'slant' else 2.5)


BACKENDS = ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)]


@pytest.mark.parametrize('b', BACKENDS)
@pytest.mark.parametrize('squint,left', [(0, False), (30, True), (45, False)])
def test_sidd_resolution_of_the_whole_aperture(tmp_path, squint, left, b):
    """The same where spacing= takes the whole aperture of a band four times narrower than the azimuth's, seen steeply: the slant band
    itself is stated, on both axes and on either plane. Carried back from the ground axes it came out 2.3 times too coarse in
    azimuth in 1.0.0 under squint, and could come out as much too fine in range."""
    p, C = _steep(str(tmp_path / 's.cphd'), squint, left, 60.0), 299792458.0
    K = sim.make_collect(res=0.35, scene=120.0, r0=10e3, graze_deg=60.0).K
    kw = dict(product='sidd', spacing=0.2, extent=(60.0, 60.0), reader_options=dict(samples=(3 * K // 8, 5 * K // 8)), backend=b, autofocus=False)
    for plane in ('ground', 'slant'):
        out = fastsar.process_cphd(p, str(tmp_path / 's.nitf'), plane=plane, **kw)
        ex = out['metadata'].ExploitationFeatures
        res = ex.Collections[0].Information.Resolution
        (f0, f1), m, (lo, hi) = out['band'], out['meta'], out['pulses'] or (0, len(out['meta']['tx']))
        assert hi - lo == len(m['tx'])                                                      # the whole aperture
        u = out['scp'] - 0.5 * (m['tx'] + m['rcv'])
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        rng, az = 0.8859 * C / (2 * (f1 - f0)), 0.8859 * C / (f0 + f1) / np.arccos(np.clip(u[0] @ u[-1], -1, 1))
        assert rng > 3 * az
        assert res.Range == pytest.approx(rng, rel=0.01) and res.Azimuth == pytest.approx(az, rel=0.01), (plane, res.Range / rng, res.Azimuth / az)
        band = 0.8859 / rng * (u[len(u) // 2] @ out['e2'] if plane == 'ground' else 1.0)
        assert out['bandwidth'][1] == pytest.approx(band, rel=0.01)
        assert 'center_band' not in out                                                     # (a patch release adds no key)


@pytest.mark.parametrize('b', BACKENDS)
@pytest.mark.parametrize('squint', [0, 30])
def test_a_grids_spacing_under_squint(tmp_path, squint, b):
    """form_cphd(grid=)'s note against the spectrum itself on the grid's axes, whose extents a squint shears: none where the grid holds it
    with 3% to spare, one where it is a quarter too coarse on either axis, with the spacing that would hold it."""
    p, C = _steep(str(tmp_path / 's.cphd'), squint, False, 40.0), 299792458.0
    o = fastsar.form_cphd(p, axes='los', extent=(20.0, 20.0), backend='cpu')
    e = o['e2'] @ np.asarray(o['meta']['R'])
    E = sim.enu_axes(LAT, LON)
    away = float(np.degrees(np.arctan2(e @ E[0], e @ E[1])))
    for angle in (0.0, 45.0, 90.0):
        def form(sp):
            return fastsar.form_cphd(p, grid=stack.ground_grid((LAT, LON, H0), 20.0, sp, azimuth=away + angle), backend=b)
        q = form(0.2)
        lo, hi = q['pulses'] or (0, len(q['meta']['tx']))
        u = q['center'] - 0.5 * (q['meta']['tx'] + q['meta']['rcv'])[lo:hi]
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        need = [1 / np.ptp(2 / C * np.outer(q['band'], u @ q[k])) for k in ('e1', 'e2')]
        for r1, r2 in ((0.97, 0.97), (1.25, 0.97), (0.97, 1.25)):
            notes = [n for n in form((r1 * need[0], r2 * need[1]))['notes'] if 'aliased' in n]
            assert len(notes) == (max(r1, r2) > 1), (angle, r1, r2, notes)
            if notes:
                said = re.search(r'its axes \(([\d.]+) x ([\d.]+) m\) and folds ([\d.]+)%', notes[0]).groups()
                assert np.allclose([float(v) for v in said[:2]], need, atol=0.002) and float(said[2]) > 0.5


def test_a_grids_spacing_for_a_moving_beam(tmp_path):
    """A strip's grid is judged by the band form_cphd takes for each point, as spacing= is: its own default spacing passes, one a tenth
    coarser on either axis is noted. A beam squinted by more than 3 degrees shears that band, and nothing is said of its grids."""
    for squint in (0.0, 15.0):
        col = sim.make_collect(res=0.5, scene=60.0, r0=6e3)
        ant = col.ant - [0.0, float(np.abs(col.ant[len(col.ant) // 2, 0])) * np.tan(np.radians(squint)), 0.0]
        col, srp = dataclasses.replace(col, ant=ant), np.zeros_like(ant)
        srp[:, 1] = ant[:, 1] - ant[len(ant) // 2, 1]
        back = np.linalg.norm(srp - ant, axis=1) - np.linalg.norm(ant, axis=1)
        S = sim.simulate(col, np.zeros((1, 3)), np.ones(1)) * np.exp(4j * np.pi / sim.C * np.outer(back, col.freqs))
        p = str(tmp_path / f'strip{squint:.0f}.cphd')
        sim.write_cphd(p, col, S.astype(np.complex64), LAT, LON, H0, heading=HEADING, srp=srp)
        o = fastsar.form_cphd(p, backend='cpu', extent=(30.0, 30.0))
        assert o['dsin'] is not None
        e, E = o['e2'] @ np.asarray(o['meta']['R']), sim.enu_axes(LAT, LON)
        az = float(np.degrees(np.arctan2(e @ E[0], e @ E[1])))
        for turn, r1, r2 in ((0.0, 1.0, 1.0), (90.0, 1.0, 1.0), (0.0, 1.1, 1.0), (0.0, 1.0, 1.1), (90.0, 1.1, 1.0)):
            sp = (o['spx'], o['spy'])[::-1 if turn else 1]
            g = stack.ground_grid((LAT, LON, H0), 30.0, (r1 * sp[0], r2 * sp[1]), azimuth=az + turn)
            said = sum('the image is aliased' in n for n in fastsar.form_cphd(p, grid=g, backend='cpu')['notes'])
            assert said == (squint == 0 and max(r1, r2) > 1), (squint, turn, r1, r2)


@pytest.mark.parametrize('axes', ['track', 'los'])
def test_stated_resolution_of_form_cphd(tmp_path, axes):
    """form_cphd states its resolution along the axes its grid has: on track axes under squint the grid is turned from the line of
    sight, and the slant plane's numbers, stated there until 1.0, are up to 28% too fine."""
    p = _steep(str(tmp_path / 's.cphd'), 30, False)
    for window in (False, True):
        # (0.3 m: the default grid on turned axes is coarser than their spectrum is wide, and the point's own width is not to be measured there)
        out = fastsar.form_cphd(p, axes=axes, window=window, backend='cpu', spacing=(0.3, 0.3))
        sm, a, _ = check(out, (axes, window))
        img = np.asarray(out['image'])
        k = np.unravel_index(np.abs(img).argmax(), img.shape)
        q = quality.point_target(img, k, out['spx'], out['spy'])
        assert np.allclose(out['impulse_width'], (q['res_az'], q['res_rg']), rtol=0.03), (axes, window)
        assert min(np.divide((sm.Grid.Row.ImpRespWid, sm.Grid.Col.ImpRespWid), _measured(a, sm))) > 0.99, (axes, window)


def test_stated_resolution_of_a_short_aperture(tmp_path):
    """Eight pulses under squint: on track axes the spectrum is a sliver across both axes. The range band stated stays that of the
    band of frequencies, and along the line of sight the azimuth band is the pulses'."""
    p = _steep(str(tmp_path / 's.cphd'), 30, False)
    kw = dict(window=False, backend='cpu', extent=(20.0, 20.0), spacing=(0.2, 0.2), reader_options=dict(pulses=(300, 308)))
    for axes in ('track', 'los'):
        out = fastsar.form_cphd(p, axes=axes, **kw)
        full = 2 * (out['band'][1] - out['band'][0]) / 299792458.0 * np.cos(out['graze'])
        assert 0.8 * full < out['bandwidth'][1] <= 1.01 * full, (axes, out['bandwidth'], full)
        assert out['impulse_width'][1] < 1.01 * 0.8859 / (0.8 * full)
        check(out, axes)
    assert out['bandwidth'][0] < 0.05 * full and out['impulse_width'][0] == pytest.approx(0.8859 / out['bandwidth'][0], rel=0.03)


@pytest.mark.parametrize('graze,squint,folds,los', [(75.0, 0.0, False, False), (75.0, 30.0, True, False), (45.0, 38.0, True, True)])
def test_default_spacing_that_folds_says_so(tmp_path, graze, squint, folds, los):
    """form_cphd warns, once and in the notes, where its default spacing folds 1% or more of the spectrum (squint: the angle at the
    antenna), and what it advises holds the spectrum: the spacing it prints, with the aperture it names, and axes='los' where it names that.
    A spacing given is the caller's."""
    ground = np.degrees(np.arctan(np.tan(np.radians(squint)) / np.cos(np.radians(graze))))
    p = _steep(str(tmp_path / 's.cphd'), ground, False, graze)

    def form(**kw):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            out = fastsar.form_cphd(p, backend='cpu', extent=(60.0, 60.0), **kw)
        got = [x for x in w if 'folds' in str(x.message)]
        assert all(issubclass(x.category, fastsar.FastSARWarning) for x in got)
        args = planes._frame(out), planes._used(out), out['band'], out['e1'], out['e2'], (out['spx'], out['spy']), out['window']
        return out, [str(x.message) for x in got], planes._folded(*args)
    out, msg, share = form()
    assert len(msg) == folds and (share >= 0.01) == folds and sum('folds' in n for n in out['notes']) == folds
    if not folds:
        return
    spacing = tuple(float(v) for v in re.search(r'spacing=\(([\d.]+), ([\d.]+)\)', msg[0]).groups())
    good, said, share = form(spacing=spacing, aperture='square')
    assert good['pulses'] == out['pulses'] and share == 0.0 and not said
    assert ("axes='los'" in msg[0]) == los
    if los:
        assert form(axes='los')[2] < 0.01 and not form(axes='los')[1]
