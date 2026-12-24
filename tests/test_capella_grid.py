"""Capella's CPHD writer of processor 2.45 to 2.58 (280-byte per-vector records): a sample grid stated as wide as
the receiver's sample rate, 6/5 of the band, with SC0 a tenth of the band below FX1, while the samples hold the band
FX1 to FX2 over all of them (io.band_over_samples). Look-alikes of such files are written from simulated
collections: the file that states the grid right, the same samples with the older writer's grid and a Capella
collector, and the same with another collector.

- read_cphd takes the older writer's grid as the band over all samples, with a warning, and returns the right
  file's frequencies, whole or for a selection of pulses and samples; form_cphd, quicklook and stack.geometry give
  the right file's image and band. Under another collector the grid is left as stated, with a note, and the image
  is compressed in range by a sixth about the scene reference point: what FastSAR 0.4.0 made of Capella's files.
- A moving beam (the scene reference point moving along and across the track): the same, and the stated grid's
  image there is also blurred.
- A Capella file whose grid is rightly wider than its band (zeros beside the band) is read as it states.
- Capella moving beams of processor 3.10 to 3.15 are read with a note that their phase histories do not agree
  with their geometry (io.capella_moving_beam_note); spotlights and other versions are not.

Simulated data throughout."""
import os
import re
import warnings

import numpy as np
import pytest

import fastsar
from fastsar import _cphdxml, io, quality, sim, stack

C = 299792458.0
LAT, LON = 35.0, -106.0
ROUNDING_DB = -110.0
DR = np.array([0.0, 45.0, -55.0, 70.0, -35.0])          # m of slant range from the scene center
CROSS = np.array([0.0, 12.0, -10.0, 20.0, -18.0])
AMP = np.array([1.0, 0.8, 1.2j, -0.9, 0.7 + 0.7j])
OLD = 'the samples hold power over the whole grid'


def peak_db(a, b):
    a, b = np.asarray(a).astype(np.complex128), np.asarray(b).astype(np.complex128)
    return 20 * np.log10(np.abs(a - b).max() / np.abs(a).max() + 1e-300)


def rewrite(src, dst, xml=None, pvp=None, signal=None):
    """src written again as dst, its XML through xml(bytes), its per-vector parameters through pvp(array) and its
    samples through signal(array)."""
    r = _cphdxml.open_cphd(src)
    x = r.cphd_details.get_cphd_bytes()
    v = r.read_pvp_array(0)
    m = r.signal_map(0)
    s = m[..., 0].astype(np.float64) + 1j * m[..., 1]
    _cphdxml.write_cphd(dst, x if xml is None else xml(x), [v if pvp is None else pvp(v)],
                        [s if signal is None else signal(s)])
    return dst


def collector(name, version=None, mode=None):
    """An XML rewriter: the collector's name, a capella_software_version parameter, the radar mode."""
    def f(x):
        x = re.sub(rb'<CollectorName>[^<]*</CollectorName>', b'<CollectorName>' + name.encode() + b'</CollectorName>', x)
        if version:
            x = re.sub(rb'<Parameter name="capella_software_version">[^<]*</Parameter>', b'', x)
            x = x.replace(b'</CollectionID>', b'<Parameter name="capella_software_version">' + version.encode()
                          + b'</Parameter></CollectionID>', 1)
        if mode:
            x = re.sub(rb'<ModeType>[^<]*</ModeType>', b'<ModeType>' + mode.encode() + b'</ModeType>', x)
        return x
    return f


def older_writer(v):
    """The older writer's grid for the same samples: as wide as 6/5 of the band, centered on it."""
    v = v.copy()
    K1 = np.round((v['FX2'] - v['FX1']) / v['SCSS'])               # K - 1
    v['SCSS'] = 1.2 * v['SCSS']
    v['SC0'] = v['FX1'] - 0.1 * K1 * v['SCSS'] / 1.2
    return v


def along_range(col, dr, cross):
    """Ground points whose slant range from the mid-aperture antenna exceeds the scene center's by dr (m), cross m
    across the line of sight (simulator frame)."""
    mid = col.ant[col.Np // 2]
    r0, h, g0 = np.linalg.norm(mid), mid[2], np.hypot(mid[0], mid[1])
    los = -mid[:2] / g0
    perp = np.array([-los[1], los[0]])
    g = np.sqrt((r0 + np.asarray(dr, np.float64)) ** 2 - h ** 2) - g0
    return np.concatenate([g[:, None] * los + np.asarray(cross, np.float64)[:, None] * perp, np.zeros((len(g), 1))], 1)


def files(d, moving):
    col = sim.make_collect(res=0.4, scene=240.0, r0=20e3, graze_deg=35.0)
    tg = along_range(col, DR, CROSS)
    S = sim.simulate_brute(col, tg, AMP)
    kw = dict(scene=200.0)
    if moving:                                      # 60 m along the track and 25 m toward the radar
        kw['srp'] = np.zeros_like(col.ant)
        kw['srp'][:, 1] = np.linspace(-30.0, 30.0, col.Np)
        kw['srp'][:, 0] = np.linspace(-12.5, 12.5, col.Np)
    base = os.path.join(d, 'base.cphd')
    sim.write_cphd(base, col, S, LAT, LON, **kw)
    p = dict(right=rewrite(base, os.path.join(d, 'right.cphd'), xml=collector('capella-radar-9', '2.63.1')),
             old=rewrite(base, os.path.join(d, 'old.cphd'), xml=collector('capella-radar-9', '2.53.1'), pvp=older_writer),
             other=rewrite(base, os.path.join(d, 'other.cphd'), pvp=older_writer))
    # a Capella file whose grid is rightly 6/5 of its band: zeros beside the band
    K = col.K
    start = K // 10
    W = np.zeros((col.Np, K + 2 * start), np.complex128)
    W[:, start:start + K] = S
    wide = sim.Collect(fmin=col.fmin - start * col.df, df=col.df, K=W.shape[1], ant=col.ant, res=col.res)
    sim.write_cphd(os.path.join(d, 'wide0.cphd'), wide, W, LAT, LON, **kw)

    def band(v):
        v = v.copy()
        v['FX1'], v['FX2'] = col.fmin, col.fmin + (K - 1) * col.df
        return v
    p['wide'] = rewrite(os.path.join(d, 'wide0.cphd'), os.path.join(d, 'wide.cphd'),
                        xml=collector('capella-radar-9', '2.53.1'), pvp=band)
    return dict(p, col=col, tg=tg, K=K, wide_fmin=wide.fmin)


@pytest.fixture(scope='module')
def spot(tmp_path_factory):
    return files(str(tmp_path_factory.mktemp('capella_grid_spot')), False)


@pytest.fixture(scope='module')
def strip(tmp_path_factory):
    return files(str(tmp_path_factory.mktemp('capella_grid_strip')), True)


def quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('error')              # no warning at all
        return fn(*a, **kw)


def test_read_the_older_writers_grid(spot):
    """read_cphd: the band over all samples, with a warning that gives the stated grid and the compression it
    would make; the right file's frequencies and samples, whole and for a selection."""
    right, mr = quiet(io.read_cphd, spot['right'], meta=True)
    with pytest.warns(UserWarning, match=OLD):
        old, mo = io.read_cphd(spot['old'], meta=True)
    assert abs(old['fmin'] - right['fmin']) < 1e-3 and abs(old['df'] / right['df'] - 1) < 1e-12, (old['fmin'], old['df'])
    assert np.array_equal(old['S'], right['S'])
    n = [x for x in mo['notes'] if OLD in x]
    assert len(n) == 1 and 'The band is taken over all samples' in n[0] and 'compressed in range by 0.167' in n[0], n
    assert abs(mo['range_period'] - mr['range_period']) < 1e-6 * mr['range_period']
    K, P = spot['K'], len(right['S'])
    sel = dict(pulses=(7, P - 9), samples=(40, K - 33))
    rs = quiet(io.read_cphd, spot['right'], **sel)
    with pytest.warns(UserWarning, match=OLD):
        os_ = io.read_cphd(spot['old'], **sel)      # measured on whole rows read from the file
    assert abs(os_['fmin'] - rs['fmin']) < 1e-3 and abs(os_['df'] / rs['df'] - 1) < 1e-12
    assert np.array_equal(os_['S'], rs['S'])


@pytest.mark.parametrize('backend', ['cpu', 'jax', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_form_the_older_writers_spotlight(spot, backend):
    """form_cphd on each backend (the cuda backend converts the samples on the device, from the grid the reader
    takes): the right file's image (to float32 rounding); under another collector the grid is left as stated, with
    a note, and the targets are found at 5/6 of their distance from the scene center along the line of sight:
    FastSAR 0.4.0's image of such a Capella file."""
    a = quiet(fastsar.form_cphd, spot['right'], backend=backend)
    with pytest.warns(UserWarning, match=OLD):
        b = fastsar.form_cphd(spot['old'], backend=backend)
    assert a['image'].shape == b['image'].shape and peak_db(a['image'], b['image']) < ROUNDING_DB
    with pytest.warns(UserWarning, match='left as the file states it'):
        c = fastsar.form_cphd(spot['other'], backend=backend)
    assert sum('left as the file states it' in n for n in c['notes']) == 1

    def found(out, t):
        i, j = (t - out['origin']) @ out['e1'] / out['spx'], (t - out['origin']) @ out['e2'] / out['spy']
        m = quality.point_target(out['image'], (int(round(i)), int(round(j))), out['spx'], out['spy'], half=8)
        return out['origin'] + m['i'] * out['spx'] * out['e1'] + m['j'] * out['spy'] * out['e2']
    tl = io.ecf_to_local(sim.to_ecf(spot['tg'], LAT, LON, 0.0, 0.0), a['meta'])
    for t in tl[1:]:
        assert np.linalg.norm(found(a, t) - t) < 0.3 * a['spx']             # the right grid: where they are
        u = c['e2']
        want = c['center'] + (t - c['center']) - (1 / 6) * ((t - c['center']) @ u) * u     # 5/6 along the line of sight
        got = found(c, want)
        ratio = ((got - c['center']) @ u) / ((t - c['center']) @ u)
        assert abs(ratio - 5 / 6) < 0.01, ratio


def test_quicklook_and_stack_of_the_older_writer(spot):
    """quicklook plans the cut on the grid the reader takes: the right file's picture; stack.geometry gives the
    right file's band."""
    a = quiet(fastsar.quicklook, spot['right'], backend='cpu', size=256, complex_image=True)
    with pytest.warns(UserWarning, match=OLD):
        b = fastsar.quicklook(spot['old'], backend='cpu', size=256, complex_image=True)
    assert a['cut'] == b['cut'] and peak_db(a['image'], b['image']) < ROUNDING_DB
    ga, gb = stack.geometry(spot['right']), stack.geometry(spot['old'])
    assert np.allclose(ga['band'], gb['band'], rtol=0, atol=1e-3), (ga['band'], gb['band'])


def test_a_capella_grid_rightly_wider_than_its_band(spot):
    """Zeros beside the band (the power falls where FX1 and FX2 lie): the grid as stated, and nothing said of it. The
    samples that hold the band are read, the right file's; all of them where asked for."""
    d, m = quiet(io.read_cphd, spot['wide'], meta=True)
    a = quiet(io.read_cphd, spot['right'])
    np.testing.assert_array_equal(d['S'], a['S'])
    assert abs(d['fmin'] - a['fmin']) < 1e-3 and d['df'] == pytest.approx(a['df'], rel=1e-12)
    assert not any('sample grid' in n for n in m['notes'])
    K = m['samples'][1] + m['samples'][0]                               # the band lies in the middle
    d, m = quiet(io.read_cphd, spot['wide'], meta=True, samples=(0, K))
    assert abs(d['fmin'] - spot['wide_fmin']) < 1e-3 and d['S'].shape[1] == K > a['S'].shape[1]
    assert not any('sample grid' in n for n in m['notes'])


def test_the_older_writers_moving_beam(strip):
    """A moving beam: the right file's image; on the stated grid the image is both compressed in range and
    blurred (the envelope walks against the range history as the reference point moves in range)."""
    ext = dict(extent=(120.0, 160.0), backend='cpu', mode='moving')
    a = quiet(fastsar.form_cphd, strip['right'], **ext)
    with pytest.warns(UserWarning, match=OLD):
        b = fastsar.form_cphd(strip['old'], **ext)
    assert a['image'].shape == b['image'].shape and peak_db(a['image'], b['image']) < ROUNDING_DB
    with pytest.warns(UserWarning, match='left as the file states it'):
        c = fastsar.form_cphd(strip['other'], **ext)
    def sharp(out):                                 # peak power over the image's energy per square meter
        p = np.abs(out['image'].astype(np.complex128)) ** 2
        return p.max() / (p.sum() * out['spx'] * out['spy'])
    print(f"sharpness, stated grid over right: {sharp(c) / sharp(a):.3f}")
    assert sharp(c) < 0.8 * sharp(a)                # spread out (0.68 when set), though compressed by a sixth


def test_capella_moving_beams_of_310_to_315(strip, spot, tmp_path):
    """A note for Capella moving beams of processor 3.10 to 3.19 (3.16.2 found inconsistent in 0.5.0's checks; no
    open file of 3.17 to 3.19), none for a spotlight or another version (3.0.0 and 3.20.1 found consistent)."""
    for v, mode, src, says in (('3.15.0', None, strip['right'], True), ('3.10.0', 'DYNAMIC STRIPMAP', strip['right'], True),
                               ('3.16.2', 'DYNAMIC STRIPMAP', strip['right'], True), ('3.19.0', None, strip['right'], True),
                               ('3.20.1', None, strip['right'], False), ('2.63.1', None, strip['right'], False),
                               ('3.0.0', None, strip['right'], False), ('3.13.0', None, spot['right'], False)):
        p = rewrite(src, str(tmp_path / f'v{v}.cphd'), xml=collector('capella-radar-14', v, mode))
        if says:
            with pytest.warns(UserWarning, match=f'Capella moving beam from processor {v}'):
                _, m = io.read_cphd(p, meta=True)
            assert sum('do not agree with their own per-vector geometry' in n for n in m['notes']) == 1
        else:
            _, m = quiet(io.read_cphd, p, meta=True)
            assert not any('Capella moving beam' in n for n in m['notes'])
    assert io.capella_moving_beam_note('ICEYE-X38', (3, 12, 0), 'STRIPMAP') is None


def test_the_rule():
    """band_over_samples alone: Umbra's grids, up to 2% wider than their bands, are left alone; a Capella grid 6/5
    of its band is taken as the band over all samples when the power fills it (flat, or rolling off by a few dB
    toward the ends as a 2024 sliding spotlight's does), and when it is not measured; power that falls at the band's
    edges leaves it; another producer's is left with a note."""
    K, P = 6001, 4
    fx1, fx2 = np.full(P, 9.55e9), np.full(P, 9.75e9)
    band = fx2 - fx1
    umbra = io.band_over_samples(fx1 - 0.0095 * band, np.full(P, 1.019 * band / (K - 1)), fx1, fx2, K, 'Umbra-05',
                                 np.ones(K))
    assert umbra[2] is None
    sc0, scss = fx1 - 0.1 * band, np.full(P, 1.2 * band / (K - 1))
    flat = np.ones(K)
    edges = np.full(K, 1e-3)
    edges[K // 12 + 10:K - K // 12 - 10] = 1.0
    hump = 10 ** (0.25 * np.cos(np.linspace(-np.pi, np.pi, K)))      # a roll-off of 5 dB over the grid, no edge
    for power, changed, what in ((flat, True, OLD), (hump, True, OLD), (None, True, 'not measured'),
                                 (lambda: None, True, 'not measured'), (edges, False, None)):
        s0, ss, note = io.band_over_samples(sc0, scss, fx1, fx2, K, 'capella-radar-6', power)
        if changed:
            assert np.allclose(s0, fx1, rtol=0, atol=1e-3) and np.allclose(ss * (K - 1), band) and what in note
        else:
            assert note is None and np.array_equal(s0, sc0) and np.array_equal(ss, scss)
    s0, ss, note = io.band_over_samples(sc0, scss, fx1, fx2, K, 'Umbra-05', flat)
    assert np.array_equal(s0, sc0) and np.array_equal(ss, scss) and 'left as the file states it' in note
    assert io.band_over_samples(sc0, scss, fx1, fx2, K, 'Umbra-05', None)[2] is None
    called = []
    io.band_over_samples(fx1, np.full(P, band[0] / (K - 1)), fx1, fx2, K, 'capella-radar-6', lambda: called.append(1))
    assert not called                               # a grid as wide as its band: no samples read
