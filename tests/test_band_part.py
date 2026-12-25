"""A CPHD file whose band fills a part of its samples (ICEYE's dwell files: 63%, with an SC0 that does not put the band on
them): io.read_cphd takes the samples that hold the band the file states, so that images, products and their calibration are
those of a file that holds the band alone. Simulated data."""
import dataclasses
import re
import warnings

import numpy as np
import pytest

import fastsar
from fastsar import _cphdxml, io, products, quality, rgiqe, sim, stack

C = 299792458.0
LAT, LON = 35.0, -106.0
PT = 4.0                                   # PTRef: the power of a 0 dBsm scatterer in a sample


def _write(path, col, S, pad, off, collector=None):
    """The history S [P, K] in the middle of a grid `pad` times as wide (zeros beside it), the band stated as FX1, FX2 and
    SC0 `off` samples from where the band is; with PTRef."""
    P, K = S.shape
    n = 2 * int(round(0.5 * (pad - 1) * K))
    W = np.zeros((P, K + n), np.complex64)
    W[:, n // 2:n // 2 + K] = S
    wide = sim.Collect(fmin=col.fmin - n // 2 * col.df, df=col.df, K=K + n, ant=col.ant, res=col.res)
    sim.write_cphd(path, wide, W, LAT, LON, scene=120.0, pt_ref=PT)
    r = _cphdxml.open_cphd(path)
    x, v, m = r.cphd_details.get_cphd_bytes(), r.read_pvp_array(0).copy(), r.signal_map(0)
    s = m[..., 0].astype(np.float32) + 1j * m[..., 1]
    v['FX1'], v['FX2'] = col.fmin, col.fmin + (K - 1) * col.df
    v['SC0'] = v['SC0'] + off * col.df
    if collector:
        x = re.sub(rb'<CollectorName>[^<]*</CollectorName>', b'<CollectorName>' + collector + b'</CollectorName>', x)
    _cphdxml.write_cphd(path, x, [v], [s])
    return path


@pytest.fixture(scope='module')
def band(tmp_path_factory):
    d = tmp_path_factory.mktemp('band')
    col = sim.make_collect(res=0.4, scene=160.0, r0=20e3, graze_deg=35.0)
    col = dataclasses.replace(col, K=col.K - 1 + col.K % 2)               # odd: a sample in the middle, where the reader puts it
    rng = np.random.default_rng(5)
    S = np.sqrt(PT) * sim.simulate_brute(col, np.array([[3.3, 5.7, 0.0]]), np.array([1.0])).astype(np.complex64)
    S += 0.05 * (rng.normal(size=S.shape) + 1j * rng.normal(size=S.shape)).astype(np.complex64)
    K = col.K
    f = lambda n, *a, **k: _write(str(d / n), col, S, *a, **k)
    return dict(col=col, S=S, K=K, alone=f('alone.cphd', 1.0, 0), part=f('part.cphd', 1.6, 0), off=f('off.cphd', 1.6, 0.45 * K),
                umbra=f('umbra.cphd', 1.03, 0))


def _read(path, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return io.read_cphd(path, meta=True, **kw)


@pytest.mark.parametrize('name', ['part', 'off'])
def test_reads_the_samples_of_the_band(band, name):
    a, ma = _read(band['alone'])
    b, mb = _read(band[name])
    np.testing.assert_array_equal(a['S'], b['S'])
    assert a['fmin'] == pytest.approx(b['fmin'], abs=1.0) and a['df'] == pytest.approx(b['df'], rel=1e-12)
    np.testing.assert_allclose(ma['range_window'], mb['range_window'], atol=1e-6)
    assert ma['range_period'] == mb['range_period']
    assert any('fills 62% of its' in s or 'fills 63% of its' in s for s in mb['notes'])
    # a part of the pulses is the whole read's rows, and the caller's own samples are read as asked
    c, mc = _read(band[name], pulses=(40, 200))
    np.testing.assert_array_equal(c['S'], b['S'][40:200])
    assert c['fmin'] == b['fmin'] and mc['samples'] == mb['samples']
    Kf = _cphdxml.open_cphd(band[name]).cphd_meta.Data.Channels[0].NumSamples
    d, md = _read(band[name], samples=(0, Kf))
    k0, k1 = mb['samples']
    assert d['S'].shape[1] == Kf and not d['S'][:, :k0].any()
    np.testing.assert_array_equal(d['S'][:, k0:k1], b['S'])


def test_a_grid_barely_wider_than_the_band_is_taken_whole(band):
    b, m = _read(band['umbra'])
    assert b['S'].shape[1] > band['K'] and 'samples' not in m and not any('of its' in s for s in m['notes'])


@pytest.mark.parametrize('weighting', ['uniform', 'taylor'])
def test_products_of_a_part_band(band, weighting):
    """A SICD-grid product: the image of the band alone, a 0 dBsm scatterer at 0 dBsm by the product's own factors, and
    the band and the widths of the band."""
    out = {}
    for n in ('alone', 'off'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            o = fastsar.process_cphd(band[n], product='sicd', plane='ground', weighting=weighting, backend='cpu',
                                     autofocus=False, extent=(80.0, 80.0))
        a = o['image']
        k = np.unravel_index(np.abs(a).argmax(), a.shape)
        up = quality.upsample(a[k[0] - 16:k[0] + 16, k[1] - 16:k[1] + 16], 16)
        rcs = 10 * np.log10(np.abs(up).max() ** 2 * np.ravel(o['radiometric']['rcs'])[0])
        assert abs(rcs) < 0.15, (n, rcs)
        q = quality.point_target(a, k, o['spx'], o['spy'])
        assert q['pslr_rg'] < (-12.5 if weighting == 'uniform' else -33.0), (n, q['pslr_rg'])
        sm, _ = products.sicd_meta(o)
        out[n] = (a, o['radiometric'], sm)
    (a, ra, sa), (b, rb, sb) = out['alone'], out['off']
    assert a.shape == b.shape
    assert np.abs(a - b).max() < 1e-4 * np.abs(a).max()
    for k in ('rcs', 'sigma0', 'beta0'):
        assert np.ravel(ra[k])[0] == pytest.approx(np.ravel(rb[k])[0], rel=1e-3)
    assert ra['noise_db'] == pytest.approx(rb['noise_db'], abs=0.05)
    fa, fb = sa.ImageFormation.TxFrequencyProc, sb.ImageFormation.TxFrequencyProc
    assert fb.MinProc == pytest.approx(fa.MinProc, abs=2 * band['col'].df)
    assert fb.MaxProc == pytest.approx(fa.MaxProc, abs=2 * band['col'].df)
    assert sb.Grid.Row.ImpRespWid == pytest.approx(sa.Grid.Row.ImpRespWid, rel=1e-6)


def test_the_noise_and_the_band_without_a_history(band):
    """The model that measures its noise from the file itself, and stack.geometry, take the band's samples too."""
    q = []
    for n in ('alone', 'off'):
        meta = _read(band[n])[1]
        q.append(rgiqe.Radiometry(band[n], meta))
    assert q[0].noise_per_sample == pytest.approx(q[1].noise_per_sample, rel=1e-3)
    g = [stack.geometry(band[n])['band'] for n in ('alone', 'off')]
    np.testing.assert_allclose(g[0], g[1], atol=2.0)


def _odd(band, path, change):
    """part.cphd with its per-vector parameters v and samples s changed."""
    r = _cphdxml.open_cphd(band['part'])
    m = r.signal_map(0)
    v, s = r.read_pvp_array(0).copy(), m[..., 0].astype(np.float32) + 1j * m[..., 1]
    change(v, s)
    _cphdxml.write_cphd(path, r.cphd_details.get_cphd_bytes(), [v], [s])
    return path


def test_a_few_odd_pulses_do_not_hide_the_band(band, tmp_path):
    """Three pulses that state another band, and a pulse of wide-band interference 10 dB over the echo: the band's samples."""
    want = _read(band['part'])[1]['samples']
    step = band['K'] * band['col'].df * 0.1

    def shifted(v, s):
        v['FX1'][[0, 100, 350]] += step
        v['FX2'][[0, 100, 350]] += step

    def noise(v, s):
        P = len(s)
        k = np.unique(np.linspace(0, P - 1, 16).astype(int))[3]
        s[k] = 6.3 * np.exp(2j * np.pi * np.random.default_rng(1).random(s.shape[1]))
    for name, f in (('shifted', shifted), ('noise', noise)):
        assert _read(_odd(band, str(tmp_path / f'{name}.cphd'), f))[1]['samples'] == want, name


def test_the_whole_grid_is_not_taken_in_silence(band, tmp_path):
    """A stated band that the samples do not bear out: all samples, with a DataWarning that says why."""
    step = band['K'] * band['col'].df * 0.05

    def high(v, s):
        v['FX1'] += step
        v['FX2'] += step
    p = _odd(band, str(tmp_path / 'high.cphd'), high)
    with pytest.warns(fastsar.DataWarning, match='all of them are taken for the band'):
        c, m = io.read_cphd(p, meta=True)
    assert c['S'].shape[1] > band['K'] and any('taken for the band' in n for n in m['notes'])
    with warnings.catch_warnings():
        warnings.simplefilter('error', fastsar.DataWarning)
        for good in ('alone', 'part', 'umbra'):
            io.read_cphd(band[good])
