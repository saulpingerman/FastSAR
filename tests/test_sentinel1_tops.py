"""Sentinel-1 IW (TOPS) Level-0: burst segmentation and the steering law from the packets' azimuth beam addresses, the
reader's burst path on a look-alike with a steered beam (sim.write_sentinel1_tops), and the per-pixel azimuth window
of exact backprojection (bp.backproject's beam) on every backend."""
import os
import warnings

import numpy as np
import pytest

from fastsar import FastSARWarning, io, sim, sentinel1 as s1
from fastsar.api import available_backends
from fastsar.bp import backproject

lat0, lon0, h0, heading = 34.8, -118.07, 660.0, 193.0          # a descending pass over the Mojave
BURSTS = ((10, 160), (11, 400), (12, 160), (10, 160))
TARGETS = np.array([[-40.0, -800.0, 0.0], [20.0, 0.0, 0.0], [50.0, 800.0, 0.0]])
BAND = 300.0                                                     # Hz, the processed azimuth band of the tests


def _err_db(a, b):
    return 20 * np.log10(np.linalg.norm(np.asarray(a) - b) / np.linalg.norm(b))


def _have(backend):
    if backend == 'jax':
        try:
            import jax  # noqa: F401
            return True
        except ImportError:
            return False
    return backend in available_backends()


@pytest.fixture(scope='module')
def tops(tmp_path_factory):
    rng = np.random.default_rng(5)
    amp = np.exp(1j * rng.uniform(0, 2 * np.pi, len(TARGETS)))
    path = os.path.join(tmp_path_factory.mktemp('s1iw'), 's1z-iw-raw-s-vv-sim.dat')
    info = sim.write_sentinel1_tops(path, TARGETS, amp, lat0, lon0, h0, heading, bursts=BURSTS, range_decimation=0)
    truth = sim.to_ecf(TARGETS, lat0, lon0, h0, heading)
    return dict(path=path, info=info, amp=amp, truth=truth)


def test_fit_steering():
    """A staircase of addresses at 122.5 per second, two leading values of another setting: the rate and the
    reference come back, the outliers are dropped."""
    t = 1e9 + np.arange(1500) / 1451.6
    a = np.floor(60 + 122.5 * (t - t[0])).astype(int)
    a[:8] = [250, 250, 250, 250, 251, 251, 251, 251]
    st = s1.fit_steering(t, a)
    assert st['rate'] == pytest.approx(np.radians(0.008) * 122.5, rel=2e-3)
    assert st['residual'] < 1.0 and st['kept'] == len(np.unique(a)) - 2
    assert s1.fit_steering(t, np.full(len(t), 33))['rate'] == 0.0


def test_bursts_from_headers():
    """Runs of echo packets split where the swath number changes or the PRI count skips; calibration and noise
    packets between them are not echoes; a short first run is incomplete."""
    sw = np.r_[np.full(50, 10), np.full(5, 43), np.full(80, 11), np.full(80, 12), np.full(100, 10), np.full(8, 10), np.full(100, 10)]
    st = np.r_[np.zeros(50), np.full(5, 9), np.zeros(80), np.zeros(80), np.zeros(100), np.ones(8), np.zeros(100)].astype(int)
    pc = np.arange(len(sw))
    pc[-100:] += 13                                   # a gap in the PRI count before the last run
    n = len(sw)
    hdr = dict(signal_type=st, swath=sw, pri_count=pc, rank=np.full(n, 8), pri=np.full(n, 6.9e-4), time=1e9 + pc * 6.9e-4,
               azimuth_beam=(pc % 100) + 60)
    b = s1.bursts(hdr)
    assert [(x['name'], x['index'], len(x['packets'])) for x in b] == [('IW1', 0, 50), ('IW2', 0, 80), ('IW3', 0, 80), ('IW1', 1, 100),
                                                                     ('IW1', 2, 100)]
    assert [x['complete'] for x in b] == [False, True, True, True, True]
    assert b[1]['n'] == 72 and np.array_equal(b[1]['echoes'], b[1]['packets'][8:])


def test_doppler_centroid():
    eta = np.arange(512) / 1450.0
    z = np.exp(2j * np.pi * 123.0 * eta)[:, None] * np.ones((1, 16))
    f, c = s1.doppler_centroid(z, 1450.0)
    assert f == pytest.approx(123.0, abs=1e-6) and c == pytest.approx(1.0)
    f, _ = s1.doppler_centroid(z, 1450.0, phase=2 * np.pi * 100.0 * eta)
    assert f == pytest.approx(23.0, abs=1e-6)


def test_tops_bursts_listed(tops):
    b = io.sentinel1_bursts(tops['path'])
    rank = tops['info']['rank']
    assert [(x['name'], x['index'], x['n']) for x in b] == [('IW1', 0, 160 - rank), ('IW2', 0, 400 - rank), ('IW3', 0, 160 - rank),
                                                           ('IW1', 1, 160 - rank)]
    for x in b:
        assert x['steering_rate'] == pytest.approx(1.0, rel=0.02) and x['rank'] == rank
    with pytest.raises(ValueError, match='burst=k'):
        io.read_sentinel1(tops['path'], swath='IW2')
    with pytest.raises(ValueError, match='holds 2 bursts'):
        io.read_sentinel1(tops['path'], swath='IW1', burst=2)


def test_tops_reader(tops):
    """The IW2 burst: its echoes after the first RANK packets, the steering law and the beam of each pulse."""
    col, meta = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0)
    rank = tops['info']['rank']
    P = 400 - rank
    assert col['S'].shape[0] == P and meta['mode'] == 'TOPS' and np.isfinite(col['S']).all()
    b = meta['burst']
    assert b['name'] == 'IW2' and b['swath'] == 11 and b['echoes'] == P and b['complete']
    assert b['steering']['rate'] == pytest.approx(np.radians(1.0), rel=0.01)
    assert abs(b['residual_doppler']) < 20.0                       # Hz: the steering explains the data's centroid
    beam = meta['beam']
    assert beam['d'].shape == (P, 3) and beam['s'].shape == (P,)
    # the beam's sine against the simulator's steering of the same echoes (within half an address and the rank offset)
    steer = tops['info']['steer'][tops['info']['bursts'][1][1] + rank:][:P]
    assert np.abs(beam['s'] - np.sin(steer)).max() < 3e-4
    # receive geometry for the per-pixel receiver
    assert meta['receive']['vel'].shape == (P, 3) and np.all(meta['receive']['delay'] > 5e-3)


def _focus(tops, backend):
    col, meta = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0, troposphere='model')
    beam = s1.tops_beam(meta, bandwidth=BAND)
    out = []
    for X, a in zip(tops['truth'], tops['amp']):
        xl = (X - meta['origin']) @ meta['R'].T
        # a grid along the track (sim y) and across it (sim x) around the target, in the local frame
        ey = (sim.to_ecf(np.array([[0.0, 1.0, 0.0]]), lat0, lon0, h0, heading) - sim.to_ecf(np.zeros((1, 3)), lat0, lon0, h0, heading))[0] @ meta['R'].T
        ex = (sim.to_ecf(np.array([[1.0, 0.0, 0.0]]), lat0, lon0, h0, heading) - sim.to_ecf(np.zeros((1, 3)), lat0, lon0, h0, heading))[0] @ meta['R'].T
        dy, dx = np.arange(-12.0, 12.01, 0.5), np.arange(-3.0, 3.01, 0.25)
        pts = xl + dy[:, None, None] * ey + dx[None, :, None] * ex
        img = backproject(col['S'], meta['tx'], col['fmin'], col['df'], pts, rcv=meta['rcv'], ref=meta['ref'], backend=backend,
                          beam=beam)
        i, j = np.unravel_index(np.argmax(np.abs(img)), img.shape)
        at = backproject(col['S'], meta['tx'], col['fmin'], col['df'], xl[None], rcv=meta['rcv'], ref=meta['ref'], backend=backend,
                         beam=beam)[0]
        out.append((dy[i], dx[j], np.angle(at * np.conj(a)), np.abs(at) / np.abs(img).max()))
    return out


@pytest.mark.parametrize('backend', ['cpu', 'jax', 'cuda'])
def test_tops_focus(tops, backend):
    """Each target of the burst focuses at its position (along the track within 1 m of a 28 m resolution, across
    within 0.25 m) with its own phase, up to one phase for all (the carrier phase of the instrument's internal delay
    and of the troposphere, whose delays the reader removes from the echoes' timing but not from their phase, as
    ESA's SLCs keep them)."""
    if not _have(backend):
        pytest.skip(f'{backend} not available')
    res = _focus(tops, backend)
    for dy, dx, ph, rel in res:
        assert abs(dy) <= 1.0 and abs(dx) <= 0.25, (dy, dx)
        assert abs(np.angle(np.exp(1j * (ph - res[0][2])))) < 0.1 and rel > 0.95, (ph, rel)


def test_tops_troposphere_per_block(tops):
    """BurstFormer.plane takes each block's own troposphere delay in place of the one the reader removed at mid swath
    (io._troposphere_offset on the block centers): a reader's record that had removed 0.5 m (one way) less than the
    model gives at the pixels puts the target 0.5 m nearer in slant range, within 2 cm."""
    from fastsar import tops as tp
    col, meta = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0, troposphere='model')
    X = (tops['truth'][1] - meta['origin']) @ meta['R'].T
    k = len(meta['tx']) // 2
    u = (X - meta['tx'][k]) / np.linalg.norm(X - meta['tx'][k])
    e1 = np.cross(u, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross([0.0, 0.0, 1.0], e1)                       # across, horizontal, away from the radar
    sin_i = float(u @ e2)
    got = []
    for less in (0.0, 0.5):
        m = dict(meta, troposphere=dict(meta['troposphere'], delay=meta['troposphere']['delay'] - 2 * less / 299792458.0))
        f = tp.BurstFormer(col, m, backend='cpu', bandwidth=BAND)
        o = X - 12.0 * e1 - 3.0 * e2
        img = np.abs(f.plane(o, 97, 49, 0.25, 0.125, e1, e2))
        i, j = np.unravel_index(np.argmax(img), img.shape)
        fj = 0.5 * (img[i, j - 1] - img[i, j + 1]) / (img[i, j - 1] - 2 * img[i, j] + img[i, j + 1])
        got.append(((j + fj) * 0.125 - 3.0) * sin_i)
    print(f'  slant-range offsets {np.round(got, 3)} m')
    assert abs(got[0]) < 0.05 and abs(got[1] - got[0] + 0.5) < 0.02


def test_beam_weight_formula():
    """One pulse: the image with the beam window is the image without it times the window, divided by the antenna
    pattern, at each pixel's place in the beam; zero outside the band; the backends agree."""
    rng = np.random.default_rng(3)
    K = 64
    S = (rng.standard_normal((2, K)) + 1j * rng.standard_normal((2, K))).astype(np.complex64)
    S[1] = 0                                          # one pulse that counts; the formers take two at least
    ant = np.array([[-600e3, -1000.0, 650e3], [-600e3, -995.0, 650e3]])
    pts = np.stack([rng.uniform(-50, 50, 40), rng.uniform(-3000, 3000, 40), np.zeros(40)], 1)
    d = np.array([[0.0, 1.0, 0.0]] * 2)
    sb = np.array([0.0008, 0.0008])
    w0, w1, a, L = 1.5e-3, 1e-9, 0.75, 221.7
    beam = dict(d=d, s=sb, width=(w0, w1), window=a, antenna=L)
    ref = np.linalg.norm(ant, axis=1)
    kw = dict(ref=ref, window=False)
    plain = backproject(S, ant, 5.4e9, 1e5, pts, backend='cpu', **kw)
    u = pts - ant[0]
    R = np.linalg.norm(u, axis=1)
    sn = u[:, 1] / R
    x = (sn - sb[0]) / (w0 + w1 * R)
    W = np.where(np.abs(x) <= 0.5, a + (1 - a) * np.cos(2 * np.pi * x), 0.0) / np.sinc(L * (sn - sb[0])) ** 2
    assert (np.abs(x) <= 0.5).sum() >= 5 and (np.abs(x) > 0.5).sum() >= 5
    for backend in ('cpu', 'jax', 'cuda'):
        if not _have(backend):
            continue
        got = backproject(S, ant, 5.4e9, 1e5, pts, backend=backend, beam=beam, **kw)
        assert _err_db(got, plain * W) < (-120 if backend == 'cpu' else -55), backend
        # a raised-cosine edge in place of the window: flat to |u| = 0.3, to zero at 0.5
        got = backproject(S, ant, 5.4e9, 1e5, pts, backend=backend, beam=dict(beam, antenna=0.0, edge=0.2), **kw)
        E = np.where(np.abs(x) <= 0.3, 1.0, np.where(np.abs(x) <= 0.5, 0.5 * (1 + np.cos(np.pi * (np.abs(x) - 0.3) / 0.2)), 0.0))
        assert _err_db(got, plain * E) < (-120 if backend == 'cpu' else -55), backend


def test_moving_receiver():
    """A receiver moved by its velocity times each pixel's delay offset gives the image of a receiver placed there."""
    rng = np.random.default_rng(4)
    K = 64
    S = (rng.standard_normal((2, K)) + 1j * rng.standard_normal((2, K))).astype(np.complex64)
    tx = np.array([[-600e3, -1000.0, 650e3], [-600e3, -995.0, 650e3]])
    vel = np.array([[0.0, 7500.0, 0.0], [0.0, 7500.0, 0.0]])
    rdel = np.full(2, 5.9e-3)
    rcv = tx + vel * rdel[:, None]
    pts = np.stack([rng.uniform(-50, 50, 30), rng.uniform(-200, 200, 30), np.zeros(30)], 1)
    beam = dict(d=np.array([[0.0, 1.0, 0.0]] * 2), s=np.zeros(2), width=1.0, window=1.0, rcv_vel=vel, rcv_delay=rdel)
    ref = 0.5 * (np.linalg.norm(tx, axis=1) + np.linalg.norm(rcv, axis=1))
    got = backproject(S, tx, 5.4e9, 1e5, pts, rcv=rcv, ref=ref, backend='cpu', window=False, beam=beam)
    # the reference: every pixel with its own receiver, from the exact delay (fixed-point iteration)
    want = np.empty(len(pts), np.complex64)
    b0 = dict(beam, rcv_vel=None, rcv_delay=None)
    for i, x in enumerate(pts):
        r = rcv.copy()
        for _ in range(3):
            tau = (np.linalg.norm(x - tx, axis=1) + np.linalg.norm(x - r, axis=1)) / 299792458.0
            r = tx + vel * tau[:, None]
        want[i] = backproject(S, tx, 5.4e9, 1e5, x[None], rcv=r, ref=ref, backend='cpu', window=False, beam=b0)[0]
    assert _err_db(got, want) < -100
    for backend in ('jax', 'cuda'):
        if _have(backend):
            g2 = backproject(S, tx, 5.4e9, 1e5, pts, rcv=rcv, ref=ref, backend=backend, window=False, beam=beam)
            assert _err_db(g2, got) < -55, backend


def test_large_grid_blocks():
    """A grid of points at an IW SLC's spacing (13.9 m by 2.33 m) over 0.9 by 9.5 km is cut into compact blocks: the
    float32 backends agree with the float64 one everywhere. (Morton blocks straddled the curve's jumps, kilometres
    apart in the middle of such a grid: -30 dB, with pixels off by a third of the peak.)"""
    rng = np.random.default_rng(6)
    K = 64
    S = (rng.standard_normal((4, K)) + 1j * rng.standard_normal((4, K))).astype(np.complex64)
    ant = np.array([[-600e3, y, 650e3] for y in (-10.0, -5.0, 0.0, 5.0)])
    gy, gx = np.meshgrid(np.arange(64) * 13.9, np.arange(4096) * 2.33, indexing='ij')
    pts = np.stack([gx - gx.mean(), gy - gy.mean(), np.zeros_like(gx)], -1)          # [64 lines, 4096 samples, 3]
    ref = np.linalg.norm(ant, axis=1)
    want = backproject(S, ant, 5.4e9, 2e5, pts, ref=ref, backend='cpu', window=False)
    for backend in ('jax', 'cuda'):
        if _have(backend):
            got = backproject(S, ant, 5.4e9, 2e5, pts, ref=ref, backend=backend, window=False)
            assert _err_db(got, want) < -60 and np.abs(got - want).max() < 3e-3 * np.abs(want).max(), backend


# ------------------------------------------------------------------------------------------------- milestone 2

from fastsar import tops as ftops  # noqa: E402


def test_leap_seconds_of_the_date(tmp_path):
    """gps_seconds takes the leap seconds of its date, 16 in 2014 and 17 in 2016 where 0.5 took 18 throughout: the burst ID
    counted from the manifest's ascending node (UTC) then follows the packets' times (GPS), and an SLC annotation's lines
    lie at theirs."""
    from fastsar import io
    for utc, gps in (('2014-10-03T05:12:33.250000', 1096348369.25), ('2015-06-30T23:59:59', 1119744015.0), ('2015-07-01T00:00:00Z', 1119744017.0),
                     ('2016-12-31T23:59:59', 1167264016.0), ('2017-01-01T00:00:00', 1167264018.0), ('2026-11-07T13:51:33.000000', 1478094711.0)):
        assert io.gps_seconds(utc) == gps, utc
        assert io._first_pulse('GPS', gps)['start'].startswith(utc.rstrip('Z'))
    with pytest.raises(ValueError, match='2011-05-01 is before 2012-07-01'):
        io.gps_seconds('2011-05-01')
    ids = []
    for day, gps in (('2014-10-03', 1096348369.25), ('2016-04-10', 1144300370.25), ('2026-06-21', 1466053971.25)):
        d = tmp_path / f'{day}.SAFE'
        d.mkdir()
        (d / 'manifest.safe').write_text(f'<s1:ascendingNodeTime>{day}T05:12:33.250000</s1:ascendingNodeTime>'
                                         '<safe:relativeOrbitNumber type="start">64</safe:relativeOrbitNumber>')
        m = io.sentinel1_manifest(str(d))
        ids.append([s1.burst_id(gps + dt, m['anx'], m['relative_orbit'], 'IW') for dt in np.arange(300.0, 320.0, 0.7)])
    assert ids[0] == ids[1] == ids[2]


def test_burst_ids_and_ew_names():
    """ESA's burst IDs of two real bursts (an S1D IW3 burst over Oklahoma, an S1C EW1 burst over Svalbard; mid sensing
    time and ascending node in GPS seconds, relative orbit) and one more per burst cycle; the EW subswaths' names."""
    assert s1.burst_id(1478306167.9432068, 1478305615.3953001, 107, 'IW') == 227880
    assert s1.burst_id(1478306167.9432068 + s1.BURST_CYCLE['IW'], 1478305615.3953001, 107, 'IW') == 227881
    assert s1.burst_id(1478588664.6683426, 1478587019.267488, 67, 'EW') == 129236
    assert [s1.SWATH_NAMES[k] for k in range(20, 25)] == ['EW1', 'EW2', 'EW3', 'EW4', 'EW5']
    assert all(f'EW{k}' in s1.ESA_PROCESSING for k in range(1, 6))


def test_ew_burst_read(tmp_path):
    """An EW look-alike: its bursts listed as EW1 and EW2, and the SLC grid at EW's line interval and sampling rate."""
    path = os.path.join(tmp_path, 's1z-ew-raw-s-hh-sim.dat')
    rng = np.random.default_rng(1)
    sim.write_sentinel1_tops(path, TARGETS[1:2], np.exp(1j * rng.uniform(0, 6.28, 1)), lat0, lon0, h0, heading,
                             bursts=((20, 400), (21, 160)), range_decimation=0)
    b = io.sentinel1_bursts(path)
    assert [(x['name'], x['index']) for x in b] == [('EW1', 0), ('EW2', 0)]
    _, meta = io.read_sentinel1(path, swath='EW1', burst=0, meta=True, height=h0)
    g = ftops.native_grid(meta, height=h0)
    dt, fs = s1.SLC_GRID['EW']
    assert np.allclose(np.diff(g['times']), dt, rtol=0, atol=1e-6) and np.allclose(np.diff(g['taus']), 1 / fs) and len(g['times']) > 10


def test_range_calibration(tops):
    """In IW and EW bursts the reader adds sentinel1.echo_delay_correction to the echoes' delays after the estimated
    internal delay (the look-alike's echoes arrive that much early), and not with an internal delay given."""
    _, m0 = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0, range_calibration=False)
    _, m1 = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0)
    _, m2 = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0, internal_delay=433e-9)
    assert m1['burst']['window'][0] - m0['burst']['window'][0] == pytest.approx(s1.echo_delay_correction('S1Z'), abs=1e-13)
    assert any('range calibration' in n for n in m1['notes']) and not any('range calibration' in n for n in m2['notes'])


def test_annotation_delay_corrected_alike(tops, tmp_path):
    """An SLC annotation's delay gets the same correction as the estimate in burst modes (the estimate is ESA's
    annotated delay), so the two give the same window when they agree."""
    ann = tmp_path / 's1z-iw2-slc-vv-ann.xml'
    ann.write_text('<product><generalAnnotation><replicaInformationList><replicaInformation><referenceReplica>'
                   '<timeDelay>4.33e-07</timeDelay></referenceReplica></replicaInformation></replicaInformationList>'
                   '</generalAnnotation></product>')
    _, m1 = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0)
    _, m3 = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0, internal_delay=str(ann))
    assert m3['burst']['window'][0] == pytest.approx(m1['burst']['window'][0], abs=0.05e-9)
    assert any('range calibration' in n for n in m3['notes'])


def test_echo_delay_correction():
    """Less ESA's SWST bias of the mission (AUX_INS swstBias), plus the reflectors' constant; a mission without a
    bias gets the constant alone."""
    for m, b in (('S1A', -8.2256909e-9), ('S1C', -5.9341056e-9), ('s1d', -6.4576909e-9)):
        assert s1.echo_delay_correction(m) == pytest.approx(-b + s1.RANGE_CALIBRATION['default'], abs=1e-15)
    assert s1.echo_delay_correction('S1Z') == s1.RANGE_CALIBRATION['default']


def _peak_time(p, rep, fs):
    """The correlation peak (s) of one pulse with the nominal chirp, a parabola through it (a sum of such peaks was
    the estimator before the replica's reconstruction)."""
    n = len(p)
    nfft = 1 << int(np.ceil(np.log2(n + len(rep))))
    x = np.abs(np.fft.ifft(np.fft.fft(p, nfft) * np.conj(np.fft.fft(rep, nfft)))[:n])
    m = int(np.argmax(x))
    a, b, c = x[m - 1], x[m], x[m + 1]
    return (m + 0.5 * (a - c) / (a - 2 * b + c)) / fs


@pytest.mark.parametrize('combo', ['CD', 'AB'])
def test_replica_delay_dispersive_paths(combo):
    """The internal delay is that of the replica the calibration pulses reconstruct, not the sum of their own peak
    times: with a path that tilts the band's amplitude and one that disperses it (group delay +-20 ns over the band)
    in the tx pulse, and the tilt alone in the epdn pulse, the replica holds the dispersive path once and its delay
    is the pure delays' combination; the sum of peaks is 2.5 ns off here, 2.1 ns of it with the peaks upsampled."""
    fs = s1.sampling_frequency(0)
    rep = s1.chirp(-25e6, 50e6 / 40e-6, 40e-6, fs).astype(np.complex128)
    n = len(rep) + 512
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.fftfreq(nfft, 1 / fs)
    tilt = 10.0 ** (6.0 * f / 25e6 / 20.0)                 # +-6 dB across the band, amplitude only
    disp = np.exp(-1j * np.pi * (20e-9 / 25e6) * f ** 2)   # group delay 20 ns per 25 MHz from the band's center
    C_ = np.fft.fft(rep, nfft)
    pulse = lambda H, d: np.fft.ifft(C_ * H * np.exp(-2j * np.pi * f * d))[:n]
    a, c, b = 430e-9, 428e-9, 425e-9
    pulses = {8: pulse(tilt * disp, a), 9: pulse(1.0, c), 10: pulse(tilt, b)}
    want = a + c - b
    if combo == 'AB':
        e, g = 395e-9, 391e-9
        pulses.update({11: pulse(disp * disp, e), 12: pulse(disp, g)})   # one dispersion more in ta than in apdn
        want = want + e - g
        replica = s1.REPLICA_AB
    else:
        replica = s1.REPLICA_CD
    # the replica holds the dispersion once (and once more in AB), whose magnitude is centered on the band: its peak is
    # the pure delays' combination
    got = s1.replica_delay(pulses, replica, rep, fs)
    assert got == pytest.approx(want, abs=0.05e-9)
    old = sum(sign * _peak_time(pulses[st], rep, fs) for st, sign in replica.items())
    assert abs(old - want) > 1e-9


def test_replica_delay_subsample():
    """A pulse's correlation peak placed by a parabola through three samples 8.9 ns apart is biased by where the peak
    falls between them, and more so on a tilted and dispersed pulse such as Sentinel-1's; the replica's delay is
    found on a grid 8 times finer. With that shape in the tx and epdn paths (where it cancels) and their delays 0.3
    and 0.7 of a sample past a sample, the reconstruction returns the delays' combination; the sum of native-rate
    peaks is 0.5 ns off (on Sentinel-1 products the same sum, upsampled, gives ESA's annotated delay to 0.06 ns)."""
    fs = s1.sampling_frequency(0)
    rep = s1.chirp(-25e6, 50e6 / 40e-6, 40e-6, fs).astype(np.complex128)
    n = len(rep) + 512
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.fftfreq(nfft, 1 / fs)
    shape = 10.0 ** (3.0 * f / 25e6 / 20.0) * np.exp(-1j * np.pi * (10e-9 / 25e6) * f ** 2)
    C_ = np.fft.fft(rep, nfft)
    pulse = lambda H, d: np.fft.ifft(C_ * H * np.exp(-2j * np.pi * f * d))[:n]
    a, b, c = 48.3 / fs, 47.7 / fs, 428e-9
    pulses = {8: pulse(shape, a), 9: pulse(1.0, c), 10: pulse(shape, b)}
    want = a + c - b
    assert s1.replica_delay(pulses, s1.REPLICA_CD, rep, fs) == pytest.approx(want, abs=0.01e-9)
    old = sum(sign * _peak_time(pulses[st], rep, fs) for st, sign in s1.REPLICA_CD.items())
    assert abs(old - want) > 0.4e-9


def test_internal_delay_of_packets(tops):
    """On the look-alike's calibration packets (every type the chirp at the internal delay, 10-bit samples) the
    reconstruction returns the delay with either combination of pulses."""
    data, _ = io._sentinel1_data(tops['path'], None)
    hdr = s1.parse_packets(data)
    k = int(np.nonzero(hdr['signal_type'] == 0)[0][0])
    for mission in ('S1A', 'S1C'):
        d, used = s1.internal_delay(data, hdr, k, mission=mission)
        assert d == pytest.approx(433e-9, abs=0.05e-9) and used > 0


def test_native_grid(tops):
    """The burst's SLC grid by ESA's definitions: lines at IW's interval whose mid-range points the burst's pulses
    hold with the whole processed band, samples at IW's SLC rate from the window's start."""
    _, meta = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0)
    g = ftops.native_grid(meta, height=h0)
    dt, fs = s1.SLC_GRID['IW']
    assert np.allclose(np.diff(g['times']), dt, rtol=0, atol=1e-6) and np.allclose(np.diff(g['taus']), 1 / fs)
    assert g['taus'][0] == pytest.approx(meta['burst']['window'][0], abs=1e-15)
    pts = ftops.zero_doppler_grid(meta, g['times'], g['ranges'][[len(g['ranges']) // 2]], height=h0)[:, 0]
    az, _ = ftops.scores(meta, pts)
    assert len(g['times']) > 20 and az.max() <= 1.0 + 1e-6


def _ground_grid(meta, nx=256, ny=512, spx=4.0, spy=2.0):
    truth = (sim.to_ecf(TARGETS, lat0, lon0, h0, heading) - meta['origin']) @ meta['R'].T
    e1 = np.r_[meta['tx'][-1, :2] - meta['tx'][0, :2], 0.0]
    e1 /= np.linalg.norm(e1)
    e2 = np.array([-e1[1], e1[0], 0.0])
    if (truth[1] - meta['tx'][len(meta['tx']) // 2]) @ e2 < 0:
        e2 = -e2
    origin = truth[1] - nx / 2 * spx * e1 - ny / 2 * spy * e2
    return origin, nx, ny, spx, spy, e1, e2


@pytest.mark.parametrize('backend, precision', [('cpu', 'float64'), ('cpu', 'float32'), ('cuda', 'float32')])
def test_burst_former(tops, backend, precision, monkeypatch):
    """BurstFormer on a ground grid: backproject's float64 image at the same points with the same beam (the same
    kernel in float64; -60 dB by block in single precision on either device), the target at its pixel; with a mask
    only the blocks that hold it, the same pixels; the same without pulse gating; the profiles kept between calls."""
    if not _have(backend):
        pytest.skip(f'{backend} not available')
    col, meta = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0, troposphere='model')
    meta.pop('troposphere')                  # the kernels against each other (each block's troposphere: its own test)
    origin, nx, ny, spx, spy, e1, e2 = _ground_grid(meta, 200, 320, 10.0, 4.0)
    host = lambda a: a.get() if hasattr(a, 'get') else a
    f = ftops.BurstFormer(col, meta, backend=backend, bandwidth=BAND, precision=precision)
    a = host(f.plane(origin, nx, ny, spx, spy, e1, e2))
    pts = origin + np.arange(nx)[:, None, None] * spx * e1 + np.arange(ny)[None, :, None] * spy * e2
    b = backproject(col['S'], meta['tx'], col['fmin'], col['df'], pts, rcv=meta['rcv'], ref=meta['ref'], backend='cpu', window=False,
                    beam=s1.tops_beam(meta, bandwidth=BAND, window=1.0))
    assert _err_db(a, b) < (-150 if precision == 'float64' else -60)
    assert np.unravel_index(np.argmax(np.abs(a)), a.shape) == (nx // 2, ny // 2)
    m = np.zeros((nx, ny), bool)
    m[90:110, 150:170] = True
    n_chunks = len(f._rc)
    c = host(f.plane(origin, nx, ny, spx, spy, e1, e2, mask=m))
    assert np.array_equal(c[m], a[m]) and 0 < np.mean(c != 0) < 0.25 and len(f._rc) == n_chunks
    monkeypatch.setenv('FASTSAR_BEAM_GATE', '0')
    g = host(f.plane(origin, nx, ny, spx, spy, e1, e2))
    monkeypatch.delenv('FASTSAR_BEAM_GATE')
    assert np.abs(g - a).max() <= 1e-5 * np.abs(a).max()
    f.release()
    assert not f._rc
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as ex:                        # one former asked from several threads, its profiles not made yet
        assert all(np.array_equal(host(v), a) for v in ex.map(lambda _: f.plane(origin, nx, ny, spx, spy, e1, e2), range(6)))
    f.release()
    if precision == 'float32':
        assert np.array_equal(ftops.ground_burst(col, meta, origin, nx, ny, spx, spy, e1, e2, backend=backend, bandwidth=BAND), a)
    # the other windows and options of the single-precision kernels against float64
    for kw in (dict(window=('hamming', 0.75)), dict(antenna_length=None), dict(moving_receiver=False, doppler_shift=False)):
        x = host(ftops.BurstFormer(col, meta, backend=backend, bandwidth=BAND, precision=precision, **kw).plane(origin, 64, 64, spx, spy, e1, e2, None))
        y = ftops.BurstFormer(col, meta, backend='cpu', bandwidth=BAND, precision='float64', **kw).plane(origin, 64, 64, spx, spy, e1, e2)
        assert _err_db(x, y) < (-150 if precision == 'float64' else -55), kw


def _aux_files(tmp_path, swaths=('IW2',), phi=0.0, slope=0.0, element=None, rx=None):
    """AUX_CAL and AUX_INS look-alikes: for each swath an elevation pattern of phase phi and of modulus one, or of
    `slope` dB (two way) per degree; element: an azimuth element pattern (two-way dB at the angles -3, 0, 3 degrees);
    rx: (gain trend coefficients, gain overshoot coefficients) of the receiver's gain variation, receiving V."""
    m = 10.0 ** (slope * (np.arange(601) - 300) * 0.05 / 10.0)
    vals = ' '.join(f'{a * np.cos(phi):.9f} {a * np.sin(phi):.9f}' for a in m)
    el = ('' if element is None else '<azimuthAntennaElementPattern><azimuthAngleIncrement>3.0</azimuthAngleIncrement>'
          f'<values count="3">{" ".join(str(v) for v in element)}</values></azimuthAntennaElementPattern>')
    cal = tmp_path / 's1z-aux-cal.xml'
    cal.write_text('<auxiliaryCalibration><calibrationParamsList>' + ''.join(
        f'<calibrationParams><swath>{sw}</swath><polarisation>VV</polarisation><elevationAntennaPattern><elevationAngleIncrement>0.05'
        f'</elevationAngleIncrement><values count="1202">{vals}</values></elevationAntennaPattern>{el}</calibrationParams>' for sw in swaths)
        + '</calibrationParamsList></auxiliaryCalibration>')
    rxv = ('' if rx is None else '<swathParamsList>' + ''.join(
        f'<swathParams><swath>{sw}</swath><rxVariationCorrectionParamsList count="1"><rxVariationCorrectionParams><rxPolarisation>V'
        f'</rxPolarisation><gainTrendCoefficients count="8">{" ".join(repr(float(v)) for v in rx[0])}</gainTrendCoefficients>'
        f'<gainOvershootCoefficients count="5">{" ".join(repr(float(v)) for v in rx[1])}</gainOvershootCoefficients>'
        '</rxVariationCorrectionParams></rxVariationCorrectionParamsList></swathParams>' for sw in swaths) + '</swathParamsList>')
    ins = tmp_path / 's1z-aux-ins.xml'
    ins.write_text('<auxiliaryInstrument><radarFrequency>5405000454.33435</radarFrequency><deltaTSuppr>1.0656799e-06</deltaTSuppr>'
                   '<deltaTXLatch>1.438696e-06</deltaTXLatch><referenceAntennaAngle>29.45</referenceAntennaAngle><referenceHeight>711700'
                   '</referenceHeight><rollSteeringSensitivity>5.66e-005</rollSteeringSensitivity><swstBias>-6.4e-09</swstBias>'
                   f'<azimuthTimeBias>-6.6e-05</azimuthTimeBias>{rxv}</auxiliaryInstrument>')
    return str(cal), str(ins)


@pytest.mark.parametrize('chirp_us, prf, band', [(20.0, 1450.0, 40e6), (32.0, 1700.0, 30e6)])
def test_radiometry(tmp_path, chirp_us, prf, band):
    """The radiometric factor undoes the processing gain: a point's image is its raw echo's amplitude (at the beam's
    center) times the chirp's samples, the window's samples and the pulses that hold it in the band, whatever the
    chirp, the PRF and the band; with a flat elevation pattern the factor is the rest of its formula."""
    path = os.path.join(tmp_path, 's1z-iw-raw-s-vv-one.dat')
    sim.write_sentinel1_tops(path, np.zeros((1, 3)), np.ones(1, complex), lat0, lon0, h0, heading, bursts=((11, 500),), prf=prf,
                             bandwidth=band, chirp_duration=chirp_us * 1e-6, range_decimation=0)
    col, meta = io.read_sentinel1(path, swath='IW2', burst=0, meta=True, height=h0, troposphere='model')
    b = meta['burst']
    # the raw echo's amplitude where the beam center crosses the target (the pattern's maximum)
    data, _ = io._sentinel1_data(path, None)
    hdr = s1.parse_packets(data)
    echo = np.nonzero((hdr['signal_type'] == 0) & (hdr['quads'] > 0))[0]
    z, _ = s1.decode_user_data(data, hdr, echo)
    amp = np.sort(np.abs(z), axis=1)[:, -b['chirp_samples'] // 2:].mean(1).max()
    x = (sim.to_ecf(np.zeros((1, 3)), lat0, lon0, h0, heading) - meta['origin']) @ meta['R'].T
    f = ftops.BurstFormer(col, meta, backend='cpu', bandwidth=BAND)
    e1 = np.r_[meta['tx'][-1, :2] - meta['tx'][0, :2], 0.0]
    e1 /= np.linalg.norm(e1)
    e2 = np.array([-e1[1], e1[0], 0.0])
    img = f.plane(x[0] - 8 * 2.0 * e1 - 8 * 1.0 * e2, 16, 16, 2.0, 1.0, e1, e2)
    mp = ftops._maps(meta, x, BAND)
    gain = b['chirp_samples'] * b['samples'] * 2 * mp['hw'][0]
    assert np.abs(img).max() / gain == pytest.approx(amp, rel=0.04)
    cal, ins = _aux_files(tmp_path)
    fac = ftops.radiometry(meta, x, cal, ins, bandwidth=BAND)[0]
    Br = abs(b['chirp_rate']) * b['chirp_length']
    want = (mp['R'][0] / 800e3) ** 2 / gain * np.sqrt(BAND / ftops._ground_speed(meta) * 2 * Br / 299792458.0)
    assert abs(fac) == pytest.approx(want, rel=1e-6) and s1.beta_constant(meta['collector'], 'IW') == (1.0, None)


def test_beam_gate_equivalent(tops, monkeypatch):
    """Exact backprojection with the beam skips the pulses whose beam misses a block of pixels: the same image."""
    col, meta = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0)
    origin, nx, ny, spx, spy, e1, e2 = _ground_grid(meta, 64, 128, 40.0, 10.0)
    from fastsar.bp import plane_points
    pts = plane_points(nx, ny, spx, spy, e1, e2) + origin + nx / 2 * spx * e1 + ny / 2 * spy * e2
    beam = s1.tops_beam(meta, bandwidth=BAND)
    for backend in [b for b in ('cpu', 'cuda') if _have(b)]:
        a = backproject(col['S'], meta['tx'], col['fmin'], col['df'], pts, rcv=meta['rcv'], ref=meta['ref'], backend=backend, beam=beam)
        monkeypatch.setenv('FASTSAR_BEAM_GATE', '0')
        b = backproject(col['S'], meta['tx'], col['fmin'], col['df'], pts, rcv=meta['rcv'], ref=meta['ref'], backend=backend, beam=beam)
        monkeypatch.delenv('FASTSAR_BEAM_GATE')
        assert np.abs(a - b).max() <= 1e-5 * np.abs(b).max(), backend


def _line_orbit(path):
    """State vectors of the look-alike's straight track, every second from well before to well after its packets
    (its own position records span only the packets, and an SLC grid's zero-Doppler times reach beyond them)."""
    data, _ = io._sentinel1_data(path, None)
    t, p, _ = s1.orbit_from_packets(s1.parse_packets(data))
    tc = t.mean()
    c = np.linalg.lstsq(np.stack([np.ones_like(t), t - tc], 1), p, rcond=None)[0]
    tt = np.arange(np.floor(t[0]) - 5.0, t[-1] + 6.0, 1.0)
    return tt, c[0] + (tt - tc)[:, None] * c[1], np.repeat(c[1][None], len(tt), 0)


def test_write_slc_is_fast(tops, tmp_path):
    """Writing a burst's SICD takes a fraction of a second: 0.4 computed the 3 dB width of each window by summing
    82 million cosines (650 MB of temporaries), 3 s per file on a quiet machine and over 20 s on a busy one; the
    widths now come from the response's closed form, with the same values."""
    import time
    from fastsar import _sicdxml
    col, meta = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0, troposphere=False,
                                  orbit=_line_orbit(tops['path']))
    g = ftops.native_grid(meta, height=h0)
    pts = ftops.zero_doppler_grid(meta, g['times'], g['ranges'], height=h0)
    img = np.zeros(pts.shape[:2], np.complex64)
    img[img.shape[0] // 2, img.shape[1] // 2] = 1.0
    res = dict(image=img, grid=g, burst=meta['burst'], notes=meta['notes'], meta=meta, points=pts)
    _sicdxml.hamming_width.cache_clear()
    t0 = time.perf_counter()
    files = ftops.write_slc(str(tmp_path / 'burst'), res, formats=('sicd',), height=h0)
    dt = time.perf_counter() - t0
    print(f'  write_slc of a {img.shape[0]} x {img.shape[1]} burst: {dt:.3f} s')
    assert dt < 1.0 and os.path.getsize(files[0]) > img.size * 8
    assert _sicdxml.hamming_width(1.0) == 0.886 and _sicdxml.hamming_width(0.54) == pytest.approx(1.303)
    assert _sicdxml.hamming_width(0.75) == pytest.approx(1.0006)


def test_slc_burst_and_deramp(tops, tmp_path):
    """The burst on its native SLC grid with ESA's processing; the target's azimuth spectrum is centered where
    slc_doppler says (modulo the line rate); write_slc's GeoTIFF and sidecar read back."""
    col, meta = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0, troposphere=False,
                                  orbit=_line_orbit(tops['path']))
    g = ftops.native_grid(meta, height=h0)
    pts = ftops.zero_doppler_grid(meta, g['times'], g['ranges'], height=h0)
    img = ftops.slc_burst(col, meta, pts, ranges=g['ranges'], backend='cpu', bandwidth=BAND, window=1.0)
    i, j = np.unravel_index(np.argmax(np.abs(img)), img.shape)
    a = img[:, j]
    lag = np.sum(a[1:] * np.conj(a[:-1]))
    f_meas = np.angle(lag) / (2 * np.pi * g['dt'])
    d = ftops.slc_doppler(meta, g, height=h0, step=(1, 8))
    f_geo = d['doppler'][i, np.argmin(np.abs(d['samples'] - j))]
    prf = 1 / g['dt']
    assert abs((f_meas - f_geo + prf / 2) % prf - prf / 2) < 15.0, (f_meas, f_geo)
    res = dict(image=img, grid=g, burst=meta['burst'], notes=meta['notes'], meta=meta, points=pts)
    files = ftops.write_slc(str(tmp_path / 'burst'), res, formats=('sicd', 'geotiff'), height=h0)
    import json
    import rasterio
    from fastsar.io import local_to_ecf
    # the SICD: rows along range, columns along time; its own projection returns the grid's points and the target
    pix, sm = io.read_sicd(files[0], native=True)
    assert np.array_equal(pix, img.T) and str(sm.Grid.Type) == 'RGZERO' and str(sm.ImageFormation.ImageFormAlgo) == 'RMA'
    L, N = img.shape
    rc = np.array([[5.0, 3.0], [N // 2, L // 2], [N - 4.0, L - 6.0], [float(j), float(i)]])
    want = local_to_ecf(pts[rc[:, 1].astype(int), rc[:, 0].astype(int)], meta)
    got = sm.project_image_to_ground(rc, hae0=h0)
    assert np.linalg.norm(got - want, axis=1).max() < 0.05
    assert np.linalg.norm(sim.to_ecf(TARGETS, lat0, lon0, h0, heading) - got[3], axis=1).min() < 10.0
    fit = ftops.slc_sicd(res)[2]
    assert fit['time_coa_s'] < 1e-4 and fit['doppler_hz'] < 1.0 and fit['drsf'] < 1e-6, fit
    with rasterio.open(files[1]) as src:
        back = src.read(1)
        assert len(src.gcps[0]) > 0
    with open(files[2]) as fh:
        side = json.load(fh)
    assert np.array_equal(back, img) and side['lines'] == img.shape[0] and len(side['deramp']['kt_hz_per_s']) > 1


def test_slc_heights(tops):
    """An SLC grid's points at heights per pixel: each at its slant range from the orbit at its zero-Doppler time
    and at its own height, whether the heights come as an array or as a function of latitude and longitude."""
    from fastsar.io import local_to_ecf, ecf_to_geodetic
    from fastsar.raw import hermite_orbit
    _, meta = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0)
    g = ftops.native_grid(meta, height=h0)
    t, r = g['times'][::20], g['ranges'][::7]
    H = h0 + 400.0 * np.sin(np.arange(len(t))[:, None] / 3.0) * np.cos(np.arange(len(r))[None, :] / 5.0)
    X = local_to_ecf(ftops.zero_doppler_grid(meta, t, r, height=H), meta)
    a, v = hermite_orbit(*meta['orbit'])(t)
    w = X - a[:, None, :]
    assert np.abs(np.linalg.norm(w, axis=-1) - r[None, :]).max() < 1e-6
    assert np.abs(np.einsum('lnk,lk->ln', w, v)).max() / np.linalg.norm(v[0]) < 1e-5          # zero Doppler
    assert np.abs(ecf_to_geodetic(X.reshape(-1, 3))[2].reshape(H.shape) - H).max() < 1e-3
    dem = lambda lat, lon: h0 + 300.0 * np.sin(np.radians(lat) * 4000.0)
    Y = local_to_ecf(ftops.zero_doppler_grid(meta, t, r, height=dem), meta)
    lat, lon, h = ecf_to_geodetic(Y.reshape(-1, 3))
    assert np.abs(h - dem(lat, lon)).max() < 1e-2 and np.abs(np.linalg.norm(Y - a[:, None, :], axis=-1) - r[None, :]).max() < 1e-6


def test_slc_heights_on_steep_ground(tops):
    """The same where the ground is steep: slopes across the track up to 0.6, where four steps left points up to hundreds of
    meters off the surface; pixels without a height and those that show a step's face are NaN and counted."""
    from fastsar.io import local_to_ecf, ecf_to_geodetic, geodetic_to_ecf
    from fastsar.raw import hermite_orbit
    _, meta = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0)
    g = ftops.native_grid(meta, height=h0)
    t, r = g['times'][::20], g['ranges'][::7]
    a, v = hermite_orbit(*meta['orbit'])(t)
    m = ecf_to_geodetic(local_to_ecf(ftops.zero_doppler_grid(meta, t, r, height=h0), meta).reshape(-1, 3))
    lat0, lon0 = np.mean(m[0]), np.mean(m[1])
    c, s = geodetic_to_ecf(lat0, lon0, 0.0), None
    left = np.cross(a[0] - c, v[0])
    left /= np.linalg.norm(left)
    x = lambda la, lo: (geodetic_to_ecf(la, lo, np.zeros(np.shape(la))) - c) @ left                 # m across the track
    for slope in (0.1, 0.3, 0.6):
        dem = lambda la, lo: h0 + 300.0 + slope * 200.0 * np.sin(x(la, lo) / 200.0)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            Y = local_to_ecf(ftops.zero_doppler_grid(meta, t, r, height=dem), meta)
        la, lo, h = ecf_to_geodetic(Y.reshape(-1, 3))
        w = Y - a[:, None, :]
        assert np.abs(h - dem(la, lo)).max() < 3e-3, slope
        assert np.abs(np.linalg.norm(w, axis=-1) - r[None, :]).max() < 1e-6
        assert np.abs(np.einsum('lnk,lk->ln', w, v)).max() / np.linalg.norm(v[0]) < 1e-4
    # half the scene without a height; and a step of 200 m, whose face some pixels show
    hole = lambda la, lo: np.where(x(la, lo) > 0, np.nan, h0 + 50.0)
    with pytest.warns(FastSARWarning, match='the surface has no height') as got:
        Y = ftops.zero_doppler_grid(meta, t, r, height=hole)
    none = ~np.isfinite(Y).all(-1)
    assert 0.2 < none.mean() < 0.8 and f'{none.sum()} of {none.size} points' in str(got[0].message)
    la, lo, h = ecf_to_geodetic(local_to_ecf(Y[~none], meta))
    assert np.abs(h - h0 - 50.0).max() < 3e-3 and x(la, lo).max() <= 0
    seen = []
    for sg in (1, -1):
        step = lambda la, lo: h0 + np.where(sg * x(la, lo) > 0, 200.0, 0.0)
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter('always')
            Y = ftops.zero_doppler_grid(meta, t, r, height=step)
        none = ~np.isfinite(Y).all(-1)
        assert any('zero_doppler_grid' in str(q.message) and str(int(none.sum())) in str(q.message) for q in got) == bool(none.any())
        la, lo, h = ecf_to_geodetic(local_to_ecf(Y[~none], meta))
        assert np.abs(h - step(la, lo)).max() < 3e-3
        seen.append(int(none.sum()))
    assert min(seen) == 0 < max(seen)                                  # the face turned to the radar lays over; the other shows


def test_slc_burst_leaves_points_without_a_position_empty(tops):
    col, meta = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0)
    g = ftops.native_grid(meta, height=h0)
    pts = ftops.zero_doppler_grid(meta, g['times'][::60], g['ranges'][:40], height=h0)
    ref = ftops.slc_burst(col, meta, pts, ranges=g['ranges'][:40], backend='cpu')
    pts[1, 3:9] = np.nan
    img = ftops.slc_burst(col, meta, pts, ranges=g['ranges'][:40], backend='cpu')
    keep = np.isfinite(pts).all(-1)
    assert not img[~keep].any() and np.abs(img - ref)[keep].max() < 1e-4 * np.abs(ref).max() and np.isfinite(img).all()


def test_aux_range_gain(tmp_path):
    """ESA's range gain from AUX_CAL and AUX_INS look-alikes: with a pattern of modulus one and phase phi the
    correction is exp(-j phi) times the range spreading loss (R / 800 km)^1.5, or exp(-j phi) alone without it."""
    phi = 0.3
    cal, ins = _aux_files(tmp_path, phi=phi)
    c = s1.read_aux_cal(cal)
    i = s1.read_aux_ins(ins)
    assert ('IW2', 'VV') in c and len(c[('IW2', 'VV')][0]) == 601 and i['roll'] == (29.45, 711700.0, 5.66e-5)
    meta = dict(burst=dict(name='IW2'), tx=np.array([[0.0, 0.0, 700e3]] * 3), rcv=np.array([[0.0, 0.0, 700e3]] * 3),
                origin=np.array([6378137.0, 0.0, 0.0]), R=np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]))
    pts = np.array([[0.0, 300e3, 0.0], [0.0, 400e3, 0.0]])
    gn = s1.range_gain(meta, pts, c, i, 'VV')
    from fastsar.io import local_to_ecf
    R = np.linalg.norm(local_to_ecf(pts, meta) - local_to_ecf(meta['tx'][1], meta), axis=1)
    assert np.allclose(gn, np.exp(-1j * phi) * (R / 800e3) ** 1.5, rtol=1e-6)
    assert np.allclose(s1.range_gain(meta, pts, c, i, 'VV', spreading=False), np.exp(-1j * phi), rtol=1e-6)


def test_receiver_gain(tops, tmp_path):
    """ESA's model of the receiver's gain over the sampling window: the trend in dB against the time since the end
    of the pulse, the overshoot against the time since the first sample; read from an AUX_INS look-alike, the reader
    divides it out of the raw samples."""
    ts = np.arange(64) / 50.0                                   # microseconds at 50 MHz
    co = (np.array([-1.5, 0, 0, 0, 0, 3.0, 0, 0]), np.array([0.2, 0.05, 0.1, 0.004, 0.3]))
    g = s1.receiver_gain(co, 100e-6, 50e-6, 64, 50e6)
    assert np.allclose(20 * np.log10(g), -0.5 + 0.2 * np.exp(-0.05 * ts) * np.sin(0.004 * ts + 0.3) + 0.1, atol=1e-9)
    ramp = (np.array([0.0, 1e-3, 0, 0, 0, 1.0, 0, 0]), np.zeros(5))
    t1 = ts[:4] + (100e-6 + s1.T_SUPPRESSED - 50e-6) * 1e6
    assert np.allclose(20 * np.log10(s1.receiver_gain(ramp, 100e-6, 50e-6, 4, 50e6)), 1e-3 * t1, atol=1e-12)
    flat = (np.array([-3.0, 0, 0, 0, 0, 3.0, 0, 0]), np.zeros(5))              # -1 dB over the whole window
    _, ins = _aux_files(tmp_path, rx=flat)
    assert np.allclose(s1.read_aux_ins(ins)['rx_variation'][('IW2', 'V')][0], flat[0])
    col0, _ = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0)
    col1, m1 = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0, aux_ins=ins)
    assert np.allclose(col1['S'], col0['S'] * 10 ** (1 / 20), rtol=1e-5, atol=1e-6 * np.abs(col0['S']).max())
    assert any('gain variation divided out' in n for n in m1['notes'])
    _, m2 = io.read_sentinel1(tops['path'], swath='IW1', burst=0, meta=True, height=h0, aux_ins=ins)
    assert any('no receiver gain variation' in n for n in m2['notes'])


def _aux_pp1(tmp_path, gains=(3.0e6, 3.1e6, 3.3e6, 3.4e6), flag='true'):
    """An AUX_PP1 look-alike: the IW SLC product's gains of IW2 (HH, HV, VV, VH) and its flag for the nadir (None:
    no flag, as in the files of 2024)."""
    f = '' if flag is None else f'<geodeticElevationAnglesFlag>{flag}</geodeticElevationAnglesFlag>'
    blk = lambda pid, g: (f'<product><productId>{pid}</productId><slcProcParams>{f}<swathParamsList count="1"><swathParams><swath>IW2'
                          f'</swath><gain count="4">{" ".join(repr(float(v)) for v in g)}</gain></swathParams></swathParamsList>'
                          '</slcProcParams></product>')
    path = tmp_path / 's1z-aux-pp1.xml'
    path.write_text('<l1ProcessorParams><productList>' + blk('IW_GRDH_1', [1.0] * 4) + blk('IW_SLC__1', gains) + '</productList></l1ProcessorParams>')
    return str(path)


def test_aux_pp1(tops, tmp_path, monkeypatch):
    """ESA's processor parameters: the SLC product's gain of each swath and polarisation and the flag for the nadir;
    with them the radiometric factor takes the beam's gain relative to its mode; the constants per mission and mode;
    the elevation angle counted from the ellipsoid's normal or from the Earth's center."""
    pp = s1.read_aux_pp1(_aux_pp1(tmp_path))
    assert pp['gain'][('IW2', 'VV')] == 3.3e6 and pp['gain'][('IW2', 'HH')] == 3.0e6 and pp['geodetic'] == {'IW': True}
    for flag, want in (('false', False), (None, None)):
        d = tmp_path / f'flag_{flag}'
        d.mkdir()
        assert s1.read_aux_pp1(_aux_pp1(d, flag=flag))['geodetic'] == {'IW': want}
        # the nadir: the file's flag where it has one, else the mission's convention (a Sentinel-1C file from before
        # the flag counts along the ellipsoid's normal, as Sentinel-1C's later files say; Sentinel-1A from the center)
        p = s1.read_aux_pp1(_aux_pp1(d, flag=flag))
        assert s1.elevation_nadir('S1C', p, 'IW') == ('geocentric' if flag == 'false' else 'geodetic')
        assert s1.elevation_nadir('S1A', p, 'IW') == 'geocentric'
    assert s1.elevation_nadir('S1A', pp, 'IW') == 'geodetic' and s1.elevation_nadir('S1A', pp, 'EW') == 'geocentric'
    assert s1.elevation_nadir('s1d') == 'geodetic' and s1.elevation_nadir('S1A') == 'geocentric' and s1.elevation_nadir(None) == 'geodetic'
    assert s1.elevation_nadir('S1B') == 'geocentric'
    cal, ins = _aux_files(tmp_path, slope=2.0)
    col, meta = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0)
    x = (sim.to_ecf(np.zeros((1, 3)), lat0, lon0, h0, heading) - meta['origin']) @ meta['R'].T
    plain = ftops.radiometry(meta, x, cal, ins, bandwidth=BAND)[0]
    gained = ftops.radiometry(meta, x, cal, ins, bandwidth=BAND, aux_pp1=pp)[0]
    # the beam's gain against the mode's mean over its swaths and HH, VV (here IW2's two): sqrt(3.3 / 3.0)
    assert gained / plain == pytest.approx(np.sqrt(3.3 / 3.0), rel=1e-6) and s1.beam_gain(pp, 'IW2', 'HH') == pytest.approx(np.sqrt(3.0 / 3.3))
    # the constants: a mission's own mode, the other mode's with the difference between modes, none
    k, src = s1.beta_constant('s1c', 'ew')
    assert 20 * np.log10(k) == pytest.approx(s1.BETA_CALIBRATION[('S1C', 'EW')]) and src == 'S1C EW'
    k, src = s1.beta_constant('S1A', 'EW')
    assert 20 * np.log10(k) == pytest.approx(184.41) and src == 'S1A EW'
    monkeypatch.setitem(s1.BETA_CALIBRATION, ('S1X', 'IW'), 200.0)             # a mission with one mode's constant
    k, src = s1.beta_constant('S1X', 'EW')
    assert 20 * np.log10(k) == pytest.approx(200.0 + s1.EW_OVER_IW) and 'not checked on S1X' in src
    assert s1.beta_constant('S1B', 'IW') == (1.0, None) and s1.beta_constant('S1A', 'S3') == (1.0, None)
    with pytest.raises(ValueError, match='IW and EW'):
        s1.beam_gain(pp, 'S3', 'VV')
    c = s1.read_aux_cal(cal)
    c[('IW2', 'XX')] = c[('IW2', 'VV')]
    with pytest.raises(ValueError, match='no gain'):
        ftops.radiometry(dict(meta, polarization='XX'), x, c, ins, bandwidth=BAND, aux_pp1=pp)
    g = lambda n: np.abs(s1.range_gain(meta, x, cal, ins, 'VV', spreading=False, nadir=n))[0]
    # the two nadirs are 0.18 degrees apart at this latitude, about a quarter of it across the track: 0.04 degrees
    # of look angle, 0.08 dB of this pattern (2 dB per degree)
    assert g(None) == g('geodetic') and 0.05 < abs(20 * np.log10(g('geocentric') / g('geodetic'))) < 0.12
    with pytest.raises(ValueError, match='nadir'):
        g('down')


def _quaternion(M):
    """The quaternion (scalar first) of a rotation matrix."""
    w = 0.5 * np.sqrt(max(0.0, 1 + M[0, 0] + M[1, 1] + M[2, 2]))
    return np.array([w, (M[2, 1] - M[1, 2]) / (4 * w), (M[0, 2] - M[2, 0]) / (4 * w), (M[1, 0] - M[0, 1]) / (4 * w)])


def test_attitude_roll():
    """The packets' attitude: the quaternion words parsed, the inertial frame turned to the Earth's, and the roll
    of a body whose z axis is 30.1 degrees from the geodetic nadir about its x axis."""
    E = s1.eci_to_ecef(1261915218.0)                            # 2020-01-01 12:00:00 UTC
    assert np.allclose(E @ E.T, np.eye(3), atol=1e-12)
    # Greenwich mean sidereal time, 280.6146 degrees, less 20 years of precession in right ascension, 0.2563
    assert np.degrees(np.arctan2(E[0, 1], E[0, 0])) % 360 == pytest.approx(280.358, abs=0.003)
    t = np.array([1.4780e9, 1.4780e9 + 1.0])
    pos = np.array([[4.0e6, -3.5e6, 4.6e6], [4.0e6 + 2e3, -3.5e6 + 5.5e3, 4.6e6 + 4.9e3]])
    pos *= (7.07e6 / np.linalg.norm(pos, axis=1))[:, None]
    vel = np.repeat(((pos[1] - pos[0]) / 1.0)[None], 2, 0)
    qs = []
    for k in range(2):
        lat, lon, _ = io.ecf_to_geodetic(pos[k])
        la, lo = np.radians(lat), np.radians(lon)
        nad = -np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
        x = vel[k] - (vel[k] @ nad) * nad
        x /= np.linalg.norm(x)
        u = np.cross(nad, x)
        r = np.radians(30.1 + 0.02 * k)
        M = np.stack([x, -np.sin(r) * nad + np.cos(r) * u, np.cos(r) * nad + np.sin(r) * u], 1)      # body axes, Earth-fixed
        assert np.allclose(s1.body_axes(t[k], _quaternion(s1.eci_to_ecef(t[k]).T @ M)), M, atol=1e-9)
        qs.append(_quaternion(s1.eci_to_ecef(t[k]).T @ M))
    orbit = (np.array([t[0] - 10.0, t[1] + 10.0]), np.stack([pos[0] - 10 * vel[0], pos[1] + 10 * vel[0]]), vel)
    assert s1.measured_roll((t, np.array(qs)), orbit, t[0] + 0.5) == pytest.approx(30.11, abs=2e-3)
    assert s1.measured_roll((t, np.array(qs)), orbit, t[0] + 60.0) is None
    # the words: 20 of each 64-packet cycle, indices 23 to 42
    raw = (np.array(qs[0], '>f4').tobytes() + np.array([1e-4, -9e-4, -5e-4], '>f4').tobytes() + b'\x00'
           + int(1478000000).to_bytes(4, 'big') + int(0.25 * 2 ** 24).to_bytes(3, 'big') + bytes(4))
    words = np.zeros(128, np.int64)
    words[22:42] = np.frombuffer(raw, '>u2')
    hdr = dict(subcom_index=np.tile(np.arange(1, 65), 2), subcom_word=words)
    ta, qa, om = s1.attitude_from_packets(hdr)
    assert len(ta) == 1 and ta[0] == 1478000000.25 and np.allclose(qa[0], qs[0], atol=1e-6) and np.allclose(om[0], [1e-4, -9e-4, -5e-4])


def test_descalloping(tops, tmp_path):
    """A steered beam keeps the pattern of the antenna's elements: 1 at broadside, -0.74 dB (two way) at 0.6 degrees
    for the default element, AUX_CAL's table when given; the radiometric factor divides its square root out at the
    angle the beam is steered to when it crosses each point."""
    assert s1.element_gain(0.0) == 1.0 and 10 * np.log10(s1.element_gain(np.radians(0.6))) == pytest.approx(-0.74, abs=0.01)
    assert 10 * np.log10(s1.element_gain(np.radians(1.5), (np.array([-3.0, 0.0, 3.0]), np.array([-6.0, 0.0, -6.0])))) == pytest.approx(-3.0)
    col, meta = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0)
    origin, nx, ny, spx, spy, e1, e2 = _ground_grid(meta, 8, 4, 400.0, 400.0)
    pts = (origin + (np.arange(nx)[:, None, None] * spx) * e1 + (np.arange(ny)[None, :, None] * spy) * e2).reshape(-1, 3)
    mp = ftops._maps(meta, pts, BAND)
    ok = np.isfinite(mp['pc'])
    bm = meta['beam']
    assert ok.sum() > 8 and np.ptp(mp['psi'][ok]) > 1e-3
    assert np.allclose(mp['psi'][ok], bm['rate'] * (np.interp(mp['pc'][ok], np.arange(len(bm['t'])), bm['t']) - bm['t_c']))
    f = ftops.radiometry(meta, pts, bandwidth=BAND, maps=mp)
    assert np.allclose(np.abs(f[ok]), 1 / np.sqrt(s1.element_gain(mp['psi'][ok])), rtol=1e-6) and (f[~ok] == 0).all()
    cal, ins = _aux_files(tmp_path)
    plain = ftops.radiometry(meta, pts, cal, ins, bandwidth=BAND, maps=mp)
    d = tmp_path / 'element'
    d.mkdir()
    cal2, ins2 = _aux_files(d, element=(-6.0, 0.0, -6.0))
    tab = ftops.radiometry(meta, pts, cal2, ins2, bandwidth=BAND, maps=mp)
    want = np.sqrt(s1.element_gain(mp['psi'][ok]) / 10 ** (-2.0 * np.abs(np.degrees(mp['psi'][ok])) / 10))
    assert np.allclose(np.abs(tab[ok] / plain[ok]), want, rtol=1e-5)


def test_band_gain(tops, tmp_path):
    """What the antenna's azimuth pattern lets through a weighted band beyond the uniform aperture's that the kernel
    divides by: nothing when the pattern is that aperture's, more for a wider pattern and more of it for an
    unweighted band than a Hamming one; the radiometric factor takes the difference from ESA's band and window out."""
    col, meta = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0)
    ang = np.arange(-1.0, 1.0001, 0.005)
    lam = 299792458.0 / s1.F_CARRIER
    model = (ang, 40 * np.log10(np.abs(np.sinc(12.3 / lam * np.sin(np.radians(ang)))) + 1e-30))
    wide = (ang, 40 * np.log10(np.abs(np.sinc(11.6 / lam * np.sin(np.radians(ang)))) + 1e-30))
    R = np.array([8.0e5, 8.5e5, 9.0e5])
    be, ae, _ = s1.ESA_PROCESSING['IW2']
    assert np.allclose(ftops._band_gain(meta, model, be, 1.0, R), 1.0, atol=2e-3)          # a table every 0.005 degrees
    assert np.allclose(ftops._band_gain(meta, model, be, ae, R), 1.0, atol=2e-3)
    flat, ham = ftops._band_gain(meta, wide, be, 1.0, R), ftops._band_gain(meta, wide, be, ae, R)
    assert np.all(flat > ham) and np.all(ham > 1.0) and np.all(flat < 1.3)
    # in the factor: an AUX_CAL look-alike with the wide pattern, unweighted against ESA's window
    cal, ins = _aux_files(tmp_path)
    c = s1.read_aux_cal(cal)
    c[('azimuth', 'IW2', 'VV')] = dict(array=wide)
    x = (sim.to_ecf(np.zeros((1, 3)), lat0, lon0, h0, heading) - meta['origin']) @ meta['R'].T
    mp = ftops._maps(meta, x, be)
    r = lambda w, cc: abs(ftops.radiometry(meta, x, cc, ins, bandwidth=be, window=w, maps=mp)[0])
    g = lambda a: float(ftops._band_gain(meta, wide, be, a, mp['R'])[0])
    plain = s1.read_aux_cal(cal)
    assert r(('hamming', ae), c) == pytest.approx(r(('hamming', ae), plain), rel=1e-6)          # ESA's own: nothing to take out
    assert r(None, c) / r(None, plain) == pytest.approx(np.sqrt(g(ae) / g(1.0)), rel=1e-5)


def test_footprint_on_a_plane(tops):
    """A burst's footprint where its zero-Doppler times and ranges meet a plane: the corners lie on the plane, at
    the ranges of the surface's corners, across the track from them by about the height's difference over the
    tangent of the look (a plane 3 km under the surface: kilometres)."""
    col, meta = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0)
    surf = ftops._footprint(meta, h0)
    z = float(np.median(surf[:, 2])) - 3000.0
    flat = ftops._footprint(meta, h0, plane=z)
    assert np.allclose(flat[:, 2], z, atol=1e-3)
    assert np.allclose(ftops._zero_doppler_range(meta, flat), ftops._zero_doppler_range(meta, surf), atol=1e-3)
    d = np.linalg.norm((flat - surf)[:, :2], axis=1)
    assert np.all(d > 1500.0) and np.all(d < 6000.0)


def test_noise_floor(tops, monkeypatch, tmp_path):
    """The receiver's noise in a burst's image: a burst whose samples are white noise of known power, formed
    unweighted and with windows, has the mean power noise_floor gives from that power, the range compression's
    spectrum and the kernel's weights; the reader takes the power from the burst's first RANK packets, or the median
    of its swath's bursts where those hold much more; and form_sentinel1(noise=True) puts it on the quicklook's looks."""
    col, meta = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0)
    assert meta['burst']['noise_power'] == 0.0 and meta['burst']['noise_spectrum'].shape == (col['S'].shape[1],)   # empty windows
    rng = np.random.default_rng(11)
    sig2 = 3.0
    real = s1.decode_user_data

    def noise(data, hdr, sel):
        z, bad = real(data, hdr, sel)
        return ((rng.standard_normal(z.shape) + 1j * rng.standard_normal(z.shape)) * np.sqrt(sig2 / 2)).astype(np.complex64), bad
    monkeypatch.setattr(s1, 'decode_user_data', noise)
    coln, metan = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0)
    monkeypatch.undo()
    assert metan['burst']['noise_power'] == pytest.approx(sig2, rel=0.03)
    # a burst whose noise-only windows hold much more than its swath's others (interference) takes their median
    p3 = os.path.join(tmp_path, 's1z-iw-raw-s-vv-three.dat')
    sim.write_sentinel1_tops(p3, np.zeros((1, 3)), np.ones(1, complex), lat0, lon0, h0, heading, bursts=((11, 160),) * 3, gap=60, range_decimation=0)
    b1 = [b for b in io._sentinel1_open(p3, None)['bursts'] if b['name'] == 'IW2'][1]
    lead1 = set(np.asarray(b1['packets'][:b1['rank']]).tolist())

    def loud(data, hdr, sel):
        z, bad = noise(data, hdr, sel)
        return (z * 4 if set(np.asarray(sel).tolist()) <= lead1 else z), bad
    monkeypatch.setattr(s1, 'decode_user_data', loud)
    io.sentinel1_release()
    _, ma = io.read_sentinel1(p3, swath='IW2', burst=1, meta=True, height=h0)
    _, mb = io.read_sentinel1(p3, swath='IW2', burst=0, meta=True, height=h0)
    monkeypatch.undo()
    io.sentinel1_release()
    assert ma['burst']['noise_power'] == pytest.approx(sig2, rel=0.1) and any('noise-only windows hold 12' in n for n in ma['notes'])
    assert mb['burst']['noise_power'] == pytest.approx(sig2, rel=0.1) and not any('noise-only windows hold' in n for n in mb['notes'])
    m2 = dict(meta, burst=dict(meta['burst'], noise_power=sig2))
    origin, nx, ny, spx, spy, e1, e2 = _ground_grid(meta, 48, 256, 30.0, 4.0)
    pts = (origin + (np.arange(nx)[:, None, None] * spx) * e1 + (np.arange(ny)[None, :, None] * spy) * e2).reshape(-1, 3)
    mp = ftops._maps(meta, pts, BAND)
    ok = (mp['az'] < 0.9) & (mp['rg'] < 0.9)
    assert ok.sum() > 3000
    for window, rw in ((None, None), (('hamming', 0.75), 0.75)):
        f = ftops.BurstFormer(coln, meta, backend='cpu', bandwidth=BAND, window=window, range_hamming=rw)
        got = np.abs(f.plane(origin, nx, ny, spx, spy, e1, e2).ravel()[ok]) ** 2
        want = ftops.noise_floor(m2, mp, np.ones(len(pts)), bandwidth=BAND, window=window, range_hamming=rw)[ok]
        assert got.mean() == pytest.approx(want.mean(), rel=0.06), window
    assert ftops.noise_floor(dict(meta, burst=dict(meta['burst'], noise_power=None)), mp, np.ones(len(pts)), bandwidth=BAND) is None
    with pytest.raises(ValueError, match='quicklook'):
        ftops.form_sentinel1(tops['path'], bursts=[('IW2', 0)], grid='ground', spacing=(30.0, 8.0), height=h0, backend='cpu', noise=True)
    out = ftops.form_sentinel1(tops['path'], bursts=[('IW2', 0)], grid='ground', spacing=(30.0, 8.0), height=h0, backend='cpu',
                               noise=True, quicklook=(4, 4))
    assert out['noise_quicklook'].shape == out['quicklook'].shape and not out['noise_quicklook'].any()      # the look-alike's windows are empty


def test_range_gain_dem(tops, tmp_path):
    """The elevation pattern's angle for points off the surface: a DEM of one height is that height, a DEM without
    data is height 0, and a higher surface at the same range is seen farther from nadir."""
    cal, ins = _aux_files(tmp_path, slope=2.0)
    col, meta = io.read_sentinel1(tops['path'], swath='IW2', burst=0, meta=True, height=h0)
    origin, nx, ny, spx, spy, e1, e2 = _ground_grid(meta, 6, 9, 800.0, 2000.0)
    pts = (origin + (np.arange(nx)[:, None, None] * spx) * e1 + (np.arange(ny)[None, :, None] * spy) * e2).reshape(-1, 3)
    g = lambda h: np.abs(s1.range_gain(meta, pts, cal, ins, 'VV', spreading=False, height=h))
    flat = lambda v: (lambda lat, lon: np.full(np.shape(lat), v))
    assert np.allclose(g(flat(h0)), g(h0), rtol=1e-5) and np.allclose(g(flat(np.nan)), g(0.0), rtol=1e-5)
    assert np.allclose(g(flat(h0 + 900.0)), g(h0 + 900.0), rtol=1e-5)
    # 1 km up at these ranges: 0.1 degrees farther from nadir, where the pattern (2 dB per degree, two way) is 0.2 dB up
    assert np.all(g(h0 + 1000.0) < g(h0)) and np.median(20 * np.log10(g(h0 + 1000.0) / g(h0))) == pytest.approx(-0.21, abs=0.04)
    # points on the surface need no height: the same as the surface's height given
    assert np.allclose(g(None), g(h0), rtol=2e-3)
    # a ramp along the track: each point takes the height where its echo comes from, abreast of it
    def ramp(la, lo):
        x = io.ecf_to_local(io.geodetic_to_ecf(np.asarray(la), np.asarray(lo), np.zeros(np.shape(la))), meta)
        return h0 + 0.2 * ((x - origin) @ e1)
    hs = h0 + 0.2 * ((pts - origin) @ e1)
    each = np.array([np.abs(s1.range_gain(meta, pts[k:k + 1], cal, ins, 'VV', spreading=False, height=float(hs[k])))[0] for k in range(len(pts))])
    assert np.allclose(g(ramp), each, rtol=2e-3) and np.ptp(hs) > 500 and not np.allclose(g(ramp), g(h0), rtol=2e-3)


def test_form_sentinel1_ground_and_writers(tmp_path):
    """Two bursts of one subswath on one ground plane: finite pixels, each target once; the coherent sum differs
    from the selection only where the bursts overlap, where the target both see whole has the other burst's look
    added; in beta nought (flat look-alike pattern) the same image scaled by each burst's factor; the image formed
    into a memory-mapped file; SICD, GeoTIFF and sidecar written and read back, the SICD's own projection putting
    each target within a pixel."""
    path = os.path.join(tmp_path, 's1z-iw-raw-s-vv-two.dat')
    T = np.array([[0.0, -1500.0, 0.0], [0.0, 0.0, 0.0], [300.0, 1500.0, 0.0]])
    sim.write_sentinel1_tops(path, T, np.ones(3, complex), lat0, lon0, h0, heading, bursts=((11, 400), (11, 400)), gap=150,
                             range_decimation=0)
    kw = dict(bursts=[('IW2', 0), ('IW2', 1)], grid='ground', spacing=(12.0, 6.0), height=h0, backend='cpu', strip=200)
    sel = ftops.form_sentinel1(path, quicklook=(4, 4), **kw)
    add = ftops.form_sentinel1(path, overlap='sum', **kw)
    assert np.isfinite(sel['image']).all() and set(np.unique(sel['quicklook_burst'])) == {-1, 0, 1}
    from scipy.ndimage import maximum_filter
    a = np.abs(sel['image'])
    pk = np.argwhere((a == maximum_filter(a, 15)) & (a > 0.3 * a.max()))
    assert len(pk) == 3
    d = np.abs(add['image'] - sel['image'])
    rows = np.nonzero(d.max(1) > 0)[0]
    assert 0 < rows[0] and rows[-1] < a.shape[0] - 1 and rows[-1] - rows[0] < a.shape[0] // 2      # the overlap only
    mid = pk[np.argsort(pk[:, 0])[1]]
    assert d[tuple(mid)] == pytest.approx(a[tuple(mid)], rel=0.1)          # the other burst's look of the same target
    assert d[tuple(pk[np.argsort(pk[:, 0])[0]])] == 0 and d[tuple(pk[np.argsort(pk[:, 0])[2]])] == 0
    q = sel['quicklook']
    assert q[mid[0] // 4, mid[1] // 4] == pytest.approx((a ** 2)[mid[0] // 4 * 4:mid[0] // 4 * 4 + 4, mid[1] // 4 * 4:mid[1] // 4 * 4 + 4].mean(), rel=1e-5)
    # into a memory map; beta nought with a flat pattern
    cal, ins = _aux_files(tmp_path)
    mm = ftops.form_sentinel1(path, image=str(tmp_path / 'image.npy'), **kw)
    assert isinstance(mm['image'], np.memmap) and np.array_equal(np.asarray(mm['image']), sel['image'])
    b0 = ftops.form_sentinel1(path, aux_cal=cal, aux_ins=ins, **kw)
    r = np.abs(b0['image'][a > 0.3 * a.max()]) / a[a > 0.3 * a.max()]
    assert b0['radiometry'] == 'beta0' and r.min() > 0 and r.max() / r.min() < 1.2
    # ESA's window by name is IW2's Hamming 0.75; a DEM of the plane's height changes nothing
    esa = ftops.form_sentinel1(path, window='esa', **kw)
    assert np.array_equal(esa['image'], ftops.form_sentinel1(path, window=('hamming', 0.75), **kw)['image'])
    assert esa['window'][0] == ('hamming', 0.75) and any("ESA's Hamming" in n for n in esa['notes'])
    bd = ftops.form_sentinel1(path, aux_cal=cal, aux_ins=ins, dem=lambda lat, lon: np.full(np.shape(lat), h0), **kw)
    assert np.allclose(bd['image'], b0['image'], rtol=1e-4, atol=1e-6 * np.abs(b0['image']).max())
    # ESA's gain of the beam: one factor over the image (a flat pattern: the nadir's convention changes nothing)
    bg = ftops.form_sentinel1(path, aux_cal=cal, aux_ins=ins, aux_pp1=_aux_pp1(tmp_path, flag='false'), **kw)
    r = bg['image'][a > 0.3 * a.max()] / b0['image'][a > 0.3 * a.max()]
    assert np.allclose(r, np.sqrt(3.3 / 3.0), rtol=1e-5) and any('AUX_PP1' in n for n in bg['notes'])
    # an AUX_PP1 from before the nadir's flag: the mission's convention, and the notes say so
    bn = ftops.form_sentinel1(path, aux_cal=cal, aux_ins=ins, aux_pp1=_aux_pp1(tmp_path, flag=None), **kw)
    assert np.array_equal(bn['image'], bg['image']) and any('no geodeticElevationAnglesFlag' in n for n in bn['notes'])
    assert not any('no geodeticElevationAnglesFlag' in n for n in bg['notes'])
    files = ftops.write_ground(str(tmp_path / 'ground'), mm, formats=('sicd', 'geotiff'))
    pix, sm = io.read_sicd(files[0], native=True)
    assert pix.size == sel['image'].size and 'nan' not in sm.to_xml_bytes().decode().lower()
    qq = np.abs(pix)
    truth = sim.to_ecf(T, lat0, lon0, h0, heading)
    for rc in np.argwhere((qq == maximum_filter(qq, 15)) & (qq > 0.3 * qq.max())):
        x = sm.project_image_to_ground(rc.astype(float), hae0=h0)
        assert np.linalg.norm(truth - x, axis=1).min() < 12.0, rc
    import json
    with open(files[-1]) as fh:
        assert json.load(fh)['bursts'] == [['IW2', 0], ['IW2', 1]]
