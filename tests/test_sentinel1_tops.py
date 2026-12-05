"""Sentinel-1 IW (TOPS) Level-0: burst segmentation and the steering law from the packets' azimuth beam addresses, the
reader's burst path on a look-alike with a steered beam (sim.write_sentinel1_tops), and the per-pixel azimuth window
of exact backprojection (bp.backproject's beam) on every backend."""
import os

import numpy as np
import pytest

from fastsar import io, sim, sentinel1 as s1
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
