"""Raw (level 0) data: fastsar.raw's range compression and frequency-domain conversion on a synthetic echo; the
zero-Doppler ground point; a NISAR L0B look-alike written by the simulator read by io.read_nisar and formed by
form_cphd, with the targets where the truth puts them; the collection dispatcher."""

import os
import warnings

import numpy as np
import pytest

import fastsar
from fastsar import sim, io, raw, products
from fastsar.bp import backproject

pytestmark = pytest.mark.needs('h5py')
C = 299792458.0
lat0, lon0, h0, heading = 40.7934, -77.8600, 351.0, 30.0


def test_fx_history_delay():
    """A single echo at a known delay: the frequency-domain history has the phase exp(-j 2 pi f (tau - tau_ref))
    over the chirp's band after range compression."""
    fs, bw, fc, T = 120e6, 100e6, 9.6e9, 5e-6
    L = int(T * fs)
    u = (np.arange(L) - 0.5 * (L - 1)) / fs
    chirp = np.exp(1j * np.pi * (bw / T) * u ** 2).astype(np.complex64)
    n = 4096
    tau0 = 2 * 10e3 / C
    tau = tau0 + 1234 / fs                                    # the echo starts 1234 samples into the window
    tau_ref = tau0 + 1000.0 / fs
    line = np.zeros(n, np.complex128)
    line[1234:1234 + L] = np.exp(-2j * np.pi * fc * tau) * chirp
    rc = raw.range_compress(line[None].astype(np.complex64), chirp)
    assert np.argmax(np.abs(rc[0])) == 1234
    S, fmin, df = raw.fx_history(rc, fs, fc, tau0, np.array([tau_ref]), bw)
    K = S.shape[1]
    f = fmin + df * np.arange(K)
    expect = np.exp(-2j * np.pi * f * (tau - tau_ref))
    strong = np.abs(S[0]) > 0.2 * np.abs(S[0]).max()           # the band's edges, where the chirp's spectrum rolls off, are left out
    ph = np.angle(S[0] * np.conj(expect))
    ph = (ph - ph[K // 2])[strong]
    print(f'fx_history: {K} bins over {K * df / 1e6:.1f} MHz, {strong.mean() * 100:.0f}% strong, phase deviation from the model '
          f'{np.abs(ph).max():.3f} rad')
    assert K * df == pytest.approx(bw, rel=0.02)
    assert strong.mean() > 0.85 and np.abs(ph).max() < 0.05


def test_zero_doppler_points():
    """The point lies at the asked range, perpendicular to the velocity, on the ellipsoid at the asked height, and
    to the right or left of the track as asked."""
    pos = io.geodetic_to_ecf(np.array([45.0, 45.1]), np.array([10.0, 10.0]), np.array([700e3, 700e3]))
    vel = 7500.0 * np.stack([sim.enu_axes(45.0, 10.0)[1], sim.enu_axes(45.1, 10.0)[1]])      # heading north
    east = np.stack([sim.enu_axes(45.0, 10.0)[0], sim.enu_axes(45.1, 10.0)[0]])
    for side, sign in (('right', 1), ('left', -1)):
        p = raw.zero_doppler_points(pos, vel, 900e3, side, height=100.0)
        d = p - pos
        assert np.allclose(np.linalg.norm(d, axis=1), 900e3, rtol=1e-9)
        assert np.abs((d * vel).sum(1) / np.linalg.norm(d, axis=1) / 7500.0).max() < 1e-9
        assert np.allclose(io.ecf_to_geodetic(p)[2], 100.0, atol=1e-3)
        assert np.all(sign * (d * east).sum(1) > 0)                 # heading north, right is east


@pytest.fixture(scope='module')
def nisar(tmp_path_factory):
    """A 20 km simulated collection with eight scatterers written as a NISAR L0B look-alike."""
    rng = np.random.default_rng(11)
    col = sim.make_collect(res=0.5, scene=60.0, r0=20e3)
    gx, gy = np.meshgrid([-16.0, -2.0, 14.0], [-15.0, 1.0, 17.0], indexing='ij')          # well apart, off the grid lines
    tg = np.stack([gx.ravel()[:8], gy.ravel()[:8], np.zeros(8)], 1)
    amp = np.ones(8) * np.exp(1j * rng.uniform(0, 2 * np.pi, 8))
    path = os.path.join(tmp_path_factory.mktemp('nisar'), 'sim_l0b.h5')
    info = sim.write_nisar(path, col, tg, amp, lat0, lon0, h0, heading=heading)
    truth = io.ecf_to_geodetic(sim.to_ecf(tg, lat0, lon0, h0, heading))
    return dict(path=path, col=col, tg=tg, truth=truth, info=info)


def test_read_nisar(nisar):
    col, meta = io.read_nisar(nisar['path'], meta=True)
    S = col['S']
    P, K = S.shape
    assert P == len(nisar['col'].ant) and np.isfinite(S).all()
    assert K * col['df'] == pytest.approx(nisar['col'].K * nisar['col'].df, rel=0.02)
    assert meta['collector'] == 'NISAR' and meta['polarization'] == 'HH' and meta['mode'] == 'STRIPMAP'
    assert meta['image_area'].shape == (4, 3) and any('NISAR L0B' in n for n in meta['notes'])
    # the transmitter positions come from the orbit: within a millimeter of the simulator's track
    assert np.abs(io.local_to_ecf(meta['tx'], meta) - nisar['info']['tx']).max() < 1e-3
    with pytest.raises(ValueError, match='polarization'):
        io.read_nisar(nisar['path'], polarization='VV')
    with pytest.raises(ValueError, match='frequency'):
        io.read_nisar(nisar['path'], frequency='B')


def test_form_nisar(nisar):
    """form_cphd on the look-alike: every scatterer peaks within a third of a meter of the truth on the ground."""
    out = fastsar.form_cphd(nisar['path'], backend='cpu', spacing=0.4, height=h0, extent=(60.0, 60.0))
    assert out['mode'] == 'moving' or out['mode'] == 'spotlight'
    img = np.abs(out['image'])
    assert np.isfinite(img).all() and img.max() > 0
    ij = products.locate(out, *nisar['truth'])
    err = []
    for (i, j) in ij:
        i0, j0 = int(round(i)), int(round(j))
        w = img[max(0, i0 - 6):i0 + 7, max(0, j0 - 6):j0 + 7]
        pi, pj = np.unravel_index(np.argmax(w), w.shape)
        err.append(np.hypot((max(0, i0 - 6) + pi - i) * out['spx'], (max(0, j0 - 6) + pj - j) * out['spy']))
    pk = img.max() / np.median(img)
    print(f'NISAR look-alike: {img.shape} image, peak to median {pk:.0f}, worst target offset {max(err):.2f} m')
    assert max(err) < 0.35 and pk > 50


def test_form_nisar_dithered(tmp_path):
    """Dithered pulse timing (NISAR's PRI dithering): the reader resamples the history to uniform pulse times and
    the targets still focus where they are, within half a meter."""
    rng = np.random.default_rng(21)
    col = sim.make_collect(res=0.5, scene=60.0, r0=20e3)
    gx, gy = np.meshgrid([-16.0, -2.0, 14.0], [-15.0, 1.0, 17.0], indexing='ij')
    tg = np.stack([gx.ravel()[:6], gy.ravel()[:6], np.zeros(6)], 1)
    amp = np.ones(6) * np.exp(1j * rng.uniform(0, 2 * np.pi, 6))
    path = os.path.join(tmp_path, 'dithered.h5')
    sim.write_nisar(path, col, tg, amp, lat0, lon0, h0, heading=heading, dither=0.08)
    col_, meta = io.read_nisar(path, meta=True)
    assert any('dithered' in n for n in meta['notes'])
    out = fastsar.form_cphd(path, backend='cpu', spacing=0.4, height=h0, extent=(60.0, 60.0))
    img = np.abs(out['image'])
    truth = io.ecf_to_geodetic(sim.to_ecf(tg, lat0, lon0, h0, heading))
    err = []
    for (i, j) in products.locate(out, *truth):
        i0, j0 = int(round(i)), int(round(j))
        w = img[max(0, i0 - 6):i0 + 7, max(0, j0 - 6):j0 + 7]
        pi, pj = np.unravel_index(np.argmax(w), w.shape)
        err.append(np.hypot((max(0, i0 - 6) + pi - i) * out['spx'], (max(0, j0 - 6) + pj - j) * out['spy']))
    pk = img.max() / np.median(img)
    print(f'dithered NISAR look-alike: worst target offset {max(err):.2f} m, peak to median {pk:.0f}')
    assert max(err) < 0.5 and pk > 50


def test_doppler_centroid_estimator():
    """raw.doppler_centroid on echoes of a Gaussian Doppler spectrum about 950 Hz sampled at 1,910 Hz (NISAR's
    centroid near half its PRF): with NISAR's dither (23 intervals from 423 to 621 us) the centroid is found whole,
    within 10 Hz; evenly timed, only within the PRF (-960 Hz, flagged unresolved) until near= picks the ambiguity."""
    rng = np.random.default_rng(3)
    pri = np.tile(np.linspace(423e-6, 621e-6, 23), 23)[:512]
    for t, dithered in ((np.r_[0.0, np.cumsum(pri)][:512], True), (np.arange(512) / 1910.0, False)):
        f = 950.0 + 250.0 * rng.standard_normal((40, 300))           # 40 scatterers in each of 300 range samples
        a = rng.standard_normal((40, 300)) + 1j * rng.standard_normal((40, 300))
        z = np.einsum('ir,pir->pr', a, np.exp(2j * np.pi * f[None] * t[:, None, None]))
        c = np.einsum('ij,ij->i', z[1:], np.conj(z[:-1]))
        fe, resolved, err = raw.doppler_centroid(c, np.diff(t))
        print(f'  {"dithered" if dithered else "even"}: {fe:.1f} Hz, resolved {resolved}, error {err:.1f} Hz')
        if dithered:
            assert resolved and abs(fe - 950.0) < 10.0 and err < 50.0
        else:
            assert not resolved and abs(fe - (950.0 - 1910.0)) < 10.0
            fn, ok, _ = raw.doppler_centroid(c, np.diff(t), near=700.0)
            assert ok and abs(fn - 950.0) < 10.0


def test_resample_pulses_about_centroid():
    """NISAR's dither (423 to 621 us) and a history whose scatterers turn at 950 Hz +- 600 Hz from pulse to pulse (a
    history referenced to a range per pulse turns at the Doppler of the beam, half the PRF): resampled onto uniform
    pulse times with the centroid taken out and put back (raw.resample_pulses(doppler=)), within -45 dB of the
    truth; with 0.5.0's cubic splines, the history is lost (above -6 dB); the positions take cubic splines either way."""
    rng = np.random.default_rng(5)
    t = np.r_[0.0, np.cumsum(np.tile(np.repeat(np.linspace(621e-6, 423e-6, 23), 2), 40))][:1500]
    tu = np.linspace(t[0], t[-1], len(t))
    fk = 1.239e9 + np.linspace(-20e6, 20e6, 9)
    fd = 950.0 + rng.uniform(-600.0, 600.0, 60)
    a = rng.standard_normal(60) + 1j * rng.standard_normal(60)
    hist = lambda tt: np.einsum('i,tik->tk', a, np.exp(2j * np.pi * fd[None, :, None] * (fk / fk[4])[None, None, :] * tt[:, None, None]))
    S, truth = hist(t).astype(np.complex64), hist(tu)
    pos = np.stack([7500.0 * t, np.zeros_like(t), np.zeros_like(t)], 1)
    err = lambda x: 10 * np.log10(np.sum(np.abs(x - truth) ** 2) / np.sum(np.abs(truth) ** 2))
    new, (p_new,) = raw.resample_pulses(S, t, tu, (pos,), doppler=950.0, freqs=fk)
    old, _ = raw.resample_pulses(S, t, tu, (pos,))
    print(f'  about the centroid {err(new):.1f} dB, cubic splines {err(old):.1f} dB')
    assert err(new) < -45.0 and err(old) > -6.0 and np.abs(p_new[:, 0] - 7500.0 * tu).max() < 1e-6


def _squinted_nisar(path, dither):
    """A NISAR look-alike of three scatterers under a 12 m antenna whose beam leads zero Doppler by 600 Hz (L band,
    800 km, PRF 1,900 Hz), the pulses over 27 km of track: the beam's whole band and the zero-Doppler band both."""
    from fastsar.api import Collect
    n, dy, r0, psi, fc = 6840, 7500.0 / 1900.0, 800e3, np.radians(50.0), 1.257e9
    y = (np.arange(n) - (n - 1) / 2.0) * dy
    ant = np.stack([np.full(n, -r0 * np.cos(psi)), y, np.full(n, r0 * np.sin(psi))], 1)
    df = C / (2 * 15.0) / 64
    col = Collect(fmin=fc - 32 * df, df=df, K=64, ant=ant, res=15.0)
    tg = np.array([[0.0, 3800.0, 0.0], [-400.0, 3500.0, 0.0], [400.0, 4100.0, 0.0]])
    sim.write_nisar(path, col, tg, np.ones(3), 34.8, -118.1, 700.0, heading=190.0, beam=(600.0, 12.0), dither=dither,
                    chirp_duration=5e-6)
    return io.ecf_to_geodetic(sim.to_ecf(tg, 34.8, -118.1, 700.0, 190.0))


def _peaks(out, truth):
    img = np.abs(out['image'])
    pk, off = [], []
    for (i, j) in products.locate(out, *truth):
        i0, j0 = int(round(i)), int(round(j))
        w = img[i0 - 10:i0 + 11, j0 - 10:j0 + 11]
        a, b = np.unravel_index(np.argmax(w), w.shape)
        pk.append(20 * np.log10(w.max()))
        off.append(np.hypot((a - 10 + i0 - i) * out['spx'], (b - 10 + j0 - j) * out['spy']))
    return np.array(pk), np.array(off)


def test_nisar_squinted_beam(tmp_path):
    """NISAR's beam leads zero Doppler (about 1 kHz in 2026). With dithered pulses read_nisar finds the beam center
    from the echoes (600 Hz here, within 30 Hz) and places the reference points there, so form_cphd's band is centered
    on the beam: the scatterers stand 4 dB brighter than with the band at zero Doppler (doppler=None, as 0.5.0), and
    within a meter of their places; the centroid given in Hz forms the same image."""
    path = os.path.join(tmp_path, 'squinted.h5')
    truth = _squinted_nisar(path, 0.15)
    _, meta = io.read_nisar(path, meta=True, height=700.0)
    assert meta['doppler'] == pytest.approx(600.0, abs=30.0) and meta['prf'] == pytest.approx(1900.0, rel=0.01)
    assert any('from the echoes' in n and 'resolved by the dithered' in n for n in meta['notes'])
    kw = dict(backend='cpu', spacing=(4.0, 8.0), extent=(10000.0, 1500.0), height=700.0)
    pk = {}
    for d in ('auto', None, 600.0):
        out = fastsar.form_cphd(path, reader_options=dict(doppler=d), **kw)
        pk[d], off = _peaks(out, truth)
        assert off.max() < (1.5 if d is not None else 6.0), (d, off)
    print(f'  peaks: beam center {np.round(pk["auto"], 2)} dB, zero Doppler {np.round(pk[None], 2)} dB')
    assert np.all(pk['auto'] - pk[None] > 4.0) and np.abs(pk['auto'] - pk[600.0]).max() < 0.5


def test_nisar_doppler_evenly_timed(tmp_path):
    """Pulses evenly timed give the centroid only within the PRF, and NISAR's lies near half of it: the reference
    points stay at zero Doppler, with a warning that says how to give the centroid."""
    path = os.path.join(tmp_path, 'even.h5')
    _squinted_nisar(path, 0.0)
    with pytest.warns(fastsar.DataWarning, match='known only within the PRF'):
        _, meta = io.read_nisar(path, meta=True, height=700.0)
    assert meta['doppler'] == 0.0
    _, meta = io.read_nisar(path, meta=True, height=700.0, doppler=600.0)
    assert meta['doppler'] == 600.0 and any('beam center of 600 Hz' in n for n in meta['notes'])


def test_read_collection_dispatch(nisar):
    col, meta = io.read_collection(nisar['path'], channel=0, meta=True, troposphere='model', block=16)
    assert col['S'].shape[0] > 0 and any('troposphere delay removed' in n for n in meta['notes'])


def test_read_collection_refuses_an_unknown_keyword(nisar):
    """A keyword no reader knows is an error that names the nearest one, before the file is opened; one that another
    format's reader takes is dropped, with a note."""
    for wrong, right in (('tropopshere', 'troposphere'), ('poalrization', 'polarization'), ('pulse', 'pulses')):
        with pytest.raises(TypeError, match=f"unexpected keyword argument '{wrong}'.*mean '{right}'"):
            io.read_collection(nisar['path'], meta=True, **{wrong: 1})
        with pytest.raises(TypeError, match=wrong):
            io.read_collection('no such file.cphd', **{wrong: 1})
    _, meta = io.read_collection(nisar['path'], meta=True, swath='IW2', block=16)
    assert any('not applicable to a NISAR file: swath' in n for n in meta['notes'])


@pytest.fixture(scope='module')
def palsar(tmp_path_factory):
    """The same scene written as an ALOS PALSAR level 1.0 look-alike (CEOS leader and image files)."""
    rng = np.random.default_rng(12)
    col = sim.make_collect(res=0.5, scene=60.0, r0=20e3)
    gx, gy = np.meshgrid([-16.0, -2.0, 14.0], [-15.0, 1.0, 17.0], indexing='ij')
    tg = np.stack([gx.ravel()[:8], gy.ravel()[:8], np.zeros(8)], 1)
    amp = np.ones(8) * np.exp(1j * rng.uniform(0, 2 * np.pi, 8))
    d = str(tmp_path_factory.mktemp('palsar'))
    info = sim.write_palsar(d, col, tg, amp, lat0, lon0, h0, heading=heading)
    truth = io.ecf_to_geodetic(sim.to_ecf(tg, lat0, lon0, h0, heading))
    return dict(dir=d, col=col, truth=truth, info=info)


def test_palsar_header_blank_samples():
    """JAXA's level 1.0 image descriptors leave the pixels-per-line field blank: the sample count comes from the data
    bytes per record."""
    from fastsar import raw
    rec = bytearray(b' ' * 720)
    rec[180:186] = b' 35421'; rec[216:220] = b'   8'; rec[224:228] = b'   2'; rec[236:244] = b'   35421'
    rec[276:280] = b' 412'; rec[280:288] = b'   20688'
    h = raw.palsar_image_header(bytes(rec))
    assert h['samples'] == 10344 and h['record_length'] == 21100


def test_palsar_first_range():
    """The first sample's slant range comes from the data window position (whole nanoseconds) and the whole pulse
    intervals before it, not from the stated slant range, which JAXA rounds to whole meters. The prefix fields of a
    WB2 scene's beams 2 and 3 (ALPSRS054783450): their stated ranges lie 0.571 m beyond and 0.316 m short of the
    window's, which put the two beams' images 1.04 m apart across the track; PALSAR's pulse intervals are whole
    microseconds (421 us: 2375.297 Hz in the millihertz field). A PRF that is no whole number of 10 ns intervals
    (the look-alikes') keeps 1 / PRF; a window position of zero, or one that disagrees with the stated range by more
    than a meter, keeps the stated range."""
    from fastsar import raw
    C = 299792458.0
    f = dict(slant_range=np.array([767272.0, 803546.0, 767421.0, 845218.0, 803546.0, 803546.0, 700000.0]),
             window=np.array([66684e-9, 122684e-9, 67684e-9, 106684e-9, 0.0, 122684e-9 + 20e-9, 2.0 * 700000.25 / C - 11 / 2400.0]),
             prf=np.array([2375.297, 1718.213, 2375.297, 2169.197, 1718.213, 1718.213, 2400.0]))
    r = raw.palsar_first_range(f)
    want = 0.5 * C * (f['window'][:4] + np.array([12 * 421e-6, 9 * 582e-6, 12 * 421e-6, 12 * 461e-6]))
    assert np.allclose(r[:4], want, rtol=0, atol=1e-6)
    assert np.allclose(f['slant_range'][:4] - r[:4], [0.571, -0.316, -0.325, 0.532], atol=2e-3)
    assert r[4] == 803546.0 and r[5] == 803546.0                        # no window; 3 m from the stated range
    assert r[6] == pytest.approx(700000.25, abs=1e-6)                   # 11 intervals of 1 / 2400 s, not of 416.67 us
    assert raw.palsar_burst_table(dict(f, scan=np.array([2, 3, 2, 4, 3, 3, 1]), pixels=np.full(7, 4720)))[0]['slant_range'] == r[0]


def test_read_palsar(palsar):
    col, meta = io.read_palsar(palsar['dir'], meta=True)
    S = col['S']
    assert S.shape[0] == len(palsar['col'].ant) and np.isfinite(S).all()
    assert S.shape[1] * col['df'] == pytest.approx(palsar['col'].K * palsar['col'].df, rel=0.02)
    assert meta['polarization'] == 'HH' and meta['mode'] == 'STRIPMAP' and any('ALOS PALSAR' in n for n in meta['notes'])
    assert np.abs(io.local_to_ecf(meta['tx'], meta) - palsar['info']['tx']).max() < 1e-2        # microsecond line times
    with pytest.raises(ValueError, match='polarization'):
        io.read_palsar(palsar['dir'], polarization='VV')
    # the image file alone finds its leader beside it; a zip of the product reads too
    import os, zipfile
    img = [f for f in os.listdir(palsar['dir']) if f.startswith('IMG-')][0]
    c2 = io.read_palsar(os.path.join(palsar['dir'], img))
    assert np.array_equal(c2['S'], S)
    zp = os.path.join(palsar['dir'], 'product.zip')
    with zipfile.ZipFile(zp, 'w') as z:
        for f in os.listdir(palsar['dir']):
            if f.startswith(('IMG-', 'LED-')):
                z.write(os.path.join(palsar['dir'], f), f'ALPSRP000000000-L1.0/{f}')
    c3 = io.read_palsar(zp)
    assert np.array_equal(c3['S'], S)


def test_form_palsar(palsar):
    out = fastsar.form_cphd(palsar['dir'], backend='cpu', spacing=0.4, height=h0, extent=(60.0, 60.0))
    img = np.abs(out['image'])
    ij = products.locate(out, *palsar['truth'])
    err = []
    for (i, j) in ij:
        i0, j0 = int(round(i)), int(round(j))
        w = img[max(0, i0 - 6):i0 + 7, max(0, j0 - 6):j0 + 7]
        pi, pj = np.unravel_index(np.argmax(w), w.shape)
        err.append(np.hypot((max(0, i0 - 6) + pi - i) * out['spx'], (max(0, j0 - 6) + pj - j) * out['spy']))
    pk = img.max() / np.median(img)
    print(f'PALSAR look-alike: {img.shape} image, peak to median {pk:.0f}, worst target offset {max(err):.2f} m')
    assert max(err) < 0.35 and pk > 50


def _records(directory):
    """(path, descriptor, lines [P, record]) of a look-alike's image file, to change."""
    import glob
    p = glob.glob(os.path.join(directory, 'IMG-*'))[0]
    b = np.fromfile(p, np.uint8)
    h = raw.palsar_image_header(b[:720].tobytes())
    return p, bytearray(b[:720].tobytes()), b[720:].reshape(h['records'], h['record_length']).copy()


def _palsar_ground(directory, level=(4.0, 0.0), pol='HH', P=1200, n=1700):
    """A stripmap product of PALSAR's FBD band (14 MHz at 16 MHz, 27 us) over ground without structure: white samples of
    level[0] counts, and about the carrier (+-0.1 MHz, in half of the pulses) noise of level[1] times their density."""
    rng = np.random.default_rng(3)
    col = sim.make_collect(res=C_LIGHT / 2 / 14e6, scene=1500.0, r0=30e3)
    k = len(col.ant) // 2
    col.ant = col.ant[max(0, k - P // 2):k + P // 2]
    sim.write_palsar(directory, col, np.zeros((1, 3)), np.ones(1), lat0, lon0, h0, heading=heading, bandwidth=14e6, fs=16e6,
                     r_margin=(n - 432) / 4 * C_LIGHT / 32e6 * 2, pol=pol)
    p, d, r = _records(directory)
    P, n = len(r), (r.shape[1] - 412) // 2
    g = lambda: (rng.standard_normal((P, n)) + 1j * rng.standard_normal((P, n))) / 2 ** 0.5
    f = np.abs(np.fft.fftfreq(n, 1 / 16e6))
    z = level[0] * (g() + level[1] ** 0.5 * np.fft.ifft(np.fft.fft(g(), axis=1) * (f < 0.1e6), axis=1) * 2 ** 0.5 * (np.arange(P) % 2)[:, None])
    r[:, 412::2], r[:, 413::2] = np.clip(np.round(z.real) + 16, 0, 255), np.clip(np.round(z.imag) + 16, 0, 255)
    with open(p, 'wb') as fh:
        fh.write(bytes(d) + r.tobytes())
    return directory


C_LIGHT = 299792458.0


def _too_bright(out, truth):
    p, q = (np.mean(np.abs(x['image']) ** 2) for x in (out, truth))
    return 10 * np.log10(p / q)


def test_palsar_interference_at_the_carrier(tmp_path):
    """A band of noise at the carrier 10 dB over weak ground: the image is more than a decibel too bright and a DataWarning names the
    switch; with it the brightness is the ground's less the 0.21 dB that the cut takes from 2% of the band, where the default
    window weighs most, and there is no warning, as for the ground without the band."""
    clean, noisy = (_palsar_ground(str(tmp_path / k), (4.0, h)) for k, h in (('clean', 0.0), ('noisy', 20.0)))
    kw = dict(backend='cpu', height=h0, extent=(40.0, 12000.0), spacing=(4.0, 6.0))
    with warnings.catch_warnings():
        warnings.simplefilter('error', fastsar.DataWarning)
        truth = fastsar.form_cphd(clean, **kw)
        cut = fastsar.form_cphd(noisy, reader_options=dict(carrier_notch=True), **kw)
    with pytest.warns(fastsar.DataWarning, match='stands 1[0-9] dB over .*carrier_notch=True') as w:
        asis = fastsar.form_cphd(noisy, **kw)
    assert len([x for x in w if 'at the carrier' in str(x.message)]) == 1
    print(f'ground under a band at the carrier: {_too_bright(asis, truth):+.2f} dB, with the band cut {_too_bright(cut, truth):+.2f} dB')
    assert _too_bright(asis, truth) > 1.0 and abs(_too_bright(cut, truth) + 0.21) < 0.1
    assert any('at the carrier' in x for x in asis['notes']) and any('carrier_notch=True' in x for x in cut['notes'])


def test_palsar_notch_is_the_same_in_every_pulse(tmp_path):
    """carrier_notch=True zeroes the same frequencies in every pulse, whatever the block size, and leaves the others as they are."""
    d = _palsar_ground(str(tmp_path), (4.0, 20.0), P=300)
    a, meta = io.read_palsar(d, meta=True, carrier_notch=True)
    with pytest.warns(fastsar.DataWarning, match='at the carrier'):
        b = io.read_palsar(d)
    f = a['fmin'] + a['df'] * np.arange(a['S'].shape[1])
    inside = np.abs(f - f.mean()) < raw.PALSAR_NOTCH
    assert 0.015 < inside.mean() < 0.03 and not a['S'][:, inside].any() and np.array_equal(a['S'][:, ~inside], b['S'][:, ~inside])
    # The cut is the same in blocks of another size, exactly. The other samples are the same to float32 rounding only: SciPy's FFT
    # takes lines in groups and those left over one by one, and on 64-bit ARM the two round differently (measured 2.0e-7 of the peak).
    c = io.read_palsar(d, carrier_notch=True, block=37)['S']
    assert np.array_equal(c == 0, a['S'] == 0) and np.abs(c - a['S']).max() < 1e-6 * np.abs(a['S']).max()


def test_palsar_filling_is_no_echo(tmp_path, palsar):
    """JAXA's stripmap lines hold, past the count of pixels each states, a few more samples of echo and then I = Q = 0. The filling
    weighs nothing: the read is that of the same product with the bias there. (The bias was taken off it as off data, a step at every line's
    end that put a stripe as bright as the ground into the last kilometers of the swath.) A zero sample inside the line is data."""
    import shutil
    got = {}
    for name, fill in (('zeros', 0), ('bias', 16)):
        d = shutil.copytree(palsar['dir'], tmp_path / name, ignore=shutil.ignore_patterns('*.zip'))
        p, head, r = _records(d)
        n = (r.shape[1] - 412) // 2
        r[:, 412 + 2 * 100:414 + 2 * 100] = 0                                    # a true zero sample
        more = np.full((len(r), 2 * 42), fill, np.uint8)
        more[:, :2 * 8] = 19                                                     # eight samples of echo past the stated pixels
        r = np.concatenate([r, more], 1)
        r[:, 28:32] = np.frombuffer((42).to_bytes(4, 'big'), np.uint8)           # the prefix: 42 pixels of filling to the right
        head[248:256], head[280:288] = b' ' * 8, b'%8d' % (2 * (n + 42))
        with open(p, 'wb') as fh:
            fh.write(bytes(head) + r.tobytes())
        got[name] = io.read_palsar(str(d))['S']
        r[:, 24:28] = 0                                                          # no count stated: the run of zeros at the line's end
        with open(p, 'wb') as fh:
            fh.write(bytes(head) + r.tobytes())
        got[name, 'no count'] = io.read_palsar(str(d))['S']
    assert np.array_equal(got['zeros'], got['bias']) and np.array_equal(got['zeros', 'no count'], got['bias'])
    with pytest.raises((TypeError, ValueError), match='carrier_notch'):
        io.read_palsar(palsar['dir'], carrier_notch='hump')


def test_palsar_echo_clipped_at_the_end_of_a_line(tmp_path, palsar):
    """A strong echo that both channels clip at the bottom of their scale is I = Q = 0 too. Past the stated count of pixels it was taken
    for filling; filling is what every line of the product ends in. Checked with and without filling (quad-pol has none), beside it and
    apart from it, and in blocks: each read is that of the same echoes with the bias in the filling's place."""
    import shutil
    d = str(shutil.copytree(palsar['dir'], tmp_path / 'p', ignore=shutil.ignore_patterns('*.zip')))
    p, head, r0 = _records(d)
    n, P = (r0.shape[1] - 412) // 2, len(r0)
    head[248:256] = b' ' * 8
    rng = np.random.default_rng(5)
    echo = np.clip(np.round(16 + 5 * rng.normal(size=(P, 16, 2))), 0, 31).astype(np.uint8)
    clip = np.zeros((P, 16), bool)
    clip[3, 2:4] = clip[P // 2, 9:16] = clip[P - 1, 15] = True                      # apart from the line's end, and up to it
    echo[clip] = 0
    for filled in (34, 0):
        def read(fill, **kw):
            q = np.concatenate([r0, echo.reshape(P, -1), np.full((P, 2 * filled), fill, np.uint8)], 1)
            q[:, 28:32] = np.frombuffer((16 + filled).to_bytes(4, 'big'), np.uint8)
            head[280:288] = b'%8d' % (2 * (n + 16 + filled))
            with open(p, 'wb') as fh:
                fh.write(bytes(head) + q.tobytes())
            return io.read_palsar(d, **kw)['S']
        whole = read(0)
        np.testing.assert_array_equal(whole, read(16))
        assert np.abs(read(0, block=1) - whole).max() < 1e-6 * np.abs(whole).max()    # (each line alone; the FFT's rounding)
        kept = echo.copy()
        echo[clip] = 16                                                              # what 1.0.0 made of them
        with pytest.raises(AssertionError):
            np.testing.assert_array_equal(whole, read(0))
        echo[:] = kept


def test_palsar_quad_pol_states_the_rate_of_another_pulse(tmp_path, monkeypatch):
    """JAXA's quad-pol products are sent with 14 MHz in 16 us and state the rate of the dual-pol pulse, 14 MHz in 27 us: the replica had
    8.3 MHz, and the image was out of focus in range. The echoes' own band decides, once for the product: every polarization and
    any block size get one rate, with a DataWarning. Echoes without that band keep the stated rate, and the warning says so."""
    import glob
    from fastsar import raw
    col = sim.make_collect(res=5.0, scene=300.0, r0=20e3, fc=1.27e9)
    rng = np.random.default_rng(4)
    pts, amp = np.c_[rng.uniform(-100, 100, (12, 2)), np.zeros(12)], np.exp(2j * np.pi * rng.uniform(size=12))
    stated = 14e6 / 27e-6
    for band in (14e6, stated * 16e-6):
        d = tmp_path / f'{band / 1e6:.0f}'
        d.mkdir()
        sim.write_palsar(str(d), col, pts, amp, lat0, lon0, h0, heading=heading, bandwidth=band, fs=16e6, chirp_duration=16e-6)
        hh, led = glob.glob(str(d / 'IMG-HH-*'))[0], glob.glob(str(d / 'LED-*'))[0]
        head = open(hh, 'rb').read(720)
        lines = np.fromfile(hh, np.uint8)[720:].reshape(int(head[180:186]), -1)
        lines[:, 412:] = np.clip(np.round(16 + 3 * rng.normal(size=lines[:, 412:].shape)), 0, 31)          # HV: noise alone
        open(hh.replace('IMG-HH-', 'IMG-HV-'), 'wb').write(head + lines.tobytes())
        monkeypatch.setattr(raw, 'PALSAR_CHIRP', np.inf, raising=False)
        right = {p: io.read_palsar(str(d), polarization=p) for p in ('HH', 'HV')}                       # with the rate it was sent with
        monkeypatch.undo()
        b = bytearray(open(led, 'rb').read())
        b[720 + 550:720 + 566] = b'%16s' % f'{stated:.7E}'.encode()
        open(led, 'wb').write(b)
        said = '875.0 GHz/s. Images.*out of focus in range' if band == 14e6 else 'do not show that band.*the two disagree'
        for p, blocks in (('HH', (512, 100)), ('HV', (512,))):
            for block in blocks:
                with pytest.warns(fastsar.DataWarning, match='518.5 GHz/s over 16 us, 8.3 MHz, where.*14 MHz.*' + said) as w:
                    c, m = io.read_palsar(str(d), polarization=p, block=block, meta=True)
                assert [sum('518.5 GHz/s' in v for v in q) for q in ([str(x.message) for x in w], m['notes'])] == [1, 1]
                assert c['S'].shape == right[p]['S'].shape and c['fmin'] == pytest.approx(right[p]['fmin'], rel=1e-9)
                assert np.abs(c['S'] - right[p]['S']).max() < 1e-4 * np.abs(right[p]['S']).max()
        k, f = c['S'].shape[1] * c['df'], c['fmin'] + (c['S'].shape[1] // 2) * c['df']
        assert k == pytest.approx(band, rel=0.02) and f == pytest.approx(1.27e9, rel=1e-3)
    # a product that agrees with itself is not asked, nor one sampled as PALSAR never samples
    lead = dict(chirp_rate=stated, pulse_length=27e-6, sampling_rate=16e6, scene_id='x')
    ask = lambda: pytest.fail('the echoes were asked')
    for change in ({}, dict(chirp_rate=28e6 / 27e-6, sampling_rate=32e6), dict(pulse_length=16e-6, sampling_rate=20e6)):
        q = dict(lead, **change)
        assert raw.palsar_chirp(q, ask) == (q['chirp_rate'], None)


@pytest.fixture(scope='module')
def sentinel1(tmp_path_factory):
    """The same scene at 2 m resolution written as a Sentinel-1 Level-0 measurement file look-alike."""
    rng = np.random.default_rng(13)
    from fastsar import sentinel1 as s1
    col = sim.make_collect(res=2.0, scene=120.0, r0=20e3, fc=s1.F_CARRIER)      # Sentinel-1's carrier, which the reader assumes
    gx, gy = np.meshgrid([-40.0, -5.0, 35.0], [-38.0, 2.0, 42.0], indexing='ij')
    tg = np.stack([gx.ravel()[:8], gy.ravel()[:8], np.zeros(8)], 1)
    amp = np.ones(8) * np.exp(1j * rng.uniform(0, 2 * np.pi, 8))
    path = os.path.join(tmp_path_factory.mktemp('s1'), 's1z-s1-raw-s-hh-sim.dat')
    info = sim.write_sentinel1(path, col, tg, amp, lat0, lon0, h0, heading=heading)
    truth = io.ecf_to_geodetic(sim.to_ecf(tg, lat0, lon0, h0, heading))
    return dict(path=path, col=col, truth=truth, info=info)


def test_read_sentinel1(sentinel1):
    col, meta = io.read_sentinel1(sentinel1['path'], meta=True, height=h0)
    S = col['S']
    assert S.shape[0] == len(sentinel1['col'].ant) and np.isfinite(S).all()
    assert S.shape[1] * col['df'] == pytest.approx(sentinel1['col'].K * sentinel1['col'].df, rel=0.03)
    assert meta['polarization'] == 'HH' and meta['mode'] == 'STRIPMAP' and any('Sentinel-1' in n for n in meta['notes'])
    assert not any('ended before' in n for n in meta['notes'])
    assert np.abs(io.local_to_ecf(meta['tx'], meta) - sentinel1['info']['tx']).max() < 0.2       # 16-bit fine time: 15 us, 0.1 m
    with pytest.raises(ValueError, match='polarization'):
        io.read_sentinel1(os.path.dirname(sentinel1['path']), polarization='VV')
    c2, _ = io.read_collection(sentinel1['path'], meta=True, pulses=(0, 50), height=h0)
    assert c2['S'].shape[0] == 50


def test_stripmap_range_calibration(sentinel1):
    """Since 1.0 stripmap takes the bursts' range chain: sentinel1.echo_delay_correction (ESA's SWST bias of the
    mission out, the reflectors' range calibration in) added to the echoes' delays after the estimated internal delay,
    as the look-alike's echoes arrive that much early, and nothing added with an internal delay given."""
    from fastsar import sentinel1 as s1
    kw = dict(meta=True, height=h0, pulses=(0, 40))
    _, m0 = io.read_sentinel1(sentinel1['path'], range_calibration=False, **kw)
    _, m1 = io.read_sentinel1(sentinel1['path'], **kw)
    _, m2 = io.read_sentinel1(sentinel1['path'], internal_delay=433e-9, **kw)
    cal = s1.echo_delay_correction('S1Z')
    assert cal != 0 and np.allclose(np.asarray(m1['ref']) - np.asarray(m0['ref']), 0.5 * 299792458.0 * cal, rtol=0, atol=1e-3)
    assert any('range calibration' in n for n in m1['notes'])
    assert not any('range calibration' in n for n in m0['notes'] + m2['notes'])


def test_sentinel1_polarization_from_packets(sentinel1, tmp_path):
    """A measurement file not named as ESA names them: the polarization comes from the echo packets (transmit in the
    polarisation code, receive in the rx channel id), and a SICD of its image carries it."""
    import shutil
    for pol in ('HH', 'VH'):
        d = tmp_path / pol
        d.mkdir()
        if pol == 'HH':
            path = str(d / 's1z-raw-renamed.dat')
            shutil.copy(sentinel1['path'], path)
        else:
            from fastsar import sentinel1 as s1
            path = str(d / 's1z-raw-other.dat')
            sim.write_sentinel1(path, sentinel1['col'], np.zeros((1, 3)), np.ones(1), lat0, lon0, h0, heading=heading, pol=pol)
        hdr = __import__('fastsar').sentinel1.parse_packets(open(path, 'rb').read())
        assert io._sentinel1_packet_polarization(hdr) == pol
        col, meta = io.read_sentinel1(path, meta=True, height=h0, pulses=(0, 64))
        assert meta['polarization'] == pol
    out = fastsar.form_cphd(str(tmp_path / 'HH' / 's1z-raw-renamed.dat'), backend='cpu', spacing=2.0, height=h0, extent=(60.0, 60.0))
    sm, arr = products.sicd_meta(out)
    assert sm.ImageFormation.TxRcvPolarizationProc == 'H:H' and arr.size > 0


@pytest.mark.parametrize('files, taken', [(('vh', 'vv'), 'VV'), (('hh', 'hv'), 'HH'), (('vh',), 'VH')])
def test_sentinel1_default_polarization(sentinel1, tmp_path, files, taken):
    """Without polarization= a Level-0 product gives its co-polarized channel: ESA's names put VH before VV, and 0.5 took the
    first. A product with a cross-polarized file alone gives that one. Each file holds a scatterer at a place of its own."""
    import zipfile
    d = tmp_path / 'S1Z_IW_RAW__0SDV_SIM.SAFE'
    d.mkdir()
    for k, pol in enumerate(files):
        sim.write_sentinel1(str(d / f's1z-s1-raw-s-{pol}-sim.dat'), sentinel1['col'], np.array([[25.0 * k, 0.0, 0.0]]), np.ones(1), lat0, lon0, h0,
                            heading=heading, pol=pol.upper())
        (d / f's1z-s1-raw-s-{pol}-sim-annot.dat').write_bytes(b'0')
    z = str(tmp_path / 'S1Z_IW_RAW__0SDV_SIM.zip')
    with zipfile.ZipFile(z, 'w') as f:
        for n in sorted(os.listdir(d)):
            f.write(d / n, f'{d.name}/{n}')
    for path in (str(d), z):
        S = {pol: io.read_sentinel1(path, meta=True, height=h0, polarization=pol) for pol in (None,) + files}
        assert S[None][1]['polarization'] == taken and all(S[pol][1]['polarization'] == pol.upper() for pol in files)
        for pol in files:
            assert np.array_equal(S[None][0]['S'], S[pol][0]['S']) == (pol.upper() == taken)
        assert len(io.sentinel1_bursts(path)) == 1 and io._sentinel1_open(path, None)['pick'].endswith(f'-{taken.lower()}-sim.dat')
    io.sentinel1_release()


def test_nisar_and_palsar_default_polarization(tmp_path):
    """The same rule for a transmitter that is V: the co-polarized channel, though H comes before V in both products."""
    import h5py
    import shutil
    col = sim.make_collect(res=2.0, scene=60.0, r0=20e3)
    kw = dict(heading=heading, pol='VV')
    path = str(tmp_path / 'vv_vh.h5')
    sim.write_nisar(path, col, np.zeros((1, 3)), np.ones(1), lat0, lon0, h0, **kw)
    with h5py.File(path, 'a') as f:
        g = f['science/LSAR/RRSD/swaths/frequencyA/txV']
        g.copy('rxV', 'rxH')
        g['rxH'].move('VV', 'VH')
    for pol in (None, 'VV', 'VH'):
        _, meta = io.read_nisar(path, meta=True, height=h0, doppler=None, polarization=pol)
        assert meta['polarization'] == (pol or 'VV') and meta['channel_index'] == (0 if pol == 'VH' else 1)
    d = str(tmp_path / 'palsar')
    os.mkdir(d)
    sim.write_palsar(d, col, np.zeros((1, 3)), np.ones(1), lat0, lon0, h0, **kw)
    vv = next(n for n in os.listdir(d) if n.startswith('IMG-VV-'))
    shutil.copy(os.path.join(d, vv), os.path.join(d, vv.replace('IMG-VV-', 'IMG-VH-')))
    for pol in (None, 'VV', 'VH'):
        assert io.read_palsar(d, meta=True, height=h0, polarization=pol)[1]['polarization'] == (pol or 'VV')
    os.remove(os.path.join(d, vv))
    assert io.read_palsar(d, meta=True, height=h0)[1]['polarization'] == 'VH'


def test_sentinel1_wave_is_experimental(sentinel1, tmp_path):
    """A wave-mode Level-0 file (ESA's measurement name s1a-wv1-raw-...) reads with an ExperimentalWarning, once per
    process; a stripmap file reads without one."""
    import shutil
    import warnings
    from fastsar import _warnings
    path = str(tmp_path / 's1z-wv1-raw-s-hh-sim.dat')
    shutil.copy(sentinel1['path'], path)
    _warnings._SEEN.discard('sentinel1_wave')
    with pytest.warns(fastsar.ExperimentalWarning, match='wave'):
        io.read_sentinel1(path, meta=True, height=h0, pulses=(0, 32))
    with warnings.catch_warnings():
        warnings.simplefilter('error', fastsar.ExperimentalWarning)
        io.read_sentinel1(path, meta=True, height=h0, pulses=(0, 32))                  # once per process
        io.read_sentinel1(sentinel1['path'], meta=True, height=h0, pulses=(0, 32))


def test_read_sentinel1_receiver_gain(sentinel1, tmp_path):
    """The receiver's gain variation of a stripmap swath (S1, receiving H) divided out: a gain 2 dB down over the
    whole window makes every sample 2 dB larger; another swath's coefficients are not taken."""
    def ins(swath):
        f = tmp_path / f'aux-ins-{swath}.xml'
        f.write_text('<auxiliaryInstrument><radarFrequency>5405000454.33435</radarFrequency><deltaTSuppr>1.0656799e-06</deltaTSuppr>'
                     '<deltaTXLatch>1.438696e-06</deltaTXLatch><referenceAntennaAngle>29.45</referenceAntennaAngle><referenceHeight>711700'
                     '</referenceHeight><rollSteeringSensitivity>5.66e-005</rollSteeringSensitivity><swstBias>0</swstBias>'
                     f'<azimuthTimeBias>0</azimuthTimeBias><swathParamsList><swathParams><swath>{swath}</swath>'
                     '<rxVariationCorrectionParamsList count="1"><rxVariationCorrectionParams><rxPolarisation>H</rxPolarisation>'
                     '<gainTrendCoefficients count="8">-2 0 0 0 0 1 0 0</gainTrendCoefficients><gainOvershootCoefficients count="5">'
                     '0 0 0 0 0</gainOvershootCoefficients></rxVariationCorrectionParams></rxVariationCorrectionParamsList>'
                     '</swathParams></swathParamsList></auxiliaryInstrument>')
        return str(f)
    c0, _ = io.read_sentinel1(sentinel1['path'], meta=True, height=h0, pulses=(0, 40))
    c1, m1 = io.read_sentinel1(sentinel1['path'], meta=True, height=h0, pulses=(0, 40), aux_ins=ins('S1'))
    assert np.allclose(c1['S'], c0['S'] * 10 ** (2 / 20), rtol=1e-5, atol=1e-6 * np.abs(c0['S']).max())
    assert any('gain variation divided out' in n for n in m1['notes'])
    c2, m2 = io.read_sentinel1(sentinel1['path'], meta=True, height=h0, pulses=(0, 40), aux_ins=ins('S2'))
    assert np.array_equal(c2['S'], c0['S']) and any('no receiver gain variation for swath S1' in n for n in m2['notes'])


def test_form_sentinel1(sentinel1):
    out = fastsar.form_cphd(sentinel1['path'], backend='cpu', spacing=1.0, height=h0, extent=(120.0, 120.0))
    img = np.abs(out['image'])
    ij = products.locate(out, *sentinel1['truth'])
    err = []
    for (i, j) in ij:
        i0, j0 = int(round(i)), int(round(j))
        w = img[max(0, i0 - 5):i0 + 6, max(0, j0 - 5):j0 + 6]
        pi, pj = np.unravel_index(np.argmax(w), w.shape)
        err.append(np.hypot((max(0, i0 - 5) + pi - i) * out['spx'], (max(0, j0 - 5) + pj - j) * out['spy']))
    pk = img.max() / np.median(img)
    print(f'Sentinel-1 look-alike: {img.shape} image, peak to median {pk:.0f}, worst target offset {max(err):.2f} m')
    assert max(err) < 1.0 and pk > 50


def test_nisar_product_options(nisar, tmp_path):
    """orbit= and range_delay= from an RSLC-like product file: the look-alike's own orbit written under a product's
    metadata group with another epoch, and its delay as JPL records it (sign reversed) give the same positions and
    the same history, with notes naming the file; a tuple orbit with its own epoch; an orbit that does not cover the
    pulses is refused; the reference range option is noted."""
    import h5py
    path = nisar['path']
    col0, meta0 = io.read_nisar(path, meta=True)
    with h5py.File(path, 'r') as f:
        orb = f['science/LSAR/RRSD/lowRateTelemetry/orbit']
        ot, op, ov = orb['time'][()], orb['position'][()], orb['velocity'][()]
    prod = os.path.join(tmp_path, 'rslc_like.h5')
    with h5py.File(prod, 'w') as f:
        o = f.create_group('science/LSAR/RSLC/metadata/orbit')
        d = o.create_dataset('time', data=ot - 3600.0)
        d.attrs['units'] = 'seconds since 2026-01-01T01:00:00'            # an hour after the look-alike's epoch
        o['position'], o['velocity'], o['orbitType'] = op, ov, np.bytes_(b'MOE')
        f.create_group('science/LSAR/RSLC/metadata/calibrationInformation/frequencyA')['commonDelay'] = -io.NISAR_RANGE_DELAY['A']
        f.create_group('science/LSAR/identification')
    info = io.nisar_product(prod)
    assert info['product'] == 'RSLC' and info['orbit_type'] == 'MOE' and info['epoch'] == '2026-01-01T01:00:00'
    assert info['range_delay'] == {'A': pytest.approx(io.NISAR_RANGE_DELAY['A'])}
    col1, meta1 = io.read_nisar(path, meta=True, orbit=prod, range_delay=prod)
    assert np.abs(meta1['tx'] - meta0['tx']).max() < 1e-6 and np.abs(meta1['ref'] - meta0['ref']).max() < 1e-6
    assert np.allclose(col1['S'], col0['S'])
    assert any('from the RSLC file' in n for n in meta1['notes']) and any('(the RSLC file)' in n for n in meta1['notes'])
    _, meta2 = io.read_nisar(path, meta=True, orbit=(ot + 60.0, op, ov, '2025-12-31T23:59:00'))
    assert np.abs(meta2['tx'] - meta0['tx']).max() < 1e-6
    with pytest.raises(ValueError, match='spans'):
        io.read_nisar(path, orbit=(ot + 60.0, op, ov))
    _, meta3 = io.read_nisar(path, meta=True, reference_range=float(meta0['ref'].mean()) + 500.0, troposphere=False)
    assert any('reference points at' in n for n in meta3['notes']) and not any('troposphere' in n for n in meta3['notes'])
    assert any('troposphere delay removed' in n for n in meta0['notes'])            # the model by default
    assert 'troposphere' in meta0 and 'troposphere' not in meta3
    # JPL's Doppler centroid LUT (time x slant range, as RSLCs carry it): doppler= the product takes it at the reference
    # range and each pulse's time, and the reference points move to that beam center
    with h5py.File(prod, 'a') as f:
        g = f.create_group('science/LSAR/RSLC/metadata/processingInformation/parameters')
        t = g.create_dataset('zeroDopplerTime', data=np.linspace(ot[0], ot[-1], 7) - 3600.0)
        t.attrs['units'] = 'seconds since 2026-01-01T01:00:00'
        g['slantRange'] = np.linspace(15e3, 25e3, 5)
        g.create_group('frequencyA')['dopplerCentroid'] = 40.0 + np.zeros((7, 5)) + np.linspace(0.0, 4.0, 5)[None]
    info = io.nisar_product(prod)
    assert info['doppler']['A'][2].shape == (7, 5) and info['doppler_epoch'] == '2026-01-01T01:00:00'
    _, meta4 = io.read_nisar(path, meta=True, doppler=prod)
    r_mid = float(np.mean(np.linalg.norm(meta4['srp_pulses'] - meta4['tx'], axis=1)))
    assert meta4['doppler'] == pytest.approx(40.0 + 4.0 * (r_mid - 15e3) / 10e3, abs=0.05)
    assert any('from the RSLC file' in n and 'Doppler centroid' in n for n in meta4['notes'])
    # the beam center's points: ahead of the zero-Doppler ones by the squint's sine times the range
    lam = C / (col0['fmin'] + col0['S'].shape[1] // 2 * col0['df'])
    k = len(meta4['tx']) // 2
    v = meta4['tx'][k + 1] - meta4['tx'][k - 1]
    v /= np.linalg.norm(v)
    w = meta4['srp_pulses'][k] - meta4['tx'][k]
    sine = (w @ v) / np.linalg.norm(w)
    assert sine == pytest.approx(lam * meta4['doppler'] / (2 * 7500.0), rel=0.02)


def test_sentinel1_orbit_file(sentinel1, tmp_path):
    """orbit= for Sentinel-1: the look-alike's packet records written as an ESA orbit file (TAI stamps, 19 s ahead
    of GPS) read back through sentinel1.orbit_from_file give the same positions and the same image geometry."""
    from fastsar import sentinel1 as s1
    dat = safe = sentinel1['path']
    hdr = s1.parse_packets(np.memmap(dat, np.uint8, 'r'))
    ot, op, ov = s1.orbit_from_packets(hdr)
    gps0 = np.datetime64('1980-01-06T00:00:00', 'ns')
    eof = os.path.join(tmp_path, 'S1A_OPER_AUX_POEORB_OPOD_test.EOF')
    with open(eof, 'w') as f:
        f.write('<?xml version="1.0"?>\n<Earth_Explorer_File><Data_Block><List_of_OSVs>\n')
        for ti, pi, vi in zip(ot, op, ov):
            tai = gps0 + np.timedelta64(int(round((ti + 19.0) * 1e9)), 'ns')
            f.write(f'<OSV><TAI>TAI={str(tai)}</TAI><UTC>UTC=unused</UTC><X unit="m">{pi[0]:.6f}</X><Y unit="m">{pi[1]:.6f}</Y>'
                    f'<Z unit="m">{pi[2]:.6f}</Z><VX unit="m/s">{vi[0]:.6f}</VX><VY unit="m/s">{vi[1]:.6f}</VY><VZ unit="m/s">{vi[2]:.6f}</VZ>'
                    f'<Quality>NOMINAL</Quality></OSV>\n')
        f.write('</List_of_OSVs></Data_Block></Earth_Explorer_File>\n')
    t2, p2, v2 = s1.orbit_from_file(eof)
    assert np.abs(t2 - ot).max() < 1e-6 and np.abs(p2 - op).max() < 1e-5 and np.abs(v2 - ov).max() < 1e-5
    _, meta0 = io.read_sentinel1(safe, meta=True)
    _, meta1 = io.read_sentinel1(safe, meta=True, orbit=eof)
    assert np.abs(meta1['tx'] - meta0['tx']).max() < 1e-5 and any('orbit file' in n for n in meta1['notes'])
    with pytest.raises(ValueError, match='spans'):
        io.read_sentinel1(safe, orbit=(ot + 100.0, op, ov))


# ------------------------------------------------------------------------------------------- ALOS PALSAR ScanSAR

@pytest.fixture(scope='module')
def scansar(tmp_path_factory):
    """Six scatterers under a two-beam ScanSAR look-alike of a PALSAR WB1 level 1.0 product: two in each beam's own
    part of the swath and two where the beams' range windows overlap."""
    rng = np.random.default_rng(14)
    tg = np.array([[0.0, 0.0, 0.0], [-4000.0, -900.0, 0.0], [-6000.0, 700.0, 0.0], [4500.0, -500.0, 0.0], [6000.0, 1000.0, 0.0],
                   [1000.0, 1400.0, 0.0]])
    amp = np.exp(1j * rng.uniform(0, 2 * np.pi, len(tg)))
    d = str(tmp_path_factory.mktemp('scansar'))
    info = sim.write_palsar_scansar(d, tg, amp, lat0, lon0, h0, heading=heading, cycles=12)
    truth = io.ecf_to_geodetic(sim.to_ecf(tg, lat0, lon0, h0, heading))
    return dict(dir=d, tg=tg, truth=truth, info=info)


def test_form_scansar_interference_at_the_carrier(scansar, tmp_path):
    """form_scansar warns of a band at the carrier once a product, not once a burst, and passes the switch on."""
    import shutil
    d = str(shutil.copytree(scansar['dir'], tmp_path / 's'))
    p, head, r = _records(d)
    rng = np.random.default_rng(1)
    n = (r.shape[1] - 412) // 2
    sc = io._PalsarScene(d)
    z = np.fft.ifft(np.fft.fft(rng.standard_normal((len(r), n)) + 1j * rng.standard_normal((len(r), n)), axis=1)
                    * (np.abs(np.fft.fftfreq(n, 1 / sc.lead['sampling_rate'])) < 0.1e6), axis=1)
    z *= 3.0 / np.abs(z).std()
    k = np.arange(n)[None] < sc.fields['pixels'][:, None]                         # (each line's own pixels)
    for o, x in ((412, z.real), (413, z.imag)):
        r[:, o::2] = np.where(k, np.clip(r[:, o::2] + np.round(x), 0, 255), r[:, o::2])
    with open(p, 'wb') as fh:
        fh.write(bytes(head) + r.tobytes())
    kw = dict(spacing=200.0, backend='cpu', height=h0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        fastsar.form_scansar(d, **kw)
        n1 = len([x for x in w if 'at the carrier' in str(x.message)])
        fastsar.form_scansar(d, carrier_notch=True, **kw)
        assert (n1, len([x for x in w if 'at the carrier' in str(x.message)])) == (1, 1)
    with pytest.raises(ValueError, match="caller's read"):                        # a caller's reader has its own samples: not in silence
        fastsar.form_scansar(d, carrier_notch=True, reader=(io.palsar_bursts, io.read_palsar), **kw)


def test_palsar_bursts(scansar, palsar):
    """The burst list of a ScanSAR product: beams in turn, each burst's lines, and the lines left out at its start
    (the echoes of the previous beam's pulses); one burst read as a collection whose transmitter positions are the
    simulator's; a ScanSAR product without burst= and a stripmap product with it are refused."""
    info = scansar['info']
    bl = io.palsar_bursts(scansar['dir'])
    assert len(bl) == len(info['bursts']) == 24
    for b, t in zip(bl, info['bursts']):
        beam = info['beams'][t['beam'] - 1]
        assert (b['beam'], b['first'], b['lines']) == (t['beam'], t['first'], t['lines'])
        assert b['rank'] == beam['rank'] > 0 and b['valid'] == (t['first'] + beam['rank'], t['first'] + t['lines'])
        assert b['samples'] == beam['samples'] and b['prf'] == pytest.approx(beam['prf'])
    assert io.palsar_bursts(palsar['dir']) == []
    with pytest.raises(ValueError, match='palsar_bursts'):
        io.read_palsar(scansar['dir'])
    with pytest.raises(ValueError, match='not a ScanSAR'):
        io.read_palsar(palsar['dir'], burst=0)
    with pytest.raises(ValueError, match='24 bursts'):
        io.read_palsar(scansar['dir'], burst=24)
    col, meta = io.read_palsar(scansar['dir'], burst=3, meta=True)
    b = bl[3]
    lo, hi = b['valid']
    assert col['S'].shape[0] == hi - lo and np.isfinite(col['S']).all()
    assert meta['mode'] == 'SCANSAR' and meta['burst']['beam'] == 2 and meta['fixed_ref'] and meta['pulses'] == (lo, hi)
    assert any('ScanSAR burst 3 of 24, beam 2' in n for n in meta['notes'])
    assert np.abs(io.local_to_ecf(meta['tx'], meta) - info['tx'][lo:hi]).max() < 1e-2
    # from the window position (whole nanoseconds, 0.15 m), not the prefix's slant range in whole meters
    assert meta['slant_range'][0] == pytest.approx(info['beams'][1]['near'], abs=0.08)
    assert abs(info['beams'][1]['near'] - round(info['beams'][1]['near'])) > 0.1                # which that would miss
    assert np.abs(np.linalg.norm(meta['tx_velocity'], axis=1) - 7500.0).max() < 1e-3


def test_form_scansar(scansar):
    """The bursts formed by backprojection on a longitude-latitude grid and combined: every scatterer peaks within
    15 m of the truth (10 m pixels; a burst resolves about 90 m along track), the two scatterers of each beam come
    out at one power within 1.5 dB although the bursts see them through different parts of the azimuth beam, and a
    scatterer in the beams' overlap appears once."""
    px = 10.0
    sx, sy = px / (111320.0 * np.cos(np.radians(lat0))), px / 111132.0
    la, lo = scansar['truth'][0], scansar['truth'][1]
    bounds = (lo.min() - 150 * sx, la.min() - 150 * sy, lo.max() + 150 * sx, la.max() + 150 * sy)
    out = fastsar.form_scansar(scansar['dir'], spacing=(sx, sy), crs='EPSG:4326', bounds=bounds, height=h0, backend='cpu', flatten=False)
    img = out['data'] ** 2
    assert out['crs'] == 'EPSG:4326' and img.shape == out['looks'].shape == out['beam'].shape
    T = tuple(out['transform'])[:6]
    cols, rows = (lo - T[2]) / T[0] - 0.5, (la - T[5]) / T[4] - 0.5
    err, pk = [], []
    for r, c in zip(rows, cols):
        r0, c0 = int(round(r)), int(round(c))
        w = img[r0 - 12:r0 + 13, c0 - 12:c0 + 13]
        i, j = np.unravel_index(np.nanargmax(w), w.shape)
        err.append(px * np.hypot(r0 - 12 + i - r, c0 - 12 + j - c))
        pk.append(float(w[i, j]))
    pk_db = 10 * np.log10(np.array(pk))
    med = float(np.nanmedian(img[np.isfinite(img)]))
    print(f'ScanSAR look-alike: map {img.shape}, worst target offset {max(err):.1f} m, peak powers {np.round(pk_db - pk_db.max(), 2).tolist()} dB, '
          f'peak to median {10 * np.log10(max(pk) / med):.0f} dB, looks up to {np.nanmax(out["looks"]):.1f}')
    assert max(err) < 15.0
    assert abs(pk_db[1] - pk_db[2]) < 1.5 and abs(pk_db[3] - pk_db[4]) < 1.5          # beam 1's pair, beam 2's pair
    assert min(pk) / med > 1e3
    # beam centers measured from the looks agree with the zero squint of the look-alike
    assert set(out['profiles']) == {1, 2} and len(out['bursts']) == 24
    assert all(b['pixels'] > 0 for b in out['bursts']) and any('map grid' in n for n in out['notes'])
    with pytest.raises(ValueError, match='no burst selected'):
        fastsar.form_scansar(scansar['dir'], spacing=(sx, sy), crs='EPSG:4326', beams=[7])
    one = fastsar.form_scansar(scansar['dir'], spacing=(sx, sy), crs='EPSG:4326', bounds=bounds, height=h0, backend='cpu', flatten=False, beams=[1])
    assert set(np.unique(one['beam'])) <= {0, 1}
    r3, c3 = int(round(rows[3])), int(round(cols[3]))                                   # beam 2's own scatterer: not in beam 1's image
    w = one['data'][r3 - 12:r3 + 13, c3 - 12:c3 + 13]
    assert not np.isfinite(w).any() or np.nanmax(w) ** 2 < 1e-2 * pk[3]


@pytest.mark.parametrize('backend', ['cpu', 'jax', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_form_scansar_off_the_dem(scansar, backend, request):
    """A DEM with a gap, and one that ends inside the map: the pixels without a height are NaN and counted in a warning, the
    others those of the whole surface, and a surface that covers the map says nothing."""
    import warnings
    if backend == 'jax':
        request.getfixturevalue('jax_cpu')
    sx, sy = 25.0 / (111320.0 * np.cos(np.radians(lat0))), 25.0 / 111132.0
    la, lo = np.median(scansar['truth'][0]), np.median(scansar['truth'][1])
    kw = dict(spacing=(sx, sy), crs='EPSG:4326', bounds=(lo - 60 * sx, la - 50 * sy, lo + 60 * sx, la + 50 * sy), backend=backend, flatten=False)
    flat = lambda lat, lon: np.full(np.shape(lat), h0)
    with warnings.catch_warnings():
        warnings.simplefilter('error', fastsar.FastSARWarning)
        whole = fastsar.form_scansar(scansar['dir'], height=flat, **kw)
    T, seen = tuple(whole['transform'])[:6], np.isfinite(whole['data'])
    lon, lat = np.meshgrid(T[2] + (np.arange(seen.shape[1]) + 0.5) * T[0], T[5] + (np.arange(seen.shape[0]) + 0.5) * T[4])
    for gone in (np.hypot((lon - lo) / sx + 10, (lat - la) / sy) < 15.3, lon > lo + 20.3 * sx):
        hole = lambda la_, lo_: np.where(np.hypot((lo_ - lo) / sx + 10, (la_ - la) / sy) < 15.3, np.nan, h0) if gone[50, 50] else np.where(
            lo_ > lo + 20.3 * sx, np.nan, h0)
        with pytest.warns(fastsar.FastSARWarning, match=f'{int((gone & seen).sum())} of {gone.size} points have no position on the surface given'):
            out = fastsar.form_scansar(scansar['dir'], height=hole, **kw)
        assert np.array_equal(np.isfinite(out['data']), seen & ~gone) and not out['looks'][gone].any() and not out['beam'][gone].any()
        assert np.allclose(out['data'][seen & ~gone], whole['data'][seen & ~gone], rtol=2e-3, atol=1e-3 * np.nanmax(whole['data']))
        assert any('form_scansar' in n and 'no height' in n for n in out['notes'])


def _beam_sums(rows=240, cols=250, beams=(1, 2, 3), seed=3):
    """Sums of looks for three beams side by side, each over 100 columns and overlapping its neighbour by 30: pattern
    weights from 0 to 2 (some under the floor), powers with a range profile, a level per beam and speckle, slant
    ranges across each beam's window."""
    rng = np.random.default_rng(seed)
    num, den, rsum, span = {}, {}, {}, {}
    for i, k in enumerate(beams):
        c0, r0 = 70 * i, 800e3 + 50e3 * i
        r1 = r0 + 60e3
        rr = np.linspace(r0, r1, 100)[None, :]
        x = (rr - 0.5 * (r0 + r1)) / (0.5 * (r1 - r0))
        d = np.zeros((rows, cols), np.float32)
        d[:, c0:c0 + 100] = rng.uniform(0.0, 2.0, (rows, 100))
        p = 10.0 ** (0.1 * (-3.0 * x * x + 2.0 * i + rng.normal(0.0, 2.0, (rows, 100))))
        n_, r_ = np.zeros((rows, cols), np.float32), np.zeros((rows, cols), np.float32)
        n_[:, c0:c0 + 100] = d[:, c0:c0 + 100] * p
        r_[:, c0:c0 + 100] = d[:, c0:c0 + 100] * rr
        num[k], den[k], rsum[k], span[k] = n_, d, r_, (np.float64(r0), np.float64(r1))
    return num, den, rsum, span


@pytest.mark.parametrize('backend', ['jax', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_scansar_combination_on_device(backend, request):
    """form_scansar's combination on a device (CuPy, or JAX without float64) against the host's on the same sums of
    three overlapping beams: the same pixels finite, the mosaic, looks and beam within rounding, each beam's range
    profile (the median power in 96 bins of slant range, sorted on the device) and the offsets that level the
    beams within 1e-4 dB (CuPy's float32 logarithm and NumPy's differ in the last bit)."""
    from fastsar import scansar
    num, den, rsum, span = _beam_sums()
    used = sorted(num)
    ref = scansar._combine_host({k: v.copy() for k, v in num.items()}, den, {k: v.copy() for k, v in rsum.items()}, used,
                                span, True, 0.02, *num[1].shape)
    if backend == 'jax':
        request.getfixturevalue('jax_cpu')
        import jax
        import jax.numpy as xp
        got = scansar._combine_device(xp, dict(num), dict(den), dict(rsum), used, span, True, 0.02, jit=jax.jit)
    else:
        import cupy as xp
        got = scansar._combine_device(xp, {k: xp.asarray(v) for k, v in num.items()}, {k: xp.asarray(v) for k, v in den.items()},
                                      {k: xp.asarray(v) for k, v in rsum.items()}, used, span, True, 0.02)
    (d0, l0, b0), f0, o0, u0 = ref
    (d1, l1, b1), f1, o1, u1 = got
    fin = np.isfinite(d0)
    assert fin.sum() > 0.5 * fin.size and (np.isfinite(d1) == fin).all()
    err = np.abs(d1[fin] - d0[fin]).max() / np.abs(d0[fin]).max()
    print(f'  {backend}: mosaic {20 * np.log10(err + 1e-30):.0f} dB from the host\'s; offsets {o0} against {o1}; '
          f'beam labels differing {(b1 != b0).mean():.1e}')
    assert err < 1e-5 and np.abs(l1 - l0).max() < 1e-5 * np.abs(l0).max()
    assert (b1 != b0).mean() < (1e-9 if backend == 'cuda' else 1e-3)
    assert u0 == u1 == [] and set(o0) == set(o1) == {2, 3}
    for k in used:
        assert f0[k] is not None and f1[k] is not None and np.array_equal(f0[k]['range'], f1[k]['range'])
        assert np.abs(f0[k]['db'] - f1[k]['db']).max() < 1e-4 and abs(o0.get(k, 0.0) - o1.get(k, 0.0)) < 1e-4


@pytest.mark.parametrize('backend', ['jax', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_form_scansar_backends_agree(scansar, backend, request):
    """form_scansar on a device against the cpu backend on the look-alike, flattened and with a surface function (the
    map rows then computed while the bursts form): within -60 dB of the cpu mosaic and finite on the same pixels."""
    if backend == 'jax':
        request.getfixturevalue('jax_cpu')
    px = 20.0
    sx, sy = px / (111320.0 * np.cos(np.radians(lat0))), px / 111132.0
    la, lo = scansar['truth'][0], scansar['truth'][1]
    bounds = (lo.min() - 80 * sx, la.min() - 80 * sy, lo.max() + 80 * sx, la.max() + 80 * sy)
    surface = lambda lat, lon: h0 + 0.0 * np.asarray(lat)
    kw = dict(spacing=(sx, sy), crs='EPSG:4326', bounds=bounds, height=surface)
    a = fastsar.form_scansar(scansar['dir'], backend='cpu', **kw)
    b = fastsar.form_scansar(scansar['dir'], backend=backend, **kw)
    fa, fb = np.isfinite(a['data']), np.isfinite(b['data'])
    assert fa.sum() > 0 and (fa == fb).all()
    err = np.linalg.norm(b['data'][fa] - a['data'][fa]) / np.linalg.norm(a['data'][fa])
    print(f'  {backend}: {20 * np.log10(err + 1e-30):.0f} dB from the cpu mosaic; timing {b["timing"]}')
    assert err < 1e-3 and (b['beam'] == a['beam']).mean() > 0.999
    for k in a['profiles']:                              # the beam centers the looks show (the histograms of u)
        assert abs(b['profiles'][k].get('beam_center', 0.0) - a['profiles'][k].get('beam_center', 0.0)) < 1e-9


# --------------------------------------------------------------------------------------------- ERS-1/2 raw (CEOS)

def _ers_scene(d, flavor, **kw):
    """Eight scatterers 850 km from an ERS look-alike's track (nine pulse intervals of echo delay need the range)."""
    rng = np.random.default_rng(15)
    col = sim.make_collect(res=10.0, scene=2400.0, r0=850e3, graze_deg=67.0, fc=5.3e9)
    gx, gy = np.meshgrid([-900.0, -100.0, 800.0], [-850.0, 50.0, 950.0], indexing='ij')
    tg = np.stack([gx.ravel()[:8], gy.ravel()[:8], np.zeros(8)], 1)
    amp = np.exp(1j * rng.uniform(0, 2 * np.pi, 8))
    info = sim.write_ers(d, col, tg, amp, lat0, lon0, h0, heading=heading, flavor=flavor, **kw)
    return dict(dir=d, col=col, truth=io.ecf_to_geodetic(sim.to_ecf(tg, lat0, lon0, h0, heading)), info=info)


@pytest.fixture(scope='module')
def ers(tmp_path_factory):
    """ESA's flavor, with two lines missing and a sampling window start that steps part way through."""
    return _ers_scene(str(tmp_path_factory.mktemp('ers')), 'esa', missing=(40, 41), swst_step=(150, 22))


def _target_errors(out, truth, half=6):
    img = np.abs(out['image'])
    err = []
    for (i, j) in products.locate(out, *truth):
        i0, j0 = int(round(i)), int(round(j))
        w = img[max(0, i0 - half):i0 + half + 1, max(0, j0 - half):j0 + half + 1]
        pi, pj = np.unravel_index(np.argmax(w), w.shape)
        err.append(np.hypot((max(0, i0 - half) + pi - i) * out['spx'], (max(0, j0 - half) + pj - j) * out['spy']))
    return max(err), img.max() / np.median(img)


def test_read_ers_gyroless_doppler(ers, tmp_path):
    """ERS-2 data from February 2000 on (mono-gyro, then zero-gyro piloting) can carry a Doppler centroid more than
    half a PRF from zero, which doppler='auto' cannot place: the reader warns and notes it; with the Doppler given, or
    for data of the years with gyroscopes, it does not."""
    import datetime
    import warnings
    late = _ers_scene(str(tmp_path), 'asf', day=datetime.date(2011, 6, 29))
    with pytest.warns(UserWarning, match='without gyroscopes'):
        _, meta = io.read_ers(late['dir'], meta=True, pulses=(0, 64))
    assert meta['start'].startswith('2011-06-29') and any('without gyroscopes' in n for n in meta['notes'])
    for path, kw in ((late['dir'], dict(doppler=0.0)), (ers['dir'], {})):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            _, meta = io.read_ers(path, meta=True, pulses=(0, 64), **kw)
        assert not any('gyroscopes' in str(x.message) for x in w) and not any('gyroscopes' in n for n in meta['notes'])


def test_read_ers_chirp_rate(tmp_path, monkeypatch):
    """The reader compresses with raw.ERS_CHIRP_RATE whatever the leader annotates, notes an annotation that differs,
    and takes chirp_rate= in its place; a look-alike written with ESA's annotated rate (4.17788e11) reads at it when
    told to."""
    import warnings
    monkeypatch.setattr(raw, 'ERS_CHIRP_RATE', 4.17788e11)
    e = _ers_scene(str(tmp_path), 'esa')
    monkeypatch.undo()
    assert raw.ERS_CHIRP_RATE == pytest.approx(4.18988e11)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        _, meta = io.read_ers(e['dir'], meta=True, pulses=(0, 64))
        _, given = io.read_ers(e['dir'], meta=True, pulses=(0, 64), chirp_rate=4.17788e11)
    note = [n for n in meta['notes'] if 'annotates the chirp' in n]
    assert note and '4.17788e+11' in note[0] and '4.18988e+11' in note[0] and 'the default' in note[0]
    assert not any('annotates the chirp' in n for n in given['notes']) and 'chirp 15.51 MHz' in given['notes'][0]
    assert 'chirp 15.55 MHz' in meta['notes'][0]


def test_read_ers(ers):
    """The reader's pulse train holds the missing lines as zero rows, the window start change is noted, the
    transmitter positions follow from the on-board counter and the leader's clock pair to within the counter's
    1/256 s tick as the latched values resolve it, and the dispatcher finds the reader from the leader's mission."""
    info = ers['info']
    col, meta = io.read_ers(ers['dir'], meta=True, height=h0)
    S = col['S']
    P = len(ers['col'].ant)
    assert S.shape[0] == P and info['lines'] == P - 2 and np.isfinite(S).all()
    assert np.abs(S[[40, 41]]).max() == 0 and np.abs(S[39]).max() > 0
    assert meta['collector'] == 'ERS2' and meta['mode'] == 'STRIPMAP' and meta['prf'] == pytest.approx(1.0 / info['pri'])
    notes = ' | '.join(meta['notes'])
    assert '2 of' in notes and 'missing lines' in notes and 'sampling window start changes' in notes and 'electronic delay' in notes
    d = np.abs(io.local_to_ecf(meta['tx'], meta) - info['tx']).max()
    print(f'ERS look-alike: transmitter positions within {d:.2f} m, S {S.shape}, band {S.shape[1] * col["df"] / 1e6:.2f} MHz')
    assert d < 3.0                                               # the counter's tick is 26 m of track; 70 latches resolve it
    assert S.shape[1] * col['df'] == pytest.approx(15.51e6, rel=0.02)
    c2, m2 = io.read_collection(info['data'], meta=True, height=h0, pulses=(10, 110), polarization='VV')
    assert c2['S'].shape[0] == 100 and m2['pulses'] == (10, 110) and any('not applicable to an ERS raw product' in n for n in m2['notes'])
    with pytest.raises(ValueError, match='doppler'):
        io.read_ers(ers['dir'], doppler='guess')


@pytest.fixture(scope='module')
def ers_ccrs(tmp_path_factory):
    """CCRS's layout (the Gatineau station's frames of 1999 in GMTSAR's archive): 12,060-byte records with the
    auxiliary bytes ten bytes early, a 13,776-byte leader whose one state vector lies 40 minutes before the lines,
    labelled inertial without interval or hour angle, and a sampling rate rounded to 18.96 MHz; two lines whose
    auxiliary bytes are corrupt."""
    return _ers_scene(str(tmp_path_factory.mktemp('ers_ccrs')), 'ccrs', corrupt=(60, 61))


def _position_record(n, interval, frame, hour_angle, pos, vel, t0=63895.736):
    """A platform position record of n vectors as CCRS writes it (D exponents; the interval and the hour angle
    blank when None)."""
    rec = bytearray(b' ' * 8960)
    rec[:12] = sim._ceos_header(3, (18, 30, 18, 20), 8960)
    sim._ceos_put(rec, 141, f'{n:4d}1999  10  20 293')
    sim._ceos_put(rec, 161, sim._ceos_d(t0))
    if interval is not None:
        sim._ceos_put(rec, 183, sim._ceos_d(interval))
    sim._ceos_put(rec, 205, frame.ljust(64))
    if hour_angle is not None:
        sim._ceos_put(rec, 269, sim._ceos_d(hour_angle))
    for j in range(n):
        for c in range(3):
            sim._ceos_put(rec, 387 + 22 * (6 * j + c), sim._ceos_d(pos[j][c]))
            sim._ceos_put(rec, 387 + 22 * (6 * j + 3 + c), sim._ceos_d(vel[j][c]))
    return bytes(rec)


def test_ceos_state_vectors_ccrs():
    """CCRS's platform position record: one vector without interval, labelled inertial without an hour angle while
    its speed is that of the Earth-fixed frame (orbit 23528's, at the ascending node), is read as Earth-fixed and
    said so; the same vector truly inertial is refused for want of the hour angle, and turned by one when given;
    several vectors without an interval, or a record without its number of vectors, are refused by name."""
    p = np.array([2300505.15, 6786210.80, -1.75])
    v = np.array([1541.45903, -531.49125, 7377.14409])
    sv = raw.ceos_state_vectors(_position_record(1, None, 'INERTIAL', None, [p], [v]))
    assert sv['time'].tolist() == [63895.736] and np.allclose(sv['pos'][0], p) and np.allclose(sv['vel'][0], v)
    assert not sv['rotated'] and 'Earth-fixed by their speed' in sv['note']
    w = v + np.cross([0.0, 0.0, 7.2921158553e-5], p)                     # the vector's velocity in the inertial frame
    with pytest.raises(ValueError, match='without a Greenwich mean hour angle'):
        raw.ceos_state_vectors(_position_record(1, None, 'INERTIAL', None, [p], [w]))
    turned = raw.ceos_state_vectors(_position_record(1, None, 'INERTIAL', 30.0, [p], [w]))
    assert turned['rotated'] and turned['note'] == '' and np.linalg.norm(turned['pos'][0]) == pytest.approx(np.linalg.norm(p))
    with pytest.raises(ValueError, match='3 data points but no time interval between them'):
        raw.ceos_state_vectors(_position_record(3, None, 'EARTH CENTERED ROTATING', None, [p] * 3, [v] * 3))
    three = raw.ceos_state_vectors(_position_record(3, 4.167, 'EARTH CENTERED ROTATING', None, [p] * 3, [v] * 3))
    assert np.allclose(np.diff(three['time']), 4.167) and not three['rotated'] and three['note'] == ''
    blank = bytearray(_position_record(1, None, 'INERTIAL', None, [p], [v]))
    blank[140:144] = b'    '
    with pytest.raises(ValueError, match='number of data points'):
        raw.ceos_state_vectors(bytes(blank))


def _ers_file(layout, n=8, corrupt=()):
    """A data file of n signal records in one of the layouts seen: 'esa' (11,644 bytes, the auxiliary bytes at 203,
    the descriptor declaring a 400-byte prefix), 'asf' (the same declaring 412) or 'ccrs' (12,060 bytes, the
    auxiliary bytes at 193, a suffix of 416): format counts from 1000, window start code 900, PRI code 2820, the
    same samples in each."""
    rl, a, prefix, suffix = {'esa': (11644, 202, ' 400', '   0'), 'asf': (11644, 202, ' 412', '   0'),
                             'ccrs': (12060, 192, ' 400', ' 416')}[layout]
    desc = bytearray(b' ' * rl)
    desc[:12] = sim._ceos_header(1, (63, 192, 18, 18), rl)
    for pos, text in ((181, f'{n:6d}'), (187, f'{rl:6d}'), (249, f'{5616:8d}'), (277, prefix), (281, f'{11232:8d}'), (289, suffix)):
        sim._ceos_put(desc, pos, text)
    recs = np.zeros((n, rl), np.uint8)
    for i in range(n):
        r = bytearray(rl)
        r[:12] = sim._ceos_header(i + 2, (50, 11 if layout == 'esa' else 10, 31, 20), rl)
        r[a] = 0xAA; r[a + 2:a + 6] = (5000 + i // 4).to_bytes(4, 'big'); r[a + 6] = 0xAA
        r[a + 8:a + 12] = (1000 + i).to_bytes(4, 'big'); r[a + 12:a + 14] = (900).to_bytes(2, 'big'); r[a + 14:a + 16] = (2820).to_bytes(2, 'big')
        if i in corrupt:
            r[a:a + 16] = bytes((37 * i + 11 * k) % 251 for k in range(16))
        r[412:412 + 11232] = ((np.arange(11232) + i) % 32).astype(np.uint8).tobytes()
        recs[i] = np.frombuffer(bytes(r), np.uint8)
    return np.frombuffer(bytes(desc) + recs.tobytes(), np.uint8)


def test_ers_layouts():
    """The signal records of ESA's, ASF's and CCRS's files, told apart by their descriptor and by where the fixed
    code of their auxiliary bytes lies, give the same fields and samples; a descriptor that contradicts its records
    and records without the auxiliary bytes are refused."""
    got = {}
    for name, (rl, a) in {'esa': (11644, 202), 'asf': (11644, 202), 'ccrs': (12060, 192)}.items():
        mm = _ers_file(name)
        lay = raw.ers_layout(mm)
        assert (lay['record'], lay['aux'], lay['data'], lay['samples'], lay['records']) == (rl, a, 412, 5616, 8), name
        got[name] = raw.ers_lines(mm, 0, 8, layout=lay)
    for name in ('asf', 'ccrs'):
        assert all(np.array_equal(got[name][0][k], got['esa'][0][k]) for k in got['esa'][0]) and np.array_equal(got[name][1], got['esa'][1])
    f = got['esa'][0]
    assert f['ifc'].tolist() == list(range(1000, 1008)) and set(f['swst']) == {900} and set(f['pri']) == {2820} and set(f['activity']) == {0xAA}
    bad = _ers_file('esa').copy()
    bad[186:192] = np.frombuffer(b' 11600', np.uint8)
    with pytest.raises(ValueError, match='bytes 187 to 192'):
        raw.ers_layout(bad)
    with pytest.raises(ValueError, match='no ERS auxiliary data'):
        raw.ers_layout(_ers_file('ccrs', corrupt=range(8)))


def test_read_ers_ccrs(ers_ccrs, tmp_path):
    """CCRS's layout read end to end: the leader of 13,776 bytes, the instrument's sampling rate in place of the
    leader's rounded one, the one vector read as Earth-fixed and the orbit integrated from it over 40 minutes (with
    a warning that its accuracy is the vector's), the auxiliary bytes found ten bytes early, the two corrupt lines
    left out (their pulses zero) without losing the lines after them; a leader without its clock pair refused."""
    info = ers_ccrs['info']
    assert os.path.getsize(info['leader']) == 13776
    lead = raw.ers_leader(open(info['leader'], 'rb').read())
    assert lead['sampling_rate'] == raw.ERS_SAMPLING and lead['sampling_rate_leader'] == pytest.approx(18.9599991e6) and len(lead['sv_time']) == 1
    with pytest.warns(UserWarning, match='precise orbit'):
        col, meta = io.read_ers(ers_ccrs['dir'], meta=True, height=h0)
    S = col['S']
    P = len(info['tx'])
    assert S.shape[0] == P and info['lines'] == P and np.isfinite(S).all()
    assert np.abs(S[[60, 61]]).max() == 0 and np.abs(S[59]).max() > 0 and np.abs(S[62:]).max(1).min() > 0
    notes = ' | '.join(meta['notes'])
    for s in ('1 state vector of the leader', 'integrated from it over up to 24', 'Earth-fixed by their speed', "rounds the instrument's",
              'records of 12060 bytes, the auxiliary data at byte 193', '2 lines out of order, repeated, corrupt'):
        assert s in notes, s
    d = np.abs(io.local_to_ecf(meta['tx'], meta) - info['tx']).max()
    print(f'ERS look-alike (CCRS): transmitter positions within {d:.2f} m of the orbit flown')
    assert d < 3.0
    assert meta['prf'] == pytest.approx(1.0 / info['pri'])
    led = bytearray(open(info['leader'], 'rb').read())
    led[720 + 982:720 + 998] = b' ' * 16                                  # the satellite's binary time code
    (tmp_path / 'x.ldr').write_bytes(bytes(led))
    os.symlink(info['data'], tmp_path / 'x.dat')
    with pytest.raises(ValueError, match='satellite clock pair'):
        io.read_ers(str(tmp_path / 'x.dat'))


@pytest.mark.filterwarnings("ignore:the leader's orbit lies")
def test_form_ers(ers, ers_ccrs, tmp_path):
    """form_cphd on the look-alikes of the three layouts: the scatterers peak within 12 m of the truth on a 5 m grid
    (10 m slant range resolution at a steep look is 25 m on the ground)."""
    for label, e in (('ESA', ers), ('ASF', _ers_scene(str(tmp_path), 'asf')), ('CCRS', ers_ccrs)):
        # the window is 44 km of slant range and the scatterers lie near its start: the reference points at their range
        out = fastsar.form_cphd(e['dir'], backend='cpu', spacing=5.0, height=h0, extent=(2600.0, 2600.0), reader_options=dict(reference_range=850e3))
        worst, pk = _target_errors(out, e['truth'])
        print(f'ERS look-alike ({label}): {out["image"].shape} image, peak to median {pk:.0f}, worst target offset {worst:.1f} m')
        assert out['mode'] == 'moving' and worst < 12.0 and pk > 50


# ------------------------------------------------------------------------------------------- RADARSAT-1 raw (CEOS)

@pytest.fixture(scope='module')
def radarsat(tmp_path_factory):
    """Eight scatterers under a RADARSAT-1 fine-beam (F2) look-alike: a line missing, the receiver's attenuation
    stepping from 8 to 14 dB part way, a replica on every eighth line."""
    rng = np.random.default_rng(16)
    col = sim.make_collect(res=10.0, scene=2400.0, r0=850e3, graze_deg=49.5, fc=5.3e9)
    gx, gy = np.meshgrid([-900.0, -100.0, 800.0], [-850.0, 50.0, 950.0], indexing='ij')
    tg = np.stack([gx.ravel()[:8], gy.ravel()[:8], np.zeros(8)], 1)
    amp = np.exp(1j * rng.uniform(0, 2 * np.pi, 8))
    d = str(tmp_path_factory.mktemp('radarsat'))
    info = sim._write_radarsat1(d, col, tg, amp, lat0, lon0, h0, heading=heading, missing=(33,), agc=(8, (len(col.ant) // 2, 14)))
    return dict(dir=d, col=col, truth=io.ecf_to_geodetic(sim.to_ecf(tg, lat0, lon0, h0, heading)), info=info, tg=tg, amp=amp)


def test_rsat_aux_and_samples():
    """The auxiliary data's bit fields and the 4-bit sample code."""
    a = np.zeros((1, 50), np.uint8)
    a[0, 8] = 0x80; a[0, 19] = 17; a[0, 22] = 0x10; a[0, 25] = 4283 >> 5; a[0, 26] = (4283 & 0x1F) << 3
    a[0, 27] = 1262 >> 4; a[0, 28] = (1262 & 0xF) << 4; a[0, 29] = 1548 >> 4; a[0, 30] = (1548 & 0xF) << 4; a[0, 49] = 0x40 | 34
    f = raw.rsat_aux(a)
    assert f['imaging'][0] and f['beam'][0] == 17 and f['beams'][0] == 1 and f['adc'][0] == 1 and f['replica'][0]
    assert (f['prf_code'][0], f['start_code'][0], f['duration_code'][0]) == (4283, 1262, 1548) and f['agc'][0] == 10.0
    assert 8 * (((1548 + 1) * 6 - 2) // 8) == 9288                     # the samples per line of the fine beam scene of Cumming and Wong's CD
    rec = bytes(242) + bytes([0, 7, 8, 15, 1, 0x1F])
    assert np.allclose(raw.rsat_samples(rec, 0, 0, 3), [0.5 + 7.5j, -7.5 - 0.5j, 1.5 - 0.5j])


def test_propagate_orbit():
    """The integrated orbit against the closed form of a circular equatorial orbit under J2, 8 minutes from a state
    vector, and an inertial leader's vectors against the Earth-fixed ones they were made from."""
    mu, re, j2, om = 3.986004418e14, 6378137.0, 1.08262668e-3, 7.2921158553e-5
    r = 7.17e6
    n = np.sqrt(mu / r ** 3 * (1 + 1.5 * j2 * (re / r) ** 2))
    fixed = lambda t: (np.array([r * np.cos((n - om) * t), r * np.sin((n - om) * t), 0.0]),
                       np.array([-r * (n - om) * np.sin((n - om) * t), r * (n - om) * np.cos((n - om) * t), 0.0]))
    p0, v0 = fixed(0.0)
    p, v = raw.propagate_orbit(np.array([0.0]), p0[None], v0[None], np.array([480.0, -240.0]))
    for k, t in enumerate((480.0, -240.0)):
        pe, ve = fixed(t)
        assert np.abs(p[k] - pe).max() < 1e-2 and np.abs(v[k] - ve).max() < 1e-4


def test_read_radarsat1(radarsat):
    info = radarsat['info']
    col, meta = io._read_radarsat1(radarsat['dir'], meta=True, height=h0, doppler=None)
    S = col['S']
    P = len(radarsat['col'].ant)
    assert S.shape[0] == P and info['lines'] == P - 1 and np.isfinite(S).all() and np.abs(S[33]).max() == 0
    assert meta['collector'] == 'RADARSAT-1' and meta['beam'] == 'F2' and meta['rank'] == info['rank']
    assert meta['prf'] == pytest.approx(1.0 / info['pri']) and meta['chirp_rate'] == pytest.approx(info['rate'], rel=5e-3)
    notes = ' | '.join(meta['notes'])
    assert 'chirp rate from' in notes and 'missing lines' in notes and 'attenuation 8 to 14 dB compensated' in notes and 'inertial' in notes
    d = np.abs(io.local_to_ecf(meta['tx'], meta) - info['tx']).max()
    # the receiver's attenuation is taken out: the lines before and after its step carry one level
    lev = np.abs(S).mean(1)
    step = P // 2
    ratio = lev[step:step + 20].mean() / lev[step - 20:step].mean()
    _, m_raw = io._read_radarsat1(radarsat['dir'], meta=True, height=h0, doppler=None, agc=False, chirp='nominal')
    print(f'RADARSAT-1 look-alike: transmitter positions within {d:.3f} m, level across the attenuation step {ratio:.3f}, '
          f'chirp {meta["chirp_rate"] / 1e11:.4f}e11 Hz/s over {meta["pulse_length"] * 1e6:.2f} us')
    assert d < 0.05 and abs(ratio - 1.0) < 0.1 and any('nominal chirp' in n for n in m_raw['notes'])
    c2, m2 = _read_internal_radarsat1(info['data'], meta=True, height=h0, pulses=(8, 108), doppler=None)   # the data file
    assert c2['S'].shape[0] == 100 and m2['collector'] == 'RADARSAT-1'
    _, m3 = io._read_radarsat1(radarsat['dir'], meta=True, height=h0)                  # the centroid by the echoes and the geometry
    assert any('PRF ambiguity from the broadside geometry' in n for n in m3['notes'])


def test_radarsat1_scansar_refused(tmp_path):
    col = sim.make_collect(res=20.0, scene=1200.0, r0=850e3, graze_deg=49.5, fc=5.3e9)
    sim._write_radarsat1(str(tmp_path), col, np.zeros((1, 3)), np.ones(1), lat0, lon0, h0, beams=4, samples=3000)
    with pytest.raises(ValueError, match='ScanSAR'):
        io._read_radarsat1(str(tmp_path))


def _read_internal_radarsat1(path, **kw):
    """io.read_collection's keyword filtering with the internal RADARSAT-1 reader, which read_collection refuses."""
    import inspect
    allowed = set(inspect.signature(io._read_radarsat1).parameters)
    return io._read_radarsat1(path, **{k: v for k, v in kw.items() if k in allowed})


def test_read_collection_refuses_radarsat1(radarsat):
    with pytest.raises(ValueError, match='RADARSAT-1'):
        io.read_collection(radarsat['dir'], meta=True)
    with pytest.raises(ValueError, match='RADARSAT-1'):
        fastsar.form_cphd(radarsat['dir'], backend='cpu', spacing=5.0, height=h0, extent=(2600.0, 2600.0))


def test_form_radarsat1(radarsat, monkeypatch):
    # the internal reader through form_cphd's formation (read_collection refuses RADARSAT-1 since 1.0)
    monkeypatch.setattr(io, 'read_collection', _read_internal_radarsat1)
    out = fastsar.form_cphd(radarsat['dir'], backend='cpu', spacing=5.0, height=h0, extent=(2600.0, 2600.0),
                            reader_options=dict(reference_range=850e3, doppler=None))
    worst, pk = _target_errors(out, radarsat['truth'])
    print(f'RADARSAT-1 look-alike: {out["image"].shape} image, peak to median {pk:.0f}, worst target offset {worst:.1f} m')
    assert out['mode'] == 'moving' and worst < 8.0 and pk > 50


# ---------------------------------------------------------------------------------------------- the moving receiver

def _wide_track(r0, graze_deg, fc, res, prf, speed=7500.0):
    """A straight track whose aperture resolves res along the track at range r0, pulses at the PRF for speed."""
    from fastsar.api import Collect
    dy = speed / prf
    n = int(C / fc * r0 / (2 * res) / dy)
    psi = np.radians(graze_deg)
    y = (np.arange(n) - (n - 1) / 2.0) * dy
    ant = np.stack([np.full(n, -r0 * np.cos(psi)), y, np.full(n, r0 * np.sin(psi))], 1)
    df = C / (2.0 * res) / 64
    return Collect(fmin=fc - 32 * df, df=df, K=64, ant=ant, res=res)


@pytest.fixture(scope='module')
def wide_swath(tmp_path_factory):
    """Each raw reader's look-alike of three scatterers 20 km of ground apart across a wide swath (15 km for
    RADARSAT-1's fine beam), written with the receiver moved on by each echo's travel time as a satellite's is."""
    d0 = tmp_path_factory.mktemp('wide')
    h, hd = 700.0, 190.0
    out = {}
    for name, fc, prf, r0, graze, x in (('nisar', 1.257e9, 250.0, 800e3, 55.0, 20e3), ('palsar', 1.270e9, 250.0, 800e3, 55.0, 20e3),
                                         ('ers', 5.3e9, 1679.9, 847.6e3, 67.0, 20e3), ('radarsat1', 5.3e9, 1257.0, 1000e3, 50.0, 15e3)):
        col = _wide_track(r0, graze, fc, 10.0, prf)
        tg = np.stack([np.array([-x, 0.0, x]), np.zeros(3), np.zeros(3)], 1)
        d = str(d0 / name)
        os.makedirs(d)
        kw = dict(heading=hd, troposphere=False)
        if name == 'nisar':
            path = os.path.join(d, 'l0b.h5')
            sim.write_nisar(path, col, tg, np.ones(3), lat0, lon0, h, **kw)
        elif name == 'palsar':
            path = d
            sim.write_palsar(d, col, tg, np.ones(3), lat0, lon0, h, **kw)
        elif name == 'ers':
            path = d
            sim.write_ers(d, col, tg, np.ones(3), lat0, lon0, h, prf=prf, **kw)
        else:
            path = d
            sim._write_radarsat1(d, col, tg, np.ones(3), lat0, lon0, h, prf=prf, **kw)
        out[name] = dict(path=path, truth=sim.to_ecf(tg, lat0, lon0, h, hd), height=h)
    return out


def _read_wide(case, name):
    opts = dict(meta=True, height=case['height'], troposphere=False)
    if name in ('ers', 'radarsat1'):
        opts['doppler'] = 0.0
    if name == 'radarsat1':
        return _read_internal_radarsat1(case['path'], **opts)
    return io.read_collection(case['path'], **opts)


def _along(meta):
    k = len(meta['tx']) // 2
    v = meta['tx'][k + 1] - meta['tx'][k - 1]
    v[2] = 0.0
    return v / np.linalg.norm(v)


@pytest.mark.parametrize('backend', ['cpu', 'jax', pytest.param('cuda', marks=pytest.mark.cuda)])
@pytest.mark.parametrize('name', ['nisar', 'palsar', 'ers', 'radarsat1'])
def test_receiver_at_each_pixels_echo(wide_swath, name, backend, request):
    """The raw readers take each pulse's receiver at the echo time of its reference point at mid swath, which puts
    a target at range r v (r_ref - r) / c along the track from its place (a few tenths of a meter at the edges of
    these swaths); backproject(receive=meta['receive']) moves each pixel's receiver to its own echo time and puts
    them where they are, within 0.15 m. ERS's line times, recovered from a counter of 1/256 s, leave a shift common
    to the three scatterers (0.18 m here), so ERS is judged on the scatterers' spread along the track."""
    if backend == 'jax':
        request.getfixturevalue('jax_cpu')
    case = wide_swath[name]
    col, meta = _read_wide(case, name)
    along = _along(meta)
    across = np.cross([0.0, 0.0, 1.0], along)
    k = len(meta['tx']) // 2
    speed = float(np.linalg.norm(meta['receive']['vel'][k]))
    rref = 0.5 * C * float(meta['receive']['delay'][k])
    g = (np.arange(41) - 20) * 0.5
    got = {}
    for rx in (False, True):
        offs, pred = [], []
        for p in case['truth']:
            c = (p - meta['origin']) @ meta['R'].T
            pts = c + g[:, None, None] * along + g[None, :, None] * across
            img = np.abs(backproject(col['S'], meta['tx'], col['fmin'], col['df'], pts, rcv=meta['rcv'], ref=meta['ref'],
                                     backend=backend, upsample=16, receive=meta['receive'] if rx else None))
            i, j = np.unravel_index(np.argmax(img), img.shape)
            assert 0 < i < 40 and 0 < j < 40
            fi = 0.5 * (img[i - 1, j] - img[i + 1, j]) / (img[i - 1, j] - 2 * img[i, j] + img[i + 1, j])
            offs.append((i + fi - 20) * 0.5)
            pred.append(speed * (rref - np.linalg.norm(c - meta['tx'][k])) / C)
        got[rx] = np.array(offs)
    pred = np.array(pred)
    print(f'  {name} {backend}: mid-swath receiver {np.round(got[False], 3)} m (predicted {np.round(pred, 3)}), '
          f'receive= {np.round(got[True], 3)} m')
    if name == 'ers':
        assert np.ptp(got[True]) < 0.05 and np.abs(np.ptp(got[False] - pred)) < 0.05 and np.ptp(pred) > 0.3
    else:
        assert np.abs(got[True]).max() < 0.15 and np.abs(got[False] - pred).max() < 0.15 and np.ptp(pred) > 0.3


@pytest.mark.parametrize('name', ['nisar', 'palsar'])
def test_factorized_receiver_per_patch(wide_swath, name):
    """form_cphd's patches take the receiver at each patch center's echo time (patches.form_mosaic(receive=)): the
    scatterers at the swath's edges lie within 0.15 m of their place along the track."""
    case = wide_swath[name]
    out = fastsar.form_cphd(case['path'], backend='cpu', spacing=(0.5, 1.0), extent=(200.0, 42000.0), height=case['height'],
                            troposphere=False)
    img = np.abs(out['image'])
    lat, lon, hh = io.ecf_to_geodetic(case['truth'])
    errs = []
    for (i, j) in products.locate(out, lat, lon, hh):
        i0, j0 = int(round(i)), int(round(j))
        w = img[i0 - 40:i0 + 41, j0 - 40:j0 + 41]
        a, b = np.unravel_index(np.argmax(w), w.shape)
        A, B = i0 - 40 + a, j0 - 40 + b
        fa = 0.5 * (img[A - 1, B] - img[A + 1, B]) / (img[A - 1, B] - 2 * img[A, B] + img[A + 1, B])
        errs.append((A + fa - i) * out['spx'])
    print(f'  {name}: along-track offsets {np.round(errs, 3)} m')
    assert np.abs(errs).max() < 0.15


# ---------------------------------------------------------------------------------------------- each pixel's troposphere

@pytest.fixture(scope='module')
def tropo_swath(tmp_path_factory):
    """Each raw reader's look-alike of three scatterers 20 km of ground apart across a wide swath (15 km for
    RADARSAT-1's beam), the middle one 1,500 m above the others, written twice: every echo carrying the standard
    atmosphere's delay of its own scatterer (the simulator's troposphere=True), and without any (the twin whose
    image gives each look-alike's own range offsets: the PALSAR look-alike's are 0.35 m)."""
    d0 = tmp_path_factory.mktemp('tropo')
    h, hd = 700.0, 190.0
    out = {}
    for name, fc, prf, r0, graze, x in (('nisar', 1.257e9, 250.0, 800e3, 55.0, 20e3), ('palsar', 1.270e9, 250.0, 800e3, 55.0, 20e3),
                                         ('ers', 5.3e9, 1679.9, 847.6e3, 67.0, 20e3), ('radarsat1', 5.3e9, 1257.0, 1000e3, 50.0, 15e3)):
        col = _wide_track(r0, graze, fc, 10.0, prf)
        tg = np.stack([np.array([-x, 0.0, x]), np.zeros(3), np.array([0.0, 1500.0, 0.0])], 1)
        case = dict(truth=sim.to_ecf(tg, lat0, lon0, h, hd), height=h)
        for tropo in (True, False):
            d = str(d0 / f'{name}_{int(tropo)}')
            os.makedirs(d)
            path = os.path.join(d, 'l0b.h5') if name == 'nisar' else d
            dict(nisar=sim.write_nisar, palsar=sim.write_palsar,
                 ers=lambda *a_, **k_: sim.write_ers(*a_, prf=prf, **k_),
                 radarsat1=lambda *a_, **k_: sim._write_radarsat1(*a_, prf=prf, **k_))[name](
                path, col, tg, np.ones(3), lat0, lon0, h, heading=hd, troposphere=tropo)
            case['path' if tropo else 'path0'] = path
        out[name] = case
    return out


def _read_tropo(case, name, twin=False, **kw):
    opts = dict(meta=True, height=case['height'], troposphere=False if twin else 'model', **kw)
    if name in ('ers', 'radarsat1'):
        opts['doppler'] = 0.0
    if name == 'nisar':
        opts['doppler'] = None                       # the look-alike has no beam
    if name == 'radarsat1':
        return _read_internal_radarsat1(case['path0' if twin else 'path'], **opts)
    return io.read_collection(case['path0' if twin else 'path'], **opts)


def _range_peaks(col, meta, pts, backend, troposphere):
    """The image's peak near each point pts [m, 3] (local) along the line of sight from the middle pulse: on a grid
    0.25 m apart along the track (2 m either side) by 5 cm along the line of sight (1.5 m either side), the range
    profiles upsampled 128 times (backproject reads them linearly: 16 times leaves centimeters on these 10 m
    resolution look-alikes), all the points in one call and 16 pulses at a time (the profiles of 256, at 128 times
    the wide swath's samples, held 9 GB on ERS's look-alike), the row of each peak read by a parabola: its distance
    from the point (m, positive away from the radar) [m]."""
    k = len(meta['tx']) // 2
    a, s = np.arange(-2.0, 2.001, 0.25), np.arange(-1.5, 1.5001, 0.05)
    grids = []
    for X in pts:
        u = (X - meta['tx'][k]) / np.linalg.norm(X - meta['tx'][k])
        v = meta['tx'][k + 1] - meta['tx'][k - 1]
        v -= (v @ u) * u
        v /= np.linalg.norm(v)
        grids.append(X + a[:, None, None] * v + s[None, :, None] * u)
    imgs = np.abs(backproject(col['S'], meta['tx'], col['fmin'], col['df'], np.stack(grids), rcv=meta['rcv'], ref=meta['ref'],
                              backend=backend, upsample=128, chunk=16, receive=meta['receive'], troposphere=troposphere))
    out = []
    for img in imgs:
        i, j = np.unravel_index(np.argmax(img), img.shape)
        assert 0 < j < len(s) - 1
        r = img[i]
        out.append(s[j] + 0.05 * 0.5 * (r[j - 1] - r[j + 1]) / (r[j - 1] - 2 * r[j] + r[j + 1]))
    return np.array(out)


@pytest.mark.parametrize('backend', ['cpu', 'jax', pytest.param('cuda', marks=pytest.mark.cuda)])
@pytest.mark.parametrize('name', ['nisar', 'palsar', 'ers', 'radarsat1'])
def test_troposphere_at_each_pixel(tropo_swath, name, backend, request):
    """The raw readers remove the standard atmosphere's delay of each pulse's reference point (mid swath, at the
    scene's height) from every range bin; a scatterer elsewhere keeps the difference from its own delay: here 0.42
    to 0.46 m of slant range for the one 1,500 m up, and centimeters at the swath's edges (more with the reference
    range 60 km away). backproject(troposphere=meta['troposphere']) forms each point with its own delay: every
    scatterer within 1.5 cm of where the twin look-alike without a troposphere puts it, whatever the reference."""
    if backend == 'jax':
        request.getfixturevalue('jax_cpu')
    case = tropo_swath[name]
    col0, meta0 = _read_tropo(case, name, twin=True)
    base = _range_peaks(col0, meta0, (case['truth'] - meta0['origin']) @ meta0['R'].T, backend, None)
    for shift in (0.0, 60e3):
        kw = {}
        if shift:
            kw['reference_range'] = float(np.mean(np.linalg.norm(meta0['srp_pulses'] - meta0['tx'], axis=1))) + shift
        col, meta = _read_tropo(case, name, **kw)
        pts = np.array([(p - meta['origin']) @ meta['R'].T for p in case['truth']])
        pred = io._troposphere_offset(meta['troposphere'], meta['tx'], pts, meta['rcv'])[0]
        old = _range_peaks(col, meta, pts, backend, None) - base
        new = _range_peaks(col, meta, pts, backend, meta['troposphere']) - base
        print(f'  {name} {backend} reference +{shift / 1e3:.0f} km: per pulse {np.round(old, 3)} m (predicted {np.round(pred, 3)}), '
              f'per pixel {np.round(new, 3)} m')
        assert np.abs(old - pred).max() < 0.015 and pred[1] < -0.3
        assert np.abs(new).max() < 0.015


@pytest.mark.parametrize('name', ['nisar', 'palsar'])
def test_factorized_troposphere_per_patch(tropo_swath, name):
    """form_cphd's patches take the troposphere delay of their own centers (patches.form_mosaic(troposphere=)): each
    scatterer, the high one too, lies within 2 cm in slant range of where the twin look-alike without a troposphere
    puts it."""
    from fastsar import stack
    case = tropo_swath[name]
    lat, lon, hh = io.ecf_to_geodetic(case['truth'])
    opts = dict(doppler=None) if name == 'nisar' else None
    errs = {}
    for twin in (False, True):
        e = []
        for k in range(3):
            g = stack.ground_grid((float(lat[k]), float(lon[k]), float(hh[k])), (60.0, 60.0), (1.0, 0.25), azimuth=100.0)
            out = fastsar.form_cphd(case['path0' if twin else 'path'], backend='cpu', grid=g, reader_options=opts,
                                    troposphere=False if twin else 'model')
            img = np.abs(out['image'])
            i, j = np.unravel_index(np.argmax(img), img.shape)
            fi = 0.5 * (img[i - 1, j] - img[i + 1, j]) / (img[i - 1, j] - 2 * img[i, j] + img[i + 1, j])
            fj = 0.5 * (img[i, j - 1] - img[i, j + 1]) / (img[i, j - 1] - 2 * img[i, j] + img[i, j + 1])
            m = out['meta']
            X = (case['truth'][k] - m['origin']) @ m['R'].T
            pk = out['origin'] + (i + fi) * out['spx'] * out['e1'] + (j + fj) * out['spy'] * out['e2']
            kk = len(m['tx']) // 2
            u = (X - m['tx'][kk]) / np.linalg.norm(X - m['tx'][kk])
            e.append(float((pk - X) @ u))
        errs[twin] = np.array(e)
    d = errs[False] - errs[True]
    print(f'  {name}: slant-range offsets {np.round(errs[False], 3)} m, the twin without a troposphere {np.round(errs[True], 3)} m')
    assert np.abs(d).max() < 0.02


@pytest.mark.parametrize('backend', ['jax', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_troposphere_blocks_on_device(backend, request):
    """backproject's per-block troposphere on 'cuda' (all of it on the GPU, float64 for the block centers) and 'jax'
    (the points' term on the device) gives the host's values to rounding: the centers within a micrometer, each
    point's offset within two float32 steps of its value (a fused multiply-add may round once less), on 65,536
    points of hilly ground (0 to 300 m)."""
    from fastsar.bp import _order
    P = 512
    origin = np.ravel(io.geodetic_to_ecf(34.8, -118.1, 700.0))
    east, north, up = sim.enu_axes(34.8, -118.1)
    R = np.stack([north, -east, up])
    tx = np.stack([np.linspace(-3000, 3000, P), np.full(P, -600e3), np.full(P, 500e3)], 1)
    trop = dict(delay=io.troposphere_delay(tx @ R + origin, tx @ R + origin, np.repeat(origin[None], P, 0)), origin=origin, R=R)
    g = (np.arange(256) - 128) * 2.0
    rng = np.random.default_rng(4)
    pts = np.stack(list(np.meshgrid(g, g, indexing='ij')) + [rng.uniform(0.0, 300.0, (256, 256))], -1)
    _, _, cen, d = _order(pts)
    ch, dh = io._troposphere_blocks(trop, tx, cen, d.copy())
    if backend == 'jax':
        request.getfixturevalue('jax_cpu')
        import jax.numpy as jnp
        cdv, ddv = io._troposphere_blocks(trop, tx, cen, jnp.asarray(d))
    else:
        import cupy as cp
        cdv, ddv = io._troposphere_blocks(trop, tx, cp.asarray(cen), cp.asarray(d))
        cdv = cp.asnumpy(cdv)
    ddv = np.asarray(ddv.get() if hasattr(ddv, 'get') else ddv)
    moved = np.abs(dh - d).max()
    print(f'  {backend}: centers {np.abs(np.asarray(cdv) - ch).max():.1e} m, points {np.abs(ddv - dh).max():.1e} m apart '
          f'(the term per point moves them up to {moved * 1e3:.1f} mm)')
    assert np.abs(np.asarray(cdv) - ch).max() < 1e-6 and moved > 1e-3
    assert np.all(np.abs(ddv - dh) <= 2 * np.spacing(np.abs(dh)))


def test_troposphere_offset_reference():
    """At a pulse's own reference point the offset is nil; higher ground has less atmosphere above it (negative),
    and a lower line of sight more (positive)."""
    srp = io.geodetic_to_ecf(np.full(5, 34.8), np.full(5, -118.1), np.full(5, 700.0))
    up = srp[2] / np.linalg.norm(srp[2])
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east)
    tx = srp + 800e3 * (0.6 * up - 0.8 * east)
    trop = dict(delay=io.troposphere_delay(tx, tx, srp), origin=np.zeros(3), R=np.eye(3))
    off = io._troposphere_offset(trop, tx, np.stack([srp[2], srp[2] + 1500.0 * up, srp[2] + 30e3 * east]))[0]
    assert abs(off[0]) < 1e-6 and off[1] < -0.3 and off[2] > 0.01


@pytest.mark.parametrize('name', ['nisar', 'palsar', 'sentinel1', 'ers'])
def test_start_is_iso_utc(name, request, tmp_path):
    """meta['start'] is the UTC of the first pulse in ISO 8601, as read_cphd's is the collection's, whatever epoch tx_time
    counts from; start_tx_time is tx_time there. An image's SICD states that start and counts its times from it, and a
    pair's days follow from the two starts."""
    import datetime
    import re
    from fastsar import stack
    case = request.getfixturevalue(name)
    path = case.get('path') or case['dir']
    kw = dict(pulses=(20, 200)) if name in ('sentinel1', 'ers') else {}
    _, meta = io.read_collection(path, meta=True, height=h0, **kw)
    assert re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}', meta['start']), meta['start']
    t0 = float(meta['tx_time'][0])
    assert abs(meta['start_tx_time'] - t0) < 1e-6
    start = datetime.datetime.fromisoformat(meta['start'])
    if name == 'sentinel1':                      # GPS seconds, 18 s ahead of UTC in these years
        assert abs(io.gps_seconds(meta['start']) - t0) < 2e-6
    else:                                        # seconds of the state vectors' day
        assert abs((start - start.replace(hour=0, minute=0, second=0, microsecond=0)).total_seconds() - t0 % 86400.0) < 2e-6
    if name == 'ers':
        return                                   # (850 km away: its images are test_form_ers's)
    out = fastsar.form_cphd(path, backend='cpu', spacing=1.0, height=h0, extent=(40.0, 40.0))
    sm = products.sicd_meta(out)[0]
    t = np.asarray(out['meta']['tx_time'])
    late = np.datetime64(out['meta']['start']) - np.datetime64(sm.Timeline.CollectStart.rstrip('Z'))
    assert 0 <= late / np.timedelta64(1, 'us') <= (1 if name == 'sentinel1' else 0)        # (its times: GPS seconds, to 0.2 us)
    assert sm.Timeline.CollectDuration == pytest.approx(t[-1] - t[0], abs=1e-5)
    assert 0 <= sm.ImageFormation.TStartProc < sm.ImageFormation.TEndProc <= sm.Timeline.CollectDuration + 1e-9
    g = stack.geometry(out)
    later = dict(g, start=str(np.datetime64(g['start']) + np.timedelta64(12 * 86400, 's')))
    assert stack.baseline(g, later, tuple(float(v[0]) for v in case['truth'][:2]))['days'] == pytest.approx(12.0)
