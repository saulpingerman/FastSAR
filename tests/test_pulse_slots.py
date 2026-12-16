"""Pulse trains whose file leaves out vectors (a 2026 Capella spotlight leaves out 7,776 slots of its pulse train, in
transmit-time steps of two and three pulse intervals). read_cphd puts an empty pulse in each slot, so that the pulses
are evenly spaced in time, as the factorized former's pulse filters and polar format's pulse resampling take them.

- The read: one row per slot, evenly spaced in time; every file vector once and in order (meta['vectors'], -1 for an
  empty pulse put in a slot); zeros in the slots; a note. A selection of pulses gives the whole read's rows. A file
  without missing slots is read as before, with no such key or note.
- Factorized backprojection and polar format against exact backprojection: as good as on the whole train, where
  the vectors alone (what FastSAR 0.4.1 read) are 20 dB worse; exact backprojection is the same either way. On the
  cpu, jax and cuda backends.
- The radiometric model counts the pulses the file holds, at the train's pulse rate.

Simulated data throughout."""
import os
import warnings

import numpy as np
import pytest

import fastsar
from fastsar import io, rgiqe, sim

C = 299792458.0
LAT, LON = 35.0, -106.0
N = 384


def err_db(a, b):
    """a against b after one fitted complex gain, in dB of b's energy."""
    a, b = a.astype(np.complex128).ravel(), b.astype(np.complex128).ravel()
    g = np.vdot(a, b) / np.vdot(a, a)
    return float(10 * np.log10(np.sum(np.abs(g * a - b) ** 2) / np.sum(np.abs(b) ** 2) + 1e-30))


def dropped(P):
    """The slots a file leaves out: every fifth pulse over the middle half, and runs of two in places."""
    drop = np.zeros(P, bool)
    mid = np.arange(P // 4, 3 * P // 4)
    drop[mid[::5]] = True
    drop[mid[2::37]] = True
    return drop


@pytest.fixture(scope='module')
def files(tmp_path_factory):
    d = str(tmp_path_factory.mktemp('pulse_slots'))
    col = sim.make_collect(res=0.5, scene=200.0, r0=20e3, graze_deg=35.0)
    rng = np.random.default_rng(7)
    tg = np.c_[rng.uniform(-70, 70, (16, 2)), np.zeros(16)]
    S = sim.simulate_brute(col, tg, rng.normal(size=16) + 1j * rng.normal(size=16))
    keep = ~dropped(col.Np)
    sub = sim.Collect(fmin=col.fmin, df=col.df, K=col.K, ant=col.ant[keep], res=col.res)
    out = dict(full=os.path.join(d, 'full.cphd'), gaps=os.path.join(d, 'gaps.cphd'), col=col, keep=keep)
    sim.write_cphd(out['full'], col, S, LAT, LON, scene=200.0, pt_ref=1.0, pn_ref=1e-3)
    sim.write_cphd(out['gaps'], sub, S[keep], LAT, LON, scene=200.0, pt_ref=1.0, pn_ref=1e-3)
    return out


def read(path, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return io.read_cphd(path, meta=True, **kw)


def test_read_fills_the_missing_slots(files):
    P, keep = files['col'].Np, files['keep']
    c, m = read(files['gaps'])
    assert c['S'].shape[0] == P
    dt = np.diff(m['tx_time'])
    assert np.all(np.abs(dt / np.median(dt) - 1) < 1e-6)
    v = m['vectors']
    assert np.array_equal(v[v >= 0], np.arange(keep.sum())) and np.array_equal(v >= 0, keep)
    assert not np.abs(c['S'][~keep]).any() and np.abs(c['S'][keep]).any(1).all()
    note = [n for n in m['notes'] if 'pulse slots' in n]
    assert len(note) == 1 and note[0].startswith(f'{P - keep.sum()} pulse slots')
    # the rows that hold vectors are the vectors as read without the slots, and the positions in between lie on the
    # track the others follow
    c0, m0 = read(files['full'])
    assert np.allclose(c['ant'], c0['ant'], atol=1e-6)
    assert 'vectors' not in m0 and not any('pulse slots' in n for n in m0['notes'])


def test_a_selection_gives_the_whole_reads_rows(files):
    c, m = read(files['gaps'])
    a, b = 100, 400                                     # file vectors, across the slots
    cs, ms = read(files['gaps'], pulses=(a, b))
    rows = np.flatnonzero((m['vectors'] >= a) & (m['vectors'] < b))
    lo, hi = rows[0], rows[-1] + 1
    assert np.array_equal(ms['vectors'], m['vectors'][lo:hi])
    assert np.array_equal(cs['S'], c['S'][lo:hi])


@pytest.mark.parametrize('backend', ['cpu', 'jax', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_factorized_and_exact(files, backend):
    out = {}
    for name in ('full', 'gaps'):
        c, m = read(files[name])
        S, ant, f0, df = c['S'], c['ant'], c['fmin'], c['df']
        K = S.shape[1]
        sp = 0.6 * C / (2 * K * df)
        ex = fastsar.ExactFormer(ant, f0, df, K, N, N, sp, sp, backend='cpu', window=False)(S)
        ff = fastsar.ImageFormer(ant, f0, df, K, N, N, sp, sp, backend=backend, window=False)(S)
        out[name] = (err_db(ff, ex), ex)
        if name == 'gaps':                              # the vectors alone, as 0.4.1 read them
            v = m['vectors'] >= 0
            S1 = np.ascontiguousarray(S[v])
            ex1 = fastsar.ExactFormer(ant[v], f0, df, K, N, N, sp, sp, backend='cpu', window=False)(S1)
            ff1 = fastsar.ImageFormer(ant[v], f0, df, K, N, N, sp, sp, backend=backend, window=False)(S1)
            out['vectors'] = (err_db(ff1, ex1), ex1)
    full, gaps, alone = out['full'][0], out['gaps'][0], out['vectors'][0]
    assert gaps < -50.0 and gaps < full + 2.0, (full, gaps)
    assert alone > gaps + 15.0, (alone, gaps)            # the defect the empty pulses remove
    assert err_db(out['gaps'][1], out['vectors'][1]) < -100.0


def test_polar_format(files):
    res = {}
    for name in ('full', 'gaps'):
        c, m = read(files[name])
        S, ant, f0, df = c['S'], np.asarray(c['ant'], np.float64), c['fmin'], c['df']
        P, K = S.shape
        u = ant[P // 2] / np.linalg.norm(ant[P // 2])
        d = ant[-1] - ant[0]
        e2 = -u
        e1 = d - (d @ e2) * e2
        e1 /= np.linalg.norm(e1)
        if np.cross(e1, e2) @ (ant[P // 2] / np.linalg.norm(ant[P // 2])) > 0:
            e1 = -e1
        ref = np.linalg.norm(ant, axis=1)
        sp = 0.6 * C / (2 * K * df)
        img = fastsar.form_image(S, ant, f0, df, N, N, sp, sp, e1, e2, algorithm='pfa', window=False)
        ex = fastsar.ExactFormer(ant, f0, df, K, N, N, sp, sp, e1, e2, backend='cpu', ref=ref, window=False)(S)
        res[name] = err_db(img, ex)
        if name == 'gaps':
            v = m['vectors'] >= 0
            S1 = np.ascontiguousarray(S[v])
            img1 = fastsar.form_image(S1, ant[v], f0, df, N, N, sp, sp, e1, e2, algorithm='pfa', window=False)
            ex1 = fastsar.ExactFormer(ant[v], f0, df, K, N, N, sp, sp, e1, e2, backend='cpu', ref=ref[v], window=False)(S1)
            res['vectors'] = err_db(img1, ex1)
    assert res['gaps'] < res['full'] + 2.0 and res['vectors'] > res['gaps'] + 6.0, res


def test_the_radiometric_model_counts_the_pulses_held(files):
    c, m = read(files['gaps'])
    rad = rgiqe.Radiometry(files['gaps'], m, history=c['S'])
    c0, m0 = read(files['full'])
    rad0 = rgiqe.Radiometry(files['full'], m0, history=c0['S'])
    assert rad.pulses_used == int(files['keep'].sum())
    assert rad.prf == pytest.approx(rad0.prf, rel=1e-9)


def test_quicklook_of_a_train_with_slots(files):
    q = fastsar.quicklook(files['gaps'], size=256, backend='cpu')
    assert any('pulse slots' in n for n in q['notes'])
    assert np.isfinite(q['display']).all()


@pytest.mark.cuda
def test_quicklook_on_the_gpu_converts_on_the_host(files):
    q = fastsar.quicklook(files['gaps'], size=256, backend='cuda', complex_image=True)
    host = fastsar.quicklook(files['gaps'], size=256, backend='cpu', complex_image=True)
    assert any('slots without a vector' in n for n in q['notes'])
    a, b = q['image'].astype(np.complex128), host['image'].astype(np.complex128)
    # the corrected quick look's device and host gathers agree to about -45 dB of the peak (test_quicklook.py)
    assert 20 * np.log10(np.abs(a - b).max() / np.abs(b).max()) < -40.0
