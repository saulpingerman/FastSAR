"""Time-of-arrival (TOA) CPHD. The transform between the two signal domains as the standard's phase model fixes it
(fastsar.toa; NGA.STND.0068-1, CPHD 1.0.1, sections 1.3, 4.2 and 4.5), checked on responses written down from
those statements alone; the reader on every signal format and both phase signs against a float64 transform of the
samples as stored; and one simulated collection written twice by sim.write_cphd, as an FX file and as a TOA file,
whose histories and images (form_cphd, process_cphd, quicklook, on the cpu, jax and cuda backends) must agree to
float32 rounding. sarkit's consistency checker and sarpy's reader, where installed, validate the TOA file's
metadata; the refusals are those of files the reader cannot take."""
import sys

import numpy as np
import pytest

import fastsar
from fastsar import _cphdxml, io, quick, rgiqe, sim, stack, toa

LAT, LON = 35.0, -106.0
TARGETS = np.array([[0.0, 0.0, 0.0], [40.0, 30.0, 0.0], [-40.0, 30.0, 0.0], [40.0, -30.0, 0.0], [-25.0, -35.0, 0.0]])
# Two float32 histories or images of one collection that went through different float32 operations (a transform
# of 600 samples and back) differ by rounding: a few parts in 1e7 of the largest value, -125 to -140 dB here.
ROUNDING_DB = -110.0


def peak_db(a, b):
    """The largest difference of two arrays against the largest value of the first, dB."""
    a, b = np.asarray(a).astype(np.complex128), np.asarray(b).astype(np.complex128)
    return 20 * np.log10(np.abs(a - b).max() / np.abs(a).max() + 1e-300)


@pytest.fixture(scope='module')
def pair(tmp_path_factory):
    """A 0.4 m spotlight at 20 km: five points and a little noise, a troposphere delay that the files state and
    their samples hold, an odd number of frequency samples (the band's center on one of them, so that the TOA
    file's frequencies are the FX file's); written as an FX file and as a TOA file."""
    rng = np.random.default_rng(7)
    col = sim.make_collect(res=0.4, scene=160.0, r0=20e3, graze_deg=35.0)
    col = sim.Collect(fmin=col.fmin, df=col.df, K=col.K - 1, ant=col.ant, res=col.res)
    assert col.K % 2 == 1
    S = sim.simulate_brute(col, TARGETS, np.array([1.0, 0.8, 1.2j, -0.9, 0.7 + 0.7j]))
    S += 0.02 * (rng.standard_normal(S.shape) + 1j * rng.standard_normal(S.shape))
    tropo = np.linspace(8e-9, 9e-9, col.Np)
    S = S * np.exp(-2j * np.pi * col.freqs[None, :] * tropo[:, None])
    d = tmp_path_factory.mktemp('toa')
    kw = dict(scene=120.0, tropo=tropo)
    fx, tp = str(d / 'fx.cphd'), str(d / 'toa.cphd')
    sim.write_cphd(fx, col, S, LAT, LON, **kw)
    sim.write_cphd(tp, col, S, LAT, LON, domain='TOA', **kw)
    return dict(fx=fx, toa=tp, col=col, S=S, dir=d, kw=kw)


def rewrite(src, dst, xml=None, pvp=None, signal=None):
    """The file src written again as dst with its XML passed through xml(bytes), its per-vector parameters through
    pvp(array) and its samples (as stored) through signal(array)."""
    r = _cphdxml.open_cphd(src)
    x = r.cphd_details.get_cphd_bytes()
    v = r.read_pvp_array(0)
    m = r.signal_map(0)
    s = m[..., 0].astype(np.float64) + 1j * m[..., 1]
    _cphdxml.write_cphd(dst, x if xml is None else xml(x), [v if pvp is None else pvp(v)], [s if signal is None else signal(s)])
    return dst


# ------------------------------------------------------------------------------------------------ the transform

@pytest.mark.parametrize('sgn', [-1, 1])
@pytest.mark.parametrize('N, zero', [(512, 200), (513, 256), (600, 130)])
def test_point_response_of_the_standards_phase_model(sgn, N, zero):
    """Section 4.5 and table 11-2: a scatterer whose echo arrives T after the scene reference point's is, in a TOA
    vector, a compressed response whose mainlobe peaks at dTOA = T with the phase SGN fx_C T (cycles), and in an FX
    vector the phase SGN fx T across the band. The response of a flat band, a sinc of width 1 / FX_BW, is written
    down in the TOA domain with the sample at dTOA = 0 anywhere in the vector; to_fx must return the FX statement in
    form_image's sign (exp(-2 pi j f T), whatever the file's SGN), at the amplitude a / K of a peak of amplitude a."""
    fx1, fx2 = 9.3e9, 9.9e9
    scss = 1.0 / (1.25 * (fx2 - fx1))
    sc0 = -zero * scss
    tau = sc0 + scss * np.arange(N)
    assert tau[zero] == 0.0                                         # a sample at dTOA = 0 (section 4.2)
    for T in (0.0, 37.3 * scss, -11.8 * scss):
        x = 3.0 * np.sinc((fx2 - fx1) * (tau - T)) * np.exp(2j * np.pi * sgn * 0.5 * (fx1 + fx2) * T)
        S, f0, df = toa.to_fx(x[None, :], sc0, scss, fx1, fx2, sgn=sgn)
        f = f0[0] + df[0] * np.arange(S.shape[1])
        assert fx1 <= f[0] < fx1 + df[0] and fx2 - df[0] < f[-1] <= fx2 and np.isclose(df[0], 1.0 / (N * scss), rtol=1e-12)
        inner = slice(8, -8)                                        # (the sinc is cut at the vector's ends)
        resid = np.angle(S[0] * np.exp(2j * np.pi * f * T))[inner]
        assert np.abs(resid).max() < 0.03, (sgn, N, T / scss, np.abs(resid).max())
        K_band = (fx2 - fx1) * N * scss                             # the band, in transform bins
        assert np.allclose(np.abs(S[0][inner]), 3.0 / K_band, rtol=0.03)
    # and one frequency sample of the zero bin is at fx_C itself
    assert np.any(np.abs(f - 0.5 * (fx1 + fx2)) < 1e-6 * df[0])


def test_mainlobe_phase_of_a_written_vector():
    """The other direction (sections 1.3 and 4.5): frequency samples exp(-2 pi j f T) of the band, as form_image
    takes them, written as a TOA vector peak at dTOA = T with the mainlobe phase SGN fx_C T; the vector has its
    sample at dTOA = 0, and its spacing samples the band 1.25 times (TOA_OSR)."""
    K, fmin, df = 301, 9.45e9, 2.0e6
    f = fmin + df * np.arange(K)
    fxc = 0.5 * (f[0] + f[-1])
    for sgn in (-1, 1):
        x, sc0, scss = toa.from_fx(np.exp(-2j * np.pi * f * 0.0)[None, :], fmin, df, sgn=sgn)
        N = x.shape[1]
        tau = sc0 + scss * np.arange(N)
        assert tau[N // 2] == 0.0 and np.argmax(np.abs(x[0])) == N // 2 and abs(x[0, N // 2] - K) < 1e-9 * K
        assert 1.25 <= 1.0 / (scss * (f[-1] - f[0])) < 1.27 and np.isclose(N * scss, 1.0 / df, rtol=1e-12)
        for j in (40, -63):                                         # a scatterer on a sample: the peak value itself
            T = j * scss
            x = toa.from_fx(np.exp(-2j * np.pi * f * T)[None, :], fmin, df, sgn=sgn)[0][0]
            p = N // 2 + j
            assert np.argmax(np.abs(x)) == p and abs(abs(x[p]) - K) < 1e-6 * K
            assert abs(np.angle(x[p] * np.exp(-2j * np.pi * sgn * fxc * T))) < 1e-6


@pytest.mark.parametrize('K, n', [(201, None), (201, 256), (333, 417), (64, None), (64, 81)])
def test_round_trip(K, n):
    """to_fx(from_fx(S)) is S for an odd K (the band's center on a sample); for an even K the band's center lies
    between two samples and the K - 1 frequencies returned, half a sample from them, are the vector's own spectrum
    there (the transform's sum evaluated directly)."""
    rng = np.random.default_rng(K)
    S = rng.standard_normal((4, K)) + 1j * rng.standard_normal((4, K))
    fmin, df = 9.5e9, 1.1e6
    x, sc0, scss = toa.from_fx(S, fmin, df, n=n)
    N = x.shape[1]
    S2, f0, df2 = toa.to_fx(x, sc0, scss, fmin, fmin + (K - 1) * df)
    assert np.allclose(df2, df, rtol=1e-12) and S2.dtype == np.complex128
    if K % 2:
        assert S2.shape == S.shape and np.allclose(f0, fmin, rtol=1e-14) and np.abs(S2 - S).max() < 1e-11
    else:
        assert S2.shape == (4, K - 1) and np.allclose((f0 - fmin) / df, 0.5, atol=1e-6)
        tau, fk = sc0 + scss * np.arange(N), f0[0] + df2[0] * np.arange(K - 1)
        fxc = fmin + 0.5 * (K - 1) * df
        direct = (x[:, None, :] * np.exp(-2j * np.pi * (fk[None, :, None] - fxc) * tau[None, None, :])).sum(-1) / N
        assert np.abs(S2 - direct).max() < 1e-11
    # a vector without a sample at zero delay (the standard requires one): the delays are taken as SC0 gives them
    late = sc0 + 0.37 * scss
    S3, f03, _ = toa.to_fx(x, late, scss, fmin, fmin + (K - 1) * df)
    tau, fk = late + scss * np.arange(N), f03[0] + df2[0] * np.arange(S3.shape[1])
    direct = (x[:, None, :] * np.exp(-2j * np.pi * (fk[None, :, None] - (fmin + 0.5 * (K - 1) * df)) * tau[None, None, :])).sum(-1) / N
    assert np.abs(S3 - direct).max() < 1e-11
    part, f0p, _ = toa.to_fx(x, sc0, scss, fmin, fmin + (K - 1) * df, samples=(5, 40), block=1)
    # the same values to rounding: bit for bit on x86-64, not on 64-bit ARM, where the FFT of one vector and of a
    # batch round differently
    assert np.abs(part - S2[:, 5:40]).max() <= 1e-12 * np.abs(S2).max() and np.allclose(f0p, f0 + 5 * df2)
    single = toa.to_fx(x.astype(np.complex64), sc0, scss, fmin, fmin + (K - 1) * df)[0]
    assert single.dtype == np.complex64 and np.abs(single - S2).max() < 2e-6 * np.abs(S2).max()


def test_grid_rules():
    """The frequency grid of a vector: 1 / (N SCSS) apart about (FX1 + FX2) / 2, the band's bins alone; per-vector
    parameters give per-vector grids over one run of bins; what the standard forbids is refused."""
    scss, fx1, fx2 = 1.0 / (1.25 * 600e6), 9.3e9, 9.9e9
    g = toa.grid(-100 * scss, scss, fx1, fx2, 512)
    assert g['fixed'] and g['K'] == 2 * int(np.floor(0.5 * 600e6 * 512 * scss + 1e-6)) + 1 == 409
    assert np.isclose(g['df'][0], 750e6 / 512) and np.isclose(g['f0'][0] + (g['K'] // 2) * g['df'][0], 9.6e9, rtol=1e-14)
    # a narrower band on one vector, another center on a third
    g = toa.grid(-100 * scss, scss, [fx1, fx1 + 60e6, fx1 + 30e6], [fx2, fx2 - 60e6, fx2 + 30e6], 512)
    assert not g['fixed'] and g['K'] == 409 and list(g['lo']) == [0, 41, 0] and list(g['hi']) == [409, 368, 409]
    assert np.isclose(g['f0'][2] - g['f0'][0], 30e6) and g['f0'][1] == g['f0'][0]
    g = toa.grid([-100 * scss, np.nan], scss, fx1, fx2, 512)
    assert list(g['valid']) == [True, False] and g['f0'][1] == g['f0'][0] and g['lo'][1] == g['hi'][1]
    with pytest.raises(ValueError, match='TOA_OSR'):
        toa.grid(-100 * scss, 1.0 / (0.9 * 600e6), fx1, fx2, 512)
    with pytest.raises(ValueError, match='must be positive'):
        toa.grid(-100 * scss, -scss, fx1, fx2, 512)
    with pytest.raises(ValueError, match='FX1 < FX2'):
        toa.grid(-100 * scss, scss, fx2, fx1, 512)
    with pytest.raises(ValueError, match='no vector'):
        toa.grid(np.nan, scss, fx1, fx2, 512)
    with pytest.raises(ValueError, match='complex array'):
        toa.to_fx(np.zeros((2, 64)), -32 * scss, scss, fx1, fx2)


def test_transform_on_jax_arrays(request):
    """to_fx on a JAX array: the array stays on JAX's device and holds NumPy's values."""
    request.getfixturevalue('jax_cpu')
    import jax.numpy as jnp
    rng = np.random.default_rng(3)
    S = (rng.standard_normal((40, 301)) + 1j * rng.standard_normal((40, 301))).astype(np.complex64)
    x, sc0, scss = toa.from_fx(S, 9.5e9, 1e6)
    x = x.astype(np.complex64)
    ref = toa.to_fx(x, sc0, scss, 9.5e9, 9.5e9 + 300e6)[0]
    for block in (64 << 20, 1 << 16):
        out, f0, df = toa.to_fx(jnp.asarray(x), sc0, scss, 9.5e9, 9.5e9 + 300e6, block=block)
        assert type(out).__module__.startswith('jax') and out.shape == ref.shape and str(out.dtype) == 'complex64'
        assert peak_db(ref, np.asarray(out)) < ROUNDING_DB and peak_db(S, np.asarray(out)) < ROUNDING_DB


@pytest.mark.cuda
def test_transform_on_cupy_arrays():
    import cupy as cp
    rng = np.random.default_rng(3)
    S = (rng.standard_normal((40, 301)) + 1j * rng.standard_normal((40, 301))).astype(np.complex64)
    x, sc0, scss = toa.from_fx(S, 9.5e9, 1e6)
    for sgn in (-1, 1):
        xs = (np.conj(x) if sgn > 0 else x).astype(np.complex64)
        out, f0, df = toa.to_fx(cp.asarray(xs), sc0, scss, 9.5e9, 9.5e9 + 300e6, sgn=sgn, block=1 << 16)
        assert isinstance(out, cp.ndarray) and out.dtype == np.complex64 and peak_db(S, out.get()) < ROUNDING_DB


# ----------------------------------------------------------------------------------------------------- the files

def test_toa_file_is_consistent(pair, need):
    """The TOA file by sarkit's consistency checks (the schema, the per-vector parameters against the XML, and the
    check it makes of a TOA file alone, the oversampling 1 / (SCSS (FX2 - FX1))): no errors."""
    if sys.version_info < (3, 11):
        pytest.skip('sarkit needs Python 3.11 or later')
    skv = need('sarkit.verification')
    for path in (pair['toa'], pair['fx']):
        with open(path, 'rb') as fh:
            con = skv.CphdConsistency.from_file(fh)
        con.check()
        fail = con.failures(omit_passed_sub=True)
        err = sorted(k for k, v in fail.items() if any(d['severity'] == 'Error' for d in v['details']))
        assert not err, {k: fail[k] for k in err}
        ran = [k for k in con.passes() if k.startswith('check_channel_toa_osr')]
        assert bool(ran) == (path == pair['toa']), (path, sorted(con.passes()))


@pytest.mark.needs('sarpy')
def test_toa_file_read_by_sarpy(pair):
    """sarpy's reader on the TOA file: the domain, the sample coordinates in seconds with a sample at dTOA = 0, the
    band, and the samples the native reader gives."""
    from sarpy.io.phase_history.converter import open_phase_history
    r, rn = open_phase_history(pair['toa']), _cphdxml.open_cphd(pair['toa'])
    m, col = r.cphd_meta, pair['col']
    assert m.Global.DomainType == 'TOA' and int(m.Global.SGN) == -1 and m.Data.SignalArrayFormat == 'CF8'
    sc0, scss = r.read_pvp_variable('SC0', 0), r.read_pvp_variable('SCSS', 0)
    N = int(m.Data.Channels[0].NumSamples)
    zero = -sc0 / scss
    assert np.all(scss > 0) and np.allclose(zero, np.rint(zero), atol=1e-9) and np.all((zero >= 0) & (zero < N))
    assert np.allclose(N * scss, 1.0 / col.df, rtol=1e-12)
    assert np.all(1.0 / (scss * (r.read_pvp_variable('FX2', 0) - r.read_pvp_variable('FX1', 0))) >= 1.2)
    assert np.allclose(r.read_pvp_variable('FX1', 0), col.fmin) and np.allclose(r.read_pvp_variable('FX2', 0), col.freqs[-1])
    assert np.all(r.read_pvp_variable('TOA1', 0) > sc0) and np.all(r.read_pvp_variable('TOA2', 0) < sc0 + N * scss)
    assert np.array_equal(np.asarray(r.read_chip(index=0)), rn.read_chip(index=0))


def test_history_of_the_two_files(pair):
    """read_cphd on the TOA file: the FX file's samples, frequencies and geometry, a note that says what was done,
    and the domain in the metadata."""
    a, ma = io.read_cphd(pair['fx'], meta=True)
    b, mb = io.read_cphd(pair['toa'], meta=True)
    assert ma['domain'] == 'FX' and mb['domain'] == 'TOA'
    assert a['S'].shape == b['S'].shape == pair['S'].shape and b['S'].dtype == np.complex64 and b['S'].flags.c_contiguous
    assert np.isclose(a['fmin'], b['fmin'], rtol=1e-14) and np.isclose(a['df'], b['df'], rtol=1e-12)
    assert np.array_equal(a['ant'], b['ant']) and np.array_equal(ma['ref'], mb['ref'])
    e = peak_db(a['S'], b['S'])
    print(f'history of the TOA file against the FX file: {e:.1f} dB')
    assert e < ROUNDING_DB
    assert any('time-of-arrival file' in n and 'sections 4.2 and 4.5' in n for n in mb['notes'])
    assert any('removed the troposphere delay' in n for n in mb['notes'])
    assert not any('time-of-arrival' in n for n in ma['notes'])
    ga, gb = stack.geometry(pair['fx']), stack.geometry(pair['toa'])        # a stack's plan: the band from the PVPs
    assert np.allclose(ga['band'], gb['band'], rtol=1e-12) and np.array_equal(ga['ant'], gb['ant'])


@pytest.mark.parametrize('fmt', ['CF8', 'CI4', 'CI2'])
@pytest.mark.parametrize('sgn', [-1, 1])
def test_reader_on_each_signal_format(pair, fmt, sgn):
    """A TOA file in each signal format and phase sign: read_cphd's history is the float64 transform of the samples
    as the file stores them (integers times AmpSF), to float32 rounding. Against the FX file it differs by the
    format's quantization of a compressed signal, which needs the dynamic range (section 7.1.1): 8 bits a vector
    lose the noise under the points here, and only the 16-bit difference is bounded."""
    path = str(pair['dir'] / f'toa_{fmt}_{sgn}.cphd')
    sim.write_cphd(path, pair['col'], pair['S'], LAT, LON, domain='TOA', sample_format=fmt, sgn=sgn, **pair['kw'])
    r = _cphdxml.open_cphd(path)
    assert str(r.cphd_meta.Data.SignalArrayFormat) == fmt and int(r.cphd_meta.Global.SGN) == sgn
    v, m = r.read_pvp_array(0), r.signal_map(0)
    assert m.dtype == {'CF8': '>f4', 'CI4': '>i2', 'CI2': '>i1'}[fmt] and ('AmpSF' in v.dtype.names) == (fmt != 'CF8')
    x = m[..., 0].astype(np.float64) + 1j * m[..., 1]
    if fmt != 'CF8':
        assert np.abs(m).max() == (32767 if fmt == 'CI4' else 127)
        x *= v['AmpSF'][:, None]
    ref = toa.to_fx(x, v['SC0'], v['SCSS'], v['FX1'], v['FX2'], sgn=sgn)[0]
    got = io.read_cphd(path, troposphere=False)['S']
    e = peak_db(ref, got)
    fx = peak_db(io.read_cphd(pair['fx'], troposphere=False)['S'], got)
    print(f'{fmt}, SGN {sgn:+d}: {e:.1f} dB against the float64 transform of the stored samples, {fx:.1f} dB against the FX file')
    assert e < ROUNDING_DB and fx < {'CF8': ROUNDING_DB, 'CI4': -60.0, 'CI2': -6.0}[fmt]


def test_reader_without_the_compiled_pass(pair, monkeypatch):
    """The NumPy passes (no compiler, or FASTSAR_IO_KERNEL=0) and a reader without a memory map (its read_chip)
    give the compiled pass's history."""
    full = io.read_cphd(pair['toa'])
    assert io._lib() is not None
    monkeypatch.setenv('FASTSAR_IO_KERNEL', '0')
    monkeypatch.setattr(io, '_LIB', [])
    numpy_pass = io.read_cphd(pair['toa'])
    assert io._lib() is None and peak_db(full['S'], numpy_pass['S']) < ROUNDING_DB
    monkeypatch.setattr(io, '_cphd1_samples', lambda *a, **k: None)
    chips = io.read_cphd(pair['toa'], pulses=(3, 90))
    assert peak_db(full['S'][3:90], chips['S']) < ROUNDING_DB


def test_selection_equals_slicing_the_whole_read(pair):
    """pulses= and samples= on a TOA file count in its vectors and in the frequency samples of the whole read: the
    part is the whole read's rows and columns, to rounding."""
    P, K = pair['S'].shape
    full, mf = io.read_cphd(pair['toa'], meta=True)
    for pulses, samples in (((10, P - 7), (37, K - 21)), (None, (16, 80)), ((5, 60), None), ((0, P), (0, K)),
                            ((3, 5), (K - 2, K))):
        part, mp = io.read_cphd(pair['toa'], meta=True, pulses=pulses, samples=samples)
        (pa, pb), (k0, k1) = pulses or (0, P), samples or (0, K)
        # bit for bit on x86-64; on 64-bit ARM the FFT of one vector and of a batch round differently
        assert peak_db(full['S'][pa:pb, k0:k1], part['S']) < ROUNDING_DB, (pulses, samples)
        assert np.isclose(part['fmin'], full['fmin'] + k0 * full['df'], rtol=1e-14) and mp['pulses'] == (pa, pb)
        assert mp['samples'] == (k0, k1) and any('frequency samples' in n for n in mp['notes'])
    N = int(_cphdxml.open_cphd(pair['toa']).cphd_meta.Data.Channels[0].NumSamples)
    assert io.read_cphd(pair['toa'], meta=True, pulses=(0, 9))[1]['signal_bytes'] == 9 * N * 8      # whole vectors
    with pytest.raises(ValueError, match='samples='):
        io.read_cphd(pair['toa'], samples=(0, K + 1))


def test_selection_keeps_interior_empty_vectors(pair, tmp_path):
    """Vectors that hold nothing in mid-aperture are kept by the whole read; a selection that starts or ends among
    them keeps them too (only the aperture's own ends are trimmed), so that its rows are the whole read's."""
    def sig(s):
        s = s.copy()
        s[30:36] = 0
        return s
    path = rewrite(pair['toa'], str(tmp_path / 'gap.cphd'), signal=sig)
    full, mf = io.read_cphd(path, meta=True)
    P = full['S'].shape[0]
    assert mf['pulses'] == (0, P) and '6 interior pulses have no samples' in ' '.join(mf['notes'])
    for cut in ((0, 33), (33, 90), (20, 31), (35, P)):
        part, mp = io.read_cphd(path, meta=True, pulses=cut)
        assert mp['pulses'] == cut
        assert peak_db(full['S'][cut[0]:cut[1]], part['S']) < ROUNDING_DB, cut


def test_per_vector_delays_and_bands(pair, tmp_path):
    """TOAFixed and FXFixed false. A vector whose sample 0 lies at another delay (the same periodic vector, turned)
    reads as before. A vector whose band is cut on one side has another center frequency, hence another zero bin
    and another grid: its samples are zero outside its band and the whole read's inside it."""
    full = io.read_cphd(pair['toa'], troposphere=False)['S']
    P, K = full.shape
    turn = np.zeros(P, int)
    turn[1::3], turn[2::3] = 7, -30

    def pvp(v):
        v = v.copy()
        v['SC0'] += turn * v['SCSS']
        return v
    turned = rewrite(pair['toa'], str(tmp_path / 'turned.cphd'), pvp=pvp,
                     signal=lambda s: np.stack([np.roll(row, -j) for row, j in zip(s, turn)]))
    got, meta = io.read_cphd(turned, troposphere=False, meta=True)
    assert peak_db(full, got['S']) < ROUNDING_DB and not any('resampled' in n for n in meta['notes'])
    cutp, shift = np.arange(P) % 4 == 2, 20                         # FX1 raised by 2 shift df: the center by shift df
    df = float(io.read_cphd(pair['toa'])['df'])

    def pvp2(v):
        v = v.copy()
        v['FX1'][cutp] += 2 * shift * df
        return v

    def sig2(s):                                                    # the same echoes about the new center frequency
        s = s.copy()
        N = s.shape[1]
        s[cutp] *= np.exp(-2j * np.pi * shift * (np.arange(N) - N // 2) / N)[None, :]
        return s
    cut = rewrite(pair['toa'], str(tmp_path / 'cut.cphd'), pvp=pvp2, signal=sig2,
                  xml=lambda x: x.replace(b'<FXFixed>true', b'<FXFixed>false').replace(b'<FXFixedCPHD>true', b'<FXFixedCPHD>false'))
    g = io._toa_grid(_cphdxml.open_cphd(cut), 0, _cphdxml.open_cphd(cut).cphd_meta.Data.Channels[0].NumSamples)
    assert not g['fixed'] and g['K'] == K and np.allclose((g['f0'][cutp] - g['f0'][0]) / df, shift)
    got, meta = io.read_cphd(cut, troposphere=False, meta=True)
    assert any('resampled per-pulse frequency grids' in n for n in meta['notes'])
    assert np.abs(got['S'][cutp, :2 * shift]).max() < 1e-12 * np.abs(full).max()
    assert peak_db(full[~cutp], got['S'][~cutp]) < ROUNDING_DB
    assert peak_db(full[cutp, 2 * shift:], got['S'][cutp, 2 * shift:]) < ROUNDING_DB


def test_vectors_left_in_the_file_for_a_device(pair, tmp_path):
    """The reader's device mode (the CUDA quick look's): a TOA file's vectors stay in the file as it holds them, the
    object standing for the frequency samples: their shape, their parts and their phase ramps, with the transform
    left to the device. Its host conversion is the reader's own history, and a file whose vectors have bands of
    their own is converted on the host, with a note."""
    P, K = pair['S'].shape
    args = (None, 0, True, 1e-3, False, None, None, None)
    for fmt, sgn in (('CF8', -1), ('CI4', 1), ('CI2', -1)):
        path = str(tmp_path / f'{fmt}.cphd')
        sim.write_cphd(path, pair['col'], pair['S'], LAT, LON, domain='TOA', sample_format=fmt, sgn=sgn, **pair['kw'])
        N = int(_cphdxml.open_cphd(path).cphd_meta.Data.Channels[0].NumSamples)
        host, mh = io._read_cphd(path, *args, pulses=(20, 300), samples=(48, 300))
        dev, md = io._read_cphd(path, *args, pulses=(20, 300), samples=(48, 300), device=True)
        raw = dev['S']
        assert isinstance(raw, io.RawSignal) and raw.shape == host['S'].shape == (280, 252) and raw.conj == (sgn > 0)
        assert raw.toa == dict(N=N, first=io._toa_grid(_cphdxml.open_cphd(path), 0, N)['first'] + 48) and raw.stored == N
        assert raw.kind == {'CF8': 4, 'CI4': 2, 'CI2': 1}[fmt] and raw.nbytes == 280 * N * 2 * raw.kind == md['signal_bytes']
        assert (raw.scale() is None) == (fmt == 'CF8') and len(raw.ramps) == 2          # sample 0's delay, the troposphere
        assert not any('converted on the host' in n for n in md['notes']) and md['domain'] == 'TOA'
        assert np.array_equal(raw.load(), host['S']) and dev['fmin'] == host['fmin']
        part = raw[5:50, 10:100]
        m0 = raw.bins()[0]
        assert part.shape == (45, 90) and part.bins() == (m0 + 10, m0 + 100) and part.stored == N
        assert np.array_equal(part.load(), host['S'][5:50, 10:100])
        buf = np.empty((3, N, 2), {'CF8': '>f4', 'CI4': '>i2', 'CI2': '>i1'}[fmt])     # whole vectors, as stored
        part.read(1, 3, buf.ctypes.data)
        assert np.array_equal(buf, _cphdxml.open_cphd(path).signal_map(0)[20 + 5 + 1:20 + 5 + 4])

    def pvp(v):
        v = v.copy()
        v['FX1'][::4] += 8 * (v['FX2'][0] - v['FX1'][0]) / (K - 1)
        return v
    banded = rewrite(pair['toa'], str(tmp_path / 'banded.cphd'), pvp=pvp)
    dev, md = io._read_cphd(banded, *args, pulses=(20, 300), samples=(0, 200), device=True)
    assert isinstance(dev['S'], np.ndarray) and any('bands of their own' in n for n in md['notes'])
    host = io._read_cphd(banded, *args, pulses=(20, 300), samples=(0, 200))[0]
    assert np.array_equal(dev['S'], host['S'])
    dev, md = io._read_cphd(banded, *args, pulses=(20, 300), samples=(48, 300), device=True)   # inside every band
    assert isinstance(dev['S'], np.ndarray) and any('frequency grids are resampled' in n for n in md['notes'])


@pytest.mark.cuda
@pytest.mark.parametrize('fmt', ['CF8', 'CI4', 'CI2'])
def test_cuda_transforms_the_files_vectors(pair, tmp_path, fmt):
    """The CUDA quick look of a TOA file: the delay samples go up as the file holds them and the device transforms
    them (the scale with the transform's 1 / N, the conjugation, the FFT, the band's bins, then the weights and the
    phase ramps); the image is the one the device forms from the reader's own history of the same file."""
    import cupy as cp
    path = str(tmp_path / f'{fmt}.cphd')
    sim.write_cphd(path, pair['col'], pair['S'], LAT, LON, domain='TOA', sample_format=fmt, sgn=1, **pair['kw'])
    for size in (128, 320):
        dev = quick._collection(path, size=size, backend='cuda')
        raw = dev['S']
        assert isinstance(raw, io.RawSignal) and raw.toa is not None and raw.conj
        grid = tuple(dev[k] for k in ('nx', 'ny', 'spx', 'spy', 'e1', 'e2'))
        info, info_h = {}, {}
        d = quick._pfa([raw], dev['ant'], dev['fmin'], dev['df'], *grid, backend='cuda', info=info, phase=dev['phase'])
        h = quick._pfa([raw.load()], dev['ant'], dev['fmin'], dev['df'], *grid, backend='cuda', info=info_h, phase=dev['phase'])
        e = peak_db(cp.asnumpy(h), cp.asnumpy(d))
        print(f'{fmt}, {size} pixels: transformed on the device against the host\'s transform, {e:.1f} dB')
        assert 'time-of-arrival vectors transformed on the device' in info['source'] and 'host' in info_h['source']
        assert e < ROUNDING_DB
        low = raw[:, :raw.shape[1] // 3]                              # a sub-band wholly below the band's center
        assert low.bins()[1] < 0
        d = quick._pfa([low], dev['ant'], dev['fmin'], dev['df'], *grid, backend='cuda', phase=dev['phase'])
        h = quick._pfa([low.load()], dev['ant'], dev['fmin'], dev['df'], *grid, backend='cuda', phase=dev['phase'])
        assert peak_db(cp.asnumpy(h), cp.asnumpy(d)) < ROUNDING_DB
    a = fastsar.quicklook(path, backend='cuda', size=256, complex_image=True)
    b = fastsar.quicklook(pair['fx'], backend='cuda', size=256, complex_image=True)
    assert a['backend'] == 'cuda' and not any('converted on the host' in n for n in a['notes'])
    assert peak_db(b['image'], a['image']) < {'CF8': ROUNDING_DB, 'CI4': -60.0, 'CI2': -6.0}[fmt]


# ---------------------------------------------------------------------------------------------------- the images

def formed(path, backend):
    """The complex images of one file by form_cphd (the default and the full aperture unweighted), process_cphd
    (a SICD on the ground and one in the slant plane, autofocused) and quicklook (two sizes), and a detected SIDD."""
    out = {'form_cphd': fastsar.form_cphd(path, backend=backend)['image'],
           'form_cphd, full aperture': fastsar.form_cphd(path, backend=backend, aperture='full', window=False)['image'],
           'process_cphd, sicd': fastsar.process_cphd(path, backend=backend)['image'],
           'process_cphd, slant plane, autofocus': fastsar.process_cphd(path, backend=backend, plane='slant', weighting='taylor',
                                                                        autofocus=True)['image'],
           'process_cphd, sidd': fastsar.process_cphd(path, backend=backend, product='sidd')['image']}
    for size in (128, 256):
        q = fastsar.quicklook(path, backend=backend, size=size, complex_image=True)
        out[f'quicklook, {size}'], out[f'quicklook display, {size}'] = q['image'], q['display']
    out['quicklook display, 2 by 2 looks'] = fastsar.quicklook(path, backend=backend, size=96, looks=2)['display']
    return out


def images_agree(pair, backend):
    a, b = formed(pair['fx'], backend), formed(pair['toa'], backend)
    for k in a:
        if 'display' in k:                                          # 8 bits: a pixel on a rounding boundary may turn
            d = np.abs(a[k].astype(int) - b[k].astype(int))
            assert d.max() <= 1 and np.mean(d > 0) < 2e-3, k
            continue
        e = peak_db(a[k], b[k])
        print(f'{backend}, {k}: TOA file against FX file {e:.1f} dB ({a[k].shape[0]} x {a[k].shape[1]})')
        assert a[k].shape == b[k].shape and np.abs(np.asarray(a[k])).max() > 0 and e < ROUNDING_DB, (backend, k, e)
    return a


def test_images_of_the_two_files(pair):
    """The same collection as an FX file and as a TOA file: every former's image agrees to float32 rounding, and
    the image has its points (the TOA file is not compared with itself alone)."""
    a = images_agree(pair, 'cpu')
    img = np.abs(a['form_cphd, full aperture'])
    assert (img > 0.5 * img.max()).sum() < 60 and img.max() > 50 * np.median(img)


def test_images_of_the_two_files_on_jax(pair, request):
    request.getfixturevalue('jax_cpu')
    images_agree(pair, 'jax')


@pytest.mark.cuda
def test_images_of_the_two_files_on_cuda(pair):
    images_agree(pair, 'cuda')


def test_moving_beam_file(pair, tmp_path):
    """A file whose scene reference point moves with the pulses (a moving beam): the transform is each vector's own
    and knows nothing of the reference point, so the TOA file reads and forms (a mosaic of patches) as the FX file,
    and the quick look refuses both alike."""
    col = pair['col']
    srp = np.zeros_like(col.ant)
    srp[:, 1] = np.linspace(-30.0, 30.0, len(srp))
    paths = [str(tmp_path / f'{d}.cphd') for d in ('fx', 'toa')]
    for path, dom in zip(paths, ('FX', 'TOA')):
        sim.write_cphd(path, col, pair['S'], LAT, LON, domain=dom, srp=srp, **pair['kw'])
    (a, ma), (b, mb) = (io.read_cphd(p, meta=True) for p in paths)
    assert not ma['fixed_ref'] or any('re-referenced' in n for n in ma['notes'])
    assert ma['notes'][-1] == mb['notes'][-1] and peak_db(a['S'], b['S']) < ROUNDING_DB
    ia, ib = (fastsar.form_cphd(p, backend='cpu', extent=(80.0, 80.0)) for p in paths)
    assert ia['mode'] == ib['mode'] == 'moving' and ia['image'].shape == ib['image'].shape
    e = peak_db(ia['image'], ib['image'])
    print(f'moving beam, mosaic of the TOA file against the FX file: {e:.1f} dB')
    assert e < ROUNDING_DB and np.abs(ia['image']).max() > 0
    for p in paths:
        with pytest.raises(ValueError, match='moving'):
            fastsar.quicklook(p, backend='cpu')


def test_vectors_shorter_than_the_period(pair, tmp_path):
    """What a producer would write: vectors that span the scene's delays and a margin, not the whole period 1 / df
    of an FX file. The frequencies of such a vector are 1 / (N SCSS) apart, coarser than the FX file's and not on
    its grid, so the histories are not comparable sample by sample; the images are, on one grid, and with the
    scale the reader gives the frequency samples (a delay sample is their plain sum) they have one amplitude
    whatever the vector's length. The difference is the response's far sidelobes, which the shorter vector lacks."""
    import re
    r = _cphdxml.open_cphd(pair['toa'])
    N = int(r.cphd_meta.Data.Channels[0].NumSamples)
    grid = dict(backend='cpu', extent=(100.0, 100.0), spacing=(0.35, 0.35), aperture='full', window=False)
    ref = fastsar.form_cphd(pair['fx'], **grid)
    K = pair['S'].shape[1]
    for keep in (0.62, 0.45):
        n = 2 * int(keep * N / 2) + 1                               # an odd count: the transform's zero bin differs too
        a = N // 2 - n // 2

        def pvp(v):
            v = v.copy()
            v['SC0'] = -(n // 2) * v['SCSS']
            v['TOA1'], v['TOA2'] = 0.8 * v['SC0'], -0.8 * v['SC0']
            return v
        path = rewrite(pair['toa'], str(tmp_path / f'short_{n}.cphd'), pvp=pvp, signal=lambda x: x[:, a:a + n],
                       xml=lambda x: re.sub(rb'<NumSamples>\d+</NumSamples>', b'<NumSamples>%d</NumSamples>' % n, x))
        col = io.read_cphd(path)
        assert col['S'].shape[1] < K * (keep + 0.02) and abs(col['df'] / pair['col'].df - N / n) < 1e-9
        out = fastsar.form_cphd(path, **grid)
        e = peak_db(ref['image'], out['image'])
        gain = np.abs(out['image']).max() / np.abs(ref['image']).max()
        print(f'vectors of {n} of {N} delay samples ({col["S"].shape[1]} frequencies for {K}): image against the FX '
              f'file\'s {e:.1f} dB, peak ratio {gain:.4f}')
        assert out['image'].shape == ref['image'].shape and e < -40.0 and abs(gain - 1.0) < 5e-3


def test_quicklook_cut_is_the_fx_files(pair):
    """The quick look plans a TOA file on the frequencies the reader makes of it: the cut and the grid are the FX
    file's. The bytes are not: a band is cut from whole vectors, so the pulses of the cut are read whole."""
    a = fastsar.quicklook(pair['fx'], backend='cpu', size=128)
    b = fastsar.quicklook(pair['toa'], backend='cpu', size=128)
    ca, cb = a['cut'], b['cut']
    assert all(ca[k] == cb[k] for k in ('pulses', 'of_pulses', 'samples', 'of_samples')) and a['display'].shape == b['display'].shape
    N = int(_cphdxml.open_cphd(pair['toa']).cphd_meta.Data.Channels[0].NumSamples)
    assert cb['signal_bytes'] == (cb['pulses'][1] - cb['pulses'][0]) * N * 8 and cb['of_bytes'] == cb['of_pulses'] * N * 8
    assert ca['signal_bytes'] == (ca['pulses'][1] - ca['pulses'][0]) * (ca['samples'][1] - ca['samples'][0]) * 8
    assert np.isclose(a['spx'], b['spx'], rtol=1e-12) and np.isclose(a['resolution'], b['resolution'], rtol=1e-9)
    assert any('time-of-arrival file' in n for n in b['notes'])


def test_auto_counts_the_vectors_a_toa_read_transforms(pair, monkeypatch):
    """backend='auto' sizes a quick look by the work of its cut: the pulses of the cut by the samples it keeps, and
    for a TOA file also the pulses by the samples of their whole vectors, which the read converts and transforms."""
    from fastsar import quick
    seen = []
    monkeypatch.setattr(quick, '_auto', lambda n, notes=None, vectors=0: seen.append((n, vectors)) or 'cpu')
    a = fastsar.quicklook(pair['fx'], backend='auto', size=128)
    b = fastsar.quicklook(pair['toa'], backend='auto', size=128)
    N = int(_cphdxml.open_cphd(pair['toa']).cphd_meta.Data.Channels[0].NumSamples)
    (pa, pb), (k0, k1) = a['cut']['pulses'], a['cut']['samples']
    assert seen == [((pb - pa) * (k1 - k0), 0), ((pb - pa) * (k1 - k0), (pb - pa) * N)] and N > k1 - k0
    assert b['cut']['pulses'] == a['cut']['pulses']


# ---------------------------------------------------------------------------------------------- reference levels

def test_reference_levels_of_a_toa_file(pair, tmp_path):
    """PTRef and PNRef of a TOA file are levels of its compressed vectors (sections 7.2.9 and 7.2.10): the peak
    power of the point and the noise power of a delay sample on the fraction BNRef of the sample bandwidth. The
    writer states them so, the reader divides them among the frequency samples, and the calibration of the two
    files' products is one."""
    col, K = pair['col'], pair['col'].K
    fx, tp = str(tmp_path / 'fx.cphd'), str(tmp_path / 'toa.cphd')
    for path, dom in ((fx, 'FX'), (tp, 'TOA')):
        sim.write_cphd(path, col, pair['S'], LAT, LON, domain=dom, pt_ref=2.0, pn_ref=0.5, **pair['kw'])
    par = _cphdxml.open_cphd(tp).cphd_meta.Channel.Parameters[0]
    N = int(_cphdxml.open_cphd(tp).cphd_meta.Data.Channels[0].NumSamples)
    assert np.isclose(par.TgtRefLevel.PTRef, 2.0 * K * K) and np.isclose(par.NoiseLevel.PNRef, 0.5 * K)
    assert np.isclose(par.NoiseLevel.BNRef, K / N)
    for path in (fx, tp):
        pt, pn = rgiqe.reference_levels(path, io.read_cphd(path, meta=True, pulses=(0, 4))[1])
        assert np.isclose(pt, 2.0, rtol=1e-12) and np.isclose(pn, 0.5, rtol=1e-12)
    a, b = (fastsar.process_cphd(p, backend='cpu', weighting='uniform') for p in (fx, tp))
    ra, rb = a['radiometric'], b['radiometric']
    assert ra is not None and ra['source'] == rb['source'] == 'cphd'
    assert np.isclose(ra['noise_db'], rb['noise_db'], atol=1e-9) and np.isclose(ra['nesz_db'], rb['nesz_db'], atol=1e-9)
    for k in ('rcs', 'sigma0'):
        assert np.allclose(ra[k], rb[k], rtol=1e-9)
    assert any('time-of-arrival domain' in n for n in b['notes'])


def test_noise_measured_from_a_toa_files_history(pair, tmp_path):
    """A TOA file with PTRef and no PNRef: the noise is measured from the history as read (frequency samples), as
    for the FX file, and comes out the same."""
    fx, tp = str(tmp_path / 'fx.cphd'), str(tmp_path / 'toa.cphd')
    for path, dom in ((fx, 'FX'), (tp, 'TOA')):
        sim.write_cphd(path, pair['col'], pair['S'], LAT, LON, domain=dom, pt_ref=2.0, **pair['kw'])
    rads = []
    for path in (fx, tp):
        col, meta = io.read_cphd(path, meta=True)
        rads.append(rgiqe.Radiometry(path, meta, history=col['S']))
    assert rads[0].level_source == rads[1].level_source == 'cphd+measured'
    assert np.isclose(rads[0].noise_per_sample, rads[1].noise_per_sample, rtol=1e-4)
    assert np.isclose(rads[0].pt_ref, rads[1].pt_ref, rtol=1e-12)
    with pytest.raises(ValueError, match='time-of-arrival'):                # (not from the file's delay samples)
        rgiqe.Radiometry(tp, io.read_cphd(tp, meta=True)[1])


# ----------------------------------------------------------------------------------------------------- refusals

def test_refusals(pair, tmp_path):
    """Files the reader cannot take say why, with the file's path: a domain that is neither FX nor TOA, vectors
    sampled more coarsely than their band (TOA_OSR below 1), a spacing that is not positive, a compressed signal
    block."""
    swap = lambda old, new: (lambda x: x.replace(old, new))
    cases = [
        (dict(xml=swap(b'<DomainType>TOA<', b'<DomainType>TOF<')), 'DomainType'),
        (dict(pvp=lambda v: _set(v, 'SCSS', v['SCSS'] * 1.5)), 'TOA_OSR'),
        (dict(pvp=lambda v: _set(v, 'SCSS', -v['SCSS'])), 'must be positive'),
        (dict(pvp=lambda v: _set(v, 'FX2', v['FX1'])), 'FX1 < FX2'),
        (dict(xml=swap(b'</NumCPHDChannels>', b'</NumCPHDChannels><SignalCompressionID>vendor codec</SignalCompressionID>')),
         'compressed'),
    ]
    for i, (kw, match) in enumerate(cases):
        path = rewrite(pair['toa'], str(tmp_path / f'bad{i}.cphd'), **kw)
        for call in (lambda: io.read_cphd(path), lambda: fastsar.form_cphd(path, backend='cpu'),
                     lambda: fastsar.quicklook(path, backend='cpu'), lambda: fastsar.process_cphd(path, backend='cpu')):
            with pytest.raises(ValueError, match=match) as e:
                call()
            assert str(e.value).startswith(path), str(e.value)


def _set(v, name, value):
    v = v.copy()
    v[name] = value
    return v


@pytest.mark.needs('sarpy')
def test_toa_cphd03_is_refused(pair, tmp_path):
    """CPHD 0.3 has a TOA domain of its own, without the 1.x signal model's statements: such a file is refused."""
    from test_cphd03 import write_cphd03
    path = str(tmp_path / 'toa03.cphd')
    write_cphd03(path, pair['fx'])
    raw = open(path, 'rb').read()
    out = raw.replace(b'<DomainType>FX</DomainType>', b'<DomainType>TOA</DomainType>').replace(b'</Global>\n', b'</Global>')
    assert len(out) == len(raw) and out != raw
    open(path, 'wb').write(out)
    for call in (lambda: io.read_cphd(path), lambda: fastsar.quicklook(path, backend='cpu')):
        with pytest.raises(ValueError, match='CPHD 0.3'):
            call()
