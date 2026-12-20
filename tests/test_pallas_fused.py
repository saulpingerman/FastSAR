"""Toy-size check of the fused rotate-and-decimate kernel against the dense XLA path (interpret mode runs on CPU)."""
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures('jax_cpu')

P, K, D, L = 64, 1536, 6, 44
Ko = (K + D - 1) // D
N, nc = 2, 3
kc = (K - 1) / 2.0
kk = np.arange(K) - kc


def err_db(num, den):
    return 10 * np.log10(num / den)


@pytest.fixture(scope='module')
def toy():
    """A banded decimation matrix like the plan's (Kaiser taps, output j from inputs D j + r - pl) and the random
    histories and phases of every kernel, drawn in the original order from one generator."""
    rng = np.random.default_rng(0)
    taps = np.kaiser(L, 8.0) * np.sinc((np.arange(L) - (L - 1) / 2) / D) / D
    pl_ = L // 2 - D // 2
    Fk = np.zeros((K, Ko))
    for j in range(Ko):
        for r in range(L):
            i = D * j + r - pl_
            if 0 <= i < K:
                Fk[i, j] = taps[r]
    S = (rng.standard_normal((P, K)) + 1j * rng.standard_normal((P, K))).astype(np.complex64)
    c0 = rng.uniform(-1e4, 1e4, P).astype(np.float32)
    slope = rng.uniform(-0.3, 0.3, P).astype(np.float32)
    Ss = [(rng.standard_normal((P, K)) + 1j * rng.standard_normal((P, K))).astype(np.complex64) for _ in range(N)]
    c0s = rng.uniform(-1e4, 1e4, (N, nc, P)).astype(np.float32)
    sls = rng.uniform(-0.3, 0.3, (N, nc, P)).astype(np.float32)
    return SimpleNamespace(Fk=Fk, S=S, c0=c0, slope=slope, Ss=Ss, c0s=c0s, sls=sls)


def child_refs(toy):
    """The float64 reference of each parent and child: rotate, then the dense product."""
    out = {}
    for n in range(N):
        for c in range(nc):
            cyc = toy.c0s[n, c][:, None].astype(np.float64) + kk[None, :] * toy.sls[n, c][:, None].astype(np.float64)
            out[n, c] = (toy.Ss[n].astype(np.complex128) * np.exp(1j * (cyc - np.round(cyc)) * 2 * np.pi)) @ toy.Fk
    return out


# limits about 5 dB above the values measured on the CPU (interpret mode) when they were set
@pytest.mark.parametrize('passes, lim', [(1, -45), (3, -55)])
def test_kernel1(toy, passes, lim):
    import jax.numpy as jnp
    from fastsar.pallas_ffbp import band_blocks, pad_columns, fused_rotate_dec_k
    # reference: rotate in float64 then dense product
    cyc = toy.c0[:, None].astype(np.float64) + kk[None, :] * toy.slope[:, None].astype(np.float64)
    ang = (cyc - np.round(cyc)) * 2 * np.pi
    Yref = (toy.S.astype(np.complex128) * np.exp(1j * ang)) @ toy.Fk
    band = band_blocks(toy.Fk, D, kob=256)
    Sre = pad_columns(jnp.asarray(toy.S.real), band)
    Sim = pad_columns(jnp.asarray(toy.S.imag), band)
    yr, yi = fused_rotate_dec_k(Sre, Sim, jnp.asarray(toy.c0), jnp.asarray(toy.slope), band, kc, pb=32, chunk=512, passes=passes, interpret=True)
    Y = np.asarray(yr)[:, :Ko] + 1j * np.asarray(yi)[:, :Ko]
    e = 10 * np.log10(np.sum(np.abs(Y - Yref) ** 2) / np.sum(np.abs(Yref) ** 2))
    print(f'passes {passes}: error {e:.1f} dB relative to float64')
    assert e < lim, f'kernel1 {passes}: {e:.1f} dB (limit {lim} dB)'


@pytest.fixture(scope='module')
def band2(toy):
    """Second-generation kernel: two parents, three children each."""
    import jax.numpy as jnp
    from fastsar.pallas_ffbp import band_blocks2, pad_columns
    band2 = band_blocks2(toy.Fk, D)
    print('band2', {k: band2[k] for k in ('kob', 'win', 'stride', 'nb', 'Kpad', 'chunk')})
    Sre2 = jnp.stack([pad_columns(jnp.asarray(s.real), band2) for s in toy.Ss]); Sim2 = jnp.stack([pad_columns(jnp.asarray(s.imag), band2) for s in toy.Ss])
    return band2, Sre2, Sim2


@pytest.mark.parametrize('passes, lim', [(1, -45), (3, -55)])
def test_kernel2(toy, band2, passes, lim):
    """Against the same float64 reference per child."""
    import jax.numpy as jnp
    from fastsar.pallas_ffbp import fused_rotate_dec_k2
    band, Sre2, Sim2 = band2
    yr, yi = fused_rotate_dec_k2(Sre2, Sim2, jnp.asarray(toy.c0s), jnp.asarray(toy.sls), band, kc, pb=32, passes=passes, interpret=True)
    num = den = 0.0
    for (n, c), ref in child_refs(toy).items():
        Y = np.asarray(yr)[n, c, :, :Ko] + 1j * np.asarray(yi)[n, c, :, :Ko]
        num += np.sum(np.abs(Y - ref) ** 2); den += np.sum(np.abs(ref) ** 2)
    e = err_db(num, den)
    print(f'kernel2 passes {passes}: error {e:.1f} dB')
    assert e < lim, f'kernel2 {passes}: {e:.1f} dB (limit {lim} dB)'


def test_kernel2_multiblock(toy):
    """Multi-block form of the second kernel (forced small output blocks)."""
    import jax.numpy as jnp
    from fastsar.pallas_ffbp import band_blocks2, pad_columns, fused_rotate_dec_k2
    band3 = band_blocks2(toy.Fk, D, kob=128)
    print('band3', {k: band3[k] for k in ('kob', 'win', 'stride', 'nb', 'Kpad', 'chunk')})
    Sre3 = jnp.stack([pad_columns(jnp.asarray(s.real), band3) for s in toy.Ss]); Sim3 = jnp.stack([pad_columns(jnp.asarray(s.imag), band3) for s in toy.Ss])
    yr, yi = fused_rotate_dec_k2(Sre3, Sim3, jnp.asarray(toy.c0s), jnp.asarray(toy.sls), band3, kc, pb=32, passes=1, interpret=True)
    num = den = 0.0
    for (n, c), ref in child_refs(toy).items():
        Y = np.asarray(yr)[n, c, :, :Ko] + 1j * np.asarray(yi)[n, c, :, :Ko]
        num += np.sum(np.abs(Y - ref) ** 2); den += np.sum(np.abs(ref) ** 2)
    e = err_db(num, den)
    print(f'kernel2 multi-block: error {e:.1f} dB')
    assert e < -45, f'kernel2 multi-block: {e:.1f} dB (limit -45 dB)'


def test_band_blocks2_window_limit(toy, monkeypatch):
    """A row whose single block would exceed WIN_MAX samples (window by output block) is cut into narrower output
    blocks by band_blocks2 itself, and the third kernel on those blocks matches the reference; rows within the limit
    keep one block."""
    import jax.numpy as jnp
    from fastsar import pallas_ffbp
    from fastsar.pallas_ffbp import band_blocks2, pad_columns, fused_rotate_dec_k3
    one = band_blocks2(toy.Fk, D)
    assert one['nb'] == 1
    monkeypatch.setattr(pallas_ffbp, 'WIN_MAX', 1)
    band = band_blocks2(toy.Fk, D)
    print('window limit', {k: band[k] for k in ('kob', 'win', 'stride', 'nb', 'Kpad', 'chunk')})
    assert band['nb'] > 1 and band['kob'] == 128 and band['win'] <= 2 * band['stride']
    Sre = jnp.stack([pad_columns(jnp.asarray(s.real), band) for s in toy.Ss]); Sim = jnp.stack([pad_columns(jnp.asarray(s.imag), band) for s in toy.Ss])
    yr, yi = fused_rotate_dec_k3(Sre, Sim, jnp.asarray(toy.c0s), jnp.asarray(toy.sls), band, kc, pb=32, passes=3, interpret=True)
    num = den = 0.0
    for (n, c), ref in child_refs(toy).items():
        Y = np.asarray(yr)[n, c, :, :Ko] + 1j * np.asarray(yi)[n, c, :, :Ko]
        num += np.sum(np.abs(Y - ref) ** 2); den += np.sum(np.abs(ref) ** 2)
    e = err_db(num, den)
    print(f'kernel3 on window-limited blocks: error {e:.1f} dB')
    assert e < -55, e


@pytest.mark.parametrize('fused', [False, True])
def test_kernel3_segmented(toy, fused, monkeypatch):
    """A row longer than SEG_MAX is cut into segments whose products accumulate in the output block: band_blocks2
    reports ns > 1 and the third kernel, with and without the fused pulse decimation, matches the reference and the
    unsegmented kernel's output."""
    import jax.numpy as jnp
    from fastsar import pallas_ffbp
    from fastsar.pallas_ffbp import band_blocks2, pad_columns, fused_rotate_dec_k3
    one = band_blocks2(toy.Fk, D)
    assert one['nb'] == 1 and one['ns'] == 1
    monkeypatch.setattr(pallas_ffbp, 'SEG_MAX', 512)
    band = band_blocks2(toy.Fk, D)
    print('segmented', {k: band[k] for k in ('kob', 'win', 'seg', 'ns', 'nb', 'Kpad', 'chunk')})
    assert band['nb'] == 1 and band['ns'] > 1 and band['ns'] * band['seg'] == band['Kpad']
    Dp, Po = 2, 40
    tp_ = np.kaiser(16, 8.0) * np.sinc((np.arange(16) - 7.5) / Dp) / Dp
    Fp = np.zeros((P, Po))
    for j in range(Po):
        for r in range(16):
            i = Dp * j + r - 6
            if 0 <= i < P:
                Fp[i, j] = tp_[r]
    FpT = jnp.asarray(Fp.T, jnp.float32) if fused else None
    outs = {}
    for name, b in (('one', one), ('seg', band)):
        Sre = jnp.stack([pad_columns(jnp.asarray(s.real), b) for s in toy.Ss]); Sim = jnp.stack([pad_columns(jnp.asarray(s.imag), b) for s in toy.Ss])
        yr, yi = fused_rotate_dec_k3(Sre, Sim, jnp.asarray(toy.c0s), jnp.asarray(toy.sls), b, kc, pb=32, passes=3, FpT=FpT, interpret=True)
        outs[name] = np.asarray(yr) + 1j * np.asarray(yi)
    num = den = 0.0
    for (n, c), ref in child_refs(toy).items():
        if fused:
            ref = Fp.T @ ref
        Y = outs['seg'][n, c, :ref.shape[0], :Ko]
        num += np.sum(np.abs(Y - ref) ** 2); den += np.sum(np.abs(ref) ** 2)
    e = err_db(num, den)
    d = outs['seg'] - outs['one']
    e2 = err_db(np.sum(np.abs(d) ** 2), np.sum(np.abs(outs['one']) ** 2))
    print(f'kernel3 segmented (fused {fused}): error {e:.1f} dB vs reference, {e2:.1f} dB vs the unsegmented kernel')
    assert e < -55 and e2 < -60, (e, e2)


@pytest.mark.parametrize('passes, lim', [(1, -44), (3, -55)])
@pytest.mark.parametrize('fused', [False, True])
def test_kernel3(toy, band2, fused, passes, lim):
    """Third kernel: precomputed coarse tables, with and without the fused pulse decimation."""
    import jax.numpy as jnp
    from fastsar.pallas_ffbp import fused_rotate_dec_k3
    band, Sre2, Sim2 = band2
    Dp, Po = 2, 40
    tp_ = np.kaiser(16, 8.0) * np.sinc((np.arange(16) - 7.5) / Dp) / Dp
    Fp = np.zeros((P, Po))
    for j in range(Po):
        for r in range(16):
            i = Dp * j + r - 6
            if 0 <= i < P:
                Fp[i, j] = tp_[r]
    yr, yi = fused_rotate_dec_k3(Sre2, Sim2, jnp.asarray(toy.c0s), jnp.asarray(toy.sls), band, kc, pb=32, passes=passes,
                                 FpT=jnp.asarray(Fp.T, jnp.float32) if fused else None, interpret=True)
    num = den = 0.0
    for (n, c), ref in child_refs(toy).items():
        if fused:
            ref = Fp.T @ ref
            Y = np.asarray(yr)[n, c, :Po, :Ko] + 1j * np.asarray(yi)[n, c, :Po, :Ko]
        else:
            Y = np.asarray(yr)[n, c, :, :Ko] + 1j * np.asarray(yi)[n, c, :, :Ko]
        num += np.sum(np.abs(Y - ref) ** 2); den += np.sum(np.abs(ref) ** 2)
    e = err_db(num, den)
    print(f'kernel3 fused_p={fused} passes {passes}: error {e:.1f} dB')
    assert e < lim, f'kernel3 {fused} {passes}: {e:.1f} dB (limit {lim} dB)'


def _planes(band, Ss, rows=None):
    """The toy histories as the kernels take them: [N, P, Kpad] planes (pad_columns), with zero rows to `rows`."""
    import jax.numpy as jnp
    from fastsar.pallas_ffbp import pad_columns
    out = []
    for part in (np.real, np.imag):
        x = jnp.stack([pad_columns(jnp.asarray(part(s)), band) for s in Ss])
        if rows:
            x = jnp.pad(x, ((0, 0), (0, rows - x.shape[1]), (0, 0)))
        out.append(x)
    return out


@pytest.mark.parametrize('kernel', ['k2', 'k3'])
def test_kernel_halo_without_spare_block(toy, kernel):
    """A row of several output blocks that ends within them is padded to nb column blocks, no spare one; the last
    block's halo is that block again (its samples meet only zero rows of the matrix). The kernels' outputs equal those
    of the old layout, which padded the row with a spare block of zeros, bit for bit (and the reference). The toy's
    matrix cut to 1,400 rows and the 229 columns within them: two blocks of 128 outputs, 1,536 padded columns."""
    import jax.numpy as jnp
    from fastsar.pallas_ffbp import band_blocks2, fused_rotate_dec_k2, fused_rotate_dec_k3, halo_block
    Kc, Koc = 1400, 229
    Fk = toy.Fk[:Kc, :Koc]
    assert np.allclose(Fk.sum(0)[2:-2], toy.Fk.sum(0)[2:Koc - 2])               # whole columns
    band = band_blocks2(Fk, D, kob=128)
    nb, stride = band['nb'], band['stride']
    assert nb > 1 and band['Kpad'] == nb * stride and int(halo_block(band)(nb - 1)) == nb - 1
    old = dict(band, Kpad=(nb + 1) * stride)                               # the spare block of zeros
    assert int(halo_block(old)(nb - 1)) == nb
    Ss = [s[:, :Kc] for s in toy.Ss]
    kc2 = (Kc - 1) / 2.0
    fn = fused_rotate_dec_k2 if kernel == 'k2' else fused_rotate_dec_k3
    outs = []
    for b in (band, old):
        Sre, Sim = _planes(b, Ss)
        yr, yi = fn(Sre, Sim, jnp.asarray(toy.c0s), jnp.asarray(toy.sls), b, kc2, pb=32, passes=3, interpret=True)
        outs.append(np.asarray(yr) + 1j * np.asarray(yi))
    assert np.array_equal(outs[0], outs[1])
    num = den = 0.0
    k2 = np.arange(Kc) - kc2
    for n in range(N):
        for c in range(nc):
            cyc = toy.c0s[n, c][:, None].astype(np.float64) + k2[None, :] * toy.sls[n, c][:, None].astype(np.float64)
            ref = (Ss[n].astype(np.complex128) * np.exp(1j * (cyc - np.round(cyc)) * 2 * np.pi)) @ Fk
            num += np.sum(np.abs(outs[0][n, c, :, :Koc] - ref) ** 2); den += np.sum(np.abs(ref) ** 2)
    print(f'{kernel}: {nb} blocks of {stride}, Kpad {band["Kpad"]} (was {old["Kpad"]}): equal to the old layout bit for '
          f'bit, {err_db(num, den):.1f} dB from the reference')
    assert err_db(num, den) < -55


@pytest.mark.parametrize('seg', [False, True])
def test_kernel3_rows_beyond_history(toy, seg, monkeypatch):
    """fused_rotate_dec_k3 with rows: the output has `rows` rows, those past the history's zero, as if the history
    held zero rows there (the first level of a banded pulse filter: the history keeps the rows up to its last pulse's
    block on the device): equal, bit for bit, to the kernel on the history padded with zero rows; one and several
    segments."""
    import jax.numpy as jnp
    from fastsar import pallas_ffbp
    from fastsar.pallas_ffbp import band_blocks2, fused_rotate_dec_k3
    if seg:
        monkeypatch.setattr(pallas_ffbp, 'SEG_MAX', 512)
    band = band_blocks2(toy.Fk, D)
    assert band['nb'] == 1 and (band['ns'] > 1) == seg
    R = P + 96                                                               # three more blocks of 32 pulses
    c0z = jnp.pad(jnp.asarray(toy.c0s), ((0, 0), (0, 0), (0, R - P)))
    slz = jnp.pad(jnp.asarray(toy.sls), ((0, 0), (0, 0), (0, R - P)))
    Sre, Sim = _planes(band, toy.Ss)
    yr, yi = fused_rotate_dec_k3(Sre, Sim, jnp.asarray(toy.c0s), jnp.asarray(toy.sls), band, kc, pb=32, passes=3,
                                 rows=R, interpret=True)
    Zre, Zim = _planes(band, toy.Ss, rows=R)
    zr, zi = fused_rotate_dec_k3(Zre, Zim, c0z, slz, band, kc, pb=32, passes=3, interpret=True)
    assert yr.shape == zr.shape == (N, nc, R, band['Ko_pad'])
    assert np.array_equal(np.asarray(yr), np.asarray(zr)) and np.array_equal(np.asarray(yi), np.asarray(zi))
    assert not np.asarray(yr)[:, :, P:].any() and np.asarray(yr)[:, :, :P].any()
    print(f'rows {R} for {P} pulses (segments {band["ns"]}): equal to the zero-padded history bit for bit')


def test_band_blocks2_segment_cap(toy):
    """band_blocks2's fmax (ImageFormer's cap after the level kernel ran out of vector memory at its smallest pulse
    blocks) cuts a single-block row into segments of at most fmax samples of the matrix; the kernel on them matches
    the reference and the uncut kernel; without fmax the layout is the one of before."""
    import jax.numpy as jnp
    from fastsar.pallas_ffbp import band_blocks2, fused_rotate_dec_k3
    one = band_blocks2(toy.Fk, D)
    assert one['nb'] == 1 and one['ns'] == 1 and band_blocks2(toy.Fk, D, fmax=None)['Kpad'] == one['Kpad']
    cap = one['win'] * one['kob'] // 3
    band = band_blocks2(toy.Fk, D, fmax=cap)
    assert band['nb'] == 1 and band['ns'] >= 3 and band['seg'] * band['kob'] <= cap + band['chunk'] * band['kob']
    assert band['ns'] * band['seg'] == band['Kpad'] == band['win'] and np.array_equal(np.asarray(band['blocks']).reshape(-1, band['kob'])[:one['win']], np.asarray(one['blocks'])[0])
    outs = []
    for b in (one, band):
        Sre, Sim = _planes(b, toy.Ss)
        yr, yi = fused_rotate_dec_k3(Sre, Sim, jnp.asarray(toy.c0s), jnp.asarray(toy.sls), b, kc, pb=32, passes=3, interpret=True)
        outs.append(np.asarray(yr) + 1j * np.asarray(yi))
    num = den = 0.0
    for (n, c), ref in child_refs(toy).items():
        num += np.sum(np.abs(outs[1][n, c, :, :Ko] - ref) ** 2); den += np.sum(np.abs(ref) ** 2)
    e2 = err_db(np.sum(np.abs(outs[1] - outs[0]) ** 2), np.sum(np.abs(outs[0]) ** 2))
    print(f'segment cap {cap}: {band["ns"]} segments of {band["seg"]}; {err_db(num, den):.1f} dB from the reference, '
          f'{e2:.1f} dB from the uncut kernel')
    assert err_db(num, den) < -55 and e2 < -60


# ---------------------------------------------------------------------------------------------- band layout
# The decimation matrices of make_plan's range filters, (K, Dk, passband, attenuation, kob), whose first columns are
# all zero with a margin pl beyond the lane-aligned filter length: the layout of 1.0.0's first candidates put every
# later block's nonzeros before its window (an AssertionError when ImageFormer(backend='tpu') was built). The first is
# Iowa's first level at pmax 0.7 and 0.75 (Dk 9, L 127, pl 131) on a shorter row; the others are from a scan of Dk 2
# to 32, the passbands of make_plan's 1/64 grid and 60 to 80 dB (kob 128 cuts a short row into several blocks).
EMPTY_FIRST = [(4800, 9, 44 / 64, 70.0, None), (2000, 10, 42 / 64, 70.0, 128), (1500, 7, 51 / 64, 60.0, 128),
               (3000, 15, 25 / 64, 80.0, 128), (2500, 12, 37 / 64, 70.0, 128), (4000, 22, 58 / 64, 70.0, 128)]
# filters whose margin the old pad covers (pl at most the lane-aligned filter length), whether or not column 0 is
# empty (the fourth): the layout must stay as it was. The first three are Iowa's levels at pmax 0.4.
VALID = [(11663, 5, 25 / 64, 70.0, None), (2341, 7, 25 / 64, 70.0, None), (343, 5, 25 / 64, 70.0, None),
         (6000, 6, 0.5, 65.0, None), (3000, 3, 0.8, 80.0, 128)]
# long filters at kob 128 whose old window, stride + L + pad, exceeded the kernel's two column blocks (an
# AssertionError): the window is then the nonzeros' own span, which fits (the second also has an empty column 0)
WIDE = [(1200, 2, 0.95, 80.0, 128), (5000, 31, 0.95, 70.0, 128)]


def _decimator(K, D, p, atten):
    from fastsar import ffbp2
    return np.asarray(ffbp2.LazyDecimator(K, D, p, atten)), ffbp2.decimator_fir(K, D, p, atten)[0]


def _check_layout(band, Fk, D):
    """The layout's invariants, directly: every nonzero (i, j) of Fk sits in its output block b = j // kob at padded
    row i + pl_pad, inside that block's window [b stride, b stride + win), where the block holds its float32 value;
    the window, padding and blocks within the kernels' limits. Returns the blocks [nb, win, kob]."""
    K, Ko = Fk.shape
    kob, stride, win, pl_pad, nb, Kpad = (band[k] for k in ('kob', 'stride', 'win', 'pl_pad', 'nb', 'Kpad'))
    blocks = np.asarray(band['blocks']).reshape(nb, -1, kob)
    assert blocks.shape[1] == win and nb * kob >= Ko and pl_pad % 128 == 0 and Kpad >= pl_pad + K
    i, j = np.nonzero(Fk)
    b = j // kob
    r = i + pl_pad - b * stride
    assert r.min() >= 0 and r.max() < win, (r.min(), r.max(), win)
    assert np.array_equal(blocks[b, r, j - b * kob], Fk[i, j].astype(np.float32))
    assert np.count_nonzero(blocks) == i.size                       # and nothing else
    if nb > 1:
        chunk = band.get('chunk', 128)
        assert win <= 2 * stride and Kpad % stride == 0 and win % chunk == 0 and stride % chunk == 0
        assert Kpad == stride * max(nb, -(-(pl_pad + K) // stride))            # the nb blocks, or the data's
        if Kpad == nb * stride:
            # the last window's rows past the padded row are zero: the kernels read the last column block there again
            assert not blocks[nb - 1, Kpad - (nb - 1) * stride:].any()
    else:
        assert win == Kpad
    return blocks


def _banded_product(z, band, halo=True):
    """z [n, K] times the matrix as the kernels apply the blocks: z padded with pl_pad zeros on the left to Kpad
    (pad_columns), output block b the window z_pad[b stride : b stride + win] times blocks[b] (in band_blocks2's
    layout, column block b and the first win - stride columns of the block pallas_ffbp.halo_block gives, b + 1 or for
    the last block of a row within its nb blocks the last block again; halo=False: zeros past the padded row). A
    single block (band_blocks, or nb 1) is its window."""
    from fastsar.pallas_ffbp import halo_block
    n, K = z.shape
    nb, kob, stride, win, pl_pad, Kpad = (band[k] for k in ('nb', 'kob', 'stride', 'win', 'pl_pad', 'Kpad'))
    zp = np.zeros((n, max(Kpad, (nb - 1) * stride + win)), z.dtype)
    zp[:, pl_pad:pl_pad + K] = z
    blocks = np.asarray(band['blocks']).reshape(nb, -1, kob).astype(np.float64)
    if nb == 1 or not halo or 'chunk' not in band:
        return np.concatenate([zp[:, b * stride:b * stride + win] @ blocks[b] for b in range(nb)], axis=1)
    hb = halo_block(band)
    out = []
    for b in range(nb):
        h = int(hb(b))
        w = np.concatenate([zp[:, b * stride:(b + 1) * stride], zp[:, h * stride:h * stride + win - stride]], axis=1)
        out.append(w @ blocks[b])
    return np.concatenate(out, axis=1)


@pytest.mark.parametrize('case', EMPTY_FIRST + WIDE, ids=lambda c: f'K{c[0]}-D{c[1]}-p{c[2]:.4f}-{c[3]:g}dB-kob{c[4]}')
@pytest.mark.parametrize('which', ['band_blocks2', 'band_blocks'])
def test_band_layout_covers_every_nonzero(case, which):
    """Matrices whose first columns are all zero (and the wide filters): every nonzero inside its window, and the
    banded product, applied as the kernels apply the blocks, equal to the dense product."""
    from fastsar import pallas_ffbp
    K, D, p, atten, kob = case
    Fk, fr = _decimator(K, D, p, atten)
    if case in EMPTY_FIRST:
        assert not Fk[:, 0].any() and fr['pl'] > 128 * -(-fr['L'] // 128), (fr['L'], fr['pl'])    # the case it guards
    fn = getattr(pallas_ffbp, which)
    band = fn(Fk, D, kob=kob or (256 if which == 'band_blocks' else None))
    if which == 'band_blocks2':
        assert band['nb'] > 1
        _check_layout(band, Fk, D)
    else:
        i, j = np.nonzero(Fk)
        r = i + band['pl_pad'] - (j // band['kob']) * band['stride']
        assert r.min() >= 0 and r.max() < band['win'] and band['Kpad'] >= (band['nb'] - 1) * band['stride'] + band['win']
    rng = np.random.default_rng(K)
    z = rng.standard_normal((4, K)) + 1j * rng.standard_normal((4, K))
    y = _banded_product(z, band)[:, :Fk.shape[1]]
    ref = z @ Fk.astype(np.float32).astype(np.float64)
    e = np.abs(y - ref).max() / np.abs(ref).max()
    print(f'{which} {case}: pl_pad {band["pl_pad"]} win {band["win"]} kob {band["kob"]} nb {band["nb"]} (L {fr["L"]}, pl {fr["pl"]}); '
          f'banded vs dense {e:.1e}')
    assert e < 1e-12 and not np.abs(_banded_product(z, band)[:, Fk.shape[1]:]).any()


@pytest.mark.parametrize('case', EMPTY_FIRST[:2])
def test_band_layout_window_limit_with_empty_first_columns(case, monkeypatch):
    """The window-limit fallback (a row too long for one block: narrower output blocks) on a matrix whose first
    columns are empty: the pad is the one the narrower blocks need."""
    from fastsar import pallas_ffbp
    K, D, p, atten, _ = case
    Fk, _ = _decimator(K, D, p, atten)
    monkeypatch.setattr(pallas_ffbp, 'WIN_MAX', 1)
    band = pallas_ffbp.band_blocks2(Fk, D, kob=-(-Fk.shape[1] // 128) * 128)
    assert band['nb'] > 1 and band['kob'] == 128
    _check_layout(band, Fk, D)


@pytest.mark.parametrize('case', VALID, ids=lambda c: f'K{c[0]}-D{c[1]}-p{c[2]:.4f}-{c[3]:g}dB-kob{c[4]}')
def test_band_layout_unchanged_where_it_held(case):
    """Where the old layout held every nonzero (its pad, the filter length L less column 0's first row, lane-aligned,
    covered the margin pl), band_blocks2 gives that layout: the pad and window of the rule, and the blocks that the
    invariants then fix; the padded length is the nb column blocks (or the data's), without a spare block."""
    from fastsar.pallas_ffbp import band_blocks2
    K, D, p, atten, kob = case
    Fk, fr = _decimator(K, D, p, atten)
    L = fr['L']
    pl_pad = 128 * -(-L // 128)                    # column 0's first row is 0, or the rule took 0 for an empty column
    assert fr['pl'] <= pl_pad
    band = band_blocks2(Fk, D, kob=kob)
    blocks = _check_layout(band, Fk, D)
    assert band['pl_pad'] == pl_pad
    if band['nb'] > 1:
        assert band['win'] == 128 * -(-(band['stride'] + L + pl_pad) // 128)
        assert band['Kpad'] == band['stride'] * max(band['nb'], -(-(pl_pad + K) // band['stride']))
    else:
        assert band['Kpad'] == band['win'] == band['ns'] * band['seg'] and band['win'] >= pl_pad + K
    print(f'{case}: pl_pad {band["pl_pad"]} win {band["win"]} kob {band["kob"]} nb {band["nb"]} Kpad {band["Kpad"]} '
          f'({np.count_nonzero(blocks)} nonzeros)')


def test_band_layout_too_wide_for_two_blocks():
    """A filter longer than the two column blocks the kernel reads per output block: a ValueError that says so (an
    AssertionError before), whatever the pad."""
    from fastsar.pallas_ffbp import band_blocks2
    K, D, L = 2000, 2, 300
    taps = np.kaiser(L, 8.0) * np.sinc((np.arange(L) - (L - 1) / 2) / D) / D
    Ko = K // D
    Fk = np.zeros((K, Ko))
    for j in range(Ko):
        i = D * j + np.arange(L) - L // 2
        ok = (i >= 0) & (i < K)
        Fk[i[ok], j] = taps[ok]
    with pytest.raises(ValueError, match='two column blocks'):
        band_blocks2(Fk, D, kob=128)
