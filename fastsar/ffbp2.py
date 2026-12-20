"""Factorized backprojection, second version.

The algorithm is that of `ffbp.py` (recursive division of the image into tiles;
at each level the data are re-referenced to a child tile and low-pass filtered
and decimated in frequency and in pulse index; the smallest tiles are formed by
a separable matrix product). This version differs in four ways.

  * The image is a rectangle of any size. It is padded to a whole number of
    tiles whose counts factor into the per-level splits, and cropped at the end.
  * The decimation filters can be applied as dense matrix products (suited to
    the matrix units of a TPU), as strided convolutions, or as a sum over filter
    taps (both suited to devices where a gather or a convolution is cheap).
  * The rotation phases of the first two levels are computed in float64 on the
    host. The offsets between a first-level tile and its children are hundreds
    of meters, and their range differences cannot be held to a small fraction
    of a wavelength in float32 at orbital range. Later levels' offsets are tens
    of meters, still over a thousand cycles: the device takes their linear part
    modulo one cycle from per-pulse host values (device_phases).
  * The device program takes one first-level tile at a time, so that only the
    intermediate data of that tile exist on the device.
"""
import functools
import math
import os

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from .ffbp import POLICIES, decimator, _positions, _chunk, needs_x64, C

FACTORS = (8, 7, 6, 5, 4, 3, 2)


def choose_splits(n, T, nlev):
    """Smallest padded tile count >= ceil(n / T) that is a product of `nlev` factors from FACTORS (largest first)."""
    need = -(-n // T)
    best = None

    def rec(prefix, prod):
        nonlocal best
        if len(prefix) == nlev:
            if prod >= need and (best is None or prod < best[0] or (prod == best[0] and tuple(prefix) > best[1])):
                best = (prod, tuple(prefix))
            return
        for f in FACTORS:
            if prefix and f > prefix[-1]:
                continue
            rec(prefix + [f], prod * f)

    rec([], 1)
    if best is None:
        # too few levels for this image with factors up to 8: allow larger factors (the levels' filters and tile
        # geometry take any factor; only the plans of record avoid them)
        for f in range(16, 8, -1):
            if f ** nlev >= need:
                rec_big = [f] * nlev
                while len(rec_big) and _prod(rec_big[:-1]) * (rec_big[-1] - 1) >= need and rec_big[-1] > 2:
                    rec_big[-1] -= 1
                best = (_prod(rec_big), tuple(rec_big))
        if best is None:
            raise ValueError(f'{nlev} levels cannot split {n} pixels into tiles of {T}: use more levels or a larger T')
    return best[1]


def _prod(v):
    out = 1
    for x in v:
        out *= x
    return out


class LazyDecimator:
    """The decimation matrix of ffbp.decimator, built only when an array is asked for (np.asarray, the JAX paths):
    for a long aperture it is P x P/D dense (an identity of 67 GB at 91,426 pulses when D = 1), while the C++ and
    CUDA paths need only its kernel (decimator_fir)."""

    def __init__(self, n_in, D, pass_frac, atten):
        self.args = (int(n_in), int(D), float(pass_frac), float(atten))
        n_in, D = self.args[:2]
        if D == 1:
            self.m, n_out = 0, n_in
        else:
            dw = (2.0 - 2.0 * pass_frac) * np.pi / D
            half = math.ceil((atten - 8.0) / (2.285 * dw)) / 2.0 + 1.0
            self.m = int(math.ceil(half / D))
            n_out = -(-n_in // D) + 2 * self.m
        self.shape = (n_in, n_out)

    def __array__(self, dtype=None, copy=None):
        F = decimator(*self.args)[0]
        return F if dtype is None else F.astype(dtype)

    def astype(self, dtype):
        return np.asarray(self).astype(dtype)

    @property
    def T(self):
        return np.asarray(self).T


def decimator_fir(n_in, D, pass_frac, atten=70.0):
    """The kernel form of ffbp.decimator (as fir(F, D, m) returns it) without the dense matrix: F is shift-invariant,
    each column one Kaiser-windowed sinc divided by the row sums of its inputs. Memoized: the patches of a mosaic
    share their filters, and the design (Kaiser windows by Bessel functions) cost about 20 ms per patch."""
    d, m = _decimator_fir(int(n_in), int(D), float(pass_frac), float(atten))
    return dict(d), m


@functools.lru_cache(maxsize=512)
def _decimator_fir(n_in, D, pass_frac, atten):
    dw = (2.0 - 2.0 * pass_frac) * np.pi / D
    half = math.ceil((atten - 8.0) / (2.285 * dw)) / 2.0 + 1.0
    m = int(math.ceil(half / D))
    n_out = -(-n_in // D) + 2 * m
    beta = 0.1102 * (atten - 8.7)

    def K(d):
        # the operations of ffbp.decimator in its order, so that the kernel equals its column bit for bit
        return np.where(np.abs(d) <= half, np.sinc(d / D) * (np.i0(beta * np.sqrt(np.clip(1.0 - (d / half) ** 2, 0.0, 1.0))) / np.i0(beta)), 0.0)
    j0 = n_out // 2
    cj = D * (j0 - m) + (D - 1) / 2.0
    i = np.arange(max(0, int(math.floor(cj - half))), min(n_in, int(math.ceil(cj + half)) + 1))
    v = K(i - cj)
    nzm = v != 0
    i, v = i[nzm], v[nzm]
    # row sums: the inputs' weights over every output (all within reach, since each input has full support)
    jj = np.arange(n_out)
    cen = D * (jj - m) + (D - 1) / 2.0
    near = (np.abs(cen[None, :] - i[:, None]) <= half)
    rs = np.where(near, K(i[:, None] - cen[None, :]), 0.0).sum(1)
    kern = v / rs
    lo, L = int(i[0]) - D * (j0 - m), int(i[-1] - i[0] + 1)
    pl = D * m - lo
    assert pl >= 0 and L == len(kern)
    kern.flags.writeable = False          # memoized: shared by every caller
    pr = max(D * (n_out - 1) + L - pl - n_in, 0)
    return dict(kern=kern, pl=int(pl), pr=int(pr), n_out=int(n_out), L=int(L)), m



def banded_fir(fr, D, n_in, G=128):
    """The decimation of decimator_fir's kernel (fr) as a blocked banded product: inputs in blocks of D G samples,
    outputs in blocks of G; output block b is the sum over t of input block b + t times W[t] [D G, G]. Equal to the
    dense matrix (edges included), at a cost of a few blocks per output block instead of all n_in inputs."""
    kern, pl, n_out, L = fr['kern'], fr['pl'], fr['n_out'], fr['L']
    G = max(1, min(G, n_out))
    block = D * G
    w = -(-(block - D + L) // block)
    nbo = -(-n_out // G)
    nb = nbo + w - 1
    pr = nb * block - pl - n_in
    while pr < 0:
        nb, pr = nb + 1, pr + block
    W = np.zeros((w, block, G))
    g = np.arange(G)[:, None]
    t, q = np.divmod(D * g + np.arange(L)[None, :], block)
    W[t, q, np.broadcast_to(g, t.shape)] = np.broadcast_to(kern, t.shape)
    return dict(W=W, pl=int(pl), pr=int(pr), nb=int(nb), nbo=int(nbo), block=int(block), G=int(G), w=int(w), n_out=int(n_out))


# T Q Pl, products of tile side, frequency rows and lane-padded pulses, that one call of the TPU final-stage kernel
# keeps in VMEM: 2^21 (T 32, Q 128, Pl 512) fits the v6e's scoped VMEM, 2.5 x 2^21 does not
FINAL_VMEM_TQP = 1 << 21


def dense_pulse_filter(lv):
    """Whether a level's pulse decimation is applied as its dense matrix (short apertures; one matrix product)
    rather than banded_fir (the dense matrix grows with the square of the pulse count: 2.8 GB at 74,203 pulses)."""
    return lv['P'] * lv['Po'] <= (1 << 24)

def fir(F, D, m):
    """The decimation matrix F [n_in, n_out] as one kernel: out[j] = sum_r kern[r] * xpad[D j + r],
    with xpad the input padded by pl zeros on the left and pr on the right. Exact, edges included."""
    n_in, n_out = F.shape
    j0 = n_out // 2
    nz = np.nonzero(F[:, j0])[0]
    lo, L = int(nz[0]) - D * (j0 - m), int(nz[-1] - nz[0] + 1)
    kern = F[nz[0]:nz[0] + L, j0].copy()
    pl = D * m - lo
    assert pl >= 0
    pr = max(D * (n_out - 1) + L - pl - n_in, 0)
    for j in sorted({0, 1, m, j0, n_out - m - 1, n_out - 2, n_out - 1}):
        col = np.zeros(n_in)
        for r in range(L):
            i = D * j + r - pl
            if 0 <= i < n_in:
                col[i] = kern[r]
        assert np.abs(col - F[:, j]).max() < 1e-12, (j, np.abs(col - F[:, j]).max())
    return dict(kern=kern, pl=int(pl), pr=int(pr), n_out=int(n_out), L=int(L))


# The factorized former's default plan (ImageFormer(pmax='auto')): the passband fraction of the decimation filters
# for each device class (api._device_class), with the filters at _PLAN_ATTEN dB. A class not in the table takes
# _COMMON_PLAN. Where a class's passband is wider than _BASE_PLAN, a former with an aperture weight (a mosaic's
# patches), and one whose plan at that passband would decimate the pulses less in all than _BASE_PLAN's (the product
# of the levels' pulse decimations: a level's pulse filter longer than its axis), takes _BASE_PLAN.
# 1.0 keeps 0.5.0's plan on every class: a wider passband was faster on the record scenes at their grids but slower
# on other spotlights and grids (docs/precision.md, the default plan). A 1.x minor release may change a class's entry
# for speed where no record image loses more than 0.5 dB (docs/versioning.md). pmax=<number> pins the plan on every
# device (0.4 gives 0.5.0's images).
_DEFAULT_PLANS = {
    'cpu-x86_64': 0.4,
    'cpu-arm64': 0.4,
    'cuda-8.0': 0.4,          # A100
    'cuda-8.9': 0.4,          # L4
    'cuda-9.0': 0.4,          # H100
    'tpu-v5e': 0.4,
    'tpu-v6e': 0.4,
}
_COMMON_PLAN = 0.4
_BASE_PLAN = 0.4              # 0.5.0's plan: aperture-weighted formers and the guard on the pulse decimation (above)
_PLAN_ATTEN = 70.0            # dB: the attenuation of every plan ImageFormer takes (make_plan's default)


def make_plan(col, nx, ny, spx, spy, T=32, nlev=3, pmax=0.4, atten=70.0, splits=None, e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0),
              pulse=None):
    """Tile grid, decimation factors and filters for an nx x ny image with pixel spacings spx, spy in the
    plane spanned by the orthonormal vectors e1, e2 (the ground plane by default), centered on the origin of
    the collection's coordinates. Depends on the imaging mode only.
    pulse: each level's pulse decimation and passband, [(Dp, pass_p)], in place of those this antenna path gives:
    the levels' of the plan of the same aperture before zero pulses were added around it (pulse_plan; ImageFormer's
    padded=), so that both plans cut the aperture into the same subapertures with the same filters."""
    e1, e2 = np.asarray(e1, np.float64), np.asarray(e2, np.float64)
    sxs = choose_splits(nx, T, nlev) if splits is None else tuple(s[0] for s in splits)
    sys_ = choose_splits(ny, T, nlev) if splits is None else tuple(s[1] for s in splits)
    Nx, Ny = T * int(np.prod(sxs)), T * int(np.prod(sys_))
    ox, oy = (Nx - nx) // 2, (Ny - ny) // 2
    ant, f0, df, K, P = col.ant.astype(np.float64), float(col.fmin), float(col.df), col.K, col.Np
    ref = np.zeros((1, 3))
    i0 = np.zeros((1, 2))
    cx, cy = Nx, Ny
    out = dict(levels=[], T=T, nx=nx, ny=ny, Nx=Nx, Ny=Ny, ox=ox, oy=oy, spx=spx, spy=spy, split=list(zip(sxs, sys_)), e1=e1, e2=e2)
    for n, (sx, sy) in enumerate(zip(sxs, sys_)):
        cx, cy = cx // sx, cy // sy
        gi, gj = np.meshgrid(np.arange(sx) * cx, np.arange(sy) * cy, indexing='ij')
        ci0 = i0[:, None, :] + np.stack([gi.ravel(), gj.ravel()], axis=1)[None, :, :]          # [B, C, 2]
        cen = (((ci0[..., 0] + (cx - 1) / 2.0 - ox - nx / 2.0) * spx)[..., None] * e1 +
               ((ci0[..., 1] + (cy - 1) / 2.0 - oy - ny / 2.0) * spy)[..., None] * e2)          # [B, C, 3]
        # half extents of a child tile in slant range and in range change per pulse step, over its corners
        u = ant / np.linalg.norm(ant, axis=1)[:, None]
        u1, u2 = u @ e1, u @ e2
        hx, hy = 0.5 * cx * spx, 0.5 * cy * spy
        rk = hx * np.abs(u1).max() + hy * np.abs(u2).max()
        dop = hx * np.abs(np.diff(u1)).max() + hy * np.abs(np.diff(u2)).max()
        Dk = max(1, int(pmax * (C / (2.0 * df) / 2.0) / rk))
        Dp = max(1, int(pmax / (2.0 * (2.0 * (f0 + K * df) / C) * dop)))
        # passband edges rounded up to 1/64 of the output Nyquist rate (a little more band kept), so that patches of
        # a mosaic with nearly equal geometry get identical filters and share one compiled JAX program
        pass_k = math.ceil(64 * rk / (C / (2.0 * df * Dk) / 2.0)) / 64
        pass_p = math.ceil(64 * 2.0 * (2.0 * (f0 + K * df) / C) * dop * Dp) / 64
        if pulse is not None:
            Dp, pass_p = int(pulse[n][0]), float(pulse[n][1])
        Fk, Fp = LazyDecimator(K, Dk, min(pass_k, 0.95), atten), LazyDecimator(P, Dp, min(pass_p, 0.95), atten)
        mk, mp = Fk.m, Fp.m
        # an axis shorter than its decimation kernel (late levels of small or wide-angle collections) is not decimated
        if Dk > 1 and Fk.shape[0] < 2 * mk * Dk + Dk:
            Dk, pass_k = 1, rk / (C / (2.0 * df) / 2.0)
            Fk, mk = LazyDecimator(K, 1, 0.95, atten), 0
        if Dp > 1 and Fp.shape[0] < 2 * mp * Dp + Dp:
            Dp, pass_p = 1, 2.0 * (2.0 * (f0 + K * df) / C) * dop
            Fp, mp = LazyDecimator(P, 1, 0.95, atten), 0
        pidx = Dp * (np.arange(Fp.shape[1]) - mp) + (Dp - 1) / 2.0
        # each child's offset from its parent's center in half steps of the child grid (integers):
        # d = nd[:, 0] step[0] / 2 e1 + nd[:, 1] step[1] / 2 e2
        nd = np.stack([2 * (gi.ravel() // cx) - (sx - 1), 2 * (gj.ravel() // cy) - (sy - 1)], 1).astype(np.int32)
        out['levels'].append(dict(sx=sx, sy=sy, C=sx * sy, Dk=Dk, Dp=Dp, Fk=Fk, Fp=Fp, K=K, P=P, Ko=Fk.shape[1], Po=Fp.shape[1],
                                  fir_k=decimator_fir(K, Dk, Fk.args[2], atten)[0] if Dk > 1 else None,
                                  fir_p=decimator_fir(P, Dp, Fp.args[2], atten)[0] if Dp > 1 else None,
                                  f0=f0, df=df, ref=ref, d=cen[0] - ref[0], cen=cen, pidx=pidx, nd=nd,
                                  step=(cx * spx, cy * spy), pass_k=float(pass_k), pass_p=float(pass_p)))
        ant = _positions(ant, pidx)
        f0, df, K, P = f0 + ((Dk - 1) / 2.0 - mk * Dk) * df, df * Dk, Fk.shape[1], Fp.shape[1]
        ref, i0 = cen.reshape(-1, 3), ci0.reshape(-1, 2)
    assert (cx, cy) == (T, T)
    out['final'] = dict(cen=ref, f0=f0, df=df, K=K, P=P, fc=f0 + (K - 1) / 2.0 * df)
    return out


def pulse_plan(plan):
    """A plan's pulse decimations and passbands by level, [(Dp, pass_p)], and the product of the decimations: the
    pulses of the input that one final subaperture spans. make_plan's pulse= lays another plan out the same way."""
    return [(lv['Dp'], lv['pass_p']) for lv in plan['levels']], _prod(lv['Dp'] for lv in plan['levels'])


def plan_signature(plan):
    """Everything of a plan that the JAX program (make_ffbp) takes as a compile-time constant, as a hashable tuple:
    two plans with equal signatures can share one compiled program, with their own runtime arrays."""
    def r(x):
        return float(np.float64(x))
    lv = []
    for l in plan['levels']:
        fk = l['fir_k'] and (l['fir_k']['L'], l['fir_k']['pl'], l['fir_k']['pr'], l['fir_k']['n_out'])
        fp = l['fir_p'] and (l['fir_p']['L'], l['fir_p']['pl'], l['fir_p']['pr'], l['fir_p']['n_out'])
        lv.append((l['sx'], l['sy'], l['C'], l['Dk'], l['Dp'], l['K'], l['P'], l['Ko'], l['Po'], r(l['f0']), r(l['df']),
                   fk, fp, l['Fk'].args, l['Fp'].args, r(l['pass_k']), r(l['pass_p'])))
    f = plan['final']
    return (tuple(lv), (f['P'], f['K'], r(f['f0']), r(f['df']), r(f['fc'])), plan['T'], plan['nx'], plan['ny'],
            plan['Nx'], plan['Ny'], plan['ox'], plan['oy'], r(plan['spx']), r(plan['spy']),
            tuple(map(r, plan['e1'])), tuple(map(r, plan['e2'])))


def final_phase_error(ant, fmax, nx, ny, spx, spy, e1, e2, T):
    """Predicted image error (dB, relative to exact backprojection) from the final stage's plane-wave model on
    T x T tiles: the peak phase it leaves out (exact range offset of a pixel from its tile center minus the linear
    term and the aperture-mean curvature, over pulses, tile corners and a 3 x 3 sample of tiles across the image)
    mapped by 20 log10(phase) - 14 dB, which matches measured errors to about 2 dB from 1 km to orbital range."""
    ant, e1, e2 = np.asarray(ant, np.float64), np.asarray(e1, np.float64), np.asarray(e2, np.float64)
    a = ant[::max(1, len(ant) // 2048)]
    hx, hy = 0.5 * T * spx, 0.5 * T * spy
    worst = 1e-30
    for fx in (-0.5, 0.0, 0.5):
        for fy in (-0.5, 0.0, 0.5):
            c = fx * max(0.0, nx * spx - 2 * hx) * e1 + fy * max(0.0, ny * spy - 2 * hy) * e2
            w = a - c
            r = np.linalg.norm(w, axis=1)
            u = w / r[:, None]
            for sx in np.linspace(-1, 1, 5):
                for sy in np.linspace(-1, 1, 5):
                    d = sx * hx * e1 + sy * hy * e2
                    ud = u @ d
                    res = np.linalg.norm(w - d, axis=1) - r + ud - (d @ d - ud * ud).mean() / (2 * r.mean())
                    worst = max(worst, float(np.abs(res - res.mean()).max()))
    return 20.0 * np.log10(4 * np.pi * fmax / C * worst) - 14.0


def choose_T(ant, fmax, nx, ny, spx, spy, e1, e2, target_db=-40.0, choices=(32, 16)):
    """Largest final tile size whose predicted final-stage error meets target_db (the smallest choice otherwise),
    with the predicted error."""
    for T in choices:
        err = final_phase_error(ant, fmax, nx, ny, spx, spy, e1, e2, T)
        if err <= target_db:
            return T, err
    return choices[-1], err


HOST_LEVELS = 2          # levels whose rotation phases are computed in float64 on the host


def collection_arrays(plan, ant, ref=None):
    """Per-collection host work in float64: the antenna path on each level's pulse grid, and for the first
    HOST_LEVELS levels the rotation phase of every child at band center (wrapped to a cycle) and its slope
    in cycles per frequency sample. ref [P]: the range each pulse's samples are referenced to (one way), when it
    is not the antenna's distance to the origin (a bistatic collection's half path, a vendor's reference point);
    the first level's rotation then starts from it, at no extra cost.
    The later levels, whose phases the device computes (device_phases in make_ffbp), get lin [2, P]: the phase at
    band center, in cycles wrapped to one, of a range change of half a child step along e1 and along e2 seen in the
    direction of each pulse, k0c (step / 2) (e . u), so that the device takes the large linear part of every
    child's rotation as an integer combination of the two (nd), exact to float32's rounding of a cycle."""
    ant = np.asarray(ant, np.float64)
    out = dict(levels=[])
    e1, e2 = np.asarray(plan['e1'], np.float64), np.asarray(plan['e2'], np.float64)
    for i, lv in enumerate(plan['levels']):
        r0 = np.linalg.norm(ant, axis=1)
        e = dict(u=ant / r0[:, None], r0=r0)
        if i >= HOST_LEVELS:
            k0c = 2.0 * (lv['f0'] + (lv['K'] - 1) / 2.0 * lv['df']) / C
            lin = np.stack([0.5 * lv['step'][0] * k0c * (e['u'] @ e1), 0.5 * lv['step'][1] * k0c * (e['u'] @ e2)])
            e['lin'] = lin - np.round(lin)
        if i < HOST_LEVELS:
            kc = (lv['K'] - 1) / 2.0
            B, Cn = lv['ref'].shape[0], lv['C']
            c0 = np.empty((B, Cn, lv['P']), np.float32)
            sl = np.empty((B, Cn, lv['P']), np.float32)
            for b in range(B):
                base = np.linalg.norm(lv['ref'][b][None, :] - ant, axis=1)                       # [P]
                if i == 0 and ref is not None:
                    base = np.asarray(ref, np.float64)
                ddr = np.linalg.norm(lv['cen'][b][:, None, :] - ant[None, :, :], axis=2) - base[None, :]
                cyc = (2.0 * (lv['f0'] + kc * lv['df']) / C) * ddr
                c0[b] = cyc - np.round(cyc)
                sl[b] = (2.0 * lv['df'] / C) * ddr
            e['c0'], e['slope'] = c0, sl
        out['levels'].append(e)
        ant = _positions(ant, lv['pidx'])
    r0 = np.linalg.norm(ant, axis=1)
    out['final'] = dict(u=ant / r0[:, None], r0=r0)
    return out


def static_arrays(policy, plan, filt='dense'):
    """Device arrays that depend on the imaging mode only: the decimation filters and the tile geometry."""
    p = POLICIES[policy]
    mm = jnp.dtype(p['mm'])
    h = np.float64 if p['ew'] == 'float64' else np.float32

    def dev(x):
        return jnp.asarray(np.asarray(x).astype(h))

    lv = []
    for i, l in enumerate(plan['levels']):
        e = {}
        if filt in ('pallas', 'pallas2'):
            if l['Dp'] > 1 and dense_pulse_filter(l):
                e['Fp'] = dev(l['Fp']).astype(mm)
            elif l['Dp'] > 1:
                e['Wp'] = dev(banded_fir(l['fir_p'], l['Dp'], l['P'])['W']).astype(mm)
        elif filt == 'dense':
            if l['Dk'] > 1:
                e['Fk'] = dev(l['Fk']).astype(mm)
            if l['Dp'] > 1:
                e['Fp'] = dev(l['Fp']).astype(mm)
        else:
            if l['Dk'] > 1:
                e['kk'] = dev(l['fir_k']['kern']).astype(mm)
            if l['Dp'] > 1:
                e['kp'] = dev(l['fir_p']['kern']).astype(mm)
        if i >= HOST_LEVELS:
            e.update(ref=dev(l['ref']), d=dev(l['d']), nd=dev(l['nd']))
        lv.append(e)
    return dict(levels=lv, final=dict(cen=dev(plan['final']['cen'])))


def device_arrays(policy, plan, coll, static):
    """Add the per-collection arrays (from `collection_arrays`) to the static ones."""
    h = np.float64 if POLICIES[policy]['ew'] == 'float64' else np.float32

    def host(x):
        return np.asarray(x).astype(h)

    # the per-collection arrays in one transfer (one device_put of the tree, not one per array)
    up = dict(levels=[dict(c0=host(c['c0']), slope=host(c['slope'])) if i < HOST_LEVELS else
                      dict(u=host(c['u']), r0=host(c['r0']), lin=host(c['lin']))
                      for i, c in enumerate(coll['levels'])],
              final=dict(u=host(coll['final']['u']), r0=host(coll['final']['r0'])))
    up = jax.device_put(up)
    lv = [dict(e, **u) for e, u in zip(static['levels'], up['levels'])]
    return dict(levels=lv, final=dict(static['final'], **up['final']))


UPLOAD_ROWS = 4096       # pulses per block when prepare uploads a host history to a TPU
UPLOAD_INFLIGHT = 1      # blocks of each plane handed to the device and not yet arrived while the host fills the next
                         # (prepare): the device then holds at most UPLOAD_INFLIGHT + 2 blocks of each plane beside the
                         # planes (2.9 blocks measured on a v5e and a v6e, against 2.3 and 3.9 without the wait)
UPLOAD_MIN_BYTES = 1 << 30   # prepare uploads block-wise only above this many bytes per plane: the stall it avoids was
                             # seen on 5 GB planes, and the blocks cost a stripmap mosaic of small patches 7 percent


@functools.partial(jax.jit, donate_argnums=0)
def _put_rows(dst, blk, i, j=0):
    return lax.dynamic_update_slice(dst, blk.astype(dst.dtype), (i, j))


def _blocked_upload():
    return jax.devices()[0].platform == 'tpu'


def _peak_of(re, im, exact):
    """The largest np.abs of the samples re + j im (two real arrays of one block), the same value np.abs gives:
    their squared magnitudes locate the candidates and np.abs is taken of those alone; exact() where the squares
    leave the range in which they rank the magnitudes (zero, tiny, beyond the type's range, or not finite)."""
    m2 = np.multiply(re, re)
    m2 += im * im
    mx = m2.max()
    if not 1e-30 < mx < 1e30:
        return exact()
    near = m2 >= mx * (1.0 - 1e-5)
    c = re[near] + 1j * im[near].astype(np.result_type(im.dtype, np.complex64))
    return np.abs(c).max()


def host_peak(S):
    """float(np.abs(S).max()) of a host history, the same value, from row blocks on all cores (np.abs of every
    sample on one core took about 2 s per GB)."""
    from .patches import _rows
    P, K = S.shape
    chunk = int(max(1, min(256, (1 << 19) // int(K))))
    peaks = np.zeros(-(-P // chunk))

    def blk(sl):
        x = S[sl]
        peaks[sl.start // chunk] = _peak_of(x.real, x.imag, lambda: np.abs(x).max())
    _rows(blk, P, chunk=chunk)
    return float(peaks.max())


def host_planes(S, scale, h=np.float32):
    """(S.real / scale).astype(h) and (S.imag / scale).astype(h), the same values, from row blocks on all cores for a
    complex64 history and float32 planes (else as written)."""
    if S.dtype != np.complex64 or h is not np.float32:
        return (S.real / scale).astype(h), (S.imag / scale).astype(h)
    from .patches import _rows
    P, K = S.shape
    re, im = np.empty(S.shape, np.float32), np.empty(S.shape, np.float32)

    def blk(sl):
        x = S[sl]
        np.divide(x.real, scale, out=re[sl])
        np.divide(x.imag, scale, out=im[sl])
    _rows(blk, P, chunk=int(max(1, min(256, (1 << 19) // int(K)))))
    return re, im


def prepare(policy, S, layout=None):
    """Phase history [P, K] -> real and imaginary planes in the element-wise type, scaled to unit peak, and the scale.

    On a TPU the planes are uploaded in blocks of UPLOAD_ROWS pulses into planes allocated on the device: the upload of
    a whole 5 GB plane took 26 s in every call of a process on a v6e (1 s for a block-wise one; the 2024 Capella
    spotlight), against 0.9 s for the same upload from an array allocated once. The planes are the same either way.
    With layout (form.layout: front, Pp, left, Kpad) the blocks go straight into the float32 planes padded for the
    first-level kernel, which form.pad then passes unchanged: padding uploaded planes held both copies at once, 1.5
    times the history (34 GB for a 22 GB Capella spotlight on a 32 GB v6e). The padded planes are those of form.pad."""
    p = POLICIES[policy]
    h = np.float64 if p['ew'] == 'float64' else np.float32
    scale = host_peak(S) or 1.0                    # an all-zero history: zero planes, not 0/0
    P = S.shape[0]
    if not _blocked_upload() or P <= UPLOAD_ROWS or S.shape[0] * S.shape[1] * np.dtype(h).itemsize < UPLOAD_MIN_BYTES:
        re, im = host_planes(S, scale, h)
        return jnp.asarray(re).astype(p['ew']), jnp.asarray(im).astype(p['ew']), scale
    if layout is not None:
        shape, i0, j0 = (layout['Pp'], layout['Kpad']), layout['front'], layout['left']
        hre, him = jnp.zeros(shape, jnp.float32), jnp.zeros(shape, jnp.float32)
        ew = jnp.dtype(p['ew'])
        cast = (lambda x: x) if ew == jnp.float32 else (lambda x: jnp.asarray(x).astype(ew))   # the values form.pad gets
    else:
        hre, him, i0, j0, cast = jnp.zeros(S.shape, h), jnp.zeros(S.shape, h), 0, 0, (lambda x: x)
    # the host fills blocks faster than they cross to the device, which holds every block it has been handed until it is
    # written into the planes: the host waits for a block's arrival once UPLOAD_INFLIGHT later ones are on their way
    # (without the wait the blocks held grew with the host's speed: 2.3 blocks of each plane on a v5e, 3.9 on a v6e);
    # the planes are the same
    pending = []
    for i in range(0, P, UPLOAD_ROWS):
        bre, bim = host_planes(S[i:i + UPLOAD_ROWS], scale, h)
        dre, dim = jax.device_put(bre), jax.device_put(bim)
        hre = _put_rows(hre, cast(dre), i0 + i, j0)
        him = _put_rows(him, cast(dim), i0 + i, j0)
        pending.append((dre, dim))
        del bre, bim, dre, dim
        if len(pending) > UPLOAD_INFLIGHT:
            jax.block_until_ready(pending.pop(0))
    del pending
    if layout is not None:
        return hre, him, scale
    return hre.astype(p['ew']), him.astype(p['ew']), scale


@functools.lru_cache(maxsize=4)
def _band2_host(args, fmax, limits):
    from .pallas_ffbp import band_blocks2
    b = band_blocks2(np.asarray(LazyDecimator(*args)), args[1], fmax=fmax)
    return dict(b, blocks=np.asarray(b['blocks']))


def tpu_band(lv, fmax=None, blocks=True):
    """pallas_ffbp.band_blocks2 of a level's range decimation matrix lv['Fk'] (fmax its segment cap), memoized by the
    matrix: the dense matrix of a long range line takes seconds to build, and ImageFormer's memory model
    (memory.tpu_need) takes the layout before make_ffbp does. blocks=False leaves the blocks out."""
    from . import pallas_ffbp
    b = _band2_host(tuple(lv['Fk'].args), int(fmax) if fmax else None, (pallas_ffbp.WIN_MAX, pallas_ffbp.SEG_MAX))
    return dict(b, blocks=jnp.asarray(b['blocks'])) if blocks else {k: v for k, v in b.items() if k != 'blocks'}


def _fuse_p(lv, band, nc, gen=3):
    """Whether the TPU level kernel fuses a level's pulse decimation for nc children per call (make_ffbp's
    fuse_p_for on a TPU)."""
    Po_pad = 8 * -(-lv['Po'] // 8)
    return (gen >= 3 and lv['Dp'] > 1 and Po_pad * band['kob'] * nc * 16 <= 40 << 20 and dense_pulse_filter(lv))


def _capped(pb, band, win_cap):
    """The TPU level kernel's pulse block halved, down to 8 pulses, until a block of pulses by the band window holds
    at most win_cap samples (make_ffbp's capped)."""
    while win_cap and pb > 8 and pb * band.get('seg', band['win']) > win_cap:
        pb //= 2
    return pb


def tpu_level(lv, nc, pallas_pb=256, win_cap=None, seg_cap=None, gen=3):
    """A level of make_ffbp's TPU program as its level kernel takes it for nc children per call (children and
    children_batch): dict(band: the range band (tpu_band, without blocks), pb: the pulse block, fuse_p: the pulse
    decimation fused into the kernel, Pp: the kernel's rows), or None where the level has no range decimation."""
    if lv['Dk'] <= 1:
        return None
    band = tpu_band(lv, seg_cap, blocks=False)
    pb = _pulse_block(lv['P'], pallas_pb)
    fuse = _fuse_p(lv, band, nc, gen)
    if fuse:
        pb = 128 * -(-pb // 128)
    pb = _capped(pb, band, win_cap)
    return dict(band=band, pb=pb, fuse_p=fuse and pb % 128 == 0, Pp=-(-lv['P'] // pb) * pb)


def tpu_first_level(plan, ng, pallas_pb=256, pallas_nc=8, win_cap=None, seg_cap=None, gen=3):
    """The first level of make_ffbp's TPU program (filt 'pallas2') for groups of ng first-level children (make_ffbp's
    pallas_ng): dict(band: its range band (tpu_band, without blocks), ng: the group, nc: children per kernel call, pb:
    the pulse block, fuse_p, front: zero rows before the pulses, rows: the rows of the history on the device, out: the
    rows of the kernel's output (more than rows where a banded pulse filter's blocks run past the last pulse), banded:
    the pulse filter is banded_fir's, front and out its padding); None
    where the first level has no range decimation. make_ffbp lays its first level out from this."""
    lv = plan['levels'][0]
    if lv['Dk'] <= 1:
        return None
    band = tpu_band(lv, seg_cap, blocks=False)
    G, P = lv['C'], lv['P']
    g = min(max(1, int(ng)), G)
    while G % g:
        g -= 1
    nc = min(pallas_nc, g if g > 1 else 1)
    pb = _pulse_block(P, pallas_pb)
    fuse = _fuse_p(lv, band, nc, gen)
    if fuse:
        pb = 128 * -(-pb // 128)
    pb = _capped(pb, band, win_cap)
    out = rows = -(-P // pb) * pb
    front = 0
    banded = lv['Dp'] > 1 and not dense_pulse_filter(lv) and not fuse
    if banded:
        # banded pulse filter: the filter's leading zeros go in front of the pulses and its blocks fit the rows.
        # Those blocks (128 outputs of Dp pulses each) run to nb blocks, past the last pulse by up to two blocks:
        # 135,168 rows for 75,440 pulses at Dp 264. The history holds the rows to the last pulse's block, and the
        # kernel writes the zero rows after it: rows of zeros on the device were 0.8 of the history there
        b0 = banded_fir(lv['fir_p'], lv['Dp'], P)
        front = b0['pl']
        out = -(-max(P + front, b0['nb'] * b0['block']) // pb) * pb
        rows = -(-(P + front) // pb) * pb if gen >= 3 else out
    return dict(band=band, ng=g, nc=nc, pb=pb, fuse_p=fuse and pb % 128 == 0, banded=banded, front=front, rows=rows,
                out=out)


def _pulse_block(P, pb_max):
    """Pulse block for the fused level kernel: the largest of pb_max, 128, 64, 32 that pads the pulse count by
    less than 10 percent, else the one that pads least."""
    cands = [pb for pb in (pb_max, 256, 128, 64, 32) if pb <= pb_max]
    for pb in cands:
        if (-(-P // pb) * pb - P) / P < 0.1:
            return pb
    return min(cands, key=lambda pb: -(-P // pb) * pb)


def make_ffbp(policy, plan, filt='dense', budget=1 << 26, trig='split', pallas_pb=128, pallas_chunk=512, pallas_nc=8, pallas_ng=8, pallas_final=2, pallas_gen=3, pallas_win_cap=None,
              pallas_seg_cap=None):
    """Build form(hre, him, arrays) -> (re, im), each [nx, ny] float32 (float64 for the fp64 policy).

    filt: 'dense' (matrix product with the decimation matrix), 'conv' (strided convolution with its kernel),
    or 'taps' (sum over kernel taps of strided slices).
    trig: 'direct' evaluates one sine and cosine per sample of a phase ramp; 'split' builds the ramp as the
    product of a coarse and a fine table, which needs about 2 sqrt(n) of them per ramp of n samples.
    pallas_win_cap: None, or the most samples (pulses by band window) in a pulse block of the TPU level kernel; the
    pulse block is halved until it holds no more (ImageFormer sets it when a kernel runs out of vector memory).
    pallas_seg_cap: None, or the most samples of the range decimation matrix that the TPU level kernel multiplies in one
    grid step of a band of one output block (pallas_ffbp.band_blocks2's fmax: the row cut into more segments;
    ImageFormer sets it when a kernel runs out of vector memory at the smallest pulse blocks).
    """
    p = POLICIES[policy]
    ew, mm, prec = jnp.dtype(p['ew']), jnp.dtype(p['mm']), p['prec']
    f = jnp.float64 if p['ew'] == 'float64' else jnp.float32
    T, levels = plan['T'], plan['levels']
    L = len(levels)
    lv0_pad = {}             # first-level rows on a TPU with a banded pulse filter (front, Pp), set with form.pad below
    two_pi = 2.0 * math.pi
    npass = 1 if p['prec'] is None else 3            # the fused kernel: one bfloat16 pass or the three-pass split
    if filt in ('pallas', 'pallas2') and p['prec'] == lax.Precision.HIGHEST:
        raise ValueError('the fused kernels implement one- and three-pass products only; the six-pass (highest) setting was not built, '
                         'since three passes reproduce it to within 0.3 dB (use filt=dense for six passes)')
    bands = {}
    on_tpu = jax.devices()[0].platform == 'tpu' or bool(os.environ.get('FFBP_FORCE_TPU_KERNELS'))   # the latter for interpret-mode tests
    if filt == 'pallas':
        if on_tpu:
            from .pallas_ffbp import band_blocks
        else:
            from .pallas_ffbp_gpu import band_blocks_gpu as band_blocks
        for l in levels:
            if l['Dk'] > 1:
                bands[(l['P'], l['K'], l['Dk'])] = band_blocks(np.asarray(l['Fk']), l['Dk'])
    if filt == 'pallas2':
        if on_tpu:
            from .pallas_ffbp import band_blocks2
        else:
            from .pallas_ffbp_gpu import band_blocks_gpu as band_blocks2
        for l in levels:
            if l['Dk'] > 1:
                bands[(l['P'], l['K'], l['Dk'])] = (tpu_band(l, pallas_seg_cap) if on_tpu else
                                                    band_blocks2(np.asarray(l['Fk']), l['Dk']))

    def mmul(a, b):
        return jnp.matmul(a.astype(mm), b, precision=prec, preferred_element_type=f)

    def fir_last(x, kern, fr, D):
        """x [..., n_in] filtered and decimated along the last axis."""
        n_out, Lk = fr['n_out'], fr['L']
        if filt == 'conv':
            lead = x.shape[:-1]
            xi = x.reshape((-1, 1, 1, x.shape[-1])).astype(mm)
            y = lax.conv_general_dilated(xi, kern.reshape(1, 1, 1, Lk), (1, D), ((0, 0), (fr['pl'], fr['pr'])),
                                         precision=prec, preferred_element_type=f)
            return y[:, 0, 0, :n_out].reshape(lead + (n_out,))
        xp = jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(fr['pl'], fr['pr'])]).astype(f)
        kf = kern.astype(f)
        y = kf[0] * xp[..., 0:D * (n_out - 1) + 1:D]
        for r in range(1, Lk):
            y = y + kf[r] * xp[..., r:r + D * (n_out - 1) + 1:D]
        return y

    def dec_k(x, la, lv):
        """x [N, P, K] -> [N, P, Ko]."""
        if lv['Dk'] == 1:
            return x.astype(f)
        if filt == 'dense':
            return mmul(x, la['Fk'])
        return fir_last(x, la['kk'], lv['fir_k'], lv['Dk'])

    def dec_p(y, la, lv):
        """y [N, P, Ko] -> [N, Po, Ko]."""
        if lv['Dp'] == 1:
            return y.astype(f)
        if 'Wp' in la:                                       # long apertures: banded
            b = banded_fir(lv['fir_p'], lv['Dp'], lv['P'])
            N, Ko = y.shape[0], y.shape[2]
            xb = jnp.pad(y.astype(mm), ((0, 0), (b['pl'], b['pr']), (0, 0))).reshape(N, b['nb'], b['block'], Ko)
            z = None
            for t in range(b['w']):
                zt = jnp.einsum('nbqk,qg->nbgk', xb[:, t:t + b['nbo']], la['Wp'][t], precision=prec, preferred_element_type=f)
                z = zt if z is None else z + zt
            return z.reshape(N, b['nbo'] * b['G'], Ko)[:, :b['n_out']]
        if filt in ('dense', 'pallas', 'pallas2'):
            return jnp.swapaxes(mmul(jnp.swapaxes(y, 1, 2), la['Fp']), 1, 2)
        if filt == 'conv':
            fr = lv['fir_p']
            yi = y[:, None].astype(mm)                                                        # [N, 1, P, Ko]
            z = lax.conv_general_dilated(yi, la['kp'].reshape(1, 1, fr['L'], 1), (lv['Dp'], 1), ((fr['pl'], fr['pr']), (0, 0)),
                                         precision=prec, preferred_element_type=f)
            return z[:, 0, :fr['n_out'], :]
        return jnp.swapaxes(fir_last(jnp.swapaxes(y, 1, 2), la['kp'], lv['fir_p'], lv['Dp']), 1, 2)

    def dec_p_rows(y4, la, lv, Ko):
        """Banded pulse decimation of kernel output y4 [Np, nc, Pp, Kq] whose rows already start with the filter's
        pl leading zeros (lv['front']) and run to at least nb blocks: -> [Np, nc, Po, Ko]."""
        b = banded_fir(lv['fir_p'], lv['Dp'], lv['P'])
        Np, nc, Pp, Kq = y4.shape
        assert lv['front'] == b['pl'] and Pp >= b['nb'] * b['block'], (lv['front'], b['pl'], Pp, b['nb'] * b['block'])
        x = y4.reshape(Np * nc, Pp, Kq)
        z = None
        for t in range(b['w']):
            xt = lax.slice_in_dim(x, t * b['block'], (t + b['nbo']) * b['block'], axis=1).reshape(Np * nc, b['nbo'], b['block'], Kq)
            zt = jnp.einsum('nbqk,qg->nbgk', xt.astype(mm), la['Wp'][t], precision=prec, preferred_element_type=f)
            z = zt if z is None else z + zt
        return z.reshape(Np * nc, b['nbo'] * b['G'], Kq)[:, :b['n_out'], :Ko].reshape(Np, nc, b['n_out'], Ko)

    def ramp(c0, sl, n, center):
        """cos and sin of 2 pi (c0 + (k - center) sl) for k = 0 .. n - 1; c0 and sl of one shape, result [..., n]."""
        if trig == 'direct':
            kk = jnp.arange(n, dtype=jnp.int32).astype(f) - float(center)
            cyc = c0[..., None] + kk * sl[..., None]
            ang = (cyc - jnp.round(cyc)) * two_pi
            return jnp.cos(ang).astype(ew), jnp.sin(ang).astype(ew)
        Bq = int(math.ceil(math.sqrt(n)))
        nh = -(-n // Bq)
        kh = jnp.arange(nh, dtype=jnp.int32).astype(f) * float(Bq) - float(center)
        ch = c0[..., None] + kh * sl[..., None]
        ah = (ch - jnp.round(ch)) * two_pi
        cl = jnp.arange(Bq, dtype=jnp.int32).astype(f) * sl[..., None]
        al = (cl - jnp.round(cl)) * two_pi
        chh, shh, cll, sll = jnp.cos(ah), jnp.sin(ah), jnp.cos(al), jnp.sin(al)
        lead = c0.shape
        cs = (chh[..., :, None] * cll[..., None, :] - shh[..., :, None] * sll[..., None, :]).reshape(lead + (nh * Bq,))[..., :n]
        sn = (chh[..., :, None] * sll[..., None, :] + shh[..., :, None] * cll[..., None, :]).reshape(lead + (nh * Bq,))[..., :n]
        return cs.astype(ew), sn.astype(ew)

    def rotate(pre, pim, c0, sl, K):
        """Data [P', K] times exp(j 2 pi (c0 + (k - kc) slope)) for each of the children: -> [2 cb, P', K]."""
        cs, sn = ramp(c0, sl, K, (K - 1) / 2.0)
        return jnp.concatenate([pre[None] * cs - pim[None] * sn, pre[None] * sn + pim[None] * cs], axis=0)

    def device_phases(la, refb, lv):
        """Band-center phase (cycles, wrapped) and slope of every child of the parent at refb, in the working type.

        A child at offset d from the parent, seen from the antenna at r0 u, changes the range by
        ddr = |w + d| - |w| (w = refb - r0 u), which is R - s with s = d . u (tens of meters) and R of the order
        of |d| |refb| / r0. Its phase k0c ddr runs to over a thousand cycles, of which float32 keeps about 1e-4
        cycle: 6e-4 rad rms, enough to leave a 2023 Umbra spotlight's image 60 dB from the float64 formers'.
        The device therefore takes k0c s modulo one from lin (host float64, collection_arrays) and the children's
        integer offsets nd, and computes only R, from R (2 |w| - 2 s + R) = |d|^2 - s^2 + 2 d . refb + 2 s (|w| - r0),
        whose terms carry no cancellation that float32 cannot hold."""
        k0c = float(2.0 * (lv['f0'] + (lv['K'] - 1) / 2.0 * lv['df']) / C)
        k1 = float(2.0 * lv['df'] / C)
        u, r0, d, lin, nd = la['u'], la['r0'], la['d'], la['lin'], la['nd']
        uc = u[:, 0] * refb[0] + u[:, 1] * refb[1] + u[:, 2] * refb[2]
        q = (refb * refb).sum() - 2 * r0 * uc                                       # |w|^2 - r0^2
        wn = r0 * jnp.sqrt(1 + q / (r0 * r0))                                       # |w|
        wm = q / (wn + r0)                                                          # |w| - r0
        s = d[:, 0:1] * u[None, :, 0] + d[:, 1:2] * u[None, :, 1] + d[:, 2:3] * u[None, :, 2]
        m = ((d * d).sum(1)[:, None] - s * s) + 2 * (d * refb[None, :]).sum(1)[:, None] + 2 * s * wm[None, :]
        h = wn[None, :] - s
        R = m / (h + jnp.sqrt(h * h + m))                                           # R^2 + 2 h R - m = 0
        c0 = R * k0c - (nd[:, 0:1] * lin[None, 0] + nd[:, 1:2] * lin[None, 1])      # k0c s less whole cycles
        return c0 - jnp.round(c0), (R - s) * k1

    def children(pre, pim, c0, sl, la, lv):
        """One parent [P, K] -> all its children [C, Po, Ko] (real and imaginary)."""
        Cn, P, K, Po, Ko = lv['C'], lv['P'], lv['K'], lv['Po'], lv['Ko']
        if filt == 'pallas2' and lv['Dk'] > 1:
            if on_tpu:
                from .pallas_ffbp import fused_rotate_dec_k2, pad_columns
                pb = _pulse_block(P, pallas_pb)
            else:
                from .pallas_ffbp_gpu import fused_rotate_dec_k2_gpu, pad_columns_gpu as pad_columns
                gpu_prec = 'highest' if p['prec'] == 'highest' else None
                pb = pallas_pb

                def fused_rotate_dec_k2(a, b, c, d, band, kc, pb, passes):
                    return fused_rotate_dec_k2_gpu(a, b, c, d, band, kc, mm_dtype=mm, precision=gpu_prec, pb=pb)
            band = bands[(P, K, lv['Dk'])]
            nc = min(pallas_nc, Cn)
            if fuse_p_for(lv, band, nc):
                pb = 128 * -(-pb // 128)
            if on_tpu:
                pb = capped(pb, band)
            # the first level on a TPU with a banded pulse filter: lv['front'] zero rows before the pulses and lv['Pp']
            # rows in all, so that the kernel's output is the filter's padded input; the history holds the first
            # lv['Ph'] of them (form.pad), the kernel writing the zero rows after them itself
            front = lv.get('front', 0)
            Pp = lv.get('Pp') or -(-P // pb) * pb
            Ph = lv.get('Ph') or Pp
            Cp = -(-Cn // nc) * nc                                  # children padded to whole groups (zero ramps, discarded)
            if pre.shape == (Ph, band['Kpad']) and pre.dtype == jnp.float32:   # padded once by form.pad
                pre_p, pim_p = pre[None], pim[None]
            else:
                pre_p = pad_columns(jnp.pad(pre.astype(jnp.float32), ((front, Ph - P - front), (0, 0))), band)[None]
                pim_p = pad_columns(jnp.pad(pim.astype(jnp.float32), ((front, Ph - P - front), (0, 0))), band)[None]
            c0g = jnp.pad(c0.astype(jnp.float32), ((0, Cp - Cn), (front, Ph - P - front))).reshape(Cp // nc, 1, nc, Ph)
            slg = jnp.pad(sl.astype(jnp.float32), ((0, Cp - Cn), (front, Ph - P - front))).reshape(Cp // nc, 1, nc, Ph)

            def one_group(cs):
                if on_tpu:
                    a_, b_ = level_kernel(pre_p, pim_p, cs[0], cs[1], band, K, P, Ko, Po, pb, la, lv)
                    return a_[0], b_[0]
                yr, yi = fused_rotate_dec_k2(pre_p, pim_p, cs[0], cs[1], band, (K - 1) / 2.0, pb=pb, passes=npass)
                y = jnp.concatenate([yr[0, :, :P, :Ko], yi[0, :, :P, :Ko]], 0).astype(f)       # [2 nc, P, Ko]
                z = dec_p(y, la, lv)
                return z[:nc].astype(ew), z[nc:].astype(ew)

            if Cp == nc:
                ore, oim = one_group((c0g[0], slg[0]))
            else:
                ore, oim = lax.map(one_group, (c0g, slg))
                ore, oim = ore.reshape(Cp, Po, Ko), oim.reshape(Cp, Po, Ko)
            return ore[:Cn].reshape(Cn, Po, Ko), oim[:Cn].reshape(Cn, Po, Ko)
        if filt == 'pallas' and lv['Dk'] > 1:
            if on_tpu:
                from .pallas_ffbp import fused_rotate_dec_k, pad_columns
            else:
                from .pallas_ffbp_gpu import fused_rotate_dec_k_gpu, pad_columns_gpu as pad_columns
                gpu_prec = 'highest' if p['prec'] == 'highest' else None

                def fused_rotate_dec_k(a, b, c, d, band, kc, pb, chunk, passes):
                    return fused_rotate_dec_k_gpu(a, b, c, d, band, kc, mm_dtype=mm, precision=gpu_prec, pb=pb)
            band = bands[(P, K, lv['Dk'])]
            Pp = -(-P // pallas_pb) * pallas_pb
            pre_p = pad_columns(jnp.pad(pre.astype(jnp.float32), ((0, Pp - P), (0, 0))), band)
            pim_p = pad_columns(jnp.pad(pim.astype(jnp.float32), ((0, Pp - P), (0, 0))), band)

            def one_child(cs):
                c0c, slc = cs
                c0c = jnp.pad(c0c.astype(jnp.float32), (0, Pp - P))
                slc = jnp.pad(slc.astype(jnp.float32), (0, Pp - P))
                yr, yi = fused_rotate_dec_k(pre_p, pim_p, c0c, slc, band, (K - 1) / 2.0, pb=pallas_pb, chunk=pallas_chunk, passes=npass)
                y = jnp.stack([yr[:P, :Ko], yi[:P, :Ko]], 0).astype(f)
                z = dec_p(y, la, lv)
                return z[0].astype(ew), z[1].astype(ew)

            ore, oim = lax.map(one_child, (c0, sl))
            return ore.reshape(Cn, Po, Ko), oim.reshape(Cn, Po, Ko)
        cb = _chunk(Cn, P * K, budget)
        nb = -(-(cb * P * K) // budget)                    # blocks of pulses, when one child alone exceeds the budget

        def per_chunk(b):
            c0c, slc = b
            if nb > 1:
                edges = [round(i * P / nb) for i in range(nb + 1)]
                y = jnp.concatenate([dec_k(rotate(pre[a:b_], pim[a:b_], c0c[:, a:b_], slc[:, a:b_], K), la, lv)
                                     for a, b_ in zip(edges[:-1], edges[1:])], axis=1)
            else:
                y = dec_k(rotate(pre, pim, c0c, slc, K), la, lv)
            z = dec_p(y, la, lv)
            return z[:cb].astype(ew), z[cb:].astype(ew)

        c0 = c0.reshape(Cn // cb, cb, P)
        sl = sl.reshape(Cn // cb, cb, P)
        if Cn == cb:
            ore, oim = per_chunk((c0[0], sl[0]))
        else:
            ore, oim = lax.map(per_chunk, (c0, sl))
        return ore.reshape(Cn, Po, Ko), oim.reshape(Cn, Po, Ko)

    def fuse_p_for(lv, band, nc):
        """Whether the level kernel fuses the pulse decimation for nc children (the decimated block must fit in vector
        memory); the fused form needs 128-pulse blocks because the filter operand's lane dimension is the pulse block."""
        return on_tpu and _fuse_p(lv, band, nc, pallas_gen)

    def capped(pb, band):
        """The TPU level kernel's pulse block halved, down to 8 pulses, until a block of pulses by the band window
        holds at most pallas_win_cap samples: the kernel holds several such blocks in vector memory, and a range
        line of about 10,000 samples in blocks of 256 pulses exceeds the v6e's 128 MB."""
        return _capped(pb, band, pallas_win_cap)

    def level_kernel(pre_p, pim_p, c0g, slg, band, K, P, Ko, Po, pb, la, lv):
        """pre_p, pim_p [Np, Pp, Kpad]; c0g, slg [Np, nc, Pp] -> (re, im) [Np, 2 nc .. ] pulse-decimated children
        [Np, nc, Po, Ko] each, through the level kernel of the selected generation (fusing the pulse decimation when
        the decimated block fits in vector memory) and otherwise the dense pulse product. A first level whose history
        holds fewer rows (lv['Ph']) than the banded pulse filter takes (lv['Pp']): the kernel's output has lv['Pp']."""
        from .pallas_ffbp import fused_rotate_dec_k2, fused_rotate_dec_k3
        Np, nc, Pp = c0g.shape
        fuse_p = fuse_p_for(lv, band, nc) and pb % 128 == 0
        if on_tpu and pallas_gen >= 3:
            FpT = None
            if fuse_p:
                FpT = jnp.pad(jnp.asarray(np.asarray(lv['Fp']).T, jnp.float32), ((0, 0), (0, Pp - P)))
            rows = lv['Pp'] if lv.get('Ph') and lv['Ph'] < lv['Pp'] else None
            yr, yi = fused_rotate_dec_k3(pre_p, pim_p, c0g, slg, band, (K - 1) / 2.0, pb=pb, passes=npass, FpT=FpT,
                                         rows=rows)
        else:
            yr, yi = fused_rotate_dec_k2(pre_p, pim_p, c0g, slg, band, (K - 1) / 2.0, pb=pb, passes=npass)
        if fuse_p:
            return yr[:, :, :Po, :Ko].astype(ew), yi[:, :, :Po, :Ko].astype(ew)
        if lv.get('front') and 'Wp' in la:
            # the history carries the banded filter's leading zeros (form.pad), so the kernel's output rows are the
            # filter's padded input: each plane is decimated where it lies, without the copies that slicing,
            # joining and padding it would make (four copies of every child's output, 6 GB per child at 74,203
            # pulses)
            return dec_p_rows(yr, la, lv, Ko).astype(ew), dec_p_rows(yi, la, lv, Ko).astype(ew)
        y = jnp.concatenate([yr[:, :, :P, :Ko], yi[:, :, :P, :Ko]], 1).reshape(Np * 2 * nc, P, Ko).astype(f)
        z = dec_p(y, la, lv).reshape(Np, 2 * nc, Po, Ko)
        return z[:, :nc].astype(ew), z[:, nc:].astype(ew)

    def children_batch(pre, pim, c0, sl, la, lv):
        """Several parents at once through the fused level kernel: pre, pim [Np, P, K]; c0, sl [Np, C, P] ->
        [Np C, Po, Ko] (real, imaginary). All C children of a parent come from one load when C <= 64."""
        Np, P, K = pre.shape
        Cn, Po, Ko = lv['C'], lv['Po'], lv['Ko']
        if on_tpu:
            from .pallas_ffbp import fused_rotate_dec_k2, pad_columns
            pb = _pulse_block(P, pallas_pb)
        else:
            from .pallas_ffbp_gpu import fused_rotate_dec_k2_gpu, pad_columns_gpu as pad_columns
            gpu_prec = 'highest' if p['prec'] == 'highest' else None
            pb = pallas_pb

            def fused_rotate_dec_k2(a, b, c, d, band, kc, pb, passes):
                return fused_rotate_dec_k2_gpu(a, b, c, d, band, kc, mm_dtype=mm, precision=gpu_prec, pb=pb)
        band = bands[(P, K, lv['Dk'])]
        nc = Cn if Cn <= 64 else pallas_nc
        if fuse_p_for(lv, band, nc):
            pb = 128 * -(-pb // 128)
        if on_tpu:
            pb = capped(pb, band)
        Pp = -(-P // pb) * pb
        Cp = -(-Cn // nc) * nc
        pre_p = pad_columns(jnp.pad(pre.astype(jnp.float32), ((0, 0), (0, Pp - P), (0, 0))), band)
        pim_p = pad_columns(jnp.pad(pim.astype(jnp.float32), ((0, 0), (0, Pp - P), (0, 0))), band)
        c0g = jnp.pad(c0.astype(jnp.float32), ((0, 0), (0, Cp - Cn), (0, Pp - P))).reshape(Np, Cp // nc, nc, Pp).transpose(1, 0, 2, 3)
        slg = jnp.pad(sl.astype(jnp.float32), ((0, 0), (0, Cp - Cn), (0, Pp - P))).reshape(Np, Cp // nc, nc, Pp).transpose(1, 0, 2, 3)

        def one_group(cs):
            if on_tpu:
                return level_kernel(pre_p, pim_p, cs[0], cs[1], band, K, P, Ko, Po, pb, la, lv)
            yr, yi = fused_rotate_dec_k2(pre_p, pim_p, cs[0], cs[1], band, (K - 1) / 2.0, pb=pb, passes=npass)
            y = jnp.concatenate([yr[:, :, :P, :Ko], yi[:, :, :P, :Ko]], 1).reshape(Np * 2 * nc, P, Ko).astype(f)
            z = dec_p(y, la, lv).reshape(Np, 2 * nc, Po, Ko)
            return z[:, :nc].astype(ew), z[:, nc:].astype(ew)

        if Cp == nc:
            ore, oim = one_group((c0g[0], slg[0]))                                   # [Np, nc, Po, Ko]
        else:
            ore, oim = lax.map(one_group, (c0g, slg))                                # [G, Np, nc, Po, Ko]
            ore, oim = ore.transpose(1, 0, 2, 3, 4).reshape(Np, Cp, Po, Ko), oim.transpose(1, 0, 2, 3, 4).reshape(Np, Cp, Po, Ko)
        return ore[:, :Cn].reshape(Np * Cn, Po, Ko), oim[:, :Cn].reshape(Np * Cn, Po, Ko)

    fin = plan['final']
    Pf, Qf = fin['P'], fin['K']
    a0, a1, fc2 = float(2.0 * fin['f0'] / C), float(2.0 * fin['df'] / C), float(2.0 * fin['fc'] / C)
    dlx_host = (np.arange(T) - (T - 1) / 2.0) * plan['spx']
    dly_host = (np.arange(T) - (T - 1) / 2.0) * plan['spy']
    e1v = tuple(float(v) for v in plan.get('e1', (1.0, 0.0, 0.0)))
    e2v = tuple(float(v) for v in plan.get('e2', (0.0, 1.0, 0.0)))
    env = tuple(float(v) for v in np.cross(e1v, e2v))

    fused_fin = (filt == 'pallas2' and int(pallas_final)) or 0            # 0: XLA final; 1: direct-trig kernel; 2: recurrence kernel; 3: recurrence, four tiles per step

    def final(hre, him, fa, wts=None):
        """wts: None, or an aperture weight per tile and final subaperture in the cpu former's form, (w0, gx, gyr)
        [B, Pf] each: the weight (w0 + gx dx)(1 + gyr dy) at the pixel (dx, dy) from the tile's center, its first
        factor on the data's table and its second on the other one."""
        B = hre.shape[0]
        tb = B if fused_fin else _chunk(B, T * Pf * Qf, budget)
        dlx, dly = jnp.asarray(dlx_host, f), jnp.asarray(dly_host, f)

        def rot(g):
            """cos and sin of -2 pi (a0 + a1 q) g over the frequency samples q: g [tb, T, P] -> [tb, T, P, Q]."""
            c = g * (-a0)
            return ramp(c - jnp.round(c), g * (-a1), Qf, 0.0)

        def per_chunk(a):
            tre, tim, cen = a[:3]
            lwx = lwy = None
            if wts is not None:                                  # [tb, T, Pf]: by row of each table and subaperture
                lwx = a[3][:, None, :] + a[4][:, None, :] * dlx[None, :, None]
                lwy = 1.0 + a[5][:, None, :] * dly[None, :, None]
            u, r0 = fa['u'], fa['r0']
            wx = r0[None, :] * u[None, :, 0] - cen[:, 0:1]
            wy = r0[None, :] * u[None, :, 1] - cen[:, 1:2]
            wz = r0[None, :] * u[None, :, 2] - cen[:, 2:3]
            wn = jnp.sqrt(wx * wx + wy * wy + wz * wz)
            # components of the unit vector to the antenna along the image plane's axes and its normal
            ux = (wx * e1v[0] + wy * e1v[1] + wz * e1v[2]) / wn
            uy = (wx * e2v[0] + wy * e2v[1] + wz * e2v[2]) / wn
            mx, my, mz = ux.mean(1), uy.mean(1), ((wx * env[0] + wy * env[1] + wz * env[2]) / wn).mean(1)
            mn = jnp.sqrt(mx * mx + my * my + mz * mz)
            ucx, ucy, rc = mx / mn, my / mn, wn.mean(1)
            if fused_fin in (2, 3) and on_tpu:
                from .pallas_ffbp import fused_final2, fused_final3
                Pl = 128 * -(-Pf // 128)
                Qp8 = 8 * -(-Qf // 8)
                tiles = 4 if fused_fin == 3 else 1
                Bp = tiles * -(-tb // tiles)
                padt = ((0, Bp - tb), (0, Qp8 - Qf), (0, Pl - Pf))
                padg = ((0, Bp - tb), (0, 0), (0, Pl - Pf))
                dTr = jnp.pad(jnp.swapaxes(tre, 1, 2).astype(jnp.float32), padt)
                dTi = jnp.pad(jnp.swapaxes(tim, 1, 2).astype(jnp.float32), padt)
                gxT = jnp.pad(ux[:, None, :] * dlx[None, :, None], padg).astype(jnp.float32)
                gyT = jnp.pad(uy[:, None, :] * dly[None, :, None], padg).astype(jnp.float32)
                # the kernel holds T x Q x Pl ramp products in VMEM; past FINAL_VMEM_TQP the frequency rows go in
                # chunks, each starting its ramp at its first row, and the chunks' products are summed
                Qc = max(8, (FINAL_VMEM_TQP // (T * Pl * tiles)) // 8 * 8)
                wxy = None if wts is None else tuple(jnp.pad(v, padg).astype(jnp.float32) for v in (lwx, lwy))
                cre = cim = 0.0
                for q0 in range(0, Qp8, Qc):
                    q1 = min(Qp8, q0 + Qc)
                    if fused_fin == 3:
                        r_, i_ = fused_final3(dTr[:, q0:q1], dTi[:, q0:q1], gxT, gyT, a0, a1, min(Qf, q1) - q0, passes=npass, tiles=tiles, q0=q0)
                    else:
                        r_, i_ = fused_final2(dTr[:, q0:q1], dTi[:, q0:q1], gxT, gyT, a0, a1, min(Qf, q1) - q0, passes=npass, q0=q0,
                                              weights=wxy)
                    cre, cim = cre + r_, cim + i_
                cre, cim = cre[:tb].astype(f), cim[:tb].astype(f)
            elif fused_fin:
                if on_tpu:
                    from .pallas_ffbp import fused_final
                else:
                    from .pallas_ffbp_gpu import fused_final_gpu
                    fused_final = lambda *a, passes: fused_final_gpu(*a, mm_dtype=mm, precision='highest' if p['prec'] == 'highest' else None)
                Qpad = 128 * -(-Qf // 128)
                Pfp = 8 * -(-Pf // 8)
                padq = ((0, 0), (0, Pfp - Pf), (0, Qpad - Qf))
                gxT = jnp.pad(ux[:, None, :] * dlx[None, :, None], ((0, 0), (0, 0), (0, Pfp - Pf))).astype(jnp.float32)
                gyT = jnp.pad(uy[:, None, :] * dly[None, :, None], ((0, 0), (0, 0), (0, Pfp - Pf))).astype(jnp.float32)
                qv = jnp.pad(a0 + a1 * jnp.arange(Qf, dtype=jnp.float32), (0, Qpad - Qf)).reshape(1, Qpad)
                cre, cim = fused_final(jnp.pad(tre.astype(jnp.float32), padq), jnp.pad(tim.astype(jnp.float32), padq), gxT, gyT, qv, passes=npass)
                cre, cim = cre.astype(f), cim.astype(f)
            else:
                cs, sn = rot(ux[:, None, :] * dlx[None, :, None])
                are, aim = tre[:, None] * cs - tim[:, None] * sn, tre[:, None] * sn + tim[:, None] * cs
                if wts is not None:
                    are, aim = are * lwx[..., None].astype(are.dtype), aim * lwx[..., None].astype(aim.dtype)
                A = jnp.concatenate([are, aim], axis=1)
                cs, sn = rot(uy[:, None, :] * dly[None, :, None])
                if wts is not None:
                    cs, sn = cs * lwy[..., None].astype(cs.dtype), sn * lwy[..., None].astype(sn.dtype)
                Bm = jnp.concatenate([cs, sn], axis=1)
                M = mmul(A.reshape(tb, 2 * T, Pf * Qf), jnp.swapaxes(Bm.reshape(tb, 2 * T, Pf * Qf), 1, 2).astype(mm))
                cre = M[:, :T, :T] - M[:, T:, T:]
                cim = M[:, :T, T:] + M[:, T:, :T]
            dx, dy = dlx[None, :, None], dly[None, None, :]
            los = ucx[:, None, None] * dx + ucy[:, None, None] * dy
            qc = (dx * dx + dy * dy - los * los) * (fc2 / (2.0 * rc[:, None, None]))
            ang = (qc - jnp.round(qc)) * two_pi
            c, s = jnp.cos(ang), jnp.sin(ang)
            return cre * c - cim * s, cre * s + cim * c

        if wts is not None and not (fused_fin == 0 or (fused_fin == 2 and on_tpu)):
            raise ValueError("an aperture weight in the cpu former's form is built into XLA's final stage and the "
                             'TPU kernel fused_final2 (pallas_final 0 and 2)')
        xs = tuple(v.reshape((B // tb, tb) + v.shape[1:]) for v in (hre, him, fa['cen']) + tuple(wts or ()))
        ire, iim = lax.map(per_chunk, xs)
        return ire.reshape(B, T, T), iim.reshape(B, T, T)

    sx0, sy0 = levels[0]['sx'], levels[0]['sy']
    G = sx0 * sy0
    mx, my = plan['Nx'] // sx0, plan['Ny'] // sy0
    shape_g = [s for lv in levels[1:] for s in (lv['sx'], lv['sy'])] + [T, T]
    perm_g = [2 * i for i in range(L - 1)] + [2 * (L - 1)] + [2 * i + 1 for i in range(L - 1)] + [2 * (L - 1) + 1]

    def final_w(a, b, fa, g):
        """The final stage of first-level tile g, with ImageFormer's aperture weight when fa holds one (w [3, ntiles,
        Pf]: the weight per final subaperture and tile and its gradient along e1 and e2): three final stages, combined
        with the pixel offsets. wp [3, ntiles, Pf] instead: the weight in the cpu former's form (final's wts), in one
        final stage."""
        cen = fa['cen'].reshape(G, -1, 3)[g]
        if 'wp' in fa:
            w = fa['wp'].reshape(3, G, -1, Pf)[:, g].astype(f)
            return final(a, b, dict(fa, cen=cen), (w[0], w[1], w[2]))
        if 'w' not in fa:
            return final(a, b, dict(fa, cen=cen))
        w = fa['w'].reshape(3, G, -1, Pf)[:, g][..., None].astype(a.dtype)
        re, im = final(a * w[0], b * w[0], dict(fa, cen=cen))
        dx, dy = jnp.asarray(dlx_host, re.dtype)[None, :, None], jnp.asarray(dly_host, re.dtype)[None, None, :]
        for k, dl in ((1, dx), (2, dy)):
            r_, i_ = final(a * w[k], b * w[k], dict(fa, cen=cen))
            re, im = re + dl * r_, im + dl * i_
        return re, im

    @jax.jit
    def one_tile(hre, him, arrs, g):
        """One first-level tile carried through every level: -> its mx x my block of the image."""
        la, lv = arrs['levels'][0], levels[0]
        a, b = children(hre, him, la['c0'][0, g][None], la['slope'][0, g][None], la, dict(lv, C=1, **lv0_pad))
        return later(a, b, arrs, g)

    def later(a, b, arrs, g):
        """First-level child g, a, b [1, Po, Ko] (real, imaginary), through the later levels and the final stage: ->
        its mx x my block of the image (one_tile's own steps, and the streamed path's after its first level)."""
        for i in range(1, L):
            la, lv = arrs['levels'][i], levels[i]
            if i < HOST_LEVELS:
                a, b = children(a[0], b[0], la['c0'][g], la['slope'][g], la, lv)
            else:
                nb_par = a.shape[0]
                refs = la['ref'].reshape(G, nb_par, 3)[g]
                if filt == 'pallas2' and lv['Dk'] > 1:
                    c0, sl = jax.vmap(lambda r, la=la, lv=lv: device_phases(la, r, lv))(refs)
                    a, b = children_batch(a, b, c0, sl, la, lv)
                else:
                    def per_parent(x, la=la, lv=lv):
                        c0, sl = device_phases(la, x[2], lv)
                        return children(x[0], x[1], c0, sl, la, lv)

                    a, b = lax.map(per_parent, (a, b, refs))
                    a, b = a.reshape((-1,) + a.shape[2:]), b.reshape((-1,) + b.shape[2:])
        fa = arrs['final']
        re, im = final_w(a, b, fa, g)
        return re.reshape(shape_g).transpose(perm_g).reshape(mx, my), im.reshape(shape_g).transpose(perm_g).reshape(mx, my)

    ox, oy, nx, ny = plan['ox'], plan['oy'], plan['nx'], plan['ny']

    @jax.jit
    def assemble(re, im):
        """The image from the tiles' outputs in tile order (x major), given as arrays of one tile [mx, my] or of a
        group [ng, mx, my]: one program, not one eager slice per tile, which costs milliseconds of host time each."""
        def one(blocks):
            a = jnp.concatenate([b.reshape((-1,) + b.shape[-2:]) for b in blocks], 0)        # [G, mx, my]
            mx, my = a.shape[1:]
            full = a.reshape(sx0, sy0, mx, my).transpose(0, 2, 1, 3).reshape(sx0 * mx, sy0 * my)
            return full[ox:ox + nx, oy:oy + ny]
        return one(re), one(im)

    ng = min(pallas_ng, G) if filt == 'pallas2' else 1
    while G % ng:
        ng -= 1

    @jax.jit
    def one_group(hre, him, arrs, gs):
        """ng first-level tiles at once: the phase history is read once per group of their first-level children."""
        la, lv = arrs['levels'][0], levels[0]
        a0, b0 = children(hre, him, la['c0'][0, gs], la['slope'][0, gs], la, dict(lv, C=ng, **lv0_pad))

        def rest(x):
            a, b, g = x
            a, b = a[None], b[None]
            for i in range(1, L):
                la, lv = arrs['levels'][i], levels[i]
                if i < HOST_LEVELS:
                    a, b = children(a[0], b[0], la['c0'][g], la['slope'][g], la, lv)
                else:
                    nb_par = a.shape[0]
                    refs = la['ref'].reshape(G, nb_par, 3)[g]
                    if filt == 'pallas2' and lv['Dk'] > 1:
                        c0, sl = jax.vmap(lambda r, la=la, lv=lv: device_phases(la, r, lv))(refs)
                        a, b = children_batch(a, b, c0, sl, la, lv)
                    else:
                        def per_parent(x, la=la, lv=lv):
                            c0, sl = device_phases(la, x[2], lv)
                            return children(x[0], x[1], c0, sl, la, lv)

                        a, b = lax.map(per_parent, (a, b, refs))
                        a, b = a.reshape((-1,) + a.shape[2:]), b.reshape((-1,) + b.shape[2:])
            fa = arrs['final']
            re, im = final_w(a, b, fa, g)
            return re.reshape(shape_g).transpose(perm_g).reshape(mx, my), im.reshape(shape_g).transpose(perm_g).reshape(mx, my)

        return lax.map(rest, (a0, b0, gs))

    def form(hre, him, arrs):
        if ng > 1:
            parts = [one_group(hre, him, arrs, np.arange(g0, g0 + ng, dtype=np.int32)) for g0 in range(0, G, ng)]
        else:
            parts = [one_tile(hre, him, arrs, np.int32(g)) for g in range(G)]
        del hre, him
        return assemble(tuple(q[0] for q in parts), tuple(q[1] for q in parts))

    lv0 = levels[0]
    if filt == 'pallas2' and lv0['Dk'] > 1 and on_tpu:
        band0 = bands[(lv0['P'], lv0['K'], lv0['Dk'])]
        first = tpu_first_level(plan, ng, pallas_pb, pallas_nc, pallas_win_cap, pallas_seg_cap, pallas_gen)
        assert first['ng'] == ng and first['band']['Kpad'] == band0['Kpad'], (first['ng'], ng)
        if first['banded']:
            lv0_pad.update(front=first['front'], Pp=first['out'])
            if first['rows'] != first['out']:
                lv0_pad['Ph'] = first['rows']
        Pp0 = first['rows']
        front0 = lv0_pad.get('front', 0)

        @jax.jit
        def pad1(x):
            from .pallas_ffbp import pad_columns
            return pad_columns(jnp.pad(x.astype(jnp.float32), ((front0, Pp0 - lv0['P'] - front0), (0, 0))), band0)

        def pad(hre, him):
            """The phase history planes padded once for the first-level kernel, which then reads them in place
            instead of padding a copy for every group of children (two planes of temporaries on the device). The
            caller drops its unpadded planes. Planes that prepare uploaded into this layout pass unchanged."""
            if hre.shape == (Pp0, band0['Kpad']) and hre.dtype == jnp.float32:
                return hre, him
            return pad1(hre), pad1(him)
        layout = dict(front=front0, Pp=Pp0, left=band0['pl_pad'], Kpad=band0['Kpad'])
    else:
        def pad(hre, him):
            return hre, him
        layout = None
    form.pad = pad
    form.layout = layout          # the first-level kernel's padded planes (prepare uploads into them on a TPU)
    # the stages of one_tile, exposed for per-stage profiling (profile_level0.py)
    form.stages = dict(win_cap=pallas_win_cap, seg_cap=pallas_seg_cap, children=children, final=final, device_phases=device_phases, levels=levels, G=G, host_levels=HOST_LEVELS, one_group=one_group, one_tile=one_tile, ng=ng, bands=bands)
    form.stream = _streamed(levels, filt, ew, mm, f, rotate, dec_k, dec_p, later, assemble) if filt in ('conv', 'taps') else None
    return form


def stream_layout(plan, m):
    """How the streamed first level (make_ffbp's form.stream) walks the pulses for blocks of m first-level output
    pulses: the history is taken as the pulse filter's padded input (pl zero rows, the P pulses, zero rows to the
    end) in blocks of R = m Dp rows; block b is range filtered for every child, joined after the last H = h Dp rows
    of the block before it (h = ceil(L / Dp) - 1, L the pulse filter's taps) and pulse filtered there, which gives
    exactly the m outputs b m - h .. b m - h + m - 1 (each output's L rows lie in those H + R rows). No row is range
    filtered twice. -> dict(m, R, h, H, pl, blocks, rows: the output rows written, h of them before output 0,
    total: the padded rows the blocks cover)."""
    lv = plan['levels'][0]
    Dp = lv['Dp']
    if Dp > 1:
        Lp, pl = lv['fir_p']['L'], lv['fir_p']['pl']
        h = -(-Lp // Dp) - 1
    else:
        pl, h = 0, 0
    m = int(m)
    nb = -(-(lv['Po'] + h) // m)
    return dict(m=m, R=m * Dp, h=h, H=h * Dp, pl=pl, blocks=nb, rows=nb * m, total=nb * m * Dp)


def _streamed(levels, filt, ew, mm, f, rotate, dec_k, dec_p, later, assemble):
    """The first level of make_ffbp's program over a phase history that stays in host memory (the jax backend's
    path for a history its device cannot hold): the caller uploads it in blocks of pulses (stream_layout), each block
    is rotated and range filtered for a group of first-level children (the in-memory program's rotate and dec_k),
    and the pulse filter runs over each block joined to the tail of the block before it, so that every pulse is
    filtered once in range for each child. The group's first-level outputs then go through the later levels and the
    final stage as one_tile takes them (later). Built for the XLA filters ('conv', 'taps'), not the TPU kernels."""
    lv0 = levels[0]
    Dp, Ko = lv0['Dp'], lv0['Ko']
    wdt = mm if filt == 'conv' else f              # the joined rows as the pulse filter takes them (dec_p's own cast)

    def range_children(pre, pim, c0, sl, la, cb):
        """pre, pim [R, K]; c0, sl [n, R] -> [n, 2, R, Ko] float32: n children rotated and range filtered, cb at a time."""
        n, R = c0.shape

        def per_chunk(x):
            return dec_k(rotate(pre, pim, x[0], x[1], lv0['K']), la, lv0)               # [2 cb, R, Ko]
        if n == cb:
            y = per_chunk((c0, sl))[None]
        else:
            y = lax.map(per_chunk, (c0.reshape(n // cb, cb, R), sl.reshape(n // cb, cb, R)))
        return y.reshape(n // cb, 2, cb, R, Ko).transpose(0, 2, 1, 3, 4).reshape(n, 2, R, Ko)

    @functools.partial(jax.jit, static_argnames=('m', 'cb'), donate_argnums=(4, 5))
    def block(x, c0p, slp, b, carry, z, arrs, m, cb):
        """Block b of the padded rows, x [2, R, K] float32 (real and imaginary planes, scaled as prepare scales them),
        for the children whose phases c0p, slp [n, total] are: -> the next carry [n, 2, H, Ko] and z [n, 2, rows, Ko]
        with the block's m outputs written at rows b m (output j at row j + h)."""
        la = arrs['levels'][0]
        R = x.shape[1]
        c0 = lax.dynamic_slice_in_dim(c0p, b * R, R, axis=1)
        sl = lax.dynamic_slice_in_dim(slp, b * R, R, axis=1)
        y = range_children(x[0].astype(ew), x[1].astype(ew), c0, sl, la, cb)           # [n, 2, R, Ko]
        n = y.shape[0]
        if Dp == 1:
            return carry, lax.dynamic_update_slice(z, y.astype(ew), (0, 0, b * m, 0))
        H = carry.shape[2]
        w = jnp.concatenate([carry, y.astype(wdt)], axis=2)                               # [n, 2, H + R, Ko]
        fr = dict(lv0['fir_p'], pl=0, pr=0, n_out=m)
        zz = dec_p(w.reshape(2 * n, H + R, Ko), la, dict(lv0, P=H + R, Po=m, fir_p=fr))   # [2 n, m, Ko]
        return w[:, :, R:], lax.dynamic_update_slice(z, zz.reshape(n, 2, m, Ko).astype(ew), (0, 0, b * m, 0))

    @functools.partial(jax.jit, static_argnames=('n', 'pl', 'total'))
    def phases(arrs, g0, n, pl, total):
        """The first-level phases of children g0 .. g0 + n - 1 on the padded rows: c0p, slp [n, total] float32,
        zero outside the pulses."""
        la = arrs['levels'][0]
        P = la['c0'].shape[-1]
        out = []
        for a in (la['c0'][0], la['slope'][0]):
            a = lax.dynamic_slice_in_dim(a, g0, n, axis=0).astype(jnp.float32)
            out.append(jnp.pad(a, ((0, 0), (pl, max(0, total - pl - P))))[:, :total])
        return tuple(out)

    def start(n, lay):
        """The zero carry and output rows of a group of n children (stream_layout's lay)."""
        return jnp.zeros((n, 2, lay['H'], Ko), wdt), jnp.zeros((n, 2, lay['rows'], Ko), ew)

    @functools.partial(jax.jit, static_argnames=('h',))
    def rest(z, arrs, gs, h):
        """The group's first-level outputs z (block's) through the later levels: -> (re, im) [n, mx, my]."""
        Po = lv0['Po']

        def one(x):
            return later(x[0][None], x[1][None], arrs, x[2])
        return lax.map(one, (z[:, 0, h:h + Po], z[:, 1, h:h + Po], gs))

    return dict(block=block, phases=phases, start=start, rest=rest, assemble=assemble, window_dtype=jnp.dtype(wdt),
                element_dtype=jnp.dtype(ew))
