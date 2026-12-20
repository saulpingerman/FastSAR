"""Polar format's shared pieces: the Kaiser-windowed sinc and its tables, the CUDA kernels that resample rows and
columns with it, the transform lengths (2^a 3^b 5^c) and the planar-wavefront displacement model (distortion).
fastsar.quick's stages, which form every polar-format image, use them. (The JAX program of 0.3.0 that this module
also held was removed in 1.0.0.)
"""
import numpy as np

C = 299792458.0


_RESAMPLE_SRC = r"""
#ifndef TAPS
#define TAPS 16
#endif
#define HALF_T (TAPS / 2)
#ifndef TABN
#define TABN 1024
#endif
// Kaiser-windowed sinc of TAPS taps (the kernel of pfa2._kernel) from a table of its values at TABN points per
// unit offset over [0, HALF_T], linearly interpolated (symmetric in d)
__device__ __forceinline__ float kaiser_sinc(float d, const float* tab) {
  const float ad = fabsf(d);
  if (ad >= HALF_T) return 0.f;
  const float u = ad * TABN;
  const int k = (int)u;
  return fmaf(tab[k + 1] - tab[k], u - k, tab[k]);
}
// rows: out[r, j] = row r of (re, im) [R, n] interpolated at index pos0[r] + j * step[r], j < n_out; outputs
// whose index lies outside (-0.5, n - 0.5) are zero (as the chirp-z transform zeroes them); weights normalised
extern "C" __global__ void resample_rows(const float2* x, int R, int n, const float* pos0, const float* step,
                                         int n_out, const float* tab, float2* out) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (j >= n_out || r >= R) return;
  const float pos = pos0[r] + j * step[r];
  float2 acc = make_float2(0.f, 0.f);
  if (pos > -0.5f && pos < n - 0.5f) {
    const int i0 = (int)floorf(pos) - HALF_T + 1;
    const float2* rr = x + (long)r * n;
    float w[TAPS], tot = 0.f;
    #pragma unroll
    for (int t = 0; t < TAPS; ++t) {
      const int i = i0 + t;
      w[t] = (i >= 0 && i < n) ? kaiser_sinc(pos - i, tab) : 0.f;
      tot += w[t];
    }
    const float inv = 1.f / fmaxf(tot, 1e-12f);
    #pragma unroll
    for (int t = 0; t < TAPS; ++t) {
      const int i = min(max(i0 + t, 0), n - 1);
      const float2 v = rr[i];
      acc.x = fmaf(w[t] * inv, v.x, acc.x); acc.y = fmaf(w[t] * inv, v.y, acc.y);
    }
  }
  out[(long)r * n_out + j] = acc;
}
// columns: out[m, j] = column m of A [R, M] (complex) interpolated along the rows at index pos0[m] + j * step[m];
// threads along m read consecutive addresses
extern "C" __global__ void resample_cols(const float2* A, int R, int M, const float* pos0, const float* step,
                                         int n_out, const float* tab, float2* out) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
  if (m >= M || j >= n_out) return;
  const float pos = pos0[m] + j * step[m];
  float2 acc = make_float2(0.f, 0.f);
  if (pos > -0.5f && pos < R - 0.5f) {
    const int i0 = (int)floorf(pos) - HALF_T + 1;
    float w[TAPS], tot = 0.f;
    #pragma unroll
    for (int t = 0; t < TAPS; ++t) {
      const int i = i0 + t;
      w[t] = (i >= 0 && i < R) ? kaiser_sinc(pos - i, tab) : 0.f;
      tot += w[t];
    }
    const float inv = 1.f / fmaxf(tot, 1e-12f);
    #pragma unroll
    for (int t = 0; t < TAPS; ++t) {
      const int i = min(max(i0 + t, 0), R - 1);
      const float2 v = A[(long)i * M + m];
      acc.x = fmaf(w[t] * inv, v.x, acc.x); acc.y = fmaf(w[t] * inv, v.y, acc.y);
    }
  }
  out[(long)m * n_out + j] = acc;
}
"""


_RESAMPLE = {}


TABN = 1024          # table points per unit offset of the resampling kernel


def kernel_table(taps, beta):
    """The Kaiser-windowed sinc (_kernel) at TABN points per unit offset over [0, taps / 2], plus one guard point."""
    d = np.arange(TABN * (taps // 2) + 2) / TABN
    return _kernel(d, taps, beta).astype(np.float32)


def _resample_kernels(taps):
    """The CUDA direct-resampling kernels (rows and columns), compiled once per tap count."""
    import cupy as cp
    if taps not in _RESAMPLE:
        m = cp.RawModule(code=_RESAMPLE_SRC, options=(f'-DTAPS={taps}', f'-DTABN={TABN}'))
        _RESAMPLE[taps] = (m.get_function('resample_rows'), m.get_function('resample_cols'))
    return _RESAMPLE[taps]


def _fft_size(n):
    """Smallest 2^a 3^b 5^c >= n."""
    best = None
    a = 0
    while 2 ** a <= 4 * n:
        b = 0
        while 2 ** a * 3 ** b <= 4 * n:
            c = 0
            while 2 ** a * 3 ** b * 5 ** c <= 4 * n:
                v = 2 ** a * 3 ** b * 5 ** c
                if v >= n and (best is None or v < best):
                    best = v
                c += 1
            b += 1
        a += 1
    return best


def distortion(col, nx, ny, spx, spy, e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0), n=21, deg=3):
    """Where polar format puts a scatterer. Its planar-wavefront model writes the range history of a scatterer at p
    as -u_p . q + c; the least-squares q and c over the aperture give the apparent position (q_x, q_y + c), since a
    constant range offset is a range shift. The mapping p -> p_app is fitted by 2-D polynomials of degree deg on an
    n x n grid over the image. Returns dict(cx, cy, powers, rms_px) with p_app = p + sum coef * x^a y^b."""
    e1, e2 = np.asarray(e1, np.float64), np.asarray(e2, np.float64)
    ant = col.ant.astype(np.float64)
    r0 = np.linalg.norm(ant, axis=1)
    u = ant / r0[:, None]
    U = np.stack([u @ e1, u @ e2], 1)
    A = np.concatenate([-U, np.ones((len(ant), 1))], 1)
    pinv = np.linalg.pinv(A)
    xs = np.linspace(-nx / 2.0, nx / 2.0, n) * spx
    ys = np.linspace(-ny / 2.0, ny / 2.0, n) * spy
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    pts = X.ravel()[:, None] * e1 + Y.ravel()[:, None] * e2                                   # [n*n, 3]
    dR = np.linalg.norm(pts[:, None, :] - ant[None, :, :], axis=2) - r0[None, :]               # [n*n, P]
    sol = dR @ pinv.T                                                                           # [n*n, 3]
    xa, ya = sol[:, 0], sol[:, 1] + sol[:, 2]
    powers = [(a, b) for a in range(deg + 1) for b in range(deg + 1 - a)]
    sx, sy = nx / 2.0 * spx, ny / 2.0 * spy                                                     # normalised coordinates
    B = np.stack([(X.ravel() / sx) ** a * (Y.ravel() / sy) ** b for a, b in powers], 1)
    cx = np.linalg.lstsq(B, xa - X.ravel(), rcond=None)[0]
    cy = np.linalg.lstsq(B, ya - Y.ravel(), rcond=None)[0]
    rms = (float(np.sqrt(np.mean((B @ cx - (xa - X.ravel())) ** 2)) / spx), float(np.sqrt(np.mean((B @ cy - (ya - Y.ravel())) ** 2)) / spy))
    return dict(cx=cx, cy=cy, powers=powers, sx=sx, sy=sy, rms_px=rms,
                max_shift_px=(float(np.abs(xa - X.ravel()).max() / spx), float(np.abs(ya - Y.ravel()).max() / spy)))


def _kernel(d, taps, beta):
    """Kaiser-windowed sinc of `taps` taps at fractional offsets d."""
    half = taps / 2.0
    x = np.clip(d / half, -1.0, 1.0)
    w = np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - x * x))) / np.i0(beta)
    return np.where(np.abs(d) < half, np.sinc(d) * w, 0.0)
