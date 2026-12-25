"""Exact backprojection onto a regular grid, set up once for a collection geometry: the fast path for exact
backprojection, as ImageFormer is for factorized backprojection.

    former = fastsar.ExactFormer(ant, fmin, df, K, nx, ny, spx, spy, e1, e2)      # backend='auto'
    img = former(S)

The grid is that of form_image (x_i = (i - nx/2) spx along e1, y_j = (j - ny/2) spy along e2, about the scene
reference point, or about `center`). The window, the tiles with their centers, and the range bins each pulse can reach depend only on the geometry and
are computed once (from the grid's nearest point to the antenna, the
antenna projected onto the plane and clamped into the grid with a tile of margin, to its farthest corner). A call
range-compresses each block of pulses (one zero-padded inverse FFT, upsample times the sample count) and keeps only
those bins, then backprojects them. A grid that spans more range than c / (2 df) raises ValueError.

The pixel-to-antenna distance is the tile center's, in float64 once per tile and pulse, plus a third-order
expansion in the offset d of the pixel from the center: with w the center-to-antenna vector, r = |w|, u = w / r,
du = d.u and D2 = |d|^2 - du^2, |w + d| - |w| = du + D2 / (2 r) - du D2 / (2 r^2). The next term is at most
h^4 / (8 r^3) for a tile of half-diagonal h. The tile is chosen per former: the largest of 32 x 32, 16 x 16, 8 x 8
and 4 x 4 pixels (CUDA: 32 x 32, 16 x 16, 8 x 16, 8 x 8) whose bound h^4 / (2 r^3), r the smallest pixel-to-antenna
distance, gives a phase 4 pi f_max / c times that below PHASE_LIMIT (3e-4 rad); when none does, a UserWarning gives
the predicted error. Orbital geometries keep 32 x 32 tiles; X band with 1 m pixels takes 8 x 8 at 1 to 2 km and
32 x 32 from 10 km. The range profiles are read with cubic Lagrange interpolation (four samples) or linear
interpolation (two). On three 512 by 512 pixel regions of the 2023 Umbra Panama collection, against a float64
backprojection with profiles oversampled 64 times, cubic at upsample=8 (the default) measures -77.5 to -81.7 dB,
cubic at upsample=4 -59.8 to -69.6 dB and linear at upsample=8 -53.7 to -56.4 dB. On simulated 128 x 128 pixel
scenes from 0.5 to 20 km and at 600 km, cubic at upsample=4 measures -67 to -68 dB against a float64
backprojection at 64 times oversampling.

On an Nvidia L4 the CUDA kernel runs at about 100 billion pixel-pulse pairs per second with cubic interpolation and
forms the 12,207 by 8,808 pixel, 15,186-pulse Panama image in 16 s (11 s with linear interpolation); its thread blocks
take their tiles along the grid axis closer to constant range, so that the blocks resident together read the same
range bins from the L2 cache. Factorized backprojection (ImageFormer) is faster above about 1024 to 2048 pixels on a
side and exact backprojection below.

Backends: 'cuda' (CuPy kernel; pinned, overlapped upload), 'cpu' (C++ with OpenMP, vectorized over each tile's
pixels), 'jax' or 'tpu' (fastsar.backproject's JAX path on the grid's points, without the tiling above).
For arbitrary points, bistatic geometry or a DEM surface use fastsar.backproject.
"""
import ctypes
import os

import numpy as np
from . import _warnings
from . import memory as _mem

C = 299792458.0

# ---------------------------------------------------------------------------------------------------- CUDA

_CUDA_SRC = r'''
#include <cuda_fp16.h>
#if defined(HALFPAIR)
typedef uint2 prof_t;         // position i holds the float16 samples i and i + 1 (8 bytes, one load)
#define HALF 1
#elif defined(HALF)
typedef __half2 prof_t;      // the cropped profiles in float16 pairs, scaled per chunk (see to_half)
#define LOAD(a) __half22float2(a)
#else
typedef float2 prof_t;
#define LOAD(a) (a)
#endif
#ifndef PX
#define PX 8
#endif
#ifndef TB
#define TB 128
#endif
#ifndef TX
#define TX 32
#endif
#define TY ((TB * PX) / TX)
extern "C" __global__ void bp_tiles(const prof_t* rc, int P, int W, const int* lo, const double* ant, const double* ref,
                                    const double* cen, int nty, int nx, int ny, float sx, float sy,
                                    float e1x, float e1y, float e1z, float e2x, float e2y, float e2z,
                                    double inv_dr, double kcyc, const float* unscale, float2* out) {
  // one thread block per tile of TX x TY pixels, PX pixels per thread; the tile center's terms for TB pulses at a
  // time are computed in float64 by the block's threads and shared
  __shared__ float s_ux[TB], s_uy[TB], s_uz[TB], s_ir[TB], s_i2[TB], s_tf[TB], s_ph[TB];
  __shared__ int s_ti[TB];
  // consecutive blocks along the grid axis closer to constant range (along1: e1), so that the blocks resident together
  // lie at nearly one range and read the same profile bins from the L2 cache: 1.3 times faster on the Panama image
  // than blocks along range, whose resident blocks spanned the image's whole range window
  // (ALONG1 is a compile-time choice: a run-time flag here cost the kernel 3 per cent on an L4)
#if ALONG1
  const int j = threadIdx.x, ntx = gridDim.x / nty;
  const int bx = blockIdx.x % ntx, by = blockIdx.x / ntx;
  const int b = bx * nty + by;
#else
  const int b = blockIdx.x, j = threadIdx.x;
  const int bx = b / nty, by = b % nty;
#endif
  const double cx = cen[3*b], cy = cen[3*b+1], cz = cen[3*b+2];
  float dx[PX], dy[PX], dz[PX], dd[PX], are[PX], aim[PX];
  int ix[PX], iy[PX];
  #pragma unroll
  for (int m = 0; m < PX; ++m) {
    const int q = m * TB + j, li = q / TY, lj = q % TY;
    ix[m] = bx * TX + li; iy[m] = by * TY + lj;
    const float a = (li - 0.5f * (TX - 1)) * sx, c = (lj - 0.5f * (TY - 1)) * sy;
    dx[m] = a * e1x + c * e2x; dy[m] = a * e1y + c * e2y; dz[m] = a * e1z + c * e2z;
    dd[m] = dx[m]*dx[m] + dy[m]*dy[m] + dz[m]*dz[m];
    are[m] = 0.f; aim[m] = 0.f;
  }
  const float fdr = (float)inv_dr, fk = (float)kcyc;
  for (int p0 = 0; p0 < P; p0 += TB) {
    const int p = p0 + j;
    if (p < P) {
      const double* A = ant + 3*p;
      const double wx = cx - A[0], wy = cy - A[1], wz = cz - A[2];
      const double r = sqrt(wx*wx + wy*wy + wz*wz), ir = 1.0 / r, dR = r - ref[p];
      const double t = dR * inv_dr - lo[p], tf = floor(t), ph = kcyc * dR;
      s_ux[j] = (float)(wx*ir); s_uy[j] = (float)(wy*ir); s_uz[j] = (float)(wz*ir);
      s_ir[j] = (float)(0.5*ir); s_i2[j] = (float)(0.5*ir*ir);
      s_ti[j] = (int)tf; s_tf[j] = (float)(t - tf); s_ph[j] = (float)(ph - rint(ph));
    }
    __syncthreads();
    const int np = min(TB, P - p0);
    for (int k = 0; k < np; ++k) {
      const float ux = s_ux[k], uy = s_uy[k], uz = s_uz[k], hir = s_ir[k], hi2 = s_i2[k], tfk = s_tf[k], phk = s_ph[k];
      const prof_t* row = rc + (long)(p0 + k) * W + s_ti[k];
      #pragma unroll
      for (int m = 0; m < PX; ++m) {
        const float du = dx[m]*ux + dy[m]*uy + dz[m]*uz;
        // |w + d| - |w| to third order in d: du + D2 / (2 r) - du D2 / (2 r^2), D2 = |d|^2 - du^2
        const float del = du + (dd[m] - du*du) * (hir - du * hi2);
        const float t = tfk + del * fdr, fl = floorf(t), w = t - fl;
        const int i = (int)fl;
#ifdef CUBIC
        const float2 a0 = LOAD(row[i - 1]), a1 = LOAD(row[i]), a2 = LOAD(row[i + 1]), a3 = LOAD(row[i + 2]);
        const float wm1 = w - 1.f, wm2 = w - 2.f, wp1 = w + 1.f;
        const float c0 = -w * wm1 * wm2 * (1.f / 6.f), c1 = wp1 * wm1 * wm2 * 0.5f;
        const float c2 = -wp1 * w * wm2 * 0.5f, c3 = wp1 * w * wm1 * (1.f / 6.f);
        const float vre = c0*a0.x + c1*a1.x + c2*a2.x + c3*a3.x, vim = c0*a0.y + c1*a1.y + c2*a2.y + c3*a3.y;
#elif defined(HALFPAIR)
        const uint2 pr = row[i];
        const float2 r0 = __half22float2(*reinterpret_cast<const __half2*>(&pr.x)), r1 = __half22float2(*reinterpret_cast<const __half2*>(&pr.y));
        const float vre = fmaf(w, r1.x - r0.x, r0.x), vim = fmaf(w, r1.y - r0.y, r0.y);
#else
        const float2 r0 = LOAD(row[i]), r1 = LOAD(row[i + 1]);
        const float vre = fmaf(w, r1.x - r0.x, r0.x), vim = fmaf(w, r1.y - r0.y, r0.y);
#endif
        float ph = fmaf(fk, del, phk);
        ph -= rintf(ph);
        float s, c;
        __sincosf(6.283185307179586f * ph, &s, &c);
        are[m] = fmaf(vre, c, fmaf(-vim, s, are[m]));
        aim[m] = fmaf(vre, s, fmaf(vim, c, aim[m]));
      }
    }
    __syncthreads();
  }
#ifdef HALF
  const float us = *unscale;          // the chunk's profile scale, undone once per pixel
#else
  const float us = 1.f;
#endif
  #pragma unroll
  for (int m = 0; m < PX; ++m)
    if (ix[m] < nx && iy[m] < ny) {
      const long o = (long)ix[m] * ny + iy[m];
      out[o] = make_float2(fmaf(are[m], us, out[o].x), fmaf(aim[m], us, out[o].y));
    }
}

// float16 profiles: the chunk's cropped profiles scaled so that their largest magnitude is 2048 (inside the
// float16 range with a margin for the interpolation), the scale and its inverse kept on the device (no host sync)
extern "C" __global__ void half_scale(const float* smax, float* sc) {
  const float m = fmaxf(*smax, 1e-30f);
  sc[0] = 2048.f / m; sc[1] = m / 2048.f;
}
extern "C" __global__ void to_half(const float2* win, const float* sc, long n, __half2* out) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float2 v = win[idx];
  out[idx] = __floats2half2_rn(v.x * sc[0], v.y * sc[0]);
}
// float16 pairs: word i of each profile row holds samples i and i + 1 (the last word repeats the last sample)
extern "C" __global__ void to_half_pair(const float2* win, const float* sc, long n, int W, uint2* out) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const int m = idx % W;
  const float2 v = win[idx], u = win[idx + (m + 1 < W ? 1 : 0)];
  const __half2 a = __floats2half2_rn(v.x * sc[0], v.y * sc[0]), b = __floats2half2_rn(u.x * sc[0], u.y * sc[0]);
  out[idx] = make_uint2(*reinterpret_cast<const unsigned int*>(&a), *reinterpret_cast<const unsigned int*>(&b));
}

// the windowed history of one block of pulses, centered and zero padded to nfft (the bins between stay zero)
extern "C" __global__ void pad_window(const float2* s, const float* wp, const float* wk, int n, int K, int nfft, float2* pad) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)n * K) return;
  const int p = idx / K, k = idx % K, h = K / 2;
  const float g = wp[p] * wk[k];
  const float2 v = s[idx];
  pad[(long)p * nfft + ((k >= h) ? (k - h) : (nfft - h + k))] = make_float2(v.x * g, v.y * g);
}

// the reachable bins of each profile, circularly (the fftshift folded in), scaled by nfft
extern "C" __global__ void crop(const float2* prof, const long long* blo, int n, int nfft, int W, float scale, float2* win) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)n * W) return;
  const int p = idx / W, m = idx % W;
  long long src = blo[p] + m - nfft / 2;
  src = ((src % nfft) + nfft) % nfft;
  const float2 v = prof[(long)p * nfft + src];
  win[idx] = make_float2(v.x * scale, v.y * scale);
}
'''

# ---------------------------------------------------------------------------------------------------- CPU (C++)

_CPU_SRC = r'''
#include <cmath>
#include <cstdlib>
#include <atomic>
#include "par.hpp"
// one task per tile of TX x TY pixels (par.hpp: OpenMP, or std::thread without the runtime); per pulse the tile
// center's terms in float64, then the tile's pixels in float32 in one vectorizable loop (the sines from the vector
// math library)
// the sines by polynomials in cycles (3.7e-9 max error) that vectorize on every target: faster than glibc's vector
// library on x86 and the only vector option on macOS and ARM
#define FASTSAR_POLY_SINCOS 1
#ifdef FASTSAR_POLY_SINCOS
static inline void sincos_cyc_f(float c, float& s, float& co) {
  const float a = std::fabs(c);                      // c in [-0.5, 0.5] cycles
  const float x = a > 0.25f ? 0.5f - a : a;          // folded to [0, 0.25]
  const float x2 = x * x;
  const float sp = x * (6.283185189e+00f + x2 * (-4.134166012e+01f + x2 * (8.160126724e+01f + x2 * (-7.655501843e+01f + x2 * 3.957215334e+01f))));
  const float cp = 9.999999999e-01f + x2 * (-1.973920861e+01f + x2 * (6.493935261e+01f + x2 * (-8.545381044e+01f + x2 * (6.014806081e+01f + x2 * -2.500674980e+01f))));
  s = c < 0.f ? -sp : sp;
  co = a > 0.25f ? -cp : cp;
}
#endif
struct TileScratch {
  float* p = nullptr; size_t n = 0;
  ~TileScratch() { free(p); }
  float* get(size_t need) {
    if (n < need) { free(p); p = (float*)aligned_alloc(64, sizeof(float) * need); n = p ? need : 0; }
    return p;
  }
};
extern "C" int bp_tiles(const float* wre, const float* wim, int P, int W, const int* lo, const double* ant,
                         const double* ref, const double* cen, int ntx, int nty, int TX, int TY, int nx, int ny,
                         float sx, float sy, const float* e1, const float* e2, double inv_dr, double kcyc, int cubic,
                         float* ore, float* oim) {
  const int T = TX * TY;
  std::atomic<int> failed(0);
  par::for_dynamic((long)ntx * nty, 1, [&](long b_) {
    const int b = (int)b_;
    static thread_local TileScratch scratch;
    float* dx = scratch.get((size_t)T * 8);                               // T even: a multiple of 64 bytes
    if (!dx) { failed = 1; return; }
    float *dy = dx + T, *dz = dy + T, *dd = dz + T, *are = dd + T, *aim = are + T, *tt = aim + T, *pp = tt + T;
    {
      const int bx = b / nty, by = b % nty;
      for (int q = 0; q < T; ++q) {
        const int li = q / TY, lj = q % TY;
        const float a = (li - 0.5f * (TX - 1)) * sx, c = (lj - 0.5f * (TY - 1)) * sy;
        dx[q] = a * e1[0] + c * e2[0]; dy[q] = a * e1[1] + c * e2[1]; dz[q] = a * e1[2] + c * e2[2];
        dd[q] = dx[q]*dx[q] + dy[q]*dy[q] + dz[q]*dz[q];
        are[q] = 0.f; aim[q] = 0.f;
      }
      const double cx = cen[3*b], cy = cen[3*b+1], cz = cen[3*b+2];
      for (int p = 0; p < P; ++p) {
        const double* A = ant + 3*p;
        const double wx = cx - A[0], wy = cy - A[1], wz = cz - A[2];
        const double r = std::sqrt(wx*wx + wy*wy + wz*wz), ir = 1.0 / r, dR = r - ref[p];
        const double t0 = dR * inv_dr - lo[p], tf0 = std::floor(t0), ph0 = kcyc * dR;
        const float ux = (float)(wx*ir), uy = (float)(wy*ir), uz = (float)(wz*ir), hir = (float)(0.5*ir);
        const float hi2 = (float)(0.5*ir*ir);
        const float tfk = (float)(t0 - tf0), phk = (float)(ph0 - std::nearbyint(ph0));
        const float fdr = (float)inv_dr, fk = (float)kcyc;
        const long base = (long)p * W + (long)tf0;
        const float* rr = wre + base;
        const float* ri = wim + base;
        #pragma omp simd
        for (int q = 0; q < T; ++q) {
          const float du = dx[q]*ux + dy[q]*uy + dz[q]*uz;
          // |w + d| - |w| to third order in d: du + D2 / (2 r) - du D2 / (2 r^2), D2 = |d|^2 - du^2
          const float del = du + (dd[q] - du*du) * (hir - du * hi2);
          tt[q] = tfk + del * fdr;
          float ph = phk + fk * del;
#ifdef FASTSAR_POLY_SINCOS
          pp[q] = ph - std::nearbyint(ph);
#else
          pp[q] = 6.283185307179586f * (ph - std::nearbyint(ph));
#endif
        }
        if (cubic) {
          #pragma omp simd
          for (int q = 0; q < T; ++q) {
            const float fl = std::floor(tt[q]), w = tt[q] - fl;
            const int i = (int)fl;
            const float wm1 = w - 1.f, wm2 = w - 2.f, wp1 = w + 1.f;
            const float c0 = -w * wm1 * wm2 * (1.f / 6.f), c1 = wp1 * wm1 * wm2 * 0.5f;
            const float c2 = -wp1 * w * wm2 * 0.5f, c3 = wp1 * w * wm1 * (1.f / 6.f);
            const float vre = c0*rr[i-1] + c1*rr[i] + c2*rr[i+1] + c3*rr[i+2];
            const float vim = c0*ri[i-1] + c1*ri[i] + c2*ri[i+1] + c3*ri[i+2];
#ifdef FASTSAR_POLY_SINCOS
            float s, c; sincos_cyc_f(pp[q], s, c);
#else
            const float s = std::sin(pp[q]), c = std::cos(pp[q]);
#endif
            are[q] += vre * c - vim * s;
            aim[q] += vre * s + vim * c;
          }
        } else {
          #pragma omp simd
          for (int q = 0; q < T; ++q) {
            const float fl = std::floor(tt[q]), w = tt[q] - fl;
            const int i = (int)fl;
            const float vre = rr[i] + w * (rr[i+1] - rr[i]), vim = ri[i] + w * (ri[i+1] - ri[i]);
#ifdef FASTSAR_POLY_SINCOS
            float s, c; sincos_cyc_f(pp[q], s, c);
#else
            const float s = std::sin(pp[q]), c = std::cos(pp[q]);
#endif
            are[q] += vre * c - vim * s;
            aim[q] += vre * s + vim * c;
          }
        }
      }
      for (int q = 0; q < T; ++q) {
        const int ix = bx * TX + q / TY, iy = by * TY + q % TY;
        if (ix < nx && iy < ny) { ore[(long)ix * ny + iy] += are[q]; oim[(long)ix * ny + iy] += aim[q]; }
      }
    }
  });
  return failed.load();
}
'''
_cpu_lib = None


def _cpu():
    global _cpu_lib
    if _cpu_lib is None:
        from ._build import shared_object, default_flags
        # -ffast-math is always added: without it the sines and cosines do not vectorize (libmvec)
        flags = default_flags() + ['-ffast-math']
        L = ctypes.CDLL(shared_object('exact_cpu', _CPU_SRC, flags))
        f32 = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
        f64 = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        i32 = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
        ci, cd, cf = ctypes.c_int, ctypes.c_double, ctypes.c_float
        L.bp_tiles.argtypes = [f32, f32, ci, ci, i32, f64, f64, f64, ci, ci, ci, ci, ci, ci, cf, cf, f32, f32, cd, cd, ci, f32, f32]
        L.bp_tiles.restype = ci
        _cpu_lib = L
    return _cpu_lib


def _threads():
    """CPU threads for the range FFTs: the CPUs this process may run on, at most OMP_NUM_THREADS."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    omp = os.environ.get('OMP_NUM_THREADS', '').strip()
    if omp.isdigit() and int(omp) > 0:
        n = min(n, int(omp))
    return max(n, 1)


# ---------------------------------------------------------------------------------------------------- tiles

# candidate tiles (TX, TY), largest first; on CUDA each has a compile-time thread block of TB threads with PX pixels
# per thread (TY = TB * PX / TX)
TILES = {'cpu': ((32, 32), (16, 16), (8, 8), (4, 4)), 'cuda': ((32, 32), (16, 16), (8, 16), (8, 8)),
         'metal': ((32, 32), (16, 16), (8, 16), (8, 8))}
CUDA_BLOCKS = {(32, 32): (128, 8), (16, 16): (128, 2), (8, 16): (128, 1), (8, 8): (64, 1)}     # (TB, PX)
PHASE_LIMIT = 3e-4          # rad: the largest predicted phase error of the range expansion a tile may have


def _integer(v, name, least):
    try:
        ok = not isinstance(v, (bool, np.bool_)) and np.isscalar(v) and np.isfinite(v) and int(v) == v and v >= least
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError(f'{name} must be an integer of at least {least}, got {v!r}')
    return int(v)


def _number(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def _distance_to_rectangle(ant, x0, e1, e2, a0, a1, b0, b1):
    """Per pulse the distance from ant [P, 3] to the rectangle x0 + a e1 + b e2, a0 <= a <= a1, b0 <= b <= b1 (e1, e2
    orthonormal): the antenna projected onto the plane, its plane coordinates clamped into the rectangle. The distance
    is convex on the plane, so this is its exact minimum."""
    v = ant - x0
    a = np.clip(v @ e1, a0, a1)
    b = np.clip(v @ e2, b0, b1)
    return np.linalg.norm(v - a[:, None] * e1 - b[:, None] * e2, axis=1)


# ---------------------------------------------------------------------------------------------------- former

PROBE = 32               # cuda ExactFormer: chunks between two timings of the tile orders


class ExactFormer:
    """Exact backprojection onto the grid of form_image, set up once for a collection geometry. former(S) ->
    complex64 image [nx, ny]. ant [P, 3] antenna phase centers (monostatic), fmin, df, K the frequency samples,
    ref [P] the range each pulse is referenced to (default |ant|, the distance to the origin), center a point the
    grid is centered on (default the origin). interp 'cubic' (default) or 'linear'; upsample the range
    oversampling (default 8); chunk the pulses range compressed at a time. backend: 'auto', 'cpu', 'cuda', 'jax'
    ('tpu' runs the jax program) or 'metal' (Apple GPUs; experimental, with an ExperimentalWarning, and never chosen
    by 'auto').

    The tile size is chosen per former from the predicted error of the range expansion (module docstring) and kept
    as former.tile (TX, TY), with the prediction as former.predicted_error_db. Calls of one former from several threads
    take turns (the cuda backend reuses its page-locked upload buffers); for images at the same time, give each thread a former."""

    def __init__(self, ant, fmin, df, K, nx, ny, spx, spy, e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0), *, backend='auto',
                 window=True, interp='cubic', upsample=None, ref=None, center=None, chunk=1024, profiles='auto'):
        from .api import _backend, _check_flag, _check_positions, _check_grid, _warn_if_low, _window, _Turn
        window = _check_flag('window', window)
        self._turn = _Turn()                 # calls of this former take turns (__call__)
        self._device = None                  # (cuda: the device it was made on, where its calls run)
        if interp not in ('cubic', 'linear'):
            raise ValueError(f"interp must be 'cubic' or 'linear', got {interp!r}")
        if profiles not in ('auto', 'float32', 'float16', 'float16-pair'):
            raise ValueError(f"profiles must be 'auto', 'float32', 'float16' or 'float16-pair', got {profiles!r}")
        if profiles == 'float16-pair' and interp != 'linear':
            raise ValueError("profiles='float16-pair' applies to interp='linear'")
        # cuda keeps the cropped range profiles in float16 for linear interpolation on large grids (the rounding,
        # -70 dB and below per sample, is far under the linear kernel's error): the saving is in the pixel gather,
        # so it pays where the gather dominates the call, 4 to 6 per cent on 8192 by 8192 grids and 9 per cent on
        # the 12,207 by 8,808 Panama image on an L4, and it costs up to 3 per cent on 4096 by 4096 grids, where the
        # per-chunk scaling of the profiles is the larger term (twelve held-out collections, release 0.1.7). Cubic
        # interpolation keeps float32, whose -67 dB images would lose 0.5 dB; the CPU and Metal kernels read float32.
        self.profiles = ('float16' if interp == 'linear' and nx * ny >= 1 << 25 else 'float32') if profiles == 'auto' else profiles
        self.ant = _check_positions(ant)
        self.P = len(self.ant)
        self.K = _integer(K, 'K (frequency samples per pulse)', 2)
        if not (np.isfinite(_number(fmin)) and np.isfinite(_number(df)) and _number(df) > 0):
            raise ValueError(f'fmin must be a finite frequency and df a positive frequency spacing in Hz, got {fmin} and {df}')
        fmin, df = float(fmin), float(df)
        _warn_if_low(fmin, df, self.K)
        nx, ny, e1, e2 = _check_grid(nx, ny, spx, spy, e1, e2)
        self.nx, self.ny, self.spx, self.spy = int(nx), int(ny), float(spx), float(spy)
        self.e1, self.e2 = np.asarray(e1, np.float64), np.asarray(e2, np.float64)
        if center is None:
            self.center = np.zeros(3)
        else:
            try:
                self.center = np.asarray(center, np.float64)
            except (TypeError, ValueError):
                raise ValueError(f'center must be a point (a finite 3-vector) in meters, got {center!r}') from None
            if self.center.shape != (3,) or not np.isfinite(self.center).all():
                raise ValueError(f'center must be a point (a finite 3-vector) in meters, got {center!r}')
        if ref is None:
            self.ref = np.linalg.norm(self.ant, axis=1)
        else:
            try:
                self.ref = np.asarray(ref, np.float64)
            except (TypeError, ValueError):
                raise ValueError('ref must be a range per pulse in meters') from None
            if self.ref.shape != (self.P,):
                raise ValueError(f'ref must hold one range per pulse, shape ({self.P},), got {self.ref.shape}')
            if not np.isfinite(self.ref).all():
                raise ValueError(f'ref has non-finite values (NaN or inf), the first in pulse {int(np.argmax(~np.isfinite(self.ref)))}')
        self.cubic = interp == 'cubic'
        self.upsample = 8 if upsample is None else _integer(upsample, 'upsample', 1)
        self.chunk = _integer(chunk, 'chunk', 1)
        b = _backend(backend)                                # 'auto' never takes Metal, which is experimental
        if b == 'metal':
            _warnings.experimental('metal')
        self.backend = 'jax' if b == 'tpu' else b
        self.fmin, self.df, self.window = fmin, df, window
        self.nfft = 1 << int(np.ceil(np.log2(self.upsample * self.K)))
        self.inv_dr = 2.0 * df * self.nfft / C
        self.kcyc = 2.0 * (fmin + (self.K // 2) * df) / C
        self.wp, self.wk = _window(self.P, self.K) if window else (np.ones(self.P), np.ones(self.K))
        self.tile = self.predicted_error_db = None
        if self.backend == 'jax':
            return
        self._choose_tile()
        self.ntx, self.nty = -(-nx // self.tx), -(-ny // self.ty)
        x0 = self.center + (-nx / 2.0) * spx * self.e1 + (-ny / 2.0) * spy * self.e2          # pixel (0, 0)
        bi = (np.arange(self.ntx) * self.tx + 0.5 * (self.tx - 1))[:, None, None]
        bj = (np.arange(self.nty) * self.ty + 0.5 * (self.ty - 1))[None, :, None]
        self.cen = np.ascontiguousarray((x0 + bi * spx * self.e1 + bj * spy * self.e2).reshape(-1, 3))
        # the bins each pulse can reach: the grid with a tile of margin (the last tiles hang past it), nearest by
        # projection and clamping, farthest at a corner; then the expansion's error and the interpolation's taps
        mx, my = self.tx * spx, self.ty * spy
        a0, a1, b0, b1 = -mx, (nx - 1) * spx + mx, -my, (ny - 1) * spy + my
        near = _distance_to_rectangle(self.ant, x0, self.e1, self.e2, a0, a1, b0, b1)
        corners = np.array([x0 + a * self.e1 + b * self.e2 for a in (a0, a1) for b in (b0, b1)])
        far = np.linalg.norm(corners[None] - self.ant[:, None], axis=2).max(1)
        slack = 4 + int(np.ceil(self._expansion_m * self.inv_dr))
        blo = np.floor((near - self.ref) * self.inv_dr).astype(np.int64) + self.nfft // 2 - slack
        bhi = np.ceil((far - self.ref) * self.inv_dr).astype(np.int64) + self.nfft // 2 + slack
        self.W = int((bhi - blo).max()) + 4
        # the window may wrap past nfft for the pixels of the last tiles that hang past the grid (discarded); the
        # grid itself must fit in one period of the profiles, c / (2 df)
        near0 = _distance_to_rectangle(self.ant, x0, self.e1, self.e2, 0.0, (nx - 1) * spx, 0.0, (ny - 1) * spy)
        far0 = np.linalg.norm(np.array([x0 + a * self.e1 + b * self.e2 for a in (0.0, (nx - 1) * spx)
                                         for b in (0.0, (ny - 1) * spy)])[None] - self.ant[:, None], axis=2).max(1)
        need = int((np.ceil(far0 * self.inv_dr) - np.floor(near0 * self.inv_dr)).max()) + 2 * slack + 4
        if need > self.nfft:
            raise ValueError(f'the grid spans up to {float((far0 - near0).max()):.1f} m of range from one pulse, more than '
                             f'this collection resolves without ambiguity (c / (2 df) = {C / (2 * df):.1f} m less the '
                             f'interpolation margin: the grid needs {need} of the {self.nfft} range bins at '
                             f'upsample={self.upsample}); form a smaller grid (or several) or use samples spaced more '
                             'finely in frequency')
        self.blo = blo
        self.lo = (blo - self.nfft // 2).astype(np.int32)
        if self.backend == 'cuda':
            self._setup_cuda()

    def _choose_tile(self):
        """The largest tile whose predicted phase error stays below PHASE_LIMIT. The pixel offset d from the tile
        center enters through a series in |d| / r, kept to third order; the next term is bounded by h^4 / (2 r^3)
        (h the tile's half-diagonal, r the smallest center-to-antenna distance), a phase of 4 pi f_max / c times that."""
        nx, ny, spx, spy = self.nx, self.ny, self.spx, self.spy
        x0 = self.center + (-nx / 2.0) * spx * self.e1 + (-ny / 2.0) * spy * self.e2
        rmin = float(_distance_to_rectangle(self.ant, x0, self.e1, self.e2, 0.0, (nx - 1) * spx, 0.0, (ny - 1) * spy).min())
        kmax = 4 * np.pi * (self.fmin + (self.K - 1) * self.df) / C
        best = None
        for tx, ty in TILES[self.backend]:
            h = 0.5 * np.hypot((tx - 1) * spx, (ty - 1) * spy)
            r = rmin - h                 # a tile center lies within h of a pixel of the grid
            if r < 4 * h:               # the series is not used this close to the antenna
                continue
            err = h ** 4 / (2 * r ** 3)
            best = (tx, ty, err, kmax * err)
            if kmax * err <= PHASE_LIMIT:
                break
        if best is None:
            raise ValueError(f'the grid comes within {rmin:.1f} m of the antenna, too close for the tiled range expansion '
                             f'of ExactFormer; use fastsar.backproject on fastsar.plane_points of the grid')
        self.tx, self.ty, self._expansion_m, phase = best
        self.tile = (self.tx, self.ty)
        self.predicted_error_db = float(20 * np.log10(max(phase, 1e-30)))
        if phase > PHASE_LIMIT:
            _warnings.warn(f'ExactFormer: at {rmin:.0f} m from the antenna, even {self.tx} by {self.ty} pixel tiles leave a '
                           f'predicted phase error of {phase:.1e} rad ({self.predicted_error_db:.1f} dB) from the range '
                           'expansion; fastsar.backproject on fastsar.plane_points of the grid is exact at any range')

    # ---------------------------------------------------------------- CUDA
    def _setup_cuda(self):
        import cupy as cp
        self._device = int(cp.cuda.Device().id)
        self._tb, px = CUDA_BLOCKS[self.tile]
        opts = ('-use_fast_math', f'-DPX={px}', f'-DTB={self._tb}', f'-DTX={self.tx}') + (('-DCUBIC',) if self.cubic else ()) + {'float32': (), 'float16': ('-DHALF',), 'float16-pair': ('-DHALFPAIR',)}[self.profiles]
        m = cp.RawModule(code=_CUDA_SRC, options=opts + ('-DALONG1=0',))
        m1 = cp.RawModule(code=_CUDA_SRC, options=opts + ('-DALONG1=1',))
        # the backprojection kernel in each tile order (ALONG1 compiled in: a run-time flag cost 3 per cent on an L4)
        self._k_bp = (m.get_function('bp_tiles'), m1.get_function('bp_tiles'))
        self._k_pad, self._k_crop = m.get_function('pad_window'), m.get_function('crop')
        self._k_half = None if self.profiles == 'float32' else (m.get_function('half_scale'), m.get_function('to_half' if self.profiles == 'float16' else 'to_half_pair'))
        self._d = dict(cen=cp.asarray(self.cen), blo=cp.asarray(self.blo), lo=cp.asarray(self.lo), ant=cp.asarray(self.ant),
                       ref=cp.asarray(self.ref), wp=cp.asarray(self.wp, cp.float32), wk=cp.asarray(self.wk, cp.float32),
                       sc=cp.ones(2, cp.float32))         # float16 profiles: the chunk's scale and its inverse
        ch = min(self.chunk, self.P)
        self._pin = [cp.cuda.alloc_pinned_memory(ch * self.K * 8) for _ in range(2)]
        self._hbuf = [np.frombuffer(b, np.complex64, ch * self.K).reshape(ch, self.K) for b in self._pin]
        self._stream = cp.cuda.Stream(non_blocking=True)
        # the first guess of the tile order: the grid axis closer to constant range, the one less aligned with the line
        # of sight at mid-aperture; _form_cuda then times both orders (PROBE)
        cp.cuda.get_current_stream().synchronize()     # the tables are complete, whatever stream a call runs on
        los = self.ant[self.P // 2] - self.center
        self._along1 = int(abs(los @ self.e1) <= abs(los @ self.e2))
        self.probe_ms = []                   # (chunk, ms in order 0, ms in order 1) of each probe, for diagnostics

    def _form_cuda(self, S, check=False):
        try:
            return self._run_cuda(S, check)
        finally:
            self._stream.synchronize()       # a call that raised may have left a copy under way, from buffers the next
            # call fills into blocks already back in the pool

    def _run_cuda(self, S, check):
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()      # blocks cached by earlier calls or other formers
        P, K, nfft, W, d = self.P, self.K, self.nfft, self.W, self._d
        ch = min(self.chunk, P)
        on_device = not isinstance(S, np.ndarray)          # a CuPy history is read in place
        out = cp.zeros((self.nx, self.ny), cp.complex64)
        dev = [] if on_device else [cp.empty((ch, K), cp.complex64) for _ in range(2)]
        pad = cp.zeros((ch, nfft), cp.complex64)
        win = cp.empty((ch, W), cp.complex64)
        half = self._k_half is not None
        if half:                                 # float16 pairs (or pairs of pairs), stored in the bits of a float32 (float64) array
            winh = cp.empty((ch, W), cp.float32 if self.profiles == 'float16' else cp.float64)
            mag, smax = cp.empty((ch, W), cp.float32), cp.empty((), cp.float32)
        chunks = [(p0, min(P, p0 + ch)) for p0 in range(0, P, ch)]
        used = [None, None]
        bad = cp.zeros((), cp.bool_)            # a non-finite sample seen (read once, at the end)
        # dev may be blocks of the pool that work already queued (another thread's, or the caller's own) still uses
        self._stream.wait_event(cp.cuda.get_current_stream().record())

        def stage(i):        # host copy into a pinned buffer, then an asynchronous upload on the copy stream
            if on_device:
                return None
            p0, p1 = chunks[i]
            b = i % 2
            if used[b] is not None:
                used[b].synchronize()        # this buffer's previous upload has been consumed
            np.copyto(self._hbuf[b][:p1 - p0], S[p0:p1])
            dev[b][:p1 - p0].set(self._hbuf[b][:p1 - p0], stream=self._stream)
            e = cp.cuda.Event()
            e.record(self._stream)
            return e

        f32 = np.float32
        # tile order: the second and third chunks run in the two orders between events, and from the first chunk at
        # which both pairs of events have completed (asked, never waited for: the host stays a chunk or two ahead of
        # the device, so usually the fifth or sixth) the faster order is kept; every PROBE chunks another pair, its
        # orders alternated, checks the choice. Both orders give the same image bit for bit (each pixel's sum runs in
        # one thread in pulse order). The mid-aperture guess serves until the first choice; a call of fewer than five
        # chunks, which no choice can reach, keeps 0.1.4's order. The guess alone was not reliable (a 212,858-pulse
        # Capella spotlight on an L4 ran 3 percent slower in the guessed order than in 0.1.4's, and two short calls
        # 2 to 3 percent slower), and applying a choice only when the next pair came round left most of a 50-chunk
        # call in the wrong order; a host wait on the events cost small images 1 to 2 percent.
        along1 = self._along1 if len(chunks) >= 5 else 0
        probe, pending, nprobe, first = {}, None, 0, None
        self.probe_ms = []
        up = stage(0)
        for i, (p0, p1) in enumerate(chunks):
            n, b = p1 - p0, i % 2
            if up is not None:
                cp.cuda.get_current_stream().wait_event(up)
            src = S[p0:p1] if on_device else dev[b]
            self._k_pad((-(-n * K // 256),), (256,), (src, d['wp'][p0:p1], d['wk'], np.int32(n), np.int32(K), np.int32(nfft), pad))
            if check:
                bad |= ~cp.isfinite(src[:n].sum())
            used[b] = cp.cuda.Event()
            used[b].record()
            if i + 1 < len(chunks):
                up = stage(i + 1)            # overlaps the FFT and backprojection below
            prof = cp.fft.ifft(pad[:n], axis=1)      # CuPy's plan cache keeps the plan (memory.cuda_release frees it)
            self._k_crop((-(-n * W // 256),), (256,), (prof, d['blo'][p0:p1], np.int32(n), np.int32(nfft), np.int32(W), f32(nfft), win))
            del prof
            if half:
                cp.abs(win[:n], out=mag[:n])
                cp.amax(mag[:n], out=smax)
                self._k_half[0]((1,), (1,), (smax, d['sc']))
                if self.profiles == 'float16':
                    self._k_half[1]((-(-n * W // 256),), (256,), (win, d['sc'], np.int64(n * W), winh))
                else:
                    self._k_half[1]((-(-n * W // 256),), (256,), (win, d['sc'], np.int64(n * W), np.int32(W), winh))
            rc = winh if half else win
            if pending is not None and pending[0][1].done and pending[1][1].done:     # the last pair's events
                t0, t1 = (cp.cuda.get_elapsed_time(*pending[k]) for k in (0, 1))
                self.probe_ms.append((pending[2], round(t0, 3), round(t1, 3)))
                along1, pending = int(t1 < t0), None
            j = i % PROBE
            # a pair is timed when it is whole (both chunks full), no pair is still pending, and at least two chunks
            # follow it; the second chunk only with the first
            timed = (j == 1 and n == ch and pending is None and i + 4 <= len(chunks)) or (j == 2 and first == i - 1)
            if timed:
                first = i if j == 1 else first
                order = (j - 1) ^ (nprobe & 1)
                probe[order] = (cp.cuda.Event(), cp.cuda.Event())
                probe[order][0].record()
            else:
                order = along1
            self._k_bp[order]((self.ntx * self.nty,), (self._tb,),
                       (rc, np.int32(n), np.int32(W), d['lo'][p0:p1], d['ant'][p0:p1], d['ref'][p0:p1], d['cen'],
                        np.int32(self.nty), np.int32(self.nx), np.int32(self.ny), f32(self.spx), f32(self.spy),
                        f32(self.e1[0]), f32(self.e1[1]), f32(self.e1[2]), f32(self.e2[0]), f32(self.e2[1]), f32(self.e2[2]),
                        np.float64(self.inv_dr), np.float64(self.kcyc), d['sc'][1:], out))
            if timed:
                probe[order][1].record()
                if j == 2:
                    pending, probe, first, nprobe = (probe[0], probe[1], i - 1), {}, None, nprobe + 1
        if check and bool(bad):
            from .api import _check_history
            _check_history(S if isinstance(S, np.ndarray) else cp.asnumpy(S))       # raises, naming the first pulse
        from .api import _to_host
        img = _to_host(out)                  # through pinned memory, as ImageFormer returns its image
        if pending is not None:              # a pair the call ended on, complete with the copy: for the diagnostics
            t0, t1 = (cp.cuda.get_elapsed_time(*pending[k]) for k in (0, 1))
            self.probe_ms.append((pending[2], round(t0, 3), round(t1, 3)))
        return img

    # ---------------------------------------------------------------- CPU
    def _form_cpu(self, S):
        import scipy.fft
        L = _cpu()
        P, K, nfft, W, ch = self.P, self.K, self.nfft, self.W, self.chunk
        h = K // 2
        ore = np.zeros(self.nx * self.ny, np.float32)
        oim = np.zeros(self.nx * self.ny, np.float32)
        workers = _threads()
        e1, e2 = self.e1.astype(np.float32), self.e2.astype(np.float32)
        cols = np.arange(W)
        for p0 in range(0, P, ch):
            p1 = min(P, p0 + ch)
            n = p1 - p0
            s = S[p0:p1] * (self.wp[p0:p1, None] * self.wk[None, :]).astype(np.float32)
            pad = np.zeros((n, nfft), np.complex64)
            pad[:, :K - h] = s[:, h:]
            pad[:, nfft - h:] = s[:, :h]
            prof = scipy.fft.ifft(pad, axis=1, workers=workers, overwrite_x=True)
            idx = (self.blo[p0:p1, None] + cols[None, :] - nfft // 2) % nfft
            win = np.take_along_axis(prof, idx, axis=1) * nfft
            if L.bp_tiles(np.ascontiguousarray(win.real, np.float32), np.ascontiguousarray(win.imag, np.float32), n, W,
                          np.ascontiguousarray(self.lo[p0:p1]), np.ascontiguousarray(self.ant[p0:p1]),
                          np.ascontiguousarray(self.ref[p0:p1]), self.cen, self.ntx, self.nty, self.tx, self.ty, self.nx,
                          self.ny, self.spx, self.spy, e1, e2, self.inv_dr, self.kcyc, int(self.cubic), ore, oim):
                raise MemoryError('ExactFormer cpu: a thread could not allocate its tile buffers')
        return (ore + 1j * oim).astype(np.complex64).reshape(self.nx, self.ny)

    # ---------------------------------------------------------------- Metal (Apple GPUs)
    def _form_metal(self, S):
        import ctypes
        import scipy.fft
        from . import metal
        ctx, tb = metal.pipeline(self.tx, self.ty, self.cubic)
        L = metal._bridge()
        P, K, nfft, W = self.P, self.K, self.nfft, self.W
        ntiles = self.ntx * self.nty
        ch = max(32, min(self.chunk, int(2.5e8 // (ntiles * 36))))       # the per-tile terms of a chunk within 250 MB
        h = K // 2
        workers = _threads()
        e1, e2 = self.e1.astype(np.float32), self.e2.astype(np.float32)
        cols = np.arange(W)
        image = L.fsm_image_begin(ctx, self.nx * self.ny)
        if not image:
            raise MemoryError('ExactFormer metal: the image buffer could not be allocated')
        err = ctypes.create_string_buffer(1024)
        for p0 in range(0, P, ch):
            p1 = min(P, p0 + ch)
            n = p1 - p0
            s = S[p0:p1] * (self.wp[p0:p1, None] * self.wk[None, :]).astype(np.float32)
            pad = np.zeros((n, nfft), np.complex64)
            pad[:, :K - h] = s[:, h:]
            pad[:, nfft - h:] = s[:, :h]
            prof = scipy.fft.ifft(pad, axis=1, workers=workers, overwrite_x=True)
            idx = (self.blo[p0:p1, None] + cols[None, :] - nfft // 2) % nfft
            win = np.ascontiguousarray((np.take_along_axis(prof, idx, axis=1) * nfft).astype(np.complex64))
            terms, ti = metal.tile_terms(self.cen, self.ant[p0:p1], self.ref[p0:p1], self.lo[p0:p1], self.inv_dr, self.kcyc)
            rc = win.view(np.float32)
            if L.fsm_bp_tiles(ctx, image, rc, n, W, np.ascontiguousarray(terms), np.ascontiguousarray(ti), ntiles, self.nty,
                              self.tx, self.ty, self.nx, self.ny, self.spx, self.spy, e1, e2, self.inv_dr, self.kcyc,
                              int(self.cubic), err, 1024):
                raise RuntimeError(f'ExactFormer metal: {err.value.decode()}')
        out = np.zeros(self.nx * self.ny * 2, np.float32)
        L.fsm_image_end(image, out)
        return out.view(np.complex64).reshape(self.nx, self.ny)

    # ---------------------------------------------------------------- memory
    def memory(self):
        """What a call needs on this former's device and what is free: dict(backend, needed, available, full_speed,
        parts) in bytes, as ImageFormer.memory(). cuda: device memory for the pulse chunks (two uploaded histories,
        the padded block, its inverse FFT and cuFFT's workspace, the cropped profiles), the image and the geometry;
        cpu: host memory for the same per-chunk arrays and the image; jax: fastsar.backproject's arrays, estimated."""
        from . import memory as _mem
        ch = min(self.chunk, self.P)
        npix = self.nx * self.ny
        if self.backend == 'jax':
            from .bp import BLOCK
            nfft = 1 << int(np.ceil(np.log2(self.upsample * (4 if self.cubic else 1) * self.K)))
            npts = -(-npix // BLOCK) * BLOCK
            pc = min(256, self.P)
            parts = dict(points=npts * 3 * 4, image=npts * 8 * 2, profiles=pc * nfft * 8 * 3,
                         centers=pc * (npts // BLOCK) * 4 * 8, step=npts * 4 * 8)
        else:
            geo = self.cen.nbytes + self.P * (3 * 8 + 8 + 8 + 4 + 8)
            if self.backend == 'cuda':
                parts = dict(histories=2 * ch * self.K * 8, padded=ch * self.nfft * 8,
                             fft=2 * ch * self.nfft * 8, window=ch * self.W * {'float32': 8, 'float16': 16, 'float16-pair': 20}[self.profiles], image=npix * 8, geometry=geo)
            else:
                parts = dict(history=ch * self.K * 8 * 2, padded=ch * self.nfft * 8, fft=ch * self.nfft * 8,
                             window=ch * self.W * (8 + 8 + 8 + 8), image=npix * 4 * 2 + npix * 8 * 2, geometry=geo)
        need = float(sum(parts.values()))
        avail = _mem.device_available(self.backend)
        return dict(backend=self.backend, needed=need, available=avail, full_speed=need <= avail, parts=parts)

    # ---------------------------------------------------------------- call
    def __call__(self, S):
        """S [P, K] complex phase history (numpy, or cupy on the cuda backend) -> complex64 image [nx, ny]. Calls of one
        former from several threads take turns (they share its upload buffers)."""
        from ._xp import here, on_device
        with self._turn, on_device(self._device):
            return self._call(here(S))

    def _call(self, S):
        from .api import _check_history
        if not (self.backend == 'cuda' and type(S).__module__.startswith('cupy')):
            S = np.asarray(S)
        if self.backend == 'cuda' and isinstance(S, np.ndarray):     # the scan for NaN and inf runs on the GPU
            return self._form(_check_history(S, self.P, finite=False), check=True)
        return self._form(_check_history(S, self.P))

    def _form(self, S, check=False):
        """S already checked (form_image checks it once); check: scan for non-finite samples on the GPU."""
        if S.shape[1] != self.K:
            raise ValueError(f'phase history must have {self.K} samples per pulse, got {S.shape[1]}')
        S = S.astype(np.complex64, copy=False)
        if self.backend == 'cuda':
            if not isinstance(S, np.ndarray):
                import cupy as cp
                S = cp.ascontiguousarray(S)
            import cupy as cp
            while True:
                try:
                    return self._form_cuda(S, check)
                except cp.cuda.memory.OutOfMemoryError:
                    if self.chunk <= 64:
                        raise
                    _mem.cuda_release()     # cached blocks and FFT plans back to the device
                    self.chunk //= 2        # memory held elsewhere (another former, JAX): fewer pulses per chunk
                    _mem._warn(f'cuda: out of GPU memory; ExactFormer continues with {self.chunk} pulses per chunk '
                               f'({_mem._gb(_mem.cuda_free())} free)')
        if self.backend == 'cpu':
            return self._form_cpu(S)
        if self.backend == 'metal':
            return self._form_metal(S)
        from .bp import backproject, plane_points
        pts = plane_points(self.nx, self.ny, self.spx, self.spy, self.e1, self.e2) + self.center
        # linear interpolation only: 4 times the oversampling stands in for cubic interpolation's accuracy
        return backproject(S, self.ant, self.fmin, self.df, pts, ref=self.ref, backend='jax',
                           upsample=self.upsample * (4 if self.cubic else 1), window=self.window)
