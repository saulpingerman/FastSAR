"""ScanSAR from raw data: every burst formed by exact backprojection on one map grid, the looks of each beam
combined with the azimuth antenna pattern, the beams flattened and joined.

    out = fastsar.form_scansar('ALPSRS104252900-L1.0', spacing=50.0)          # ALOS PALSAR WB1 or WB2, level 1.0
    fastsar.products.write_geotiff('scene.tif', out['data'], out['transform'], out['crs'])

A ScanSAR radar illuminates one beam (sub-swath) for a burst of a few hundred pulses, then the next, and returns
to a beam before the ground it left has passed out of its azimuth beam: a point is seen by several bursts of one
beam, each time through a different part of the azimuth pattern and over a different part of its Doppler history.
A burst is a short aperture (0.15 s, 1 km for PALSAR) that resolves lambda r / (2 L) along track (about 100 m)
over the whole footprint of the azimuth beam (20 km), so its image is formed directly on the output grid:
fastsar.backproject on the map pixels inside the burst's footprint, whose heights are the ellipsoid's, a constant
or a DEM's (the image is then terrain corrected by construction). No azimuth spectrum is unfolded and no burst is
resampled; the geometry is the pulse's own (orbit state vectors, range gate, line times).

Footprint of a burst: the pixels whose slant range at mid burst lies in the burst's range window, and whose sine
of the look angle from the zero-Doppler plane, u = v . (x - a) / (|v| |x - a|), lies within azimuth_fraction of the
band the PRF samples, |u - u_c| <= azimuth_fraction lambda PRF / (4 |v|) (beyond it the burst's image is the
azimuth ambiguity of the main beam).

Looks. Burst b of a beam gives the power p_b(x) = |image_b(x)|^2 (summed over range_looks sub-bands of the chirp),
an estimate of sigma(x) g_b(x) with g_b the two-way power pattern of the azimuth beam at u,
g = sinc^4(L_a (u - u_c) / lambda) for an antenna of length L_a. The beam's estimate is sum_b p_b / sum_b g_b,
which removes the scalloping a plain average of the looks would show. Beams: each beam's estimate is divided by a
smooth range profile (a quadratic in dB of the slant range fitted to the beam's median power, its level set so
that neighbouring beams agree where they overlap), and the beams are averaged in their overlaps with weights
that fall to zero at the edges of each range window. The profile is empirical (it stands for the elevation
pattern, the range spreading and the mean incidence-angle trend of the scene): the result is not radiometrically
calibrated.

Burst interface. A reader supplies `bursts(path)` (a list of dicts with index, beam, prf and valid) and
`read(path, index)` -> (col, meta) with meta's tx, rcv, ref, tx_velocity (local frame), slant_range (near, far) and
burst (the list's entry), and optionally receive (the raw readers' receiver motion, fastsar.backproject's
receive=): io.palsar_bursts and io.read_palsar(burst=) by default, another pair through reader=. The beam center is
one value per burst (a fixed beam); a beam steered within the burst needs it per pulse.

Speed. The map pixels' positions on the surface are computed once for the scene (the projection's inverse on a
coarse grid, interpolated; the surface's heights once per pixel): on 'cpu' before the bursts, on 'cuda' and 'jax'
in bands of rows on worker threads while the bursts form, a burst waiting only for its own rows (on 'cuda' the
interpolation and the conversion to ECF run on the device, the height function on the host). A burst's range
looks are formed in one pass: the geometry of a pixel and a pulse (both legs, the receiver moved to the pixel's own
echo time) is shared by the looks, which differ only in the sub-band's profile and carrier phase; the profiles stay
on the device ('cuda', 'jax'), and on 'cuda' so do the map's positions and the sums of the looks. The beams are
combined on the device on 'cuda' and 'jax' (the host's arithmetic; the medians by sorting there) when it holds the
arrays, else on the host. Pixels go to the kernels in blocks of 256 (16 by 16 on square pixels); on 'jax' in batches
of a fixed number of blocks and pulses padded to a multiple of 64, so that a scene compiles a handful of programs
whatever its bursts' pixel counts. The next bursts are read on worker threads while the current one forms. The TPU
is refused (no ScanSAR kernel for it in this release): JAX's program takes about ten times the CPU's time there.
"""
import functools
import os
import threading
import time

import numpy as np

from . import io
from . import _warnings
from ._xp import one_stream as _one_stream

__all__ = ['form_scansar', 'burst_power', 'footprint', 'pattern']

C = 299792458.0
ANTENNA_LENGTH = {'ALOS': 8.9}          # m, azimuth length of the antenna, by collector
MAX_LOOKS = 8                           # range looks the kernels hold at once
JAX_BLOCKS = 512                        # blocks of 256 pixels per JAX program call
JAX_PULSES = 64                         # a burst's pulses padded to a multiple of this on JAX

# One block of 256 pixels per task: per pulse the block center's terms in float64 (both legs, the range bin, the
# carrier phase of each look), the pixels' offsets in float32 (|w + d| - |w| in the cancellation-free form), the
# receiver moved on by v dtau at each pixel's own delay (zero velocity: no move), then for each look the profile read
# at the shared range bin and its own carrier phase. Out: the sum over the looks of |sum over pulses|^2.
_CPU_SRC = r"""
#include <algorithm>
#include <cmath>
#include "par.hpp"
namespace {
inline void sincos2pi(float x, float& s, float& c) {
  const float ax = std::fabs(x);
  const bool fold = ax > 0.25f;
  const float xf = fold ? std::copysign(0.5f, x) - x : x;
  const float y = 6.283185307f * xf, y2 = y * y;
  s = y * (1.f + y2 * (-1.f/6 + y2 * (1.f/120 + y2 * (-1.f/5040 + y2 * (1.f/362880)))));
  const float cc = 1.f + y2 * (-0.5f + y2 * (1.f/24 + y2 * (-1.f/720 + y2 * (1.f/40320 + y2 * (-1.f/3628800)))));
  c = fold ? -cc : cc;
}
}
extern "C" void scansar_looks_f32(const float* rc, int L, int P, int nfft, const double* tx, const double* rcv,
                                  const double* ref, const double* cen, const float* d, long nb, double inv_dr,
                                  const double* kcyc, const double* rvel, const double* rdel, float* out) {
  const int B = 256, mask = nfft - 1;                       // nfft is a power of two
  const float inv_c = 3.3356409519815204e-9f, f_inv_dr = (float)inv_dr;
  float f_kc[8];
  for (int l = 0; l < L; ++l) f_kc[l] = (float)kcyc[l];
  par::for_dynamic(nb, 4, [&](long b) {
    const double cx = cen[3*b], cy = cen[3*b+1], cz = cen[3*b+2];
    const float* db = d + (long)b * B * 3;
    alignas(64) float dx[B], dy[B], dz[B], dd[B], fr[B], dl[B], cs[B], sn[B];
    alignas(64) int ix[B];
    alignas(64) float are[8][B], aim[8][B];
    for (int j = 0; j < B; ++j) {
      dx[j] = db[3*j]; dy[j] = db[3*j+1]; dz[j] = db[3*j+2];
      dd[j] = dx[j]*dx[j] + dy[j]*dy[j] + dz[j]*dz[j];
    }
    for (int l = 0; l < L; ++l)
      for (int j = 0; j < B; ++j) { are[l][j] = 0.f; aim[l][j] = 0.f; }
    for (int p = 0; p < P; ++p) {
      const double* a = tx + 3*p;
      const double* q = rcv + 3*p;
      const double wx = cx - a[0], wy = cy - a[1], wz = cz - a[2];
      const double vx = cx - q[0], vy = cy - q[1], vz = cz - q[2];
      const double rt_d = std::sqrt(wx*wx + wy*wy + wz*wz), rr_d = std::sqrt(vx*vx + vy*vy + vz*vz);
      const double dR = 0.5 * (rt_d + rr_d) - ref[p];
      const float wtx = (float)wx, wty = (float)wy, wtz = (float)wz, rt = (float)rt_d;
      const float wrx = (float)vx, wry = (float)vy, wrz = (float)vz, rr = (float)rr_d;
      const float rvx = (float)rvel[3*p], rvy = (float)rvel[3*p+1], rvz = (float)rvel[3*p+2];
      const float dtau0 = (float)((rt_d + rr_d) / 299792458.0 - rdel[p]);
      const double t0 = dR * inv_dr + (nfft / 2), tfl = std::floor(t0);
      const int ti = (int)((long)tfl & mask);
      const float tf0 = (float)(t0 - tfl);
      float ph0[8];
      for (int l = 0; l < L; ++l) {
        const double ph = kcyc[l] * dR;
        ph0[l] = (float)(ph - std::nearbyint(ph));
      }
      #pragma omp simd
      for (int j = 0; j < B; ++j) {
        const float dw = dx[j]*wtx + dy[j]*wty + dz[j]*wtz;
        const float del1 = (2.f*dw + dd[j]) / (std::sqrt(std::max(rt*rt + 2.f*dw + dd[j], 0.f)) + rt);
        const float dv = dx[j]*wrx + dy[j]*wry + dz[j]*wrz;
        float del2 = (2.f*dv + dd[j]) / (std::sqrt(std::max(rr*rr + 2.f*dv + dd[j], 0.f)) + rr);
        const float dtau = dtau0 + (del1 + del2) * inv_c;
        const float vb = (rvx*(wrx + dx[j]) + rvy*(wry + dy[j]) + rvz*(wrz + dz[j])) / (rr + del2);
        del2 -= vb * dtau;
        const float del = 0.5f * (del1 + del2);
        const float tt = tf0 + del * f_inv_dr, fl = std::floor(tt);
        ix[j] = ti + (int)fl;
        fr[j] = tt - fl;
        dl[j] = del;
      }
      for (int l = 0; l < L; ++l) {
        const float* pc = rc + 2 * ((long)l * P + p) * nfft;
        const float kc = f_kc[l], p0 = ph0[l];
        #pragma omp simd
        for (int j = 0; j < B; ++j) {
          float ph = p0 + kc * dl[j];
          ph -= std::nearbyint(ph);
          sincos2pi(ph, sn[j], cs[j]);
        }
        float* ar = are[l];
        float* ai = aim[l];
        for (int j = 0; j < B; ++j) {
          const int i = ix[j] & mask, i1 = (i + 1) & mask;
          const float vre = pc[2*i] + fr[j] * (pc[2*i1] - pc[2*i]), vim = pc[2*i+1] + fr[j] * (pc[2*i1+1] - pc[2*i+1]);
          ar[j] += vre * cs[j] - vim * sn[j];
          ai[j] += vre * sn[j] + vim * cs[j];
        }
      }
    }
    for (int j = 0; j < B; ++j) {
      float s = 0.f;
      for (int l = 0; l < L; ++l) s += are[l][j] * are[l][j] + aim[l][j] * aim[l][j];
      out[b*B + j] = s;
    }
  });
}
"""

# The same on the GPU: one thread block per block of pixels, the center terms of 256 pulses at a time in shared
# memory, the looks' sums in registers (NL, the number of looks, is fixed at compile time).
_CUDA_SRC = r"""
extern "C" __global__ void scansar_looks(const float2* rc, int P, int nfft, const double* tx, const double* rcv,
                                         const double* ref, const double* cen, const float* d, double inv_dr,
                                         const double* kcyc, const double* rvel, const double* rdel, float* out) {
  __shared__ float s_wt[256][3], s_rt[256], s_wr[256][3], s_rr[256], s_tf[256], s_rv[256][3], s_dtau[256];
  __shared__ float s_ph[NL][256];
  __shared__ int s_ti[256];
  const int b = blockIdx.x, j = threadIdx.x;
  const double cx = cen[3*b], cy = cen[3*b+1], cz = cen[3*b+2];
  const float dx = d[(b*256 + j)*3], dy = d[(b*256 + j)*3 + 1], dz = d[(b*256 + j)*3 + 2];
  const float dd = dx*dx + dy*dy + dz*dz;
  float are[NL], aim[NL], kc[NL];
  #pragma unroll
  for (int l = 0; l < NL; ++l) { are[l] = 0.f; aim[l] = 0.f; kc[l] = (float)kcyc[l]; }
  for (int p0 = 0; p0 < P; p0 += 256) {
    const int p = p0 + j;
    if (p < P) {
      const double* a = tx + 3*p;
      const double* q = rcv + 3*p;
      double wx = cx - a[0], wy = cy - a[1], wz = cz - a[2];
      double vx = cx - q[0], vy = cy - q[1], vz = cz - q[2];
      double rt = sqrt(wx*wx + wy*wy + wz*wz), rr = sqrt(vx*vx + vy*vy + vz*vz);
      double dR = 0.5 * (rt + rr) - ref[p];
      s_wt[j][0] = (float)wx; s_wt[j][1] = (float)wy; s_wt[j][2] = (float)wz; s_rt[j] = (float)rt;
      s_wr[j][0] = (float)vx; s_wr[j][1] = (float)vy; s_wr[j][2] = (float)vz; s_rr[j] = (float)rr;
      s_rv[j][0] = (float)rvel[3*p]; s_rv[j][1] = (float)rvel[3*p+1]; s_rv[j][2] = (float)rvel[3*p+2];
      s_dtau[j] = (float)((rt + rr) / 299792458.0 - rdel[p]);
      double t = dR * inv_dr + (nfft / 2), tf = floor(t);
      s_ti[j] = (int)tf; s_tf[j] = (float)(t - tf);
      #pragma unroll
      for (int l = 0; l < NL; ++l) { double ph = kcyc[l] * dR; s_ph[l][j] = (float)(ph - rint(ph)); }
    }
    __syncthreads();
    const int np = min(256, P - p0);
    for (int k = 0; k < np; ++k) {
      float dw = dx*s_wt[k][0] + dy*s_wt[k][1] + dz*s_wt[k][2];
      float del1 = (2.f*dw + dd) / (sqrtf(fmaxf(s_rt[k]*s_rt[k] + 2.f*dw + dd, 0.f)) + s_rt[k]);
      float dv = dx*s_wr[k][0] + dy*s_wr[k][1] + dz*s_wr[k][2];
      float del2 = (2.f*dv + dd) / (sqrtf(fmaxf(s_rr[k]*s_rr[k] + 2.f*dv + dd, 0.f)) + s_rr[k]);
      float dtau = s_dtau[k] + (del1 + del2) * 3.3356409519815204e-9f;
      float vb = (s_rv[k][0]*(s_wr[k][0] + dx) + s_rv[k][1]*(s_wr[k][1] + dy) + s_rv[k][2]*(s_wr[k][2] + dz)) / (s_rr[k] + del2);
      del2 -= vb * dtau;
      float del = 0.5f * (del1 + del2);
      float t = s_tf[k] + del * (float)inv_dr, tf = floorf(t);
      int i = (s_ti[k] + (int)tf) % nfft;
      if (i < 0) i += nfft;
      const int i1 = (i + 1 == nfft) ? 0 : i + 1;
      float w = t - tf;
      #pragma unroll
      for (int l = 0; l < NL; ++l) {
        const float2* row = rc + ((long)l * P + p0 + k) * nfft;
        float2 r0 = row[i], r1 = row[i1];
        float vre = r0.x + w * (r1.x - r0.x), vim = r0.y + w * (r1.y - r0.y);
        float ph = s_ph[l][k] + kc[l] * del;
        float s, c;
        sincospif(2.f * (ph - rintf(ph)), &s, &c);
        are[l] += vre * c - vim * s;
        aim[l] += vre * s + vim * c;
      }
    }
    __syncthreads();
  }
  float sum = 0.f;
  #pragma unroll
  for (int l = 0; l < NL; ++l) sum += are[l]*are[l] + aim[l]*aim[l];
  out[b*256 + j] = sum;
}
"""
_cpu_lib = None
_cuda_kernels = {}
_jax_programs = {}


def _cpu():
    global _cpu_lib
    if _cpu_lib is None:
        import ctypes
        from ._build import shared_object, cpu_flags_env
        so = shared_object('scansar_cpu', _CPU_SRC, (cpu_flags_env() or '-O3 -march=native').split()
                           + ['-fno-math-errno', '-fno-trapping-math'])
        L = ctypes.CDLL(so)
        f32 = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
        f64 = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        c64 = np.ctypeslib.ndpointer(np.complex64, flags='C_CONTIGUOUS')
        ci, dbl = ctypes.c_int, ctypes.c_double
        L.scansar_looks_f32.argtypes = [c64, ci, ci, ci, f64, f64, f64, f64, f32, ctypes.c_long, dbl, f64, f64, f64, f32]
        _cpu_lib = L
    return _cpu_lib


def _cuda_kernel(nl):
    if nl not in _cuda_kernels:
        import cupy as cp
        _cuda_kernels[nl] = cp.RawKernel(f'#define NL {nl}\n' + _CUDA_SRC, 'scansar_looks', options=('-use_fast_math',))
    return _cuda_kernels[nl]


_HIST_SRC = r'''
extern "C" __global__ void scansar_hist(const float* p, const int* q, const long long n, double* h, double* c) {
    __shared__ double sh[NU], sc[NU];
    for (int i = threadIdx.x; i < NU; i += blockDim.x) { sh[i] = 0.0; sc[i] = 0.0; }
    __syncthreads();
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const int b = q[i];
        atomicAdd(&sh[b], (double)p[i]);
        atomicAdd(&sc[b], 1.0);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < NU; i += blockDim.x) { atomicAdd(&h[i], sh[i]); atomicAdd(&c[i], sc[i]); }
}
'''


@functools.lru_cache(maxsize=None)
def _cuda_hist(nu):
    """The beam-center histograms of a burst's pixels on cuda (the power and the count in nu bins of the look sine):
    per block in shared memory, then one atomic per bin (global atomics on a few addresses serialize)."""
    import cupy as cp
    return cp.RawKernel(f'#define NU {nu}\n' + _HIST_SRC, 'scansar_hist')


def _jax_program(nl, nfft):
    """The JAX program for nl looks and profiles of nfft bins: (rc [Pp, nl, nfft] complex64, ti [Pp, nb] int32, tf,
    rt, rr, dtc [Pp, nb] and ph [Pp, nl, nb] float32 (the block centers' terms, computed in float64 on the host),
    cen [nb, 3], tx, rcv, rv [Pp, 3], pw [Pp] float32, d [nb, 256, 3] float32, kc [nl], inv_dr) -> power [nb, 256].
    The center-to-antenna vectors are formed on the device in float32 (they only set directions: centimeters at
    orbital range move a pixel's range by micrometers). Compiled once per (nl, nfft) and the shapes of its
    arguments, which form_scansar keeps to a few."""
    key = (nl, nfft)
    if key not in _jax_programs:
        import jax
        import jax.numpy as jnp

        @jax.jit
        def run(rc, ti, tf, ph, rt, rr, dtc, cen, tx, rcv, rv, pw, d, kc, inv_dr):
            q = (d * d).sum(-1)

            def one(acc, xs):
                rcp, ti_, tf_, ph_, rt_, rr_, dtc_, tx_, rcv_, rv_, pw_ = xs
                wt_, wr_ = cen - tx_, cen - rcv_
                dw = (d * wt_[:, None, :]).sum(-1)
                de1 = (2 * dw + q) / (jnp.sqrt(jnp.maximum(rt_[:, None] ** 2 + 2 * dw + q, 0)) + rt_[:, None])
                dv = (d * wr_[:, None, :]).sum(-1)
                de2 = (2 * dv + q) / (jnp.sqrt(jnp.maximum(rr_[:, None] ** 2 + 2 * dv + q, 0)) + rr_[:, None])
                dtau = dtc_[:, None] + (de1 + de2) / C
                vb = ((wr_[:, None, :] + d) * rv_[None, None, :]).sum(-1) / (rr_[:, None] + de2)
                de = 0.5 * (de1 + de2 - vb * dtau)
                t = tf_[:, None] + de * inv_dr
                fl = jnp.floor(t)
                i = jnp.mod(ti_[:, None] + fl.astype(jnp.int32), nfft)
                w = t - fl
                v = rcp[:, i] * (1 - w)[None] + rcp[:, jnp.mod(i + 1, nfft)] * w[None]          # [nl, nb, 256]
                p = ph_[:, :, None] + kc[:, None, None] * de[None]
                p = p - jnp.round(p)
                return acc + pw_ * v * jnp.exp(2j * jnp.pi * p), None
            acc = jnp.zeros((nl,) + d.shape[:2], jnp.complex64)
            acc, _ = jax.lax.scan(one, acc, (rc, ti, tf, ph, rt, rr, dtc, tx, rcv, rv, pw))
            return (acc.real ** 2 + acc.imag ** 2).sum(0)
        _jax_programs[key] = run
    return _jax_programs[key]


def _jax_profiles(nfft):
    """The looks' range profiles on the device: Sl [Pp, nl, Kl] (windowed sub-bands) -> [Pp, nl, nfft] complex64,
    bp.range_compress's layout (zero delay at nfft // 2, the sum of the samples). Compiled per shape."""
    key = ('profiles', nfft)
    if key not in _jax_programs:
        import jax
        import jax.numpy as jnp

        @jax.jit
        def run(Sl):
            K = Sl.shape[-1]
            h = K // 2
            pad = jnp.zeros(Sl.shape[:-1] + (nfft,), jnp.complex64)
            pad = pad.at[..., :K - h].set(Sl[..., h:]).at[..., nfft - h:].set(Sl[..., :h])
            return (jnp.fft.fftshift(jnp.fft.ifft(pad, axis=-1), axes=-1) * nfft).astype(jnp.complex64)
        _jax_programs[key] = run
    return _jax_programs[key]


def _looks(col, range_looks, upsample):
    """The range looks of a burst: (L, Kl, first sample of each look, nfft, inv_dr, kcyc [L])."""
    K = col['S'].shape[1]
    L = max(1, min(int(range_looks), MAX_LOOKS))
    Kl = K // L
    if Kl < 2:
        raise ValueError(f'range_looks={range_looks}: the burst has {K} frequency samples, too few for so many looks')
    nfft = 1 << int(np.ceil(np.log2(upsample * Kl)))
    df = float(col['df'])
    k0s = [(K - L * Kl) // 2 + l * Kl for l in range(L)]
    kcyc = np.array([2.0 * (float(col['fmin']) + (k0 + Kl // 2) * df) / C for k0 in k0s])
    return L, Kl, k0s, nfft, 2.0 * df * nfft / C, kcyc


def _receiver(meta):
    """tx, rcv, ref [P], receiver velocity [P, 3] and delay [P] (zero velocity without meta['receive']), float64."""
    tx = np.ascontiguousarray(meta['tx'], np.float64)
    rcv = np.ascontiguousarray(tx if meta.get('rcv') is None else meta['rcv'], np.float64)
    rec = meta.get('receive')
    P = len(tx)
    rv = np.zeros((P, 3)) if rec is None else np.asarray(rec['vel'], np.float64)
    rd = (np.linalg.norm(tx, axis=1) + np.linalg.norm(rcv, axis=1)) / C if rec is None else np.asarray(rec['delay'], np.float64)
    return dict(tx=tx, rcv=rcv, ref=np.ascontiguousarray(meta['ref'], np.float64), rv=np.ascontiguousarray(rv),
                rd=np.ascontiguousarray(rd))


def _jax_terms(col, meta, cen, range_looks, upsample):
    """The JAX program's host terms of a burst's blocks (float64 arithmetic, single-precision results), the pulses
    padded to a multiple of JAX_PULSES and the blocks to one of JAX_BLOCKS by repeating the last."""
    L, Kl, k0s, nfft, inv_dr, kcyc = _looks(col, range_looks, upsample)
    g = _receiver(meta)
    P, nb = len(g['tx']), len(cen)
    Pp = -(-P // JAX_PULSES) * JAX_PULSES
    nbp = -(-nb // JAX_BLOCKS) * JAX_BLOCKS
    padp = lambda a: np.concatenate([a, np.repeat(a[-1:], Pp - P, 0)]) if Pp > P else a
    tx, rcv, ref, rv, rd = (padp(g[k]) for k in ('tx', 'rcv', 'ref', 'rv', 'rd'))
    c = np.concatenate([cen, np.repeat(cen[-1:], nbp - nb, 0)]) if nbp > nb else np.asarray(cen, np.float64)
    # |c - a| from |c|^2 - 2 c.a + |a|^2 (relative error 1e-16 of |a|^2: picometers)
    cc = (c * c).sum(1)
    rt = np.sqrt(np.maximum((tx * tx).sum(1)[:, None] - 2.0 * tx @ c.T + cc[None], 0.0))
    rr = np.sqrt(np.maximum((rcv * rcv).sum(1)[:, None] - 2.0 * rcv @ c.T + cc[None], 0.0))
    dR = 0.5 * (rt + rr) - ref[:, None]
    t = dR * inv_dr + nfft // 2
    ti = np.floor(t)
    ph = kcyc[None, :, None] * dR[:, None, :]
    f32 = lambda a: np.ascontiguousarray(a, np.float32)
    return dict(Pp=Pp, nb=nb, ti=np.mod(ti, nfft).astype(np.int32), tf=f32(t - ti), ph=f32(ph - np.round(ph)), rt=f32(rt),
                rr=f32(rr), dtc=f32((rt + rr) / C - rd[:, None]), cen=f32(c), tx=f32(tx), rcv=f32(rcv), rv=f32(rv),
                pw=(np.arange(Pp) < P).astype(np.float32))


def _taylor(n, sll=35.0, nbar=4):
    from scipy.signal.windows import taylor
    return taylor(n, nbar=nbar, sll=sll, norm=False).astype(np.float32) if n > 1 else np.ones(1, np.float32)


def _map_functions(crs):
    """(forward(lon, lat) -> x, y; inverse(x, y) -> lon, lat; geographic) for a map crs; rasterio for other than
    longitude and latitude."""
    if str(crs).upper() in ('EPSG:4326', 'OGC:CRS84'):
        ident = lambda a, b: (np.asarray(a, np.float64), np.asarray(b, np.float64))
        return ident, ident, True
    from . import _deps
    _deps.require('rasterio')
    from rasterio.warp import transform as warp

    def fwd(lon, lat):
        s = np.shape(lon)
        x, y = warp('EPSG:4326', crs, np.ravel(lon), np.ravel(lat))
        return np.reshape(x, s), np.reshape(y, s)

    def inv(x, y):
        s = np.shape(x)
        lon, lat = warp(crs, 'EPSG:4326', np.ravel(x), np.ravel(y))
        return np.reshape(lon, s), np.reshape(lat, s)
    return fwd, inv, False


def pattern(u, wavelength, antenna_length):
    """Two-way power pattern of a uniformly illuminated antenna of the given length at the sine u of the angle from
    its boresight plane: sinc^4(L u / lambda)."""
    return np.sinc(antenna_length * np.asarray(u, np.float64) / wavelength) ** 4


def footprint(meta, wavelength, azimuth_fraction=0.8, squint=0.0):
    """The range and azimuth limits of a burst: (near, far) slant range (m) and (low, high) of the sine u of the
    look angle from the zero-Doppler plane, the band azimuth_fraction of the PRF about the beam center `squint`
    (a sine)."""
    v = float(np.linalg.norm(meta['tx_velocity'], axis=1).mean())
    half = azimuth_fraction * wavelength * meta['burst']['prf'] / (4.0 * v)
    return tuple(meta['slant_range']), (squint - half, squint + half)


def burst_power(col, meta, points, *, range_looks=1, window=True, backend='auto', upsample=8):
    """The power of one burst's image at points [N, 3] (the burst's local frame): the sum over range_looks equal
    sub-bands of the chirp of |fastsar.backproject|^2, the pulses and the frequencies of each sub-band under Taylor
    windows (window=False: none). -> float32 [N]."""
    from .api import _check_flag
    from .bp import backproject
    window = _check_flag('window', window)
    S = col['S']
    P, K = S.shape
    L = max(1, int(range_looks))
    Kl = K // L
    wp = _taylor(P) if window else np.ones(P, np.float32)
    wk = _taylor(Kl) if window else np.ones(Kl, np.float32)
    out = np.zeros(len(points), np.float32)
    for l in range(L):
        k0 = (K - L * Kl) // 2 + l * Kl
        Sl = S[:, k0:k0 + Kl] * (wp[:, None] * wk[None, :])
        img = backproject(Sl, meta['tx'], col['fmin'] + k0 * col['df'], col['df'], points, rcv=meta['rcv'], ref=meta['ref'],
                          backend=backend, upsample=upsample, window=False)
        out += img.real ** 2 + img.imag ** 2
    return out


def _robust_quadratic(x, y, iterations=6):
    """Coefficients (c0, c1, c2) of y ~ c0 + c1 x + c2 x^2 by iteratively reweighted least squares (Huber)."""
    A = np.stack([np.ones_like(x), x, x * x], 1)
    w = np.ones_like(y)
    c = np.zeros(3)
    for _ in range(iterations):
        c, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
        r = y - A @ c
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        w = np.sqrt(np.minimum(1.0, 1.5 * s / np.maximum(np.abs(r), 1e-12)))
    return c


def _map_grid(xmin, ymax, sx, sy, rows, cols, inv, surface, step=16):
    """The map pixels' centers on the surface, ECF: (center [3] float64, offsets [rows, cols, 3] float32 from it, the
    pixels [rows, cols] where the surface has no height (NaN), whose centers are taken on the ellipsoid). The
    projection's inverse on every step-th pixel, bilinear between (its curvature leaves centimeters at 16 pixels of
    50 m); the surface's heights at every pixel, in row blocks."""
    from scipy.ndimage import map_coordinates
    ri = np.unique(np.r_[np.arange(0, rows, step), rows - 1])
    ci = np.unique(np.r_[np.arange(0, cols, step), cols - 1])
    X, Y = np.meshgrid(xmin + (ci + 0.5) * sx, ymax - (ri + 0.5) * sy)
    lon_c, lat_c = inv(X, Y)
    lon_c = np.unwrap(np.radians(lon_c), axis=1)
    lat_c = np.asarray(lat_c, np.float64)
    from concurrent.futures import ThreadPoolExecutor
    from .exact import _threads
    rr = np.interp(np.arange(rows), ri, np.arange(len(ri)))
    cc = np.interp(np.arange(cols), ci, np.arange(len(ci)))
    la, lo = np.radians(lat_c[len(ri) // 2, len(ci) // 2]), lon_c[len(ri) // 2, len(ci) // 2]
    center = io.geodetic_to_ecf(np.degrees(la), np.degrees(lo), 0.0)
    off = np.empty((rows, cols, 3), np.float32)
    bare = np.zeros((rows, cols), bool)
    lock = threading.Lock()                        # the surface function is called one block at a time

    def rows_(r0, r1):
        g0, g1 = np.meshgrid(rr[r0:r1], cc, indexing='ij')
        lat = map_coordinates(lat_c, [g0, g1], order=1, mode='nearest')
        lon = np.degrees(map_coordinates(lon_c, [g0, g1], order=1, mode='nearest'))
        lon = (lon + 180.0) % 360.0 - 180.0
        with lock:
            h = np.broadcast_to(np.asarray(surface(lat, lon), np.float64), lat.shape)
        bare[r0:r1] = ~np.isfinite(h)
        off[r0:r1] = io.geodetic_to_ecf(lat, lon, np.where(bare[r0:r1], 0.0, h)) - center
    blk = max(1, min(-(-rows // (2 * _threads())), (1 << 21) // max(cols, 1)))
    with ThreadPoolExecutor(_threads()) as pool:
        list(pool.map(lambda r0: rows_(r0, min(rows, r0 + blk)), range(0, rows, blk)))
    return center, off, bare


_ECF_SRC = r'''
double la = lat * (M_PI / 180.0), lo = lon * (M_PI / 180.0);
double s = sin(la), cl = cos(la);
double n = 6378137.0 / sqrt(1.0 - E2 * (s * s));
x = (float)((n + h) * cl * cos(lo) - cx);
y = (float)((n + h) * cl * sin(lo) - cy);
z = (float)((n * (1.0 - E2) + h) * s - cz);
'''


class _GridRows:
    """_map_grid's values computed in bands of rows on worker threads while the bursts form: rows(r0, r1) waits until
    the map rows r0 to r1 are done (the bands it asks for go first). device: the bilinear step and the ECF on the
    CUDA device (CuPy; the offsets then on the device), else on the host as _map_grid; the surface's heights on the
    host, one band at a time (the caller's function, as in _map_grid), and `bare`, the pixels without one. close() stops
    the workers."""

    def __init__(self, xmin, ymax, sx, sy, rows, cols, inv, surface, device=False, reverse=False, workers=2, band=128,
                 step=16):
        self.rows_n, self.cols, self.device, self.band = rows, cols, device, band
        self.ri = np.unique(np.r_[np.arange(0, rows, step), rows - 1])
        self.ci = np.unique(np.r_[np.arange(0, cols, step), cols - 1])
        X, Y = np.meshgrid(xmin + (self.ci + 0.5) * sx, ymax - (self.ri + 0.5) * sy)
        lon_c, lat_c = inv(X, Y)
        self.lon_c = np.unwrap(np.radians(lon_c), axis=1)
        self.lat_c = np.asarray(lat_c, np.float64)
        self.rr = np.interp(np.arange(rows), self.ri, np.arange(len(self.ri)))
        self.cc = np.interp(np.arange(cols), self.ci, np.arange(len(self.ci)))
        la, lo = np.radians(self.lat_c[len(self.ri) // 2, len(self.ci) // 2]), self.lon_c[len(self.ri) // 2, len(self.ci) // 2]
        self.center = io.geodetic_to_ecf(np.degrees(la), np.degrees(lo), 0.0)
        self.surface = surface
        self.bare = np.zeros((rows, cols), bool)
        self.nb = -(-rows // band)
        self.order = list(range(self.nb))[::-1] if reverse else list(range(self.nb))
        self.done = np.zeros(self.nb, bool)
        self.taken = np.zeros(self.nb, bool)
        self.want = []
        self.error = None
        self.stop = False
        self.cond = threading.Condition()
        self.hlock = threading.Lock()                  # the surface function is called one band at a time
        self.wait = 0.0
        if device:
            import cupy as cp
            # the caller's: the workers' kernels are in order with its own
            self.gpu, self.stream = cp.cuda.Device(), cp.cuda.get_current_stream()
            self.off = cp.empty((rows, cols, 3), cp.float32)
            self.lat_d, self.lon_d = cp.asarray(self.lat_c), cp.asarray(self.lon_c)
            self.cc_d = cp.asarray(self.cc)
            self.ecf = cp.ElementwiseKernel(
                'float64 lat, float64 lon, float64 h, float64 cx, float64 cy, float64 cz', 'float32 x, float32 y, float32 z',
                _ECF_SRC, 'fastsar_scansar_ecf', preamble=f'#define E2 {repr(io_e2())}')
        else:
            self.off = np.empty((rows, cols, 3), np.float32)
        self.threads = [threading.Thread(target=self._work, daemon=True) for _ in range(max(1, workers))]
        for t in self.threads:
            t.start()

    def _next(self):
        with self.cond:
            if self.stop or self.error is not None:
                return None
            for b in self.want + self.order:
                if not self.taken[b]:
                    self.taken[b] = True
                    return b
            return None

    def _work(self):
        if self.device:
            self.gpu.use()
            self.stream.use()
        while True:
            b = self._next()
            if b is None:
                return
            try:
                self._band(b * self.band, min(self.rows_n, (b + 1) * self.band))
            except BaseException as e:                 # to the formation, which raises it
                with self.cond:
                    self.error = e
                    self.cond.notify_all()
                return
            with self.cond:
                self.done[b] = True
                self.cond.notify_all()

    def _latlon_host(self, r0, r1):
        from scipy.ndimage import map_coordinates
        g0, g1 = np.meshgrid(self.rr[r0:r1], self.cc, indexing='ij')
        lat = map_coordinates(self.lat_c, [g0, g1], order=1, mode='nearest')
        lon = np.degrees(map_coordinates(self.lon_c, [g0, g1], order=1, mode='nearest'))
        return lat, (lon + 180.0) % 360.0 - 180.0

    def _band(self, r0, r1):
        if not self.device:
            lat, lon = self._latlon_host(r0, r1)
            with self.hlock:
                h = np.broadcast_to(np.asarray(self.surface(lat, lon), np.float64), lat.shape)
            self.bare[r0:r1] = ~np.isfinite(h)
            self.off[r0:r1] = io.geodetic_to_ecf(lat, lon, np.where(self.bare[r0:r1], 0.0, h)) - self.center
            return
        import cupy as cp
        # bilinear between the coarse grid's points, as map_coordinates(order=1, mode='nearest')
        def axis(x, n):
            i0 = cp.minimum(cp.floor(x).astype(cp.int64), n - 2) if n > 1 else cp.zeros(x.shape, cp.int64)
            return i0, x - i0
        nr, nc = self.lat_d.shape
        i0, fi = axis(cp.asarray(self.rr[r0:r1]), nr)
        j0, fj = axis(self.cc_d, nc)
        i1, j1 = cp.minimum(i0 + 1, nr - 1), cp.minimum(j0 + 1, nc - 1)
        fi, fj = fi[:, None], fj[None, :]

        def bil(a):
            return ((1.0 - fi) * ((1.0 - fj) * a[i0[:, None], j0[None, :]] + fj * a[i0[:, None], j1[None, :]])
                    + fi * ((1.0 - fj) * a[i1[:, None], j0[None, :]] + fj * a[i1[:, None], j1[None, :]]))
        lat = bil(self.lat_d)
        lon = cp.degrees(bil(self.lon_d))
        lon = (lon + 180.0) % 360.0 - 180.0
        lat_h, lon_h = lat.get(), lon.get()
        with self.hlock:
            h = np.broadcast_to(np.asarray(self.surface(lat_h, lon_h), np.float64), lat_h.shape)
        self.bare[r0:r1] = ~np.isfinite(h)
        h = np.where(self.bare[r0:r1], 0.0, h)
        o = self.off[r0:r1]
        self.ecf(lat, lon, cp.asarray(h), *(float(v) for v in np.ravel(self.center)), o[..., 0], o[..., 1], o[..., 2])
        cp.cuda.get_current_stream().synchronize()

    def rows(self, r0, r1):
        """Wait until the rows r0 to r1 are done (raise a worker's error)."""
        if r1 <= r0:
            return
        need = range(r0 // self.band, (r1 - 1) // self.band + 1)
        with self.cond:
            if all(self.done[b] for b in need):
                return
            t0 = time.perf_counter()
            self.want[:0] = [b for b in need if not self.taken[b]]
            while self.error is None and not all(self.done[b] for b in need):
                self.cond.wait()
            self.wait += time.perf_counter() - t0
            if self.error is not None:
                raise self.error

    def close(self):
        with self.cond:
            self.stop = True
            self.cond.notify_all()
        for t in self.threads:
            t.join()


def io_e2():
    """WGS-84's first eccentricity squared, as io.geodetic_to_ecf computes it."""
    f = 1 / 298.257223563
    return f * (2 - f)


def _sorted_by_bin(xp, key, db):
    """db sorted by (key, db): key int32 [N] (bin + 1, invalid entries a large key), db float32 [N]. CuPy: one radix
    sort of 64-bit keys (db's bits ordered as numbers); JAX: two stable sorts of one key each."""
    if xp.__name__.startswith('cupy'):
        u = db.view(xp.uint32)
        neg = u >= xp.uint32(0x80000000)
        u = xp.where(neg, ~u, u | xp.uint32(0x80000000))              # the float's bits, in the order of its value
        k = (key.astype(xp.uint64) << xp.uint64(32)) | u.astype(xp.uint64)
        k = xp.sort(k)
        u = (k & xp.uint64(0xFFFFFFFF)).astype(xp.uint32)
        u = xp.where(u >= xp.uint32(0x80000000), u & xp.uint32(0x7FFFFFFF), ~u)
        return u.view(xp.float32)
    import jax
    # two stable passes of one key each (by value, then by bin), which XLA hands to a radix sort on a GPU; one sort
    # on two keys takes its general sort
    db, key = jax.lax.sort((db, key), num_keys=1, is_stable=True)
    return jax.lax.sort((key, db), num_keys=1, is_stable=True)[1]


def _middle(xp, s, start, n):
    """np.median of the n values from start of the sorted s (n >= 1): the middle one, or the mean of the two."""
    a, b = s[start + (n - 1) // 2], s[start + n // 2]
    return (a + b) * xp.float32(0.5) if n % 2 == 0 else a


def _combine_device(xp, num, den, rsum, used, span, flatten, floor, jit=None):
    """The combination of form_scansar (the host's arithmetic, in the same order and precision) on the device: xp
    CuPy or jax.numpy, the sums per beam on the device. Returns (data, looks, beam) on the host, the range fits
    ({beam: dict or None}), the beams' offsets ({beam: dB}) and the pairs not leveled."""
    J = jit or (lambda f, **kw: f)
    f32 = np.float32
    cupy = xp.__name__.startswith('cupy')
    host = (lambda a: a.get()) if cupy else np.asarray
    if not cupy:
        den = {k: xp.asarray(v) for k, v in den.items()}          # used twice: on the device once

    @J
    def est_rng(n_, d_, r_):
        ok = d_ > f32(floor)
        dk = xp.where(ok, d_, f32(1.0))
        return xp.where(ok, n_ / dk, f32(np.nan)), xp.where(ok, r_ / dk, f32(np.nan))
    est, rng = {}, {}
    for k in used:
        est[k], rng[k] = est_rng(num.pop(k), den[k], rsum.pop(k))

    @J
    def bin_keys(e, r, edges):
        m = xp.isfinite(e) & (e > 0)
        db = f32(10.0) * xp.log10(xp.where(m, e, f32(1.0)))
        which = xp.searchsorted(edges, r.astype(edges.dtype) if cupy else r, side='right').astype(xp.int32) - 1
        key = xp.where(m, which + 1, xp.int32(1 << 30)).ravel()
        return key, db.ravel()

    def fit(k):
        edges = np.linspace(span[k][0], span[k][1], 97)
        key, db = bin_keys(est[k], rng[k], xp.asarray(edges if cupy else edges.astype(np.float32)))
        s = _sorted_by_bin(xp, key, db)
        cnt = host(xp.bincount(xp.minimum(key, 98), minlength=99)[:98] if cupy else
                   xp.bincount(xp.minimum(key, 98), length=99)[:98]).astype(np.int64)
        starts = np.r_[0, np.cumsum(cnt)]                                  # key q + 1 is bin q; key 0 below the edges
        if starts[-1] == 0:
            return None
        cen, idx = [], []
        for q in range(96):
            n = int(cnt[q + 1])
            if n >= 50:
                cen.append(0.5 * (edges[q] + edges[q + 1]))
                idx.append((int(starts[q + 1]), n))
        if len(cen) < 6:
            return None
        pick = np.array([[st + (n - 1) // 2, st + n // 2] for st, n in idx])
        ab = host(s[xp.asarray(pick.ravel())]).reshape(-1, 2)
        med = np.where(np.array([n % 2 == 0 for _, n in idx]), (ab[:, 0] + ab[:, 1]) * f32(0.5), ab[:, 0]).astype(np.float32)
        cen = np.array(cen)
        mid, half = 0.5 * (span[k][0] + span[k][1]), 0.5 * (span[k][1] - span[k][0])
        c = _robust_quadratic((cen - mid) / half, med)
        c[2] = min(c[2], 0.0)
        return dict(range=cen, db=med, fit=c, mid=mid, half=half)

    @J
    def flat(e, r, c, mid, half):
        xr = (r.astype(np.float64) - mid) / half if cupy else (r - mid) / half
        return (e / f32(10.0) ** ((c[0] + c[1] * xr + c[2] * xr * xr) / 10.0) if cupy else
                e / xp.float32(10.0) ** ((c[0] + c[1] * xr + c[2] * xr * xr) / xp.float32(10.0))).astype(np.float32)
    fits = {k: (fit(k) if flatten else None) for k in used}
    for k in used:
        if fits[k] is not None:
            f_ = fits[k]
            est[k] = flat(est[k], rng[k], xp.asarray(f_['fit'] if cupy else f_['fit'].astype(np.float32)),
                          f_['mid'] if cupy else f32(f_['mid']), f_['half'] if cupy else f32(f_['half']))

    @J
    def ratio(a_, b_):
        both = xp.isfinite(a_) & xp.isfinite(b_) & (a_ > 0) & (b_ > 0)
        v = f32(10.0) * xp.log10(xp.where(both, b_, f32(1.0)) / xp.where(both, a_, f32(1.0)))
        return xp.where(both, v, f32(np.inf)).ravel(), both.sum()
    offsets, unleveled = {}, []
    if flatten and len(used) > 1:
        for k0, k1 in zip(used[:-1], used[1:]):
            v, n = ratio(est[k0], est[k1])
            n = int(n)
            if n >= 200:
                s = xp.sort(v)
                d = float(_middle(xp, s, 0, n))
                offsets[k1] = d
                est[k1] = est[k1] * f32(10.0 ** (-d / 10.0))
            else:
                unleveled.append((k0, k1))

    def join(es, rs, ds, spans):
        total = wsum = lk = best = None
        bm = None
        for (e, rg, dn), (s0, s1, kk) in zip(zip(es, rs, ds), spans):
            ok = xp.isfinite(e)
            half = 0.5 * (s1 - s0)
            rr = xp.where(ok, rg.astype(np.float64) if cupy else rg, s0)
            edge = xp.clip((half - xp.abs(rr - 0.5 * (s0 + s1))) / (0.1 * half), 0.02, 1.0)
            w = xp.where(ok, dn * edge, 0.0).astype(np.float32)
            t_ = xp.where(ok, e, f32(0.0)) * w
            l_ = xp.where(ok, dn, f32(0.0))
            if total is None:
                total, wsum, lk = t_, w, l_
                bm = xp.where(w > 0, xp.int8(kk), xp.int8(0))
                best = xp.maximum(xp.zeros_like(w), w)
            else:
                total, wsum, lk = total + t_, wsum + w, lk + l_
                bm = xp.where(w > best, xp.int8(kk), bm)
                best = xp.maximum(best, w)
        data = xp.where(wsum > 0, xp.sqrt(total / xp.where(wsum > 0, wsum, f32(1.0))), f32(np.nan))
        return data, lk, bm
    spans = [(span[k][0], span[k][1], k) if cupy else (f32(span[k][0]), f32(span[k][1]), k) for k in used]
    if cupy:
        data, lk, bm = join([est[k] for k in used], [rng[k] for k in used], [den[k] for k in used], spans)
    else:
        import jax
        jj = jax.jit(lambda es, rs, ds, sp: join(es, rs, ds, [(a, b, k) for (a, b), k in zip(sp, used)]))
        data, lk, bm = jj([est[k] for k in used], [rng[k] for k in used], [den[k] for k in used], [s[:2] for s in spans])
    out = tuple(host(a) for a in (data, lk, bm))
    return out, fits, offsets, unleveled


class _BurstLooks:
    """One burst's range looks on a backend: the sub-band profiles (on the device for 'cuda' and 'jax') and the
    pulses' geometry, then the power of the looks summed at blocks of 256 points (the block centers [nb, 3] float64,
    the points' offsets [nb, 256, 3] float32; CuPy arrays on 'cuda'; on 'jax' with the host terms _jax_terms)."""

    def __init__(self, col, meta, backend, range_looks, window, upsample, timing):
        t0 = time.perf_counter()
        self.backend = backend
        S = col['S']
        P = S.shape[0]
        L, Kl, k0s, nfft, self.inv_dr, self.kcyc = _looks(col, range_looks, upsample)
        wp = _taylor(P) if window else np.ones(P, np.float32)
        wk = _taylor(Kl) if window else np.ones(Kl, np.float32)
        self.P, self.L, self.nfft = P, L, nfft
        self.geo = _receiver(meta)
        w2 = (wp[:, None] * wk[None, :]).astype(np.float32)
        h = Kl // 2
        if backend == 'cuda':
            import cupy as cp
            Sd = cp.asarray(S, cp.complex64)
            w2d = cp.asarray(w2)
            pad = cp.zeros((L, P, nfft), cp.complex64)
            for l, k0 in enumerate(k0s):                  # bp.range_compress, the looks side by side
                blk = Sd[:, k0:k0 + Kl] * w2d
                pad[l, :, :Kl - h] = blk[:, h:]
                pad[l, :, nfft - h:] = blk[:, :h]
            self.rc = cp.fft.fftshift(cp.fft.ifft(pad, axis=-1), axes=-1)
            self.rc *= nfft
            del pad
            self.dev = {k: cp.asarray(v) for k, v in self.geo.items()}
            self.kc_dev = cp.asarray(self.kcyc)
            cp.cuda.Device().synchronize()
        elif backend == 'jax':
            import jax.numpy as jnp
            Pp = -(-P // JAX_PULSES) * JAX_PULSES
            Sl = np.zeros((Pp, L, Kl), np.complex64)
            for l, k0 in enumerate(k0s):
                Sl[:P, l] = S[:, k0:k0 + Kl] * w2
            self.rc = _jax_profiles(nfft)(jnp.asarray(Sl))
            self.rc.block_until_ready()
        else:
            import scipy.fft
            from .exact import _threads
            pad = np.zeros((L, P, nfft), np.complex64)
            for l, k0 in enumerate(k0s):                  # bp.range_compress, the looks side by side
                blk = S[:, k0:k0 + Kl] * w2
                pad[l, :, :Kl - h] = blk[:, h:]
                pad[l, :, nfft - h:] = blk[:, :h]
            pad[:, :, 1:Kl - h:2] *= -1
            t0_ = nfft - h
            pad[:, :, t0_ + (1 - t0_ % 2)::2] *= -1
            self.rc = scipy.fft.ifft(pad, axis=-1, norm='forward', workers=_threads(), overwrite_x=True)
        timing['profiles'] += time.perf_counter() - t0

    def power(self, cen, d, terms=None):
        """The looks' summed power at the blocks [nb, 256]: float32 (CuPy on 'cuda')."""
        nb = len(cen)
        g = self.geo
        if self.backend == 'cuda':
            import cupy as cp
            out = cp.empty(nb * 256, cp.float32)
            if nb:
                k = _cuda_kernel(self.L)
                k((nb,), (256,), (self.rc, np.int32(self.P), np.int32(self.nfft), self.dev['tx'], self.dev['rcv'], self.dev['ref'],
                                  cp.ascontiguousarray(cp.asarray(cen, cp.float64)), cp.ascontiguousarray(cp.asarray(d, cp.float32)),
                                  np.float64(self.inv_dr), self.kc_dev, self.dev['rv'], self.dev['rd'], out))
            return out.reshape(nb, 256)
        if self.backend == 'jax':
            return self._jax(np.asarray(d, np.float32), terms)
        out = np.empty(nb * 256, np.float32)
        if nb:
            _cpu().scansar_looks_f32(self.rc, self.L, self.P, self.nfft, g['tx'], g['rcv'], g['ref'], np.ascontiguousarray(cen, np.float64),
                                     np.ascontiguousarray(d, np.float32), nb, self.inv_dr, self.kcyc, g['rv'], g['rd'], out)
        return out.reshape(nb, 256)

    def _jax(self, d, T):
        """Batches of JAX_BLOCKS blocks with the host terms T (_jax_terms)."""
        import jax.numpy as jnp
        nb = T['nb']
        out = np.empty((nb, 256), np.float32)
        if nb == 0:
            return out
        run = _jax_program(self.L, self.nfft)
        nbp = len(T['cen'])
        dp = np.concatenate([d, np.repeat(d[-1:], nbp - nb, 0)]) if nbp > nb else d
        per = (jnp.asarray(T['tx']), jnp.asarray(T['rcv']), jnp.asarray(T['rv']), jnp.asarray(T['pw']))
        kc, idr = jnp.asarray(self.kcyc.astype(np.float32)), np.float32(self.inv_dr)
        res = []
        for b0 in range(0, nbp, JAX_BLOCKS):
            sl = slice(b0, b0 + JAX_BLOCKS)
            res.append(run(self.rc, jnp.asarray(T['ti'][:, sl]), jnp.asarray(T['tf'][:, sl]), jnp.asarray(T['ph'][:, :, sl]),
                           jnp.asarray(T['rt'][:, sl]), jnp.asarray(T['rr'][:, sl]), jnp.asarray(T['dtc'][:, sl]),
                           jnp.asarray(T['cen'][sl]), per[0], per[1], per[2], per[3], jnp.asarray(dp[sl]), kc, idr))
        for k, r in enumerate(res):                    # the batches queued on the device first, then read back
            n = min(JAX_BLOCKS, nb - k * JAX_BLOCKS)
            out[k * JAX_BLOCKS:k * JAX_BLOCKS + n] = np.asarray(r)[:n]
        return out


def _jax_on_tpu():
    """Whether JAX's default device (where arrays go) is a TPU."""
    import jax.numpy as jnp
    return next(iter(jnp.zeros(()).devices())).platform == 'tpu'


def _scansar_backend(backend):
    """form_scansar's backend: 'cpu', 'cuda' or 'jax'. 'auto' takes the GPU where CuPy has one, else the CPU (a TPU
    host's included); 'tpu', and 'jax' on a TPU, are refused with a ValueError that says why: JAX's program, the one
    the TPU would run, took 918 s for a PALSAR WB1 scene on a TPU v6e against 88 s on 16 CPU threads (a TPU kernel is
    planned for 1.1)."""
    from .api import _backend, _resolved, BACKENDS as ALL
    if backend == 'tpu' or (backend == 'jax' and _jax_on_tpu()):
        raise ValueError(f"form_scansar: ScanSAR forms on the 'cpu', 'cuda' and 'jax' (GPU) backends; the {backend} backend "
                         "on a TPU has no ScanSAR kernel in this release (JAX's program took 918 s for a PALSAR WB1 scene on "
                         "a TPU v6e against 88 s on 16 CPU threads; a TPU kernel is planned for FastSAR 1.1). On a TPU VM use "
                         "backend='cpu', which backend='auto' takes there")
    if backend == 'metal' or backend not in ALL:
        raise ValueError(f"form_scansar: backend must be one of 'auto', 'cpu', 'cuda', 'jax', not {backend!r}")
    b = _resolved(backend)
    if b == 'tpu':
        b = 'cpu'
    if b == 'jax':
        _backend(b)                                   # JAX's compilation cache settled
    return b


def _tiles(sx, sy):
    """Block shape (a rows, b columns), a * b = 256, about square in meters."""
    a = min((2 ** k for k in range(9)), key=lambda a: max(a * sy, (256 // a) * sx))
    return a, 256 // a


@_one_stream
def form_scansar(path, *, spacing=50.0, crs=None, bounds=None, height=0.0, beams=None, bursts=None, polarization=None,
                 range_looks=4, azimuth_fraction=0.8, squint=0.0, antenna_length=None, window=True, flatten=True,
                 backend='auto', troposphere='model', upsample=8, reader=None, progress=None, carrier_notch=False):
    """Form a ScanSAR scene from raw data on a north-up map grid (see the module docstring).

    path: an ALOS PALSAR WB1 or WB2 level 1.0 product (directory, zip or IMG- file). spacing: the map pixel in crs
    units (m for a projected crs; one number or (x, y)). crs: default the UTM zone of the scene center ('EPSG:4326'
    for longitude and latitude, spacing then in degrees; other crs need rasterio). bounds: (xmin, ymin, xmax, ymax)
    in crs units, default the footprint of the bursts formed. height: the surface the pixels lie on, m above the
    WGS-84 ellipsoid: a number or a function dem(lat, lon) (products.read_dem); with a DEM the image is terrain
    corrected. A pixel without a height (off the DEM, in a gap of it: over the sea many DEMs have no tile) is NaN, with a
    FastSARWarning that counts them; a function that returns the sea's height where the DEM has none fills them.
    beams: the beams (scan numbers) to form, default all; bursts: the burst indices to form, default all. range_looks: sub-bands of the chirp whose powers are summed (4 of PALSAR's 14 MHz give 43 m slant range
    resolution, about the along-track resolution of a burst). azimuth_fraction: the part of the PRF band of each
    burst that is used. squint: the sine of the beam center's angle from the zero-Doppler plane, one number or
    {beam: number} (PALSAR is yaw steered: 0). antenna_length: m, default by collector (PALSAR 8.9). flatten: divide
    each beam by its fitted range profile and level the beams in their overlaps. backend: 'cpu', 'cuda', 'jax' (JAX
    on a GPU) or 'auto' (the GPU where CuPy has one, else the CPU, a TPU host's included); 'tpu', and 'jax' where
    JAX's device is a TPU, are refused before reading: no ScanSAR kernel for the TPU in this release (planned for 1.1).
    troposphere: the reader's. reader: (bursts(path), read(path, index)) in place of PALSAR's. progress: a function
    called with (bursts done, bursts) after each burst. carrier_notch: the reader's (io.read_palsar): True cuts a
    band of interference at PALSAR's carrier out.

    -> dict(data [rows, cols] float32 (amplitude: the square root of the multilooked power; NaN where no burst
    looks or the surface has no height; row 0 north), transform (affine: rasterio's Affine, or its six coefficients
    without rasterio; pixel corners), crs, looks [rows, cols] float32 (the sum of the pattern weights of the looks), beam [rows, cols] int8
    (the beam with the largest weight, 0 none), profiles ({beam: dict(range, db, fit, offset)}), bursts (the entries
    formed, each with seconds and pixels), notes, meta (collector, scene, polarization, wavelength), timing (seconds:
    read (waiting for the reader), grid, profiles, kernel, accumulate, combine, total) and backend (the one that
    ran)."""
    from .api import _check_flag
    window = _check_flag('window', window)
    t_start = time.time()
    timing = dict(read=0.0, grid=0.0, profiles=0.0, kernel=0.0, accumulate=0.0, combine=0.0)
    if reader is not None and carrier_notch:
        raise ValueError("carrier_notch= is an option of PALSAR's own reader: with reader=, cut the band out in the caller's read(path, index)")
    backend = _scansar_backend(backend)
    if reader is None:
        scene = io._PalsarScene(path, polarization)          # the file parsed once for all its bursts
        list_bursts = lambda p: io._palsar_burst_list(scene)
        read = lambda p, i: io._read_palsar(scene, burst=i, meta=True, troposphere=troposphere, carrier_notch=carrier_notch)
    else:
        list_bursts, read = reader
    table = list_bursts(path)
    if not table:
        raise ValueError(f'{path}: no ScanSAR bursts (a stripmap product forms with form_cphd)')
    sel = [b for b in table if (beams is None or b['beam'] in set(np.atleast_1d(beams).tolist()))
           and (bursts is None or b['index'] in set(np.atleast_1d(bursts).tolist()))
           and b['valid'][1] - b['valid'][0] >= 8]
    if not sel:
        raise ValueError('no burst selected: beams and bursts leave none')
    notes = []
    # the first burst read gives the wavelength and the collector; every burst's footprint corners give the bounds
    col0, meta0 = read(path, sel[len(sel) // 2]['index'])
    K0 = col0['S'].shape[1]
    lam = C / (col0['fmin'] + K0 / 2 * col0['df'])
    La = float(antenna_length if antenna_length is not None else ANTENNA_LENGTH.get(str(meta0.get('collector', '')).strip(), 0.0))
    if La <= 0:
        raise ValueError(f"antenna_length: none known for collector {meta0.get('collector')!r}; give it in meters")
    # the first and last bursts of each beam selected: their footprints give the bounds (the track is smooth between
    # them) and their mean position the default map zone
    seen = {meta0['burst']['index']: meta0}
    ends = {}
    for b in sel:
        ends.setdefault(b['beam'], [b, b])[1] = b
    if bounds is None or crs is None:
        for pair in ends.values():
            for b in pair:
                if b['index'] not in seen:
                    seen[b['index']] = read(path, b['index'])[1]
    lat0, lon0, _ = (float(np.ravel(v)[0]) for v in io.ecf_to_geodetic(np.mean([m['origin'] for m in seen.values()], 0)))
    if crs is None:
        crs = f'EPSG:{(32600 if lat0 >= 0 else 32700) + int((lon0 + 180) // 6) % 60 + 1}'
    fwd, inv, geographic = _map_functions(crs)
    sp = np.ravel(np.asarray(spacing, np.float64))
    sx, sy = (float(sp[0]), float(sp[0])) if sp.size == 1 else (float(sp[0]), float(sp[1]))
    if sx <= 0 or sy <= 0:
        raise ValueError(f'spacing must be positive, got {spacing!r}')
    sq = (lambda b: float(squint.get(b, 0.0))) if isinstance(squint, dict) else (lambda b: float(squint))
    hfun = height if callable(height) else (lambda la, lo: np.full(np.shape(la), float(height)))

    def corners_of(meta, margin=1.05):
        """Map coordinates of the corners of a burst's footprint: the near and far range at the azimuth limits."""
        (rn, rf), (ul, uh) = footprint(meta, lam, azimuth_fraction, sq(meta['burst']['beam']))
        m = len(meta['tx']) // 2
        a = 0.5 * (meta['tx'][m] + meta['rcv'][m])
        v = meta['tx_velocity'][m] / np.linalg.norm(meta['tx_velocity'][m])
        up = np.array([0.0, 0.0, 1.0])
        right = np.cross(v, up)
        right /= np.linalg.norm(right)
        side = np.sign(-(a @ right)) or 1.0              # the scene (the local origin) is on this side of the track
        pts = []
        for r in (rn - 1500.0, rf + 1500.0):
            g = np.sqrt(max(r * r - a[2] ** 2, 1.0))     # ground distance on the local tangent plane, enough for bounds
            for u in (margin * ul - 0.002, margin * uh + 0.002):
                pts.append(np.array([a[0], a[1], 0.0]) + side * g * right + r * u * v * np.array([1.0, 1.0, 0.0]))
        lat, lon, _ = io.ecf_to_geodetic(io.local_to_ecf(np.array(pts), meta))
        return fwd(lon, lat)

    if bounds is None:
        xs, ys = [], []
        for pair in ends.values():
            for b in pair:
                x, y = corners_of(seen[b['index']])
                xs.append(x), ys.append(y)
        xs, ys = np.concatenate(xs), np.concatenate(ys)
        bounds = (xs.min(), ys.min(), xs.max(), ys.max())
    xmin, ymin, xmax, ymax = (float(v) for v in bounds)
    cols, rows = int(np.ceil((xmax - xmin) / sx)), int(np.ceil((ymax - ymin) / sy))
    if cols < 1 or rows < 1:
        raise ValueError(f'bounds {bounds!r} hold no pixel at spacing {spacing!r}')
    from . import memory as _mem
    used = sorted({b['beam'] for b in sel})
    need = 4 * rows * cols * (3 * len(used) + 4) + 12 * rows * cols
    if need > 0.8 * _mem.host_available():
        raise MemoryError(f'the {rows} x {cols} map of {len(used)} beams needs about {need / 2**30:.0f} GiB of host memory: '
                          'give a coarser spacing= or smaller bounds=')
    notes.append(f'map grid {rows} x {cols} at {sx:g} x {sy:g} ({crs}), {len(sel)} bursts of beams {used}, {range_looks} range looks, '
                 f'azimuth band {azimuth_fraction:.2f} of the PRF, antenna {La:g} m')
    t0 = time.perf_counter()
    xp, on_dev = np, False
    if backend == 'cuda':
        import cupy as xp
        # the map's positions and the sums of the looks stay on the device when they fit in half its free memory
        on_dev = (12 + 12 * len(used)) * rows * cols < 0.5 * xp.cuda.Device().mem_info[0]
    grid = None
    if backend == 'cpu':
        gcen, goff, bare = _map_grid(xmin, ymax, sx, sy, rows, cols, inv, hfun)
    else:
        # on a device the map rows are computed while the bursts form, in the order of the track (row 0 is north)
        lat_ends = io.ecf_to_geodetic(io.local_to_ecf(np.asarray(meta0['tx'])[[0, -1]], meta0))[0]
        from .exact import _threads
        grid = _GridRows(xmin, ymax, sx, sy, rows, cols, inv, hfun, device=on_dev,
                         reverse=bool(np.ravel(lat_ends)[1] > np.ravel(lat_ends)[0]), workers=2 if on_dev else min(4, _threads()))
        gcen, goff, bare = grid.center, grid.off, grid.bare
    timing['grid'] = time.perf_counter() - t0
    goff_d = goff if on_dev else None
    acc = xp if backend == 'cuda' and on_dev else np
    # per beam: the sum of the looks' powers, of their pattern weights, and of the weights times the slant range
    num = {k: acc.zeros((rows, cols), np.float32) for k in used}
    den = {k: acc.zeros((rows, cols), np.float32) for k in used}
    rsum = {k: acc.zeros((rows, cols), np.float32) for k in used}
    span = {}
    done = []
    nu = 48                                               # bins of the look sine across the band used, per beam
    upow = {k: np.zeros(nu) for k in used}
    ucnt = {k: np.zeros(nu) for k in used}
    upow_d, ucnt_d = {}, {}                               # the same on the device ('cuda' with the map there)
    uhalf = {}
    ta, tb = _tiles(sx, sy)
    guard = 2.0 * C / (2.0 * K0 * col0['df']) * range_looks          # two range cells of a look inside the window
    bare_seen, bare_lock = np.zeros((rows, cols), bool), threading.Lock()     # pixels some burst looks at that have no height

    def prepare(b, col, meta, dx, src):
        """A burst's footprint on the map: the blocks of ta x tb pixels that hold a pixel inside it, their centers
        [n, 3] float64 and the pixels' offsets [n, 256, 3] float32 (local frame of the burst), and for the pixels
        inside, in the blocks' order: the block slots (mask [n, 256]), map rows and columns, pattern weight, weight
        times slant range and bin of the look sine. dx: NumPy, or CuPy with src on the device."""
        (rn, rf), (ul, uh) = footprint(meta, lam, azimuth_fraction, sq(b['beam']))
        x, y = corners_of(meta)
        j0, j1 = max(0, int(np.floor((x.min() - xmin) / sx))), min(cols, int(np.ceil((x.max() - xmin) / sx)) + 1)
        i0, i1 = max(0, int(np.floor((ymax - y.max()) / sy))), min(rows, int(np.ceil((ymax - y.min()) / sy)) + 1)
        out = dict(rn=rn, rf=rf, ul=ul, uh=uh, blocks=0)
        if j1 - j0 < 1 or i1 - i0 < 1:
            return out
        n0, n1 = i1 - i0, j1 - j0
        m0, m1 = -(-n0 // ta) * ta, -(-n1 // tb) * tb
        ri = dx.minimum(dx.arange(i0, i0 + m0), i1 - 1)          # padded to whole blocks by repeating the edge
        ci = dx.minimum(dx.arange(j0, j0 + m1), j1 - 1)
        # the block's pixel centers in the burst's local frame, single precision (centimeters at orbital range)
        Rm = dx.asarray(meta['R'], np.float32)
        c0 = dx.asarray((gcen - meta['origin']) @ meta['R'].T, np.float32)
        if grid is not None:
            grid.rows(i0, i1)
        blk = src[i0:i1, j0:j1]
        pts = (blk[dx.minimum(dx.arange(m0), n0 - 1)][:, dx.minimum(dx.arange(m1), n1 - 1)] @ Rm.T + c0)
        m = len(meta['tx']) // 2
        a = dx.asarray(0.5 * (meta['tx'][m] + (meta['tx'] if meta.get('rcv') is None else meta['rcv'])[m]), np.float32)
        v = dx.asarray(meta['tx_velocity'][m] / np.linalg.norm(meta['tx_velocity'][m]), np.float32)
        w0_, w1_, w2_ = pts[..., 0] - a[0], pts[..., 1] - a[1], pts[..., 2] - a[2]
        r = dx.sqrt(w0_ * w0_ + w1_ * w1_ + w2_ * w2_)
        u = (w0_ * v[0] + w1_ * v[1] + w2_ * v[2]) / r
        del w0_, w1_, w2_
        keep = (r > rn + guard) & (r < rf - guard) & (u >= ul) & (u <= uh)
        keep[n0:] = False
        keep[:, n1:] = False
        gone = bare[i0:i1, j0:j1]
        if gone.any():                                    # pixels without a height: no place on the ground, no value
            gone = dx.asarray(gone)
            seen = keep[:n0, :n1] & gone
            with bare_lock:
                bare_seen[i0:i1, j0:j1] |= seen if dx is np else seen.get()
            keep[:n0, :n1] &= ~gone
        nt1 = m1 // tb
        tile = lambda z: z.reshape((m0 // ta, ta, nt1, tb) + z.shape[2:]).swapaxes(1, 2).reshape((-1, 256) + z.shape[2:])
        kb = tile(keep)
        tsel = dx.nonzero(kb.any(1))[0]
        if len(tsel) == 0:
            return out
        kb = kb[tsel]
        pb = tile(pts)[tsel]
        cen = 0.5 * (pb[:, 0].astype(np.float64) + pb[:, 255].astype(np.float64))      # the block's diagonal's midpoint
        doff = (pb - cen[:, None, :]).astype(np.float32)
        tt, ss = dx.nonzero(kb)
        t_ = tsel[tt]
        I = (t_ // nt1) * ta + ss // tb                   # rows and columns in the padded block
        J = (t_ % nt1) * tb + ss % tb
        uk, rk = u[I, J], r[I, J]
        I, J = ri[I], ci[J]
        g = (dx.sinc(La * (uk - sq(b['beam'])) / lam) ** 4).astype(np.float32)
        q = dx.clip(((uk - ul) / (uh - ul) * nu).astype(np.int32), 0, nu - 1)
        out.update(blocks=len(tsel), cen=cen, doff=doff, mask=kb, flat=tt * 256 + ss, I=I, J=J, g=g, gr=g * rk, q=q,
                   pixels=int(len(I)))
        if backend == 'jax':                              # the program's float64 terms, here on the reader's thread
            out['terms'] = _jax_terms(col, meta, cen, range_looks, upsample)
        return out

    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    # readers ahead of the formation: one on the cpu backend (whose kernel takes every core) and for a reader= of the
    # caller's (which need not be safe to call from two threads at once); for a device two to four, one per four of
    # the host's threads (the reader's decoding and range compression are the host's share of a burst there)
    from .exact import _threads
    ahead = 1 if backend == 'cpu' or reader is not None else max(2, min(4, _threads() // 4))
    pool = ThreadPoolExecutor(ahead)
    mid0 = meta0['burst']['index']
    host_prep = not (backend == 'cuda' and on_dev)

    def fetch(b):
        """The burst read and, off the device, its footprint prepared (on the worker, while the last one forms)."""
        col, meta = (col0, meta0) if b['index'] == mid0 else read(path, b['index'])
        return col, meta, (prepare(b, col, meta, np, goff) if host_prep else None)
    queue = deque(pool.submit(fetch, b) for b in sel[:ahead])
    try:
        for nb, b in enumerate(sel):
            t0 = time.perf_counter()
            col, meta, prep = queue.popleft().result()
            if nb + ahead < len(sel):
                queue.append(pool.submit(fetch, sel[nb + ahead]))
            timing['read'] += time.perf_counter() - t0
            t0 = time.time()
            ta0 = time.perf_counter()
            gw = 0.0
            if prep is None:                              # on this thread (the map on the device): its wait for rows
                gw0 = grid.wait if grid is not None else 0.0
                prep = prepare(b, col, meta, xp, goff_d)
                gw = (grid.wait - gw0) if grid is not None else 0.0
            k = b['beam']
            span[k] = (min(prep['rn'], span.get(k, (prep['rn'], prep['rf']))[0]), max(prep['rf'], span.get(k, (prep['rn'], prep['rf']))[1]))
            entry = dict(b, seconds=0.0, pixels=0)
            done.append(entry)
            # the wait for the map's rows counts under grid, not here
            timing['accumulate'] += time.perf_counter() - ta0 - gw
            if prep['blocks'] == 0:
                continue
            looks = _BurstLooks(col, meta, backend, range_looks, window, upsample, timing)
            tk = time.perf_counter()
            pw = looks.power(prep['cen'], prep['doff'], prep.get('terms'))
            if backend == 'cuda':
                xp.cuda.Device().synchronize()
            timing['kernel'] += time.perf_counter() - tk
            ta0 = time.perf_counter()
            if backend == 'cuda' and host_prep:
                pw = pw.get()
            I, J, q = prep['I'], prep['J'], prep['q']
            uhalf[k] = 0.5 * (prep['uh'] - prep['ul'])
            if host_prep:
                p_ = pw[prep['mask']]
                upow[k] += np.bincount(q, p_, minlength=nu)
                ucnt[k] += np.bincount(q, None, minlength=nu)
                num[k][I, J] += p_
                den[k][I, J] += prep['g']
                rsum[k][I, J] += prep['gr']
            else:
                # on the device without a wait: the pixels in the blocks' order by index, the sums by scatter (a pixel
                # once per burst: the same float32 additions as the indexed +=)
                p_ = pw.ravel()[prep['flat']]
                if k not in upow_d:
                    upow_d[k], ucnt_d[k] = xp.zeros(nu, np.float64), xp.zeros(nu, np.float64)
                if len(q):
                    _cuda_hist(nu)((int(min(1024, -(-len(q) // 256))),), (256,), (p_, q, np.int64(len(q)), upow_d[k], ucnt_d[k]))
                xp.add.at(num[k], (I, J), p_)
                xp.add.at(den[k], (I, J), prep['g'])
                xp.add.at(rsum[k], (I, J), prep['gr'])
            if backend == 'cuda':
                xp.cuda.Device().synchronize()
            timing['accumulate'] += time.perf_counter() - ta0
            entry.update(seconds=time.time() - t0, pixels=prep['pixels'])
            del looks, prep
            if progress is not None:
                progress(nb + 1, len(sel))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        if grid is not None:
            grid.close()
            timing['grid'] += grid.wait
    for k in upow_d:
        upow[k] += upow_d[k].get()
        ucnt[k] += ucnt_d[k].get()
    t_comb = time.perf_counter()
    del goff_d, goff, grid
    dev_comb = None
    if backend == 'cuda' and acc is not np:
        # the combination's working arrays (two per beam, the sort's keys) beside the sums, else the host combines
        pool_free = xp.get_default_memory_pool().free_bytes()
        if 4 * rows * cols * (2 * len(used) + 8) < 0.8 * (xp.cuda.Device().mem_info[0] + pool_free):
            dev_comb = xp
    elif backend == 'jax':
        dev_comb = _jax_combine_fits(rows, cols, len(used))
    if dev_comb is not None:
        # the combination on the device: the host's arithmetic, the medians by sorting there
        res = _combine_device(dev_comb, num, den, rsum, used, span, flatten, 0.02, jit=None if backend == 'cuda' else _jax_jit())
    else:
        if acc is not np:                                 # the sums to the host for the combination
            num, den, rsum = ({k: v.get() for k, v in dd.items()} for dd in (num, den, rsum))
        res = _combine_host(num, den, rsum, used, span, flatten, 0.02, rows, cols)
    del num, den, rsum
    (data, looks, beam), fits, offsets, unleveled = res
    profiles = {}
    for k in used:
        profiles[k] = dict(offset=0.0)
        _beam_center(profiles[k], k, uhalf, upow, ucnt, nu, sq, lam, La)
        if fits.get(k) is not None:
            profiles[k].update(fits[k])
        if k in offsets:
            profiles[k]['offset'] = offsets[k]        # dB above its (leveled) neighbour before leveling
    for k0, k1 in unleveled:
        notes.append(f'beams {k0} and {k1} do not overlap on the map: not leveled')
    if bare_seen.any():
        from .products import _nan_note
        notes.append(f'form_scansar: {_nan_note(rows * cols, int(np.count_nonzero(bare_seen)), 0)}')
        _warnings.warn(notes[-1])
    return _finish(data, looks, beam, profiles, flatten, notes, sx, sy, xmin, ymax, crs, done, meta0, lam, La, timing, t_comb,
                   t_start, backend)


def _combine_host(num, den, rsum, used, span, flatten, floor, rows, cols):
    """form_scansar's combination on the host (the sums per beam, NumPy): each beam's estimate, flattened by its
    range profile; the beams leveled in their overlaps and joined, in row bands on threads (the same values as on
    the whole arrays at once). -> ((data, looks, beam), {beam: range fit or None}, {beam: dB}, pairs not leveled)"""
    from concurrent.futures import ThreadPoolExecutor
    from .exact import _threads
    nthr = _threads()
    band = max(16, -(-rows // (4 * nthr)))
    starts = list(range(0, rows, band))

    def bands(fn):
        with ThreadPoolExecutor(nthr) as ex:
            return list(ex.map(lambda r0: fn(r0, min(rows, r0 + band)), starts))
    est, rng, fits, offsets, unleveled = {}, {}, {}, {}, []
    for k in used:
        est[k], rng[k] = np.empty((rows, cols), np.float32), np.empty((rows, cols), np.float32)

        def f(r0, r1, k=k):
            ok = den[k][r0:r1] > floor
            dk = np.where(ok, den[k][r0:r1], 1.0)
            est[k][r0:r1] = np.where(ok, num[k][r0:r1] / dk, np.nan)
            rng[k][r0:r1] = np.where(ok, rsum[k][r0:r1] / dk, np.nan)
        bands(f)
        del num[k], rsum[k]

    def fit(k):
        """The beam's range profile: the median power (dB) in 96 bins of slant range, a robust quadratic."""
        def g_(r0, r1):
            e = est[k][r0:r1]
            m = np.isfinite(e) & (e > 0)
            return rng[k][r0:r1][m], 10.0 * np.log10(e[m])
        parts = [g_(r0, min(rows, r0 + band)) for r0 in starts]
        rk = np.concatenate([q[0] for q in parts])
        if rk.size == 0:
            return None
        db = np.concatenate([q[1] for q in parts])
        edges = np.linspace(span[k][0], span[k][1], 97)
        which = np.digitize(rk, edges) - 1
        # the median of each range bin: the values sorted by bin once, each bin's run taken in turn
        order = np.argsort(which, kind='stable')
        which, db = which[order], db[order]
        cuts = np.searchsorted(which, np.arange(97))
        cen, med = [], []
        for q in range(96):
            if cuts[q + 1] - cuts[q] >= 50:
                cen.append(0.5 * (edges[q] + edges[q + 1])), med.append(np.median(db[cuts[q]:cuts[q + 1]]))
        if len(cen) < 6:
            return None
        cen, med = np.array(cen), np.array(med)
        mid, half = 0.5 * (span[k][0] + span[k][1]), 0.5 * (span[k][1] - span[k][0])
        c = _robust_quadratic((cen - mid) / half, med)
        c[2] = min(c[2], 0.0)                             # a beam's profile falls away from its center, never rises
        return dict(range=cen, db=med, fit=c, mid=mid, half=half)
    if flatten:
        with ThreadPoolExecutor(min(len(used), nthr)) as ex:
            fits = dict(zip(used, ex.map(fit, used)))
        for k in used:
            if fits[k] is None:
                continue
            c, mid, half = fits[k]['fit'], fits[k]['mid'], fits[k]['half']

            def fl(r0, r1, k=k, c=c, mid=mid, half=half):
                xr = (rng[k][r0:r1] - mid) / half
                est[k][r0:r1] = est[k][r0:r1] / 10.0 ** ((c[0] + c[1] * xr + c[2] * xr * xr) / 10.0)
            bands(fl)
    if flatten and len(used) > 1:
        # level neighbouring beams where both look: the median ratio (dB) over their overlap, chained from the first
        for k0, k1 in zip(used[:-1], used[1:]):
            def ov(r0, r1):
                a_, b_ = est[k0][r0:r1], est[k1][r0:r1]
                both = np.isfinite(a_) & np.isfinite(b_) & (a_ > 0) & (b_ > 0)
                return 10.0 * np.log10(b_[both] / a_[both])
            ratio = np.concatenate(bands(ov))
            if ratio.size >= 200:
                d = float(np.median(ratio))
                offsets[k1] = d

                def lv(r0, r1, k1=k1, d=d):
                    est[k1][r0:r1] = est[k1][r0:r1] * 10.0 ** (-d / 10.0)
                bands(lv)
            else:
                unleveled.append((k0, k1))
    looks = np.empty((rows, cols), np.float32)
    beam = np.empty((rows, cols), np.int8)
    data = np.empty((rows, cols), np.float32)

    def join(r0, r1):
        total = np.zeros((r1 - r0, cols), np.float32)
        wsum = np.zeros((r1 - r0, cols), np.float32)
        lk = np.zeros((r1 - r0, cols), np.float32)
        best = np.zeros((r1 - r0, cols), np.float32)
        bm = np.zeros((r1 - r0, cols), np.int8)
        for k in used:
            e, rg, dn = est[k][r0:r1], rng[k][r0:r1], den[k][r0:r1]
            ok = np.isfinite(e)
            half = 0.5 * (span[k][1] - span[k][0])
            # weights that fall linearly to zero over the outer tenth of the range window, times the looks' weights
            edge = np.clip((half - np.abs(np.where(ok, rg, span[k][0]) - 0.5 * (span[k][0] + span[k][1]))) / (0.1 * half), 0.02, 1.0)
            w = np.where(ok, dn * edge, 0.0).astype(np.float32)
            total += np.where(ok, e, 0.0) * w
            wsum += w
            lk += np.where(ok, dn, 0.0)
            bm[w > best] = k
            best = np.maximum(best, w)
        data[r0:r1] = np.where(wsum > 0, np.sqrt(total / np.where(wsum > 0, wsum, 1.0)), np.nan)
        looks[r0:r1], beam[r0:r1] = lk, bm
    bands(join)
    return (data, looks, beam), fits, offsets, unleveled


def _beam_center(prof, k, uhalf, upow, ucnt, nu, sq, lam, La):
    """The beam center the looks show: the shift of the model pattern that fits the mean power against u."""
    if k in uhalf and np.all(ucnt[k] > 0):
        uc = (np.arange(nu) + 0.5) / nu * 2 * uhalf[k] - uhalf[k] + sq(k)
        pdb = 10.0 * np.log10(upow[k] / ucnt[k])
        trial = np.linspace(-0.4, 0.4, 161) * uhalf[k]
        cost = [np.var(pdb - 10.0 * np.log10(pattern(uc - sq(k) - t, lam, La))) for t in trial]
        prof.update(u=uc, u_db=pdb - pdb.max(), beam_center=float(sq(k) + trial[int(np.argmin(cost))]),
                    beam_fit_db=float(np.sqrt(np.min(cost))))


def _finish(data, looks, beam, profiles, flatten, notes, sx, sy, xmin, ymax, crs, done, meta0, lam, La, timing, t_comb,
            t_start, backend):
    """form_scansar's result."""
    coef = (sx, 0.0, xmin, 0.0, -sy, ymax)
    try:
        from rasterio.transform import Affine
        transform = Affine(*coef)
    except ImportError:
        transform = coef
    if flatten:
        notes.append('beams flattened by fitted range profiles and leveled in their overlaps (empirical, not a calibration)')
    timing['combine'] = time.perf_counter() - t_comb
    timing['total'] = time.time() - t_start
    return dict(
        data=data, transform=transform, crs=crs, looks=looks, beam=beam, profiles=profiles, bursts=done, notes=notes,
        meta=dict(collector=meta0.get('collector'), scene=meta0.get('core_name'), polarization=meta0.get('polarization'),
                  wavelength=lam, start=meta0.get('start'), antenna_length=La),
        timing=timing, backend=backend)


def _jax_jit():
    import jax
    return jax.jit


def _jax_combine_fits(rows, cols, nbeams):
    """jax.numpy when the default device holds the combination (the beams' three sums and as many working arrays,
    within half its free memory), else None (the host combines)."""
    try:
        import jax.numpy as jnp
        dev = next(iter(jnp.zeros(()).devices()))        # where arrays go (a default_device context included)
        if dev.platform == 'cpu':
            return None
        st = dev.memory_stats() or {}
        free = st.get('bytes_limit', 0) - st.get('bytes_in_use', 0)
        return jnp if 4 * rows * cols * (3 * nbeams + 8) < 0.5 * free else None
    except Exception:
        return None
