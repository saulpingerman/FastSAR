"""Exact (direct) backprojection onto arbitrary points: any output grid (ground plane, slant plane, a DEM surface,
a map projection), monostatic or bistatic, on every backend. Its cost is pulses x points, so for large planar
images factorized backprojection (form_image) is the fast path; this is for grids FFBP does not cover, for
coregistered stacks formed onto one set of points, and as a reference.

    img = fastsar.backproject(S, ant, fmin, df, points)                 # monostatic, points [..., 3]
    img = fastsar.backproject(S, tx, fmin, df, points, rcv=rcv)        # bistatic

S [P, K] is the frequency-domain phase history motion compensated to the scene reference point (the origin of the
coordinates of ant, tx, rcv and points), so that a scatterer at x contributes exp(-j 4 pi f dR / c) with
dR = |x - a| - |a| (monostatic) or dR = (|x - tx| + |x - rcv| - |tx| - |rcv|) / 2 (bistatic), the CPHD convention.

Each pulse is range compressed by a zero-padded inverse FFT (upsample times the sample count, rounded up to a
power of two) and read with linear interpolation, circularly: a frequency-domain phase history is periodic in range
with period c / (2 df), so a scene may lie anywhere within that period about the reference range. Against a 128x reference on a simulated scene the image error
is -39 dB at upsample=2, -51 at 4, -63 at 8 (the default), -75 at 16 and -88 at 32: 12 dB per doubling.
Ranges are computed in float64 at the center of each block of nearby points and in float32 only for offsets
within the block, so float32 kernels keep their accuracy at orbital range.
"""
import ctypes, os

import numpy as np

C = 299792458.0
BLOCK = 256


def _window(P, K):
    from .api import _window as w
    return w(P, K)


def _order(points, reach=None):
    """Points [..., 3] grouped into spatially compact blocks of BLOCK: (index [nb * BLOCK] of the point in each
    block slot, mask [nb * BLOCK] of the slots that hold their point for the output (padding repeats points), block
    centers [nb, 3], offsets of each slot's point from its block's center [nb, BLOCK, 3] float32). A grid of points
    [n0, n1, 3] is cut into tiles of its own indices (a by b = BLOCK, about square in metres), compact whatever its
    size; other point sets go in
    Morton order on a grid fine enough that a block spans few cells (where the curve jumps between quadrants a block
    can span the jump). reach (m): a block with a point farther than this from its center is made again as blocks of
    points that lie in one cell of 2 reach / sqrt(3) a side (_reach, m, or one for each axis), each filled up with its last
    point; the other blocks stay as they are, so a grid of pixels a few meters apart has the blocks it has without
    it.
    A point that is not finite (at least one is) takes the place of a finite one of its block, so that the block's center is
    that of the others; and points that a void's code puts far off in height (-9999) leave the block they share with others
    (_voids)."""
    p = points.reshape(-1, 3).astype(np.float64)
    N = len(p)
    lost = ~np.isfinite(p).all(1)
    lost = lost if lost.any() else None
    if points.ndim == 3 and points.shape[0] >= 2 and points.shape[1] >= 2 and BLOCK == 256:
        n0, n1 = points.shape[:2]
        # tiles of a by b = 256 points, the shape whose longer side in metres is the shortest at the grid's center
        c0, c1 = n0 // 2, n1 // 2
        with np.errstate(invalid='ignore'):                             # (between two infinite heights)
            s0 = _spacing(points[min(c0 + 1, n0 - 1), c1] - points[min(c0, n0 - 2), c1], points)
            s1 = _spacing(points[c0, min(c1 + 1, n1 - 1)] - points[c0, min(c1, n1 - 2)], points.swapaxes(0, 1))
        a = min((2 ** k for k in range(9)), key=lambda a: max(a * s0, (256 // a) * s1))
        b = 256 // a
        m0, m1 = -(-n0 // a) * a, -(-n1 // b) * b
        idx = np.pad(np.arange(N).reshape(n0, n1), ((0, m0 - n0), (0, m1 - n1)), mode='edge')
        own = np.pad(np.ones((n0, n1), bool), ((0, m0 - n0), (0, m1 - n1)))
        index = idx.reshape(m0 // a, a, m1 // b, b).transpose(0, 2, 1, 3).reshape(-1)
        mask = own.reshape(m0 // a, a, m1 // b, b).transpose(0, 2, 1, 3).reshape(-1)
    else:
        if lost is not None:
            p[lost] = p[np.argmin(lost)]
        lo, hi = p.min(0), p.max(0)
        q = ((p - lo) / np.maximum(hi - lo, 1e-9) * 1023).astype(np.int64)

        def spread(v):
            v = v & 0x3FF
            v = (v | (v << 16)) & 0x030000FF
            v = (v | (v << 8)) & 0x0300F00F
            v = (v | (v << 4)) & 0x030C30C3
            return (v | (v << 2)) & 0x09249249
        order = np.argsort(spread(q[:, 0]) | (spread(q[:, 1]) << 1) | (spread(q[:, 2]) << 2), kind='stable')
        nb = -(-N // BLOCK)
        index = np.concatenate([order, np.full(nb * BLOCK - N, order[-1])])
        mask = np.arange(nb * BLOCK) < N
    if lost is not None:                                                # each lost point at the block's first known one
        at = index.reshape(-1, BLOCK)
        at = at[lost[at].any(1)]
        gone = lost[at]
        known = at[np.arange(len(at)), np.argmin(gone, 1)]              # (a block without one: at any known point)
        known = np.where(lost[known], np.argmin(lost), known)
        p[at[gone]] = p[np.repeat(known, gone.sum(1))]

    def blocks():
        pb = p[index].reshape(-1, BLOCK, 3)
        lo, hi = pb.min(1), pb.max(1)
        cen = 0.5 * (lo + hi)
        return pb, hi - lo, cen, pb - cen[:, None, :]
    pb, span, cen, d = blocks()
    apart, group = _voids(pb, span)
    if apart is not None:
        index, mask = _regrouped(index, mask, apart, group[mask[np.repeat(apart, BLOCK)]])
        _, _, cen, d = blocks()
    if reach is not None:
        reach = np.broadcast_to(np.asarray(reach, np.float64), 3)
        far = ((d / reach) ** 2).sum(-1).max(1) > 1
        if far.any():
            at = p[index[np.repeat(far, BLOCK) & mask]]
            index, mask = _regrouped(index, mask, far, np.floor((at - at.min(0)) / (2 * reach / np.sqrt(3) * (1 - 1e-9)))
                                     .astype(np.int64))
            _, _, cen, d = blocks()
    return index, mask, cen, d.astype(np.float32)


def _spacing(step, points):
    """The spacing of a grid's points [n0, n1, 3] along the first axis: the length of `step` [3], from one point to the next at its
    center; where one of the two is not finite, or a void's code sets their heights more than VOID m apart, the median of some
    lines'. (A jump along the ground there, between two parts of a scene, is the grid's own.)"""
    if np.isfinite(step).all() and abs(step[2]) <= VOID:
        return np.linalg.norm(step)
    d = np.linalg.norm(np.diff(points[:, ::max(1, points.shape[1] // 16)], axis=0), axis=-1)
    d = d[np.isfinite(d)]
    return float(np.median(d)) if d.size else 1.0


VOID = 300.0          # m, the gap in height that sets a void's points apart from the others of their block


def _voids(pb, span):
    """The blocks [nb, BLOCK, 3] (of extent span [nb, 3]) whose heights, the third axis, fall in two or three groups with
    nothing between them over VOID m at least and half of the block's extent: ground beside points whose height is a void's
    code (-9999, -32768). Their common center would lie between them, and the float32 offsets from it would cost the ground's
    points their phase at wavelengths where _reach is longer. -> (the blocks [nb], keys [n * BLOCK, 2] of those blocks' slots:
    the block, and the group), or (None, None)."""
    wide = np.flatnonzero(span[:, 2] > VOID)
    if not len(wide):
        return None, None
    z = pb[wide, :, 2]
    gap = np.diff(np.sort(z, axis=1), axis=1)
    cut = gap > VOID
    n = cut.sum(1)
    pick = (n >= 1) & (n <= 2) & ((gap * cut).sum(1) >= 0.5 * span[wide, 2])
    if not pick.any():
        return None, None
    wide, group = wide[pick], np.empty((pick.sum(), BLOCK), np.int64)
    np.put_along_axis(group, np.argsort(z[pick], axis=1), np.pad(np.cumsum(cut[pick], 1), ((0, 0), (1, 0))), 1)
    apart = np.zeros(len(pb), bool)
    apart[wide] = True
    return apart, np.c_[np.repeat(np.arange(len(wide)), BLOCK), group.ravel()]


def _regrouped(index, mask, which, key):
    """_order's index and mask with the blocks `which` [nb] made again as blocks of points of one key, at the end, each
    filled up with its last point. key [n, k]: integers for the points those blocks hold (their slots under the mask, in
    order)."""
    pts = index[np.repeat(which, BLOCK) & mask]
    o = np.lexsort(key.T)                                               # (stable: the order within a key is kept)
    pts, key = pts[o], key[o]
    new = np.r_[True, (key[1:] != key[:-1]).any(1)]
    first = np.flatnonzero(new)
    place = np.arange(len(pts)) - first[np.cumsum(new) - 1]             # a point's number among those of its key
    start = np.flatnonzero(new | (place % BLOCK == 0))                  # each new block's first point
    stop = np.r_[start[1:], len(pts)]
    at = start[:, None] + np.arange(BLOCK)
    keep = np.repeat(~which, BLOCK)
    return (np.concatenate([index[keep], pts[np.minimum(at, stop[:, None] - 1)].ravel()]),
            np.concatenate([mask[keep], (at < stop[:, None]).ravel()]))


def _reach(kcyc, troposphere=None):
    """The distance (m) from its block's center to which a point's phase is carried by float32 offsets: rounding, some
    1.2e-7 of the distance, then turns it by about a degree (360 m at 9.65 GHz, 2.8 km at 1.257 GHz; kcyc: cycles per
    meter of range). With a troposphere, whose offset is taken as linear across a block, 300 m at most, and 60 m in
    height (the third axis: a troposphere's frame is local): its curvature turns points 100 m apart in height by 0.7
    degree at C band, and goes with the square."""
    r = 1.0 / 360.0 / 1.2e-7 / kcyc
    return r if troposphere is None else np.array([min(r, 300.0), min(r, 300.0), 60.0])


def range_compress(S, nfft, xp=np):
    """S [p, K] -> [p, nfft] complex, zero delay at index nfft // 2, carrier fmin + (K // 2) df removed; the sum of
    the samples, not their mean (the unnormalized inverse transform), so that images have the gain of form_image."""
    P, K = S.shape
    h = K // 2
    pad = xp.zeros((P, nfft), dtype=S.dtype)
    pad[:, :K - h] = S[:, h:]
    pad[:, nfft - h:] = S[:, :h]
    if xp is np:                                   # threaded (NumPy's transform is not), as OMP_NUM_THREADS allows
        import scipy.fft
        from .exact import _threads
        # the shift by half the transform as alternating signs of its input, and the unnormalized sum: one pass
        pad[:, 1:K - h:2] *= -1
        t0 = nfft - h
        pad[:, t0 + (1 - t0 % 2)::2] *= -1
        return scipy.fft.ifft(pad, axis=1, norm='forward', workers=_threads(), overwrite_x=True)
    return xp.fft.fftshift(xp.fft.ifft(pad, axis=1), axes=1) * nfft


def _centers(tx, rcv, ref, cen, nfft, inv_dr, kcyc):
    """float64 center terms for pulses tx [p, 3] and blocks cen [nb, 3]: integer and fractional range bin of the
    block center, its phase in cycles (wrapped), and the center-to-antenna vectors and their lengths in float32."""
    wt = cen[None, :, :] - tx[:, None, :]
    rt = np.linalg.norm(wt, axis=2)
    if rcv is None:
        dR = rt - ref[:, None]
        wr = rr = None
    else:
        wr = cen[None, :, :] - rcv[:, None, :]
        rr = np.linalg.norm(wr, axis=2)
        dR = 0.5 * (rt + rr) - ref[:, None]
    t = dR * inv_dr + nfft // 2
    ti = np.floor(t)
    ph = kcyc * dR
    out = dict(ti=ti.astype(np.int32), tf=(t - ti).astype(np.float32), ph=(ph - np.round(ph)).astype(np.float32),
               wt=wt.astype(np.float32), rt=rt.astype(np.float32))
    if rcv is not None:
        out.update(wr=wr.astype(np.float32), rr=rr.astype(np.float32))
    return out


def _delta(d, w, r):
    """|w + d| - |w| for block offsets d [nb, B, 3] and center-to-antenna vectors w [p, nb, 3], r [p, nb], in the
    cancellation-free form (2 d.w + |d|^2) / (|w + d| + |w|)."""
    dd = (d * d).sum(-1)[None]
    dw = (d[None] * w[:, :, None, :]).sum(-1)
    wd = np.sqrt(np.maximum(r[:, :, None] ** 2 + 2 * dw + dd, 0))
    return (2 * dw + dd) / (wd + r[:, :, None])


# ---------------------------------------------------------------------------------------------------- CPU (C++)

_CPU_SRC = r'''
#include <algorithm>
#include <cmath>
#include <complex>
#include "par.hpp"
extern "C" void bp_points(const float* rre, const float* rim, int P, int nfft, const double* tx, const double* rcv,
                          const double* ref, const double* pts, int N, double inv_dr, double kcyc, double* ore, double* oim) {
  const double two_pi = 6.283185307179586;
  par::for_dynamic(N, 64, [&](long n) {
    const double x = pts[3*n], y = pts[3*n+1], z = pts[3*n+2];
    double are = 0.0, aim = 0.0;
    for (int p = 0; p < P; ++p) {
      const double* a = tx + 3*p;
      double ax = x - a[0], ay = y - a[1], az = z - a[2];
      double dR = std::sqrt(ax*ax + ay*ay + az*az);
      if (rcv) {
        const double* b = rcv + 3*p;
        double bx = x - b[0], by = y - b[1], bz = z - b[2];
        dR = 0.5 * (dR + std::sqrt(bx*bx + by*by + bz*bz));
      }
      dR -= ref[p];
      double t = dR * inv_dr + (nfft / 2);
      double tf = std::floor(t);
      long i = (long)tf % nfft;
      if (i < 0) i += nfft;
      const long i1 = (i + 1 == nfft) ? 0 : i + 1;
      double w = t - tf;
      const float* rr = rre + (long)p * nfft;
      const float* ri = rim + (long)p * nfft;
      double vre = rr[i] + w * (rr[i1] - rr[i]), vim = ri[i] + w * (ri[i1] - ri[i]);
      double ph = kcyc * dR;
      ph = two_pi * (ph - std::nearbyint(ph));
      double c = std::cos(ph), s = std::sin(ph);
      are += vre * c - vim * s;
      aim += vre * s + vim * c;
    }
    ore[n] += are;
    oim[n] += aim;
  });
}
// the same with a per-pixel azimuth window: pulse p weighs pixel x by wa + (1 - wa) cos(2 pi u), zero for |u| > 1/2,
// u = (sin_p(x) - sb[p]) / (w0 + w1 R), sin_p(x) = dir_p . (x - a_p) / |x - a_p| (the mean of the two legs when
// bistatic) and R the pixel's range (the legs' mean)
// ant > 0 divides the weight by the two-way pattern of a uniform aperture, sinc^2(ant (sin_p(x) - sb[p])) with
// ant = length / wavelength (ESA's azimuth antenna pattern correction). rvel, rdel: the receiver's velocity [P, 3]
// and the two-way delay [P] at which rcv was taken; the receiver of each pixel is then moved to its own delay.
// rsh [P]: the envelope's shift per unit sine of the look angle (the chirp's Doppler coupling), or null
extern "C" void bp_points_beam(const float* rre, const float* rim, int P, int nfft, const double* tx, const double* rcv,
                               const double* ref, const double* pts, int N, double inv_dr, double kcyc, const double* dir,
                               const double* sb, double w0, double w1, double wa, double ant, const double* rvel,
                               const double* rdel, const double* rsh, double edge, const int* plo, const int* phi, int pbase,
                               double* ore, double* oim) {
  const double c_light = 299792458.0, pi = 3.141592653589793;
  const double two_pi = 6.283185307179586;
  // groups of 64 consecutive points, the pulses outermost within a group: neighbouring points read neighbouring
  // samples of one pulse's profile (a megabyte a pulse; with the points outermost every read was a cache miss)
  const long G = 64, ng = ((long)N + G - 1) / G;
  par::for_dynamic(ng, 1, [&](long g) {
    const long n0 = g * G, n1 = std::min<long>(N, n0 + G);
    // the pulses that can weigh the group's points (plo, phi: global pulse indices; the chunk starts at pbase)
    int p_a = 0, p_b = P;
    if (plo) {
      p_a = P; p_b = 0;
      for (long n = n0; n < n1; ++n) {
        p_a = std::min(p_a, std::max(0, plo[n] - pbase));
        p_b = std::max(p_b, std::min(P, phi[n] - pbase));
      }
    }
    double are[64], aim[64];
    for (int k = 0; k < 64; ++k) { are[k] = 0.0; aim[k] = 0.0; }
    for (int p = p_a; p < p_b; ++p) {
      const double* a = tx + 3*p;
      const double* dv = dir + 3*p;
      const float* rr = rre + (long)p * nfft;
      const float* ri = rim + (long)p * nfft;
      for (long n = n0; n < n1; ++n) {
        if (plo && (p + pbase < plo[n] || p + pbase >= phi[n])) continue;
        const double x = pts[3*n], y = pts[3*n+1], z = pts[3*n+2];
        double ax = x - a[0], ay = y - a[1], az = z - a[2];
        double r1 = std::sqrt(ax*ax + ay*ay + az*az), R = r1;
        double sn = (dv[0]*ax + dv[1]*ay + dv[2]*az) / r1;
        if (rcv) {
          const double* b = rcv + 3*p;
          double bx = x - b[0], by = y - b[1], bz = z - b[2];
          double r2 = std::sqrt(bx*bx + by*by + bz*bz);
          if (rvel) {                               // the receiver where it is when this pixel's echo arrives
            const double* v = rvel + 3*p;
            const double dtau = (r1 + r2) / c_light - rdel[p];
            bx -= v[0] * dtau; by -= v[1] * dtau; bz -= v[2] * dtau;
            r2 = std::sqrt(bx*bx + by*by + bz*bz);
          }
          R = 0.5 * (r1 + r2);
          sn = 0.5 * (sn + (dv[0]*bx + dv[1]*by + dv[2]*bz) / r2);
        }
        const double u = (sn - sb[p]) / (w0 + w1 * R);
        if (!(u >= -0.5 && u <= 0.5)) continue;
        double wt;
        if (edge > 0) {            // flat to 1/2 - edge, then a raised cosine to zero at 1/2
          const double au = std::fabs(u) - (0.5 - edge);
          wt = au <= 0 ? 1.0 : 0.5 * (1.0 + std::cos(3.141592653589793 * au / edge));
        } else {
          wt = wa + (1.0 - wa) * std::cos(two_pi * u);
        }
        if (ant > 0) {
          const double q = pi * ant * (sn - sb[p]);
          const double gq = (std::fabs(q) < 1e-9) ? 1.0 : std::sin(q) / q;
          wt /= gq * gq;
        }
        const double dR = R - ref[p];
        // the chirp's range-Doppler coupling: the echo's envelope lies rsh[p] sn nearer (rsh = |v| f_c / K_r), its
        // carrier phase where the geometry puts it
        double t = (rsh ? dR - rsh[p] * sn : dR) * inv_dr + (nfft / 2);
        double tf = std::floor(t);
        long i = (long)tf % nfft;
        if (i < 0) i += nfft;
        const long i1 = (i + 1 == nfft) ? 0 : i + 1;
        double w = t - tf;
        double vre = rr[i] + w * (rr[i1] - rr[i]), vim = ri[i] + w * (ri[i1] - ri[i]);
        double ph = kcyc * dR;
        ph = two_pi * (ph - std::nearbyint(ph));
        double c = std::cos(ph), s = std::sin(ph);
        are[n - n0] += wt * (vre * c - vim * s);
        aim[n - n0] += wt * (vre * s + vim * c);
      }
    }
    for (long n = n0; n < n1; ++n) { ore[n] += are[n - n0]; oim[n] += aim[n - n0]; }
  });
}
'''
# The beam kernel by block of 256 points in single precision, as the CUDA kernel computes it (block centers and
# their terms per pulse in float64, the points' offsets in float32): the arithmetic of a pulse over a block's
# points is branch free and vectorizes, and the profile is read at neighbouring samples.
_CPU_BLOCK_SRC = r"""
#include <algorithm>
#include <cmath>
#include "par.hpp"
namespace {
// sin and cos of 2 pi x for |x| <= 1/2: folded to |x| <= 1/4, then polynomials (errors under 4e-6 and 5e-7)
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
extern "C" void bp_blocks_beam_f32(const float* rc, int P, int nfft, const double* tx, const double* rcv,
                                   const double* ref, const double* cen, const float* d, int shared, long nb, double inv_dr,
                                   double kcyc, const double* dir, const double* sb, double w0, double w1, double wa, double ant,
                                   const double* rvel, const double* rdel, const double* rsh, double edge, const int* blo,
                                   const int* bhi, int pbase, float* ore, float* oim) {
  const int B = 256, mask = nfft - 1;                       // nfft is a power of two
  const float inv_c = 3.3356409519815204e-9f, f_inv_dr = (float)inv_dr, f_kcyc = (float)kcyc;
  const float f_w0 = (float)w0, f_w1 = (float)w1, f_wa = (float)wa, f_ant = (float)ant, f_edge = (float)edge;
  const float m_edge = edge > 0 ? 1.f : 0.f, inv_edge = edge > 0 ? (float)(1.0 / edge) : 0.f;
  const float a_win = edge > 0 ? 0.5f : f_wa;              // the raised cosine is the window with a = 1/2
  par::for_dynamic(nb, 16, [&](long b) {
    const int plo = blo ? std::max(0, blo[b] - pbase) : 0, phi = bhi ? std::min(P, bhi[b] - pbase) : P;
    if (plo >= phi) return;
    const double cx = cen[3*b], cy = cen[3*b+1], cz = cen[3*b+2];
    const float* db = shared ? d : d + (long)b * B * 3;
    alignas(64) float dx[B], dy[B], dz[B], dd[B], are[B], aim[B], wt[B], fr[B], cs[B], sn_[B];
    alignas(64) int ix[B];
    for (int j = 0; j < B; ++j) {
      dx[j] = db[3*j]; dy[j] = db[3*j+1]; dz[j] = db[3*j+2];
      dd[j] = dx[j]*dx[j] + dy[j]*dy[j] + dz[j]*dz[j];
      are[j] = 0.f; aim[j] = 0.f;
    }
    for (int p = plo; p < phi; ++p) {
      const double* a = tx + 3*p;
      const double* dv = dir + 3*p;
      const double wx = cx - a[0], wy = cy - a[1], wz = cz - a[2];
      const double rt_d = std::sqrt(wx*wx + wy*wy + wz*wz);
      double dR = rt_d;
      const float wtx = (float)wx, wty = (float)wy, wtz = (float)wz, rt = (float)rt_d;
      const float ux = (float)dv[0], uy = (float)dv[1], uz = (float)dv[2];
      const float dt = (float)(dv[0]*wx + dv[1]*wy + dv[2]*wz);
      const float sbp = (float)sb[p], rshp = rsh ? (float)rsh[p] : 0.f;
      // the receive leg always (the transmit leg again for a monostatic collection) and the receiver's move always
      // (zero without one): the loop over the block's points then has no branch and vectorizes whole
      float wrx = wtx, wry = wty, wrz = wtz, rr = rt, dr = dt, rvx = 0.f, rvy = 0.f, rvz = 0.f, dtau0 = 0.f, urv = 0.f;
      if (rcv) {
        const double* q = rcv + 3*p;
        const double vx = cx - q[0], vy = cy - q[1], vz = cz - q[2];
        const double rr_d = std::sqrt(vx*vx + vy*vy + vz*vz);
        dR = 0.5 * (dR + rr_d);
        wrx = (float)vx; wry = (float)vy; wrz = (float)vz; rr = (float)rr_d;
        dr = (float)(dv[0]*vx + dv[1]*vy + dv[2]*vz);
        if (rvel) {
          const double* v = rvel + 3*p;
          rvx = (float)v[0]; rvy = (float)v[1]; rvz = (float)v[2];
          dtau0 = (float)((rt_d + rr_d) / 299792458.0 - rdel[p]);
          urv = ux*rvx + uy*rvy + uz*rvz;
        }
      }
      dR -= ref[p];
      const double t0 = dR * inv_dr + (nfft / 2), tfl = std::floor(t0);
      const int ti = (int)((long)tfl & mask);
      const float tf0 = (float)(t0 - tfl);
      const double ph_d = kcyc * dR;
      const float ph0 = (float)(ph_d - std::nearbyint(ph_d));
      const float* pc = rc + 2 * (long)p * nfft;              // the pulse's profile, real and imaginary interleaved
      #pragma omp simd
      for (int j = 0; j < B; ++j) {
        const float dw = dx[j]*wtx + dy[j]*wty + dz[j]*wtz;
        const float del1 = (2.f*dw + dd[j]) / (std::sqrt(std::max(rt*rt + 2.f*dw + dd[j], 0.f)) + rt);
        const float ddir = dx[j]*ux + dy[j]*uy + dz[j]*uz;
        const float dvv = dx[j]*wrx + dy[j]*wry + dz[j]*wrz;
        float del2 = (2.f*dvv + dd[j]) / (std::sqrt(std::max(rr*rr + 2.f*dvv + dd[j], 0.f)) + rr);
        // the receiver moved on by v dtau: |x - b - v dtau| - |x - b| to first order, at the point's own delay
        const float dtau = dtau0 + (del1 + del2) * inv_c;
        const float vb = (rvx*(wrx + dx[j]) + rvy*(wry + dy[j]) + rvz*(wrz + dz[j])) / (rr + del2);
        del2 -= vb * dtau;
        const float drd = dr + ddir - urv * dtau;
        const float del = 0.5f * (del1 + del2);
        const float sn = 0.5f * ((dt + ddir) / (rt + del1) + drd / (rr + del2));
        const float R = 0.5f * (rt + del1 + rr + del2);
        const float u = (sn - sbp) / (f_w0 + f_w1 * R);
        const float au = std::fabs(u);
        // the window: a + (1 - a) cos(2 pi u), or with an edge 1 to |u| = 1/2 - edge and a raised cosine beyond (one
        // cosine for both)
        float s1, c1;
        const float e = std::min(std::max((au - (0.5f - f_edge)) * inv_edge, 0.f), 1.f);
        sincos2pi(m_edge * 0.5f * e + (1.f - m_edge) * std::min(std::max(u, -0.5f), 0.5f), s1, c1);
        float w = a_win + (1.f - a_win) * c1;
        // divided by the antenna's two-way pattern sinc^2(ant (sn - sb)) (sin(pi a) = sin(2 pi a / 2)); 1 without one
        const float q = std::min(std::max(0.5f * f_ant * (sn - sbp), -0.5f), 0.5f);
        float sq, cq;
        sincos2pi(q, sq, cq);
        const float pq = 6.283185307f * q;
        const float g = std::fabs(pq) < 1e-4f ? 1.f : sq / pq;
        w /= g * g;
        wt[j] = au <= 0.5f ? w : 0.f;
        const float tt = tf0 + (del - rshp * sn) * f_inv_dr, fl = std::floor(tt);
        ix[j] = ti + (int)fl;
        fr[j] = tt - fl;
        float ph = ph0 + f_kcyc * del;
        ph -= std::nearbyint(ph);
        sincos2pi(ph, sn_[j], cs[j]);
      }
      for (int j = 0; j < B; ++j) {
        if (wt[j] == 0.f) continue;
        const int i = ix[j] & mask, i1 = (i + 1) & mask;
        const float vre = pc[2*i] + fr[j] * (pc[2*i1] - pc[2*i]), vim = pc[2*i+1] + fr[j] * (pc[2*i1+1] - pc[2*i+1]);
        are[j] += wt[j] * (vre * cs[j] - vim * sn_[j]);
        aim[j] += wt[j] * (vre * sn_[j] + vim * cs[j]);
      }
    }
    for (int j = 0; j < B; ++j) { ore[b*B + j] += are[j]; oim[b*B + j] += aim[j]; }
  });
}
"""
_cpu_block_lib = None


def _cpu_blocks():
    global _cpu_block_lib
    if _cpu_block_lib is None:
        from ._build import shared_object, cpu_flags_env
        so = shared_object('bp_cpu_blocks', _CPU_BLOCK_SRC, (cpu_flags_env() or '-O3 -march=native').split()
                           + ['-fno-math-errno', '-fno-trapping-math'])
        L = ctypes.CDLL(so)
        f32 = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
        f64 = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        vp, dbl, ci = ctypes.c_void_p, ctypes.c_double, ctypes.c_int
        c64 = np.ctypeslib.ndpointer(np.complex64, flags='C_CONTIGUOUS')
        L.bp_blocks_beam_f32.argtypes = [c64, ci, ci, f64, vp, f64, f64, f32, ci, ctypes.c_long, dbl, dbl, f64, f64, dbl, dbl,
                                         dbl, dbl, vp, vp, vp, dbl, vp, vp, ci, f32, f32]
        _cpu_block_lib = L
    return _cpu_block_lib


_cpu_lib = None


def _cpu():
    global _cpu_lib
    if _cpu_lib is None:
        from ._build import shared_object, cpu_flags_env
        so = shared_object('bp_cpu', _CPU_SRC, (cpu_flags_env() or '-O3 -march=native').split())
        L = ctypes.CDLL(so)
        f32 = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
        f64 = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        L.bp_points.argtypes = [f32, f32, ctypes.c_int, ctypes.c_int, f64, ctypes.c_void_p, f64, f64, ctypes.c_int,
                                ctypes.c_double, ctypes.c_double, f64, f64]
        L.bp_points_beam.argtypes = [f32, f32, ctypes.c_int, ctypes.c_int, f64, ctypes.c_void_p, f64, f64, ctypes.c_int,
                                     ctypes.c_double, ctypes.c_double, f64, f64, ctypes.c_double, ctypes.c_double,
                                     ctypes.c_double, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                     ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, f64, f64]
        _cpu_lib = L
    return _cpu_lib


def _run_cpu(S, tx, rcv, ref, pts, nfft, inv_dr, kcyc, chunk, beam=None, span=None):
    L = _cpu()
    N = len(pts)
    if N > 2**31 - 1:
        raise ValueError(f'{N} points: the cpu kernel addresses at most 2^31 - 1 points per call; backproject in pieces')
    ore, oim = np.zeros(N), np.zeros(N)
    pts = np.ascontiguousarray(pts, np.float64)
    if span is not None:
        plo, phi = (np.ascontiguousarray(v, np.int32) for v in span)
    for p0 in range(0, len(S), chunk):
        sl = slice(p0, min(len(S), p0 + chunk))
        if span is not None and not ((plo < sl.stop) & (phi > p0)).any():
            continue
        rc = range_compress(S[sl].astype(np.complex64), nfft).astype(np.complex64)
        t = np.ascontiguousarray(tx[sl])
        r = None if rcv is None else np.ascontiguousarray(rcv[sl])
        args = (np.ascontiguousarray(rc.real), np.ascontiguousarray(rc.imag), len(t), nfft, t,
                None if r is None else r.ctypes.data, np.ascontiguousarray(ref[sl]), pts, N, inv_dr, kcyc)
        if beam is None:
            L.bp_points(*args, ore, oim)
        else:
            rv = None if beam['rcv_vel'] is None else np.ascontiguousarray(beam['rcv_vel'][sl])
            rd = None if beam['rcv_vel'] is None else np.ascontiguousarray(beam['rcv_delay'][sl])
            rs = None if beam['range_shift'] is None else np.ascontiguousarray(beam['range_shift'][sl])
            L.bp_points_beam(*args, np.ascontiguousarray(beam['d'][sl]), np.ascontiguousarray(beam['s'][sl]), beam['w0'],
                             beam['w1'], beam['a'], beam['antenna'], None if rv is None else rv.ctypes.data,
                             None if rd is None else rd.ctypes.data, None if rs is None else rs.ctypes.data, beam['edge'],
                             None if span is None else plo.ctypes.data, None if span is None else phi.ctypes.data, p0, ore, oim)
    return (ore + 1j * oim).astype(np.complex64)


# ---------------------------------------------------------------------------------------------------- CUDA

_CUDA_SRC = r'''
extern "C" __global__ void bp_blocks(const float2* rc, int P, int nfft, const double* tx, const double* rcv,
                                     const double* ref, const double* cen, const float* d, double inv_dr, double kcyc, float2* out) {
  // one thread block per block of 256 points (one thread per point); the block's center terms for 256 pulses at a
  // time are computed in float64 by the block's threads and shared, offsets are handled in float32
  __shared__ float s_wt[256][3], s_rt[256], s_wr[256][3], s_rr[256], s_tf[256], s_ph[256];
  __shared__ int s_ti[256];
  const int b = blockIdx.x, j = threadIdx.x;
  const double cx = cen[3*b], cy = cen[3*b+1], cz = cen[3*b+2];
  const float dx = d[(b*256 + j)*3], dy = d[(b*256 + j)*3 + 1], dz = d[(b*256 + j)*3 + 2];
  const float dd = dx*dx + dy*dy + dz*dz;
  float are = 0.f, aim = 0.f;
  for (int p0 = 0; p0 < P; p0 += 256) {
    const int p = p0 + j;
    if (p < P) {
      const double* a = tx + 3*p;
      double wx = cx - a[0], wy = cy - a[1], wz = cz - a[2];
      double rt = sqrt(wx*wx + wy*wy + wz*wz), dR = rt;
      s_wt[j][0] = (float)wx; s_wt[j][1] = (float)wy; s_wt[j][2] = (float)wz; s_rt[j] = (float)rt;
      if (rcv) {
        const double* q = rcv + 3*p;
        double vx = cx - q[0], vy = cy - q[1], vz = cz - q[2];
        double rr = sqrt(vx*vx + vy*vy + vz*vz);
        dR = 0.5 * (dR + rr);
        s_wr[j][0] = (float)vx; s_wr[j][1] = (float)vy; s_wr[j][2] = (float)vz; s_rr[j] = (float)rr;
      }
      dR -= ref[p];
      double t = dR * inv_dr + (nfft / 2), tf = floor(t), ph = kcyc * dR;
      s_ti[j] = (int)tf; s_tf[j] = (float)(t - tf); s_ph[j] = (float)(ph - rint(ph));
    }
    __syncthreads();
    const int np = min(256, P - p0);
    for (int k = 0; k < np; ++k) {
      float dw = dx*s_wt[k][0] + dy*s_wt[k][1] + dz*s_wt[k][2];
      float del = (2.f*dw + dd) / (sqrtf(fmaxf(s_rt[k]*s_rt[k] + 2.f*dw + dd, 0.f)) + s_rt[k]);
      if (rcv) {
        float dv = dx*s_wr[k][0] + dy*s_wr[k][1] + dz*s_wr[k][2];
        del = 0.5f * (del + (2.f*dv + dd) / (sqrtf(fmaxf(s_rr[k]*s_rr[k] + 2.f*dv + dd, 0.f)) + s_rr[k]));
      }
      float t = s_tf[k] + del * (float)inv_dr, tf = floorf(t);
      int i = (s_ti[k] + (int)tf) % nfft;
      if (i < 0) i += nfft;
      const int i1 = (i + 1 == nfft) ? 0 : i + 1;
      float w = t - tf;
      float2 r0 = rc[(long)(p0 + k) * nfft + i], r1 = rc[(long)(p0 + k) * nfft + i1];
      float vre = r0.x + w * (r1.x - r0.x), vim = r0.y + w * (r1.y - r0.y);
      float ph = s_ph[k] + (float)kcyc * del;
      float s, c;
      sincospif(2.f * (ph - rintf(ph)), &s, &c);
      are += vre * c - vim * s;
      aim += vre * s + vim * c;
    }
    __syncthreads();
  }
  float2 o = out[b*256 + j];
  out[b*256 + j] = make_float2(o.x + are, o.y + aim);
}
'''


_CUDA_BEAM_SRC = r'''
extern "C" __global__ void bp_blocks_beam(const float2* rc, int P, int nfft, const double* tx, const double* rcv,
                                          const double* ref, const double* cen, const float* d, double inv_dr, double kcyc,
                                          const double* dir, const double* sb, double w0, double w1, double wa, double ant,
                                          const double* rvel, const double* rdel, const double* rsh, double edge,
                                          const int* blo, const int* bhi, int pbase, float2* out) {
  // bp_blocks with the per-pixel azimuth window of the cpu kernel bp_points_beam: the sine of a pixel's look angle
  // from pulse p is (dir . (cen - a) + dir . d) / |x - a|, the first term per block and pulse in float64
  __shared__ float s_wt[256][3], s_rt[256], s_wr[256][3], s_rr[256], s_tf[256], s_ph[256], s_dir[256][3], s_dt[256], s_dr[256], s_sb[256];
  __shared__ float s_rv[256][3], s_dtau[256], s_rsh[256];
  __shared__ int s_ti[256];
  const int b = blockIdx.x, j = threadIdx.x;
  if (blo && (pbase + P <= blo[b] || pbase >= bhi[b])) return;        // no pulse of this chunk can weigh the block
  // only the chunk's pulses inside the block's span (the others weigh it zero)
  const int plo = blo ? max(0, blo[b] - pbase) : 0, phi = blo ? min(P, bhi[b] - pbase) : P;
  const double cx = cen[3*b], cy = cen[3*b+1], cz = cen[3*b+2];
  const float dx = d[(b*256 + j)*3], dy = d[(b*256 + j)*3 + 1], dz = d[(b*256 + j)*3 + 2];
  const float dd = dx*dx + dy*dy + dz*dz;
  const float two_pi = 6.283185307f;
  float are = 0.f, aim = 0.f;
  for (int p0 = plo; p0 < phi; p0 += 256) {
    const int p = p0 + j;
    if (p < phi) {
      const double* a = tx + 3*p;
      const double* dv = dir + 3*p;
      double wx = cx - a[0], wy = cy - a[1], wz = cz - a[2];
      double rt = sqrt(wx*wx + wy*wy + wz*wz), dR = rt;
      s_wt[j][0] = (float)wx; s_wt[j][1] = (float)wy; s_wt[j][2] = (float)wz; s_rt[j] = (float)rt;
      s_dir[j][0] = (float)dv[0]; s_dir[j][1] = (float)dv[1]; s_dir[j][2] = (float)dv[2];
      s_dt[j] = (float)(dv[0]*wx + dv[1]*wy + dv[2]*wz);
      s_sb[j] = (float)sb[p];
      s_rsh[j] = rsh ? (float)rsh[p] : 0.f;
      if (rcv) {
        const double* q = rcv + 3*p;
        double vx = cx - q[0], vy = cy - q[1], vz = cz - q[2];
        double rr = sqrt(vx*vx + vy*vy + vz*vz);
        dR = 0.5 * (dR + rr);
        s_wr[j][0] = (float)vx; s_wr[j][1] = (float)vy; s_wr[j][2] = (float)vz; s_rr[j] = (float)rr;
        s_dr[j] = (float)(dv[0]*vx + dv[1]*vy + dv[2]*vz);
        if (rvel) {
          const double* v = rvel + 3*p;
          s_rv[j][0] = (float)v[0]; s_rv[j][1] = (float)v[1]; s_rv[j][2] = (float)v[2];
          s_dtau[j] = (float)((rt + rr) / 299792458.0 - rdel[p]);      // the block center's delay offset
        }
      }
      dR -= ref[p];
      double t = dR * inv_dr + (nfft / 2), tf = floor(t), ph = kcyc * dR;
      s_ti[j] = (int)tf; s_tf[j] = (float)(t - tf); s_ph[j] = (float)(ph - rint(ph));
    }
    __syncthreads();
    const int np = min(256, phi - p0);
    for (int k = 0; k < np; ++k) {
      float dw = dx*s_wt[k][0] + dy*s_wt[k][1] + dz*s_wt[k][2];
      float del1 = (2.f*dw + dd) / (sqrtf(fmaxf(s_rt[k]*s_rt[k] + 2.f*dw + dd, 0.f)) + s_rt[k]), del = del1;
      float dd_dir = dx*s_dir[k][0] + dy*s_dir[k][1] + dz*s_dir[k][2];
      float sn = (s_dt[k] + dd_dir) / (s_rt[k] + del1), R = s_rt[k] + del1;
      if (rcv) {
        float dv = dx*s_wr[k][0] + dy*s_wr[k][1] + dz*s_wr[k][2];
        float del2 = (2.f*dv + dd) / (sqrtf(fmaxf(s_rr[k]*s_rr[k] + 2.f*dv + dd, 0.f)) + s_rr[k]);
        float dr_dir = s_dr[k] + dd_dir;
        if (rvel) {
          // the receiver moved on by v dtau: |x - b - v dtau| - |x - b| to first order (v dtau is metres, the range
          // hundreds of kilometres), with the pixel's own delay offset
          float dtau = s_dtau[k] + (del1 + del2) * 3.3356409519815204e-9f;
          float vb = (s_rv[k][0]*(s_wr[k][0] + dx) + s_rv[k][1]*(s_wr[k][1] + dy) + s_rv[k][2]*(s_wr[k][2] + dz)) / (s_rr[k] + del2);
          del2 -= vb * dtau;
          dr_dir -= (s_dir[k][0]*s_rv[k][0] + s_dir[k][1]*s_rv[k][1] + s_dir[k][2]*s_rv[k][2]) * dtau;
        }
        del = 0.5f * (del1 + del2);
        sn = 0.5f * (sn + dr_dir / (s_rr[k] + del2));
        R = 0.5f * (R + s_rr[k] + del2);
      }
      float u = (sn - s_sb[k]) / (float)(w0 + w1 * (double)R);
      if (!(u >= -0.5f && u <= 0.5f)) continue;
      float wt;
      if (edge > 0) {
        float au = fabsf(u) - (0.5f - (float)edge);
        wt = au <= 0.f ? 1.f : 0.5f * (1.f + __cosf(3.14159265f * au / (float)edge));
      } else {
        wt = (float)wa + (1.f - (float)wa) * __cosf(two_pi * u);
      }
      if (ant > 0) {
        float q = 3.14159265f * (float)ant * (sn - s_sb[k]);
        float g = fabsf(q) < 1e-6f ? 1.f : __sinf(q) / q;
        wt /= g * g;
      }
      float t = s_tf[k] + (del - s_rsh[k] * sn) * (float)inv_dr, tf = floorf(t);      // envelope moved by the Doppler
      int i = (s_ti[k] + (int)tf) % nfft;
      if (i < 0) i += nfft;
      const int i1 = (i + 1 == nfft) ? 0 : i + 1;
      float w = t - tf;
      float2 r0 = rc[(long)(p0 + k) * nfft + i], r1 = rc[(long)(p0 + k) * nfft + i1];
      float vre = r0.x + w * (r1.x - r0.x), vim = r0.y + w * (r1.y - r0.y);
      float ph = s_ph[k] + (float)kcyc * del;
      float s, c;
      sincospif(2.f * (ph - rintf(ph)), &s, &c);
      are += wt * (vre * c - vim * s);
      aim += wt * (vre * s + vim * c);
    }
    __syncthreads();
  }
  float2 o = out[b*256 + j];
  out[b*256 + j] = make_float2(o.x + are, o.y + aim);
}
'''


def _run_cuda(S, tx, rcv, ref, cen, d, nfft, inv_dr, kcyc, chunk, beam=None, span=None):
    import cupy as cp
    if beam is None:
        k = cp.RawKernel(_CUDA_SRC, 'bp_blocks', options=('-use_fast_math',))
    else:
        k = cp.RawKernel(_CUDA_BEAM_SRC, 'bp_blocks_beam', options=('-use_fast_math',))
    nb = len(cen)
    out = cp.zeros(nb * BLOCK, cp.complex64)
    cen_d, d_d = cp.asarray(cen, cp.float64), cp.asarray(d.reshape(-1), cp.float32)
    if span is not None:
        blo, bhi = (cp.asarray(np.asarray(v, np.int32)) for v in span)
    for p0 in range(0, len(S), chunk):
        sl = slice(p0, min(len(S), p0 + chunk))
        if span is not None and not ((span[0] < sl.stop) & (span[1] > p0)).any():
            continue
        rc = range_compress(cp.asarray(S[sl], cp.complex64), nfft, xp=cp).astype(cp.complex64)
        t = cp.asarray(tx[sl], cp.float64)
        r = None if rcv is None else cp.asarray(rcv[sl], cp.float64)
        args = (rc, np.int32(len(t)), np.int32(nfft), t, r if r is not None else cp.uint64(0),
                cp.asarray(ref[sl], cp.float64), cen_d, d_d, np.float64(inv_dr), np.float64(kcyc))
        if beam is not None:
            mv = beam['rcv_vel'] is not None
            args += (cp.asarray(beam['d'][sl], cp.float64), cp.asarray(beam['s'][sl], cp.float64), np.float64(beam['w0']),
                     np.float64(beam['w1']), np.float64(beam['a']), np.float64(beam['antenna']),
                     cp.asarray(beam['rcv_vel'][sl], cp.float64) if mv else cp.uint64(0),
                     cp.asarray(beam['rcv_delay'][sl], cp.float64) if mv else cp.uint64(0),
                     cp.asarray(beam['range_shift'][sl], cp.float64) if beam['range_shift'] is not None else cp.uint64(0),
                     np.float64(beam['edge']), blo if span is not None else cp.uint64(0),
                     bhi if span is not None else cp.uint64(0), np.int32(p0))
        k((nb,), (BLOCK,), args + (out,))
    return cp.asnumpy(out)


# ---------------------------------------------------------------------------------------------------- JAX

def _run_jax(S, tx, rcv, ref, cen, d, nfft, inv_dr, kcyc, chunk, beam=None):
    import jax, jax.numpy as jnp
    nb = len(cen)
    bis = rcv is not None
    use_beam = beam is not None
    w0, w1, wa = (float(beam['w0']), float(beam['w1']), float(beam['a'])) if use_beam else (0.0, 0.0, 1.0)
    ant = float(beam['antenna']) if use_beam else 0.0
    edge = float(beam['edge']) if use_beam else 0.0
    moving = use_beam and bis and beam['rcv_vel'] is not None

    @jax.jit
    def step(acc, rc, ti, tf, ph, wt, rt, wr, rr, dd_, dirs, dt, dr, sb, rv, dtc, rsh):
        def one(acc, xs):
            rcp, ti, tf, ph, wt, rt, wr, rr, dv_, dt, dr, sb, rv, dtc, rsh = xs
            dw = (dd_ * wt[:, None, :]).sum(-1)
            q = (dd_ * dd_).sum(-1)
            de1 = (2 * dw + q) / (jnp.sqrt(jnp.maximum(rt[:, None] ** 2 + 2 * dw + q, 0)) + rt[:, None])
            de = de1
            if use_beam:
                ddir = (dd_ * dv_[None, None, :]).sum(-1)
                sn = (dt[:, None] + ddir) / (rt[:, None] + de1)
                R = rt[:, None] + de1
            if bis:
                dv = (dd_ * wr[:, None, :]).sum(-1)
                de2 = (2 * dv + q) / (jnp.sqrt(jnp.maximum(rr[:, None] ** 2 + 2 * dv + q, 0)) + rr[:, None])
                drd = dr[:, None] + ddir if use_beam else None
                if moving:                  # the receiver moved on by v dtau, to first order
                    dtau = dtc[:, None] + (de1 + de2) / C
                    vb = ((wr[:, None, :] + dd_) * rv[None, None, :]).sum(-1) / (rr[:, None] + de2)
                    de2 = de2 - vb * dtau
                    drd = drd - (dv_ * rv).sum() * dtau
                de = 0.5 * (de1 + de2)
                if use_beam:
                    sn = 0.5 * (sn + drd / (rr[:, None] + de2))
                    R = 0.5 * (R + rr[:, None] + de2)
            t = tf[:, None] + ((de - rsh * sn) if use_beam else de) * inv_dr
            fl = jnp.floor(t)
            i = ti[:, None] + fl.astype(jnp.int32)
            w = t - fl
            ic = jnp.mod(i, nfft)
            v = rcp[ic] * (1 - w) + rcp[jnp.mod(ic + 1, nfft)] * w
            p = ph[:, None] + kcyc * de
            p = p - jnp.round(p)
            v = v * jnp.exp(2j * jnp.pi * p)
            if use_beam:
                u = (sn - sb) / (w0 + w1 * R)
                if edge > 0:
                    au = jnp.abs(u) - (0.5 - edge)
                    g = jnp.where(jnp.abs(u) <= 0.5, jnp.where(au <= 0, 1.0, 0.5 * (1 + jnp.cos(jnp.pi * au / edge))), 0.0)
                else:
                    g = jnp.where(jnp.abs(u) <= 0.5, wa + (1 - wa) * jnp.cos(2 * jnp.pi * u), 0.0)
                if ant > 0:
                    g = g / jnp.sinc(ant * (sn - sb)) ** 2
                v = v * g
            return acc + v, None
        acc, _ = jax.lax.scan(one, acc, (rc, ti, tf, ph, wt, rt, wr, rr, dirs, dt, dr, sb, rv, dtc, rsh))
        return acc

    acc = jnp.zeros((nb, BLOCK), jnp.complex64)
    dd_ = jnp.asarray(d)
    for p0 in range(0, len(S), chunk):
        sl = slice(p0, min(len(S), p0 + chunk))
        n = sl.stop - sl.start
        rc = _rc_jax(jnp.asarray(S[sl], jnp.complex64), nfft).astype(jnp.complex64)
        ct = _centers(tx[sl], None if rcv is None else rcv[sl], ref[sl], cen, nfft, inv_dr, kcyc)
        z = np.zeros((n, nb), np.float32)
        if use_beam:
            dirs = np.asarray(beam['d'][sl], np.float64)
            # dir . (cen - a) per pulse and block in float64, then float32 (the offsets' part is added in float32)
            dt = np.einsum('pc,pbc->pb', dirs, cen[None, :, :] - tx[sl][:, None, :]).astype(np.float32)
            dr = z if rcv is None else np.einsum('pc,pbc->pb', dirs, cen[None, :, :] - rcv[sl][:, None, :]).astype(np.float32)
            sb = np.asarray(beam['s'][sl], np.float32)
        else:
            dirs, dt, dr, sb = np.zeros((n, 3), np.float32), z, z, np.zeros(n, np.float32)
        rv, dtc = np.zeros((n, 3), np.float32), z
        if moving:
            rv = np.asarray(beam['rcv_vel'][sl], np.float32)
            dtc = (np.linalg.norm(cen[None] - tx[sl][:, None], axis=2) + np.linalg.norm(cen[None] - rcv[sl][:, None], axis=2)) / C \
                - np.asarray(beam['rcv_delay'][sl])[:, None]
            dtc = dtc.astype(np.float32)
        rsh = (np.asarray(beam['range_shift'][sl], np.float32) if use_beam and beam['range_shift'] is not None
               else np.zeros(n, np.float32))
        acc = step(acc, rc, ct['ti'], ct['tf'], ct['ph'], ct['wt'], ct['rt'], ct.get('wr', np.zeros_like(ct['wt'])),
                   ct.get('rr', z), dd_, dirs.astype(np.float32), dt, dr, sb, rv, dtc, rsh)
    return np.asarray(acc).reshape(-1)


def _rc_jax(S, nfft):
    import jax.numpy as jnp
    P, K = S.shape
    h = K // 2
    pad = jnp.zeros((P, nfft), S.dtype).at[:, :K - h].set(S[:, h:]).at[:, nfft - h:].set(S[:, :h])
    return jnp.fft.fftshift(jnp.fft.ifft(pad, axis=1), axes=1) * nfft


# ---------------------------------------------------------------------------------------------------- entry point

def backproject(S, ant, fmin, df, points, *, rcv=None, ref=None, backend='auto', upsample=8, window=True, chunk=256,
                beam=None, receive=None, troposphere=None):
    """Complex image at points [..., 3] (shape [...], complex64; NaN at a point that is not finite). ant [P, 3] is the antenna phase center
    (monostatic) or the transmitter position when rcv [P, 3] is given. ref [P] is the range (one way, or the mean
    of the two legs) to which each pulse was motion compensated; by default the distance to the origin, the fixed
    scene reference point. A moving reference point (sliding spotlight, stripmap CPHD) passes its per-pulse range.
    backend: 'cpu' (float64 throughout), 'cuda', 'jax' (float32 with float64 block centers), or 'auto'.
    beam: a per-pixel azimuth window in place of window's window across pulses (a steered or moving beam, such as a
    TOPS burst's; fastsar.sentinel1.tops_beam builds one): dict(d [P, 3] unit direction of flight, s [P] the sine of
    the beam center's look angle from broadside, width (w0, w1) and window a): pulse p weighs the pixel at x by
    a + (1 - a) cos(2 pi u) for |u| <= 1/2 and 0 beyond, u = (sin_p(x) - s_p) / (w0 + w1 R), with
    sin_p(x) = d_p . (x - ant_p) / |x - ant_p| (the mean of the two legs' with rcv) and R the pixel's range
    (a = 1: a rectangle; a = 0.75: ESA's Hamming window). window then weighs only the frequency samples. Optional
    beam keys: antenna = L / lambda divides each weight by the two-way pattern sinc^2(antenna (sin_p(x) - s_p)) of a
    uniform aperture of length L (ESA's azimuth antenna pattern correction); rcv_vel [P, 3] and rcv_delay [P] (with
    rcv): the receiver's velocity and the two-way delay at which its position was taken, so that each pixel's
    receiver is moved to the time its own echo arrives (to first order in the move); range_shift [P] (or one
    value): the echo's envelope is read range_shift * sin_p(x) nearer than its geometric range, its carrier phase at
    that range (a chirp's range-Doppler coupling: |v| f_c / K_r for speed |v|, carrier f_c and chirp rate K_r);
    edge in (0, 1/2): in place of the window, 1 for |u| <= 1/2 - edge and a raised cosine to zero at |u| = 1/2 (a
    band formed wider than the one kept, whose edges an image-domain window then cuts).
    receive: with rcv, the receiver's motion as a raw reader's meta['receive'] gives it, dict(vel [P, 3], delay [P])
    (or the pair): the receiver positions rcv were taken delay after each pulse's transmit time (the echo time of
    the reader's reference point at mid swath), and each pixel's receiver is moved to the time its own echo arrives
    (to first order in the move). Without it a target at range r lies v (r - r_ref) / c along the track from its
    place (2.5 m per 100 km of range from the reference at 7.5 km/s).
    troposphere: a raw reader's meta['troposphere'] (the points in the reader's frame): the reader removed the
    standard atmosphere's delay at each pulse's reference point, and each point is formed with its own delay
    instead (io._troposphere_points: the point's latitude, height and line of sight; the image is evaluated that
    much farther along the line of sight). Without it a point away from the reference range or height keeps the
    difference: 0.11 m of slant range at NISAR's reflectors at Rosamond with the reference at mid swath, 0.38 m with
    it 100 km beyond them. On 'cuda' and 'jax' the offset is taken per block of 256 points, at the block's center
    with its first-order change across the block (io._troposphere_blocks), on the device (on 'jax' the centers' part
    on the host); on 'cpu' per point."""
    from .api import _backend, _check_flag, _check_history, _check_positions, _warn_if_low
    window = _check_flag('window', window)
    backend = 'jax' if backend == 'tpu' else _backend(backend)
    S = _check_history(np.asarray(S))
    P, K = S.shape
    _warn_if_low(fmin, df, K)
    tx = _check_positions(ant, 'antenna (transmitter) positions', P)
    rcv = None if rcv is None else _check_positions(rcv, 'receiver positions', P)
    points = np.asarray(points, np.float64)
    if points.ndim < 1 or points.shape[-1] != 3 or points.size == 0:
        raise ValueError(f'points must be [..., 3] with at least one point, got shape {points.shape}')
    known = np.isfinite(points).all(-1)                    # a point without a height, say: NaN, and nothing to the others
    if not known.any():
        return np.full(points.shape[:-1], np.nan + 1j * np.nan, np.complex64)
    if troposphere is not None and backend == 'cpu':
        # each point's own troposphere delay (the GPU and JAX paths take it per block of points, below)
        from .io import _troposphere_points
        if known.all():
            points = _troposphere_points(troposphere, tx, points, rcv)
        else:
            points = points.copy()
            points[known] = _troposphere_points(troposphere, tx, points[known], rcv)
    if ref is None:
        ref = np.linalg.norm(tx, axis=1) if rcv is None else 0.5 * (np.linalg.norm(tx, axis=1) + np.linalg.norm(rcv, axis=1))
    ref = np.asarray(ref, np.float64)
    if ref.shape != (P,):
        raise ValueError(f'ref must hold one range per pulse, shape ({P},), got {ref.shape}')
    shape = points.shape[:-1]
    if beam is not None:
        beam = _beam(beam, P)
    if receive is not None:
        beam = _receive_beam(receive, beam, tx, rcv, P)
    # one complex64 copy, windowed in row blocks (whole-array products went through complex128 and took over 128 GB
    # for a 320,360-pulse Capella spotlight)
    Sw = np.empty((P, K), np.complex64)
    wp, wk = _window(P, K) if window else (None, None)
    if window and beam is not None and not beam.get('open'):
        wp = np.ones(P)
    for p0 in range(0, P, 4096):
        sl = slice(p0, min(P, p0 + 4096))
        Sw[sl] = S[sl]
        if window:
            Sw[sl] *= (wp[sl, None] * wk[None, :]).astype(np.float32)
    S = Sw
    nfft = 1 << int(np.ceil(np.log2(upsample * K)))
    inv_dr = 2.0 * df * nfft / C
    kcyc = 2.0 * (fmin + (K // 2) * df) / C
    if backend == 'cpu':
        span = None
        if beam is not None and not beam.get('open') and os.environ.get('FASTSAR_BEAM_GATE', '1') != '0':
            # each point's pulses from those of its block (the blocks of the GPU path, a span per 256 points)
            index, mask, cen, d = _order(points)
            blo, bhi = _beam_span(beam, tx, rcv, cen, np.abs(d).max(1).max(1) * np.sqrt(3))
            plo, phi = np.zeros(int(np.prod(shape)), np.int32), np.zeros(int(np.prod(shape)), np.int32)
            plo[index[mask]] = np.repeat(blo, BLOCK)[mask]
            phi[index[mask]] = np.repeat(bhi, BLOCK)[mask]
            span = (plo, phi)
        out = _run_cpu(S, tx, rcv, ref, points.reshape(-1, 3), nfft, inv_dr, kcyc, chunk, beam, span).reshape(shape)
        if not known.all():
            out[~known] = np.nan + 1j * np.nan
        return out
    index, mask, cen, d = _order(points, _reach(kcyc, troposphere))
    if troposphere is not None:
        # each block's troposphere on the device: on the GPU all of it (float64 for the centers), with JAX the
        # points' term (the centers' in float64 on the host); the moved centers back on the host for the pulse spans
        from .io import _troposphere_blocks
        if backend == 'cuda':
            import cupy as cp
            cen, d = _troposphere_blocks(troposphere, tx, cp.asarray(cen), cp.asarray(d), rcv)
            cen = cp.asnumpy(cen)
        else:
            import jax.numpy as jnp
            cen, d = _troposphere_blocks(troposphere, tx, cen, jnp.asarray(d), rcv)
    if backend == 'cuda':
        span = (None if beam is None or beam.get('open') or os.environ.get('FASTSAR_BEAM_GATE', '1') == '0'
                else _beam_span(beam, tx, rcv, cen, (abs(d).max(1).max(1).get() if hasattr(d, 'get')      # on the GPU
                                                     else np.abs(d).max(1).max(1)) * np.sqrt(3)))
        flat = _run_cuda(S, tx, rcv, ref, cen, d, nfft, inv_dr, kcyc, chunk, beam, span)
    elif backend == 'jax':
        flat = _run_jax(S, tx, rcv, ref, cen, d, nfft, inv_dr, kcyc, chunk, beam)
    else:
        raise ValueError(f'unknown backend {backend!r}')
    out = np.empty(int(np.prod(shape)), np.complex64)
    out[index[mask]] = flat[mask]
    out = out.reshape(shape)
    if not known.all():
        out[~known] = np.nan + 1j * np.nan
    return out


def _beam_span(beam, tx, rcv, cen, radius, step=16, xp=np):
    """The pulses [lo, hi) that can weigh any point within radius [nb] of the block centers cen [nb, 3] under the beam
    (|u| <= 1/2): u at the centers on every step-th pulse, widened by how far u moves over a step and over the radius
    (a point's u changes by at most radius / (R dsin) from its block center's). xp: NumPy (batches of blocks side by
    side on the process's threads) or CuPy (on the device); -> NumPy arrays."""
    P = len(tx)
    k = np.unique(np.r_[np.arange(0, P, step), P - 1])
    nb = len(cen)
    kd = xp.asarray(k)
    txk, dk, sk = xp.asarray(tx[k]), xp.asarray(beam['d'][k]), xp.asarray(beam['s'][k])
    rck = None if rcv is None else xp.asarray(rcv[k])
    w0, w1 = beam['w0'], beam['w1']

    def one(b0):
        c = xp.asarray(cen[b0:b0 + 8192])
        w = c[None, :, :] - txk[:, None, :]
        r = xp.sqrt((w * w).sum(-1))
        sn = (w * dk[:, None, :]).sum(-1) / r
        if rck is not None:
            w2 = c[None, :, :] - rck[:, None, :]
            r2 = xp.sqrt((w2 * w2).sum(-1))
            sn = 0.5 * (sn + (w2 * dk[:, None, :]).sum(-1) / r2)
            r = 0.5 * (r + r2)
        width = w0 + w1 * r
        u = (sn - sk[:, None]) / width
        du = xp.abs(xp.diff(u, axis=0)).max(0) if len(k) > 1 else xp.zeros(len(c))
        slack = 0.5 + du + xp.asarray(radius[b0:b0 + 8192]) / (r.min(0) * width.min(0)) + 1e-3
        on = xp.abs(u) <= slack[None, :]
        anyon = on.any(0)
        first = xp.argmax(on, axis=0)
        last = len(k) - 1 - xp.argmax(on[::-1], axis=0)
        lo = xp.where(anyon, kd[xp.maximum(first - 1, 0)], 0)
        hi = xp.where(anyon, kd[xp.minimum(last + 1, len(k) - 1)] + 1, 0)
        return (lo, hi) if xp is np else (lo.get(), hi.get())
    starts = list(range(0, nb, 8192))
    if xp is np and len(starts) > 1:
        from concurrent.futures import ThreadPoolExecutor
        from .exact import _threads
        with ThreadPoolExecutor(max(1, min(len(starts), _threads()))) as pool:
            parts = list(pool.map(one, starts))
    else:
        parts = [one(b0) for b0 in starts]
    lo = np.concatenate([p_[0] for p_ in parts]) if parts else np.zeros(0, np.int64)
    hi = np.concatenate([p_[1] for p_ in parts]) if parts else np.zeros(0, np.int64)
    return lo.astype(np.int64), hi.astype(np.int64)


def _receive_beam(receive, beam, tx, rcv, P):
    """backproject's receive= on top of its beam (checked) or, without one, a beam whose window passes every pixel
    (|u| <= 1/4 for any look angle, weight 1, open: no pulse gating), so that only the receiver moves."""
    if rcv is None:
        raise ValueError('receive= moves the receiver of a bistatic collection: give rcv as well')
    try:
        vel, delay = (receive['vel'], receive['delay']) if isinstance(receive, dict) else receive
        vel = np.ascontiguousarray(vel, np.float64)
        delay = np.ascontiguousarray(delay, np.float64)
    except (KeyError, TypeError, ValueError):
        raise ValueError("receive must be dict(vel=[P, 3], delay=[P]) (a raw reader's meta['receive']) or the pair") from None
    if vel.shape != (P, 3) or delay.shape != (P,) or not (np.isfinite(vel).all() and np.isfinite(delay).all()):
        raise ValueError(f'receive: vel must be [{P}, 3] and delay [{P}], finite; got {vel.shape} and {delay.shape}')
    if beam is not None:
        if beam['rcv_vel'] is not None:
            raise ValueError("the beam already moves the receiver (rcv_vel): give receive= or the beam's, not both")
        return dict(beam, rcv_vel=vel, rcv_delay=delay)
    d = np.gradient(np.asarray(tx, np.float64), axis=0) if P > 1 else np.array([[1.0, 0.0, 0.0]])
    n = np.linalg.norm(d, axis=1, keepdims=True)
    d = np.where(n > 0, d / np.where(n > 0, n, 1.0), np.array([1.0, 0.0, 0.0]))
    return dict(d=d, s=np.zeros(P), w0=4.0, w1=0.0, a=1.0, antenna=0.0, rcv_vel=vel, rcv_delay=delay, range_shift=None,
                edge=0.0, open=True)


def _beam(beam, P):
    """backproject's beam argument checked -> dict(d [P, 3], s [P] float64, w0, w1, a)."""
    try:
        d = np.ascontiguousarray(beam['d'], np.float64)
        s = np.ascontiguousarray(beam['s'], np.float64)
        w = beam.get('width')
        w0, w1 = (float(w), 0.0) if np.ndim(w) == 0 else (float(w[0]), float(w[1]))
        a = float(beam.get('window', 1.0))
        ant = float(beam.get('antenna', 0.0) or 0.0)
        edge = float(beam.get('edge', 0.0) or 0.0)
        rv = beam.get('rcv_vel')
        rd = beam.get('rcv_delay')
        rv = None if rv is None else np.ascontiguousarray(rv, np.float64)
        rd = None if rd is None else np.ascontiguousarray(rd, np.float64)
        rs = beam.get('range_shift')
        rs = None if rs is None else np.ascontiguousarray(np.broadcast_to(np.asarray(rs, np.float64), (P,)))
    except (KeyError, TypeError, ValueError, AttributeError):
        raise ValueError("beam must be dict(d=[P, 3], s=[P], width=w0 or (w0, w1), window=a[, antenna, rcv_vel, rcv_delay])") from None
    if (rv is None) != (rd is None) or (rv is not None and (rv.shape != (P, 3) or rd.shape != (P,))):
        raise ValueError(f'beam: rcv_vel [{P}, 3] and rcv_delay [{P}] go together')
    if d.shape != (P, 3) or s.shape != (P,):
        raise ValueError(f'beam: d must be [{P}, 3] and s [{P}], got {d.shape} and {s.shape}')
    if not (np.isfinite(d).all() and np.isfinite(s).all() and np.isfinite([w0, w1, a]).all()):
        raise ValueError('beam has non-finite values')
    if w0 <= 0 or w1 < 0 or not 0 <= a <= 1:
        raise ValueError(f'beam: width (w0, w1) must have w0 > 0 and w1 >= 0 and the window 0 <= a <= 1, got ({w0}, {w1}), {a}')
    if ant < 0 or not np.isfinite(ant):
        raise ValueError(f'beam: antenna (length over wavelength) must be >= 0, got {ant}')
    if not 0 <= edge < 0.5:
        raise ValueError(f'beam: edge must lie in [0, 1/2), got {edge}')
    if rs is not None and not np.isfinite(rs).all():
        raise ValueError('beam: range_shift has non-finite values')
    return dict(d=d / np.linalg.norm(d, axis=1, keepdims=True), s=s, w0=w0, w1=w1, a=a, antenna=ant, rcv_vel=rv, rcv_delay=rd,
                range_shift=rs, edge=edge)


def plane_points(nx, ny, spx, spy, e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0), height=None):
    """Points [nx, ny, 3] of the grid form_image uses (x_i = (i - nx/2) spx along e1, y_j = (j - ny/2) spy along e2),
    optionally displaced along the plane normal by height [nx, ny] (a DEM sampled on the grid)."""
    e1, e2 = np.asarray(e1, np.float64), np.asarray(e2, np.float64)
    X, Y = np.meshgrid((np.arange(nx) - nx / 2.0) * spx, (np.arange(ny) - ny / 2.0) * spy, indexing='ij')
    p = X[..., None] * e1 + Y[..., None] * e2
    if height is not None:
        n = np.cross(e1, e2)
        n = n / np.linalg.norm(n) * np.sign(n[2] if abs(n[2]) > 1e-12 else 1.0)
        p = p + np.asarray(height, np.float64)[..., None] * n
    return p
