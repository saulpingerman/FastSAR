// The range processing of omega-k and the range-Doppler algorithm (stripmap.py, _wk.py) on the CPU, one row of
// the range-Doppler domain at a time (rows are independent there). The element math between SHARED-BEGIN and
// SHARED-END is also the CUDA backend's: _wk.py compiles that text with its own drivers through CuPy.
//
// Precision. Every phase that is a function of one axis alone (Doppler, range frequency or range) comes from the
// host in float64, reduced modulo one cycle, as a complex factor; the kernels compute in double only what depends on
// both axes, written without cancellation so that it stays small (a few hundred rad at most on orbital collections):
//   omega-k bulk phase   4 pi r_ref / c * R,   R = sqrt((fc + f)^2 - a^2) - fc D - f
//                                               = f a^2 (1 / (fc + f + S) + 1 / (fc (1 + D))) / (S + fc D)
//   Stolt offset         fin = f' - Q,         Q = f' a^2 (1 / (fc D + f' + S') + 1 / (fc (1 + D))) / (S' + fc),
//                                               S' = sqrt((fc D + f')^2 + a^2)
//   azimuth compression  4 pi fc D r / c = 4 pi fc r / c - kap r,  kap = 4 pi fc (1 - D) / c
// with a = c f_eta / (2 v) and D = sqrt(1 - (a / fc)^2). Interpolation positions are an integer index plus an
// offset of a few samples at most.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include "par.hpp"

// SHARED-BEGIN
#ifdef __CUDACC__
#define WK_HD __device__ __forceinline__
#else
#define WK_HD static inline
#endif

#define WK_PI 3.14159265358979323846
#define WK_C 299792458.0

// A window tabulated at M + 1 points over t in [-1, 1], read linearly; zero for |t| > 1 (stripmap.window).
WK_HD double wk_window(const double* tab, int M, double t)
{
  if (!(t >= -1.0 && t <= 1.0)) return 0.0;
  double x = (t + 1.0) * 0.5 * M;
  int i = (int)x;
  if (i >= M) i = M - 1;
  if (i < 0) i = 0;
  const double w = x - i;
  return tab[i] * (1.0 - w) + tab[i + 1] * w;
}

// sqrt((fc + f)^2 - a^2) - fc D - f, without cancellation.
WK_HD double wk_bulk_resid(double f, double a, double D, double fc)
{
  const double S = sqrt((fc + f - a) * (fc + f + a));
  return f * a * a * (1.0 / (fc + f + S) + 1.0 / (fc * (1.0 + D))) / (S + fc * D);
}

// f' - fin of the Stolt map fc D + f' = sqrt((fc + fin)^2 - a^2), without cancellation.
WK_HD double wk_stolt_q(double fp, double a, double D, double fc)
{
  const double u = fc * D + fp;
  const double S = sqrt(u * u + a * a);
  return fp * a * a * (1.0 / (u + S) + 1.0 / (fc * (1.0 + D))) / (S + fc);
}

// prf sqrt(c / (2 (fc + f) v^2 (1 - s^2)^1.5)): the stationary-phase amplitude that gives the frequency-domain
// image backprojection's scale (times sqrt(r)); its phase exp(j pi / 4) is in the host's one-axis factors.
WK_HD double wk_spamp(double prf, double v, double fcf, double s)
{
  const double q = 1.0 - s * s;
  return prf * sqrt(WK_C / (2.0 * fcf * v * v * q * sqrt(q)));
}

// The Kaiser-windowed sinc (stripmap's interpolation of 0.5, beta 2.2 h): sum over t = -h + 1 .. h of x[(i0 + t) mod n] w_t(frac), x complex
// (re, im interleaved) of type T, w_t = sinc(frac - t) I0(beta sqrt(1 - ((frac - t)/h)^2)) / I0(beta). The sinc from
// sp = sin(pi frac) (sin(pi (frac - t)) = (-1)^t sp), the Kaiser factor from a table of kM + 1 points over
// [-h, h], read linearly: the taps share frac, so their table positions lie a whole number of steps (kM / (2 h) per
// sample) apart with one weight.
template <typename T>
WK_HD void wk_interp(const T* x, long n, long i0, double frac, int h, const double* ktab, int kM, double& yr, double& yi)
{
  const double sp = sin(WK_PI * frac);
  const int step = kM / (2 * h);
  double xk = (frac + 2 * h - 1) * step;                       // the table position of the first tap, t = -h + 1
  int ik = (int)xk;
  if (ik > kM - 1) ik = kM - 1;
  const double wk = xk - ik;
  yr = 0.0; yi = 0.0;
  long j = i0 - h + 1;
  const bool inside = j >= 0 && j + 2 * h <= n;
  if (!inside) {
    j %= n;
    if (j < 0) j += n;
  }
  for (int t = -h + 1; t <= h; ++t, ik -= step) {
    const double d = frac - t;
    const double sn = (t & 1) ? -sp : sp;
    const double s = (d == 0.0) ? 1.0 : sn / (WK_PI * d);
    const double w = s * (ktab[ik] * (1.0 - wk) + ktab[ik + 1] * wk);
    yr += w * (double)x[2 * j];
    yi += w * (double)x[2 * j + 1];
    if (++j == n && !inside) j = 0;
  }
}

// X[k] *= ea * eb[k] * exp(j kR R(f_k)): omega-k's matched filter and bulk compression on one Doppler row.
template <typename T>
WK_HD void wk_omk_h(T* X, long k, double f, double a, double D, double fc, double kR, double ear, double eai,
                    const T* eb)
{
  double s, c;
  const double ph = kR * wk_bulk_resid(f, a, D, fc);
  s = sin(ph); c = cos(ph);
  const double br = (double)eb[2 * k], bi = (double)eb[2 * k + 1];
  const double hr0 = ear * br - eai * bi, hi0 = ear * bi + eai * br;
  const double hr = hr0 * c - hi0 * s, hi = hr0 * s + hi0 * c;
  const double xr = (double)X[2 * k], xi = (double)X[2 * k + 1];
  X[2 * k] = (T)(xr * hr - xi * hi);
  X[2 * k + 1] = (T)(xr * hi + xi * hr);
}

// Output bin k of the Stolt map on one Doppler row: the interpolated spectrum times the windows, the Jacobian, the
// stationary-phase amplitude and wb[k] (the range-only phase factors).
template <typename T>
WK_HD void wk_omk_stolt(const T* X, T* Y, long n, long k, double fs, double fc, double a, double D, double prf,
                        double v, double sin_s, double ka, double kr, const double* atab, const double* rtab, int M,
                        const double* ktab, int kM, int h, const T* wb)
{
  const long kp = (k <= (n - 1) / 2) ? k : k - n;
  const double fp = kp * fs / n;
  const double Q = wk_stolt_q(fp, a, D, fc);
  const double fin = fp - Q;
  const double s = a / (fc + fin);
  const double wgt = wk_window(atab, M, ka * (s - sin_s)) * wk_window(rtab, M, kr * fin);
  if (wgt == 0.0) { Y[2 * k] = 0; Y[2 * k + 1] = 0; return; }
  const double del = -Q * n / fs;
  const double fl = floor(del);
  double yr, yi;
  wk_interp(X, n, kp + (long)fl, del - fl, h, ktab, kM, yr, yi);
  const double amp = wgt * (fc * D + fp) / (fc + fin) * wk_spamp(prf, v, fc + fin, s);
  const double wr = amp * (double)wb[2 * k], wi = amp * (double)wb[2 * k + 1];
  Y[2 * k] = (T)(yr * wr - yi * wi);
  Y[2 * k + 1] = (T)(yr * wi + yi * wr);
}

// RDA's filter on one Doppler row: azimuth window and stationary-phase amplitude at s = a / (fc + f), secondary
// range compression exp(-j ks f^2), and ea * eb[k] (the one-axis factors).
template <typename T>
WK_HD void wk_rda_h(T* X, long k, double f, double fc, double a, double prf, double v, double sin_s, double ka,
                    const double* atab, int M, double ks, double ear, double eai, const T* eb)
{
  const double s = a / (fc + f);
  const double w = wk_window(atab, M, ka * (s - sin_s));
  if (w == 0.0) { X[2 * k] = 0; X[2 * k + 1] = 0; return; }
  const double amp = w * wk_spamp(prf, v, fc + f, s);
  const double ph = -ks * f * f;
  const double c = cos(ph), sn = sin(ph);
  const double br = (double)eb[2 * k], bi = (double)eb[2 * k + 1];
  const double hr0 = ear * br - eai * bi, hi0 = ear * bi + eai * br;
  const double hr = amp * (hr0 * c - hi0 * sn), hi = amp * (hr0 * sn + hi0 * c);
  const double xr = (double)X[2 * k], xi = (double)X[2 * k + 1];
  X[2 * k] = (T)(xr * hr - xi * hi);
  X[2 * k + 1] = (T)(xr * hi + xi * hr);
}

// out = y * pr[c] * ez * exp(j (az c' - kap dr[c])): the azimuth compression of one column and the azimuth shift of
// the row (ez, and az c' for a shift that varies across the block's columns, c' = dr[c] - its value at the block's
// reference column).
WK_HD void wk_post(double yr, double yi, double prr, double pri, double ezr, double ezi, double ph,
                   double& orr, double& oi)
{
  const double c = cos(ph), s = sin(ph);
  const double ar = prr * ezr - pri * ezi, ai = prr * ezi + pri * ezr;
  const double br = ar * c - ai * s, bi = ar * s + ai * c;
  orr = yr * br - yi * bi;
  oi = yr * bi + yi * br;
}
// SHARED-END

// ------------------------------------------------------------------------------------------------ CPU drivers
// Rows i of the block are Doppler rows row0 + i of the whole image (the one-axis factors of rows are indexed by the
// latter). Complex arrays are interleaved (re, im) of float (c64) or double (c128).

template <typename T>
static void omk_h(T* X, long rows, long n, long row0, const double* fr, const double* av, const double* Dv,
                  double fc, double kR, const T* ea, const T* eb, const unsigned char* live)
{
  par::for_dynamic(rows, 1, [&](long i) {
    const long g = row0 + i;
    if (!live[g]) return;                                         // a row outside the processed band: Stolt zeros it
    const double a = av[g], D = Dv[g], ear = (double)ea[2 * g], eai = (double)ea[2 * g + 1];
    T* x = X + 2 * i * n;
    for (long k = 0; k < n; ++k) wk_omk_h(x, k, fr[k], a, D, fc, kR, ear, eai, eb);
  });
}

template <typename T>
static void omk_stolt(const T* X, T* Y, long rows, long n, long row0, double fs, double fc, const double* av,
                      const double* Dv, double prf, double v, double sin_s, double ka, double kr, const double* atab,
                      const double* rtab, int M, const double* ktab, int kM, int h, const T* wb)
{
  par::for_dynamic(rows, 1, [&](long i) {
    const long g = row0 + i;
    const T* x = X + 2 * i * n;
    T* y = Y + 2 * i * n;
    for (long k = 0; k < n; ++k)
      wk_omk_stolt(x, y, n, k, fs, fc, av[g], Dv[g], prf, v, sin_s, ka, kr, atab, rtab, M, ktab, kM, h, wb);
  });
}

// out[row0 + i, c0 + c] (row length ldo) = y[i, j0 + c] * post, c < nc; y rows of length n.
template <typename T>
static void omk_post(const T* Yt, long rows, long n, long row0, long j0, T* out, long ldo, long c0, long nc,
                     const double* kap, const double* dr, const T* pr, const T* ez, const double* az,
                     const unsigned char* live)
{
  par::for_dynamic(rows, 4, [&](long i) {
    const long g = row0 + i;
    const T* y = Yt + 2 * (i * n + j0);
    T* o = out + 2 * (g * ldo + c0);
    if (!live[g]) {
      for (long c = 0; c < 2 * nc; ++c) o[c] = 0;
      return;
    }
    const double k = kap[g], ezr = (double)ez[2 * g], ezi = (double)ez[2 * g + 1], z = az[g];
    for (long c = 0; c < nc; ++c) {
      double orr, oi;
      wk_post((double)y[2 * c], (double)y[2 * c + 1], (double)pr[2 * c], (double)pr[2 * c + 1], ezr, ezi,
              z * dr[nc + c] - k * dr[c], orr, oi);
      o[2 * c] = (T)orr;
      o[2 * c + 1] = (T)oi;
    }
  });
}

template <typename T>
static void rda_h(T* X, long rows, long n, long row0, const double* fr, double fc, const double* av, double prf,
                  double v, double sin_s, double ka, const double* atab, int M, const double* ks, const T* ea,
                  const T* eb)
{
  par::for_dynamic(rows, 1, [&](long i) {
    const long g = row0 + i;
    const double a = av[g], kk = ks[g], ear = (double)ea[2 * g], eai = (double)ea[2 * g + 1];
    T* x = X + 2 * i * n;
    for (long k = 0; k < n; ++k) wk_rda_h(x, k, fr[k], fc, a, prf, v, sin_s, ka, atab, M, kk, ear, eai, eb);
  });
}

// RCMC and azimuth compression: out[row0 + i, c0 + c] = interp(y[i], pi[c] + ip[g] + fp[g] + mu[g] q[c]) * post,
// y rows of length n2 (twice oversampled), pi/ip integer parts, fp + mu q the small rest.
template <typename T>
static void rda_rcmc(const T* Yt, long rows, long n2, long row0, T* out, long ldo, long c0, long nc,
                     const long* pin, const long* ip, const double* fpv, const double* mu, const double* q,
                     const double* ktab, int kM, int h, const double* kap, const double* dr, const T* pr, const T* ez,
                     const double* az, const unsigned char* live)
{
  par::for_dynamic(rows, 2, [&](long i) {
    const long g = row0 + i;
    const T* y = Yt + 2 * i * n2;
    T* o = out + 2 * (g * ldo + c0);
    if (!live[g]) {                                               // a row outside the processed band: zero
      for (long c = 0; c < 2 * nc; ++c) o[c] = 0;
      return;
    }
    const double k = kap[g], ezr = (double)ez[2 * g], ezi = (double)ez[2 * g + 1], m = mu[g], f0 = fpv[g], z = az[g];
    const long ig = ip[g];
    for (long c = 0; c < nc; ++c) {
      const double del = f0 + m * q[c];
      const double fl = floor(del);
      double yr, yi;
      wk_interp(y, n2, pin[c] + ig + (long)fl, del - fl, h, ktab, kM, yr, yi);
      double orr, oi;
      wk_post(yr, yi, (double)pr[2 * c], (double)pr[2 * c + 1], ezr, ezi, z * dr[nc + c] - k * dr[c], orr, oi);
      o[2 * c] = (T)orr;
      o[2 * c + 1] = (T)oi;
    }
  });
}

// Zero padding of a range spectrum to twice its length (the high frequencies at the end), times 2: RDA's
// upsampling before the inverse transform. Rows of X [rows, n] -> Z [rows, 2 n].
template <typename T>
static void rda_pad(const T* X, T* Z, long rows, long n)
{
  par::for_dynamic(rows, 4, [&](long i) {
    const T* x = X + 2 * i * n;
    T* z = Z + 4 * i * n;
    const long h = n / 2;
    for (long k = 0; k < 2 * h; ++k) z[k] = (T)(2 * x[k]);
    for (long k = 2 * h; k < 2 * (n + h); ++k) z[k] = 0;
    for (long k = 2 * h; k < 2 * n; ++k) z[k + 2 * n] = (T)(2 * x[k]);
  });
}

#define WK_EXPORT(T, S)                                                                                              \
extern "C" void omk_h_##S(T* X, long rows, long n, long row0, const double* fr, const double* av, const double* Dv, \
                          double fc, double kR, const T* ea, const T* eb, const unsigned char* live)               \
{ omk_h(X, rows, n, row0, fr, av, Dv, fc, kR, ea, eb, live); }                                                           \
extern "C" void omk_stolt_##S(const T* X, T* Y, long rows, long n, long row0, double fs, double fc, const double* av,\
                              const double* Dv, double prf, double v, double sin_s, double ka, double kr,           \
                              const double* atab, const double* rtab, int M, const double* ktab, int kM, int h,    \
                              const T* wb)                                                                         \
{ omk_stolt(X, Y, rows, n, row0, fs, fc, av, Dv, prf, v, sin_s, ka, kr, atab, rtab, M, ktab, kM, h, wb); }       \
extern "C" void omk_post_##S(const T* Y, long rows, long n, long row0, long j0, T* out, long ldo, long c0, long nc,\
                             const double* kap, const double* dr, const T* pr, const T* ez, const double* az,      \
                             const unsigned char* live)                                                            \
{ omk_post(Y, rows, n, row0, j0, out, ldo, c0, nc, kap, dr, pr, ez, az, live); }                                        \
extern "C" void rda_h_##S(T* X, long rows, long n, long row0, const double* fr, double fc, const double* av,       \
                          double prf, double v, double sin_s, double ka, const double* atab, int M,                \
                          const double* ks, const T* ea, const T* eb)                                              \
{ rda_h(X, rows, n, row0, fr, fc, av, prf, v, sin_s, ka, atab, M, ks, ea, eb); }                                   \
extern "C" void rda_pad_##S(const T* X, T* Z, long rows, long n) { rda_pad(X, Z, rows, n); }                       \
extern "C" void rda_rcmc_##S(const T* Y, long rows, long n2, long row0, T* out, long ldo, long c0, long nc,        \
                             const long* pin, const long* ip, const double* fpv, const double* mu, const double* q, \
                             const double* ktab, int kM, int h, const double* kap, const double* dr, const T* pr,  \
                             const T* ez, const double* az, const unsigned char* live)                             \
{ rda_rcmc(Y, rows, n2, row0, out, ldo, c0, nc, pin, ip, fpv, mu, q, ktab, kM, h, kap, dr, pr, ez, az, live); }

WK_EXPORT(float, c64)
WK_EXPORT(double, c128)
