# Stripmap, long apertures and burst modes

`fastsar.stripmap` focuses a straight track by omega-k or the range-Doppler algorithm (RDA), and an orbit with an
effective velocity per block of slant range (`focus_orbit`, [below](#orbits)). `fastsar.patches` forms mosaics of
factorized backprojection patches for any track; `form_cphd` uses it for moving beams.
`fastsar.burst` handles ScanSAR and TOPS on a simulated straight track; ScanSAR from real raw data (ALOS PALSAR) is
`fastsar.form_scansar` ([real-data.md](real-data.md#alos-palsar-scansar)). Numbers are simulated test results unless
Capella is named.

## Stripmap

```python
import numpy as np
from fastsar import stripmap as sm, quality
p = sm.make_params(squint_deg=5.0)
raw = sm.simulate(p, [[0.0, p.r0], [20.0, p.r0 + 80.0]])    # targets at (x, zero-Doppler range)
img, r, x = sm.focus_stripmap(raw, p, algorithm='omegak', rwin='taylor')    # or 'rda', 'bp'
ij = np.unravel_index(np.abs(img).argmax(), img.shape)
m = quality.point_target(img, ij, d_az=x[1] - x[0], d_rg=r[1] - r[0])     # resolution, PSLR, ISLR, peak
```

The simulator is exact in float64. Omega-k uses the exact reference phase and Stolt mapping; RDA corrects the
exact migration by sinc interpolation, with optional secondary range compression (SRC). Both run in float32 by
default (`dtype='float64'` for float64). Float64 backprojection (`'bp'`) is the reference; all three share the
zero-Doppler grid and complex scale. `rwin` is applied with the matched filter, so on range-compressed data
(`compressed=True`) it does nothing and warns: compress with `sm.range_compress(raw, p, rwin=...)`. Omega-k and RDA run on every backend (`backend=`: `'auto'`, `'cpu'`, `'cuda'`,
`'jax'`, `'tpu'`): one azimuth transform, the range processing of each block of Doppler rows on the device, one inverse
azimuth transform. Their phases are split so that float32 devices keep float64 accuracy
([precision.md](precision.md#omega-k-and-the-range-doppler-algorithm)); times are in
[performance.md](performance.md#omega-k-and-rda).

Test results (`tests/test_stripmap.py`: 9.6 GHz, 100 MHz, PRF 650 Hz, 200 m/s, 5 km, five targets), error against
backprojection on 64 by 64 pixel patches:

- broadside: omega-k -64.9 to -65.5 dB; RDA -66.5 to -67.7 dB with SRC, -65.4 to -66.3 dB without
- 5 degree squint (Doppler centroid 1116 Hz, 1.7 times the PRF): omega-k -60.2 to -62.5 dB; RDA -61.1 to -67.4 dB
  with SRC, -27.4 to -27.7 dB without

At broadside all three measure 0.585 m in azimuth and 1.79 m in range (0.585 and 1.775 m expected), PSLR -39.6 dB
(azimuth) and -32.7 dB (range), peaks within 1.5 mm. Float32 and float64
omega-k differ by -125 dB. On four CPU threads omega-k takes 0.3 s and RDA 0.1 s.

## Orbits

<!-- snippet: orbit -->
```python
from fastsar import stripmap as sm
res = sm.focus_orbit(echoes, p, ant, compressed=True, awin='hann')   # ant [pulses, 3]: local Earth-fixed frame
img, eta, r = res['image'], res['eta'], res['r']                       # rows: zero-Doppler time; columns: slant range
pts = res['points'](rows[:, None], cols[None, :])                      # the pixels' points on the plane z = height
print(res['notes'])
```

Evenly spaced pulses. Omega-k and RDA transform along the pulses, so `focus_orbit` takes pulse i to leave at `eta0 +
i / prf`. A CPHD file's pulse interval can change within the collection, and then its pulses must be resampled first.
On a Capella stripmap of 2024-12-15 the interval grows by 5.3 ns partway through 13,000 pulses, which puts pulses up
to 0.11 m off an even spacing. Taken as they are, they give -42.7 to -42.9 dB against float64 backprojection.
Resampled as below, they give -68.5 to -68.7 dB (omega-k, at 0 and +-1.5 km; -61.4 to -61.8 dB with the default 8
taps). `focus_orbit` warns where the antenna positions depart from a smooth track by more than a hundredth of a
wavelength; its predicted error leaves that departure out.

`t` must be the measured transmit times, one for each row of `echoes`: `meta['tx_time']` of
`io.read_cphd(..., meta=True)`, read with the same `pulses=` as the echoes. `p.eta` is not it: it is `eta0 + i / prf`,
even by construction, and resampling by it changes nothing.

<!-- snippet: uneven-orbit -->
```python
from dataclasses import replace
from fastsar import resample
from scipy.interpolate import CubicSpline
t = meta['tx_time']                                    # measured, one per row of echoes (not p.eta)
even = np.linspace(t[0], t[-1], len(t))
pos = np.interp(even, t, np.arange(len(t)))            # where each even time lies among the pulses
echoes = resample.lines(echoes.T, np.broadcast_to(pos, (p.nr, len(t))), taps=16).T
ant = CubicSpline(t, ant)(even)
p = replace(p, prf=(len(t) - 1) / (t[-1] - t[0]), eta0=t[0])
```

The echoes must lie about zero Doppler for this, as a stripmap steered to zero Doppler does: take a squinted beam's
Doppler centroid out before the interpolation and put it back after it. Images by backprojection (`form_cphd`,
`patches`) use each pulse's own position and need none of it.

Omega-k and RDA model a straight track. An orbit's range history R(t) is close to the hyperbola
R^2 = r^2 + V^2 (t - t0)^2 of an effective straight track, but the effective speed V depends on the range: on a
circular orbit at 525 km over a non-rotating Earth d(V^2)/dr = -Omega^2 r, and on a real Capella stripmap Earth
rotation makes it 2.45 times larger. One velocity fitted at the scene center leaves a quadratic phase error that
grows linearly with the range offset dr and as the square of the aperture time T. Simulations of a Capella-like
stripmap on that orbit (sar-accel-study, `trs_analyses/omegak`) measured it at 20 log10(phi) + 10 log10(var) dB,
phi = pi / (2 lambda) |d(V^2)/dr| / r |dr| T^2, with var the variance of t^2 under the squared spectral weight, to
within 0.3 dB from 300 m to 5 km and from 0.55 to 4.4 s.

`focus_orbit` therefore fits a track (a polynomial of the antenna positions, of the lowest degree from 3 to 7 within
10 nanometers), fits the hyperbola, weighted
by the azimuth window, to the true range history of a zero-Doppler point on the plane z = height at each block's
center, and focuses each block of slant range with its own velocity, reference range and squint. The blocks' width
keeps the model's error at `target_db` at their edges (-70 dB by default; the plan leaves the antenna pattern out of
var, which makes it conservative by about 3.5 dB for a sinc^2 antenna under a Hann window). Each block reads its
columns plus a 16-column guard and its range migration, with raised-cosine tapers over 32 more columns at both ends:
an abrupt edge rings through the transforms' fractional delays into the block (-49 to -55 dB without the tapers).
The blocks' images are moved onto one grid of true zero-Doppler time and slant range by linear phases in their
spectra, which also remove the fitted hyperbola's small departures from the orbit (apex time, range, and the apex
time's drift across the block). The echoes are range compressed first when they are raw. One velocity per block
is the default for orbital data; `velocity='scene'` keeps one velocity, fitted at `p.r0`, for the whole swath. The
result's notes say which was used, with the plan and the predicted error.

Test results against float64 backprojection at the pixels' points (the simulation and reference of those studies,
`results/feat100_omegak` in sar-accel-study; 256 by 256 pixel blocks of a distributed scene, 512 by 512 on the
Capella stripmap, one complex gain per block; the 99th percentiles of the amplitude error over the brighter half of
the pixels and of the phase error over the brightest 1%):

- simulated orbit, 200 MHz, 1.1 s of aperture, 7.7 km swath: one velocity per block (97 blocks of 81 m) -74.5 to
  -75.2 dB (omega-k) and -74.0 to -74.6 dB (RDA) at every offset from -2.5 to +5 km, the level of the same
  algorithms on a straight track (-74.7 and -74.3 dB), amplitude p99 at most 0.0032 dB and phase p99 at most 0.019
  degrees; one velocity for the scene -70.7 dB at its fit point, -56.7, -50.5, -44.5, -37.9 and -31.9 dB at 300 m,
  600 m, 1.2, 2.5 and 5 km, and an amplitude p99 above 0.1 dB from 2.5 km on (0.20 to 0.41 dB)
- the 2021-12-29 Capella stripmap (13,000 pulses, 4 km of slant range, 119 blocks of 34 m): -65.1, -65.3 and
  -65.7 dB (omega-k) and -65.0, -65.2 and -65.6 dB (RDA) at 0, +1.5 and -1.5 km, amplitude p99 at most 0.019 dB
  and phase p99 at most 0.08 degrees; one velocity for the scene -55.7, -31.1 and -31.8 dB (amplitude p99 0.03,
  0.88 and 0.51 dB, phase p99 0.2, 4.5 and 2.0 degrees). One velocity per 300 m patch had reached -53.9 and -54.2
  dB at +-1.5 km, and factorized backprojection reaches -62.0 to -62.6 dB.
- `tests/test_stripmap_orbit.py` (50 MHz, point targets at -2.5 to +2.5 km): blocks -73.3 to -88.4 dB; the scene's
  one velocity within 0.2 dB of the model at 1.2 and 2.5 km.

Narrower blocks cost more: on the Capella stripmap each 58-column block reads about 3 times its width, and the
blocks took 2.2 to 3.3 times as long as one pass on the CPU. `target_db=-60` makes them 3.2 times wider. The
effective velocity is fitted at the middle pulse's time and held along the strip.

Squint. Orbital stripmap is usually steered to zero Doppler; with a squint each block also reads its range walk,
r (1 / cos(squint) - 1), 390 m at 2 degrees and 644 km. The zero-Doppler times then lie seconds beyond the pulses,
and the fitted hyperbola's apex departs from the orbit's zero-Doppler point: `focus_orbit` removes that departure
per block, its drift across the block under the block's velocity (centimeters in azimuth, a fraction of a millimeter
in range at 2 degrees) and evaluates the track there by a low-degree polynomial. On the simulated orbit at 2 degrees
(200 MHz, 0, 1.2 and 2.5 km, the pixels at their true zero-Doppler points): omega-k with blocks -67.0 to -67.5 dB,
one velocity -64.7, -38.0 and -26.1 dB. RDA's secondary range compression is of second order: at 200 MHz and 2 degrees
RDA reaches -31.5 dB on the orbit and -37.8 dB on a straight track, as 0.5.0's did (omega-k -81.0 dB on the same
echoes); use omega-k for squinted wide-band data.

## Long apertures and arbitrary tracks

<!-- snippet: straight-track -->
```python
from fastsar import patches
img, r, x = patches.form_stripmap(raw, p, rwin='taylor')       # straight track, the grid of focus_stripmap
fx = patches.echoes_to_fx(raw, p, rwin='taylor')               # echoes -> frequency-domain phase history
img = patches.form_mosaic(fx, ant, origin, nx, ny, spx, spy, e1, e2,
                          beam=patches.stripmap_beam(p, ant))  # antenna positions ant [P, 3], any track
```

An `ImageFormer` forms each patch from the pulses whose beam covers it (|u| <= `umax`). Each pulse's range profile,
computed once, is re-referenced to the patch center, gated to the patch plus a margin, and transformed back to
frequency. A raised-cosine taper keeps the kernel's tail below -60 dB at the default margin (36 m for a 12.5 MHz
guard). The azimuth window enters the final stage per subaperture and tile, with its first-order variation across the
tile (the JAX program instead evaluates its final stage three times). C++ and CUDA take tiles of 16 or 32 only, so a
patch that misses the target at T=16 is formed on a finer grid (2 or 4 times, range first) and decimated; JAX also
accepts T=8. `exact=True` uses exact backprojection, with the window split into separable SVD terms.

A window cut at the edge of the band (`amask`: a rectangle, a Taylor window's pedestal) has a step there, and the
final stage places the step by subaperture, so a pixel's band ends where the pulses are cut into final
subapertures. The JAX and TPU programs pad a patch's pulses and range gate to shared sizes, which would cut them
elsewhere. Under `amask` they therefore take the tile size, sub-grid, levels and pulse decimations of the patch as
C++ and CUDA form it, put a whole number of final subapertures of zero pulses in front, and apply the weight in the
C++ final stage's form in one final stage (`ImageFormer(padded=)`): every backend cuts each band at the same pulses.

Test results (`tests/test_patches.py`, 12 patches of 128 by 128 pixels, about 1 s on four CPU threads), error
against float64 backprojection near the targets:

- broadside: -48.0 to -60.4 dB (CPU), -54.7 to -63.4 dB (JAX, T=8 where needed); 5 degree squint: -47.9 to -62.6 dB
- Taylor azimuth window: -49.4 to -61.2 dB (CPU), -55.9 to -62.5 dB (JAX)
- exact backprojection per patch: -65.3 to -66.7 dB, or -54.7 to -67.6 dB with the Taylor window
- a 3 km altitude track with 1.68 m cross-track and 1.57 m vertical motion: omega-k on the nominal track fails
  (about 0 dB); the mosaic matches exact backprojection to -49.9 to -65.0 dB

On a 4-patch 2021 Capella stripmap sub-mosaic, the final-stage window (instead of SVD terms) improved the seam
error from -59.9 to -65.7 dB. It also cut the time per patch on the c4d-highmem-16 from 4.3 s to about 1.8 s. Shared
range profiles made patch histories 7 times faster ([switches](performance.md#environment-variables)).

`echoes_to_fx` assumes one fast-time grid. `stripmap_beam` models an antenna
held along a fixed direction; `beam` can be any function of pulse and point. A window that does not end at zero
(Taylor, or none: a rectangle) is cut at the edge of the band with `amask=True`; `form_cphd(azimuth_window=)` does
so for a CPHD collection, and [product-options.md](product-options.md#moving-beam-collections) has the measured
impulse responses and what `process_cphd` builds on them.

## Burst modes (ScanSAR and TOPS)

```python
from fastsar import burst as bm
bs = bm.make_bursts('tops', nburst=2)                   # or 'scansar', subswaths=[(5e3, 200.0), (5.25e3, 200.0)]
raw = bm.simulate(bs[0], [[0.0, bs[0].r0]])
img, r, x = bm.focus_burst(raw, bs[0], algorithm='omegak', rwin='taylor')    # or 'rda'
```

A ScanSAR burst (`kpsi = 0`) is padded in azimuth and focused as stripmap. A TOPS burst spans several PRFs of
Doppler: it is deramped with the exact integral of its Doppler centroid, zero-padded to L times the PRF, reramped,
focused and decimated. Burst images share backprojection's zero-Doppler grid and complex scale; `mosaic` takes each
row from the burst that illuminates it most.

Test results (`tests/test_burst.py`):

- TOPS, 512 pulses steered over +/-2.70 degrees (2.68 PRFs): omega-k -60.1 to -63.1 dB, RDA with SRC -61.8 to
  -64.4 dB; azimuth resolution 2.316 to 2.356 m (2.318 to 2.357 m expected) for a 2940 by
  448 image
- ScanSAR, subswaths at 5.0 and 5.25 km, bursts of 128 pulses: omega-k -59.0 to -68.1 dB, RDA -59.4 to -72.4 dB;
  azimuth resolution 1.766 to 2.185 m, within 0.1% of each target's weighted Doppler support

ScanSAR targets are compared one at a time, since backprojection cuts the band on pulses and the other algorithms
on Doppler bins. TOPS processes L times the burst's pulses (SPECAN and extended chirp scaling are not implemented)
and keeps its Doppler centroid variation.
