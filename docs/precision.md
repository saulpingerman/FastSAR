# Precision and image quality

## Precision options

`precision=` takes `'float32'` (default; on a TPU, three bfloat16 passes per product, and in the CUDA final stage on
compute capability 8.0 and later as well, `FASTSAR_FINAL=fp32` keeping it on the CUDA cores), `'float16'` (CUDA: float16
throughout, that is float16 history, intermediates and tensor-core operands with float32 accumulation, `T=32`; on
`jax`, float16 products), or
`'single-pass'` and `'three-pass'` (the TPU's bfloat16 products). Single-pass is what the TPU's matrix unit does
without FastSAR's correction passes; FastSAR's TPU default is three-pass. Geometry is evaluated in float64
on the host; only offsets within tiles use reduced precision. The JAX program and the TPU kernels compute the
rotation phases from the third level on and the final stage's geometry on the device in float32; since 0.4.0 the
large linear part of those phases comes from the host in float64, modulo one cycle, and the device computes only
the remainder (before, float32 left each 32 by 32 tile a phase error of up to about 1e-3 rad on collections whose
third-level tiles lie tens of meters apart, -59.9 dB against the `cpu` backend on a 2023 Umbra spotlight).

## Measured on the Umbra Panama collection

Errors are relative to a float64 exact backprojection (16 times oversampled), after one fitted gain, as the energy
of the difference over the whole image.

| Configuration | Error (dB) |
|---|---|
| Exact backprojection, cubic, 8x (CPU and L4) | -67.4 (the reference's own error) |
| Exact backprojection, linear, 8x (CPU and L4) | -56.9 |
| CPU, float32 | -60.0 |
| Nvidia L4, float32 | -59.9 |
| Nvidia L4, float16 | -58.9 |
| TPU v5e, three-pass | -59.9 |
| TPU v6e, three-pass | -59.9 |
| TPU v5e and v6e, single-pass | -46.3 |
| Polar format with the displacement correction (all devices) | -33.7 |

- Float32-class images (float32 on CPU and L4, three-pass on TPU) leave the amplitude visually unchanged; their 5
  by 5 coherence with the reference exceeds 0.999 even at its 0.1 percentile. Before 0.4.0's change to the device
  phases (above) the three-pass rows were -57.9 dB (v5e) and -57.8 dB (v6e) and single-pass -46.2 dB; the 0.4.0
  records give the values in the table.
- The single-pass TPU setting adds 13.6 dB. The amplitude is unchanged, but the phase deviates by up to 106 degrees beside
  bright returns (99th percentile 1.1 degrees). Use three-pass for interferometry.
- Polar format keeps its 5 by 5 coherence with the reference at 0.995 or more at the 0.1 percentile, with coherence
  loss beside bright returns; its residual grows from -45 dB at the scene center to -31 dB in the outer quarter ([algorithms.md](algorithms.md#polar-format)).
- The reference limits the measured error of exact backprojection with its default cubic interpolation at 8 times:
  against a float64 backprojection oversampled 64 times on the lock, port and ship regions, the reference is -67.3
  to -68.8 dB, the cubic image -77.5 to -81.7 dB and the float32 factorized images -57.1 to -62.6 dB, a margin of 19 to 21 dB for
  exact backprojection. With linear interpolation at 8 times, range interpolation
  sets the error (-53.7 to -56.4 dB against the truth).

On Melbourne and Iowa the factorized configurations are within 1.2 dB of the Panama values.

## Factorized backprojection and polar format on the release checks' collections

The release checks form each spotlight they draw on a square grid at 0.6 times its slant-range resolution, and
compare factorized backprojection (the grid the `cuda` former takes, from 1,024 pixels on) and polar format (on the
slant plane with its axes along the mid-aperture line of sight, the aperture of square resolution, 2,048 or 1,024
pixels, no window) with exact backprojection of the same history.

- Factorized backprojection: -59 to -64 dB on every other collection of the held-out rounds since 0.2.0, in
  float32 and float16. The 2026 Capella spotlight that gave -42.6 dB through 0.4.1 (-45.7 dB on the 1,024 grid at 0.4.1) leaves
  out 7,776 slots of its pulse train; read with an empty pulse in each slot (0.5.0, [real-data.md](real-data.md))
  it gives -64.1 dB in float32 and -62.4 dB in float16, and polar format -39.1 dB (-10.6 dB at 0.4.1).
- Polar format: -32.2 to -34.7 dB on the 15 Capella spotlights of rounds 20 to 23. Two 2023 Umbra spotlights over
  Myra, North Dakota (UMBRA-04 and UMBRA-05) gave -24.9 and -24.4 dB there, a known issue of 0.3.0. They give
  -34.4 and -34.3 dB since 0.3.1, whose default polar format runs the quick look's stages, and two more Umbra
  spotlights give -34.8 and -35.8 dB. The cause was 0.3.0's polar-format program, which `FASTSAR_PFA_PROGRAM=jax`
  still selects (it gives -24.86 dB on the UMBRA-04 collection, as in 0.3.0): its pulse resampling starts 8 pulses
  inside each end of the aperture, so it leaves out about 16 of the 5,764 pulses that exact backprojection sums
  (against exact backprojection of the aperture less 8 pulses at each end it lies at -33.2 dB). Collections with
  few pulses in the aperture showed it most. It is not the planar-wavefront defocus that `quicklook`'s
  `corner_error` estimates: that model, taken over the whole grid of each check, gives -58 to -79 dB on these
  grids.

A float16 image that overflows the half range (non-finite pixels: the sums of many pulses and samples on a bright
scene, as a 2024 Capella spotlight did on a grid of 8,192 in the release checks of 0.2.0) is formed again at float32 on the same backend, with a note
(`former.fallback`); through 0.4.1 the `cuda` former raised an error and the `jax` and `tpu` formers returned the
non-finite image.

## The backends against each other

The `cpu`, `cuda`, `jax` and `tpu` backends compute in float32 with kernels of their own, so their images agree to
rounding, not bit for bit. Measured before the 0.4.0 release on collections that played no part in the
development (energy of the difference over the first image's, or its largest value over the peak):

- `cpu` against `cuda`, the images of `form_cphd` on an L4: -80.2 to -84.5 dB in energy on Capella spotlights
  and -74.5 to -80.4 dB on 2023 Umbra spotlights. On the worst of them 0.3.1's pair agrees no better (-73.5 dB for
  both versions on a workstation GPU): neither former changed.
- `cpu` against `cuda`, SIDDs: the 8-bit values differ by one count on about 0.5% of the pixels. On scenes of very
  high dynamic range (an airport, ships at sea) a few pixels differ by two or three counts. The display remap is
  linear up to the 99th percentile, which on such scenes lies 54 to 59 dB below the peak, so one count is worth
  -101 to -106 dB of the peak there; the amplitudes agree to -97 dB of the peak, and SVA puts most of those pixels
  where it cancels a sidelobe.
- `tpu` against `cpu` on a TPU v6e, the slant SICDs of `process_cphd` on three 2023 Umbra spotlights whose
  third-level offsets are 1,390 to 2,058 cycles: -80.4 to -89.3 dB of the peak, -73.9 to -76.1 dB in energy. The
  final stage's antenna directions, still float32 on the device, are the larger term now: about -70 dB in energy
  on an 87 MHz collection with 1.9 m pixels (the same program by JAX on a CPU).
- A time-of-arrival file against its FX form: -118 to -137 dB of the peak on `cpu` and `cuda`, -108 to -131 dB
  on the TPU v6e (five Capella and Umbra spotlights rewritten in the TOA domain).

![Four Panama regions formed by each configuration, with coherence maps against the reference](images/zoom_panama.png)

*Four 512 by 512 pixel regions (100 m bar): the Cocolí Locks, the Port of Balboa, a ship in the channel and
vegetated terrain 2.7 km from the center. Top: amplitude over 45 dB. Bottom: 5 by 5 coherence with the reference
from 0.99 (red) to 1 (white), mean below each panel.*

![Pixel-scale windows of the lock, port and ship regions with coherence maps](images/pixels_panama.png)

*Pixel scale: 128 by 128 pixel windows (53 m in azimuth by 46 m in slant range, pixels of 0.41 by 0.36 m) around
the brightest feature of the lock, port and ship regions, without interpolation.*

## Omega-k and the range-Doppler algorithm

`stripmap.omegak` and `stripmap.rda` (and `focus_orbit`, `focus_burst`) need phases of about 10^8 rad (4 pi r fc / c
at 644 km) and Stolt or RCMC positions to a small fraction of a sample. Since 1.0 they compute them where the
transforms run, split so that no large number reaches float32:

- every phase that depends on one axis only (Doppler, range frequency, output range) is evaluated on the host in
  float64, reduced modulo one cycle and passed as a complex factor;
- what depends on both axes is written without cancellation and is small: omega-k's bulk phase
  `4 pi r_ref / c (sqrt((fc + f)^2 - a^2) - fc D - f)` and the Stolt offset `fin - f'` (a few samples), RDA's
  secondary range compression and migration `r (1 - D) / D` (an integer part from the host and a rest), and the
  azimuth compression `4 pi fc (1 - D) (r - r_ref) / c`;
- the `cpu` and `cuda` kernels evaluate that rest in double. The JAX program evaluates it in float64 only where the
  device runs float64 at full rate (a CPU) or the image is float64 (`dtype='float64'`), and in float32 on GPUs and
  TPUs, whose float64 is slow or absent: there the products of a row's and a column's quantity (`mu f`,
  `kap (r - r_ref)`) become exact fixed-point ramps of cycles over integer indices, and the band edges are decided
  on the host in float64.

Measured against 0.5.0's omega-k and RDA (float64 phases from the host, float32 transforms) as the energy of the
difference over the image's, on the airborne test scenes (raw echoes, broadside and 5 degrees of squint) and on
range-compressed Capella-like echoes (2048 by 512 on a CPU, 4096 by 1024 on a GPU): `cpu` -122.2 to -126.0 dB,
`cuda` -122.5 to -126.1 dB, `jax` with float64 remainders (its default on a CPU) -129.5 to -133.0 dB, and
`jax` with float32 remainders (its default on GPUs and TPUs; measured on a CPU and on a GPU) -127.5 to -132.5 dB. Against 0.5.0's float64 omega-k, `cpu` is at -131.5
to -134.3 dB and `cuda` at -125.7 to -130.4 dB, closer than 0.5.0's own float32 image (-125.0 to -128.3 dB): their
kernels accumulate in double. The backends agree with each other to -123 to -128 dB (`tests/test_stripmap.py`,
`tests/test_stripmap_orbit.py`; `cuda` against `cpu` on the orbital test scene -128.2 dB).
