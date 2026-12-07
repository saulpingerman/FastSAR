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
