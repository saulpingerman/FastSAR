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
| Polar format with the displacement correction (all devices) | -33.8 to -33.7 |
| Polar format in subimages, `pfa_subimages='auto'` (all devices) | -54.8 to -54.7 |

- Float32-class images (float32 on CPU and L4, three-pass on TPU) leave the amplitude visually unchanged; their 5
  by 5 coherence with the reference exceeds 0.999 even at its 0.1 percentile. Before 0.4.0's change to the device
  phases (above) the three-pass rows were -57.9 dB (v5e) and -57.8 dB (v6e) and single-pass -46.2 dB; the 0.4.0
  records give the values in the table.
- The single-pass TPU setting adds 13.6 dB. The amplitude is unchanged, but the phase deviates by up to 106 degrees
  beside bright returns (99th percentile 1.1 degrees). Use three-pass for interferometry.
- Polar format keeps its 5 by 5 coherence with the reference at 0.995 or more at the 0.1 percentile, with coherence
  loss beside bright returns; its residual grows from -45 dB at the scene center to -31 dB in the outer quarter
  ([algorithms.md](algorithms.md#polar-format)). In subimages the coherence there is above 0.9998 (above 0.9997 on
  Melbourne and Iowa), and the residual is level over the picture ([below](#polar-format-with-subimages)).
- The reference limits the measured error of exact backprojection with its default cubic interpolation at 8 times:
  against a float64 backprojection oversampled 64 times on the lock, port and ship regions, the reference is -67.3
  to -68.8 dB, the cubic image -77.5 to -81.7 dB and the float32 factorized images -57.1 to -62.6 dB, a margin of 19 to
  21 dB for exact backprojection. With linear interpolation at 8 times, range interpolation
  sets the error (-53.7 to -56.4 dB against the truth).

On Melbourne and Iowa the factorized configurations are within 1.2 dB of the Panama values. The error depends on the
scene: over open sea with a few bright ships (an Umbra spotlight of 2023-03-28) the default gives -58.1 to -62.2 dB
on the CPU, on square grids of 1,024 to 8,192 pixels, because the decimation filters stop at 70 dB and what they leave
of the ships is spread over a dark sea. The factorized rows were formed with the passband `pmax=0.4`, 0.5.0's plan and
1.0's default on every device ([below](#the-default-plan)).

## The default plan

At each level factorized backprojection low-pass filters and decimates in frequency and in pulse index with
Kaiser-windowed sinc filters of 70 dB ([algorithms.md](algorithms.md#factorized-backprojection)). `pmax` is the
passband those filters keep, as a fraction of each level's output band: a wider passband decimates more, leaving
fewer samples to the later levels, and its filters are longer. `pmax='auto'`, the default of `form_image`,
`ImageFormer`, `form_cphd`, `process_cphd`, `process_stack` and `patches.form_mosaic`, takes the plan of the device
class the former runs on (`former.plan['device_class']`: `cpu-x86_64`, `cpu-arm64`, `cuda-8.0` for the A100,
`cuda-8.9` for the L4, `cuda-9.0` for the H100, `tpu-v5e`, `tpu-v6e`; any other class, such as another GPU or
`jax-gpu`, takes the common plan). In 1.0 every class and the common plan take 0.4 with 70 dB filters, 0.5.0's plan,
so the default images are 0.5.0's, bit for bit.

A wider passband is not reliably faster. On the three Umbra record scenes at their record grids, 0.6 took 0.73 to
0.78 of 0.4's time on the record GPUs and came out more accurate (-61.3 to -64.4 dB from the float64 references
against -59.3 to -60.2 dB). On two spotlights of the release checks (a 2023 Umbra and a 2025 Capella collection) at
2,048 to 8,192 pixels, 0.6 took 1.1 to 1.6 times as long as 0.4 on `cuda`, and 0.65 took 1.16 times as long on an
x86-64 CPU. The first level's filters cost about the history's size over one less the passband, whatever the
decimation, while the later levels shrink, and which wins depends on the scene, the grid and the device. A minor
release may give a device class a wider plan where it is faster and the accuracy floor holds
([versioning.md](versioning.md#the-default-plan)).

Where a class's plan is wider than 0.4 (none in 1.0), `'auto'` keeps 0.4 for two kinds of former:
`former.plan['source']` is then `'weighted'` or `'guard'`.

- A former with an aperture weight: the patches of a mosaic (`patches.form_mosaic`, and through it the stripmaps,
  sliding spotlights and dynamic stripmaps of `form_cphd` and `process_cphd`) and any
  `ImageFormer(aperture_weight=...)`. The final stage takes the weight as its mean over the pulses one final
  subaperture spans, and a wider passband lengthens that span: on the 2025 Capella stripmap of the record
  collections the mosaic lost 1.5 dB at 0.6 and 4.7 dB at 0.7.
- A plan that would decimate the pulses less in all than 0.4, where a level's pulse filter is longer than its pulse
  axis and the planner leaves that level undecimated (short apertures, and long ones at grids whose last level has
  a short pulse axis). The former compares the products of the levels' pulse decimations when it plans, and its
  note gives both.

A number given as `pmax` is taken as it is.

- The former states the plan it took: `former.pmax`, `former.plan` (`dict(pmax, atten, device_class, source)`,
  `source` `'table'` for the class's own entry, `'common'`, `'weighted'` or `'guard'` as above, or `'explicit'` for a
  number given) and `former.plan_note`, which `form_cphd` and `process_cphd` add to their `notes`, for example
  "plan: passband 0.4, 70 dB filters (cuda, compute capability 8.9; the default of this device class)"; a mosaic's
  note gives the plan of its patches, and `info` each patch's.
- A number between 0 and 1 pins the plan: that passband, at 70 dB, on every device and every 1.x release.
  `pmax=0.4` gives 0.5.0's images.
- `backend='auto'` on a GPU whose final stage cannot hold the plan forms on the `cpu` backend (`former.fallback`)
  and takes the cpu's plan. `precision='float16'` on `cuda` takes its class's plan (with `T=32` as before), and a
  float16 image that overflows is formed again at float32 with the plan the float16 former took.
- The class is detected once per process: the host's architecture, the compute capability of CuPy's current
  device, JAX's device kind of the TPU (`'TPU v5 lite'`, `'TPU v6 lite'`), and for the `jax` backend the platform of
  JAX's default device.

## Polar format with subimages

`form_image(..., algorithm='pfa', pfa_subimages=...)` corrects polar format's wavefront curvature by forming the
picture in tiles ([algorithms.md](algorithms.md#subimages-curvature-correction)). Scored against the float64 exact
backprojection of Panama as the rest of this page is: the error over the whole image with polar format's real
energy-matching gain; its rings, from the inner quarter of the half-extents to the outer; and the statistics of
the interferometric grade, the 99th percentile of the amplitude ratio over the pixels brighter than the
reference's median and of the phase over the brightest 1% of the pixels of the lock, port, ship and corner regions
(after a real gain per region). Grade 1 asks for less than 2.3 degrees and at most 0.1 dB.

| Configuration | Error (dB) | Rings, inner to outer (dB) | Amplitude p99 (dB) | Phase p99 (deg) |
|---|---|---|---|---|
| One picture, 0.5.0's default | -33.7 | -44.7, -40.3, -36.4, -31.5 | 0.65 | 4.3 |
| One picture, the default (6-tap Lanczos read) | -33.7 | -44.8, -40.4, -36.5, -31.5 | 0.65 | 4.2 |
| One picture, `pfa_read='kaiser'` | -34.0 | -53.2, -42.4, -37.2, -31.7 | 0.64 | 4.2 |
| 2 by 2 tiles | -45.7 | -42.0, -43.5, -48.8, -45.1 | 0.17 | 0.86 |
| 3 by 3 tiles | -49.6 | -53.0, -49.0, -51.2, -48.7 | 0.082 | 0.34 |
| 3 by 3 tiles, 8-tap Lanczos read on a padding of 4 | -48.0 | -49.6, -47.5, -49.2, -47.4 | 0.093 | 0.36 |
| 4 by 3 tiles | -52.7 | -53.3, -51.2, -51.8, -54.4 | 0.056 | 0.29 |
| 5 by 3 tiles (`'auto'`) | -54.7 | -54.2, -52.6, -54.4, -56.0 | 0.048 | 0.27 |
| 4 by 4 tiles | -54.2 | -54.6, -53.8, -52.7, -56.2 | 0.053 | 0.22 |
| 6 by 6 tiles | -56.3 | -57.3, -57.3, -56.3, -56.1 | 0.045 | 0.15 |
| Factorized backprojection, float32 | -60.0 | -59.6, -59.7, -59.7, -60.3 | 0.024 | 0.04 |

Since 1.0 the default single picture has its raster widened past the band's edges and its displacement polynomial of
the degree its fit needs ([algorithms.md](algorithms.md#subimages-curvature-correction)); on Panama that moves its
error by 0.01 dB and its phase statistic from 4.32 to 4.23 degrees, since the residual curvature sets both. The
tiles take polar format from grade 3 to grade 1 from 3 by 3 on; `'auto'` (5 by 3, a residual of -48.5 dB on the
worst of its parts' edges) passes with half the amplitude allowance to spare. With the Lanczos read the 3 by 3 tiles
reach -43.8 dB and grade 2 (amplitude 0.14 dB): the read sets the floor of the inner ring of a single picture (-44.7
dB), and the Kaiser read takes it to -53.2 dB. Beyond about 4 by 4 the tiles gain little: what is left is the
stages' own error. The `cpu`, `cuda` and `jax` backends give these images to their agreement (below).

A second collection, squinted: the Umbra spotlight over North Dakota of the release checks (`umb9`), the
full-resolution cut of the quick look's plan (9,041 pulses of 117,843 samples), formed on the slant plane through
the scene center with
`e2` along the mid-aperture line of sight (14 degrees from broadside) and pixels of 0.96 of the resolution, 0.48
by 0.27 m: 10,362 by 5,822 pixels over the tasked 5 km. The reference is exact backprojection with cubic
interpolation at 8 times on the GPU (the -67 dB class of the table above). The scores are those of Panama except the
phase statistic, taken over the brightest 1% of the whole image with a real gain fitted there. The grid's 5.0 km in
azimuth exceed the pulse train's unambiguous azimuth extent, 4.54 km at the band's center and 4.42 km at its top
(the wavelength times the range over twice the pulse spacing across the line of sight; `form_image` warns): one
polar-format picture cannot hold the outer 0.23 km on either side, where its azimuth gate wraps (the whole image -10.9
dB, its outer ring -6.1 dB), while each tile's window lies within that extent and the tiles form those parts as
backprojection does. The single pictures are therefore scored on the central 0.9 of the extent (rows 944 to 9,418), the
tiles and factorized backprojection on the whole grid:

| Configuration | Error (dB) | Rings, inner to outer (dB) | Amplitude p99 (dB) | Phase p99 (deg) |
|---|---|---|---|---|
| One picture, 0.5.0's default (central 4.1 km) | -32.7 | -43.8, -40.5, -34.9, -28.8 | 0.60 | 3.0 |
| One picture, the default (central 4.1 km) | -32.8 | -43.9, -40.5, -35.1, -28.9 | 0.60 | 2.98 |
| 5 by 2 tiles (`'auto'`, a residual of -48.7 dB) | -55.0 | -54.7, -55.9, -54.2, -55.5 | 0.040 | 0.23 |
| Factorized backprojection, float32 | -61.1 | -61.3, -61.2, -61.2, -61.0 | 0.019 | 0.04 |

The tiles' scores are the `cuda` backend's; `cpu` and `jax` give -54.8 and -54.9 dB with the same statistics to
0.001 dB and 0.01 degrees.

Small grids. On the polar-format grids of the release checks
([below](#factorized-backprojection-and-polar-format-on-the-release-checks-collections): the slant plane along the
mid-aperture line of sight, 0.6 of the slant-range resolution, 1,024 pixels on Umbra and 2,048 on Capella) the
residual curvature leaves `'auto'` one tile, and the picture's edges set its error: formed on the grid alone, its
outer 32 pixels lack the sidelobes of the scene beyond the gates and come within -38 to -44 dB of exact
backprojection, against -50 to -52 dB inside them. With 128 pixels of margin, as every tile has, against exact
backprojection with cubic interpolation at 8 times, with one complex gain over the image, the amplitude statistic
over the pixels brighter than the reference's median and the phase statistic over the brightest 1% (`cpu`; `cuda`
within 0.25 dB and the same statistics to 0.01 dB):

| Collection, grid | One tile on the grid alone: error (dB), amplitude, phase | `'auto'`: one tile with the margin |
|---|---|---|
| North Dakota (`umb9`), 1,024 pixels, 170 m | -47.9, 0.137 dB, 0.21 degrees (grade 2) | -54.1, 0.055 dB, 0.08 degrees |
| Umbra over Myra, 2023-11-14, 1,024 pixels, 284 m | -46.8, 0.091 dB, 0.34 degrees | -54.1, 0.033 dB, 0.10 degrees |
| Capella spotlight (C10), 2,048 pixels, 368 m | -50.4, 0.062 dB, 0.19 degrees | -53.2, 0.040 dB, 0.12 degrees |
| Capella spotlight (C09), 2,048 pixels, 368 m | -50.6, 0.075 dB, 0.20 degrees | -53.8, 0.046 dB, 0.11 degrees |

More tiles do not help there, since every part then lies within a few hundred pixels of its window's edges: on
North Dakota's grid 2 by 2 tiles give -49.3 dB (amplitude 0.102 dB) and 3 by 3 -46.9 dB (0.133 dB).

Bright targets over open sea. For ships at sea, use the default factorized former, not polar format, where the dark
pixels matter. On an Umbra spotlight of 2023-03-28 over ships (1,024 pixels, 123 m, `cpu`) `'auto'` takes one tile and
misses the interferometric grade, and the default former makes it on the same grid:

| Configuration | Error (dB) | Amplitude p99 (dB) | Phase p99 (deg) | Grade |
|---|---|---|---|---|
| Polar format, one picture | -40.3 | 0.406 | 0.77 | 2 |
| Polar format, `pfa_subimages='auto'` | -47.35 | 0.238 | 0.23 | 2 |
| Factorized backprojection, the default | -63.2 | 0.030 | 0.045 | 1 |

The sidelobes of ships more than 128 pixels outside the grid are cut at the tile's window, and the sea they cross is
dark: the median pixel lies 11 dB under the mean power. More tiles are worse (2 by 2 0.302 dB, 3 by 3 0.371 dB). Under
`'auto'`, 99% of the brightest 1% of the pixels are within 0.04 dB.

Simulated spotlights from 2.5 to 600 km (20 degrees of squint, or broadside; 0.3 to 1 m resolution; 256 to 1,024
pixels on the same kind of grid; clutter of two scatterers per resolution cell over the grid and 256 pixels beyond
it, and 40 bright points), against exact backprojection of the same history: `'auto'` makes grade 1 on all nine
(-51.2 to -59.9 dB, amplitude 0.017 to 0.048 dB, phase 0.05 to 0.23 degrees), with one tile from orbit and up to 6
by 6 tiles for 307 m seen from 2.5 km. With sparse clutter (a scatterer per 2 square meters, 0.05 to 0.5 per
resolution cell, so that the median pixel lies among sidelobes) the amplitude statistic is harsher: four of
thirteen such scenes miss it under `'auto'` (0.10 to 0.16 dB), three of them under every layout tried from one tile
to 8 by 8, and the fourth (10 km, 512 pixels) makes it with one tile (0.093 dB) where `'auto'` takes 2 by 2
(0.102 dB).

Seams. Over a band of 16 pixels about each seam the error is 0.7 to 1.6 dB lower on average than over bands 40 to
56 pixels away on either side (5 by 3: 0.6 dB higher at the worst seam), since the blend averages the two tiles'
estimates there, and the difference image changes across a seam less than it does between neighbors elsewhere
(1.2 to 2.5 dB less on average). Without the blend (hard seams, 5 by 3) the seam bands are 0.9 dB above their
neighbors (1.3 dB at the worst seam) and the step across a seam 0.6 dB above the typical one, 3.1 dB at the worst.

A simulated squinted collection, the scene of `tests/test_pfa_subimages.py` (2.5 km away, 20 degrees of squint,
0.5 m resolution, 384 by 384 pixels of distributed clutter and bright points), shows the same against exact
backprojection of its history: one picture by 0.5.0's default -26.3 dB (amplitude 0.61 dB, phase 9.5 degrees; at
this range its cubic displacement polynomial misplaces the carrier by up to 28 degrees), by the default of 1.0
-40.0 dB (0.48 dB, 3.4 degrees), with the Kaiser read -41.9 dB (0.34 dB, 3.4 degrees), `'auto'` (3 by 3) -57.4 dB
(0.071 dB, 0.37 degrees), 4 by 4 -58.6 dB. With the 6-tap Lanczos read the 3 by 3 tiles stop at -44.9 dB.

The backends against each other on that scene: `cuda` against `cpu` -60.4 dB on its own transform lengths and
-77.7 dB on the cpu's (the stages' agreement of [the section below](#the-backends-against-each-other)), `jax` on
JAX's CPU device against `cpu` -76.3 dB, and on the GPU -63.8 dB. On Panama the three backends' 5 by 3 images score
-54.70 (`cpu`), -54.74 (`cuda`) and -54.75 dB (`jax` on the GPU), with amplitude statistics of 0.048 dB and phase
statistics of 0.27 degrees on all three. The `cpu` and `cuda` tiles gate range profiles they share (-64 to -65 dB from
tiles that each weight and transform the history, and as close to exact backprojection).

## Factorized backprojection and polar format on the release checks' collections

The release checks form each spotlight they draw on a square grid at 0.6 times its slant-range resolution, and
compare factorized backprojection (the grid the `cuda` former takes, from 1,024 pixels on) and polar format (on the
slant plane with its axes along the mid-aperture line of sight, the aperture of square resolution, 2,048 or 1,024
pixels, no window) with exact backprojection of the same history.

- Factorized backprojection: -59 to -64 dB in float32 on nearly every other collection of the release checks since
  0.2.0. Float16 loses 1 to 2 dB on `cuda` and 2 to 3 dB on `jax`: on the five other spotlights of the 1.0 checks it
  gave -58.8 to -62.4 dB and -57.8 to -61.1 dB, the worst at 8,192 pixels. The exception is the ship scene
  [above](#measured-on-the-umbra-panama-collection): -58.1 to -62.3 dB in float32, and in float16 -57.2 to -60.5 dB on
  `cuda` and -55.6 to -59.3 dB on `jax`. The 2026 Capella spotlight that gave -42.6 dB through 0.4.1 (-45.7 dB on the
  1,024 grid at 0.4.1) leaves out 7,776 slots of its pulse train; read with an empty pulse in each slot (0.5.0,
  [real-data.md](real-data.md)) it gives -64.1 dB in float32 and -62.4 dB in float16, and polar format -39.1 dB (-10.6
  dB at 0.4.1).
- Polar format: -32.2 to -34.7 dB on the 15 Capella spotlights of 0.2.0's and 0.3.0's release checks. Two 2023 Umbra
  spotlights over Myra, North Dakota (UMBRA-04 and UMBRA-05) gave -24.9 and -24.4 dB there, a known issue of 0.3.0. They give
  -34.4 and -34.3 dB since 0.3.1, whose default polar format runs the quick look's stages, and two more Umbra
  spotlights give -34.8 and -35.8 dB. The cause was 0.3.0's polar-format program, which `FASTSAR_PFA_PROGRAM=jax`
  selected through 0.5 (it gave -24.86 dB on the UMBRA-04 collection, as in 0.3.0; 1.0.0 removed it): its pulse
  resampling starts 8 pulses inside each end of the aperture, so it leaves out about 16 of the 5,764 pulses that exact
  backprojection sums (against exact backprojection of the aperture less 8 pulses at each end it lies at -33.2 dB).
  Collections with few pulses in the aperture showed it most. It is not the planar-wavefront defocus that `quicklook`'s
  `corner_error` estimates: that model, taken over the whole grid of each check, gives -58 to -79 dB on these
  grids.

A float16 image that overflows the half range (non-finite pixels: the sums of many pulses and samples on a bright
scene, as a 2024 Capella spotlight did on a grid of 8,192 in the release checks of 0.2.0) is formed again at float32 on
the same backend, with a note (`former.fallback`); through 0.4.1 the `cuda` former raised an error and the `jax` and
`tpu` formers returned the non-finite image.

## The backends against each other

The `cpu`, `cuda`, `jax` and `tpu` backends compute in float32 with kernels of their own, so their images agree to
rounding, not bit for bit, when they form the same history at one plan. On small grids `cuda` does not form the same
history by default, and its image then differs from the `cpu`'s by about the former's own error (next paragraph). In 1.0
every device class takes the same default plan; were two classes to take different ones ([above](#the-default-plan)),
their default images would differ by the plans' own errors against exact backprojection, and the same `pmax` given to
both would make them agree to rounding again.

Small grids on `cuda`. Where an image is narrow in range against the swath the samples span, the first level's range
filter does not fit the GPU's shared memory, and `range_gate='auto'` cuts the history to the image's range swath
first ([stack.md](stack.md#the-range-gate)); the `cpu` backend takes the history whole. On six Capella and Umbra
spotlights of 20,000 to 329,000 pulses this happens at 1,024 and 2,048 pixels (0.6 of the slant-range resolution). There
the two default images differ by -56.4 to -62.2 dB in energy, against -81 to -91 dB at 4,096 and 8,192 pixels, where
neither gates. With `range_gate=True` on both they agree to -90 to -96 dB (one of the six whole, and the central 60,000
pulses of four more). Neither image is wrong. Against exact backprojection the gated one was closer in eleven of the
twelve cases, by 0.1 to 1.9 dB, and 0.03 dB farther in the twelfth. Give `range_gate=True` to both backends to compare
or to difference their images. `former.range_gate` says whether a former gates, and `form_cphd` adds a note.

Measured before the 0.4.0
release on collections that played no part in the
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
`jax` with float32 remainders (its default on GPUs and TPUs; measured on a CPU and on a GPU) -127.5 to -132.5 dB.
Against 0.5.0's float64 omega-k, `cpu` is at -131.5 to -134.3 dB and `cuda` at -125.7 to -130.4 dB, closer than 0.5.0's
own float32 image (-125.0 to -128.3 dB): their kernels accumulate in double. The backends agree with each other to -123
to -128 dB (`tests/test_stripmap.py`, `tests/test_stripmap_orbit.py`; `cuda` against `cpu` on the orbital test scene
-128.2 dB).
