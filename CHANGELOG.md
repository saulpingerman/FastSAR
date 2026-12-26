# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The date of a version is the day it
was published on PyPI.

## [1.0.1] - RELEASE-DATE

A patch release: it fixes defects, and adds and removes nothing public. The [known limits](#known-limits) of 1.0.0 stand but
for those that Fixed names here. Some results of 1.0.0 need to be made again:
[the list](docs/migrating.md#from-100-to-101).

### Fixed

- ALOS PALSAR quad-pol images were out of focus in range, without a notice. JAXA's quad-pol products are sent with a
  chirp of 14 MHz in 16 us, but state the rate of the dual-pol chirp, 14 MHz in 27 us, so `io.read_palsar` compressed
  them with 8.3 MHz: the coherence with JAXA's own image was 0.12 (HH, on scenes of 2009 and 2011). It is now 0.94 to
  0.97 in HH and 0.91 to 0.97 in the other channels, on three scenes. Where the stated rate, the pulse length and the sampling rate
  do not make one of PALSAR's two chirps, the reader asks the echoes, and where they fill that chirp's whole band it
  takes its rate, with a `DataWarning` that names both. FBS, FBD, WB1 and WB2 products agree with themselves; nothing
  changes in them by this. Make quad-pol images again.
- Mosaics on `cuda` (`patches.form_mosaic`, and with it `form_cphd` and `process_cphd` of moving beams) and
  `form_scansar` could give a wrong image without an error where CuPy's current stream is CUDA's per-thread default
  stream (`CUPY_CUDA_PER_THREAD_DEFAULT_STREAM=1`): the threads that prepare patches and map rows read what the
  caller's thread had not yet sent to the device. In a test a quarter of a mosaic came out empty. Such a call now runs on
  a stream of its own that all its threads share. Without that switch nothing changes. This ends a known limit of
  1.0.0.
- `remap.nrl` (the default remap) and `remap.log`, and so SIDDs, displays and quick looks: one NaN pixel made the whole
  picture black. On `cuda`, `nrl` counted a NaN amplitude as zero instead, which moved the display values of an image
  without zeros, and `remap.percentile` of a CuPy array did the same. A NaN pixel is now black itself and enters no
  statistic, on every backend. An infinite pixel, which made `log`'s picture black and gave every pixel over the 99th
  percentile one value in `nrl`'s, is now white and enters none, as in the density remaps. Pictures of finite pixels keep
  every value. This ends a known limit of 1.0.0.
- `backproject` on `jax` and on `cuda`: a point with a NaN height made the block of 256 points it is formed in NaN,
  and under `beam=` the `cpu` backend left such a block empty; under `troposphere=` it raised an `IndexError`. A void
  coded as a number, such as -9999, cost its neighbors phase at frequencies under 700 MHz: errors of -44 to -50 dB of
  the image's peak at 60 and 435 MHz (at 1.3 and 9.6 GHz 1.0.0 keeps them near its rounding). Every other point now
  has the value it has beside ground, and the point itself is NaN on every backend. Points whose heights have no gap
  of 300 m between them keep every bit. This ends a known limit of 1.0.0.
- `backend='auto'` on a GPU whose shared memory cannot hold the `cuda` kernels' tables for a small scene of a wide band.
  `ImageFormer`, and the spotlights of `form_cphd` and `process_cphd`, form such an image on the CPU and say so; moving
  beams (`form_cphd`, `process_cphd`, `patches.form_mosaic`) and `process_stack` ended with the `ValueError` of
  `backend='cuda'`. They now form it on the CPU too, a mosaic patch by patch, with a note that names the patches; at the
  seams with the GPU's patches the image steps by the backends' difference (-72 dB of the image's rms on a Capella
  stripmap in float32, -64 dB in float16). `ImageFormer` does so as well where the first level's window does not fit and
  no range gate may cut it (an `aperture_weight`, or `range_gate=False`). `backend='cuda'` raises as before.
- ALOS PALSAR stripmaps: an echo that both channels clip at the bottom of their scale (I = Q = 0) in the first 8 to 16
  samples past a line's stated count was taken for filling and left out, up to 366 samples in 88 of some 35,000 pulses
  of the scenes counted (FBS HH; FBD HV 259 in 81, FBD HH 146 in 38), and in quad-pol such samples 58 dB or more under
  the signal. In those FBS and FBD reads the echoes left out lie 49 to 52 dB under the signal over the whole read, and
  22 to 25 dB under it at the far edge of the swath. Filling is now the run of zeros up to the line's end that all
  lines of the product have, so a read in blocks decides as the whole read does.
- The resolution that a spotlight's SIDD states (`Resolution` of the collection and of the product, and
  `out['bandwidth']`) came from the widest offset of the spectrum over the area, up to 5% too fine in range and 7% in
  azimuth on the 18 spotlights surveyed; a ground SIDD of the whole aperture (`spacing=` or `sicd=`) of a steep,
  squinted spotlight stated its azimuth too coarse, 1.36 times on a real one. It is now that of the slant image the
  SIDD is detected from, on both axes and planes: the band at the center of the aperture, as the SICD states it since
  1.0.0. Pixels and pixel spacing do not change.
- `process_stack` planned the common support of a pair on the whole band of its files where
  `reader_options=dict(samples=...)` reads a part of it. In a simulated pair at grazing angles 0.6 degrees apart, the
  middle half of the band came out at a coherence of 0.57 where the noise allows 0.94; it now reaches 0.95. The pulses
  are now cut to the support of the band that is read as well, so the ground resolution is coarser, a window holds
  fewer independent samples, and the coherence and its floor are both higher: on a pair of Umbra spotlights read at
  half their band, 1.45 m instead of 0.67, 2.8 samples in the default window instead of 6.6, a median of 0.57 over a
  floor of 0.54 instead of 0.38 over 0.34. Form such pairs again, with a larger `window`. A `channel` or `ref_freq` in
  `reader_options` counts in the plan too.
- `stack.mean`, and so `process_stack`, left the documented `looks_single`, `looks_by_n`, `looks_ideal`,
  `looks_independent` and `brightness_spread_db` out of its result where it cannot measure the looks. They are there,
  None, and a note says why. `stack.common_support` of two collections without one left out `azimuth_needed_deg`, `rho` and
  `resolution`, now None.
- Errors that were passed over in silence, or taken for another, are named in the notes: while the beam's footprint is
  measured (`rgiqe.Radiometry`), while a CPHD's reference levels are read (`process_cphd` said that the file states none),
  while the samples of a grid wider than its band are measured (`io.read_cphd`), while the geometry of a pair is worked
  out (`stack.coherence`, `stack.interferogram`), and while a quick look with `backend='auto'` starts a TPU or a GPU.
- `process_stack` warns, with a `FastSARWarning`, where the output's name ends in another format's suffix. It writes a SIDD
  under `.tif` and a GeoTIFF under `.nitf` as before.
- `form_cphd(grid=)` says in a note, as `form_cphd(spacing=)` does, where the grid's spacing folds part of the spectrum,
  with the spacing that would hold it on the grid's own axes: for a spotlight at any squint, for a moving beam within 3
  degrees of broadside.
- Autofocus and remaps in one thread, while `process_cphd(backend='jax')` in another passes an image through a device too
  small for it, went through that device as well: images on the host differed by rounding, and a CuPy image ended with a
  `TypeError`. Each thread's calls are now its own.
- The `jax` backend on a processor of two or more cores, where little device memory (`FASTSAR_JAX_BLOCK_MB`) cuts the
  stages after formation into more than about 100 blocks of columns: one program joined them all, and JAX's compiler
  takes a time for it that grows with the cube of their number (3 s for 128 blocks, 37 s for 290). At most 64 are joined
  at a time now, which compiles in under a second. Images keep every bit.
- `python -m fastsar.doctor` recommended a CuPy that [platforms.md](docs/platforms.md) rules out: the CUDA 13 build under a
  CUDA 13 driver, a runtime that nothing tests, and the CUDA 11 build under a CUDA 11 driver. It now names the CUDA 12
  build, which FastSAR installs and which runs under CUDA 12 and 13 drivers, and for an older driver a newer driver.

## [1.0.0] - 2026-12-26

FastSAR 1.0.0 freezes the public API. From here on FastSAR follows semantic versioning: a call that works in 1.0 keeps
working through 1.x, and [docs/versioning.md](docs/versioning.md) says what that covers. The calls that 0.5.0
deprecated are gone, and so are Python 3.10 and the RADARSAT-1 reader.
[docs/migrating.md](docs/migrating.md#from-05-to-10) gives the line to write instead of each removed call.

Omega-k and the range-Doppler algorithm now run wholly on the CPU, GPU or TPU and focus stripmaps collected from orbit;
a 16384 by 4096 stripmap takes 28 times (RDA on 8 CPU cores) to 160 times (omega-k on a GPU) less time than in 0.5.0.
Polar format can correct its wavefront curvature and then reaches interferometric quality. NISAR images are formed at
the center of the radar's beam, where corner reflectors are 10 dB stronger.

What changes without a change of call. First, errors of 0.5.0 and earlier that gave no sign of themselves: results you
have may need correcting, or making again ([the whole list](docs/migrating.md#results-to-make-again)).

- Sentinel-1 products with VV and VH. Without `polarization=`, `io.read_sentinel1` and `form_sentinel1` read the VH
  file, the first by name, so images made that way are VH. They now read VV.
- Positions at a height. `products.geolocate(height=)` could be hundreds of meters off where the surface is steep or
  lies a few hundred meters from the image plane, and `geocode_image` cut its map there. `products.locate` and
  `stack.ground_grid` without a height took 0 m: 279 m off on an Umbra scene at 265 m. `locate` now takes the image
  plane, and `ground_grid` warns.
- Interferograms. `stack.interferogram`'s `displacement_per_radian` had the wrong sign since 0.3.0: multiply
  displacements computed with it by -1. With `dem=`, the terrain under pairs seen at a squint was looked up in the
  wrong place, and topographic phase stayed (0.6 rad rms over hills of 60 m at 30 degrees of squint, 1.7 rad at 43):
  form them again.
- Polar format's pixels were on a scale of their own. `form_image(algorithm='pfa')` now has backprojection's scale:
  its pixels are 84,000 to 905,000 times the old on three spaceborne spotlights, and from about a hundred to over a
  thousand times on small simulated scenes. One gain corrects an old image or a threshold set on one: the ratio of the
  new image to the old on that grid. `quicklook`, `form_cphd`, `process_cphd` and their SICD and SIDD products never
  had that scale.
- `quality.point_target` on unweighted images, such as the default SICD, gave range widths up to five times too narrow
  for points less than about 45 dB above their clutter: measure again.
- ICEYE's CPHDs. All samples of a file were taken for its band, which fills 63 or 90% of them. On an X38 dwell the
  range sidelobes under the Taylor window stood at -18 dB instead of -35 dB, and levels in the default SICD were 4 dB
  low. Form these images again.
- SICDs written on a vendor's template (`products.write_sicd(path, img, template)`) kept the vendor's calibration,
  which does not hold for FastSAR's pixels: sigma zero came out 104 dB too high on an Umbra spotlight. SICDs and SIDDs
  of NISAR, PALSAR and ERS raw data state no readable collection start, and those of less than about two seconds of
  pulses misplace points above and below the image plane. The errors are in the metadata, not in the pixels: write the
  files again.
- The resolution a spotlight's SICD states. `process_cphd`'s default SICD of a squinted spotlight stated a range
  resolution up to 31% finer than its image has (17 to 27% in the median of nine Umbra collections between 5 and 28
  degrees of squint). The pixels and the calibration are right. Write the files again, or take the resolution from
  `quality.point_target`.
- Threads. One `ImageFormer` on `cpu` or one `ExactFormer` on `cuda` called from several threads gave wrong images
  without an error, and so did `ExactFormer` and polar format on a GPU that another thread was using. Form such images
  again.
- Images on terrain. `form_scansar(height=dem)` formed pixels for which the DEM has no height at 0 m, kilometers from
  their place in high terrain. `form_sentinel1(grid='slc', height=dem)` put pixels on steep slopes off the terrain, by
  up to 260 m on a real burst, with hardly any effect on their values. Pixels without a height are now NaN, or 0 in
  the SLC image, with a warning that counts them.
- A name given to `window=`, such as `'uniform'` or `'none'`, gave the Taylor window. It now raises a `TypeError`.
- Rarer cases (Fixed, below): the burst IDs of Sentinel-1 data from before 2017, and coherent pairs that
  `process_stack` formed with a channel given by its name.

What else differs:

- Calls that 0.5.0 accepted now raise: a keyword that no reader takes in `io.read_collection` (`TypeError`, with the
  nearest name), real-valued echoes in the stripmap, burst and patch focusers (`TypeError`),
  `process_cphd(autofocus=None)` and an `output` named as a GeoTIFF or a picture (`ValueError`), quality areas of most
  Capella files of processors before 2.59 (`ValueError`), and an image larger than the machine's memory
  (`MemoryError`).
- New warnings where a call gives a poorer image than it could, or an empty one, listed under Added. Code that turns
  warnings into errors will stop there.
- Factorized and exact backprojection of Umbra's and Capella's CPHDs give the images of 0.5.0, bit for bit, and the
  quick look's picture of them does not change. Omega-k and RDA are the same to float32 rounding (-122 dB or better).
- Polar format is also closer to exact backprojection once the scale is taken out: by 0.1 dB at most on two orbital
  scenes, much more on scenes seen from a few kilometers.
- NISAR images are formed about the beam's center instead of zero Doppler, and are sharper along the track.
- Sentinel-1 stripmap images lie 1.09 m farther in slant range on Sentinel-1A, where ESA's current products lie.
- ALOS PALSAR's beams each move by up to half a meter of slant range, to where they agree. FBD and FBS images lose a false
  bright strip in the last 500 m of slant range (Fixed, below).
- Images of raw data have each pixel's own troposphere delay removed, which moves pixels far from mid swath by up to a
  few decimeters.

The README and the docs carry the 1.0.0 release records: the three Umbra collections and the five Capella collections
on the six devices. Every factorized and exact image is bit for bit that of the 0.5.0 records. Float16 on the `cuda`
backend is again faster than float32 on every GPU (Fixed, below): the Panama image takes 2.5 s on the L4, 1.10 s on
the A100 and 0.56 s on the H100, against 2.7, 1.30 and 0.70 s in 0.5.0. Polar format is slower, by 0.06 to 0.08 s on
the L4 (0.79 s on Panama), up to 0.02 s on the A100, 0.01 s on the H100 and 0.05 s on the CPU, for its larger raster
and its fitted displacement (Changed, below). Polar format in subimages, and omega-k and RDA at 16384 by 4096, are
recorded on every device for the first time. [docs/performance.md](docs/performance.md#time-and-cost-per-image) gives
the other times against 0.5.0's; one Capella stripmap is more than 5% slower with unchanged code and images.

### Added

- `stripmap.focus_orbit`: omega-k or the range-Doppler algorithm for a stripmap collected along an orbit, from antenna
  positions in a local Earth-fixed frame, so that Earth rotation is part of the track. By default the swath is cut into
  blocks of slant range, each focused with the effective velocity fitted at its center, and the blocks are moved onto
  one grid of true zero-Doppler time and slant range; the block width comes from the quadratic-phase model of one
  velocity's error and `target_db` (-70 dB at the block edges). `velocity='scene'` keeps one velocity for the scene, as
  a single call of `omegak` or `rda` has it. The result's notes say which was used and the predicted error. Against
  float64 backprojection at the pixels' points: -74.0 to -75.2 dB at every offset from -2.5 to +5 km on a simulated
  orbit (one velocity: -70.7 dB at the scene center, -37.9 dB at 2.5 km), and -65.0 to -65.7 dB at 0 and +-1.5 km on a
  2021 Capella stripmap (one velocity: -31.1 and -31.8 dB at +-1.5 km). Where the antenna positions depart from a
  smooth track by more than a hundredth of a wavelength, usually because the pulses are not evenly spaced in time, a
  `FastSARWarning` says that the predicted error does not include it.
- Polar format with its wavefront curvature corrected: `form_image(..., algorithm='pfa', pfa_subimages=...)` forms the
  picture in tiles, each about its own center, and blends them at their seams
  ([algorithms.md](docs/algorithms.md#subimages-curvature-correction)). `'auto'` takes the fewest tiles that hold the
  residual curvature along every tile's edges to -48 dB, with windows inside the pulse train's unambiguous azimuth
  extent; a count `k` or a pair `(kx, ky)` sets the layout. Every tile, a lone one too, is formed on a window 128
  pixels wider than its part on each side, which brings the sidelobes of the scene beyond the part to its edges. On the
  Umbra Panama collection the 5 by 3 tiles of `'auto'` come within -54.7 dB of the float64 reference (a single picture:
  -33.7 dB), with the brightest scatterers' phase to 0.27 degrees and the amplitude ratio to 0.048 dB (99th
  percentiles), in 0.75 of the time factorized backprojection takes on a workstation GPU (0.51 against 0.68 s) and in
  0.4 of it on 8 CPU threads. On the squinted Umbra North Dakota spotlight (9,041 pulses of 117,843 samples, 10,362 by
  5,822 pixels on the slant plane, 14 degrees of squint) `'auto'` takes 5 by 2 tiles: -55.0 dB against exact
  backprojection, 0.040 dB and 0.23 degrees, in 1.0 s against 2.25 s. Every backend forms the tiles.
- `form_image(..., pfa_read=...)`: the read of the corrected polar-format image at the scatterers' apparent positions,
  `'lanczos'` (6-tap Lanczos on a padding of 2, the default of a single picture), `'kaiser'` (an 8-tap Kaiser-windowed
  sinc on the same padding, the default with `pfa_subimages`) or `(kernel, taps, padding)`. On Panama the Kaiser read
  takes the error at the center of a single picture from -44.7 to -53.2 dB.
- `backend=` for `stripmap.omegak`, `stripmap.rda`, `stripmap.focus_stripmap` and `burst.focus_burst`: `'auto'`
  (default, as `form_image`'s), `'cpu'`, `'cuda'`, `'jax'` or `'tpu'`.
- `process_stack` forms coherent pairs of moving-beam collections (stripmap, sliding spotlight), for which 0.5.0
  raised a `ValueError` unless given `aperture='full'`. Each pixel is formed from the pulses that see it and from the
  frequencies both collections have on the ground. On simulated strips of stable ground at grazing angles 0.35 degrees
  apart the coherence is 1.00, where `aperture='full'` gives 0.82. No pair of two real passes has been tried.
- `pmax='auto'`, the default plan of the device class, for `ImageFormer`, `form_image` and, as a new keyword,
  `form_cphd`, `process_cphd`, `process_stack` and `patches.form_mosaic`; a number between 0 and 1 pins the passband on
  every device and version. The former states the plan it took (`former.pmax`, `former.plan`, `former.plan_note`),
  `form_cphd` and `process_cphd` add it to their notes, and each patch of `form_mosaic`'s `info` records it.
- `io.read_nisar(doppler=)`, and `meta['doppler']` (the beam center, Hz) and `meta['prf']`; `io.nisar_product` returns
  JPL's Doppler centroid of each frequency (`doppler`, time by slant range, and `doppler_epoch`).
- `form_cphd` warns (`FastSARWarning`) where its default spacing folds 1% or more of a squinted spotlight's spectrum,
  and names a spacing that holds it. The pixels are right; resampling such an image is not exact. Of 18 spotlights two
  would warn (1.3% and 1.7%). `process_cphd`'s spacing folds nothing.
- `carrier_notch=` of `io.read_palsar` and `form_scansar` (in `form_cphd` and `process_cphd` through `reader_options=`):
  `True` cuts the band within 0.15 MHz of PALSAR's carrier out, where interference from the ground stands in some scenes.
  A `DataWarning` says when it does. The default keeps the samples.
- `meta['troposphere']` of the raw readers (the delay removed from each pulse, and the frame),
  `backproject(troposphere=)` and `patches.form_mosaic(troposphere=)`.
- `form_image(..., algorithm='pfa')` warns (`DataWarning`) where the grid, or a tile's window, spans more azimuth than
  the pulse train's unambiguous azimuth extent, naming that extent: one polar-format picture wraps its azimuth edges
  onto each other there (the North Dakota spotlight: 5.0 km tasked against 4.4 km).
- New warnings (`FastSARWarning`) where a call gave a poorer or an empty image in silence. Each says what to do, and
  no image changes. They are for `rwin=` with `compressed=True` in the omega-k, range-Doppler, orbit, burst and patch
  focusers, which do not apply it; polar format on a pulse train with more than 5% of its slots empty or with unevenly
  spaced pulses, where its error passes -32 dB; a factorized image on a grid deeper than c / (2 df), which shows
  ghosts (exact backprojection refuses such a grid), or a polar-format one, which can show a scatterer one period from
  its place and not at it; a `form_cphd` or `process_cphd` grid that misses the scene, whose image is all zero; a
  `stack.ground_grid` center without a height, which lies at 0 m; frequencies under 1 MHz, which are GHz or MHz given
  for Hz; and an antenna gain array that cannot be read, whose polynomial then serves, in the calibration too.
- An image that needs more than the machine's memory raises a `MemoryError` with both numbers before `form_image`, a
  former or `patches.form_mosaic` starts on it; the process used to be killed when the memory ran out. One that needs
  more than is free warns with a `MemoryWarning`.
  [processing-chain.md](docs/processing-chain.md#a-large-scene-in-parts) shows how to form a scene in parts.
- Notes in the results: `form_cphd(spacing=)` coarser than the band allows says that the image is aliased, as
  `process_cphd` does, and `process_cphd` says why an autofocus was not applied.
- `meta['start_tx_time']` of the raw readers: the value of `tx_time` at `meta['start']`.
- `sim.write_nisar(beam=)`: the echoes weighted by a squinted azimuth beam, for the reader's centroid; the look-alike
  now writes `isDithered` as its pulses are.
- Documentation: api.md gives the unit and the frame of every entry of the results and of the readers' `meta` ([Units
  and frames of the results](docs/api.md#units-and-frames-of-the-results)).
  [platforms.md](docs/platforms.md#threads-and-processes) says which objects threads may share, and that worker
  processes are started with `spawn`: a process forked after a call of FastSAR that starts threads, a read or a remap
  among them, can hang at its first call. [processing-chain.md](docs/processing-chain.md#2-form) says which way an
  image's axes point for a radar that looks left and one that looks right, and shows how to crop at a latitude and
  longitude.

### Changed

- The policy of [versioning.md](docs/versioning.md) is in force, and the package's classifier says Production/Stable.
- `stripmap.omegak` and `stripmap.rda` run wholly on the device: the float64 phases and interpolation positions that
  0.5 computed with NumPy on the host are split into one-axis factors (float64 on the host, reduced modulo one cycle)
  and small two-axis remainders computed where the transforms run (C++ kernels with OpenMP on `cpu`, CuPy kernels on
  `cuda`, one jitted program on `jax` and `tpu`, in float32 with exact phase ramps on GPUs and TPUs and in float64 on a
  CPU or for `dtype='float64'`). On 16384 by 4096 samples on 8 CPU cores omega-k takes 3.5 s instead of 145 s and RDA
  2.5 s instead of 69 s, and host memory peaks at 2.5 GB instead of 18.6 GB; on a workstation GPU (`cuda`) omega-k
  takes 0.38 s instead of 61 s and RDA 0.38 s instead of 32 s, and `jax` 0.72 and 0.68 s
  ([performance.md](docs/performance.md#omega-k-and-rda)). The images agree with 0.5's to float32 rounding: the energy
  of the difference is -122.2 to -126.0 dB of the image's on `cpu`, -122.5 to -126.1 dB on `cuda`, -127.5 to -133.0 dB
  on `jax` ([precision.md](docs/precision.md#omega-k-and-the-range-doppler-algorithm)).
- The default output of `form_image(..., algorithm='pfa')` changes beyond its scale (Fixed, below): its corrected image
  is now formed on a polar raster that reaches 8 samples past the band's edges, where the gates spread the edges of the
  band and of the aperture (0.5.0 cut them off), and with a displacement polynomial of the lowest degree from 3 to 7
  that places the carrier phase to 2e-4 rad (0.5.0 took a cubic, whose fit error turns the carrier: up to 0.7 degrees
  over the whole Panama picture, 28 degrees over a 230 m scene seen from 4 km). Measured against exact backprojection:
  Panama -33.67 to -33.68 dB, the phase statistic of its bright scatterers 4.32 to 4.23 degrees (the residual curvature
  sets both); the squinted Umbra North Dakota spotlight -32.69 to -32.80 dB (within its pulse train's unambiguous
  azimuth extent), its phase statistic 3.03 to 2.98 degrees; a simulated squinted scene seen from 2.5 km -26.3 to -40.0
  dB; a scatterer at the center of a collection of 580 pulses of 580 samples -44.7 to -70.9 dB. A scatterer just beyond
  a gate now leaves its sidelobes in the picture as exact backprojection has them (-48.9 dB of its peak against -49.5
  dB; 0.5.0 -52.7 dB). The quick look keeps 0.5.0's raster and polynomial.
- `io.read_nisar`'s reference points, and so the swath footprint it gives (`image_area`), lie at the beam center
  instead of zero Doppler (Fixed, below); `doppler=None` gives 0.5.0's. A dithered NISAR history resampled onto uniform
  pulses holds the band of one PRF about the beam's center, so a window of pulses about a target's zero Doppler, which
  the beam has passed, keeps less of its echoes than before: take windows about the beam (on 2026-12-12 at Rosamond, a
  window about zero Doppler gave the reflectors 1.0 m of spread along the track, one about the beam 0.06 m).
- The raw readers take the co-polarized channel by default. `io.read_sentinel1`, `form_sentinel1` and
  `io.sentinel1_bursts` read VV of a product with VV and VH (SDV, what Sentinel-1 acquires over most land), where
  0.5.0 took VH, the first file by name; of one with HH and HV they read HH, as before. `io.read_nisar`,
  `io.read_palsar` and `form_scansar` follow the same rule, which changes what they read where the transmitter is V.
  `polarization='VH'` gives 0.5.0's image.
- Sentinel-1 EW is supported, no longer experimental, on its bursts' agreement with ESA's SLCs: `form_sentinel1` and
  `io.read_sentinel1` read EW bursts without an `ExperimentalWarning`. No EW corner reflector has been measured, and
  Sentinel-1A EW seams at high latitude are still open ([sentinel1.md](docs/sentinel1.md#status-and-known-limits)).
  Wave mode stays experimental.
- The default plan of factorized backprojection is now looked up per device class (x86-64 and 64-bit ARM CPUs, Nvidia
  GPUs of compute capability 8.0, 8.9 and 9.0, TPU v5e and v6e; other devices take the common plan;
  [precision.md](docs/precision.md#the-default-plan)). In 1.0 every class takes 0.5's plan, a passband of 0.4 with 70
  dB filters, so the plan changes no image: a wider passband was faster on the record scenes at their grids but slower
  on other spotlights and grids (up to 1.6 times on `cuda`, 1.16 times on an x86-64 CPU). A minor release may give a
  class a faster plan where no record image loses more than 0.5 dB, with a changelog line
  ([versioning.md](docs/versioning.md#the-default-plan)); `pmax=0.4` keeps 0.5's plan in every 1.x release. A `pmax`
  that is neither `'auto'` nor a number between 0 and 1 raises `ValueError`.
- `window=` of `form_image`, `ImageFormer`, `ExactFormer`, `backproject`, `form_cphd` and `form_scansar` takes `True`
  or `False` (or 1 and 0) and raises a `TypeError` for anything else. `None` counted as `False` and every name as
  `True`, so images formed with `window='uniform'` or `'none'` have the Taylor window.
- `process_cphd(autofocus='auto')` is the default and means what `None` meant, `'quadratic'`; `None` raises a
  `ValueError`, since in the product `autofocus` is `None` where none was applied. `form_cphd(autofocus=)` takes
  `True` or `False` (or 1 and 0) and raises a `TypeError` for anything else; every name ran the autofocus, `'none'`
  too.
- `process_cphd` raises a `ValueError` for an `output` that ends in `.tif`, `.tiff`, `.png`, `.jpg` or `.jpeg`; it
  wrote a NITF file under that name.
- `patches.form_mosaic` and `patches.form_stripmap` take `backend='auto'` by default, as the other formers do, where
  0.5.0 took `'cpu'`.
- `sentinel1.beam_gain` and `sentinel1.range_gain` name their argument `polarization`, as the rest of the API does;
  `polarisation=` raises a `TypeError`.

### Deprecated

- `form_image(pfa_guard=)` has no effect any more and warns with a `FastSARDeprecationWarning`; 2.0 removes it. It was
  the margin that 0.3.0's polar-format program kept free of wrap-around, and since then set nothing but the image's
  scale.

### Removed

Every call that 0.5.0 deprecated; [migrating.md](docs/migrating.md#from-05-to-10) gives the line to write instead of
each.

- Options given by position to the functions whose options 0.5.0 made keyword-only (the readers after the path, the
  simulators, `autofocus`, `stripmap`, `burst`, `patches`, `quality.point_target`, `products.geocode_image`,
  `remap.amplitude_to_density`, `rgiqe.area_bounds`, `sentinel1.tops_beam` and `range_gain`): they raise `TypeError`.
- `troposphere=None` in every function that takes `troposphere`, and `troposphere=True` in `io.read_cphd`: they raise
  `ValueError` (`'auto'`, `'file'`, `'model'` or `False`).
- The (data, path) order of `tops.write_ground` and `tops.write_slc`; the path comes first.
- The key `seconds` of `form_scansar`'s result (`timing['total']`).
- Keywords beyond the grid's in `products.project` (`TypeError`).
- `ImageFormer(padded=)`, which served `patches.form_mosaic` alone (`TypeError`).
- The environment variable `FFBP_CPU_FLAGS` (`FASTSAR_CPU_FLAGS` replaced it in 0.5.0).
- 0.3.0's polar-format program, `FASTSAR_PFA_PROGRAM=jax`, with its variables `FASTSAR_PFA_CZT` and
  `FASTSAR_PFA_GATHER` and its C++ kernel. Polar format forms by its stages on every backend, as it has by default
  since 0.3.1; the variables are no longer read.

Also removed:

- `io.read_radarsat1` and `sim.write_radarsat1`: the reader has never run on a real RADARSAT-1 frame (none is open;
  0.5.0 marked it experimental). `io.read_collection`, and so `form_cphd` and `process_cphd`, refuse a RADARSAT-1 raw
  product with a `ValueError`.
- Python 3.10, whose end of life was October 2026: FastSAR needs Python 3.11 or later.

### Fixed

- `form_image(algorithm='pfa')` has backprojection's scale: a scatterer of amplitude a peaks at a times the window
  sum. Its pixels were a hundred to hundreds of thousands of times smaller, by a factor that followed the grid's size
  and spacing and `pfa_guard`, kept from the polar-format program of 0.3.0. The image is otherwise the same but for
  one real factor and the changes above. The quick look, `process_cphd` and the calibrated products never used that
  factor.
- `stack.interferogram`'s `displacement_per_radian` had the wrong sign: motion toward the radar came back as motion
  away from it. It is now -wavelength / (4 pi), so that the phase times it is the motion from the first collection to
  the second, positive toward the radar. The phase and the height's factor do not change by this
  ([stack.md](docs/stack.md)).
- `stack.interferogram(dem=)` looked up each pixel's height along the line of sight, in three steps. A raised point
  appears where its range and Doppler are the same, which at a squint is also to the side, so the wrong topographic
  phase was removed on squinted pairs; and three steps are too few on steep ground. In simulation, over hills of 60 m,
  0.57 rad rms stayed at 30 degrees of squint, and 1.68 of 1.74 rad at 43 degrees, where 0.04 rad is left now; at
  broadside it was right (0.02 rad). The phase now comes from the distances of each ground point to the two antennas.
  Pixels for which the DEM has no height are 0, with a warning that counts them. Form interferograms made with `dem=`
  again if the pair was seen at a squint or the ground is steep.
- `products.geolocate(height=)` stopped after ten steps of at most 100 m and returned the point it had reached without
  a word. At `height=0.0` that point was 398 m off on an Umbra scene 248 m above the ellipsoid and 443 and 800 m off
  on two Capella scenes above 1,100 m, and over sloping terrain it lay up to 320 m off the surface. Every point is now
  followed until it is on the surface to 2 mm. Where no point of the surface appears at the pixel (a height out of
  reach, no height in the DEM, the face of a vertical step) the result is NaN, with a warning that counts them. Beside
  a gap in a DEM the search looks every 12 m, and every 3 m where it has met a known height; a patch of known heights
  smaller than that can be missed. `geocode_image` lays out its map by the same search. It cut the map, to 68% of the
  image at 1,000 m above the plane, and now holds every point the image shows. Points that were reached within ten
  steps are unchanged.
- `products.locate(out, lat, lon)` without a height took 0 m above the ellipsoid, 279 m off on an Umbra scene at 265
  m. It now takes the image plane's point and so undoes `geolocate(out, i, j)`; `height=0.0` gives the old answer.
- `products.geolocate`, `locate` and `geocode_image` took the center of all the pulses read, after
  `form_cphd(aperture=)` too. They now take that of the pulses formed, as the SICD does: 0.6 to 1.1 m along the track
  for ground 200 m off the image plane.
- `products.geocode_image(looks=)` takes the look factors of multilooked data. Without them they are taken from the
  shapes, as before, which leaves them open beyond about the square root of the image's pixels: 40 looks of 1,037
  pixels were read as 41, up to 24 pixels off at the image's edge. A `FastSARWarning` now says so.
- The bandwidths and widths that spotlight products state (`Grid.Row` and `Grid.Col` `ImpRespBW` and `ImpRespWid`,
  `out['bandwidth']`). `process_cphd`'s ground-plane SICD wrote the widest extent of the whole spectrum over the tasked
  area, which a squint shears: on 18 spotlights the stated range resolution was more than 20% finer than the image's on
  seven, 31% at worst, and the azimuth bandwidth 2 to 7% too wide. `form_cphd` stated the slant plane's numbers on any
  axes, up to 28% too fine on track axes under squint. Both now state the band at the center of the aperture, as the
  SICD standard defines it and ICEYE states it, never finer than the image: where the spectrum is sheared the width
  stated is up to 25% wider than the image's on these files, and the new `out['impulse_width']` gives the image's own
  width (within 1% of a point's, measured on simulated points on real and simulated tracks). Stripmap and sliding
  spotlight products, pixels, spacings and calibration do not change.
- The SICD of an image formed from NISAR, PALSAR or ERS raw data stated no readable `CollectStart` and counted its
  times from midnight, and its SIDD repeated the start. Both now state the first pulse's time, and the SICD counts from
  it. The old files also placed points wrongly where the pulses read span less than about two seconds: up to 0.5 m for
  every 100 m of height above or below the image plane at 1 s of pulses, 6 m at 0.6 s and 2.5 km at 0.26 s (the worst
  of 20 times of day on simulated ERS, NISAR and PALSAR orbits; the length of the train decides, not the sensor).
  Points on the image plane were right, and from 2 s on, so for whole frames, the error is under 3 cm. The antenna's
  position read from `ARPPoly` was up to 3.4 m off from 4 s of pulses on, and up to thousands of kilometers for the
  shortest. Sentinel-1's were right.
- `products.write_sicd(path, img, template)` wrote what the template says of the vendor's pixels over FastSAR's: the
  `Radiometric` block (sigma zero 104 dB too high on an Umbra spotlight), the weighting, the valid area and the
  processing steps. They are left out now, the block with a `FastSARWarning`; `radiometric=` takes a calibration of
  the image, `'template'` keeps the template's block, and `None` leaves it out without the warning. Two errors of
  place are gone too: with a template that is a chip of a larger image the corners lay as far off as the chip lies
  from that image's first pixel (3.9 km in one case), and a range and zero-Doppler template (RGZERO), written as a
  plane, put the corners of a 5 km stripmap 1.7 m off. The file now states the place of the image's spectrum
  ([products.md](docs/products.md#sicd-output)). The pixels were right: write the files again.
- `meta['start']` is an ISO 8601 UTC time from every reader: the raw readers wrote `'2026-01-01T00:00:00 + 1.0 s'` or
  `'GPS 1.4e9 s'`, and `stack.baseline`'s `days` was `None` for their images.
- One former called from several threads at once gave wrong images without an error: `ImageFormer` on the `cpu`
  backend, whose calls shared its work buffers, and `ExactFormer` on `cuda`, whose calls shared its upload buffers.
  Calls of one former now take turns on every backend and give the images of calls made alone. `stage()` still runs
  beside a call.
- On a GPU, `ExactFormer` and polar format could return a wrong image without an error while another thread used the
  GPU, and could spoil that thread's image: their uploads did not wait for the work already queued on the same memory.
  With an `ImageFormer` in one thread and an `ExactFormer` in another, up to a fifth of the images came out wrong in a
  test. Mosaics and `form_scansar` had the same fault when called inside a CuPy stream of the caller's own
  (`with cupy.cuda.Stream():`). Copies now wait for that work, and memory is given up only when no copy uses it. Calls
  made one after another on CuPy's default stream were right, and their images do not change.
- A former made on one GPU and called while another was the current one read the wrong device's memory, and the
  process lost its GPU (`CUDA_ERROR_ILLEGAL_ADDRESS`). `ImageFormer`, `ExactFormer` and `tops.BurstFormer` now run on
  the GPU they were made on, a CuPy history on another GPU is copied over, and the tables FastSAR keeps between calls
  are kept per GPU ([platforms.md](docs/platforms.md#threads-and-processes)).
- `io.read_collection` raises a `TypeError` for a keyword that no reader takes, and names the nearest one; it dropped a
  misspelled keyword. A keyword of another format's reader is still dropped with a note.
- `stripmap.omegak`, `rda`, `focus_orbit`, `range_compress` and `backproject`, `burst.focus_burst` and `backproject`,
  and `patches.echoes_to_fx`, `form_stripmap` and `backproject` raise a `TypeError` for real-valued echoes, as
  `form_image` does; they took them as if the imaginary part were zero.
- ICEYE: `io.read_cphd` took every sample of a file for its band. ICEYE's band (FX1 to FX2) fills 63% of the samples
  in two dwells checked and 90% in three other collections, and the empty ones counted in the Taylor window, the
  resolution, the noise level and the calibration. On an X38 dwell the range sidelobes stood at -18 dB instead of -35
  dB, the SICD stated a band of 1.9 GHz instead of 1.2, and a 0 dBsm scatterer came out at -4.0 dBsm (now -0.06). The
  reader now takes the samples that hold the band where the stated band is narrower than the sample grid by 5% or more
  and the power falls at its edges, and says so in a note; `samples=(0, K)`, with the file's sample count K, reads
  them all. A file whose samples do not bear out such a statement is read whole, with a `DataWarning`
  ([real-data.md](docs/real-data.md#iceye-dwell-spotlight)). Form images of ICEYE's files again.
- `quality.point_target` on unweighted images, such as the default SICD of `process_cphd`: a point less than about 45
  dB above its clutter could come out up to five times too narrow in range, with its peak up to 3 dB off, because the
  clutter hid the edge of the band. Of the 40 brightest returns, 11 in a Capella spotlight and 37 in a squinted Umbra
  one had less than 0.8 of the width their band allows; now none and 2 do. On axes along the track of a squinted
  collection widths also came out up to 1.6 times too large: 8 of 32 returns were more than 10% off in an Umbra
  spotlight at 12 degrees of squint, now 1 of 31. A lone unweighted point sampled at 0.96 of its band was up to 10%
  off and is now within 1%; under a Taylor window it measures as before. A width that does not end inside the patch is
  NaN, where it could be negative.
- NISAR: `io.read_nisar` placed each pulse's reference point at zero Doppler, and `form_cphd`'s moving mode centers
  each pixel's processed azimuth band on it. NISAR's beam leads zero Doppler by about 1 kHz (JPL's RSLCs state 940 to
  980 Hz at Rosamond in 2026, half the PRF), so NISAR images were formed from the side of the beam, its center 5 dB
  down and its peak near the band's edge. The reader now puts the reference points at the beam center:
  `doppler='auto'` (the default) estimates the Doppler centroid from the echoes, by the correlation of neighboring
  pulses, NISAR's dithered pulse intervals resolving the PRF's ambiguity; `doppler=` also takes a frequency in Hz, or
  an RSLC or GCOV product for JPL's centroid, and `doppler=None` keeps zero Doppler. Echoes evenly timed give the
  centroid only within the PRF, and then the points stay at zero Doppler with a `DataWarning`.
- NISAR: the reader resampled dithered pulses onto uniform times by cubic splines, while the history, referenced to a
  range per pulse, turns from pulse to pulse at each scatterer's Doppler, about half the PRF: exact backprojection over
  JPL's band found the Rosamond reflectors 8.4 m wide along the track with the resample and 5.2 m without it, 6 dB
  brighter. The reader now takes the Doppler centroid out before it interpolates, with band-limited (kriging) weights
  from the 16 nearest pulses, and puts it back after (`doppler=None` keeps the splines). With both fixes, `form_cphd`'s
  images of the thirteen Rosamond reflectors of 2026-09-19 and 2026-12-12 gain 10.3 dB of peak and 17 to 18 dB of
  reflector-to-clutter ratio, their along-track width falls from 8.2 to 8.4 m to the band's 6.9 m, and formed over
  JPL's band and window they are 5.17 m wide with -17.0 and -17.1 dB sidelobes, as in JPL's RSLCs (5.17 and 5.19 m,
  -17.05 and -17.2 dB). The read and form of an 11,000-pulse window take 77 s instead of 160 s.
- Sentinel-1 stripmap (`read_sentinel1`, `form_cphd`): the reader takes ESA's SWST bias of the mission out of the
  echoes' delays and adds the range calibration found against surveyed reflectors (`sentinel1.echo_delay_correction`)
  in every mode, as it has done in IW and EW bursts since 0.4.0; up to 0.5.0 stripmap removed only the internal delay.
  ESA's current processing takes the bias out of stripmap too. On an S2 datatake of 2019-03-23 (IPF 2.91), 0.5.0's
  image lay 1.44 m nearer than ESA's SLC in slant range on both patches checked, and 1.0's lies 0.09 m nearer. Stripmap
  images move 1.09 m farther on Sentinel-1A (7.26 ns two way), so against SLCs that ESA made without the bias, such as
  the 2014 San Francisco datatake's (IPF 2.36), they now lie +1.00 and +1.16 m from ESA's where 0.5.0's lay -0.03 and
  -0.06 m. `range_calibration=False` gives 0.5.0's stripmap images. The look-alike writer (`sim.write_sentinel1`)
  delays stripmap echoes the same way.
- ALOS PALSAR FBD and FBS lines end in filling (34 and 24 samples of I = Q = 0), which was read as echo. In images it lay
  50 dB or more under the signal over most of the swath and up to 5 dB over it in the last 500 m of slant range, over dark
  ground. Quad-pol and ScanSAR data have no such filling: ScanSAR reads are unchanged, and in quad-pol a few samples
  clipped at the end of a line change, 58 dB or more under the signal over the whole read.
- ALOS PALSAR level 1.0 (`read_palsar`, `form_scansar`, `form_cphd`): each line's first sample is placed by its data
  window position, which JAXA's signal data record gives in whole nanoseconds, plus the whole pulse intervals before
  it. Up to 0.5.0 it was placed by the record's slant range to the first sample, which JAXA rounds to whole meters, so
  each ScanSAR beam's window lay up to half a meter of slant range off, by a different amount in each beam and wherever
  the window steps along the scene. On a WB2 scene of 2007-02-03 (ALPSRS054783450) beam 3 lay 1.04 m across the track
  from beam 2 where they overlap, and beam 2 0.81 m from beam 1; now every adjacent pair lies within 0.16 m. On two WB1
  scenes the largest pair offset across the track goes from 0.60 and 0.66 m to 0.19 and 0.23 m; the along-track offsets
  do not change. A stripmap scene, read through one window, moves by its one rounding: 0.07 m of slant range on an FBS
  scene of 2008.
- `form_sentinel1(grid='slc')` and `tops.zero_doppler_grid` with a DEM as `height`: the search for the ground at each
  pixel stopped after four steps. On a burst over the San Gabriel Mountains a fifth of the points lay more than 1 m
  off the terrain and 7% more than 10 m, 260 m at most. They are now followed to within 2 mm. A point keeps its
  pixel's range and Doppler, so the image hardly changes (0.013 rad rms where the point was more than 1 m off);
  positions taken from the grid do. Pixels for which the DEM has no height, where 0.5.0 took the height at the middle
  of the burst, and pixels that show the face of a vertical step are NaN in the grid and 0 in the image, with a
  warning that counts them.
- `form_scansar(height=dem)` formed the pixels for which the DEM has no height at 0 m and did not say so. With one
  tile of a DEM missing over ground 1,000 to 1,600 m high, that part of an ALOS PALSAR image lay 1.7 to 3 km from its
  place. These pixels are now NaN, with a warning that counts them. Many DEMs have no tiles over the sea:
  [migrating.md](docs/migrating.md#behavior-that-changes) has the line that keeps it.
- `io.gps_seconds` added 18 leap seconds whatever the date, 1 s too many from July 2015 to the end of 2016 and 2 s
  before. Sentinel-1 bursts of those years got a wrong burst ID (`meta['burst']['burst_id']`: 37% of them in 2016 and
  three quarters in 2014, in a simulation), and `form_sentinel1(annotation=)` found no burst in ESA's SLC. It now
  takes the leap seconds of the date, and raises a `ValueError` before 2012-07-01.
- The raw readers (`read_nisar`, `read_palsar`, `read_ers`, `read_sentinel1`) remove the standard atmosphere's delay
  of each pulse's reference point (mid swath, at the scene's height) from every range bin of the pulse, so a pixel at
  another range or height kept the difference from its own delay. The readers now record what they removed
  (`meta['troposphere']`), and the formers take each pixel's own delay instead: `backproject(troposphere=)` for each
  point (on cuda and jax for each block of up to 256 points at most 300 m from its center, 60 m of them in height,
  with its first-order change across the block, on the device), `form_cphd` for each mosaic patch at its center
  (`patches.form_mosaic(troposphere=)`), and `form_sentinel1` for each block of 256 pixels. On NISAR's Rosamond
  reflectors (2026-09-19) the per-pulse removal put them at -5.79, -5.97 and -5.37 m across the track with the
  reference at mid swath, at their 938 km and at 1,040 km (0.39 m of slant range apart); each pixel's delay puts them
  at -6.00 m for all three, 0.12 m of slant range from JPL's RSLC where the mid-swath reference left 0.24 m; on
  2026-12-12 +0.89 to +1.25 m of slant range become +1.267 m (JPL: +1.367 m). On a PALSAR FBS scene of Rosamond
  (2008-02-25) -4.11, -4.25 and -4.41 m of slant range for references 60 km apart become -4.235 m for all three.
  `form_scansar`'s 50 m power product still takes the delay of each burst's reference point.
- `rgiqe.Radiometry` kept an antenna pattern that the file points off the scene, as unverified, with a flat gain:
  predicted RNIIRS too high away from the reference point and an empty `'black'` area. Most Capella files of processors
  before 2.59 are such ([real-data.md](docs/real-data.md#the-antennas-pointing-in-the-older-files)). Where the data do
  not confirm such a pointing the model now has no trusted pattern (`pointing` is `None`): an `area` other than
  `'tasked'` raises a `ValueError` that says why. A flat gain that fits the clutter by chance no longer confirms one.
  No image changes, nor does the model of a file whose pointing the data confirm.
- `process_stack` with a channel given by its name (`channel='VV'`) and a grid formed a coherent pair without its
  common support and did not say so: a simulated pair with its apertures 30% apart came out at a coherence of 0.60,
  where the channel's index gave 1.00. `stack.geometry` now takes a channel as `read_cphd` does, and an error in the
  planning is raised. A pair of raw files, for which no support is planned, warns.
- The common support of a coherent pair is planned on the pulses `read_cphd` makes of a file, with the slots filled
  that the file leaves out of its pulse train; 0.5.0 numbered the file's own pulses. Two of 61 vendor files leave out
  4 and 9% of their train, and a simulated pair in which one file does (9%) came out at a coherence of 0.96 instead of
  1.00.
- The polarization of a CPHD channel is that of the `Channel/Parameters` block with its identifier; it was taken by
  the block's position. No file whose blocks are in another order than its channels is known.
- `backproject` on `cuda` and `jax` with points far apart: points that shared a block of 256 took phase errors from
  their float32 offsets, 8 degrees over 20 km at X band. A block now reaches 360 m from its center at 9.65 GHz, and
  farther at longer wavelengths, so that the phase is within about a degree of the `cpu` backend's. Grids of pixels up
  to 20 m apart keep their images bit for bit. A million points over 10 km take 0.8 to 0.9 s on a workstation GPU
  instead of 0.5 s. Form long lists of points hundreds of kilometers apart in parts: a million over 240 km at L band
  with `troposphere=` took 32 to 36 s and 18 GB of host memory.
- `ImageFormer` on a GPU that holds the history but not a block of the upload beside it (2.5 to 2.9 GB free for a
  history of 1 GB) streams the history, with the usual `MemoryWarning`, where the call ended with CuPy's
  `OutOfMemoryError`.
- `process_cphd` and `process_stack` on `jax` work in a process with `jax_enable_x64` on, where they raised a
  `TypeError`.
- `quicklook(backend='auto')` chooses by cost. It takes the path that ends the quick look soonest, by a model of each
  path's seconds fitted to measured quick looks ([performance.md](docs/performance.md#quick-look)). The model counts
  the cut's samples, and for a time-of-arrival file also the samples of the whole vectors its read transforms. A
  process that has not started the GPU also pays the device's start: 0.37 s on the workstation measured, 0.27 s where
  CuPy is already imported. Each look is chosen by itself: a look that the host forms faster than the GPU with its
  start stays on the host, as do repeated looks of that cut until the GPU has started. 0.5.0 kept a process's first
  quick look on the host below 1e8 samples, and every later one too while the GPU had not started (its known issue). On
  the measured cuts, the model took the faster path in all 42 cases against 36 for the rule of 0.5.0, whose worst miss
  cost 0.36 s. On an A100, H100 or L4 the model takes the constants fitted on that GPU's cloud machine, with the host's
  terms scaled to the quick look's threads. `form_image(algorithm='pfa', backend='auto')` uses the same model.
- `precision='float16'` no longer checks each image for non-finite pixels on the host (the known issue of 0.5.0). The
  cuda former's own check on the device stands, and the jax and tpu backends check their image's parts on the device
  before they come to the host. The float32 fallback works as before, and the images are bit for bit those of 0.5.0. On
  the 107-megapixel Panama image a cuda float16 call took 0.62 s instead of 0.74 s on a workstation's GPU. In the 0.5.0
  records the host check was about 20% of the call on an H100, 11% on an A100 and 5% on an L4.
- The `tpu` backend's memory limit ([platforms.md](docs/platforms.md)) is checked when `ImageFormer(backend='tpu')` is
  built, and so in `form_image`, `form_cphd` and `process_cphd` on that backend: where the history does not fit, the
  documented `MemoryError` comes before a program is compiled or anything is uploaded. 0.5.0 raised it only once the
  upload or the formation had run the device out of memory. A history that passes the check and still runs the device
  out of memory raises the same error there, as before. The docs now state the limit as the check gives it, a range set
  by the grid: about 23 to 29 GB of planes on a v6e and 7.5 to 12.5 GB on a v5e (0.5.0 said about 22 and 9 GB).
- `ImageFormer(backend='tpu')` on histories near that limit. A cut of a 2025 Capella spotlight (75,440 pulses of 29,162
  samples, 17.6 GB of planes) passed the check on a TPU v6e and then ran the device out of memory at 1,024 pixels: the
  check counted 1.2 times the float32 planes, while the first level held them padded to the blocks of its pulse filter,
  35 GB. The device now holds the rows up to the last pulse's block (20.3 GB there), the check counts the program's own
  need from that layout, within -1% and +6% of XLA's count, and at most three blocks of each plane are on their way to
  the device at once. At 4,096 pixels the same cut did not compile within the v6e's vector memory; the level kernel's
  row is now cut into segments there, with a `MemoryWarning` that says so. Images that formed before are unchanged.
- `ImageFormer(backend='tpu')` with an explicit `pmax` raised an `AssertionError` while it was built for some plans: on
  the Umbra Iowa collection at `pmax=0.7` and `0.75`, on a TPU v5e and a v6e. Where the first columns of a level's
  decimation matrix are empty, the row's left padding came out too small. The padding now comes from each column's own
  first and last rows; every plan that worked before gets the same layout. A filter too long for the kernel's two
  column blocks now raises a `ValueError` that says so (none of the plans `pmax` 0.3 to 0.85 give does).
- `python -m fastsar.doctor --install` no longer installs a second CuPy where the GPU is hidden
  (`CUDA_VISIBLE_DEVICES=`) under a CUDA 13 driver; the doctor says that the GPU is hidden. The `cuda` warning that
  `nvcc` was not found is a `FastSARWarning`, as [versioning.md](docs/versioning.md#warnings) promises. `sim.simulate`
  without finufft, `products.write_sicd` given a bare array and `products.multilook` with fewer than one look or more
  looks than pixels say what is wrong.
- Documentation: the checks against vendors' own products that predated 0.4.0 were measured again
  ([real-data.md](docs/real-data.md)). Corrected there: on Umbra's GEC of Panama FastSAR's image lands within 4 mm at
  the scene's height (the 6.98 m published before came from a check that placed the surface 5.3 m too low); some of
  Capella's images keep the troposphere delay the file states and some have it removed, where the docs had given one
  rule for all; PALSAR stripmaps are accurate along the track to about 2.5 m across the mission; and JAXA's image of
  the WB2 scene ALPSRS056383650 correlates with FastSAR's in all 51 of its textured tiles once it is read in the
  southern hemisphere (0.5.0 said in none). precision.md no longer says that the default images of `cuda` and `cpu`
  always agree to rounding (Known limits, below). The Sentinel-1 packets' own orbit records agree with ESA's precise
  orbit to 1.45 m rms, 2.46 m at most, on the 2014 datatake. getting-started.md and `examples/form_umbra.py` form an
  Umbra image with `troposphere=False`, without which it lies 10 to 12 pixels nearer the radar than Umbra's own.
  stack.md says that ground below a grid's plane appears away from the radar by its depth times the tangent of the
  grazing angle (0.5.0 said toward it, and divided).

### Known limits

- Capella files of processors before 2.59: most spotlights and sliding spotlights state an antenna pointing off the
  scene. Images, SICD and SIDD of the tasked area do not use it. Quality areas (`area` other than `'tasked'`) raise a
  `ValueError`, and a predicted RNIIRS holds at the scene reference point only
  ([product-options.md](docs/product-options.md#limitations)).
- The check of a file's antenna pointing against its data often cannot tell. Of 14 newer Capella spotlights, whose
  stated pointing is right, 7 passed it, 6 were left without a trusted pattern, and so with the tasked area only, and 1
  was kept as unverified. 0.5.0 did the same.
- Polar format over open sea with bright ships cuts the sidelobes that come from beyond a tile's margin: -47 dB from
  exact backprojection on an Umbra scene, short of the interferometric grade. The default factorized backprojection
  gives -63 dB on the same grid, and -58 to -62 dB over the scene's grids in float32
  ([precision.md](docs/precision.md#polar-format-with-subimages)).
- On small grids (1,024 to 2,048 pixels) the default images of `cuda` and `cpu` differ by -56 to -62 dB, about the
  former's own error, because `cuda` gates the history in range. With `range_gate=True` on both they agree to -90 dB or
  better ([precision.md](docs/precision.md#the-backends-against-each-other)). 0.5.0 did the same.
- `stripmap.focus_orbit` needs evenly spaced pulses, which some 2024 Capella stripmaps do not have: -43 dB on one, with
  the warning; resampled to even times it reaches -61 dB or better ([stripmap-burst.md](docs/stripmap-burst.md) has the
  lines).
- An image has one center of aperture for all its pixels. On strips and sliding spotlights of 16 to 19 s, points off
  the image plane near the ends are placed 0.5 to 0.9 m off along the track per 100 m of height
  ([products.md](docs/products.md#geolocation-and-terrain-correction)). 0.5.0 did the same.
- Capella does not state whether an image was made with the troposphere delay removed, and its images differ. The
  default removes it, which leaves an offset of 2 to 8 m from the images that keep it
  ([real-data.md](docs/real-data.md#capellas-images-and-the-stated-delay)).
- Sigma zero of an ICEYE dwell came out 1.9 dB under that of ICEYE's own SICD. The difference is not explained
  ([real-data.md](docs/real-data.md#iceye-dwell-spotlight)).
- ALOS PALSAR stripmaps lie up to about 2.5 m from the survey along the track, by the scene's date.
- ALOS PALSAR images keep interference at the carrier, 1270 MHz, where a scene has it, as in 0.5.0: over weakly scattering
  ground of southern California the default HV image is about 3 dB too bright, 5 dB at most (HH: 1.4 and 3 dB), and its
  coherence with JAXA's image falls to 0.66 (HH: 0.83), against 0.89 to 0.95 on other scenes. A `DataWarning` says when a
  product has it, and `carrier_notch=True` cuts it out ([real-data.md](docs/real-data.md#alos-palsar-level-10)).
- `quicklook(backend='auto')` counts samples, not the picture's pixels, so near the size where the host and the GPU
  take the same time it can take the slower one.
- Long processes with JAX on a Blackwell GPU: on a workstation with an RTX PRO 6000 Blackwell (driver 595.71.05, JAX
  0.11.2), a process that ran the tests of the `jax` and `cuda` backends one after another met a GPU memory fault
  inside a JAX program after 26 to 34 minutes, and every later GPU call of that process failed with an error
  (`CUDA_ERROR_ILLEGAL_ADDRESS`). A new process works, no image was wrong without an error in the runs that compared
  them, and an L4, an A100 and an H100 have not met it. The cause is not known.
  [platforms.md](docs/platforms.md#supported) says which calls use JAX without being asked.
- With `CUPY_CUDA_PER_THREAD_DEFAULT_STREAM=1` mosaics on `cuda` can be wrong: make such calls inside
  `with cupy.cuda.Stream():` ([platforms.md](docs/platforms.md#threads-and-processes)).
- NaN values are not handled everywhere. One NaN pixel makes the whole picture of `remap.nrl` (the default remap) and
  `remap.log` black. On `jax`, `backproject` blanks the 256 points around a NaN height, and a void coded as -9999
  degrades its neighbors.
- The `tpu` backend holds the whole phase history on the device and raises `MemoryError` beyond the limit above; the
  `cuda`, `jax` and `cpu` backends stream it. Sentinel-1 bursts have no `jax` or `tpu` former and ScanSAR none on a
  TPU. All three are planned for 1.1.
- Experimental, outside the promise of 1.x and with an `ExperimentalWarning`: ERS-1/2 raw data, time-of-arrival CPHD,
  CPHD 0.3, Sentinel-1 wave mode and the Metal backend. None of them has been checked against a producer's own product.

## [0.5.0] - 2026-12-19

FastSAR 0.5.0 is the candidate for the public API of 1.0. It draws the line around what is public, writes down what
each kind of release may change ([docs/versioning.md](docs/versioning.md)), and settles the names and signatures
that 1.0 will keep. Every call of 0.4 that this changes still works in 0.5.x and warns with a
`FastSARDeprecationWarning` that names what to write instead; 1.0.0 removes those shims. Features that have not been
checked against a vendor's own product on real files now warn with an `ExperimentalWarning` on first use. The docs
gain pages for getting started, platforms and migrating from 0.4, and CI now runs every example and every Python
block of the docs, and the suite on macOS and on Python 3.14.

The README and the docs carry the 0.5.0 release records: the three Umbra collections and the five Capella
collections on the six devices, re-recorded at the tag. Every image is bit for bit that of the 0.4.1 records except
those of the 2025 Capella stripmap, whose file leaves out 858 slots of its pulse train that the reader now fills
(its region errors are within 0.015 dB of 0.4.1's). Float16 on the `cuda` backend is slower (Known issues below);
single images on the TPUs are 10 to 25% faster, the host's work before a formation now running on all cores; the
other times are 0.4.1's within the differences between instances.

### Added

- `docs/versioning.md`: semantic versioning from 1.0.0, what the promise covers and what it does not, how a
  deprecation works (it warns through at least two minor releases and goes only in a major one), what
  "experimental" means, and the warning classes; `docs/migrating.md` lists the changes of 0.5.0 with the line to
  write instead of each.
- Warning classes, exported at the top level: `FastSARWarning`, the base of every warning FastSAR raises at run
  time (a `UserWarning`, so filters on `UserWarning` still apply); `DataWarning`, for an input file that departs
  from its format and that the reader works around; `ExperimentalWarning`; and `FastSARDeprecationWarning`, a
  `DeprecationWarning` raised at the line of the caller's code, so that scripts and notebooks show it.
  `MemoryWarning` and `TerrainWarning` (now also `fastsar.TerrainWarning`) are `FastSARWarning`s. Filter by class:
  the messages may change.
- Every public module has an `__all__`, and `docs/api.md` names every name in them with its signature.
  `io.SICDMetadata` and `sidd.SIDDMetadata` name the types of the SICD and SIDD metadata the readers and writers
  return, and `io.ERS_CHIRP_RATE` the ERS reader's default chirp rate (before, the docs pointed into private
  modules for all three).
- `form_scansar`'s result has `timing` (seconds; `total`), as the other products have.
- `FASTSAR_CPU_FLAGS`, the compiler flags of the CPU kernels, in place of `FFBP_CPU_FLAGS`.
- The test suite checks the public API against a committed snapshot of every name, signature and result key, and
  every signature in `docs/api.md` against the code.
- Every Python block of the README and the docs runs in CI on small simulated files (`tests/test_docs.py`), and so
  does every script in `examples/`, in its `--simulate` mode (`tests/test_examples.py`, and from the installed
  wheel in the packaging job).
- Examples: `sicd_sidd.py` (a SICD and a SIDD with the options of product-options.md), `stack_pair.py` (a pair's
  coherence and interferogram, a stack's average), `sentinel1_iw.py` (Sentinel-1 IW Level-0 to a GeoTIFF and a
  SICD), `palsar_scansar.py` (ALOS PALSAR ScanSAR to a map GeoTIFF) and `nisar_l0b.py` (NISAR L0B to a SICD and a
  GeoTIFF, with known points measured). Every example takes `--simulate`, which writes a small look-alike input
  first (`examples/_simulate.py`).
- Docs: [platforms](docs/platforms.md) (what is supported, experimental and out, and how each is tested),
  [getting started](docs/getting-started.md) and [migrating from 0.4 to 0.5](docs/migrating.md).
- CI: the CPU suite on macOS with Apple silicon (the modules in groups, one process each, to fit the runner's
  7 GB), and on Python 3.14. A weekly workflow runs the examples on real open collections once it is switched on.

- `fastsar.backproject(receive=)`: with a raw reader's `meta['receive']`, each pixel's receiver is taken where the
  platform is when that pixel's echo arrives. The NISAR, ALOS PALSAR, ERS and RADARSAT-1 readers now give
  `meta['receive']`, as the Sentinel-1 reader already did, and `patches.form_mosaic(receive=)` takes it per patch.
- `form_scansar` returns `timing` (the seconds of each stage) and the `backend` it ran on.

### Changed

- `form_scansar` is fast on GPUs as well as CPUs. It used to be slower on an Nvidia L4 than on 16 CPU
  threads (811 to 874 s against 756 to 781 s for a WB1 scene), and JAX compiled again for nearly every burst. A
  burst's range looks are now formed in one pass, the range profiles stay on the device, the map's positions are
  computed once, and the next bursts are read while one forms. On a GPU (`cuda`, and `jax` on a GPU) the map's
  rows are computed while the bursts form, with only the height function on the host, and the beams are combined
  on the device: with the host held to four cores the 2008 WB1 scene (357 bursts, 50 m pixels) takes 17 s with
  `backend='cuda'` on our workstation's GPU, against 34 s at the 0.5.0 candidate, whose L4 time (46 s against
  88 s on a c4d-highmem-16) was mostly those two host stages. On the same machine it takes 69 s with `'jax'` and
  141 s on 16 CPU threads; the code of 0.4.0 and 0.4.1 took 917 s on 12 CPU threads of the same machine. JAX
  compiles a few programs per scene, whatever the number of bursts. Mosaics differ from 0.4.1's by -59 dB
  (single-precision kernels, and the receiver fix below).
- The package's classifier says Beta (`Development Status :: 4 - Beta`), for the API candidate; 1.0.0 will say
  Production/Stable.
- The environment variables are in two groups (`docs/performance.md`). The stable ones, which 1.0 keeps, choose the
  compiler and the kernels, the caches, the threads and the memory budgets. The tuning switches that choose between
  ways of computing the same image (`FASTSAR_FINAL`, `FASTSAR_WEIGHT_TERMS`, `FASTSAR_WEIGHT_GRAD`,
  `FASTSAR_SHARED_PROFILES`, `FASTSAR_COMPILE_PATCHES`, `FASTSAR_PULSE_SLACK`, `FASTSAR_PINNED`,
  `FASTSAR_RESAMPLE_JAX`, `FASTSAR_REMAP_JAX`) are internal, with the tests' and the kernels' own, and may change or
  go in any release.
- Options are keyword-only wherever a function took four or more of them by position: the readers
  (`io.read_cphd` after `sicd`, `read_nisar`, `read_palsar`, `read_ers`, `read_radarsat1`, `read_sentinel1`), the
  `sim` writers after `heading`, `products.geocode_image`, `autofocus.pga` and `autofocus.autofocus`, the
  simulators and focusers of `stripmap`, `burst` and `patches`, `quality.point_target` after `d_rg`,
  `remap.amplitude_to_density`, `rgiqe.area_bounds`, `sentinel1.tops_beam` and `sentinel1.range_gain`. Values given
  by position still work, with a deprecation warning.
- `troposphere` takes the same values everywhere: `'auto'` (the default in the CPHD functions and
  `form_sentinel1`: what each did by default before), `'file'` (the delay the CPHD file gives), `'model'` (a
  standard atmosphere's) and `False` (none). `None`, which meant the default in the CPHD functions and
  `form_sentinel1` but no correction in the raw-data readers, and `True` in `io.read_cphd` still work, with a
  deprecation warning. Images are unchanged.
- `tops.write_ground` and `tops.write_slc` take the path first, as the other writers do; the former order still
  works, with a deprecation warning. Both now accept a `pathlib.Path`.
- `backend='auto'` no longer chooses Metal on a Mac: `ExactFormer(backend='metal')` asks for it, and it is
  experimental.
- `form_sentinel1`, `tops.BurstFormer` and `tops.slc_burst` refuse the `jax` and `tpu` backends with an error that
  says so: Sentinel-1 bursts have no JAX former in this release (one is planned for 1.1). `backend='auto'` on a TPU
  host forms on its CPU.
- `form_scansar` refuses `backend='tpu'`, and `backend='jax'` where JAX's device is a TPU, before reading anything.
  On a TPU v6e JAX's program took 918 s for a WB1 scene that 16 CPU threads form in 88 s; a ScanSAR kernel for the
  TPU is planned for 1.1. `backend='auto'` on a TPU host forms on its CPU, and `jax` on a GPU is unchanged.
- The warnings about an input file (a band off its sample grid, a grid wider than the band its samples hold, a
  delay window wider than the frequency spacing allows, a Capella moving beam of processor 3.10 to 3.15, an ERS-2
  Doppler centroid that may lie beyond half a PRF, an ERS orbit far from the pulses, a per-vector parameter's size
  written in bytes) are `DataWarning`s, and every warning points at the line of the caller's code.
- Experimental features warn with an `ExperimentalWarning` the first time a process uses them: reading ERS raw data,
  RADARSAT-1 raw data, time-of-arrival CPHD files and CPHD 0.3 files, Sentinel-1 EW bursts, Sentinel-1 wave-mode
  Level-0 data (ESA distributes no wave Level-0 product, so none could be compared with ESA's WV SLC), and the Metal
  backend.
- Parameters meant for FastSAR's own calls left the public signatures: `form_cphd`'s `_plan` and the `_cuda` and
  `_jax` keywords of `planes.deramp`, `to_slant`, `to_ground`, `regrid`, `weighting.sva` and `moving.baseband`.
- Names a module leaves out of its `__all__` are internal even without an underscore: among them the Sentinel-1
  packet decoder, its Huffman and BAQ tables and most of its constants, the `sim` helpers for repeat-pass scenes,
  the steps of `patches.form_mosaic`, and the thresholds of `quick`'s `backend='auto'`.
- `io.read_sentinel1`'s docstring said `pulses=(first, last)`; like every pulse range in FastSAR it is
  `(first, last + 1)`.
- `examples/form_umbra.py` prints the amplitude correlation of its image with the vendor's and saves the image in
  the SICD's layout (rows, columns).
- The test suite's memory limit works on macOS, where a process's peak memory cannot be reset.

- The host's work before an in-memory formation on the `jax`, `tpu` and `cpu` backends (the scan for NaN and inf, the
  window, and on JAX devices the peak and the scaled planes) runs on all cores instead of one, with the same values
  bit for bit. On 20,000 pulses of a 2026 Capella spotlight at the release checks' grid the `jax` former on a
  workstation GPU took 12.7 s at `float32` and 11.9 s at `float16`, and now 4.0 and 3.2 s.

### Deprecated

Each still works through 0.x, with a `FastSARDeprecationWarning`, and stops working in 1.0.0:

- options given by position to the functions listed under Changed;
- `troposphere=None` everywhere, and `troposphere=True` in `io.read_cphd`;
- `tops.write_ground(out, path)` and `tops.write_slc(result, path)`;
- the key `seconds` of `form_scansar`'s result;
- keywords beyond the grid's six in `products.project`, which 0.4 ignored;
- `ImageFormer(padded=)`, which only `patches.form_mosaic` can fill;
- the environment variable `FFBP_CPU_FLAGS`, and `FASTSAR_PFA_PROGRAM=jax`, the polar-format program of 0.3.0.

### Fixed

- `backend='auto'` on a Cloud TPU VM where the caller has put JAX on its CPU (`jax.default_device`): it took the
  TPU, whose programs then ran on the CPU device and failed ("Only interpret mode is supported on CPU backend").
  `'auto'` now takes the TPU only while JAX's default device, if one is set, is a TPU; `available_backends()` still
  lists the TPU, and `backend='tpu'` asked for by name is taken as before.
- CPHD files that leave out vectors of their pulse train. Where the transmit times step by two or more pulse
  intervals, `read_cphd` now puts an empty pulse in each missing slot, so that the pulses are evenly spaced in time
  as factorized backprojection and polar format take them, and says so in a note; `meta['vectors']` gives the file's
  vector of each row. Exact backprojection gives the same image as before. A 2026 Capella spotlight (C13,
  2026-01-05) leaves out 7,776 slots of 88,133: on the grid of the release checks, factorized backprojection came
  -45.7 dB from exact backprojection and polar format -10.6 dB, and now -64.1 dB and -39.1 dB. This was the known
  issue listed under 0.1.8 (-42.6 dB then).
- Quality areas of `process_cphd` (`area` other than `'tasked'`) on files whose stated delay window (TOA1 to TOA2)
  is not where their samples are. ICEYE's files state 0 to 2,809 m from the scene reference point, which left the
  near half of the scene outside the area, and the 2022 Capella dynamic stripmap states 4.1 to 7.1 km beyond it, which
  left the whole scene outside. Such a window is now taken as wide, about the reference point, within the slant
  range the samples hold, with a note; windows about the reference point (Umbra's files, Capella's spotlights) are
  used as before.
- ICEYE files are now read with the modeled troposphere delay by default, with a note. Their files state none,
  while ICEYE's own images include it, so FastSAR's images lay about 6 m from ICEYE's in ground range unless
  `troposphere='model'` was given. `troposphere=False` keeps the delay. Files of other producers that state no
  delay are read as before.
- SICD files whose image has pixels left empty (beyond the slant range a file's samples hold, as on the 2022 Capella
  dynamic stripmap, or outside a quality area) now state the part with data as their `ValidData` polygon.
- `quicklook(backend='auto')` on a time-of-arrival file now counts the whole vectors its read transforms, so a
  quick look that the GPU forms faster is formed there (a 1,024-pixel quick look stayed on the host of an L4
  instance: 2.5 s against 0.34 s on the GPU).
- `backend='auto'` no longer fails on short cuts of wide-band collections, whose plan the `cuda` former's final
  stage cannot hold in the GPU's shared memory: the image is formed on the `cpu` backend, with a note.
  `backend='cuda'` still refuses such a plan and names the other backends.
- The warning for Capella stripmaps and sliding spotlights whose phase histories do not agree with their geometry
  now covers processor 3.10 to 3.19, not 3.10 to 3.15: the one sliding spotlight of 3.16 in the open archive (2026)
  is as smeared as those of 3.15 (its brightest returns 3.2 times as long along the track as in Capella's image),
  while the three stripmaps of 3.0 focus as Capella's do. The open archive holds no moving beam of 3.17 to 3.19.
- A `float16` image that overflows the half range is formed again at `float32` on the same backend, with a note.
  The `cuda` former raised an error there, and the `jax` and `tpu` formers returned an image with non-finite pixels.
- The `jax` former raised `MemoryError` on a phase history whose planes and one first-level child did not fit in
  device memory: Capella spotlights of 17 to 25 GB of planes on a 24 GB L4, where JAX may use 17.7 GB. It now
  streams such a history from host memory through the first level, as the `cuda` former does, with a
  `MemoryWarning`: blocks of pulses go to the device once per pass, every first-level child filters each pulse once,
  and as many children as fit share a pass (all 64 at the release checks' grid, in about 3.5 GB of the device). The
  two spotlights' images come out 14 and 22 s after the history is in memory on a workstation GPU held to the L4's
  limit, -63.5 and -63.3 dB from exact backprojection at `float32` and -61.0 and -60.6 dB at `float16`, as the
  in-memory former's on an 80 GB A100. A history that fits is formed in memory as before, with the same image.
  `MemoryError` remains where one block of pulses and one first-level child do not fit. The model of what the
  in-memory program needs (`former.memory()` on the `jax` backend) now counts the temporaries XLA gives it, about
  as much again as the planes. The `tpu` backend still holds the whole history (up to about 22 GB of planes on a v6e
  and 9 GB on a v5e, a `MemoryError` beyond); streaming there is planned for 1.1.
- Images formed from raw data (NISAR, ALOS PALSAR stripmap and ScanSAR, ERS, RADARSAT-1) no longer place targets
  away from mid swath slightly along the track. The readers took the receiver's position at the echo time of mid
  swath, which put a target at range r about v (r_mid - r) / c from its place: up to 2.9 m on NISAR, 0.3 to 0.5 m
  at the edges of PALSAR, ERS and RADARSAT-1 swaths. `form_cphd` now takes the receiver at each patch's own echo
  time and `form_scansar` at each pixel's; with `fastsar.backproject`, pass `receive=meta['receive']`. Images of
  CPHD files do not change.
- ALOS PALSAR images (stripmap and ScanSAR) lay about 3 m behind their true place along the track: the reader
  timed each echo one pulse interval early. Surveyed corner reflectors at Rosamond now lie within 0.15 m of their
  places along the track in an FBD and an FBS scene, where they lay 3.0 m behind.
- `read_sentinel1` reads the polarization of a measurement file whose name is not in ESA's pattern from the file's
  own packets, where it gave `'?'` and `products.sicd_meta` then failed on the image.
- `products.read_dem` no longer triggers affine's `PendingDeprecationWarning`.
- Writing a SICD with a Hamming or uniform window (`tops.write_slc`, `products.sicd_meta`) took seconds to tens of
  seconds: the window's 3 dB width was integrated numerically over 82 million points. It now comes from the closed
  form, with the same values; a Sentinel-1 burst's SICD writes in a tenth of a second.

### Known issues

- The first quick look of a process can stay on the host where the GPU would be faster. With `backend='auto'`,
  `quicklook` forms a process's first cut on the CPU below 1e8 samples (`quick.AUTO_CUDA_FIRST_SAMPLES`), so that a
  small cut does not wait for CuPy to load. Small cuts of time-of-arrival files fall below that: in the release
  checks, a 1,024-pixel quick look of a 10,000-pulse cut of a Capella spotlight rewritten as TOA took 0.24 to 0.26 s
  on the host of an L4 instance, against 0.09 s with `backend='cuda'`. Pass `backend='cuda'` for such cuts. A fix
  is planned for 1.0.
- The `tpu` backend holds the whole phase history in device memory: up to about 22 GB of float32 planes on a TPU
  v6e and 9 GB on a v5e. A larger history raises `MemoryError`; the two Capella spotlights of the release checks
  that did (50 and 52 GB of planes) form on the `cuda`, `jax` and `cpu` backends, which stream. Streaming on the
  `tpu` backend is planned for 1.1.
- `precision='float16'` on the `cuda` backend (`ImageFormer`, `form_image`) is slower than in 0.4.1. Each image
  is checked for non-finite pixels on the host, for the float32 fallback above, although the cuda former already
  makes that check on the device. In the release records this pass adds 0.09 to 0.21 s per image: 5% on the L4,
  18 to 19% on the A100 and 23 to 27% on the H100. On the A100 and the H100, float16 is now slower than float32
  (Panama: 1.30 against 1.17 s and 0.70 against 0.61 s). The images are bit for bit those of 0.4.1. The check
  moves to the device in 1.0.

### Migrating from 0.4

```text
io.read_cphd(path, None, 0, True)              ->  io.read_cphd(path, channel=0, meta=True)
sim.write_cphd(p, col, S, lat, lon, h, 30.0, 200.0)  ->  sim.write_cphd(p, col, S, lat, lon, h, 30.0, speed=200.0)
form_cphd(path, troposphere=None)              ->  form_cphd(path)               # or troposphere='auto'
io.read_sentinel1(path, troposphere=None)      ->  io.read_sentinel1(path, troposphere=False)
io.read_cphd(path, troposphere=True)           ->  io.read_cphd(path, troposphere='file')
tops.write_ground(out, 'scene')                ->  tops.write_ground('scene', out)
tops.write_slc(slcs[0], 'burst')               ->  tops.write_slc('burst', slcs[0])
form_scansar(path)['seconds']                  ->  form_scansar(path)['timing']['total']
ExactFormer(...) on a Mac, using Metal         ->  ExactFormer(..., backend='metal')
FFBP_CPU_FLAGS='-O3 -march=native'             ->  FASTSAR_CPU_FLAGS='-O3 -march=native'
```

To find the calls to change, run a script or the tests with `-W error::DeprecationWarning`.
[docs/migrating.md](docs/migrating.md) lists every change.


## [0.4.1] - 2026-12-14

FastSAR 0.4.1 reads the CPHD files of Capella's older processor, versions 2.45 to 2.58, on the frequency grid their
samples hold. Every release through 0.4.0 imaged these files compressed in range by a sixth about the scene
reference point, and smeared the returns of their stripmaps and sliding spotlights along the track. It also
compresses ERS echoes at a corrected chirp rate and warns when ERS-2 data needs its Doppler centroid given.
`process_cphd` now places a vendor SICD's azimuth band right when only part of a stripmap or sliding spotlight is
read, and no longer centers a moving beam's band on an antenna boresight that the file states one PRF away.
Sentinel-1 IW is no longer experimental: its images now have corner-reflector checks on held-out datatakes beside
their agreement with ESA's SLCs. Sentinel-1 EW stays experimental.

The README and the docs carry the 0.4.1 release records: the three Umbra collections and the five Capella
collections on the six devices, re-recorded at the tag. Every image is bit for bit that of the 0.4.0 records, and
the times are 0.4.0's within the differences between instances.

### Fixed

- Older Capella CPHD files (Capella's processor 2.45 to 2.58, whose per-vector records are 280 bytes; in the open
  archive, collections of 2021 to mid-2024) were imaged compressed in range by 1/6 about the scene reference point
  in every release through 0.4.0. These files state a sample grid as wide as the receiver's sample rate, 6/5 of the
  band, with SC0 a tenth of the band below FX1, while their samples hold the band FX1 to FX2 spread over all of
  them. Read as stated, every scatterer was placed at 5/6 of its range distance from the scene reference point:
  414 m off at 2.6 km across the track on a 2023 stripmap, against Capella's own SICD of it. On stripmaps and
  sliding spotlights, whose reference point moves in range, the returns were also smeared along the track.
  `read_cphd` now measures whether the samples' power ends at the stated band edges (on the samples of 16 to 64
  pulses, and only for a file whose stated band sits centered in a grid 5% or more wider than it); where it does
  not, a Capella file is read with the band over all samples (SC0 = FX1, SCSS = (FX2 - FX1) / (K - 1)), with a
  warning that gives the stated grid and the measured edges (`io.band_over_samples`). `quicklook`, `stack.geometry`
  and the RGIQE noise measure take the same grid. Against Capella's SICDs of a stripmap, a spotlight and a sliding
  spotlight, the range scale that matches FastSAR's image to the vendor's is now 1.0000, 1.0002 and 1.0000 (0.8344,
  0.8346 and 0.8335 before), the remaining offsets are the same across each scene (0.4 m, 1.3 to 1.9 m and 4.0 to
  4.2 m), and the twelve brightest returns of the 2024 sliding spotlight are 0.35 to 0.65 m long along the track
  (Capella's image of the same cut: 0.35 to 0.85 m; 0.4.0: 0.35 to 4.6 m). Capella's later files (264-byte
  records, processor 2.59 on) state SC0 = FX1 and a grid as wide as the band, and are read as before, as are
  Umbra's and ICEYE's; no collection of the release records is an older Capella file.
- Correction to the notes of 0.3.0. Its Known issues said that the brightest returns of a Capella sliding
  spotlight of 2024 over Yerevan "are 0.5 to 8.5 m long along the track in any image formed from the whole
  aperture", and its Fixed entry on the azimuth band of `process_cphd` called them specular and 0.5 to 5.4 m long.
  Both described the defect above, not the scene: that collection is an older Capella file (processor 2.56.5), and
  exact backprojection gave the same lengths because it read the same grid. Read by 0.4.1, its twelve brightest
  returns are 0.35 to 0.65 m long. The passage of `docs/product-options.md` that explained them as specular is
  withdrawn.
- `process_cphd` with a vendor's SICD (`sicd=`) of a stripmap or sliding spotlight misplaced the vendor's azimuth band
  when only part of the collection's pulses was read (`reader_options=dict(pulses=...)`). The band's center at each
  pulse is fitted to the SICD's centers of aperture (`Grid.TimeCOAPoly`) on 65 columns; they were spread over the
  whole SICD, and a column whose center of aperture lies outside the pulses read was matched to the first or the last
  pulse, where its look, kilometers along the track, tilted the fit. On a 13 s Capella stripmap of 2024 read over its
  central 24,000 of 129,543 pulses, the center ran from -0.019 to +0.017 in sine across the read where the vendor's
  lies at zero; the spread the vendor's band then asked for exceeded the Doppler band the PRF samples, and the product
  held 0.53 cycles/m of the vendor's 0.76. The product's twelve brightest returns were 2.11 m long along the track,
  against 1.52 m in Capella's image of the same ground. The fit now takes only the columns whose center of aperture
  lies within the pulses read, and the same returns are 1.52 m long, as they are when the whole collection is read. A
  read that holds every column's center of aperture is processed as before.
- `process_cphd` without a vendor's SICD could center the azimuth band of a stripmap or sliding spotlight on an
  antenna boresight that the file states wrongly. Since 0.3.0 it takes the boresight from the file's antenna block
  where the scene reference points move slower than the antenna's footprint. Capella's older files (processor 2.45 to
  2.58) do not always point that block at their beam: a 2024 stripmap's block points 0.022 in sin(look) ahead of its
  scene reference points, one PRF in Doppler (it lies on them against the inertial direction of flight, not the
  Earth-fixed one), and read whole, its scene was lost: the brightest returns of a 2 by 5.2 km cut stood 15 dB over
  the median, against 31 dB with the reference points as the beam center. The block is now taken only where, at the
  file's reference pulse, it points within a quarter of the half band the PRF samples of the file's own scene
  reference point, at which the beam is steered; otherwise the reference points stay the beam center and a note says
  why. Every Capella file of processor 2.59 on among 725 headers checked agrees within 0.0007 in sin(look) (half bands
  near 0.01), as does the 2024 sliding spotlight whose band needs the boresight (0.0008); two 2023 stripmaps of
  processor 2.50 do not (0.0046 and 0.0062), and keep their reference points. With a vendor's SICD the same check
  decides which beam the note on the band's reach refers to.

- ERS raw data (experimental) is range-compressed at 4.18988e11 Hz/s (`raw.ERS_CHIRP_RATE`), whatever the leader
  annotates; `read_ers(chirp_rate=)` sets another. 0.4.0 used ESA's annotation, 4.17788e11 Hz/s, also for ASF's
  leaders, which leave the chirp out. On ESA's 1999 frame and on six of ASF's frames of 2008 to 2011, isolated points
  come out 4 to 9% narrower across the track and 0.1 to 0.4 dB brighter at the corrected rate (15.55 MHz over 37.12
  us is 4.189e11); a rate 0.3% low leaves about 1.4 rad of quadratic phase at the pulse's ends. Found by the release
  checks on seven ASF ERS-2 frames held out from the reader's development; not yet confirmed on fresh frames.

### Added

- `read_ers(doppler='auto')` warns, and notes, on ERS-2 data dated from 2000-02-11 on: ERS-2 was piloted on one
  gyroscope from February 2000 and on none from 2001, and its Doppler centroid then often lies a PRF or more from
  zero, beyond the half PRF the reader's estimate covers. On all seven ASF frames of 2008 to 2011 of the release
  checks it lay 1.1 to 2.5 kHz from zero, one PRF from the estimate; at the wrong ambiguity the image forms some 5.7
  km along the track from its place and blurred. Give the centroid with its ambiguity (`doppler=`).
- A warning for Capella stripmaps and sliding spotlights (dynamic stripmaps) made by Capella's processor 3.10 to
  3.15 (`io.capella_moving_beam_note`). The files of these versions examined hold phase histories that do not
  agree with their own per-vector geometry: on a stripmap of 3.15 each point's envelope walks 38 to 51 m/s against
  its range history while its phase follows it, and on one of 3.10 the phase wanders by radians, with jumps. No
  field of the file accounts for either, and their images are smeared along the track. The files are read as they
  are. Moving beams of 2.59 to 2.67 and of 3.20 focus; those of 3.0 to 3.9 and 3.16 to 3.19 have not been
  examined. The 2025 Capella stripmap of the release records (processor 3.13.0) is one of these files: its times
  and its errors against exact backprojection compare formers on the same samples and stand.

### Changed

- Sentinel-1 IW (`form_sentinel1`) is no longer experimental; EW stays experimental
  ([docs/sentinel1.md](docs/sentinel1.md#accuracy)). The Sentinel-1 code is 0.4.0's. 0.4.0's release checks formed
  15 IW datatakes held out from the development and compared them with ESA's SLCs, but could not measure them
  against surveyed corner reflectors, since JPL's reflector server could not be reached. That
  measurement is now made on the nine held-out IW datatakes at reflector sites (Rosamond, California, and
  Oklahoma; Sentinel-1A, 1C and 1D, ascending and descending), with the code of 0.4.0: every reflector lies within
  0.7 m of its surveyed position along the track (-0.66 to +0.59 m), where ESA's SLCs of the same datatakes place
  them 0.2 to 5.5 m off, and the mean slant-range offset of each pass and subswath is -0.13 to +0.26 m once the
  ionosphere's modeled delay is removed (0.11 to 0.36 m on these passes; FastSAR does not correct it). The check
  set before the draws passed on eight of the nine. On the ninth FastSAR's mean width along the track came out 0.88
  of ESA's because one reflector lay beyond the last valid sample of ESA's burst, where ESA's own image is degraded
  (39 m wide along the track there, against 22 m at the other six); FastSAR's widths were 21.3 to 21.7 m at all
  seven reflectors. On the ten IW datatakes formed after 0.4.0's internal-delay fix, bursts agree with ESA's SLCs
  at a median block coherence of 0.946 to 0.981 and every subswath seam is within 0.5 dB. EW has no reflector
  measurement (at the Alaska array no reflector stood 25 dB above its surroundings in any EW image), and
  Sentinel-1A EW mosaics at high latitude step by up to about 0.6 dB at a seam, as ESA's do.
- Correction to the notes of 0.4.0. Its Known issues, and `docs/sentinel1.md`, said that on the development passes
  the mean range offset of each pass was within 0.11 m once the ionosphere's delay is allowed for and every
  reflector within 0.6 m along the track. Measured again with the code of 0.4.0, it is the mean of each pass and
  subswath that lies within 0.63 m along the track (-0.46 to +0.63 m); single reflectors lie -0.57 to +0.88 m from
  the survey. The range means are -0.11 to +0.10 m on those passes, which set the range constant, and -0.13 to
  +0.26 m on the held-out passes above.

## [0.4.0] - 2026-12-07

FastSAR 0.4.0 forms Sentinel-1 IW and EW and ALOS PALSAR ScanSAR scenes from raw data, reads ERS and RADARSAT-1
raw data and time-of-arrival CPHD, and reads ICEYE's files on the right frequency grid. In short:

- Sentinel-1 IW and EW (TOPS) from Level-0, burst by burst by exact backprojection, on one ground plane in beta
  nought or on ESA's SLC grid, on the CPU or an Nvidia GPU (`form_sentinel1`, [docs/sentinel1.md](docs/sentinel1.md)).
  Experimental.
- ALOS PALSAR ScanSAR (`form_scansar`), ERS-1 and ERS-2 raw data (experimental) and RADARSAT-1 raw data
  (experimental: not yet run on a real file).
- Time-of-arrival CPHD files, read by every former.
- ICEYE images in focus over the whole scene. Releases up to 0.3.1 read ICEYE's files on a frequency grid 572 MHz
  too high, which left their images in focus only at the scene center.
- A slant-plane SIDD, and `fill=True` for the empty corners of squinted slant-plane products.
- Fixes to the CPU backend's pulse filter, the phases of the `jax` and `tpu` backends in factorized
  backprojection, `read_cphd(pulses=)` at a gap in the aperture, and the two GPU-only test failures of 0.3.1.

Before release the test suite passed on a 16-vCPU CPU instance, an Nvidia L4, A100 and H100, and Cloud TPU v6e and
v5e, and the new code ran on collections drawn at random from data that played no part in its development. Those
runs found five faults, fixed below, and the limits stated under Known issues and limitations.

The README and the docs carry the 0.4.0 release records: the three Umbra collections and the five Capella
collections on the six devices, re-recorded at the tag. Every image is bit for bit that of the earlier records
(0.3.1's for Umbra, 0.3.0's for Capella) except the factorized images of the `cpu` backend and of the TPUs, which two
of the fixes below change; the TPUs' three-pass errors on the Umbra collections fall by 1.2 to 2.1 dB. The times are
the earlier records' within the differences between instances.

### Added

- Sentinel-1 IW and EW (TOPS) from Level-0, experimental ([docs/sentinel1.md](docs/sentinel1.md)).
  `fastsar.form_sentinel1(path, grid='ground'|'slc')` forms every complete burst of every IW or EW subswath of a
  Level-0 product by exact backprojection onto one ground plane, burst by burst (each pixel from the burst and
  subswath it lies most centrally in, as ESA's deburst and merge; `overlap='sum'` adds overlapping bursts
  coherently; `image=<path>` forms into a memory-mapped file), or each burst on its SLC grid, native by ESA's
  definitions (`tops.native_grid`: lines on the burst cycle's grid from the ascending node, ESA's sampling rates) or
  matching an ESA annotation, with ESA's processing (`tops.slc_burst`) and heights per pixel (a DEM function or the
  annotation's geolocation grid; `tops.zero_doppler_grid`, `tops.grid_heights`).
- `fastsar.tops.BurstFormer`: one TOPS burst prepared for exact backprojection on CPU or CUDA, the window, antenna
  pattern, per-pixel receiver and Doppler range shift in the kernel, its range profiles computed once and kept on
  the device, only the blocks of pixels asked for formed. A whole IW datatake (34 bursts, 1.3 gigapixels at 10 by 4
  m, beta nought with a DEM) forms in 23 s on a workstation GPU, half of it reading, and in 3.4 minutes on 12 CPU
  threads; with the AUX files, the DEM and the noise floor, an IW datatake takes 70 to 76 s on an Nvidia L4 and
  210 to 219 s on a c4d-highmem-16 instance (16 vCPUs), an EW datatake 20 to 58 s and 43 to 115 s.
- The burst reader: `io.sentinel1_bursts(path)` lists the bursts of each subswath; `io.read_sentinel1(path,
  swath='IW2', burst=k)` reads one, its echoes after the first RANK packets, with the steering law fitted to the
  packets' azimuth beam addresses (`sentinel1.fit_steering`, 0.008 degrees per address) and the residual Doppler
  centroid estimated from the data (`sentinel1.doppler_centroid`); `meta['beam']` and `meta['receive']` carry the
  beam center of each pulse and the receiver's motion. `sentinel1.bursts` segments a file's echo packets.
- Sentinel-1 EW (EW1 to EW5) bursts. ESA's burst ID of each burst (`sentinel1.burst_id`, from the manifest's
  ascending node time and relative orbit: `io.sentinel1_manifest`). `sentinel1.ESA_PROCESSING` (ESA's bands and
  windows per subswath) and `sentinel1.SLC_GRID`.
- `fastsar.backproject(..., beam=)`: a per-pixel azimuth window for a steered beam (a generalized Hamming window of
  the pixel's place in each pulse's beam over a band of look angles that may grow with range, optionally divided by
  a uniform aperture's two-way pattern), and receivers moved to each pixel's own echo delay; C++, CUDA and JAX.
  `sentinel1.tops_beam(meta)` builds it with ESA's processing parameters.
- `sentinel1.tops_beam(doppler_shift=True)`: the chirp's range-Doppler coupling as a per-pulse range shift in the
  beam kernels (`beam['range_shift']`), and a raised-cosine edge for the beam window (`beam['edge']`); C++, CUDA, JAX.
  The beam kernels skip the pulses whose beam misses a block of pixels (`FASTSAR_BEAM_GATE=0` turns it off); the
  CUDA kernel loops over each block's span only. A single-precision C++ kernel by block of 256 points, vectorized
  over the block (`bp._cpu_blocks`; 8 times the float64 kernel on an IW strip), is `BurstFormer`'s on the CPU.
- Radiometry: `tops.radiometry` normalizes a burst's image to beta nought with ESA's AUX_CAL and AUX_INS
  (`form_sentinel1(aux_cal=, aux_ins=)`): the elevation pattern, the range, the processing gain (chirp samples,
  window samples, pulses in the band per pixel, the resolution cell) and the receiver gain, with one constant per
  mission and mode (`sentinel1.BETA_CALIBRATION`, `beta_constant`); ground images in beta nought, SLC bursts in
  ESA's digital numbers (`sentinel1.DN_SCALE`). `sentinel1.read_aux_cal`, `read_aux_ins`, `range_gain` (ESA's own
  correction). On top of that:
  - the receiver's gain variation over the sampling window divided out of the raw samples
    (`io.read_sentinel1(aux_ins=)`, `sentinel1.receiver_gain`: AUX_INS's gain trend and overshoot; 0.4 dB across a
    Sentinel-1A subswath);
  - descalloping by the pattern of the antenna's elements at each pixel's steering angle
    (`sentinel1.element_gain`: AUX_CAL's, or a uniform 0.85 m element without it, so uncalibrated mosaics are
    descalloped too);
  - the antenna's roll from the attitude quaternions of the packets (`sentinel1.attitude_from_packets`,
    `eci_to_ecef`, `body_axes`, `measured_roll`; `meta['attitude']`), the look angle in the zero-Doppler plane,
    from the ellipsoid's normal or the Earth's center (`range_gain(nadir=)`), and for a ground plane at the
    surface of a DEM (`form_sentinel1(dem=)`, `range_gain(height=dem)`);
  - with ESA's AUX_PP1 (`form_sentinel1(aux_pp1=)`, `sentinel1.read_aux_pp1`) ESA's calibration of each beam
    and polarisation relative to its mode (`sentinel1.beam_gain`) and the nadir its flag gives
    (`sentinel1.elevation_nadir`; a file from before the flag, as Sentinel-1C's of early 2025, takes the mission's
    convention);
  - for an azimuth band or window other than ESA's, what the antenna's azimuth pattern (AUX_CAL's) lets through
    beyond the uniform aperture's that the kernel divides by.
- `form_sentinel1(window='esa', range_hamming='esa')`: ESA's Hamming window of each subswath on the ground image
  (the default stays unweighted).
- `form_sentinel1(noise=True)`: the receiver's noise in the image on the quicklook's looks (`noise_quicklook`; the
  noise-equivalent beta nought when calibrated), from each burst's noise-only packets and the gains of its
  processing (`tops.noise_floor`; `meta['burst']['noise_power']`, `noise_spectrum`), without a second read. A
  burst whose noise-only windows hold more than 1 dB above the median of its swath's bursts (interference) takes
  that median, and its notes say so.
- Products: `tops.write_ground` (SICD, GeoTIFF, JSON sidecar; from a memory-mapped image in row blocks) and
  `tops.write_slc` (a SICD of the burst, Grid.Type RGZERO with the INCA parameters, the TOPS Doppler centroid,
  an IPP set and RadarCollection.Area, `tops.slc_sicd`; a complex GeoTIFF with ground control points; a JSON
  sidecar with the grid and the deramp, `tops.slc_doppler`). `_sicdxml.build_rgzero`, `_sicdxml.hamming_width`.
- `io.read_sentinel1(internal_delay=<SLC annotation>)` takes ESA's annotated internal delay
  (`io.sentinel1_slc_delay`); `range_calibration=True` (the default) adds `sentinel1.echo_delay_correction` of the
  mission to the echoes' delays in IW and EW bursts, with the estimated delay or an annotation's: ESA's SWST bias
  taken out (`sentinel1.SWST_BIAS`, AUX_INS swstBias) and `sentinel1.RANGE_CALIBRATION` added, a constant found
  against surveyed corner reflectors. The reader's blocks of pulses run side by side on the threads the process
  may use, in whole rounds of them.
- A faster Sentinel-1 reader: the packet decoder reads one sample per table lookup and all the packets of a block
  in one call (3.7 times the bit-by-bit decoder, the same samples; `sentinel1.decode_user_data`); the headers and
  bursts of the last file opened are kept (`io.sentinel1_release` drops them); `raw.fx_history` turns the phase by
  a float32 cosine and sine after reducing it in float64 (the history agrees to -143 dB). A burst of an IW
  datatake reads in a third of the time.
- `products.sicd_meta` writes Hamming weights (`window=('hamming', a)`) with their impulse response width.
- `sim.write_sentinel1_tops`: an IW Level-0 look-alike with bursts of several subswaths, stepped beam addresses and
  echoes weighted by the steered pattern; `sim.write_sentinel1(bursts=, aba=, gain=)` and `sim.raw_echoes(gain=)`.
- `fastsar.form_scansar(path, spacing=50.0, ...)` and `fastsar.scansar`: ALOS PALSAR ScanSAR (WB1, WB2) from level
  1.0 raw data. Every burst is formed by exact backprojection (`fastsar.backproject`, any backend) directly on a
  north-up map grid at the ellipsoid, a constant height or a DEM; the looks of a beam are combined with the
  azimuth antenna pattern, the beams flattened by fitted range profiles and joined. `io.palsar_bursts(path)` lists
  the bursts (beam, lines, PRF, the lines at a burst's start that echo the previous beam's pulses) and
  `io.read_palsar(path, burst=k)` returns one as a collection
  ([docs/real-data.md](docs/real-data.md#alos-palsar-scansar)).
- `io.read_ers` (experimental): ERS-1 and ERS-2 SAR raw data in CEOS format, as ESA's facilities, ASF's level 0
  frames and the Canadian station (CCRS) carry it: the image format counter (missing lines stay zero on the pulse
  train), sampling window start and PRI codes (window changes), the on-board time counter against the leader's clock
  pair, the leader's state vectors, a Doppler centroid from the echoes for the reference points
  ([docs/real-data.md](docs/real-data.md#ers-1-and-ers-2-raw-ceos)).
- `io.read_radarsat1` (experimental: not yet run on a real file): RADARSAT-1 raw signal data in CEOS format for the
  single-beam modes: the auxiliary data of every line (beam, ADC rate, PRF, window, time, attenuation), the replica
  on every eighth line (stripped; the chirp rate fitted to it), attenuation compensated, missing lines, inertial
  state vectors turned by the hour angle, the orbit integrated between sparse vectors. Written from the format
  documents and tested on look-alikes of them ([docs/real-data.md](docs/real-data.md#radarsat-1-raw-ceos)). ScanSAR
  is refused.
- `io.read_collection` (and so `form_cphd`) dispatches a CEOS product by the mission its leader names.
- `sim.write_palsar_scansar`, `sim.write_ers`, `sim.write_radarsat1`: look-alikes for the tests.
  `raw.zero_doppler_points(squint=)`, `raw.propagate_orbit`, `raw.broadside_doppler`, `raw.fit_chirp`.
- Time-of-arrival (TOA) CPHD, versions 1.0.1 and 1.1.0: `io.read_cphd`, `form_cphd`, `process_cphd` and `quicklook`
  take a file whose `Global.DomainType` is `TOA` (signal formats CF8, CI4 and CI2, either `SGN`). Each vector is
  transformed to the frequency domain as it is read, by the transform that the standard's phase model fixes
  (NGA.STND.0068-1, sections 1.3, 4.2 and 4.5): the zero bin at `fx_C = (FX1 + FX2) / 2` of the vector, the exponent
  of SGN's sign, the delay origin at the sample `SC0` puts at zero delay, the frequencies outside `FX1 .. FX2` (the
  guard band) dropped. The standard gives no normalization; a TOA sample is taken as the plain sum of the frequency
  samples, and `PTRef` and `PNRef`, which it defines per domain, are converted accordingly
  ([docs/real-data.md](docs/real-data.md#reading-cphd)). A simulated collection written as an FX file and as a TOA
  file gives the same history and the same images to float32 rounding (-124 to -143 dB) by `form_cphd`,
  `process_cphd` and `quicklook` on the cpu, cuda and jax backends, and so does a Capella spotlight rewritten in the
  TOA domain (-129 to -139 dB, cpu). The formers take the history the reader returns, so the tpu backend needs
  nothing of its own; on a TPU v6e, five Capella and Umbra spotlights rewritten as TOA files formed the images of
  their FX files to -108 to -131 dB of the peak. The transform is one FFT per pulse on the host's threads in the pass
  that reads the file: a read takes about twice an FX file's (0.60 s against 0.29 s for 10,000 pulses of 36,450
  samples on 12 threads). The CUDA quick look sends the file's own samples up and transforms them on the GPU (a
  2,048-pixel look of those pulses in 0.15 s, against 0.08 s from the FX file). A quick look reads the pulses of its
  cut whole, since a band is cut from whole vectors. `samples=` counts in the frequencies kept, and `meta['domain']`
  says which domain the file is in. A TOA file of CPHD 0.3, one sampled more coarsely than its band, and one with a
  compressed signal block are refused. Checked against files of FastSAR's own writer only: no public TOA file exists
  (the open Capella, Umbra and ICEYE files are all FX).
- `fastsar.toa`: `to_fx` (TOA vectors as a NumPy, CuPy or JAX array to frequency samples on the array's device),
  `from_fx` and `grid`. `sim.write_cphd(..., domain='TOA', sample_format='CF8' | 'CI4' | 'CI2', sgn=-1 | 1)`
  writes a simulated collection in either domain, integer formats with `AmpSF`; the TOA files pass sarkit's
  consistency checks.
- `process_cphd(product='sidd', plane='slant')`: a SIDD on the slant plane. The slant image (apodized by default,
  detected at twice Nyquist) is resampled with the cubic kernel to square pixels of the slant plane, 0.7 of its
  finer resolution by default (`planes.regrid`), and laid out with slant range down the rows, seen from above.
  `sidd.write_sidd` now writes slant-plane products (it refused them): the plane projection's product plane is the
  slant plane, its reference point the scene center point's pixel, the image corners and the valid-data polygon
  the ground points the pixels show at the scene center point's height, the shadow direction that of SIDD Volume
  1's shadow vector, which leans from slant range where the slant plane is tilted. On the CPU, a GPU or a JAX
  device, as the other stages ([docs/product-options.md](docs/product-options.md#the-slant-plane-sidd)).
- `process_cphd(..., fill=True)` for a slant-plane product: the ground image is formed over the footprint of the
  whole slant rectangle (`planes.footprint`), so that the rectangle's corners, which a squinted collection leaves
  at 0, hold image, out to the extents the collection's pulse and frequency sampling leave unambiguous about the
  scene center (`planes.unambiguous`); beyond them the image repeats the scene's azimuth ambiguities, as bright
  as the scene, and those pixels stay 0. The scene center point, the axes and (with the same spacing) the slant
  grid are those of the product without fill; a note gives the ground formed and what stays 0. Off by default
  ([docs/product-options.md](docs/product-options.md#filling-the-slant-rectangle)).

### Changed

- `form_image(..., algorithm='pfa')` with `backend='auto'` (the default) chooses the backend by the history's size,
  with the quick look's measured thresholds, where it took the first device `available_backends()` reported. On a
  TPU host it forms on the host's cores below `quick.AUTO_TPU_SAMPLES` (4e9 samples): they formed every measured
  polar-format image faster than the TPU (Panama 1.28 s on the v6e's 44 vCPUs against 1.39 to 1.49 s on the device,
  a Capella spotlight of 252 megapixels 4.3 s against 6.1 s; 1.8 and 6.7 s on the v5e's 24 vCPUs against 2.18 and
  9.3 s), and a process's first call on the device compiles for 18 to 29 s. In the release checks a second v5e's TPU
  was the faster once compiled (Panama 2.22 s against 2.66 s on its host; Known issues and limitations). On a GPU
  host a history below `quick.AUTO_CUDA_SAMPLES` (5e5 samples; `quick.AUTO_CUDA_FIRST_SAMPLES`, 1e8, before the
  process's first CUDA polar format) forms on the host's cores. `backend='tpu'` and `backend='cuda'` form on the
  device as before.
- The Sentinel-1 carrier is ESA's 5.405000454334350 GHz (was 5.405 GHz).
- The Sentinel-1 internal delay uses only the calibration pulses at the highest sampling rate: early Sentinel-1C
  products also carry calibration pulses through each subswath's decimation filter, which moved an EW1 estimate by
  14 ns (2 m of range).
- The internal delay of Sentinel-1C and 1D combines the tx, rx and epdn calibration pulses (they have no ta and apdn
  pulses, and signal type 11 is their tx isolation pulse); calibration pulses of another pulse length are used when
  none has the echoes' (IW). `read_sentinel1` refuses an IW subswath without `burst=`.
- `sim.write_sentinel1` in burst modes delays the echoes by the calibration packets' delay less
  `sentinel1.echo_delay_correction` of the mission the file name starts with, as the reader models the instrument.
- `bp.range_compress` uses scipy's FFT for NumPy input, threaded as OMP_NUM_THREADS and the CPU affinity allow.
- A SIDD's notes on device memory name the intermediate image of the last resampling "the intermediate image of
  the projection to the product's grid" (it was "of the ground projection").

### Fixed

- The Sentinel-1 internal delay is the delay of the replica reconstructed from the calibration pulses (each type's
  pulses averaged, their spectra combined as the replica, one correlation with the nominal chirp on a grid 8 times
  finer; `sentinel1.replica_delay`), which gives ESA's annotated delay to 0.06 ns on 16 Sentinel-1A, 1C and 1D
  products. The earlier sum of each type's peak, each placed by a parabola through three samples 8.9 ns apart, was
  -3.5 to +3.9 ns from ESA's from product to product; on two held-out products that put the images 1.1 and 0.6 m of
  range off ESA's SLCs, which cost coherence against them (Kanto IW1 0.73, Rosamond S1D IW1 0.91). The reader then
  takes out ESA's SWST bias of the mission (`sentinel1.SWST_BIAS`, AUX_INS swstBias;
  `sentinel1.echo_delay_correction`), with which FastSAR lies where ESA's SLCs do on three reflector passes to 0.013
  m, and `sentinel1.RANGE_CALIBRATION` becomes the residual against the surveyed reflectors (-0.97 ns, was 3.27 ns
  against the old estimate). An SLC annotation's delay (`internal_delay=<annotation>`) gets the same correction in
  burst modes. `sim.write_sentinel1` follows. Stripmap and wave reads take the new estimate too (without the
  burst modes' correction). Found by the release checks; on the sixteen datatakes of two later draws the estimate is
  ESA's annotated delay to 0.07 ns.
- Sentinel-1 beta nought (new in this release): an AUX_PP1 file without ESA's `geodeticElevationAnglesFlag` was read
  as if the flag were false, so the elevation patterns were read at an angle counted from the Earth's center.
  Sentinel-1C's first AUX_PP1 files (early 2025, before ESA's processor IPF 003.92 added the flag) are such files,
  and ESA's own SLCs of that time were made with that angle. At 65 degrees of latitude it falls about 0.045 degrees
  short of the antenna's own, and every EW subswath seam of an April 2025 Sentinel-1C datatake stepped up by +0.53
  to +0.70 dB. A file without the flag now takes the mission's convention (`sentinel1.elevation_nadir`: geodetic for
  Sentinel-1C and 1D, geocentric for 1A and 1B, as ESA's later files set it; `form_sentinel1(nadir=)` overrides it).
  Found by the release checks; on another Sentinel-1C EW datatake of the same day the seams are +0.05 to +0.33 dB.
- Sentinel-1 on the `cpu` backend (new in this release): the burst former's single-precision block kernel
  (`bp._cpu_blocks`) was not among the kernels the wheels carry prebuilt, so `form_sentinel1(backend='cpu')` needed
  a C++ compiler where every other CPU path ran from the wheel without one. The wheels now carry it at every level,
  as they carry the others, and the wheel check forms a burst of a Sentinel-1 look-alike in a container without a
  compiler. Found while preparing the release.
- ICEYE's CPHD files were read on a frequency grid 572 MHz too high, and their images were in focus at the scene
  reference point alone. ICEYE's dwell files of 2026 state an SC0 (the frequency of each pulse's first sample)
  with which the band they state (FX1 to FX2, 9.2 to 10.4 GHz) does not lie on the sample grid: FX1 falls 4,400
  samples before the first one, while the samples hold the 1.2 GHz in the middle of the array (measured on two
  files: the half-power band centered on sample 19,392.0 of 38,784 and on 20,420 of 40,832). `read_cphd` took SC0
  as stated, 9.419 GHz for a first sample that lies at 8.847 GHz. A scatterer's range comes from the slope of the
  phase over the samples, which SC0 does not enter, and its cross-range from the phase itself, in proportion to
  the frequency, so a scatterer off the reference point was sought 6% from where its range walk is. Against
  ICEYE's own SICD of the X38 dwell of 2026-03-14, on 25 chips of 512 by 1,024 of the vendor's pixels over the
  5 km scene, the image read that way had a coherence of 0.006 with the vendor's (the median; 0.025 at most), and
  22 of the 25 chips no correlation peak at all. `read_cphd` now takes the grid with the stated band's middle on
  the middle sample wherever the stated band leaves the grid by more than a sample and a thousandth of the
  samples, checks that against the band the samples hold, and says so with a warning (`io.band_on_grid`);
  `quicklook` plans its cut on the same grid. No Capella or Umbra file at hand is touched by the rule (41 files: their bands end within one sample of the grid).
  Every chip then matches the vendor's: 0.3 m in ground range at the scene center with the modeled troposphere
  (6.0 m without), 0.3 m in azimuth, a coherence of 0.35. What remains is the vendor's global azimuth autofocus
  (its SICD states one), a phase of 18 to 22 rad at one end of the aperture: with that phase taken out the
  coherence is 0.63, and FastSAR's own phase gradient autofocus on one chip of bright returns, applied to all 25,
  leaves 0.36 rad rms against the vendor's image, the same coherence, and 0.07 m in azimuth
  ([docs/real-data.md](docs/real-data.md#iceye-dwell-spotlight)).
- `form_cphd` and `process_cphd` repeated a scene beyond the slant range a file's samples hold. Frequency samples df
  apart hold one period c / (2 df) of slant range and are periodic beyond it, and a mosaic's range gates read the
  period again for a patch that lies past it. A 2022 Capella dynamic stripmap's file holds 1,311 m of the 2,387 m of
  slant range its vendor imaged (the compressed echo cut to 6,561 samples about the scene reference point), and
  FastSAR's image showed that 1,311 m twice over the rest of the vendor's footprint, out of focus, where the README
  said "correct near the center only". `read_cphd` now gives the period each pulse's samples hold
  (`meta['range_window']` and `meta['range_period']`, about the scene reference point: `io.range_window`), a
  mosaic's gates take each pulse's bins inside its period and zeros for the others, a gate longer than the period is
  laid among zeros on a finer frequency grid, and `form_cphd` leaves the pixels beyond the window zero, with a note
  and the product's `range_window` entry (the period, and the fraction of the grid inside it); a spotlight formed
  over more than its period is cut the same way, and `process_cphd` keeps those pixels empty through its stages on
  either plane (the autofocus, the resampling to the slant plane, apodization, a SIDD's projection). Collections
  whose grids lie inside their period, every other collection of the documentation, form as before. The delay window
  a file states (TOA1 to TOA2) does not place the period (Umbra, Capella and ICEYE fill those fields three ways);
  `read_cphd`'s warning for a stated window wider than the period now says what is done about it. A time-of-arrival
  file's vectors are the delays they hold, so its period is placed where their first sample (`SC0`) puts it, about
  the reference point or not. `backproject` and `form_image` take the samples as periodic, as before.
- `process_cphd(sicd=)` with a vendor's SICD whose centers of aperture do not move along the track of a moving
  beam, on a range and zero-Doppler grid that states a Doppler centroid of zero there, forms the vendor's band
  about each pixel's zero-Doppler time; it fell back on the beam's center. The 2022 Capella dynamic stripmap's
  SICD is such a file, and its image was measured so: half-second blocks of pulses correlate with it where the
  pixel is at zero Doppler, up to 2.8 s from where the beam's center passes the pixel. On the part of the scene
  the file holds, the amplitude correlation with the vendor's image over 512 by 512 pixel tiles of open water was
  0.48 in the middle of the scene and 0.01 at its ends, and is 0.41 to 0.50 along the first 9 km of the track
  (0.23 to 0.38 over the last 1.3 km, where the vendor's image fades); chips formed on the vendor's own pixels with
  its range weighting are coherent with its image at 0.78 to 0.89. FastSAR's image lies 0.79 m in slant range and
  0.5 to 0.8 m along the track from the vendor's
  ([docs/real-data.md](docs/real-data.md#capella-dynamic-stripmap-of-2022)).
- The cpu backend's pulse filter in factorized backprojection left the last taps of the first input rows out of
  its first output row wherever the filter's halo is shorter than the filter (an index divided with rounding
  toward zero, not down), which holds at every level of the Panama plan, and out of the first output row of every
  block of the first level in pulse blocks (the path taken when memory is short). The cpu backend's images change
  by -119 dB on the Panama record and by -88 to -95 dB on small simulated scenes; the first level in pulse blocks
  now gives the unblocked image bit for bit, at any block size, where it differed by -72 to -93 dB. The cuda, jax
  and tpu backends filter by direct sums and were not concerned.
- `fastsar.backproject` on CUDA and JAX: a grid of points [n0, n1, 3] is grouped into tiles of its own indices
  (256 points, about square in metres) instead of Morton order, whose blocks could straddle the curve's jumps and
  hold points kilometres apart in float32 offsets; on an IW burst's grid (38 million points over 21 by 60 km) the
  CUDA image went from -52 dB of float64 backprojection (blocks at -28 dB) to -65 dB, and twice as fast.
- 0.3.0's polar-format program (`FASTSAR_PFA_PROGRAM=jax`) chooses its kernels and its upload by the device its
  arrays land on, JAX's default device as it stands, and not by JAX's default backend: a process that started JAX
  on a GPU and then made the CPU JAX's default device handed arrays on the CPU to the CUDA gather, and CuPy raised
  a `TypeError` (a known issue of 0.3.1; `tests/test_pfa_paths.py::test_program_choice` failed so on GPU
  instances).
- `tests/test_quicklook.py::test_cuda_gives_the_device_back`, which failed in the full suite on an L4, an A100 and
  an H100 (a known issue of 0.3.1), was at fault and not the library: it put its limit on CuPy's default memory
  pool, which after the tests before it holds free parts of blocks it cannot give back, and the transform it set up
  to compete for memory needed no work area on the A100. It now runs in a pool of its own, measures the room a
  formation needs on the GPU at hand, and competes with a transform that asks for a work area there.
- `sim.simulate` asks of the NUFFT a tolerance no smaller than the number of frequency samples times machine
  epsilon, which is what the rounding of a transform's phases allows. finufft 2.6.0 refuses a tolerance it cannot
  reach (below 0.35 times that) where finufft 2.5 returned less than was asked: the default 1e-12 on a collection
  of 24,000 samples raised `RuntimeError: FINUFFT eps tolerance too small to achieve` (2.5.1 returned 2e-12 there),
  which stopped `tests/test_api.py::test_range_gate` on a fresh install of the test packages. Against the direct
  sum the history of such a collection is as before (2.6e-11 with either release, the sum's own rounding), and
  collections of up to 4,500 samples keep 1e-12.
- `products.sicd_meta` with a reader that counts pulse times in GPS seconds (Sentinel-1, start 'GPS <s> s'): times
  from that start and the start in UTC; the absolute times had made the aperture polynomial degenerate.
- `products.sicd_meta` on a grid whose second axis lies to the right of its first (e1 x e2 down, such as a ground
  plane with e2 away from a right-looking radar): the columns now run so that row x column is up, the image the view
  from above and its corners clockwise; they had run the other way.
- 0.3.0's polar-format program (`FASTSAR_PFA_PROGRAM=jax`) on a GPU that other processes used at the same time
  could stop with `CUDA_ERROR_ILLEGAL_ADDRESS`, after which nothing more ran on the GPU in that process (and a
  test suite in one process lost every later GPU test). It hands arrays between JAX and CuPy by DLPack, and the
  exchange alone did not order the two libraries' work there; every hand-off now waits for its producer.
  `tests/test_pfa_paths.py` beside two other copies of itself: 9 of 12 runs failed with 0.3.1, 3 of 12 before
  this change, none of 24 after it; it never failed on a GPU of its own. The default polar format does not use
  that program.
- `read_cphd(..., pulses=)` trimmed a run of pulses without samples or without a valid position at either end of
  the selection as if it were an end of the aperture, so a block cut inside a gap of the aperture came back short
  and blocks no longer tiled the whole read, as the docstring says they do (an ICEYE spot collection of 2025 marks
  a gap of 12 pulses at 9% of its aperture with AmpSF 0: the block that ended in it lost 5 pulses and the next
  started 7 late). A selection now keeps such a run as the whole read does, as zero rows with positions
  interpolated between the same neighbors (read past the selection where needed), and trims it only where the
  whole read keeps no pulse beyond it. `form_cphd` reads a file whole and was not concerned; `quicklook` takes its
  geometry from the rows it is given. Found by the release checks.
- `io.read_ers` failed on ERS-2 orbit 23528 (frame 2907, 1999-10-20, the second pass in GMTSAR's Hector Mine
  archive) with `TypeError: unsupported operand type(s) for *: 'NoneType' and 'int'`. That frame was produced by
  the Canadian station (CCRS, Gatineau: "GTS - ERS"), whose files are laid out unlike ESA's and ASF's: a 13,776-byte
  leader whose platform position record holds one state vector, at the ascending node 40 minutes before the frame,
  labelled inertial but Earth-fixed, with the time interval (the error) and the hour angle left blank; a sampling
  rate rounded to 18.96 MHz; 12,060-byte signal records with the auxiliary bytes ten bytes earlier than ESA's; and
  two lines with corrupt auxiliary bytes, past which every line would have been dropped. The reader now takes the
  record layout from the data file's descriptor and finds the auxiliary bytes by their fixed code
  (`raw.ers_layout`); reads a single vector without an interval, and an inertial-labelled one without an hour angle
  as Earth-fixed when its speed says so (a record it cannot read raises a ValueError naming the missing field);
  integrates the orbit from a vector that far from the frame, with a warning that the result is only as good as
  the vector; uses the instrument's 18.962468 MHz for a rounded sampling rate (the rounding moves the first sample
  by 110 m); and leaves out lines whose format counter agrees with neither neighbour. ESA's and ASF's frames read
  bit for bit as before (orbit 23027 also forms and geocodes bit for bit). Orbit 23528 now forms a focused image,
  but its leader's vector, integrated over 40 minutes, lies 420 m along the track and 250 m below the DEOS precise
  orbit, which puts the image 0.3 km along and 0.7 km across the track from the terrain; with the DEOS orbit given
  (`orbit=`) the 30 km square lies 36 m behind along the track and 18 m toward the radar (orbit 23027: 15 m ahead
  and 13 m toward the radar with the same orbit, 12 m and 13 m with its own leader's), the difference between the
  passes being in the two leaders' satellite clock pairs
  ([docs/real-data.md](docs/real-data.md#ers-1-and-ers-2-raw-ceos)). `sim.write_ers(flavor='ccrs', corrupt=)`
  writes a look-alike of CCRS's layout. Found by the release checks (`io.read_ers` is new in this release).
- The factorized former of the `jax` and `tpu` backends lost phase from its third level on, whose rotation phases
  the device computes. It formed each child's range change against its parent as one float32 phase at band
  center, over a thousand cycles at X band for children tens of meters apart along the line of sight, before
  taking it modulo one cycle, and float32 keeps about 1e-4 cycle of that: each 32 by 32 tile of the image took a
  phase error (2e-4 to 8e-4 rad rms, up to 1.7e-3 rad, on four Umbra spotlights) and every pixel a further one
  that varies from pulse to pulse. The slant SICD of a 2023 Umbra spotlight with 0.9 m pixels differed from the
  `cpu` backend's by -59.9 dB of its peak on a TPU v6e (-61.9 dB in energy), and JAX on a CPU reproduces it
  (-59.7 dB); the `cpu` and `cuda` formers compute these phases in float64. The host now gives, per pulse and
  level, the phase of half a child step along each image axis in float64 modulo one cycle; the device takes the
  large linear part of each child's phase as an integer combination of the two and computes only the small
  remainder in float32, to about 3e-6 rad. JAX on a CPU against the `cpu` product on that collection: -80.6 dB of
  the peak, -75.7 dB in energy; on four other Umbra spotlights -76.2 to -82.9 dB of the peak. The final stage's
  float32 directions are now the larger term (-70 dB in energy on an 87 MHz collection with 1.9 m pixels). Found by
  the release checks; on a TPU v6e the slant SICDs of three further 2023 Umbra spotlights, drawn for their large
  third-level offsets (1,390 to 2,058 cycles), agree with the `cpu` backend's to -80.4 to -89.3 dB of the peak.
  In the release records the TPUs' three-pass errors against the float64 reference fall by 1.2 to 2.1 dB on the
  three Umbra collections (Panama -57.9 and -57.8 dB to -59.9 dB on the v5e and v6e) and the v6e's Capella region
  errors by 0.4 to 1.5 dB.

### Known issues and limitations

Three parts of this release are experimental: Sentinel-1 IW and EW, ERS raw data and RADARSAT-1 raw data. What
has and has not been checked for each is stated here.

- **Sentinel-1 IW and EW are experimental.** Before release, three draws of eight datatakes that played no part in
  the development (Sentinel-1A, 1C and 1D; IW and EW; corner-reflector sites in Alaska, Oklahoma and California,
  and land in Greenland, Canada, Svalbard, Japan and California) were formed and compared with ESA's SLCs. On all
  24 the reader found every burst of ESA's SLCs in the Level-0 product, and the CPU and GPU kernels agreed with a
  float64 backprojection to -60 dB or better. The first draw found the internal delay and the second the
  elevation angle of early Sentinel-1C files, both fixed above. On the last draw, made at this release's code,
  bursts agree with ESA's SLCs at a median block coherence of 0.946 to 0.985. What is left:
  - Subswath seams. On the last draw six of seven datatakes keep every seam of the beta-nought mosaic within
    0.5 dB (the median step, with the noise floor subtracted). The seventh, a Sentinel-1A EW datatake at 79 degrees
    north, steps by +0.57 dB between EW4 and EW5, where ESA's own SLC steps by +0.71 dB. Sentinel-1A EW mosaics at
    high latitude can step by about 0.6 dB, as ESA's products do: ESA reads Sentinel-1A's elevation patterns at the
    angle counted from the Earth's center, and FastSAR follows it. On one such datatake `nadir='geodetic'` brought
    the seams within 0.2 dB, against ESA's convention; which convention is right for Sentinel-1A EW is open.
  - Corner reflectors. Geolocation against surveyed reflectors was measured on the development passes only: the mean
    range offset of each pass within 0.11 m once the ionosphere's delay is allowed for, every reflector within 0.6 m
    along the track. JPL's reflector server could not be reached during any of the three draws, so no reflector
    outside the development has been measured.
  - Auxiliary files ESA has not published. Some Sentinel-1A products of 2025 name in their manifest an AUX_INS
    that ESA does not publish (S1A_AUX_INS_V20231201T000000_G20250116T092837; only its regeneration,
    G20251015T084505, is published). FastSAR fetches nothing and calibrates with the files it is given. The fields
    it reads are the same in every published Sentinel-1A AUX_INS, and three such datatakes formed with the
    regeneration agreed with ESA's SLCs as the others did (coherence 0.946 to 0.980, seams within 0.5 dB); that was
    outside the registered checks.
  - IW and EW form on the `cpu` and `cuda` backends only; `jax` and `tpu` have no burst former.
- **ERS raw data is experimental.** In the release checks a frame that played no part in the reader's development
  (ERS-2 orbit 23528, the second pass of the GMTSAR Hector Mine example) failed to read, because its leader has the
  Canadian station's (CCRS) layout. The reader is fixed for that layout (above), but the fix has not yet been
  confirmed on another frame. CCRS frames carry one state vector, taken about 40 minutes before the frame: they need
  a precise orbit to geolocate within tens of metres (DEOS's, for example, as `orbit=(time, position, velocity)`;
  FastSAR has no reader of DEOS orbit files yet); with the leader's vector alone expect several hundred metres. The
  one ESA frame checked against the terrain lies 12 m ahead along the track and 13 m toward the radar; the
  geolocation of ASF's flavor of the format is not measured.
- **RADARSAT-1 raw data is experimental:** `io.read_radarsat1` has not been run on a real file. The attenuation code
  above 31, the electronic delay, the meaning of a line's time stamp and the pulse intervals an echo spans rest on
  the format documents and on two public readers that disagree on some of them.
- The range window (the pixels beyond the slant range a file's samples hold left empty) has been checked on one
  real collection, the 2022 Capella dynamic stripmap it was developed on, and on simulated files. Of the 1,177
  Capella CPHD files of the open archive surveyed for this release, no other holds less slant range than the
  vendor's image of it, so no collection outside its development could test it.
- Time-of-arrival CPHD is checked against files of FastSAR's own writer only. The standard gives no normalization
  for the transform between the domains, so another producer's file may give an image scaled by a constant.
- The `cuda` backend of factorized backprojection refuses a history whose plan leaves more than about 200
  frequency samples per final tile, since its final stage's tables must fit in the GPU's shared memory (99 KB per
  block on an L4 and an RTX PRO 6000): short cuts of wide-band collections, such as fewer than about 20,000 pulses
  of a Capella spotlight of 29,161 samples per pulse, where the plan decimates the samples little. The message
  names `backend='cpu'` or `'jax'`, which form such histories; whole collections are not affected. 0.3.1 has the
  same limit.
- ICEYE files need the modeled troposphere (`troposphere='model'`: 6.0 m of ground range from the vendor's image
  without it) and an autofocus (point responses 2.2 times as wide in azimuth as the vendor's without one);
  `form_cphd` applies neither unless asked. A difference of 3.3 parts in 10,000 between the ground-range scales of
  the two images is unexplained.
- The image of the 2022 Capella dynamic stripmap lies 0.79 m in slant range and 0.5 to 0.8 m along the track from
  the vendor's, both unexplained. A SICD or SIDD of a collection whose samples do not hold its whole grid states no
  `ValidData` polygon for the part they hold; the pixels beyond it are 0.
- The quality areas of `process_cphd` (`area` other than `'tasked'`) take TOA1 and TOA2 as the delay window of
  full-bandwidth echoes, which on ICEYE's files leaves the near half of the scene outside it and on the 2022 Capella
  file the whole scene.
- ALOS PALSAR ScanSAR: on three WB1 scenes (two of them held out from the development) the mosaic lies within 1 m
  of the terrain along the track and 9 to 13 m farther from the radar across it in the median (17 to 29 m in the
  nearest beam), cause not established. The mosaic is flattened by fitted range profiles and is not
  radiometrically calibrated. `form_scansar` on an Nvidia L4 (811 to 874 s per WB1 mosaic) is slower than on 16
  CPU threads (756 to 781 s), and the `jax` backend compiles again for each burst's pixel count.
- The thresholds of `backend='auto'` were measured on FX files. A TOA file's read transforms the whole vectors of
  the pulses it cuts, which the thresholds do not count: a 1,024-pixel quick look of a TOA file stays on the host
  of an L4 instance (2.5 s) where the GPU would take 0.34 s.
- Polar format on a TPU VM: `backend='auto'` forms on the host's cores. On a v6e that is the faster (the Panama
  record scene in 1.23 s against 1.42 s on the TPU in the 0.4.0 records). On a v5e it depends on the VM: in the
  records its host took 1.80 s against 2.22 s on its TPU, while in the release checks another v5e's host took 2.66 s
  against 2.22 s on its TPU (after a first call of 26 s). Where the host is the slower, repeated calls should pass
  `backend='tpu'`.
- The backends agree to their rounding, not bit for bit
  ([precision.md](docs/precision.md#the-backends-against-each-other)). On real collections the `cpu` and `cuda`
  images agree to -73.5 to -84.5 dB in energy, the worst on 2023 Umbra spotlights, as in 0.3.1; their SIDDs differ
  by one count of the 8-bit display on about 0.5% of the pixels, and on scenes of very high dynamic range by two
  or three counts at a few pixels where SVA cancels a sidelobe. The `tpu` backend's slant SICDs of three 2023 Umbra
  spotlights agree with the `cpu` backend's to -80.4 to -89.3 dB of the peak.

## [0.3.1] - 2026-11-15

The README and the docs carry the 0.3.1 release records: the three Umbra collections on the six devices,
re-recorded at the tag (the Capella records are those of 0.3.0, whose products this release leaves bit for bit
unchanged).

### Added

- `fastsar.quicklook(cphd, output=None, *, size=2048, resolution=None, correct=True, remap='nrl', backend='auto',
  weighting='taylor', looks=1, complex_image=False, channel=0, extent=None, reader_options=None)`: a picture of a
  spotlight collection by polar format, from the part of the file its resolution needs
  ([docs/processing-chain.md](docs/processing-chain.md#quick-look)). The header and a few hundred per-pulse
  parameters decide the cut, the central run of frequency samples and of pulses whose bands give the pixel asked
  for; only those are read. The picture is the tasked area on the ground along the mid-aperture line of sight (the
  grid of `form_cphd(axes='los')`), detected, remapped and laid out shadows down. `size` is the pixel count along
  the longer side, `resolution` the ground resolution in meters, or `'full'` for the whole scene at the finest
  resolution the collection holds. The output is a `.png` file, written with the standard library, or a `.nitf`
  file, the complex image as a ground-plane SICD. `correct=False` leaves polar format's displacement of scatterers
  in. `looks=n` averages the power of n by n images from sub-apertures and sub-bands side by side. On 16 CPU
  threads, with the file in the page cache, a 2048-pixel picture of a 9.1 GB Capella spotlight takes 0.15 s and
  reads 112 MB of samples, and the whole scene at full resolution (175 megapixels) 7 s; on a GPU 0.07 s and 1.7 s.
  `form_cphd` takes 365 s on that file. The complex image is within -41 to -43 dB of exact backprojection of the
  same cut history on the same grid at 1024 to 4096 pixels; at a fine resolution over several kilometers polar
  format defocuses the corners, and the product says by how much (`corner_error`, and a note)
  ([docs/performance.md](docs/performance.md#quick-look)). Every backend runs the stages written for it: C++ on
  the CPU, CUDA kernels on a GPU, compiled float32 programs on a JAX device or a TPU. The device paths work in
  blocks sized from the device's free memory and keep on the host what does not fit, with a note. `backend='auto'`
  takes the device that forms the cut soonest, by the cut's size. A moving-beam collection is refused with a
  `ValueError` that names `process_cphd`. On a GPU the file's own samples go up (16-bit integers in half the bytes
  of complex64, 8-bit ones in a quarter) and the device converts them, and the transforms take lengths cuFFT ships
  compiled, so that a new size of picture costs no compilation: with the CPU's lengths cuFFT compiled 0.3 to 0.4 s
  of kernels at each new size on a machine whose driver cache did not hold them. The GPU's corrected picture then
  differs from the CPU's by the final interpolation's own error, about -43 dB, at the same distance from exact
  backprojection ([docs/algorithms.md](docs/algorithms.md#polar-format)).
- `io.read_cphd(..., pulses=(first, last + 1), samples=(first, last + 1))` reads a part of a collection: those
  vectors' parameters and those samples of each alone, with `pread` on all cores, for CPHD 1.0.1, 1.1.0 and 0.3.
  For a collection with one scene reference point and one frequency grid the result equals the rows and columns of
  the whole read, value for value. `form_cphd` takes the selection through `reader_options`.
- `fastsar.quick.write_png` and `read_png`: 8-bit PNG files with the standard library alone, the rows deflated in
  blocks on all cores.
- JAX's persistent compilation cache for FastSAR's programs: a directory `jax` beside the compiled CPU kernels
  (`FASTSAR_CACHE_DIR`), `FASTSAR_JAX_CACHE` to move it or `FASTSAR_JAX_CACHE=off`; a cache the user configured
  for JAX is kept. A second process loads the programs instead of compiling them: on a TPU v6e its first Panama
  image takes 2.7 s instead of 19 s, its first Capella image 7.6 s instead of 32 s
  ([docs/performance.md](docs/performance.md#compiled-programs)).
- `examples/quicklook.py`: a quick look from the command line, with the time of each stage.
  `tests/bench_quicklook.py`: the times of full images and quick looks by backend and stage, as JSON.
  `tests/bench_tpu_blocks.py`: the device times of the building blocks of a polar format on a JAX device.

### Changed

- `form_image(algorithm='pfa')` forms by the quick look's stages on every backend, 2 to 74 times faster
  than 0.3.0 and closer to exact backprojection. The Panama image (12,207 by 8,808 pixels from 15,186 pulses of
  14,399 samples), host memory to host memory, in the release records: 1.9 s on a c4d-highmem-16 (0.3.0: 9.0 s),
  0.73 s on an L4 (1.43 s), 0.35 s on an A100 (0.93 s), 0.18 s on an H100 (0.56 s), 1.5 s on a TPU v6e (110 s) and
  2.2 s on a v5e (103 s); its error against the float64 reference falls from -32.1 to -33.7 dB on every device, and
  its 5 by 5 coherence at the 0.1 percentile rises from 0.986 to 0.995
  ([docs/performance.md](docs/performance.md#polar-format-by-stages)). On a ground-plane grid the stages' image
  has backprojection's phase, which the program's does not; the amplitudes agree. A collection that lacks pulses
  of its evenly timed sequence is formed with each pulse at its place. `backend` now chooses where polar format
  runs. `FASTSAR_PFA_PROGRAM=jax` takes the JAX program on every backend, bit for bit that of 0.3.0 on the CPU.
  `pfa_guard` sets the
  image's scale as before; the stages set their own gate edges, and form a grid that with its guard exceeds the
  unambiguous extent.
- `fastsar.pfa2` imports JAX when a polar-format program is built, not when the module is imported. The images of
  `form_cphd` and `process_cphd` are bit for bit those of 0.3.0 on the CPU.
- Polar format's stages on a TPU (`quicklook` and `form_image(algorithm='pfa')` on the `tpu` and `jax` backends)
  compile in a sixth of the time, and a process's first image no longer waits two minutes. On a TPU v6e the
  Panama image's first call takes 19 s instead of 120 s, and a 252-megapixel Capella image's 32 s instead of
  133 s. Two forms took the TPU's compiler long. The positions of a read fused with its weights: the final
  read along the columns compiled for 53 to 67 s and the azimuth stage for 15 s; the positions are now formed
  apart (2 to 4 s). Transforms of many rows: a transform's compile time grows with its rows (7 s for 2,688 rows
  of 18,432 samples, 0.8 s for 16), so the stages transform in a loop over chunks of 16 rows and read in chunks
  of at most 128 rows. A large array's blocks are written into their piece in place, not joined by a
  concatenation (3 s to compile on a TPU v5e). Later images are faster too: 1.4 to 1.5 s instead of 1.6 s
  (Panama) and 6.1 s instead of 6.2 to 6.7 s (Capella). The images are unchanged: -68.9 and -69.1 dB from the
  C++ stages.
- The memory plan of the stages on a JAX device counts four blocks of temporaries beside the arrays, not three:
  with its pieces joined by concatenation the Capella image peaked at the arrays and 3.7 blocks on a TPU v5e, and
  with its blocks written in place at 2.7. On the v5e's 16 GB the Panama and Capella images keep every array on
  the device (peaks of 4.6 and 10.1 GB of a 15.2 GB budget); a 587-megapixel image keeps two arrays on the host,
  with a note.
- `backend='cuda'` asks CuPy alone for a GPU; it imported JAX to look for a TPU, a third of a second of a process's
  first call.
- Images and quick looks come back from a GPU into page-locked blocks that the next one takes when its size is
  within a factor of two, instead of locking memory of their own size each time (about a second per gigabyte).

### Known issues

- On a machine whose JAX is built for CUDA, a process that starts JAX on the GPU and then makes the CPU JAX's
  default device cannot run 0.3.0's polar-format program (`FASTSAR_PFA_PROGRAM=jax`): its CUDA gather is handed
  arrays that lie on the CPU, and CuPy raises a `TypeError`. `tests/test_pfa_paths.py::test_program_choice` fails
  that way on GPU instances when it runs after `tests/test_api.py`. The default polar format is not affected.
- `tests/test_quicklook.py::test_cuda_gives_the_device_back` fails in the full suite on an Nvidia L4, A100 and
  H100 (with its own module it passes on an L4 and on an RTX PRO 6000). The test limits CuPy's memory
  pool to a few megabytes, sized from cuFFT's work areas as it measures them: on the L4 and the H100 a formation
  then runs out of the pool (by 0.5 MB on the L4), and on the A100 the competing transform the test sets up needs
  no work area, so its premise does not hold. Formation at ordinary device memory is not concerned: every record
  image of this release formed on these devices.

## [0.3.0] - 2026-11-14

### Added

- Terrain-informed focusing (`fastsar.terrain`, `process_cphd(..., dem=, geoid=)`). A scatterer above or below the
  image plane is displaced (layover) and, on a curved track, defocused by a phase across the aperture that is
  proportional to its height and to the track's curvature out of the slant plane. `terrain.focus` computes that
  phase from the antenna positions and a DEM, with nothing estimated from the image, and removes it from the
  baseband ground image before the data-driven autofocus, on the device that holds the image (NumPy, CuPy, JAX):
  in strips along azimuth, each pixel corrected for the height it shows (interpolated between the corrections
  for a few heights that span each column's heights within the strip), and with the range walk, the part of the
  phase that scales with frequency over the band, removed through each row's spectrum. Against exact
  backprojection onto the DEM's surface (the rms of the complex difference over that of the exact chip) a Capella
  spotlight of Mount Etna, with 1,690 m of relief, gives -49 to -52 dB on chips 500 m above the plane, 300 to
  600 m below it within one chip, and 1,050 m below it (2.8 to 6 rad of phase), where the plane's image is within
  -51 to -52 dB of exact backprojection on the plane; a correction per column with the height averaged over
  strips and the phase at the center frequency alone gave -25 to -33 dB there. Over 72 chips drawn by phase and
  slope the median is -50 dB and the worst -45 dB (that correction: -35 and -25 dB). On a Capella spotlight of
  Kilauea the chips reach -53 to -55 dB at 1.1 to 2 rad (before -35 to -50 dB), and -46 dB in the collapsed
  caldera with a 2019 lidar surface (before -29 dB). The image stays on its plane,
  with its geolocation and its SICD projection; the product records the step in `out['terrain']`, a note,
  `timing['terrain']` and an `ImageFormation.Processing` element of the SICD. `dem` is a GeoTIFF (or a list of
  tiles), a function of latitude and longitude, or a number; a file needs `geoid`, the geoid's height above the
  ellipsoid at the scene (`terrain.as_dem`; tiles on one grid, as adjacent Copernicus tiles are, are joined into
  one raster so that heights interpolate across their seams, here and in `products.read_dem`, which takes a list
  of tiles too), and a DEM whose median over the image is off the scene height by more than its relief explains
  raises `terrain.TerrainWarning`. `terrain.heights` gives the surface each pixel shows through layover,
  `terrain.phase_error` and `terrain.coefficients` the exact model, and `terrain.surface_points` the points at
  which `fastsar.backproject` forms the image on the surface itself
  ([docs/product-options.md](docs/product-options.md#terrain-informed-focusing)). Spotlight collections only;
  results without a `dem` are unchanged. The correction is made on the ground image as formed, before any
  resampling, so it serves the default ground-plane SICD, the slant-plane SICD and the SIDD alike, and it leaves
  the scale factors of the `Radiometric` block as they are.
- `process_cphd` on moving-beam collections (stripmap, sliding spotlight) takes the weightings, autofocus and the
  quality areas that 0.2.0 refused there ([docs/product-options.md](docs/product-options.md#moving-beam-collections)):
  - `weighting='uniform'` (a rectangle over each pixel's processed azimuth band, no frequency window),
    `'taylor'` (the Taylor window along frequency and over that band) and `'sva'` (the uniform image at twice
    Nyquist of both bands, cut to the same rectangle at every pixel and apodized on the ground grid). Apodization
    is refused, with the reason, where the squint shears the range band by more than 10% of its width, the ground
    range band changes by more than 5% across the swath, or the azimuth band differs by more than 10% over the
    scene. The defaults are a spotlight's, `'uniform'` for a SICD and `'sva'` for a SIDD; a SIDD whose weighting
    was not given is Taylor weighted where apodization is refused, with a note that says why, and
    `weighting='sva'` raises a `ValueError` there.
  - `autofocus='quadratic'` and `'spatially_variant'`: map drift on blocks along the track no longer than half
    the footprint of the synthetic aperture, each under the guard of the spotlight modes, tied together by a
    robust local fit along the track and across the swath, and removed with a cross-faded correction
    (`moving.autofocus`). The guard's contrast test measures its scatter over cells along and across the track,
    as many as the corrected rows hold. The phase gradient modes are refused on a moving beam.
  - `area='tasked_quality'`, an RNIIRS and `'black'`: the tasked extent along the track, and in ground range as
    far as the criterion holds for the moving beam's own gain and receive windows. `'black'` ends at
    `black_sigma0_db` as for a spotlight, and the areas follow the pointing the data chose for the antenna
    pattern (below): where no pattern is trusted they are refused with a spotlight's reason.
- `fastsar.moving`: the baseband step of a moving-beam image, exact at every pixel on both axes for any squint or
  slide of the beam (`baseband`), the spectrum of the image from the collection (`spectrum`), `band_limit` and
  `autofocus`, on NumPy, CuPy and JAX arrays. On JAX's device everything is float32, complex64 or int32, as a TPU
  needs: the baseband phase is the sum of two vectors the host solves in double and a remainder of a few radians
  the device computes, to 2e-5 rad at 600 km, and every stage runs in blocks sized to the device's memory
  (`FASTSAR_JAX_BLOCK_MB`), with an image the device cannot hold kept on the host and passed through it.
- `form_cphd(..., azimuth_window=)`: the per-pixel azimuth window of a moving beam, `'hann'` (the default, as
  before), `'taylor'` or `'uniform'`; `patches.form_mosaic(..., amask=)` cuts a window at the edge of the band.
  The step this leaves at the edge is placed per final subaperture of the former, and every backend places it at
  the same pulses: under such a window the jax and tpu backends, which pad a patch's pulses and range gate to the
  sizes their compiled programs are shared at, lay the patch out as the cpu and cuda backends form it and apply
  the weight in their form, in one final stage instead of three (`ImageFormer(padded=)`,
  `ffbp2.make_plan(pulse=)`).
- Radiometric calibration in the SICD. `process_cphd` writes the `Radiometric` block of a spotlight SICD when the
  CPHD file supports it, and only then: `NoiseLevel` (ABSOLUTE) and `RCSSFPoly`, `SigmaZeroSFPoly`,
  `BetaZeroSFPoly` and `GammaZeroSFPoly`, by SICD's definitions. With `PTRef` and `PNRef` in the file both the
  signal and the noise level are calibrated; with `PTRef` alone (Umbra) the noise level is the noise power
  measured from the phase history, and the product's notes say so; without `PTRef` (Capella) there is no block,
  and the notes say why. An `'sva'` product and a moving-beam collection get none. The factors follow the antenna
  gain over the image as 2-D polynomials, since the image is not corrected for the antenna pattern, and the notes
  state their order and residual. `out['radiometric']` holds what was written;
  `rgiqe.calibration`, `rgiqe.reference_levels` and `rgiqe.support_area` are the pieces
  ([docs/product-options.md](docs/product-options.md#radiometric-calibration), with the simulator's accuracy
  and the comparison with a vendor's SICD). The radiometric model's time is the `radiometry` entry of `timing`
  (for the quality areas it was part of `form`).
- The antenna pattern's pointing is decided by the data (`Radiometry.pointing`, `Radiometry.footprint`). The
  beam's footprint is measured from the range-Doppler power of a few hundred pulses and compared with the modeled
  gain. The file's antenna frames are used where they pass (the fitted beam center within 0.4 of a half-power
  radius of the modeled one). Where they fail, the same pattern is tried with each pulse's boresight on that
  pulse's scene reference point, where a tracking beam is steered, and used if it passes. Where neither passes
  the model has no trusted pattern: the quality areas other than `'tasked'` raise a `ValueError` and the scale
  factors of the `Radiometric` block are constants. A scene that shows no footprint keeps the file's pointing,
  with a note that it is unverified. A moving beam is checked the same way, once, on the pulses of the middle of
  the strip: its echoes are referred to each pulse's own scene reference point, so the model takes the antenna's
  frame at the pulses it measured and the ground around their reference point (on a Capella stripmap the file's
  frames pass with the fitted center on the modeled one, at a correlation of 0.85). A beam whose center turns
  between the measured blocks of pulses (a sliding spotlight) shows no one footprint and is not checked: the
  file's pointing is kept, unverified. Of seven Umbra collections
  five fail as their files point them (0.65 to 1.00 radii; the frames put the boresight 1.4 to 1.6 km ahead of
  the scene reference point) and pass on the reference point (0.12 to 0.31), and two lie halfway and pass
  neither (0.44 to 0.55); on one of the five the black area
  moves from 7.90 x 9.45 km to 7.75 x 9.05 km, centered on the reference point, and the tasked-quality area from
  7.65 x 6.75 km to 5.95 x 6.70 km. The tolerance was set against the brightness of the formed images, which
  follows the gain on the reference point at +0.70 to +0.80 dB per dB over ground of low texture for the five,
  and the gain as the file points it at +0.31 and +0.45 for the two
  ([docs/product-options.md](docs/product-options.md#the-antenna-patterns-pointing)).
- The beam's width is measured from the same footprint (`Radiometry.footprint['width']`): the measured width over
  that of the modeled two-way beam, along the antenna's X and Y axes, where the clutter stands 6 dB over the
  noise in the map. It is a record and does not change the model. A pattern applied once where the antenna
  applies it on transmit and on receive would read 1.41; the seven Umbra collections read 1.07 across the track
  (standard deviation 0.07) and 1.05 along it (0.05).
- The clutter factor of the `Radiometric` block uses the samples' own density in spatial frequency
  (`rgiqe.clutter_gain`): pulses spaced unevenly in angle moved a simulated sigma zero by up to 0.1 dB under a
  Taylor window.
- `sim.write_cphd(..., pt_ref=, pn_ref=, beam=)` writes the reference levels and an antenna block, and
  `sim.beam_gain` gives the matching gain of simulated scatterers.
- Several collections of one scene ([docs/stack.md](docs/stack.md)). `process_stack(cphds, output, product=)`
  forms each collection on one Earth-fixed ground grid, registers them and writes the incoherent average as a
  SIDD (`'mean'`), or the coherence or the change of a pair as a GeoTIFF. The collections are read and formed one
  at a time, and the stack stages run where the images are (all cores, CuPy, JAX). A stack product carries no
  radiometric calibration, and its `dem` is the surface of an interferogram: terrain-informed focusing works on
  one collection's own axes and is not applied to a stack.
- `form_cphd(..., grid=, shift=)` and `process_cphd(..., grid=)`: a collection formed on an Earth-fixed ground
  grid (`stack.ground_grid`, or an earlier product for its pixels) in place of its own, and on that grid
  displaced by a translation. Products record the grid. `process_cphd` on a grid keeps its defaults where they
  apply: the SICD is unweighted, and the SIDD, whose apodization a grid rules out, is Taylor weighted with a note
  (`weighting='sva'` by name, the quality areas, the slant plane and a `dem` are refused). A SICD on a grid
  carries no `Radiometric` block. A moving beam on a grid along its track is processed as on its own grid; on
  another grid the product is the image as formed there, with a note.
- `fastsar.stack`: `ground_grid` and `as_grid`; `register` (one translation per image from the detected images'
  cross-correlation, with its significance and the residual shifts of tiles) and `shift_image` (the translation
  applied by a phase ramp on the baseband spectrum); `mean` (with the equivalent number of looks measured on
  homogeneous tiles and optional brightness equalization); `coherence` (on the common band of the two spectra,
  with a linear fringe removed and the estimator's floor measured on the pair) and `change`; `baseline` (whether
  a pair is inside the critical baseline, from the per-pulse parameters alone).
- Coherent pairs ([docs/stack.md](docs/stack.md#coherent-pairs)). `stack.common_support(a, b)` gives, from two
  collections' geometry, the pulses and the frequencies of each that cover the part of the ground spectrum both
  have, and `form_cphd(band=)` takes the frequencies (one pair, or one per pulse) beside `aperture=`: the samples
  outside get no weight and the window spans the selection, along the aperture as a function of the look
  direction, so two collections cut to one support carry one weighting. `process_stack` forms the two
  collections of a pair product that way. With apertures displaced by 30% the coherence of stable surfaces was
  0.56 untrimmed, 0.63 with the images cut to their common band and 0.81 formed on the common support.
- `stack.interferogram` (the phase and coherence of a pair, one linear fringe and an optional surface's
  topographic phase removed, with the height of ambiguity), `stack.coherent_sum` (with its gain as measured) and
  `process_stack(product='interferogram' | 'coherent_sum')`. `stack.change` also returns the coherence the two
  brightnesses allow and the fraction of the pixels that can show change which do.
  `stack.register(coherent=True)` refines a translation on the complex images. `stack.baseline` reports the
  overlap in range at equal look direction, how much of a square aperture the two whole apertures share, and
  the height of ambiguity.
- `stack.coherence(fringe='tiles')` gives a tile its own fringe only where the peak of the tile's interferogram
  spectrum stands clear of noise (`fringes_found`); other tiles take the image's.
- `write_sidd(..., collections=, product_class=, product_type=, extensions=)`: a SIDD made from several
  collections holds one `ExploitationFeatures` `Collection` per input.
- `ImageFormer(..., range_gate=)`, also on `form_image` and `form_cphd`: the phase history gated in range to the
  image's swath before formation. On the cuda backend the gate sizes its blocks to the device memory that is free
  (`fastsar._xp.cuda_budget`), and where other work has filled the device it runs on the host on all cores, with
  a note in the product. `form_cphd(aperture=(first, last + 1))`: the pulses to use.

### Changed

- README and docs carry the 0.3.0 release records, measured at the tag on the six devices of the 0.2.0 records.
  The images of the three Umbra collections and the five Capella collections are bitwise those of 0.2.0, and the
  median change in time is -1.3 to +0.6% per device; the largest single changes are stated in
  [docs/performance.md](docs/performance.md).
- The defaults of `process_cphd` (a change of behavior from 0.2.0). The default SICD is now on the ground plane
  and unweighted: `plane=None` is `'ground'` for every product, and `weighting=None` is `'uniform'` for a SICD
  (`'sva'` for a SIDD, as before). 0.2.0 wrote a slant-plane SICD with Taylor weighting, and
  `process_cphd(cphd, output, plane='slant', weighting='taylor')` reproduces it. The ground plane is the plane
  FastSAR forms on, so the default product is the image as formed (`Grid.Type` PLANE, `Grid.ImagePlane` GROUND,
  rows along ground range away from the radar, the view from above); most producers deliver slant-plane SICDs,
  and [docs/product-options.md](docs/product-options.md#the-ground-plane-sicd-the-default) lists what a consumer
  that assumes one should check. No weighting leaves the choice of an apodization to the user of the complex
  image. Since apodization runs on the slant plane, a SICD with `weighting='sva'` and no `plane` is a slant-plane
  SICD as before, with a note in the product that says so; `plane='ground'` with `'sva'` raises a `ValueError`.
  The defaults of a SIDD and of `form_cphd` are unchanged. A moving-beam collection takes the same defaults (the
  next entry).
- The noise measurement of `rgiqe.Radiometry` is bounded and no longer reads the file a second time from
  `process_cphd`: about 8 million samples at most (64 pulses of an Umbra collection with 120,736 samples per
  pulse, 0.03 dB from the level of 512), taken from the phase history in memory (`Radiometry(..., history=)`). On
  that collection the whole radiometric model, with the check of the antenna block, takes 0.55 to 1.2 s on 16
  cores where that of 0.2.0 took 0.8 to 3.6 s, and it no longer slows by orders of magnitude on a host whose
  cores are oversubscribed.
- `area='black'` ends where a scene of sigma zero -10 dB has a signal-to-noise ratio of 1, ambiguities counted as
  noise: where the noise-equivalent sigma zero plus the ambiguity level reaches -10 dB. In 0.2.0 the reference was
  the RGIQE's scene (0 dB for a co-polarized channel), which put the edge about 10 dB further down the beam, past
  where most terrain shows anything. `process_cphd`, `rgiqe.area_mask` and `rgiqe.area_bounds` take
  `black_sigma0_db=-10.0`, and `black_sigma0_db=0.0` gives the area of 0.2.0 for a co-polarized channel. The
  RNIIRS areas (`'tasked_quality'`, a number) keep the RGIQE's reference, so that an RNIIRS computed here is the
  one sarpy's `PREDICTED_RNIIRS` states; `'black'` therefore no longer contains every RNIIRS area, only those whose
  threshold needs an SNR of at least 10 dB of the reference scene. `Radiometry.snr(..., sigma0_db=)` gives the
  ratio for a scene of any sigma zero. The areas of a moving beam, new in this version, use the same reference.
- `process_cphd` on a moving beam (a change of behavior from 0.2.0, which wrote `form_cphd`'s image: Taylor
  weighting along frequency, a Hann window over the azimuth band, no autofocus). The defaults are now those of a
  spotlight: the SICD is unweighted (`'uniform'`: a rectangle over each pixel's azimuth band in place of every
  pulse of a patch, and no frequency window), the SIDD is apodized (`'sva'`, or Taylor weighted with a note
  where apodization is refused), and autofocus is `'quadratic'`. `weighting='taylor'` weights the azimuth band
  with the Taylor window in place of the Hann window (a main lobe 18% narrower, a peak sidelobe 3.5 dB lower).
  The product is at baseband (0.2.0 gave the image as formed), and its SICD states a band centered at zero. The
  SICD of 0.2.0 is `products.write_sicd(path, form_cphd(cphd))`; the nearest product of `process_cphd` is
  `weighting='taylor', autofocus=False`. The default spacing along the track follows the azimuth band of
  the image, which is wider than the beam's Doppler band over the platform's speed wherever the footprint moves
  slower than the platform (1.10 times on a Capella stripmap, 5.8 times on a sliding spotlight; 0.2.0 sampled
  both for the narrower band), and the `bandwidth` entry of the product states that band. An autofocus that was
  applied is recorded in the SICD as `AzAutofocus` SV. A grid smaller than one patch is formed as a single patch
  of its own size. `form_cphd` itself gives the image of 0.2.0 for the same arguments.

### Fixed

- `process_cphd` stated, and sampled for, an azimuth band the image does not have on a sliding spotlight whose
  scene reference points (SRPs) move slower than its beam. On a Capella C10 sliding spotlight (2024-04-05) the
  default SICD of a 1 by 3 km cut stated 11.29 cycles/m and was sampled at 0.083 m. Its SRPs move 612 m/s along
  the track at the scene center, and the beam, as the file's antenna block points it, 1,061 m/s: the processed
  spread about the SRPs took each pixel through pulses up to 0.0149 in sin(look) from the boresight, beyond the
  0.0111 the PRF samples, which hold no echo of it. The image showed it: the -3, -6 and -10 dB widths of its
  azimuth spectrum were 3.35, 5.2 and 7.0 cycles/m, against 3.8, 5.3 and 6.9 predicted from the boresight's
  motion and the file's pattern and 6.0, 8.5 and 11.0 from the SRPs'. Where the SRPs' spread takes the tasked
  area beyond the band the PRF samples about the antenna's two-way boresight, the boresight is now the beam
  center (`moving.antenna_sine`; a note beginning `beam center:`), and the product states the band the beam
  gives, sampled at 0.96 of its reciprocal as before: 7.76 cycles/m at 0.120 m on that cut (8,324 rows for
  12,024). Its spectrum fills that band and ends at the edge (98% of the energy within 6.9 cycles/m, 0.06%
  beyond 7.76, against 4.4% before), and the formation takes 14.5 s on the GPU for 21.7 s. The vendor's SICD
  processes 2.5 cycles/m of it. The C09 sliding spotlight and stripmap and the C14 sliding spotlight of the
  documentation keep their SRPs and are the same to the bit; `form_cphd` keeps the SRPs. The brightest returns
  of the C10 scene are specular (each lit over 0.3 to 1.2 cycles/m of the band) and are 0.5 to 5.4 m long along
  the track with either beam center (docs/product-options.md, Real collections).
- `process_cphd(..., sicd=)` on a moving beam took the vendor SICD's azimuth band (`Grid.Col.ImpRespBW`) as the
  spread of a pulse about its SRP, which a footprint moving at a fraction of the platform's speed widens at a
  pixel by the inverse of that fraction: 11.29 cycles/m stated and formed for the vendor's 2.50 on the Capella
  C10 sliding spotlight (sampled at 0.083 m for the vendor's 0.399 m, through pulses the beam does not light),
  6.98 for 1.23 on the C09 sliding spotlight of 2024-08-29, and 1.37 for 0.77 on a C09 stripmap of 2024-09-23
  whose SRPs also lag its beam. The product now has the vendor's band: ImpRespBW wide at each pixel about the
  pixel's center of aperture (`Grid.TimeCOAPoly`, seen from `Position.ARPPoly`), which on both sliding
  spotlights moves with the antenna's footprint (1,075 and 1,067 m/s), not with the SRPs (612 and 1,290 m/s). A
  SICD whose center of aperture does not move along the track takes the beam center of the product without a
  SICD. On the 1 by 3 km cuts the products state 2.505, 1.228 and 0.767 cycles/m, and their azimuth spectra fill
  that band and end at its edge (-6 and -10 dB widths 2.49 and 2.52, 1.23 and 1.24, 0.76 and 0.77; 0.3 to 0.4%
  of the energy beyond it). The vendor's spacing is kept where it samples the band at the top of the frequency
  band (the stripmap's 1.04 m) and replaced by 0.96 of the reciprocal of that band where it does not (0.371 m
  for 0.399, 0.758 for 0.814). The C09 sliding spotlight's brightest points are 0.95 m long along the track
  (the vendor's image: 0.87 m), and 20 stand 25 dB over their surround. A note beginning `azimuth band:` gives
  the band and its center, and another says where the band reaches pulses the beam does not light.
- Forming a patch much longer on one side than the other (832 by 96 pixels in tiles of 32: a narrow cut sampled
  finely) failed with "1 levels cannot split 832 pixels into tiles of 32": the levels were chosen for the short
  side. A patch now takes at least the levels its long side needs (`patches._levels`); other patches are formed
  as before.
- The cuda backend refused an image narrow in range from a wide-band collection ("the cuda backend's first-level
  window ... exceeds the GPU's shared memory", for example a 2 km image of a collection with 76,032 samples per
  pulse). Such a history is now gated in range to the image's swath first, on the device where it has room and
  on the host otherwise, with a note in the product; the image equals that of the whole history to -63 dB
  (measured against the cpu backend).
- Writing a NITF file could fail with "BufferError: cannot close exported pointers exist" on a heavily loaded
  host, when a worker thread still held its last block of the file's memory map as the map was closed. The
  workers now reach the map through a holder that is emptied before the map is closed.
- `fastsar._xp.device(a, 'cuda')` returned before a page-locked host array (the image a cuda former returns) had
  been read, so that writing the host array afterwards changed the device copy. No path of 0.2.0 wrote it. The
  copy is now complete when the call returns.
- The CPHD reader refused a file whose added per-vector parameter states its Size in bytes where the standard
  counts 8-byte words (a Capella spotlight of 2023: RefTime, F8, Size 8 at the end of a 280-byte vector). Where the
  Size equals its format's bytes and fits only as bytes, it is read as the format's words, with a warning.
- The cpu backend's first level in pulse blocks (the path it takes when memory is short) raised a shape error when
  a block of output rows lay wholly past the last pulse (the pulse filter's halo), as on a long sliding spotlight
  under a memory limit. Such a block reads zeros.
- `stack.coherent_sum` read its noise on the darkest ground of the scene, which can be ground the two images share
  (a desert playa): it adds coherently, and the measured gain fell short of what the pair's coherence gives (1.18
  dB for 2.11 on a Capella pair of the Black Rock Desert). The noise is now read on dark ground that is
  incoherent, where the coherence over 31 x 31 pixels is at most twice that estimator's floor on the pair
  (`gain['noise_reference']`, `gain['floor31']`). On three seen pairs the noise gain is 2.97 to 2.99 dB (3.01 for
  pure noise), and on a desert pair the signal-to-noise gain moved from 1.89 to 2.29 dB, against 2.25 expected.
  The gain the sum is expected to reach (`gain['expected']`) now counts the two images' noise as measured on that
  ground: 10 log10(2 (1 + g) / (1 + r)), r the second image's noise as added over the first's (`gain['noise_ratio']`),
  which is 10 log10(1 + g) when they are equal (`gain['expected_equal_noise']`). On a Capella pair of the Black Rock
  Desert whose second image is 1.2 dB noisier, the measured gain is 1.29 dB and the expectation 1.46 dB (2.11 dB for
  equal noise).
- The cuda backend could run out of device memory after its range gate (new in this version) on a long
  wide-band collection: the gated history stayed on the device and the former copied it into its planes beside
  it (a Capella sliding spotlight of 150,162 pulses and a 1,024-pixel image on a 24 GB L4). The gate's transform
  plans are released, and a gated history whose planes the former would stream from the host is given to it from
  the host; the image is the same to the bit.
- The cuda backend at `precision='float16'` could run out of device memory at the very end of a formation that
  fit: the image was scaled back from the half range into a new array while the padded image and an uploaded
  phase history were still on the device (a Capella spotlight of 94,513 pulses by 38,400 samples on a 24 GB L4).
  The image is now scaled in place; the pixels are unchanged.
- Under a memory limit (a container, a systemd scope, a batch job) the memory FastSAR took as available was the
  limit less the group's usage with its page cache counted, so that a collection just read from disk counted
  twice and `form_cphd` could refuse, with "... GiB is available", an image that fit. The group's file cache,
  which the kernel gives back before it enforces the limit, is no longer counted (`memory.host_available`).
- The autofocus of a moving-beam product without weighting (the default SICD of 0.3.0) could miss a large error:
  on a Capella sliding spotlight it found an injected quadratic error of 5 rad and not one of 15 rad, which the
  Taylor-weighted product of the same collection found. `moving.autofocus` now estimates on a Taylor-weighted
  copy of the columns it reads (along the track and across range) and corrects the image as it was delivered,
  and its guard counts a block only when the iteration of its estimate has settled (`taper=`, `range_band=`,
  `info['settled']`, `info['capture']`).
- `moving.autofocus` declined a moving beam whose brightest return is not a point. On a Capella C14 sliding
  spotlight (2025-02-19) seven of the eight sets of columns of both blocks agreed on 2.2 rad, and the eighth,
  which holds a specular return 51 dB over the median pixel (86 to 92% of its band in one quarter, one look 8 to
  54 times as bright as the other), read -6.9 rad and carried the estimate of all columns to -6.5 rad. The
  guard's first test compared that estimate with the sets' median and declined every block, as the collection
  came and with 2, 5 and 15 rad injected. Where the estimate of all columns lies off the median and the sets
  far from it are no more than a quarter, the estimate is now made again from the columns of the sets that
  agree, and the sets again from it, under the same test (`info['pooled']`). The injected errors are found to
  within 0.08 rad and the points return to 1.001 to 1.004 times the delivered product's width; the second test,
  the guard's promise of no harm, is unchanged, and blocks that passed the first test are untouched (the C09
  sliding spotlight and stripmap of the documentation give the same products to the bit). Relief is not the
  cause: the GLO-30 surface under the cut varies by +-7 m, +-0.2 rad.
- `docs/products.md` said that two passes formed onto one grid are coregistered by construction; that holds for
  the geometry as known, and real repeat collections lay 9 to 22 m apart. `products.coherence` gave its bias for
  independent pixels; the note now states the measured floor of oversampled images.

### Known issues

- Polar format on two Umbra spotlight collections of 2023 (UMBRA-04 and UMBRA-05 over Myra, North Dakota) differs
  from exact backprojection by -24.9 and -24.4 dB, where most collections checked give -26 to -33 dB. 0.2.0 gives the
  same images.
- A moving-beam collection can carry its own quadratic phase error (about 3.1 rad on a Capella sliding spotlight
  of 2024 near Tampa). The default product removes it with autofocus; a product made with `autofocus=False` keeps
  it, and its points are then wider than the stated band gives (1.7 reciprocal bands where the antenna pattern
  alone gives 1.04).
- Range widths follow the range spectrum the collection holds: on a Capella stripmap of 2024 whose spectrum falls
  by 2.3 dB over the outer 15 per cent of the band at each edge, they are 1.06 times those of a flat band, as
  that spectrum predicts.
- On a moving beam, quadratic autofocus finds errors of 2 to 15 rad on the collections checked, within 0.1 rad.
  Where an image's contrast rests on a few bright returns, an error that also moves them along the track (its
  linear part) leaves the corrected image's contrast a few per cent under the original's (0.953 at 15 rad on a
  Capella sliding spotlight of 2025), with the points' widths restored.
- Some scenes have no compact points: the brightest returns of a Capella sliding spotlight of 2024 over Yerevan
  are lit over 5 to 13 per cent of each pixel's aperture and are 0.5 to 8.5 m long along the track in any image
  formed from the whole aperture. Exact backprojection gives the same lengths.

## [0.2.0] - 2026-11-10

### Added

- `read_cphd(..., ref_freq=)` for CPHD 0.3 files with `RefFreqIndex` set: the reference frequency the file omits is
  added to `Fx0`, and `ref_freq=0.0` asserts that the producer wrote absolute frequencies despite the flag. Such files
  are still refused without it, and the refusal now reports the file's `Fx0` range. From `form_cphd`, pass
  `reader_options=dict(ref_freq=0.0)`.
- `process_cphd(cphd, output, product=, area=, plane=, autofocus=, weighting=, remap=)`: from a CPHD file to a SICD
  or a SIDD on disk, with the processed area, the image plane, the autofocus, the sidelobe weighting and the
  display remap as options ([docs/product-options.md](docs/product-options.md)). The defaults are the tasked area
  and a slant-plane SICD with Taylor weighting and quadratic autofocus; a SIDD defaults to the ground plane,
  spatially variant apodization and the NRL remap. `form_cphd` and its defaults are unchanged.
- Slant-plane products (`fastsar.planes`). A spotlight image is formed on the ground plane on axes along the line
  of sight (`form_cphd(axes='los')`), brought to baseband exactly (`planes.deramp`) and resampled to the slant
  plane of a SICD with `Grid.Type` PLANE (`planes.to_slant`), by two one-dimensional passes of band-limited
  interpolation (`fastsar.resample`). `planes.to_ground` goes the other way. `products.sicd_meta` and `write_sicd`
  take the slant-plane and baseband products.
- Processed area by image quality (`fastsar.rgiqe`): the radar generalized image quality equation on the
  collection's own antenna pattern and noise level gives the region at least as good as the tasked area, the
  region above a given RNIIRS, or everything with a signal-to-noise ratio of at least 1. Pixels of the rectangular
  product outside the area are 0.
- Autofocus on the image (`autofocus.image_autofocus`): a global quadratic phase error by map drift, phase
  gradient autofocus, and a spatially variant correction estimated on overlapping blocks. A correction is applied
  only when the contrast of the whole image rises and, for the two global modes, the parts of the image agree on
  the estimate; otherwise the image is left as formed and `autofocus_info['reason']` says why.
- Spatially variant apodization (`weighting.sva`) on the slant plane at twice Nyquist, with the trim of the phase
  history that makes the spectrum a rectangle (`weighting.keystone`).
- SIDD output (`sidd.write_sidd`, SIDD 3.0 or 2.0) and the display layout (`sidd.shadows_down`,
  `sidd.to_display`): range increases down the rows and the view is the one from above, for either look side.
- The remaps of the NGA MATLAB SAR Toolbox (`fastsar.remap`: `nrl`, `density`, `brighter`, `darker`,
  `highcontrast`, `pedf`, `log`, `linear`), checked against the toolbox run in Octave.
- The stages after formation (baseband, autofocus, resampling, apodization, remap) take the image as a NumPy,
  CuPy or JAX array and run where it lives, so a GPU or TPU run keeps the image on the device until it is written.
- On the cuda backend the stages after formation size their blocks from the free device memory
  (`FASTSAR_CUDA_BLOCK_MB` overrides it), and `process_cphd` keeps on the host the images of a product that the
  device cannot hold together, passing them through the GPU in blocks: the same pixels, with a note in the
  product (`memory.cuda_plan`; `docs/performance.md`, Memory).
- `python -m fastsar.doctor` (also the `fastsar-doctor` command): reports which backends this machine can run and
  prints the command that installs each missing piece, from the C++ compiler of the CPU kernels to the CuPy build
  for the GPU driver's CUDA version; `--install` runs the pip commands among them. It also reports the CPU kernels
  in use (a native build, or the prebuilt level), and says when a compiler would let the CPU backend use vector
  extensions the prebuilt level leaves out.
- Platform wheels with prebuilt CPU kernels for Linux x86-64, Linux 64-bit ARM and macOS on Apple silicon: the CPU
  backend runs on a machine with no C++ compiler. On x86-64 the kernels are carried at the levels x86-64-v2,
  x86-64-v3 (AVX2) and x86-64-v4 (AVX-512), and the best one the processor runs is loaded. The prebuilt objects
  need no OpenMP runtime: their loops run on threads kept between calls (`par.hpp`), and `OMP_NUM_THREADS` sets
  their number. Where a compiler is present the kernels are still compiled on first use for the exact processor,
  and a compiler that cannot build one (no OpenMP runtime, GCC before 12 on ARM) falls back to the prebuilt
  kernel. `FASTSAR_KERNELS=native` or `prebuilt` forces one of the two, with no fallback to the other
  ([docs/performance.md](docs/performance.md#cpu-kernels-native-and-prebuilt)). Other platforms install the source
  distribution and compile as before. `.github/workflows/wheels.yml` builds the wheels with cibuildwheel and tests
  each one in a container without a compiler and with one.
- The stages after formation on a TPU. `planes.to_slant` and `planes.to_ground` of a JAX image on a TPU read the
  samples a block of 16 or 32 output samples needs as one row of a table of the line's windows, where a TPU does
  an indexed load per tap at only about 1e8 a second (`fastsar/resample_jax.py`; `FASTSAR_RESAMPLE_JAX=blocks|gather`,
  `blocks` by default on a TPU, `gather` elsewhere); `remap.nrl` and `remap.percentile` find their order
  statistics from counts of the pixels below thresholds (`FASTSAR_REMAP_JAX=count|histogram`); a complex image
  leaves the device as its two real planes; every stage bounds its temporary arrays on the device; and
  `process_cphd` keeps on the host the images of a product that the device cannot hold (an image written there is
  there twice while its blocks are joined) and passes them through it in blocks, with a note in `out['notes']`
  (`FASTSAR_JAX_BLOCK_MB` overrides the device memory counted on, by default nine tenths of what is not in use).
  A complex image is handed to the per-block programs as its two real arrays: a TPU converts a complex argument
  at every call, which made the resampling's cost per pixel grow with the image. On a TPU v6e a 1,155 Mpx slant
  image at twice Nyquist (9.2 GB) is made in 9.8 s and apodized in 4.0 s with 22 GB of the 31 GB device in use at
  the peak. On a TPU v5e a 23 Mpx image goes to the
  slant plane in 0.57 s, a 49 Mpx slant image at twice Nyquist is made in 0.89 s and warped back to the ground
  with the cubic kernel in 0.24 s, within -90 dB of the CPU kernel's result, and a 196 Mpx slant image is
  apodized, detected and projected on the 16 GB device with 6.4 GB in use at the peak.
- `process_cphd(..., spacing=, extent=)`: the product's pixel spacing, and the tasked area's sides for a collection
  that states no image area.
- `form_cphd(..., axes='los' | 'auto', aperture='auto' | 'square' | 'full')`, and the grid's geometry in its
  output (`plane`, `axes`, `center`, `height`, `graze`, `pulses`).

### Changed

- README and docs carry the 0.2.0 release records, measured at the tag on the six devices of the 0.1.7 records.
  The images of the three Umbra collections are bitwise those of 0.1.7, and the times are within 2.5% of them but
  for three single figures ([docs/performance.md](docs/performance.md)).
- Installation. CuPy with the CUDA runtime libraries is a dependency on Linux x86-64, so that `pip install fastsar`
  alone gives the GPU backend; the `cuda` extra remains as a name for other platforms. An environment that already
  holds another CuPy build should install with `--no-deps`.
- FastSAR no longer uses sarpy at run time: CPHD files (1.0.1, 1.1.0, 0.3) are parsed, SICD and SIDD metadata built
  and projected, and the NITF files written and read by FastSAR's own code (`fastsar._cphdxml`, `_sicdxml`,
  `_siddxml`, `_nitf`), with only NumPy, SciPy and JAX installed. sarpy and sarkit remain in the `test` group as
  independent readers and consistency checkers of the files. The `io` extra is kept, empty.
  - `products.sicd_meta` and `write_sicd` return `fastsar._sicdxml.SICD`, and `sidd.write_sidd` returns
    `fastsar._siddxml.SIDD`, in place of sarpy's `SICDType` and `SIDDType`: attribute access by the XML's element
    names (`sm.Grid.Row.SS`, `sm.GeoData.SCP.ECF.get_array()`, `sm.SCPCOA.GrazeAng`), `None` for an absent
    element, `to_xml_bytes()`. Dates are their XML text (not `numpy.datetime64`), `sm.is_valid()`,
    `sm.derive()` and the other methods of the sarpy classes are gone, and the SIDD object is read-only. A sarpy
    `SICDType` is still accepted wherever a SICD is an argument (it is converted through its XML).
  - `write_sidd(classification=)` takes `'UNCLASSIFIED'` or a dict of the ISM markings where it took a sarpy
    `ProductClassificationType`.
  - The SCPCOA angles use the geodetic vertical at the scene center point, as the standard defines them; they
    differ from sarpy's by less than 1e-4 degrees.
  - A CPHD with a compressed signal block is refused (it was read through sarpy); `meta['tx_time']` and
    `meta['rcv_time']` are in the machine's byte order.
  - A SICD is written at 2.6 GB/s into the page cache where sarpy's writer ran at 0.6 GB/s (12000 x 12000 pixels,
    48 cores).
- `io.read_sicd(path)`: the pixels (a memory map) and metadata of a SICD file.
- `products.sicd_meta`: the fields of each grid direction follow SICD's rules among themselves, so that every SICD
  FastSAR writes passes sarkit's consistency check, on real collections as on simulated ones. DeltaK1 and DeltaK2
  are the band's center less and plus half of ImpRespBW, or the whole sampled band (-1 / (2 SS) to 1 / (2 SS)) for
  a band that wraps around the sampling rate; ImpRespBW is the band measured from the collection where the product
  carries it. Rows run along the grid axis nearer the line of sight (the first axis of a grid on track axes squinted
  past 45 degrees), so shadows fall down the rows. Where the first pulse precedes the collection start the file
  states, the SICD's start is moved to that pulse (its times cannot be negative).
- The readers of CPHD, NITF and SICD files check a file before they use it, and every file that cannot be read
  raises a `ValueError` that starts with the file's path and says what is wrong. Header offsets and sizes are checked
  against the file's length, the blocks' order and each other (the CPHD blocks against the arrays the XML describes,
  the section terminator after the XML block, a NITF's image segments against the SICD's NumRows and NumCols). XML
  that declares a document type or entities is refused. A SICD's root element is found however far into its segment
  it starts.
- `io.read_sicd(path, native=True)` converts AMP8I_PHS8I pixels to complex through the SICD's amplitude table.
- `read_cphd` reads the samples of a CPHD 1.x file from the file's own bytes on all cores, and conjugates and checks them on all cores. The samples agree with 0.1.8's to float32 rounding (2e-7 of the largest), the conversion, the check for
  empty and non-finite samples and the phase ramps along frequency being compiled passes over the rows. Reading
  an 8.7 GB Umbra collection takes 0.74 s where it took 5.9 s, and a 9.2 GB Capella collection 1.14 s where it
  took 13.0 s (48 cores, file in the page cache).
- `products.sicd_meta` arranges the SICD array as the view from above for either look side: rows along range away
  from the radar and row x column upward. For a collection whose grid axis e2 points away from the radar (a
  left-looking pass on track axes) the columns are now reversed with respect to 0.1.8, which wrote the mirror
  image there. `TStartProc` and `TEndProc` are those of the pulses used.

### Fixed

- Memory planning under a control group's limit (a container, a systemd scope, a batch job): the memory available
  was read from the host alone, so a run limited to less than the host's free memory planned for more than it
  could use and was killed. The limit, less the group's usage, now bounds it.
- The CUDA backend on an image narrow in range from a wide-band collection (a range decimation of 55 with a
  403-tap filter on an Umbra collection formed on axes along the line of sight): the first-level kernel's window
  did not fit the GPU's shared memory and the former raised a `ValueError`. The kernel now keeps one copy of the
  window there and reloads the raw samples.
- Polar format on the CPU from an installed wheel or source distribution. `pfa_cpu.cpp`, the C++ kernel of the
  final resampling added in 0.1.7, was not listed as package data, so 0.1.7 and 0.1.8 installed from PyPI raise
  `FileNotFoundError` on `form_image(..., algorithm='pfa')` with the CPU backend (a checkout or an editable install
  has the file, which is why the tests passed). The package data now takes every kernel source, and a test checks
  the list against the files the modules open. Factorized backprojection, the default, was not affected.

### Known issues

- The 2026 Capella spotlight collection named under 0.1.8 still gives the images it gave there (factorized
  backprojection -42.6 dB from exact backprojection on an 8192 by 8192 grid, polar format -17.4 dB). On one more
  collection of 2024 the float16 former overflows the half range, as in 0.1.8, and `precision='float32'` forms it.
- Polar format on one Umbra spotlight collection (2023-10-13, UMBRA-04) differs from exact backprojection by
  -24.8 dB, where the other collections checked give -26 to -33 dB. 0.1.8 gives the same image.
- Quadratic autofocus applies nothing where the parts of an image disagree on the error, which is the case on
  scenes with strong relief off the focus plane (a caldera; estimates from -4 to +3 rad across one scene). The
  image is then the one formed. `autofocus='spatially_variant'` is the mode for such scenes.
- After spatially variant apodization the main lobe measured on 30 compact points of six real collections is
  0.97 of the unweighted width along range and 1.05 along azimuth, with the sidelobe energy 5.3 dB lower.
- A vendor's SICD of the same collection can differ from the FastSAR product by a range offset and an azimuth
  scale that are properties of the vendor's processing ([docs/product-options.md](docs/product-options.md#against-a-vendors-sicd-of-the-same-collection)):
  several Capella spotlight SICDs show an azimuth scale of 4.5e-4 to 4.8e-4.

## [0.1.8] - 2026-10-27

### Added

- `read_cphd` and `form_cphd` read CPHD 0.3, the pre-standard NGA format, in the frequency domain: the frequency
  grid from `Fx0` and `Fx_SS`, the phase sign from `PhaseSGN`, the channels from `Data.ArraySize` (selected by index
  or polarization), the collection details from `CollectionInfo` and the image area from `Global.ImageArea`'s
  corners. A 0.3 file whose frequencies are offsets from an unstated reference frequency (`RefFreqIndex` set) is
  refused, and 0.3's `TropoSRP`, whose units the format does not define, is reported but not applied. `meta`
  carries the file's `cphd_version`. On a simulated collection written as both 1.0.1 and 0.3, the two read
  identically and form images within -123 dB of each other. FastSAR reads each 0.3 channel's vector parameters and
  samples at the offsets the 0.3 layout gives: sarpy's 0.3 reader places channel c's vector block c vectors into the
  file instead of after the earlier channels' vectors, which gives every channel but the first the first channel's
  positions and frequencies, shifted by c pulses, and scales its samples with them. A single channel's
  polarization is also taken from a `Polarization` or `Polarisation` parameter of `CollectionInfo` (as the SARCASTIC
  simulator writes it), and image-area corners that coincide (SARCASTIC writes all four at 0, 0, 0) count as no
  image area. All 168 files of a SARCASTIC v2.0 T-72 data dome (CPHD 0.3, doi 10.5522/04/c.5892392) read and form.

### Changed

- The README, `docs/comparison.md` and `docs/performance.md` give the 0.1.7 release records. 0.1.8 changes only
  the CPHD readers: on the 14 Capella and Umbra collections of the release check it forms images bitwise identical
  to 0.1.7's, at 0.98 to 1.01 times 0.1.7's time, so those records stand for 0.1.8.

### Known issues

- On one 2026 Capella spotlight collection from the open-data archive
  (`CAPELLA_C13_SP_CPHD_HH_20260105024946_20260105024955`), factorized backprojection on an 8192 by 8192 grid
  differs from exact backprojection by -42.6 dB, where the other collections checked give -60 to -62 dB, and the
  polar format differs by -17.4 dB. 0.1.7 gives the same images. The collection has 3047 pulses without samples
  inside its aperture, more than any collection checked before; whether these cause the error is not yet
  established. The fix is planned for 0.1.9.

## [0.1.7] - 2026-10-19

### Changed

- Polar format: the final resampling (the planar-wavefront displacement removed) is a CUDA kernel on GPUs and a
  C++ kernel on the CPU that computes each pixel's apparent position and carrier itself (`FASTSAR_PFA_GATHER=0`
  keeps the JAX gather); the two chirp-z transforms are replaced by direct Kaiser-windowed-sinc resampling of the
  windowed profiles, CUDA and C++ kernels reading the kernel from a table (`FASTSAR_PFA_CZT=1` keeps the
  transforms, which the TPU still uses); on a GPU the image is scaled on the device and returned through pinned
  memory and the history is uploaded through pinned memory. The Panama image in development: 3.0 s at 0.1.6 and
  1.45 s now on an L4, 11.2 and 8.9 s on the c4d-highmem-16, the same -32.1 dB; the direct resampling agrees with
  the transforms to -61 dB.
- Polar format: a range or azimuth band wider than the grid's raster (a pixel spacing coarser than the resolution
  the aperture or the bandwidth supports) is cropped to the raster with a warning; before, the padding to the raster
  failed with a negative width. The CPU polar format uploads nothing; on a GPU the history goes up in pinned row
  blocks, so no second host copy of it is made.
- Polar format warns when the grid's range axis `e2` is more than 2 degrees from the mid-aperture line of sight in
  the image plane, the orientation its polar raster assumes (a grid rotated 15 degrees on a squinted Umbra spotlight
  gave -5 dB against backprojection where the aligned grid gave -27 dB; found by the release gate, present in 0.1.6).
- `ExactFormer` on cuda with `interp='linear'` keeps the cropped range profiles in float16 on grids of 2^25 pixels
  or more (`profiles='auto'`; `'float32'`, `'float16'` and `'float16-pair'` select explicitly), scaled per chunk on
  the device: the Panama image in 10.7 s against 11.7 s with float32 profiles on an L4 in development, at the same
  -56.9 dB. The saving is in the pixel gather, so on twelve held-out collections it was 4 to 6 per cent on 8192 by
  8192 grids and a cost of up to 3 per cent on 4096 by 4096 grids, where the per-chunk scaling is the larger term;
  below the threshold the former reads float32 profiles as before. Cubic interpolation keeps float32 profiles
  (float16 would cost 0.5 dB at -67 dB).

## [0.1.6.post1] - 2026-10-18

### Changed

- README, `docs/performance.md` and `docs/comparison.md` carry the 0.1.6 release records (the PyPI page shows the
  README of the upload, so the text is republished); no code change.

## [0.1.6] - 2026-10-18

### Changed

- cuda `ImageFormer` and `form_cphd`: the first-level kernel's raw window is kept in registers on most devices and in
  a second shared-memory copy on devices with 200 KB or more of shared memory per multiprocessor (the H100), whichever
  the paper's record measured faster; 0.1.5 kept it in registers everywhere, which cost the H100 14 per cent of the
  fast former's time against 0.1.4 and the A100 8 per cent (the L4 gained 3 to 6 per cent). With the choice the H100
  is 6 per cent slower than 0.1.4 on the Panama record (0.600 against 0.568 s), the A100 8 per cent (1.17 against
  1.08 s) and the L4 3 to 6 per cent faster: the price of an image that does not depend on the memory free at the
  call, which the 0.1.5 release fixed. The rotation's arithmetic is written in explicit fused multiply-adds, so the
  variants give the same bits (left to the compiler they differed in the last bit on the H100 and A100); the images
  differ from 0.1.5's at that rounding level.

## [0.1.5] - 2026-10-18

### Changed

- cuda `ExactFormer`: the thread blocks take their tiles along one grid axis or the other, so that the blocks resident
  together read the same range bins from the L2 cache instead of the image's whole range window, and the image comes
  back through pinned memory, as `ImageFormer`'s does. The order is timed: the second and third chunks of pulses run
  in the two orders between events, the faster is kept from the first chunk at which the events have completed
  (asked, never waited for), and every 32 chunks another pair checks the choice; the geometric guess was not reliable
  (the axis closer to constant range at mid-aperture made a 212,858-pulse Capella spotlight 3 percent slower than
  0.1.4 on an L4, and two short calls 2 to 3 percent slower), and a call of fewer than five chunks keeps 0.1.4's
  order (compiled into the kernel, two builds, since a run-time flag cost it 3 per cent on an L4). On an RTX PRO 6000 Blackwell Max-Q the 12,207 by 8,808 pixel, 15,186-pulse Panama image took 2.59 s with
  linear and 3.82 s with cubic interpolation (4.54 and 5.84 s in 0.1.4); the images are bitwise the same.

### Fixed

- cuda `ImageFormer` and `form_cphd`: the image depended on the GPU memory free at the call. The first-level kernel
  loaded a window of the history into shared memory once per launch and rotated it in place from one child to the
  next, so a child's rounding carried every rotation before it in the same launch, and the children a launch holds
  are the group (sized from the free memory, halved after an out-of-memory) at the first level and the level's
  children or their halves at the later ones. Two calls on a 24 GB L4 could give images -107 dB of the peak apart
  (-84 dB in RMS) for a 9 GB Capella spotlight, and group sizes of one and eight on a 96 GB card -118 dB apart for an
  Umbra spotlight; the same at 0.1.4. Every child is now rotated from the raw window (this thread's samples kept in
  registers, or a second copy in shared memory for a window of more than 48 samples per thread), and the image is
  the same whatever the group, the batch or the splitting; the kernel's variants are compiled from their own source,
  so a first call does not rebuild the other kernels for each. The images differ from 0.1.4's at that rounding level
  and from nothing else; the CPU and TPU formers are unchanged.
- cuda: the blocks in which a host phase history is moved to the device were 4096 pulses whatever the row length,
  so a collection with 134,400 samples per pulse (an Umbra spotlight) made 4.4 GB blocks and ran out of GPU memory
  in the window multiply. Blocks are now at most 512 MB; the planes are the same.
- cuda `form_cphd` on a mosaic (a sliding spotlight or stripmap): a patch's range profiles gathered on a prefetch
  thread while the former held its peak could fail with CuPy's `OutOfMemoryError` (a 29 GB Capella sliding
  spotlight on an L4 with four prefetch workers, in three of four calls at 0.1.4 and this release's candidate; a
  14 GB one in one of four calls at 0.1.4 and three at the candidate). The gather holds one whole-gate array past
  each step instead of six (the ramp and taper are applied in place; the values are the same), and after an
  out-of-memory it returns the pool's free blocks to the device and tries again for up to 20 s, from the fourth
  attempt giving up the range-profile window on the device as well, since the former cannot release memory while it
  waits for this patch.
- cuda `ImageFormer` with `precision='float16'`: a history that streams from host memory (larger than the GPU's free
  memory) was scaled by the peak of its first 4096 pulses without the fallback the uploaded path has, so a later,
  stronger block overflowed the half range and the image came out non-finite (a 21.8 GB Capella spotlight on an L4).
  A non-finite float16 image from a finite history is now formed again with the whole history's peak, and a
  `ValueError` that names float32 is raised if that overflows too.
- After a cuda `ExactFormer` image, CuPy's FFT plan cache kept the plan of its range compression, and with it a work
  area in CuPy's memory pool (7 GB for an 8192 by 8192 image of a wide-band Umbra collection on an L4), so a
  following float16 `ImageFormer` could fail with CuPy's `OutOfMemoryError`. Every retry after an out-of-memory
  error on the device (the fast and exact formers, a mosaic's gathers, JAX's turn on the GPU) now returns CuPy's
  cached blocks and its FFT plans to the device before trying again (`memory.cuda_release`); between calls the plans
  stay cached as in 0.1.4 (a candidate that made them per call ran a wide-band exact image 3 per cent slower on an
  L4). The images are unchanged.
- TPU: the host preparation of a large phase history uploaded each float32 plane in one transfer, which on a v6e
  took 26 s for a 5 GB plane in every call of some processes and 1 s in others (the 2024 Capella spotlight, 10 GB:
  images of 12 s took up to 149 s). Planes of 1 GB or more now go to the device in blocks of 4096 pulses, written
  into planes allocated there (smaller planes, such as the patches of a stripmap mosaic, keep the single transfer,
  which is faster for them). On a v6e the ten warm calls of that spotlight took 11.0 to 11.5 s (11.9 to 12.4 s in 0.1.4 in the
  same process when no call stalled), the 2025 spotlight 9.6 s (9.9 s) and the 2021 stripmap 8.4 s (8.4 s), with
  the same region errors.
- TPU: a first-level kernel whose pulse blocks by range window exceeded the v6e's 128 MB of vector memory failed to
  compile, so that collections with range lines of about 10,000 samples formed no image (a 0.8 GB Capella stripmap
  and two Umbra spotlights). `ImageFormer` now retries such a plan with smaller pulse blocks, halving them until the
  kernels compile, and keeps the setting for the plan; plans that compiled before run unchanged.
- TPU: a collection whose decimated range line fits one output block of the level kernel but whose row is very long
  (134,000 samples, an Umbra spotlight; 36,600 for another) made that block of the decimation matrix up to 137 MB in
  vector memory, beyond the 128 MB of a v6e, and no pulse block was small enough. Rows longer than 32,768 samples are
  now rotated and multiplied in segments whose products accumulate in the output block, and a row whose decimated
  length allows it is cut into narrower output blocks; rows that compiled before run the same program. With this and
  the two entries above, the v6e forms 1024 by 1024 pixel images of ten held-out Capella and Umbra collections (0.8
  to 22 GB) on which 0.1.4 compiled no grid up to 8192 by 8192, with warm calls of 0.9 to 11.8 s.
- TPU: a device buffer allocation that fails surfaced through a `ValueError` carrying XLA's text, which the upload's
  conversion to `MemoryError` did not catch; every exception that reports the device out of memory is now converted.
- TPU: the padding of the uploaded planes for the first-level kernel held both copies at once, so a 22 GB history
  needed 34 GB of temporaries on a 32 GB v6e. The blocks of a large history now go straight into the padded planes.
  A history that does not fit raises `MemoryError` with the memory it needs, as documented, not XLA's error.

## [0.1.4] - 2026-10-16

### Fixed

- CUDA mosaics were 1 to 40% slower in 0.1.3 than in its first release candidate, from two causes. `form_mosaic` freed
  CuPy's pinned memory pool at its end, so every later mosaic page-locked its host buffers again, among them the
  block of the range profiles' size that `cupy.asarray` copies them through on the way to the device (2.3 GB on the
  84-patch 2021 Capella stripmap). Large uploads now go through two 64 MiB page-locked blocks, a patch's gathered
  profiles through page-locked staging buffers kept for the mosaic, and pinned requests are rounded up to size
  classes (at most 1/8 larger) so that patches of slightly different sizes share blocks; the pool is still emptied
  after every mosaic. The reader's row passes (troposphere and re-reference phases, the window), which 0.1.3 runs on
  all cores, allocated large temporaries in every worker thread; the allocator kept them, and the later mosaic took
  more page faults. Their scratch arrays are now made on the calling thread, one per block in flight. In paired runs
  on one L4 instance (g2-standard-32) the three Capella mosaics took 9.4, 50.8 and 189.0 s (12.8, 53.6 and 197.7 s
  in 0.1.3) at 4 to 8 GB less peak memory, and every image is
  bitwise the same as in 0.1.3.

### Known issues

- On a GPU whose memory is nearly filled by an earlier former (an 8192 by 8192 `ExactFormer` image of a wide-band
  Umbra collection on an L4), a following float16 `ImageFormer` can fail with CuPy's `OutOfMemoryError` instead of
  FastSAR's `MemoryError` or a slower path. Release 0.1.3 behaves the same way.
- On a TPU v6e the host preparation of a 10 GB phase history (the 2024 Capella spotlight: scaling to float32 planes
  and upload, `ffbp2.prepare`) takes 4 s in most calls but 23 to 96 s in some, at random within a process, so a
  12 s image took up to 149 s. Earlier releases behave the same way.

## [0.1.3] - 2026-10-15

### Added

- `FASTSAR_PINNED` (`0` returns the cuda image by a plain copy instead of through pinned memory) and `FASTSAR_FINAL`
  (`fp32` keeps the cuda float32 final stage on the CUDA cores). Testing settings for the cuda kernels' launch
  parameters: `FASTSAR_FIRP`, `FASTSAR_CUDA_PB`, `FASTSAR_CUDA_JT`, `FASTSAR_FIRP_SMEM`, `FASTSAR_FINAL_PPS`,
  `FASTSAR_FINAL_COLB`, `FASTSAR_TC_KERNEL`, `FASTSAR_TC_PPS`, `FASTSAR_TC_MW`, `FASTSAR_TC_SPEC`, `FASTSAR_TC_NH`
  ([performance.md](docs/performance.md#environment-variables)). Settings with fixed choices reject other values
  with a `ValueError` that names the variable.

### Changed

- CUDA float32: the final stage runs on the tensor cores as three bfloat16 products (high by high, high by low, low
  by high), as on the TPU, on cards of compute capability 8.0 and later when its tables fit the shared memory. The
  image agrees with the CUDA-core kernel's to -87 dB and its error is unchanged (-59.94 dB on Panama). This kernel
  needs `nvcc`; without it float32 stays on the CUDA cores, with a warning.
- CUDA final stage: a new tensor-core kernel builds the next pulses' tables while the current products run, and builds
  each table by columns, reading each phase-history sample once instead of once per pixel row. The CUDA-core kernel
  builds its tables by columns too (7 to 17% faster). Aperture weights of mosaics are applied in the kernel, which
  makes the weighted float16 image 12 dB closer to float32.
- CUDA uploads: the phase history goes to the GPU through two pinned staging buffers, the copy of the next block
  overlapping the transfer of the current one, and the image comes back through pinned host memory.
- CUDA float16: the scale of the half-precision planes is the first uploaded block's peak, taken on the device,
  instead of a pass over the whole history on the host (0.3 to 0.5 s per image). A zero first block, or a later block
  that would overflow the half range, falls back to the whole history's peak.
- CUDA pulse filter: cards with at least 100 streaming multiprocessors read the filter's rows from global memory,
  which was faster on the A100 and H100 and slower on the L4.
- Mosaics: the decimation filters are memoized across patches, the band-center phases and the final stage's
  per-pulse geometry run as one fused kernel each on `cuda`, and the aperture weights' quadrature is summed in place
  of a BLAS product (which on large hosts started a thread pool per prefetch worker).
- `form_cphd`: the host work runs on all cores: the reader's troposphere and spotlight re-reference phases (one pass
  over the whole history each), the window, and in `cuda` mosaics the gather of a patch's range profiles when they
  exceed the GPU window, now done outside the lock that serializes the GPU. The phases are float64 cosines and
  sines rounded to float32 and differ from 0.1.2's in the last bit of some samples (-193 dB relative).
- Speed on the Umbra Panama image: float32 from 3.86 to 2.9 s on an L4, from 1.87 to 1.07 s on an A100 and
  from 1.04 to 0.57 s on an H100; the float16 final stage from 0.41 to 0.20 s on an L4. The 84-patch Capella
  stripmap goes from 6.9 to 5.0 s on an H100 and from 26.9 to 22.2 s on an L4 with a 4-vCPU host. End to end from
  the file on a g2-standard-32 host with an L4, a Capella spotlight (17 GB in memory) goes from 188 to 46 s and a
  sliding spotlight (24 GB) from 1450 to 331 s; before, the L4 was slower end to end than the host's CPU backend.

### Fixed

- CUDA out of memory in the later levels: the first-level group is sized with room for one of its children carried
  through the later levels, a later level that does not fit is formed over parts of its children, and one that runs
  out of memory for a single child halves the group. A 12.3 GB UMBRA-10 spotlight that failed on an L4 in both
  precisions now forms in 157 s (float32) and 72 s (float16). When nothing fits, a `MemoryError` names the remedy
  instead of CuPy's `OutOfMemoryError`.
- CUDA mosaics return the pinned memory of their patch gathers after the mosaic, and the pinned gather of a patch is
  complete before its buffer is reused.
- `ImageFormer.memory()` and the full-speed figure of the CUDA `MemoryWarning` include the later levels.

## [0.1.2] - 2026-10-14

### Added

- `io.read_nisar`: NISAR L0B RRSD granules (HDF5) read as a CPHD is, one frequency and polarization at a time: the
  echoes decoded (BFPQ), range compressed with the file's chirp replica and taken to the frequency domain
  (`fastsar.raw`), compensated to each pulse's zero-Doppler ground point at mid swath, the antenna from the file's
  orbit state vectors (Hermite). `form_cphd` accepts the `.h5` file (`io.read_collection` dispatches) and forms it
  in moving mode with the swath as footprint. `sim.write_nisar` writes a look-alike for tests. Extra `raw` (h5py).
- `io.read_palsar`: ALOS PALSAR level 1.0 products (CEOS raw signal data, a directory, zip or `IMG-` file with its
  leader): 8-bit I and Q lines range compressed with the leader's chirp, line times from the 1PPS microsecond
  counter, the antenna from the platform position record; the same frequency-domain output as `read_cphd`, formed
  by `form_cphd` in moving mode. `sim.write_palsar` writes a look-alike for tests.
- `io.read_sentinel1`: Sentinel-1 Level-0 products (a .SAFE directory, its zip, or one measurement file): the
  instrument source packets parsed (`fastsar.sentinel1`), the echoes decoded from FDBAQ, BAQ or bypass user data by a
  C++ decoder checked bit for bit against a public decoder on real data, range compressed with the replica the
  headers describe, the antenna from the sub-commutated position and velocity records; the same frequency-domain
  output as `read_cphd`, formed by `form_cphd` in moving mode. Stripmap and wave modes; the bursts of IW and EW are
  not split yet. `sim.write_sentinel1` writes a look-alike for tests. `form_cphd(reader_options=...)` passes
  `pulses=(first, last)`, `polarization` and the like to the raw-data readers.
- `form_image(pfa_support='inscribed')`: polar format on the rectangle common to all pulses instead of the union
  of their bands (the default), a clean window at the cost of the bandwidth outside the rectangle.
- `read_cphd(troposphere='model')` and `form_cphd(troposphere='model')`: the troposphere delay of a standard
  atmosphere (`io.troposphere_delay`, Saastamoinen hydrostatic zenith delay mapped by the elevation of each antenna)
  removed at the scene reference point, for files that give no delay. ICEYE's CPHD files write `TDTropoSRP` zero
  while ICEYE's images include the correction; an uncorrected image lay 6 m in ground range from ICEYE's on a
  26 degree incidence dwell.
- `CITATION.cff` with the software citation and the paper as the preferred citation.
- The raw readers remove the instruments' range delays, as the agencies' processors do: `read_nisar(range_delay=)`
  subtracts JPL's calibration common delay (`io.NISAR_RANGE_DELAY`, 57.125 m for frequency A and 19.65 m for B,
  the values of JPL's products processed from September 2026; a number, or an RSLC or GCOV path to read the
  product's value, `io.nisar_product`); `read_sentinel1(internal_delay=)` subtracts the internal time delay
  estimated from the product's calibration packets (`sentinel1.internal_delay`, about 0.43 µs, within 4 ns of
  ESA's annotated value on a 2014 datatake). Compared in the agencies' own radar coordinates, the images agree
  with JPL's RSLC of a NISAR pass to 0.2 m and with ESA's SLC of a Sentinel-1 datatake to 0.5 m in slant range
  (1.4 m and 1.3 to 1.5 m along track), from 100 to 180 m before the delays were removed. The Sentinel-1 packet
  time stamp is taken as latched 1.439 µs before the packet's own transmit pulse (`sentinel1.T_LATCH`, ESA's Level 1
  Detailed Algorithm Definition 9.23.2) and the fine time code as the protocol interprets it (code plus a half);
  ESA's processor takes the stamp as the receive time of the window's first sample by default, which puts the
  annotated azimuth times of its products about 0.8 m of track before the physical ones (the reader placed its
  image 0.9 to 1.1 m along track from the SLC when it mimicked that convention, as a check).
- `read_nisar(orbit=)`: JPL's orbit from an RSLC or GCOV product of the pass in place of the L0B's forecast orbit
  (10 m off radially on a September 2026 pass); `read_sentinel1(orbit=)`: an ESA precise or restituted orbit file
  (`sentinel1.orbit_from_file`) in place of the packets' records, which agree with the precise orbit to 1.4 m on a
  2014 datatake. The raw readers remove the standard atmosphere's troposphere delay by default (`troposphere=None`
  keeps it; the look-alike writers put the delay into their echoes) and take `reference_range=`, the slant range of
  the zero-Doppler reference points, since the receiver's position is taken at the reference point's echo time
  (2.5 m along track per 100 km of range from the reference). Against the surveyed corner reflectors of the
  Rosamond site, a NISAR image with JPL's orbit falls 1.4 m along track and 5.7 m across track from the survey and
  within 0.2 m of slant range of JPL's RSLC of the pass; the remainder is the ionosphere neither models.
- `read_nisar` resamples dithered pulse timing onto uniform pulse times for the factorized former (-60 dB against
  exact backprojection on a dithered granule, from -38 dB); `read_palsar` uses the downward chirp and the sample
  count from the record length, as JAXA's files need.
- `fastsar/par.hpp`: the CPU kernels' parallel loops on OpenMP where the kernels are built with it and on
  `std::thread` otherwise; macOS builds with Apple's clang and `-fopenmp-simd`, with no OpenMP runtime (a second
  runtime next to the one finufft's wheel bundles deadlocked the test suite) and no Homebrew libomp.
- `backend='metal'` of `ExactFormer`: exact backprojection on Apple GPUs (`fastsar.metal`), the CUDA tile kernel
  as a Metal compute kernel with the tile centers' float64 terms computed by numpy per chunk (Apple GPUs have no
  float64), through a small Objective-C++ bridge compiled on first use with Apple's clang; the shader compiles at run
  time, no Xcode needed. On an M2 MacBook Air the 1024 by 1024 image of 5,794 pulses takes 1.4 s (3.4 s on its CPU
  cores) and 2048 by 2048 takes 3.2 s (11.9 s), at 7.6 billion pixel-pulse pairs per second, agreeing with the CPU
  kernel to 2e-7 of the peak; `backend='auto'` picks it for `ExactFormer` on a Mac. The factorized former has no
  Metal kernels and runs on the CPU cores.
- ARM and Apple silicon: the factorized CPU kernel's vectors are four lanes on ARM (NEON) with the final tile
  stage templated on the vectors per table row (the x86 code is unchanged), the exact CPU kernel's sines are
  vectorizable polynomials (3.7e-9 maximum error) on every target (15% faster than glibc's vector library on x86,
  the only vector option on macOS and ARM), macOS builds with `-mcpu=native`, and the automatic tile choice takes
  16 pixels on ARM. On a c4a-highmem-16 (Axion) the factorized Panama image takes 20.3 s, from 43.7 s. On an M2 MacBook Air the synthetic 4096 by 4096 image of
  `oss/bench_cpu_synth.py` in sar-accel-study (5,794 pulses) forms in 3.7 s factorized and 3.5 s exact at 1024 by 1024, from 6.3 and
  8.0 s before; eight Zen 4 threads with AVX-512 take 2.7 s for each.

### Changed

- The options of `form_image` (after `e2`), `form_cphd` (after `sicd`) and `backproject` (after `points`) are
  keyword-only, as those of `ImageFormer` and `ExactFormer` already were. A call that passed `algorithm`, `mode` or
  `rcv` by position raises a TypeError; name the argument.

## [0.1.1] - 2026-10-10

### Added

- `[dependency-groups]` in `pyproject.toml`: `test` (pytest, pytest-timeout, pytest-xdist and the packages the
  tests import) and `dev` (the test group and nox); pytest and pytest-timeout in the `test` extra.
- `noxfile.py` (uv environments): `tests` on Python 3.10 to 3.13, `lowest` with numpy, scipy and jax at the lower
  bounds of `pyproject.toml`, and `cuda` and `tpu` for GPU and TPU machines.
- GitHub Actions workflow running the `tests` and `lowest` sessions on the CPU for each push and pull request.
- `form_cphd(..., troposphere=)`, passed to `read_cphd`; `sim.write_cphd(..., tropo=)` writes `TDTropoSRP`.
- `FASTSAR_CACHE_DIR` (else `$XDG_CACHE_HOME/fastsar`, else `~/.cache/fastsar`) for the compiled CPU kernels, with a
  clear error when the directory cannot be created.
- A packaging job in the workflow: sdist and wheel built and checked, the wheel installed with the `io` and `geo`
  extras and its C++ kernel compiled from site-packages, `examples/chain.py --simulate` run.
- Python version classifiers and lower bounds for the `io`, `geo` and `tpu` extras; the `test` extra now matches
  the `test` dependency group.

### Changed

- `ExactFormer` (and `form_image(..., algorithm='bp')`) oversamples the range profiles 8 times by default with
  cubic interpolation, as with linear interpolation (4 before). On three regions of the Umbra Panama collection,
  against a float64 backprojection with profiles oversampled 64 times, the error falls from -59.8 to -69.6 dB to
  -77.5 to -81.7 dB; the profile buffers double. Pass `upsample=4` for the previous behavior.
- `read_cphd` and `form_cphd` remove the troposphere delay at the scene reference point (PVP `TDTropoSRP`) by
  default when the file gives a nonzero delay (`troposphere=None`; before, only with `troposphere=True`). An uncorrected delay displaces scatterers in range, by 1.4 m on an Umbra collection at Silver Peak, Nevada, and
  by 3.7 m on a Capella stripmap. With the correction the Silver Peak image lies 2 to 3 m closer to its position in
  Sentinel-2 and NAIP imagery, and the Capella image registers to Capella's SICD within a pixel (6 pixels without). Umbra's SICD images keep the delay, so
  `troposphere=False` reproduces their pixel grid.
- A missing optional package raises `ImportError` naming the extra that installs it (`pip install "fastsar[io]"`
  for sarpy in `read_cphd`, `form_cphd`, `write_sicd`, `sim.write_cphd`; `"fastsar[geo]"` for rasterio in
  `write_geotiff`, `read_dem` and map projections) instead of a bare `ModuleNotFoundError`; the CPU backend says
  so when it is not on x86-64 Linux instead of failing in the compiler.
- Documentation remeasured for the release: the exact-backprojection rows at the 8x default, the crossover with
  factorized backprojection, and the accuracy margins against the 64x float64 computation (`docs/performance.md`,
  `docs/comparison.md`, `docs/precision.md`).
- The `sarkit` test dependency is required on Python 3.11 and later only.
- The tests are pytest modules (`uv run pytest`) instead of scripts, with the same checks and limits;
  shared scenes are module fixtures and backend comparisons run once per backend. Tests marked `cuda` or `tpu`
  are skipped without the device, or fail with `--require cuda,tpu`; tests needing a package of the test group
  are skipped without it, or fail with `--require io`. Each test's peak resident memory is checked against
  `--max-rss-gb` (default 12 GB, or `FASTSAR_TEST_MAX_GB`). `tests/run_all.py` runs pytest with its former
  options.

### Fixed

Found by forming collections not used in development (Capella, ICEYE and Umbra open data):

- `ImageFormer` and `form_image` add factorization levels when three cannot split a long grid ("3 levels cannot
  split ..."); an explicit `levels` is kept.
- `form_cphd` without a SICD or `spacing` forms square resolution from the central pulses of a spotlight aperture
  longer than that needs, instead of a grid tens of thousands of pixels long in azimuth, and says so in `notes`.
- `form_cphd` checks host memory before forming and raises a `MemoryError` naming `extent` and `spacing`.
- The CPHD image area comes from `ImageAreaCornerPoints`: Capella writes `ImageArea` in grid lines, which read as
  meters made a 10 by 50 km stripmap footprint 50 by 249 km.
- `read_cphd` reads in pulse blocks into one complex64 array and applies its corrections in place; a 16.5 GB ICEYE
  file needed over 128 GB of memory.
- `backproject` windows the history in row blocks of one complex64 copy; whole-array products took over 128 GB for a
  320,360-pulse Capella spotlight.
- `ImageFormer` on the cpu, jax and tpu backends windows a host history the same way (one complex64 copy, row
  blocks); the whole-array product held three copies of the 54 GB history of that spotlight.
- `products.geolocate` on terrain steeper than the radar's line of sight (mine pits, cliffs) no longer divides by a
  vanishing Newton derivative; `geocode_image` failed with an infinite map extent on such a DEM.

## [0.1.0] - 2026-10-09

First release.

### Added

- `fastsar.ExactFormer`: exact backprojection onto the `form_image` grid, set up once per geometry, with CUDA and
  C++ kernels (float64 tile centers, a third-order expansion within each tile, the tile size chosen from the
  expansion's predicted error, cubic or linear interpolation of cropped range profiles);
  `form_image(..., algorithm='bp')` with `interp`, `upsample` and `center`.
- `fastsar.form_cphd`: one call from a CPHD file to an image; spotlight or moving beam chosen from the scene
  reference point, ground-plane grid at the scene reference height, SICD optional.
- `products.geolocate` and `products.locate`: latitude, longitude and height of `form_cphd` pixels on the image
  plane, at a height or on a DEM, and the inverse; `products.read_dem` for DEM GeoTIFFs.
- `products.geocode_image`: a `form_cphd` image, or data from it, on a north-up map grid (UTM, any rasterio CRS,
  or latitude/longitude) with terrain correction; `write_geotiff` writes complex and multi-band data.
- `products.write_sicd(path, out)` and `products.sicd_meta`: SICD from `form_cphd`'s output with its geometry
  (PLANE grid, aperture polynomial), whose projection matches `geolocate`.
- `form_cphd(..., autofocus=True)` for spotlight collections; the result also carries the band, the spatial
  bandwidths, the windows and the autofocus phase estimate.
- `sim.write_cphd`, `sim.to_ecf`: simulated collections as CPHD 1.0.1 files placed on the Earth.
- `ref=` on `ImageFormer` and `form_image`: per-pulse reference ranges other than `|ant|` (bistatic half paths,
  vendor reference points). Polar format re-references the samples to `|ant|`.
- `ImageFormer.stage(S)`: the checks, scaling and upload of a history ahead of formation on JAX and TPU.
- `fastsar.MemoryWarning` when a former falls back to a slower path for lack of memory (smaller first-level
  groups, CPU pulse blocks, CUDA streaming, a GPU window of mosaic range profiles), stating the memory full speed
  needs; `ImageFormer.memory()`. A TPU that cannot hold the history raises `MemoryError`. `MemoryWarning`
  subclasses `UserWarning`, so `python -W error` or pytest's `filterwarnings = error` turns a fallback into an
  exception.
- Stripmap and sliding spotlight mosaics apply the azimuth window in the final stage of factorized backprojection
  (C++, CUDA and JAX); range profiles are computed once per mosaic; the next patches are prepared on worker threads.
- `patches.gate_bins`, `patches.choose_buckets` and `patch_history(gate_len=)`: JAX and TPU mosaics plan the pulse
  counts and range gates of their compiled programs for the whole mosaic.
- The CUDA former streams a host phase history whose device planes exceed half the free GPU memory through the
  first level; the CPU former reads a complex64 history in place and sizes its first-level groups from the memory
  available.
- JAX and TPU formers cache compiled programs and the plan's device arrays by plan signature (up to 32).
- Polar format keeps its compiled program and geometry arrays per collection geometry (the last four), and applies
  the window, the spectral weighting and the scaling on the device.
- `ExactFormer` on CUDA halves its pulses per chunk on an out-of-memory error and issues a `MemoryWarning`.
- Environment variables `FASTSAR_SHARED_PROFILES`, `FASTSAR_WEIGHT_TERMS`, `FASTSAR_WEIGHT_GRAD`,
  `FASTSAR_MOSAIC_PREFETCH`, `FASTSAR_COMPILE_PATCHES`, `FASTSAR_PULSE_SLACK`, `FASTSAR_CPU_GROUP_GB`,
  `FASTSAR_CUDA_GROUP`, `FASTSAR_TPU_GROUP`, `FASTSAR_CUDA_STREAM` and `FASTSAR_TIMING`
  ([performance.md](docs/performance.md#environment-variables)); numeric values out of range raise `ValueError`.
- `examples/chain.py`.

### Changed

- `read_cphd`'s local frame takes z along the ellipsoid normal at the scene reference point instead of the
  geocentric radial (up to 0.19 degrees apart). `form_cphd`'s ground plane is now horizontal at the scene, as
  documented; its comparisons with vendor images in `docs/real-data.md` were measured before this change.
- `read_cphd`'s meta carries the collection start, collector and core name.
- `form_cphd` references a spotlight history to |ant - c|, the range to the grid center, so its images change.
- JAX and TPU mosaics widen range gates onto shared lengths, so their images differ slightly from before.
- `FASTSAR_MOSAIC_PREFETCH` defaults to up to 4 worker threads on a GPU or TPU (1 before; still 1 on the CPU).
- The JAX program cache holds 32 programs instead of 16.
- CUDA float32 histories are no longer scaled to their peak.
- The CUDA former windows and checks a host history on the GPU as its row blocks are uploaded, without a full
  complex copy on the device (host-side windowing cost a 4-vCPU instance more than the formation); `ExactFormer`
  scans for NaN and inf on the GPU.
- Importing FastSAR sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` unless already set, so that JAX does not take 75% of
  a GPU's memory that the CUDA formers share.
- CPU first-level groups follow the available memory (MemAvailable), so they vary on a busy host.
- `form_image`, `ImageFormer`, `backproject`, `patches.form_mosaic`, `io.read_cphd` and `form_cphd` check their
  inputs: a phase history that is not 2-D or not complex, has NaN or inf samples, fewer than 2 pulses or a pulse
  count different from the antenna path; antenna positions not [pulses, 3]; pixel counts that are not positive
  integers, non-positive spacings, axes that are not orthonormal; unknown backends, and `cuda` or `tpu` on a
  machine without one, raise `ValueError` or `TypeError` with the reason. complex128 and non-contiguous histories
  are converted.

### Fixed

- An all-zero phase history gave a NaN image on the JAX and TPU paths and with polar format, and a
  ZeroDivisionError on the CPU path; it now gives a zero image.
- `api.final_weights` gave weight zero to the final subapertures centered beyond the collection, which hold the
  decimation filters' tails of the edge pulses: a unit `aperture_weight` changed the image by -32 dB. They now
  take the weight of the nearest pulse, and a unit weight leaves the image unchanged.
- `ffbp2.decimator_fir` differed from the column of `ffbp.decimator` by up to 3e-16; it is now equal bit for bit.
- `backproject` with a `ref` shorter than the pulse count read past its end in the C++ kernel.
- `patches.fill_gaps` divided by zero for a single position or a platform at rest.
- `sim.simulate_brute` held a [pulses, samples, scatterers] array (5.8 GB for the dropped-pulse case of
  `tests/test_patches.py`); it now sums in blocks of scatterers.
- A failure while the mosaic prefetches the next patch now shuts its thread down.

### Tests

- `tests/run_all.py` runs every test script with a timeout and a memory limit and prints a summary.
- `tests/test_units.py`: decimation kernels, the JAX program cache, the C++ input paths and group sizes, aperture
  weights, shared range profiles, pulse spans, gap filling, mosaic prefetch, input checks, `ref=`.
- `tests/test_cphd.py`: `read_cphd` and `form_cphd` end to end on simulated spotlight and stripmap collections
  through a stand-in for sarpy's CPHD reader.
- `tests/test_chain.py`: a simulated CPHD through geolocation, map GeoTIFFs, SICD and autofocus.
- `tests/test_planning.py`: bucket planning, the CUDA and TPU memory models, the TPU out-of-memory retry, the
  program cache under concurrent formers, and environment variable checks.
- `tests/test_accuracy.py`: the tile-size and oversampling figures of `docs/algorithms.md`.

### Documentation

- Processing-chain page and API reference; README reduced to a landing page with a supported-data table.
- Documentation matches the geolocation, map GeoTIFF, SICD and autofocus calls for `form_cphd` output; each fact
  stated on one page.
- Shorter README with figures; the long-form material moved to `docs/`.
- Contributing guide, issue and pull request templates, and package metadata for PyPI-style tools.

### Initial functionality

- Spotlight image formation by factorized backprojection with kernels for x86 CPUs (C++/OpenMP), Nvidia GPUs
  (CUDA through CuPy) and Cloud TPUs (Pallas), and the plain JAX program; `form_image` and `ImageFormer`.
- Final tile size chosen from the predicted error of the collection geometry.
- Polar format with the planar-wavefront displacement correction.
- Exact backprojection onto arbitrary points, monostatic or bistatic, with per-pulse reference ranges.
- CPHD reader: per-pulse frequency grids, moving reference points, channels and polarizations, SICD pixel-grid
  alignment, troposphere delay, Capella phase sign, a warning for delay windows beyond the unambiguous range.
- Phase gradient autofocus.
- Stripmap focusing (range-Doppler, omega-k, backprojection), patch mosaics for long apertures and arbitrary
  tracks, ScanSAR and TOPS burst modes.
- Products: multilook, interferogram, coherence, Pauli decomposition, range-Doppler projection and geocoding,
  GeoTIFF and SICD output.

[1.0.1]: https://github.com/saulpingerman/FastSAR/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/saulpingerman/FastSAR/compare/v0.5.0...v1.0.0
[0.5.0]: https://github.com/saulpingerman/FastSAR/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/saulpingerman/FastSAR/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/saulpingerman/FastSAR/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/saulpingerman/FastSAR/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/saulpingerman/FastSAR/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/saulpingerman/FastSAR/compare/v0.1.8...v0.2.0
[0.1.8]: https://github.com/saulpingerman/FastSAR/compare/v0.1.7...v0.1.8
[0.1.7]: https://github.com/saulpingerman/FastSAR/compare/v0.1.6.post1...v0.1.7
[0.1.6.post1]: https://github.com/saulpingerman/FastSAR/compare/v0.1.6...v0.1.6.post1
[0.1.6]: https://github.com/saulpingerman/FastSAR/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/saulpingerman/FastSAR/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/saulpingerman/FastSAR/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/saulpingerman/FastSAR/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/saulpingerman/FastSAR/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/saulpingerman/FastSAR/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/saulpingerman/FastSAR/releases/tag/v0.1.0
