# API reference

This page lists the public API: every name in `fastsar.__all__` and in the `__all__` of the modules below, with its
signature ([versioning.md](versioning.md) says what the promise covers). `tests/test_api_surface.py` checks each
signature written here against the code. `...` marks parameters the docstrings describe. Options after `*` are
keyword-only. Positions are in meters in `io.read_cphd`'s local frame
([real-data.md](real-data.md#reading-cphd)); [Units and frames of the results](#units-and-frames-of-the-results) gives
every entry's. Invalid inputs raise `ValueError` or `TypeError`. Features marked
experimental warn on first use ([below](#experimental)). The calls of 0.4 that 0.5.0 deprecated were removed in
1.0.0 ([below](#removed-in-100)).

## `fastsar`

- `process_cphd(cphd, output=None, *, product='sicd', area='tasked', plane=None, autofocus='auto', weighting=None,
  remap='nrl', remap_args=None, spacing=None, extent=None, sicd=None, mode='auto', backend='auto',
  precision='float32', shadows_down=True, nesz_db=None, scene_sigma0_db=-10.0, black_sigma0_db=-10.0,
  height=None, channel=0, troposphere='auto', reader_options=None, target_db=-40.0, dem=None, geoid=None,
  grid=None, fill=False, pmax='auto')`: from a CPHD
  file to a SICD or SIDD ([product-options.md](product-options.md)), a NITF file: an `output` that ends in `.tif`, `.tiff`,
  `.png`, `.jpg` or `.jpeg` raises a `ValueError`. `plane=None` is `'ground'` for every product:
  the default SICD
  is a ground-plane SICD (`Grid.Type` PLANE, `Grid.ImagePlane` GROUND, rows along ground range away from the
  radar, columns so that the array is the view from above), the image as FastSAR forms it. Most producers deliver
  slant-plane SICDs; `plane='slant'` gives one for a spotlight, and a tool that assumes a slant plane without
  reading `Grid.ImagePlane` needs it ([what to check](product-options.md#the-ground-plane-sicd-the-default)).
  `product='sidd', plane='slant'` is a SIDD on square pixels of the slant plane
  ([product-options.md](product-options.md#the-slant-plane-sidd)). `fill=True` (a slant-plane product) forms the
  ground under the whole slant rectangle, so that its corners hold image within the extents the collection's
  sampling leaves unambiguous ([product-options.md](product-options.md#filling-the-slant-rectangle)).
  `weighting=None` is `'uniform'` for a SICD and `'sva'` for a SIDD, spotlight or moving beam; a spotlight SICD
  with `weighting='sva'` and no `plane` is on the slant plane, where apodization runs, and its notes say so.
  `autofocus='auto'` is `'quadratic'`, and `False` none. `black_sigma0_db` is the sigma zero at which `area='black'` ends. `dem` (a
  GeoTIFF path or a list of them, a function `dem(lat, lon)` of ellipsoid heights, or a number) with `geoid` (the
  geoid's height above the ellipsoid at the scene, required for a file) runs terrain-informed focusing on a
  spotlight before the autofocus, on the ground image whatever the product's plane, and adds `terrain` to the
  product. A moving-beam collection takes the ground plane, the three weightings, `autofocus='quadratic'` or
  `'spatially_variant'` and the areas in ground range; where apodization cannot be applied to it, a SIDD whose
  weighting was not given is Taylor weighted with a note, and `weighting='sva'` raises
  ([product-options.md](product-options.md#moving-beam-collections)). `grid`: as `form_cphd`'s, the image on an
  Earth-fixed grid as the product; the quality areas, the slant plane, apodization and a `dem` are then refused,
  a SIDD whose weighting was not given is Taylor weighted with a note, and a SICD carries no `Radiometric` block
  ([stack.md](stack.md#the-common-grid)). `troposphere`, `pmax`: as `form_cphd`'s. Returns the product dict
  (`form_cphd`'s entries on the product's grid) with `product`, `area`, `weighting`, `autofocus`, `autofocus_info`,
  `radiometric` (of a SICD alone: a SIDD's dict has no such key; the calibration, the content of its `Radiometric` block, or
  `None` where the collection supports none; `notes` says which source was used or why there is none:
  [product-options.md](product-options.md#radiometric-calibration)), `timing` (seconds per stage) and, when
  written, `path` and `metadata` (`io.SICDMetadata` or `sidd.SIDDMetadata`).
- `quicklook(cphd, output=None, *, size=2048, resolution=None, correct=True, remap='nrl', backend='auto',
  weighting='taylor', looks=1, complex_image=False, channel=0, extent=None, reader_options=None)`: a picture of a
  spotlight CPHD by polar format, from the pulses and samples its resolution needs
  ([processing-chain.md](processing-chain.md#quick-look)). `size`: pixels along the longer side of the tasked
  area. `resolution`: the ground resolution in meters in place of `size`, or `'full'` for the whole scene at the
  finest the collection holds on both axes. `correct=False` leaves polar format's displacement of scatterers
  in. `output`: a `.png` file (the picture) or a `.nitf` file (the complex image as a ground-plane SICD).
  `backend`: `'cpu'`, `'cuda'`, `'jax'` or `'tpu'`, each with polar format's stages written for it; `'auto'`
  takes the one that forms the cut soonest, by the cut's size (for a time-of-arrival file, its pulses by the
  samples of their whole vectors, which the read transforms). `looks`: a count n, or (sub-apertures, sub-bands):
  the mean power of that many images of the same pixels, for less speckle. `extent`: (across, along) the line of
  sight in m on the ground, in place of the file's image area. `reader_options`: `troposphere`, `phase_sign`,
  `ref_freq`, `drop_flagged` or `regrid_tol` for `read_cphd`. Returns a dict: `display` (uint8 [rows, cols],
  shadows down), `image` (complex64 [nx, ny] with `complex_image=True`, else `None`), the grid of
  `form_cphd(axes='los')` (`origin`, `e1`, `e2`, `spx`, `spy`, `plane` `'ground'`, `center`, `band`, `bandwidth`,
  `window`, `pulses`, `meta`), the display's layout (`display_origin`, `row`, `col`, `row_ss`, `col_ss`,
  `transform`), `corners` (latitude and longitude of the display's corner pixels), `pixel`, `resolution` and
  `finest` (m on the ground), `graze` (rad, not degrees), `cut` (the file's pulses and samples read, and their bytes),
  `algorithm`, `backend`, `correct`, `displacement_px`, `corner_error` (polar format's own defocus at the worst
  corner: the phase left there in rad and the error against exact backprojection in dB), `looks`, `notes` and
  `timing` (seconds per stage). A moving-beam collection raises `ValueError`; `process_cphd` forms those.
- `process_stack(cphds, output=None, *, product='mean', grid=None, reference=0, spacing=None, extent=None,
  register='fourier', equalize='mean', weights=None, window=7, weighting='taylor', aperture='auto', dem=None,
  remap='nrl', remap_args=None, shadows_down=True, backend='auto', precision='float32', max_shift=64,
  range_gate=True, channel=0, troposphere='auto', reader_options=None, target_db=-40.0, pmax='auto')`: several
  collections of one scene to one product ([stack.md](stack.md)). `product`: `'mean'` (a SIDD), or of two collections as
  a coherent pair `'coherence'`, `'change'`, `'interferogram'` (GeoTIFFs) or `'coherent_sum'` (a SIDD); the pair is
  formed from its common support ([stack.md](stack.md#coherent-pairs)). `range_gate=True` here, where
  `form_cphd`'s `'auto'` would gate only for the cuda backend: the collections of a stack are formed on a grid
  much narrower than their swaths. `pmax`: `form_cphd`'s. Returns the product dict of the `stack` function of that name
  with `registrations`, `inputs`, `timing`, for a pair `support` and `baseline`, and, when written, `path` and
  `metadata`.
- `form_scansar(path, *, spacing=50.0, crs=None, bounds=None, height=0.0, beams=None, bursts=None, polarization=None,
  range_looks=4, azimuth_fraction=0.8, squint=0.0, antenna_length=None, window=True, flatten=True, backend='auto',
  troposphere='model', upsample=8, reader=None, progress=None, carrier_notch=False)`: a ScanSAR scene from raw data (ALOS PALSAR WB1
  or WB2, level 1.0) on a north-up map grid ([real-data.md](real-data.md#alos-palsar-scansar)): each burst formed
  by `backproject` on the map pixels of its footprint, at `height` (a number, or a DEM function: the image is
  then terrain corrected), the looks of a beam combined with the azimuth antenna pattern and the beams joined.
  `troposphere`, `carrier_notch`: the reader's (`io.read_palsar`). Pixels where the DEM has no height are NaN, counted in a
  `FastSARWarning`. Returns `data` (amplitude, NaN there and where no burst looks),
  `transform`, `crs` (the arguments of `products.write_geotiff`), `looks`, `beam`, `profiles` (each beam's fitted
  range profile, leveling and measured azimuth beam center), `bursts`, `notes`, `meta`, `timing` (seconds: `read`
  waiting for the reader, `grid`, `profiles`, `kernel`, `accumulate`, `combine`, `total`) and `backend`.
  `backend`: `'cpu'`, `'cuda'`, `'jax'` (JAX on a GPU) or `'auto'` (the
  GPU where CuPy has one, otherwise the CPU, a TPU host's included). `'tpu'`, and `'jax'` where JAX's device is a
  TPU, raise `ValueError` before reading: there is no ScanSAR kernel for the TPU in this release (planned for 1.1;
  [platforms.md](platforms.md)). A burst's range looks are formed in one pass with the receiver moved to each
  pixel's echo time.
- `form_sentinel1(path, *, orbit=None, polarization=None, swaths=None, bursts=None, grid='ground', spacing=(10.0, 5.0),
  height=None, backend='auto', window=None, range_hamming=None, troposphere='auto', annotation=None, quicklook=None,
  keep_image=True, image=None, progress=None, aux_cal=None, aux_ins=None, overlap='select', strip=1024, dem=None,
  aux_pp1=None, nadir=None, noise=False)`: the IW or
  EW bursts of a Sentinel-1 Level-0 product by exact backprojection, on the `'cpu'` or `'cuda'` backend
  ([sentinel1.md](sentinel1.md)). The `'jax'` and `'tpu'` backends have no burst former in this
  release (planned for 1.1) and raise `ValueError`; `'auto'` takes the GPU where CuPy has one and otherwise the CPU,
  a TPU host's included. `troposphere`: `'auto'` removes a standard atmosphere's delay on the ground grid and none
  on the SLC grid (ESA's SLCs keep it), `'model'` on both, `False` on neither.
  `nadir` overrides the convention of the elevation angle
  ('geodetic' or 'geocentric'; default AUX_PP1's flag, else the mission's). `grid='ground'`: every complete burst of
  every subswath on one ground plane (`spacing` along and across the track, m), each pixel from the burst and subswath
  it lies most centrally in (`overlap='sum'` adds overlapping bursts coherently); with ESA's `aux_cal` and `aux_ins`
  products the image is in beta nought (`aux_pp1` adds ESA's gain of each beam, `dem` the surface for the elevation
  pattern's angle); `window='esa'` and `range_hamming='esa'` weight it with ESA's Hamming windows (the default is
  unweighted); `image=<path>` forms into a memory-mapped `.npy` file; `noise=True` adds the receiver's noise on the
  quick look's looks (`noise_quicklook`, the noise-equivalent beta nought when calibrated; `tops.noise_floor`).
  Returns `image`, `origin`, `e1`, `e2`, `spx`, `spy`, `meta`, `bursts`, `burst_ids`, `regions`, `timing`, `notes`
  (and `quicklook` when asked for). `grid='slc'`: each burst on its SLC grid of zero-Doppler lines and slant-range
  samples, ESA's native grid or that of an ESA SLC annotation (`annotation=`), with ESA's processing parameters; returns
  a list of dicts (`image`, `grid`, `burst`, `points`, `meta`, `notes`). The
  [Sentinel-1 section](#fastsarsentinel1-fastsartops) lists the functions behind it.
- `form_cphd(cphd, sicd=None, *, mode='auto', backend='auto', window=True, spacing=None, channel=0, patch=1024,
  azimuth_fraction=0.8, extent=None, height=None, precision='float32', target_db=-40.0, info=None,
  autofocus=False, troposphere='auto', reader_options=None, axes='track', aperture='auto', azimuth_window=None,
  band=None, grid=None, shift=None, range_gate='auto', pmax='auto')`: the image of a CPHD file
  ([processing-chain.md](processing-chain.md#2-form)).
  `mode`: `'auto'`, `'spotlight'`, `'moving'`. `troposphere`: the delay of the troposphere removed from the
  echoes. `'auto'` (default): the delay the file gives per pulse (`TDTropoSRP`; none where it gives none), and for
  raw data the standard atmosphere's; `'file'`: the file's, with a note where it gives none; `'model'`: a
  standard atmosphere's (`io.troposphere_delay`), for files that give none (ICEYE); `False`: none. `sicd`: path, `.xml`
  or SICD metadata. `spacing`, `extent`: (along, across track) in m. Where the default spacing of a squinted spotlight folds
  1% or more of its spectrum, a `FastSARWarning` names the share and a spacing that holds it. Smaller shares, which
  squints of more than about 15 degrees can fold in silence, matter to measurements alone: with 0.4% folded a simulated point's
  width came out 6% off. For those, give the spacing or measure on `process_cphd`'s SICD. `height`: grid height above the ellipsoid. Returns
  a dict: `image` [nx, ny] complex64, `origin` (pixel (0, 0)), `e1`, `e2`, `spx`, `spy`, `mode`, `band` (first and last
  frequency), `bandwidth` (spatial frequency band along e1, e2, at the center of the aperture for a spotlight), `window`,
  for a spotlight `impulse_width` (the image's own -3 dB widths along e1, e2, m) and `center_band`, `phase_error` (or None), `meta` (from
  `read_cphd`), `notes`, and the grid's geometry: `plane`, `axes`, `center`, `height` (local z, not the
  `height=` given), `graze` (rad), `pulses`, `dsin` (a
  moving beam's processed spread of the sine of the look angle) and `range_window` (`width`: the period of slant range
  the file's samples hold, c / (2 df); `held`: the fraction of the grid inside it, the pixels beyond being zero).
  `axes`: `'track'` (e1 the direction of flight, e2 to its left: toward a radar that looks right), `'los'` (a spotlight: e2
  along the line of sight on the ground, away from the radar) or `'auto'`. `aperture`: `'auto'`,
  `'square'`, `'full'` or the pulses (first, last + 1). `azimuth_window`: a moving beam's weighting of each pixel's
  processed azimuth band, `'hann'` (the default with `window`), `'taylor'` or `'uniform'`. `band`: the frequencies to
  use, (first, last) in Hz or one pair per pulse, weighted over that band; with `aperture`, the selection a coherent
  pair is formed from (`stack.common_support`). `grid`: an Earth-fixed ground grid (`stack.ground_grid`, or an earlier
  product: its pixels) in place of the collection's own; the output then has `grid`, `shift`, `source`, `form_options`
  and `axes` `'grid'`. `shift`: (d1, d2) in m along the grid axes, the grid displaced by it
  ([stack.md](stack.md#registration)). `range_gate`: `ImageFormer`'s. `pmax`: `ImageFormer`'s, given to every
  factorized former of the image (the spotlight's, the autofocus's, each patch of a moving beam's); `notes` states
  the plan taken.
- `form_image(S, ant, fmin, df, nx, ny, spx, spy, e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0), *, algorithm='ffbp',
  backend='auto', precision='float32', window=True, T='auto', levels=None, pmax='auto', pfa_guard=None,
  pfa_support='union', target_db=-40.0, ref=None, interp=None, upsample=None, center=None, range_gate='auto',
  pfa_subimages=None, pfa_read=None)`: a
  spotlight image on a grid centered on the frame origin ([algorithms.md](algorithms.md)). `algorithm`: `'ffbp'`,
  `'pfa'` or `'bp'` (exact backprojection, `ExactFormer`). `window`, here and in the formers, `backproject`, `form_cphd` and
  `form_scansar`: `True`, a Taylor window (nbar 4, 35 dB) along frequency and along the pulses (a Hann window
  along a moving beam's track), or `False`, none; a name is refused with a `TypeError`. `ref` [P]: the one-way range each pulse's samples are
  referenced to when it is not `|ant|` (a bistatic half path, a vendor's reference point). `precision`, `T`,
  `levels`, `pmax` and `target_db` apply to `'ffbp'`, `pfa_support`, `pfa_subimages` and `pfa_read` to `'pfa'`
  (`pfa_guard` has no effect and is deprecated); every algorithm's image has backprojection's scale
  ([products.md](products.md#amplitude-and-radiometric-calibration)); `interp`
  (`'cubic'` or `'linear'`), `upsample` and `center` (the point the grid is centered on) apply to `'bp'` only and
  raise `ValueError` with the others. `'pfa'` forms by the stages of the quick look on every backend
  ([algorithms.md](algorithms.md#polar-format)); its `backend='auto'` goes by the history's size, a GPU for the
  larger histories and, on a TPU host, the host's cores, which formed every measured polar-format image faster
  than the TPU ([performance.md](performance.md#on-a-tpu)). `pfa_subimages` corrects polar format's wavefront
  curvature by forming the picture in tiles, each about its own center, blended at the seams
  ([algorithms.md](algorithms.md#subimages-curvature-correction)): `None` (default) one picture about the scene
  center, as before; `'auto'` the fewest tiles that hold the residual curvature along every tile's edges to
  -48 dB, with windows within the pulse train's unambiguous azimuth extent; `k` or `(kx, ky)` that many tiles
  along `e1` and `e2` (1 to 16). Every tile, a lone one too, is formed on a window 128 pixels wider than its part
  on each side, so that the scene beyond the part reaches its edges. `pfa_read`, the read of the corrected
  image at the scatterers' apparent positions: `'lanczos'` (6-tap Lanczos on a padding of 2, the default of a
  single picture), `'kaiser'` (8-tap Kaiser-windowed sinc on the same padding, the default with `pfa_subimages`),
  or `(kernel, taps, padding)` with `'lanczos'` or `'kaiser'`, 4, 6 or 8 taps and a padding of 2, 3 or 4. Since
  1.0 the polar raster reaches past the band's edges and the
  displacement polynomial takes the degree its fit needs, with or without these options
  ([algorithms.md](algorithms.md#subimages-curvature-correction)).
- `ImageFormer(ant, fmin, df, K, nx, ny, spx, spy, e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0), *, backend='auto',
  precision='float32', window=True, T='auto', levels=None, pmax='auto', target_db=-40.0, aperture_weight=None,
  ref=None, range_gate='auto')`: plans and compiles once; `former(S)` forms each image. `pmax`: the passband
  fraction of the decimation filters (70 dB), `'auto'` (default) the default plan of the device class (the CPU's
  architecture, the GPU's compute capability, the TPU's generation; a device not listed takes the common default:
  [precision.md](precision.md#the-default-plan)), 0.4 on every class in 1.0 (0.5.0's plan; where a class takes a
  wider plan in a later release, 0.4 stays with an `aperture_weight` and where that plan would decimate the pulses
  less in all); or a number between 0 and 1, that passband on every device and version (`pmax=0.4` gives 0.5.0's
  images); anything else raises
  `ValueError`. Where `backend='auto'` falls back to the `cpu` backend (below) it takes the cpu's default plan.
  Attributes `pmax` (the passband taken), `plan` (`dict(pmax, atten, device_class, source)`, `source` being
  `'table'`, `'common'`, `'weighted'`, `'guard'` or `'explicit'`), `plan_note` (the plan in words), `T`,
  `predicted_error_db`, `range_gate`
  (None, or what the gate kept), `fallback` (None, or a note: `backend='auto'` took the `cpu` backend where the
  `cuda` final stage cannot hold the plan, more than about 200 frequency samples per final tile; or a `float16`
  image overflowed the half range and was formed again at `float32` on the same backend, with the same plan).
  `range_gate`: the history gated in range to the image's swath before formation: `'auto'` where the cuda backend's
  first level could not hold its filter otherwise, `True` wherever the gate keeps under half of the samples, `False`
  never ([stack.md](stack.md#the-range-gate)); `form_image` takes it too. Where `'auto'` gates, the image differs from
  the ungated `cpu` image by about -56 to -62 dB; `True` on both backends makes them agree to rounding
  ([precision.md](precision.md#the-backends-against-each-other)). On the cuda backend the gate sizes its blocks to the
  device memory that is free and runs on the host where the device has no room for it; the gate's `note` says so.
  `aperture_weight(points, pulses) -> W [n, m]` weights pulses per pixel, per final subaperture and tile. `memory()`:
  the bytes full speed needs and the bytes free, as `dict(backend, needed, available, full_speed, parts)`. `stage(S)`:
  the checks, scaling and upload of `S` ahead of formation on the JAX and TPU backends; `former(former.stage(S))` equals
  `former(S)`.
- `ExactFormer(ant, fmin, df, K, nx, ny, spx, spy, e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0), *, backend='auto',
  window=True, interp='cubic', upsample=None, ref=None, center=None, chunk=1024, profiles='auto')`: exact
  backprojection onto the `form_image` grid (centered on `center`, default the origin), set up once; `former(S)`
  forms each image (`S` may be a CuPy array on the cuda backend). `interp`: `'cubic'` (default) or `'linear'`,
  both at `upsample=8` by default. `profiles`: the precision of the range profiles the cuda kernel reads,
  `'auto'` (float16 for linear interpolation on grids of 2^25 pixels or more, else float32), `'float32'`,
  `'float16'` or `'float16-pair'` (linear only). Attributes `tile` (the pixel tile chosen from the range
  expansion's predicted error, [algorithms.md](algorithms.md#exact-backprojection)) and `predicted_error_db`; a
  `FastSARWarning` when even the smallest tile misses 3e-4 rad. `memory()`: as for `ImageFormer`, the bytes of
  the per-chunk buffers and the image. A grid wider in range than `c / (2 df)` raises `ValueError`. Monostatic;
  for bistatic geometry or arbitrary points use `backproject`. Calls of one former from several
  threads take turns ([platforms.md](platforms.md#threads-and-processes)). `backend='metal'` (experimental) runs the kernel on an Apple GPU, the tile centers' float64 terms computed
  by numpy per chunk since Apple GPUs have no float64; `'auto'` never chooses it.
- `backproject(S, ant, fmin, df, points, *, rcv=None, ref=None, backend='auto', upsample=8, window=True, chunk=256,
  beam=None, receive=None, troposphere=None)`: exact backprojection at points [..., 3], NaN at a point that is not finite
  (a pixel without a height); `rcv` for bistatic, `ref` for per-pulse reference ranges. `beam`: a per-pixel azimuth window for a steered or moving beam (a TOPS burst's from
  `sentinel1.tops_beam`), a dict of each pulse's direction of flight `d` [P, 3] and beam-center sine `s` [P], the band
  of the sine `width` and the window's coefficient `window`; each pulse then weighs a pixel by the pixel's place in its
  beam. `receive`: with `rcv`, a raw reader's `meta['receive']` (the receiver's velocity [P, 3] and the delay [P] after
  each pulse's transmit time at which its position was taken): each pixel's receiver is moved to the time its own
  echo arrives, so that a target lies where it is at any range (without it, v (r_ref - r) / c along the track from
  its place, r_ref the reader's mid-swath reference range). `troposphere`: a raw reader's `meta['troposphere']` (the
  points in the reader's frame): each point is formed with the standard atmosphere's delay at its own latitude,
  height and line of sight in place of the one the reader removed at each pulse's reference point (without it, a
  point away from the reference range or height keeps the difference: 0.11 m of slant range at Rosamond's
  reflectors on NISAR with the reference at mid swath).
- `plane_points(nx, ny, spx, spy, e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0), height=None)`: the `form_image` grid as
  points [nx, ny, 3]. `available_backends()`: backends this machine runs, in `'auto'` order.

Backends: `'cpu'`, `'cuda'`, `'tpu'`, `'jax'`, `'metal'` (`ExactFormer` on Apple GPUs, experimental; the factorized
former runs on the CPU), `'auto'`. Precision: `'float32'`, `'float16'` (CUDA, JAX), `'single-pass'`, `'three-pass'`
(TPU) ([precision.md](precision.md)). The `cuda` and `jax` formers stream a history that does not fit in device memory
from host memory, with a `MemoryWarning`. A TPU that cannot hold the history (the `tpu` former refuses it when it is
built, before the device is used), a GPU that cannot form one first-level child, or a `jax` device that cannot hold
one streamed block of pulses and one first-level child raises `MemoryError`, and so does an image larger than the
host's memory.

Warning classes ([versioning.md](versioning.md#warnings)); filter by class, since the messages may change:

- `FastSARWarning`: the base of every run-time warning, a `UserWarning`.
- `MemoryWarning`: a former fell back to a slower path for lack of memory, or an image needs more host memory than is
  free ([performance.md](performance.md#memory)).
- `TerrainWarning`: a DEM disagrees with the collection's scene height (`fastsar.terrain`).
- `DataWarning`: the input file departs from its format or from its producer's other files, and the reader
  worked around it; the result's notes keep the message.
- `ExperimentalWarning`: the first use in a process of an experimental feature.
- `FastSARDeprecationWarning`: a `DeprecationWarning`, not a `FastSARWarning`, raised at the caller's line for a
  call that stops working in a later major release (in 1.0: `form_image`'s `pfa_guard`).

## `fastsar.io`

- `read_cphd(cphd, sicd=None, *, channel=0, meta=False, regrid_tol=1e-3, drop_flagged=False, troposphere='auto',
  phase_sign=None, ref_freq=None, pulses=None, samples=None)`: one channel as `dict(S, ant, fmin, df)`, plus
  `nx, ny, spx, spy, e1, e2` with a SICD. `pulses`, `samples`: (first, last + 1) of the channel's vectors and of
  the samples of each; only those are read from the file, and `meta` then holds `samples` and `signal_bytes`
  ([real-data.md](real-data.md#reading-cphd)). Without `samples`, a file whose stated band fills 95% or less of its
  sample grid (ICEYE's) is read at the samples that hold the band, with a note
  ([real-data.md](real-data.md#iceye-dwell-spotlight)).
  Reads CPHD 1.0.x and 1.1.0 in the frequency (FX) and time-of-arrival (TOA) domains, and 0.3 in the frequency
  domain (TOA and 0.3 files are experimental); a TOA file's vectors are transformed to the frequency domain as
  they are read (`fastsar.toa`,
  [real-data.md](real-data.md#reading-cphd)), `samples` then counts in the frequencies of the band `FX1 .. FX2`,
  and `meta['domain']` is `'TOA'`. `channel`: index, identifier or polarization (0.3 files
  have no channel identifiers, so their channels are identified by the index as a string, `'0'`, `'1'`, ...; their
  polarizations are taken from `RadarCollection.RcvChannels` only when it lists one per channel, or for a single
  channel from a `Polarization` or `Polarisation` parameter of `CollectionInfo`). `troposphere`: `'auto'` (default)
  removes the delay the file gives (PVP `TDTropoSRP`) where it gives one, `'file'` the same with a note where it
  gives none, `'model'` a standard atmosphere's (`troposphere_delay`), `False` none. `meta=True` also returns `tx`,
  `rcv`, `ref`, `R`, `origin`, `srp`, `tx_time`, `rcv_time`, `range_window` and `range_period` (the one-way range about
  which each pulse's samples hold one period c / (2 df), and the period), `pulses`, `vectors` (only where the file
  leaves out slots of its pulse train, which the reader fills with empty pulses: the file's vector of each row, -1 for
  an empty pulse put in a slot), `polarization`, `channel`, `mode`, `start`
  (UTC, `'YYYY-MM-DDThh:mm:ss.ffffff'`), `collector`, `core_name`, `cphd_version`,
  `domain`, `notes` (which for a 0.3 file begin with `'CPHD 0.3 file'`). In a 0.3 file the TropoSRP field, whose units
  0.3 does not define, is reported in `notes` and not applied (`troposphere='model'` applies the modeled delay, and
  `troposphere='file'` is refused); a 0.3 file whose frequencies are offsets from a reference frequency it does not give
  (`RefFreqIndex` set) is refused.
- `read_collection(path, **kw)`: dispatches on the path: `.h5` to `read_nisar`, Sentinel-1 product names (`S1...`,
  raw or `.SAFE`) to `read_sentinel1`, a CEOS product (a directory, a zip, or a data file beside its leader) by the
  mission its leader names to `read_ers` or `read_palsar` (a RADARSAT-1 product is refused with a `ValueError`: its
  reader never ran on a real frame), anything else to `read_cphd`. A keyword that only another format's reader takes is
  dropped with a note in `meta`; one that no reader takes raises a `TypeError`.
- `read_nisar(path, *, frequency=None, polarization=None, meta=False, height=None, band_margin=1.0, block=1024,
  range_delay=None, troposphere='model', orbit=None, reference_range=None, doppler='auto')`: a
  NISAR L0B RRSD granule as `read_cphd` returns a CPHD (range compressed, frequency domain, a moving scene
  reference point at mid swath in the center of the beam); `polarization`: by default the first co-polarized one (HH or
  VV) of the file; `meta` adds `image_area` (the swath's corners),
  `doppler` (the beam center, Hz) and `prf`. `range_delay`: the common delay
  removed, in m, by default `NISAR_RANGE_DELAY` of the frequency (`{'A': 57.125, 'B': 19.65}`). `doppler`: the
  beam center's Doppler frequency: `'auto'` from the echoes (their dithered timing resolves the PRF's ambiguity;
  evenly timed echoes leave the points at zero Doppler, with a `DataWarning`), a number in Hz, the path of an RSLC
  or GCOV product for JPL's, or `None` for zero Doppler (0.5.0's placement). Needs h5py (`fastsar[raw]`).
- `nisar_product(path)`: the orbit (time, position, velocity, epoch, type), the common delays per frequency and
  JPL's Doppler centroid per frequency (time by slant range) of an RSLC, GSLC or GCOV product, for
  `read_nisar(orbit=, range_delay=, doppler=)`.
- `read_palsar(path, *, polarization=None, meta=False, height=None, band_margin=1.0, block=512,
  troposphere='model', reference_range=None, burst=None, carrier_notch=False)`: an ALOS PALSAR
  level 1.0 product (CEOS directory, zip, or `IMG-` file beside its `LED-` leader) as `read_cphd` returns a CPHD.
  `polarization`: by default the first co-polarized one (HH or VV) of the product.
  A ScanSAR product (WB1, WB2) reads one burst at a time, `burst=` the index of `palsar_bursts(path,
  polarization=None)`'s list (beam, lines, PRF, the lines left out at the burst's start); `meta['burst']` is that
  entry and `meta['mode']` is `'SCANSAR'`. `fastsar.form_scansar` forms the scene.
  `carrier_notch=True` cuts out the band within 0.15 MHz of the carrier, where interference from the ground can stand; a
  `DataWarning` says when it does ([real-data.md](real-data.md#alos-palsar-level-10)). Each line states its count of
  pixels; stripmap lines hold 8 to 16 more samples of echo past it, which are kept, and in FBD and FBS then filling (I = Q = 0).
  Any sample past the count with I = Q = 0 weighs nothing.
- `read_ers(path, *, meta=False, height=None, band_margin=1.0, block=1024, troposphere='model', reference_range=None,
  pulses=None, range_delay=None, time_bias=0.0, doppler='auto', orbit=None, chirp_rate=None)` (experimental):
  an ERS-1 or ERS-2 SAR raw product in CEOS format (ESA's `DAT_01.001` and `LEA_01.001`, ASF's `.raw` and `.ldr`
  level 0 frame, or the Canadian station's `.dat` and `.ldr`) as `read_cphd` returns a CPHD.
  `orbit=(time, position, velocity)` (seconds of the day of the leader's vectors, ECF m and m/s) takes a precise
  orbit, which the Canadian station's frames need to geolocate within tens of meters; FastSAR has no reader of DEOS
  or PRC orbit files yet, so the caller builds the arrays. `pulses=(first, last + 1)` reads a part; `doppler=` gives the
  beam center's Doppler frequency where it is more than half a PRF from zero (ERS-2 from February 2000, when it lost its
  gyroscopes: `doppler='auto'` warns on such data). `chirp_rate=` (Hz/s) sets the range replica's rate, by default
  `ERS_CHIRP_RATE` (4.18988e11) whatever the leader annotates.
- `read_collection` dispatches a CEOS product (a directory, a zip, or a data file beside its leader) by the mission
  its leader names: `read_ers` or `read_palsar` (RADARSAT-1: refused, above).
- The raw readers (`read_nisar`, `read_palsar`, `read_ers`, `read_sentinel1`) take each pulse's
  receiver position at the echo time of its reference point at mid swath; `meta['receive']` (`vel` [P, 3] in the
  local frame, `delay` [P] in s) lets `backproject(receive=)` move it to each pixel's own echo time, and
  `form_cphd` and `form_scansar` do so themselves (`patches.form_mosaic(receive=)` per patch). They remove the
  standard atmosphere's delay (`troposphere='model'`) at each pulse's reference point; `meta['troposphere']`
  (`delay` [P], the two-way seconds removed, with the frame's `origin` and `R`) lets `backproject(troposphere=)`
  take each pixel's own delay instead, and `form_cphd` (`patches.form_mosaic(troposphere=)`, each patch at its
  center) and `form_sentinel1` (each block of 256 pixels) do so themselves; `form_scansar` (50 m power) does not.
- `read_sentinel1(path, *, polarization=None, meta=False, height=None, band_margin=1.0, block=512, pulses=None,
  swath=None, internal_delay=None, troposphere='model', reference_range=None, orbit=None, burst=None,
  range_calibration=True, aux_ins=None)`:
  a Sentinel-1 Level-0 product (.SAFE directory, zip, or one measurement .dat file) as `read_cphd` returns a CPHD;
  `polarization`: by default the co-polarized one, VV of a VV and VH product (SDV) and HH of an HH and HV one (SDH);
  `pulses=(first, last + 1)` reads a part. `orbit=` takes an ESA orbit file (`sentinel1.orbit_from_file`). An IW
  or EW product is read one burst at a time: `swath='IW2'`, `burst=k` (`sentinel1_bursts(path,
  polarization=None)` lists the bursts of each subswath); `meta` then holds `burst` and `beam`, the beam center of
  each pulse; `aux_ins` (ESA's AUX_INS) divides the receiver's gain variation out of the samples.
  `internal_delay`: the instrument's delay removed from the echoes (s), by default estimated from the calibration
  packets; the path of an ESA SLC annotation takes the delay it records (`sentinel1_slc_delay(annotation)`).
  `fastsar.form_sentinel1` forms the product.
- `sentinel1_manifest(path)`: the fields of a Sentinel-1 product's `manifest.safe`, `dict(anx, relative_orbit,
  absolute_orbit, mode, pass)` (`anx`: GPS seconds of the ascending node). `gps_seconds(utc)`: the GPS seconds of
  a UTC time `'YYYY-MM-DDThh:mm:ss.ffffff'` (the packets' time scale), with the leap seconds of its date; `ValueError` before
  2012-07-01.
- `troposphere_delay(tx, rcv, srp)`: two-way delay [P] (s) of a standard atmosphere at the scene reference point
  (Saastamoinen hydrostatic zenith delay, cosecant mapping); what `read_cphd(troposphere='model')` removes.
- `sicd_points(sicd, rows, cols, meta, hae=None)`: local positions of SICD pixels on any grid type.
- `read_sicd(path, native=False)`: the pixels (a memory map, or an array in memory in the machine's byte order)
  and the metadata (`SICDMetadata`) of a SICD file. `native=True` gives complex64 for every pixel type. A file
  that cannot be read raises a `ValueError` that starts with its path, as `read_cphd` does.
- `SICDMetadata`: the class of the SICD metadata that `read_sicd`, `products.sicd_meta` and `products.write_sicd`
  return, a light object over the SICD XML: attribute access by the XML's element names (`sm.Grid.Row.SS`,
  `sm.ImageData.NumRows`, `sm.SCPCOA.GrazeAng`), `get_array()` on vectors and polynomials
  (`sm.GeoData.SCP.ECF.get_array()`), `None` for an absent element, `to_xml_bytes()`, the SICD's projection
  (`project_image_to_ground`, `project_ground_to_image`), and `SICDMetadata.from_xml(xml)` to build one.
- `local_to_ecf(points, meta)`, `ecf_to_local(points, meta)`, `ecf_to_geodetic(ecf)`, `geodetic_to_ecf(lat, lon,
  h)`: frame and WGS-84 conversions (degrees, meters).
- `rereference(S, fmin, df, dref, first=0)`: moves each pulse's reference point by `dref` m of range (`first`: `S`
  holds the samples from `first` on).
- `range_window(toa1, toa2, df, P)`: the slant range a file's samples hold, as an offset [P] of each pulse's period
  c / (2 df) from its reference point's range (zeros: the period is taken about the reference point) and a note
  where the delay window the file states is wider than the period; `read_cphd` places a time-of-arrival file's
  period on the delays its vectors hold instead. `band_on_grid(sc0, scss, fx1, fx2, K, S=None)`:
  the frequency of each pulse's first sample, moved where the band the file states (FX1 to FX2) does not lie on
  the grid SC0 gives it, and a note ([real-data.md](real-data.md#reading-cphd)).
  `band_over_samples(sc0, scss, fx1, fx2, K, collector=None, power=None)`: each pulse's SC0 and SCSS with the band
  over all K samples, where a Capella file states a grid wider than its band and the samples' power [K] (or a
  function returning it) has no edge at the stated band; else the file's own, and a note
  ([real-data.md](real-data.md#capellas-older-cphd-files)). `capella_moving_beam_note(collector, version, mode)`:
  the warning for a Capella stripmap or sliding spotlight of processor 3.10 to 3.19, or None. `read_cphd` raises
  the notes of all three as a `DataWarning`.

## `fastsar.products`

- `multilook(img, la=1, lr=1)`, `to_db(power, floor=1e-30)`, `interferogram(a, b, la=1, lr=1)`, `coherence(a, b,
  w1=5, w2=5)`, `pauli(hh, hv, vv, vh=None, ...)`.
- `geolocate(out, i, j, height=None, iterations=10, tol=1e-4)`: latitude, longitude, ellipsoid height of pixels of a
  `form_cphd` output, on the image plane or on a surface (number or `dem(lat, lon)`); NaN, with a `FastSARWarning`,
  where no point of the surface appears at the pixel.
- `locate(out, lat, lon, height=None)`: fractional pixel coordinates [..., 2] of ground points at `height` above the
  ellipsoid (a number or an array), or on the image plane (`None`), where it undoes `geolocate` without a height.
- `geocode_image(out, data=None, *, spacing=None, crs=None, height=None, order=1, looks=None)`: data on a north-up map
  grid (default the scene's UTM zone) as `dict(data, transform, crs)`, the arguments of `write_geotiff`.
- `read_dem(path, offset=0.0)`: a DEM GeoTIFF, or a list of tiles, as `dem(lat, lon)`; `offset` adds the geoid
  height. Tiles on one grid (adjacent Copernicus tiles) are joined into one raster, interpolated across their seams.
- `project(points, ant, nx, ny, spx, spy, e1, e2)`, `sample(img, ij, order=1)`, `geocode(img, grid, ant, points,
  order=1)`: the same model on a `form_image` grid (`grid`: a dict of `nx, ny, spx, spy, e1, e2`).
- `write_sicd(path, img, template=None, transpose=None, *, radiometric='auto')`: a SICD of a `form_cphd` output (`img`
  the product dict), or of an image on a template SICD's grid, with what the template says of the collection and the
  grid and not of its own pixels ([products.md](products.md#sicd-output)); `radiometric`: a calibration of the image
  (`rgiqe.calibration`'s), `'template'` for the template's block, `None` for none; `'auto'` is none, with a warning
  where the template has one. `sicd_meta(out)`: the metadata (`io.SICDMetadata`) and the SICD-ordered array.
- `write_geotiff(path, data, transform, crs='EPSG:4326', nodata=nan)`: [rows, cols] or [bands, rows, cols].

SICD, SIDD and CPHD files are read and written by FastSAR itself; GeoTIFFs, DEMs and map projections other than
`EPSG:4326` need rasterio.

## `fastsar.stack`

Several collections of one scene ([stack.md](stack.md)). The functions work where the images are (NumPy, CuPy,
JAX) and return arrays of the same kind.

- `ground_grid(center, extent, spacing, azimuth=0.0)`: an Earth-fixed ground grid, horizontal at `center`
  (latitude, longitude, height; without the height 0 m, with a `FastSARWarning`): `dict(origin, e1, e2, spx, spy, shape,
  center, lat, lon, height, azimuth)`, ECEF.
  `as_grid(grid)`: the same from a dict under other names or from a product.
- `register(products, reference=0, *, apply='fourier', max_shift=64, tiles=4, box=5, highpass=32.0,
  coherent=False, form=None)`: one translation per image against the reference; each product gets `registration`
  (`shift`, `shift_px`, `significance`, `correlation`, `found`, `residual_rms`, `residual_median`,
  `residual_worst`, `tile_residuals`, `tiles_used`) and `shift`. `apply`: `'fourier'`, `'reform'` or `None`.
  `coherent`: the translation refined on the complex images; `registration` then has `coherent` (`found`,
  `delta_px`, `tiles_used`, `quality`, `residual_px`, `gain`) and `detected`, `detected_px`.
  `shift_image(out, shift, *, inplace=False)`: a product translated on its grid by a phase ramp on its spectrum.
- `mean(products, *, equalize=None, weights=None, tile=32)`: the incoherent average; `image` (amplitude), `looks`,
  `looks_single`, `looks_by_n`, `looks_ideal`, `looks_independent`, `brightness_spread_db`, `gains`, `inputs`. Where the
  looks cannot be measured (a grid under two tiles, few homogeneous ones), the first six are None and a note says why.
- `coherence(a, b, window=7, *, common_band=True, fringe='tiles', tile=384, floor=True)`: `image` (the coherence),
  `median`, `mean`, `p90`, `above_0p5`, `above_0p7`, `floor` (the same of the displaced pair), `samples`,
  `overlap`, `fringes`, `fringes_found`, `fringe`, `baseline`. `change(a, b, window=7, *, capable=0.9, lost=0.4,
  ...)`: `image` (the intensity ratio, dB), `coherence`, `allowed` (the coherence the two brightnesses allow),
  `capable_fraction`, `changed_fraction`, `coherent_fraction`, `ratio_sigma`.
- `interferogram(a, b, window=7, *, fringe=True, dem=None, dem_step=4, floor=True)`: of a registered pair formed
  on its common support: `image` (the phase, rad), `coherence`, `fringe`, `fringe_per_km`, `fringe_found`,
  `phase_offset`, `height_of_ambiguity`, `height_per_radian`,
  `displacement_per_radian` (negative: the phase times it is motion toward the radar from a to b), `wavelength`,
  `topography`, `phase_std`, `flatness`, and the coherence's statistics and `floor`.
  `coherent_sum(a, b, window=15, *, equalize=True, coherence_window=7, dark=0.01)`: `image` (complex), `gain`
  (`signal`, `noise`, `snr`, `second`, `expected`, `incoherent`, `coherence`), `amplitude_factor`, `fringe`.
- `baseline(a, b, point=None, aperture='square')`: from two CPHD files or products, `inside`, `overlap_range`,
  `overlap_azimuth`, `overlap`, `azimuth_available`, `d_graze`, `d_azimuth`, `critical_graze`,
  `critical_azimuth`, `height_of_ambiguity`, `days`. `common_support(a, b, point=None)`: the selection of each
  collection that covers what both have, `pulses` and `bands` (`form_cphd`'s `aperture=` and `band=`), with
  `phi`, `rho`, `azimuth_deg`, `azimuth_available_deg`, `azimuth_needed_deg`, `overlap_range`, `d_graze`,
  `critical_graze`, `height_of_ambiguity`, `resolution`.
  `geometry(source, channel=0, *, pulses=None)`: a collection's antenna and scene reference positions (`ant`, `srp_pulses`),
  whether its beam moves (`moving`), its band and start without its samples, for the
  pulses `read_cphd` makes of the file, so that `common_support`'s `pulses` are those of `form_cphd(aperture=)`.
- `write_geotiff(path, out, bands=None)`: a stack product on its grid as a GeoTIFF in its UTM zone.
- `process_stack`: as `fastsar.process_stack`.

## `fastsar.planes`, `fastsar.resample`, `fastsar.weighting`

- `planes.to_slant(out, spacing, bounds=None, *, margin=0, valid=None, taps=8, knots=32)`: a ground-plane image on
  axes along the line of sight resampled to the slant plane; `planes.to_ground(out, origin, e1, e2, spacing, shape,
  *, kernel=None, taps=8, pad=None, knots=32)` the reverse. `planes.deramp(out, sign=-1)` brings an image to
  baseband in place. `planes.coa(meta, pulses=None)`: the center of aperture, its time and the antenna's position
  and velocity then. `planes.slant_frame(meta, scp, pulses=None)`, `ground_to_slant(fr, g)`,
  `slant_to_ground(fr, a, r, hz)`: the slant plane and the closed-form maps. `planes.sampling(fr, ant, band,
  points, e1, e2)`, `planes.support(fr, ant, band, d1, d2)`: the spectrum of the image from the collection's
  geometry. `planes.regrid(out, spacing, bounds=None, *, kernel=None, taps=8, pad=None)`: a slant-plane image on
  another grid of its plane (the same axes and scene center point; one spacing for square pixels; cubic for a
  detected image). `planes.footprint(fr, center, e1, e2, bounds, pad=0.0)`: the slant rectangle of a ground
  rectangle and the ground rectangle that holds all of the first. `planes.unambiguous(ant, center, e1, e2, f_hi,
  df)`: the extents across and along the line of sight on the ground that a spotlight's pulse and frequency
  sampling leave unambiguous.
- `resample.lines(src, pos, m=None, *, kernel='sinc', taps=8, pad=None, out=None)` and `resample.warp(src, pos0,
  pos1, shape, *, kernel='sinc', taps=8, pad=None)`: band-limited interpolation along one axis and two-pass warps,
  with positions given exactly or as a `resample.KnotMap(line_knots, out_knots, values, m)`.
  `resample.kernel_table(kernel='sinc', taps=8, nphase=2048)`: the interpolation weights [nphase + 1, taps] they
  use.
- `weighting.sva(img, oversample=2, *, axes=(1, 0), joint=True, inplace=False)`: spatially variant apodization.
  `weighting.keystone(S, ant, fmin, df, scp, e1, symmetric=True)`: the phase history trimmed to a rectangle of
  slant-plane spatial frequencies.

## `fastsar.terrain`

Terrain-informed focusing of a ground-plane spotlight image on axes along the line of sight
([product-options.md](product-options.md#terrain-informed-focusing)). Heights `h` are in meters above the image
plane; a DEM is a function `dem(lat, lon)` of heights above the WGS-84 ellipsoid.

- `as_dem(dem, geoid=None)`: that function from a GeoTIFF path (or a list of tiles), a function or a number;
  `geoid`, the geoid's height above the ellipsoid at the scene, is added, and a file needs it (`0.0` for ellipsoid
  heights).
- `focus(out, dem, *, order=None, block=None, post=None, tol=0.05, check=True)`: removes the terrain's defocus
  from `out['image']` (NumPy, CuPy or JAX array, replaced on its device) and returns `info`, also
  `out['terrain']`: `applied`, `reason`, `band`, `powers`, `edge_rad`, `quadratic_rad`, `height`, `offset`,
  `relief`, `layover`, `outside`, `block`, `post`, `order`, `fit_rad`. `dem` may be `heights`' output.
  `TerrainWarning` (also `fastsar.TerrainWarning`) when the DEM's median over the image is off the image plane by
  more than 10 m plus three times its standard deviation (`check`).
- `heights(out, dem, *, post=None)`: the height of the surface each pixel shows, through layover, on a lattice:
  `dict(h, i, j, post, layover, outside, plane)`.
- `phase_error(out, i, j, h, pulses=257)`: the exact model at pixels showing heights `h`: `(xi, phi)`, the
  azimuth frequency (cycles per pixel) and the phase (rad) of each pulse. `coefficients(out, i, j, h, *, order=4,
  band=None, pulses=257)`: its polynomial in the azimuth frequency, `(c [..., order + 1], band, residual)`; `c[..., 2]`
  is the quadratic phase at the band edge.
- `surface_points(out, dem, i, j, *, post=None)`: the points [..., 3] of the surface that pixels show, for
  `backproject`: the image formed on the surface itself.

## `fastsar.rgiqe`, `fastsar.doctor`

- `rgiqe.Radiometry(cphd_path, meta, *, channel=0, pulses=None, nesz_db=None, sicd=None, sigma0_db=None,
  scene_sigma0_db=-10.0, eval_pulses=64, history=None, adopt=None)` with `gain_db`, `nesz_db`, `snr`, `rniirs`;
  `history` is the phase history already read, from which the noise is measured in place of the file; `pointing`
  is how the data had the antenna pattern pointed (`'file'`, `'reference point'`, or `None` when neither agrees
  with them within 0.4 of a half-power radius of the two-way beam, or when they cannot tell and the file points the
  pattern off the scene: the model then has no trusted pattern, the
  areas other than `'tasked'` are refused and `calibration` writes constant factors), and `footprint` the check
  behind it, of the antenna block against the beam's footprint in the phase history: a dict with `status`
  (`'consistent'`, `'inconsistent'`, `'unchecked'` with `reason`), `correlation`, `fitted_correlation`, `offset`,
  `offset_m`, `radius_m`, `ratio`, the same under `file` and `reference_point` for each pointing, and `width`,
  the footprint's measured width over that of the modeled two-way beam along the antenna's X and Y axes
  ([product-options.md](product-options.md#the-antenna-patterns-pointing)); `moving` says whether the pulses'
  scene reference points move (a stripmap, a sliding spotlight), and `adopt` is a `Radiometry` of another
  stretch of the same collection's pulses whose check is taken over in place of a measurement;
  `rgiqe.area_mask(rad, points, kind, bandwidth_area, samples, tasked=None, tasked_rniirs=None, *,
  ambiguities=True, black_sigma0_db=-10.0)` and `rgiqe.area_bounds(rad, kind, center, e1, e2, bandwidth_area,
  samples, tasked=None, tasked_rniirs=None, *, step=50.0, limit=30000.0, ambiguities=True,
  black_sigma0_db=-10.0)`: `'black'` ends where a scene of `black_sigma0_db` has an SNR of 1, and the RNIIRS
  kinds keep the RGIQE's reference of 0 dB; `rgiqe.rniirs(information_density)`,
  `information_density(rniirs)`, `snr_to_rniirs(bandwidth_area, snr)`, `rniirs_to_snr(bandwidth_area, rniirs)`.
- `rgiqe.calibration(rad, sicd, samples, bandwidth_area, coherent=None, noise=None, *, clutter=None, tasked=None,
  region=None, tolerance_db=0.1, max_order=8, constant=None)`: the content of the SICD `Radiometric` block of an image,
  as a dict: `noise_db` (the constant of `NoisePoly`), `rcs`, `sigma0`, `beta0`, `gamma0` (polynomial coefficients in
  SICD's image coordinates), `order`, `residual_db`, `nesz_db`, `source`, `constant` (the factors written without
  the gain's variation: by default when `rad.pointing` is `None`). `rgiqe.reference_levels(cphd_path, meta, channel=0)`:
  (PTRef, PNRef / BNRef) of a CPHD file, `None` for one it does not state. `rgiqe.support_area(ant, band, point)`:
  the ground-plane area of an image's spatial-frequency support, and `rgiqe.clutter_gain(ant, fmin, df, K, point,
  pulse_weights=None, frequency_weights=None)` the sum of the squared weights times the samples' density in it
  ([product-options.md](product-options.md#processed-area-by-image-quality)).
- `python -m fastsar.doctor [--install] [--json] [--no-probe]`, also `fastsar-doctor`, or `doctor.main(argv=None)`
  (the exit code: 0 when some backend runs, 1 when none does): what this machine can run and the commands that
  install what is missing. `doctor.check(probe=True)` returns it as a dict, `doctor.report(c)` as text.

## `fastsar.sidd`, `fastsar.remap`

- `sidd.write_sidd(path, out, *, remap='nrl', remap_args=None, valid=None, shadows_down=True, version=3,
  product_name=None, classification='UNCLASSIFIED', sicd=None, collections=None, product_class=None,
  product_type=None, extensions=None)` (`collections`: the SICD metadata of each input of a product made from
  several collections, one `ExploitationFeatures` `Collection` each; a product on the ground plane or on the slant
  plane) returns the metadata written, a `sidd.SIDDMetadata` (attribute access by the XML's element names,
  `to_xml_bytes()`). `sidd.to_display(out, remap='nrl', valid=None, shadows_down=True, **remap_args)`,
  `sidd.shadows_down(out)`, `sidd.orient(array, transform)`.
- `remap.remap(x, name='nrl', **kw)` and the named remaps `density`, `brighter`, `darker`, `highcontrast`, `pedf`,
  `nrl`, `log`, `linear` (`remap.REMAPS` maps the names to them). `remap.amplitude_to_density(x, *, dmin=30.0,
  mmult=40.0, mean=None, valid=None)`: the density values under the named density remaps. A NaN pixel comes out black, an
  infinite one white, and neither enters a statistic of a remap.
  `remap.percentile(v, p, halfwidth=32)`: the percentile those remaps take, on the host or the device.

## `fastsar.quick`

- `quicklook`: as `fastsar.quicklook`.
- `write_png(path, image, level=1)`: a uint8 image [rows, cols] (gray) or [rows, cols, 3 or 4] as a PNG file,
  with the standard library alone; the rows are deflated in blocks on all cores.
- `read_png(path)`: an 8-bit gray, RGB or RGBA PNG file that is not interlaced, as a uint8 array.

## `fastsar.autofocus`

- `image_autofocus(img, mode, **kw)`: `(img2, info)` for a baseband image whose axis 0 is azimuth; mode
  `'quadratic'`, `'pga'`, `'spatially_variant'`, `'spatially_variant_pga'` or `None`
  ([product-options.md](product-options.md#autofocus-on-the-image)). `quadratic(img, *, iterations=6, lines=0.3,
  tol=0.02, guard=True, ...)` and `spatially_variant(img, *, block=512, overlap=0.5, method='quadratic', order=2,
  guard=True, ...)` are the modes themselves.
- `autofocus(S, ant, fmin, df, nx, ny, spx, spy, e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0), *, rounds=2,
  pga_kwargs=None, **form_kwargs)`: returns `(image, phi)`, phi per pulse. `pga(img, *, ...)` works on an image in
  the polar-format convention; `deramp_phase` and `pulse_bins` support it.

## `fastsar.moving`

The stages after formation for a moving-beam image
([product-options.md](product-options.md#moving-beam-collections)); each takes a NumPy, CuPy or JAX array.

- `baseband(out, sign=-1)`: a `form_cphd` product of a moving beam brought to baseband in place, exactly at every
  pixel on both axes. `beam_model(ant, srp, t, dsin, sine=None)`, `center_time(bm, X, iterations=12, reach=1.3)` and
  `spectrum(bm, ant, band, K, points, e1, e2, umax=1.0)`: the smooth model of the beam, the time its center
  crosses a ground point, and the spectrum of the image there (center, widths, shear).
- `autofocus(img, mode='quadratic', *, band=None, footprint=None, block=None, overlap=0.5, guard=True, ...)`:
  `(img2, info)` for a baseband image whose axis 0 is along the track; mode `'quadratic'` or
  `'spatially_variant'`. `band(out)`: the `band` argument from a product.
- `band_limit(img, keep)`: the azimuth frequencies of `keep` [nx] kept, exact zeros preserved.

## `fastsar.scansar`

- `form_scansar`: as `fastsar.form_scansar`.
- `burst_power(col, meta, points, *, range_looks=1, window=True, backend='auto', upsample=8)`: the power of one
  burst's image at points [N, 3], summed over `range_looks` sub-bands of the chirp.
- `footprint(meta, wavelength, azimuth_fraction=0.8, squint=0.0)`: a burst's (near, far) slant range and the band
  of the sine of the look angle it is formed over. `pattern(u, wavelength, antenna_length)`: the two-way power
  pattern of a uniform antenna, `sinc^4(L u / lambda)`.

## `fastsar.sentinel1`, `fastsar.tops`

Sentinel-1 Level-0 ([sentinel1.md](sentinel1.md)). `fastsar.tops` forms TOPS bursts by exact backprojection on the
`'cpu'` and `'cuda'` backends; the `'jax'` and `'tpu'` backends are refused with a `ValueError` (no burst former in
this release), and `'auto'` takes the GPU where CuPy has one and otherwise the CPU.

- `tops.form_sentinel1`: as `fastsar.form_sentinel1`.
- `tops.BurstFormer(col, meta, *, backend='auto', bandwidth=None, window=None, range_hamming=None,
  antenna_length=12.3, moving_receiver=True, doppler_shift=True, upsample=8, precision='float32')`: one burst
  (`io.read_sentinel1(..., burst=k, meta=True)`) prepared for any part of a ground grid, its range profiles kept on
  the device until `release()`, which is called after its last `plane` has returned; `plane(origin, n0, n1, sp0, sp1, e1, e2, mask=None)` forms that part.
  `tops.ground_burst(col, meta, origin, nx, ny, spx, spy, e1, e2, *, ...)`: one burst on a ground grid by it.
- `tops.slc_burst(col, meta, points, *, ranges=None, backend='auto', bandwidth=None, window=0.75,
  range_hamming=0.75, ...)`: one burst on the points of an SLC grid with ESA's processing, in ESA's phase
  convention (and in ESA's digital numbers with `aux_cal` and `aux_ins`).
- `tops.native_grid(meta, height=0.0, spacing=None)`: a burst's SLC grid by ESA's definitions from Level-0 alone;
  `tops.annotation_grid(annotation, burst)` the grid of an ESA SLC annotation, `tops.grid_heights(g)` its pixels'
  heights, and `tops.zero_doppler_grid(meta, times, ranges, height=0.0, step=32)` the points [L, N, 3] of a grid (NaN,
  with a `FastSARWarning`, where a DEM given as `height` has no height).
- `tops.radiometry(meta, pts, aux_cal=None, aux_ins=None, *, ...)`: the factor that takes a burst's image to beta
  nought; `tops.noise_floor(meta, maps, factor, *, ...)` the receiver's noise in it.
- `tops.slc_doppler(meta, grid, height=0.0, step=(16, 64))`: each pixel's azimuth spectrum center on an SLC grid,
  the deramp of ESA's TOPS products. `tops.slc_sicd(result)`: the SICD metadata and array of one burst of
  `form_sentinel1(grid='slc')`.
- `tops.write_ground(path, out, *, formats=('sicd',), geotiff_spacing=None, crs=None)` and
  `tops.write_slc(path, result, *, formats=('sicd',), meta=None, height=0.0)`: SICD, GeoTIFF and a JSON sidecar of
  a ground product or of one SLC burst; `path` without extension comes first, as in the other writers.
- `sentinel1.tops_beam(meta, *, bandwidth=None, window=0.75, antenna_length=12.3, moving_receiver=True,
  doppler_shift=True)`: the `beam` of `backproject` for a burst read with `meta=True`.
- `sentinel1.orbit_from_file(path)`: the state vectors of an ESA orbit file (AUX_POEORB, AUX_RESORB).
  `sentinel1.read_aux_cal(path)`, `read_aux_cal_azimuth(path)`, `read_aux_pp1(path)`, `read_aux_ins(path)`: ESA's
  auxiliary products as dicts.
- `sentinel1.burst_id(t_mid, t_anx, relative_orbit, mode='IW')`: ESA's burst ID.
  `sentinel1.fit_steering(t, aba, tol=3.0)`: a burst's azimuth steering from its packets.
  `sentinel1.doppler_centroid(z, prf, phase=None)`: the Doppler centroid of pulses.
  `sentinel1.sampling_frequency(range_decimation)` and `sentinel1.chirp(tx_start_frequency, tx_ramp_rate,
  tx_pulse_length, fs)`: the instrument's sampling rate and transmitted pulse.
  `sentinel1.replica_delay(pulses, combo, nominal, fs, up=8)`: the internal delay of a reconstructed replica.
  `sentinel1.echo_delay_correction(mission)`: the delay `io.read_sentinel1` adds to the echoes in every mode (stripmap
  since 1.0).
- Radiometry: `sentinel1.beta_constant(mission, mode)`, `beam_gain(aux_pp1, swath, polarization)`,
  `elevation_nadir(mission, aux_pp1=None, mode='IW')`, `element_gain(psi, pattern=None)`, `range_gain(meta, points,
  aux_cal, aux_ins, polarization, *, reference_range=800000.0, spreading=True, height=None, nadir=None)` and
  `receiver_gain(coefficients, swst, pulse_length, n, fs)`: ESA's calibration constants and gains.
  `sentinel1.BETA_CALIBRATION` (the beta nought constants per mission and mode), `sentinel1.ESA_PROCESSING` (ESA's
  processed band and windows per subswath) and `sentinel1.DN_SCALE` (the scale of ESA's digital numbers per mode).

## `fastsar.patches`

- `form_mosaic(fx, ant, origin, nx, ny, spx, spy, e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0), *, patch=(128, 128),
  crop=0, beam=None, umax=1.0, awin=None, ..., backend='auto', ..., exact=False, ..., amask=False, receive=None,
  troposphere=None, pmax='auto')`: image on the
  grid `origin + i spx e1 + j spy e2`. `fx`:
  `dict(S, fmin, df, ref, band)`. `beam(idx, points) -> u`: normalized azimuth coordinate; pulses with |u| <=
  `umax` serve a patch. `amask`: the azimuth window is zero beyond `umax` instead of held at its edge value.
  `receive`, `troposphere`: a raw reader's `meta['receive']` and `meta['troposphere']`, each patch then formed with
  the receiver at its center's echo time and the troposphere delay of its own center removed. `pmax`:
  `ImageFormer`'s, for every patch (`'auto'`: 0.4 for patches with the azimuth window in their final stage, which
  is how a beam and `awin` form them); `info`'s dicts carry each patch's `plan`.
- `form_stripmap(data, p, *, ...)`: mosaic of straight-track echoes; returns `(image, r, x)`.
- `echoes_to_fx(data, p, compressed=False, rwin=None)`, `stripmap_beam(p, ant, direction=(1.0, 0.0, 0.0))`,
  `straight_track(p, height=0.0)`, `simulate(p, ant, targets, amp=None, beam=None)`, `backproject(data, p, ant,
  points, *, ...)`: the straight-track model on any track; `report_timing()` (with `FASTSAR_TIMING=1`).

## `fastsar.stripmap`, `fastsar.burst`

Stripmap and burst-mode collections by omega-k and the range-Doppler algorithm, simulated on a straight track
or given on an orbit ([stripmap-burst.md](stripmap-burst.md)).

- `stripmap.make_params(*, ...)` (X-band airborne defaults) builds a `stripmap.StripParams`;
  `stripmap.simulate(p, targets, amp=None)`, `stripmap.focus_stripmap(data, p, algorithm='omegak', *, ...)` with
  `'omegak'`, `'rda'` or `'bp'`, returning `(image, r, x)`; also `omegak(data, p, *, ...)`, `rda(data, p, *,
  ...)`, `backproject(data, p, x, r, *, ...)`, `window(spec)`, `pattern(p, u)`, `matched_filter(p, n)`,
  `range_compress(raw, p, rwin=None, dtype='float32')`, `doppler(p, n)`, `axes(p, r_ref=None, nr=None, na=None)`,
  `resolution(p, rwin=None, awin=None, umax=1.0)` and `irf_width(w, n=4096, pad=64)`. `omegak`, `rda` and
  `focus_stripmap` take `backend=` (`'auto'`, the default, as `form_image`'s; `'cpu'`, `'cuda'`, `'jax'`, `'tpu'`;
  `'bp'` ignores it).
- `stripmap.focus_orbit(data, p, ant, *, algorithm='omegak', compressed=False, rwin=None, awin=None, umax=1.0,
  velocity='block', target_db=-70.0, block=None, height=0.0, src=True, dtype='float32', taps=16, backend='auto')`:
  omega-k or RDA of echoes collected along an orbit, the antenna positions `ant` [na, 3] in a local Earth-fixed
  frame (z up) at the pulse times of `p`, with one effective velocity per block of slant range (`velocity='block'`,
  block widths from the quadratic-phase error model at `target_db`) or one for the scene (`'scene'`). Returns
  `dict(image, eta, r, points, velocity, blocks, predicted_error_db, velocity_gradient, aperture_s,
  track_residual_m, notes)`: row `i` at the true zero-Doppler time `eta[i]`, column `j` at the slant range `r[j]`,
  `points(rows, cols)` the pixels' points on the plane `z = height`. `predicted_error_db` is the velocity model's
  error alone; where `track_residual_m` is above a hundredth of a wavelength it does not hold, and a
  `FastSARWarning` says so (usually the pulses are not evenly spaced in time).
- `burst.make_bursts(mode='tops', *, nburst=1, ...)` builds `burst.BurstParams`, a `StripParams` with the steering
  rate; `burst.simulate(bp, targets, amp=None)`, `burst.focus_burst(raw, bp, algorithm='omegak', *, ...)` returning
  `(image, r, x)` (`backend=` as `omegak`'s), `burst.mosaic(images, bursts, r_ref=None, umax=1.0)`; also
  `burst.backproject(data, bp, x, r, *, ...)`, `burst.elevation(bp, r)`, `burst.upsampling(bp)`,
  `burst.coverage(bp, x, r, awin=None, umax=1.0)` and `burst.resolution(bp, x, r, awin=None, umax=1.0, n=4001)`.

## `fastsar.toa`

- `toa.to_fx(x, sc0, scss, fx1, fx2, *, sgn=-1, samples=None, block=64 << 20)`: time-of-arrival vectors `x`
  [pulses, N] (NumPy, CuPy or JAX; the result is of the same kind and on the same device) with their per-vector
  parameters `SC0`, `SCSS` (s), `FX1`, `FX2` (Hz) -> `(S, f0, df)`: the frequency samples of each vector's band
  at `f0 + k df`, in `form_image`'s convention, by the transform the CPHD standard's phase model fixes
  ([real-data.md](real-data.md#reading-cphd)). `read_cphd` applies it to a TOA file.
- `toa.from_fx(S, fmin, df, *, osr=1.25, n=None, sgn=-1, band=None)` -> `(x, sc0, scss)`: the TOA vectors of
  frequency samples, over one period `1 / df`, with the sample at zero delay in the middle.
- `toa.grid(sc0, scss, fx1, fx2, N, tol=1e-6)`: the frequency grid of TOA vectors of N samples (`K`, `f0`, `df`,
  the band's samples of each vector).

## `fastsar.quality`, `fastsar.sim`

- `quality.point_target(img, ij, d_az=1.0, d_rg=1.0, *, ...)`: resolution, PSLR, ISLR, peak, in clutter too (within
  about 3% of the widths of the point alone where it stands 30 dB over the clutter, 10% at 20 dB). For one return by itself:
  of two that lie one to 2.5 pixels apart, in an unweighted image with axes along the track of a squinted collection, about half
  came out over 10% off in width at a pixel of 0.96 of the resolution (a band turned by 12 degrees), and one in 60 at 0.9.
  `quality.upsample(patch, up=16)`.
- `sim.make_collect(*, ...)` builds a `sim.Collect`; `sim.simulate(col, pos, amp, eps=1e-12, nthreads=0)` (needs
  finufft), `sim.simulate_brute(col, pos, amp)`, `sim.add_noise(S, sigma, rng)`.
- Raw look-alikes for the readers' tests: `sim.write_nisar`, `sim.write_palsar`, `sim.write_sentinel1`,
  `sim.write_sentinel1_tops(path, pos, amp, lat, lon, height=0.0, heading=0.0, *, ...)` (IW or EW bursts by swath
  number, with the steered beam), `sim.write_palsar_scansar(directory, pos, amp, lat, lon, ...)` (beams in bursts,
  each with its PRF, window and the lines at its start that echo the previous beam), `sim.write_ers(directory,
  col, pos, amp, lat, lon, ..., flavor='esa', missing=(), swst_step=None)`.
- `sim.write_cphd(path, col, S, lat, lon, height=0.0, heading=0.0, *, ..., pt_ref=None, pn_ref=None, beam=None,
  ..., domain='FX', sample_format='CF8', sgn=-1, toa_samples=None, toa_osr=1.25)`: a
  simulated collection as a CPHD 1.0.1 file placed on the Earth, with the reference levels PTRef and PNRef and an
  antenna block when they are given (`boresight=` turns the frames written off the scene center, for a file
  whose stated pointing is not the beam's). `domain='TOA'` writes the collection as a time-of-arrival file
  (`toa.from_fx`), `sample_format` `'CI4'` or `'CI2'` as integers scaled per vector by `AmpSF`, `sgn=1` the
  conjugate samples under `SGN` +1. `sim.beam_gain(col, pos, beam)`: the two-way amplitude gain of
  scatterers under that antenna. `sim.to_ecf(points, lat, lon, height=0.0, heading=0.0)` and
  `sim.from_ecf(points, lat, lon, height=0.0, heading=0.0)`: the simulator's frame and ECF;
  `sim.enu_axes(lat, lon)`: the east, north and up vectors there.

## Units and frames of the results

Two entries are easy to misread:

> **`graze` is in radians in a result** (`form_cphd`, `process_cphd`, `process_stack`, `quicklook`) **and in degrees in
> `process_stack`'s `inputs[k]['graze']` and in every angle of `stack.baseline` and of a pair's `baseline`.** Use
> `np.degrees(out['graze'])` beside them.

> **`height=` you give is meters above the WGS-84 ellipsoid; `out['height']` is the local z of the image plane**, meters
> above the plane through `meta['origin']`, near 0 on a default grid. Do not pass `out['height']` as `height=`. The
> height above the ellipsoid of a pixel is the third value `products.geolocate` returns, and the grid's center has it in
> `out['grid']['height']` where the result has a `grid`.

The frames: *local* is the Cartesian frame of `read_cphd`, z up at its origin, in meters; *ECEF* is Earth-centered,
Earth-fixed WGS-84, in meters. `local = (ecef - meta['origin']) @ meta['R'].T` (`io.ecf_to_local`, `io.local_to_ecf`).

**`form_cphd`, `process_cphd`, `process_stack` and `quicklook`.**

| Key | Unit and frame |
|---|---|
| `image` | complex: a scatterer of amplitude a peaks at a times the window sum ([products.md](products.md#amplitude-and-radiometric-calibration)). A SIDD's is amplitude, a mean's the root of the mean power, `coherence`'s 0 to 1, `change`'s the intensity ratio b over a in dB, `interferogram`'s rad |
| `origin`, `center`, `scp`, `display_origin` | local, m: pixel (0, 0); the center; the scene center point of a filled slant grid; the display's pixel (0, 0) |
| `e1`, `e2`, `row`, `col` | local unit vectors |
| `spx`, `spy`, `row_ss`, `col_ss` | m per pixel, in the image plane |
| `height` | local z of the plane, m (see above) |
| `graze` | rad, at mid-aperture (see above) |
| `band` | (first, last) frequency, Hz |
| `bandwidth` | cycles per m along `e1` and `e2` (two-way wavenumber over 2 pi); a spotlight's: at the center of the aperture, SICD's `ImpRespBW` |
| `impulse_width` | m along `e1` and `e2`: the image's own -3 dB widths at the scene center, with its window (spotlights, but not a SIDD) |
| `center_band` | cycles per m: the ends of `bandwidth`, (least, greatest) along `e1` and `e2` (spotlights) |
| `dsin` | spread of the sine of the look angle, no unit |
| `phase_error` | rad per pulse used |
| `pulses` | (first, last + 1) of the pulses read |
| `range_window` | `width` m of slant range; `held` a fraction of the grid |
| `shift` | m along `e1` and `e2` |
| `corners` | latitude and longitude, degrees |
| `pixel`, `resolution`, `finest` | m on the ground |
| `cut` | counts of pulses and samples; `signal_bytes`, `of_bytes` bytes |
| `displacement_px` | pixels along `e1` and `e2` |
| `corner_error` | (rad, dB) |
| `looks` | a count (`quicklook`) or an equivalent number of looks (a mean, with `looks_single`, `looks_by_n`, `looks_ideal`, `looks_independent`); `brightness_spread_db` dB |
| `count`, `tiles_selected`, `reference` | counts, an index |
| `gains` | factors on power |
| `timing` | s; `megapixels`, `megapixels_per_second` as named |
| `grid` | `origin`, `center` ECEF m; `e1`, `e2` ECEF unit vectors; `spx`, `spy` m; `lat`, `lon` degrees; `height` m above the ellipsoid; `azimuth` of `e2`, degrees clockwise from north |
| `inputs` | `graze` degrees; `azimuth` of the radar as seen from the scene, degrees clockwise from north; `band` Hz; `shift` m; `gain` on power |
| `registrations` | `shift` m and `shift_px` pixels along `e1` and `e2`; `residual_*` m |
| `support` (a pair's) | `phi` rad; `*_deg`, `d_graze`, `critical_graze` degrees; `rho` cycles per m; `resolution`, `height_of_ambiguity` m; `overlap_*` fractions |
| `baseline` (a pair's) | `graze`, `azimuth`, `d_graze`, `d_azimuth`, `critical_*` degrees; `height_of_ambiguity` m; `overlap*`, `azimuth_available` fractions; `days` of 86,400 s, b's start less a's |
| `radiometric` | `rcs`, `sigma0`, `beta0`, `gamma0`: polynomials in meters from the scene center point along `urow` and `ucol` (ECEF unit vectors), the factor on pixel power; `scp` ECEF m; `*_db` dB |
| `autofocus_info` | `*_rad` and `phi` rad; `band` cycles per pixel |

An interferogram adds `displacement_per_radian` and `height_per_radian` (m per rad), `wavelength` and
`height_of_ambiguity` (m), `fringe` (cycles per pixel), `fringe_per_km` (cycles per km), `phase_offset` and
`phase_std` (rad).

**`form_sentinel1`.** `origin`, `e1`, `e2`, `spx`, `spy`, `band` and `bandwidth` as above; `quicklook` and
`noise_quicklook` are power per look (beta nought with ESA's calibration files, else in the image's units squared);
`quicklook_burst` is an index into `bursts`; `burst_ids` are ESA's; `regions` holds pixels (`i0`, `i1`, `j0`, `j1`),
counts
and `seconds`; `timing` is in s. On the SLC grid, `points` [L, N, 3] is local, m, and `grid` holds `times` (GPS s),
`taus`
(two-way s), `ranges` (slant, m), `dt` (s) and `fs` (Hz).

**`form_scansar`.** `data` is amplitude; `transform` maps pixel corners to `crs` (m in a UTM zone, degrees in a
geographic one); `looks` is the sum of the looks' pattern weights; `beam` the beam's number, 0 for none; `profiles`
holds
`range` (slant, m), `db`, `fit` and `offset` (dB) and `beam_center` (sine of the look angle); `bursts` the entries of
`io.palsar_bursts`; `timing` is in s; `meta['wavelength']` and `meta['antenna_length']` are in m.

**The readers.** The history: `S` [P, K]; `ant` [P, 3] local, m; `fmin` and `df` Hz. Their `meta`:

| Key | Unit and frame |
|---|---|
| `tx`, `rcv`, `srp_pulses`, `image_area`, `refpt` | local, m |
| `origin`, `srp` | ECEF, m |
| `R` | [3, 3]: the local axes, in ECEF, as rows |
| `ref`, `range_window` | one-way range per pulse, m |
| `range_period` | one-way, m |
| `start` | UTC, ISO 8601 |
| `tx_time`, `rcv_time` | s: from the collection's start (`read_cphd`), from midnight UTC of the orbit's or the file's day (`read_nisar`, `read_palsar`, `read_ers`), GPS seconds (`read_sentinel1`) |
| `start_tx_time` | the raw readers': `tx_time` at `start`, s |
| `doppler`, `prf` | Hz |
| `slant_range` | (near, far), m |
| `pulses`, `samples`, `vectors`, `channel_index`, `signal_bytes` | indices, bytes |
| `receive` | `vel` local, m/s; `delay` s |
| `troposphere` | `delay` two-way, s |
| `tx_velocity` | local, m/s |
| `orbit` (Sentinel-1) | (GPS s, ECEF m, ECEF m/s) |
| `beam` (a TOPS burst) | `d` [P, 3] local unit vectors, `s` [P] sines, `t` and `t_c` GPS s, `rate` rad/s, `speed` [P] m/s |
| `burst` (Sentinel-1) | `t_first`, `t_last`, `t_mid`, `anx` GPS s; `window`, `chirp_length`, `internal_delay` s; `prf`, `fs`, `residual_doppler` Hz; `chirp_rate` Hz/s; `rx_gain_db` dB |
| `burst` (PALSAR) | `prf` Hz; `slant_range` m; `time` s, as `tx_time` |

## Environment variables

[performance.md](performance.md#environment-variables) lists the stable variables, which the promise covers, and
the internal ones, which may change in any release. (`FFBP_CPU_FLAGS`, the former name of `FASTSAR_CPU_FLAGS`, and
`FASTSAR_PFA_PROGRAM` were removed in 1.0.0.)

## Experimental

These warn with `fastsar.ExperimentalWarning` on their first use in a process, and may change or go in any minor
release ([versioning.md](versioning.md#experimental-features)):

- `io.read_ers` (ERS-1/2 raw data): not compared with a processed product of ESA or ASF.
- Time-of-arrival CPHD files (`io.read_cphd` and everything that reads through it): checked against FastSAR's own
  writer only, since no public TOA file exists.
- CPHD 0.3 files: checked on simulated files only.
- Sentinel-1 wave-mode Level-0 data (`io.read_sentinel1`): ESA distributes no wave Level-0 product, so no read has
  been compared with ESA's WV SLC; the imagettes of the swath read come as one collection (`pulses=` picks one).
- `ExactFormer(backend='metal')` (Apple GPUs): not run at every release; `'auto'` never chooses it.

## Removed in 1.0.0

0.5.0 deprecated these, and they worked through 0.x with a `fastsar.FastSARDeprecationWarning`; 1.0.0 removed them
([migrating.md](migrating.md#from-05-to-10) gives the line to write instead):

- Options given by position: those of `io.read_cphd` after `sicd`; of `io.read_nisar`, `read_palsar`, `read_ers`
  and `read_sentinel1` after the path; of `autofocus.pga` after the image and of `autofocus.autofocus` after `e2`;
  of `stripmap.make_params`, `omegak`, `rda`, `backproject` and `focus_stripmap` (after `algorithm`); of
  `burst.make_bursts` after `mode`, `burst.backproject` and `focus_burst` (after `algorithm`); of
  `patches.backproject`, `form_stripmap` and `form_mosaic` (after `e2`); of `quality.point_target` after `d_rg`;
  of `products.geocode_image` after `data`; of `sim.make_collect` and of the `sim` writers after `heading`; of
  `remap.amplitude_to_density`; of `rgiqe.area_bounds` after `tasked_rniirs`; of `sentinel1.tops_beam` and of
  `sentinel1.range_gain` after `polarization`. They raise `TypeError`.
- `troposphere=None`, in every function that takes `troposphere`, and `troposphere=True` in `io.read_cphd`: they
  raise `ValueError`.
- The order (data, path) of `tops.write_ground` and `tops.write_slc`.
- The key `seconds` of `form_scansar`'s result (`timing['total']`).
- Keywords beyond the grid's in `products.project` (`TypeError`).
- `ImageFormer(padded=)` (`TypeError`).
- The environment variable `FFBP_CPU_FLAGS` (`FASTSAR_CPU_FLAGS`), and `FASTSAR_PFA_PROGRAM=jax`, the polar-format
  program of 0.3.0, with its variables `FASTSAR_PFA_CZT` and `FASTSAR_PFA_GATHER`: no longer read.

Also removed in 1.0.0, without a deprecation (the public API's rules for experimental features,
[versioning.md](versioning.md#experimental-features)): `io.read_radarsat1` and `sim.write_radarsat1`, which never
read a real RADARSAT-1 frame; `io.read_collection` refuses a RADARSAT-1 product.
