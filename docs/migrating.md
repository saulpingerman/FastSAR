# Migrating

## From 1.0.0 to 1.0.1

No call changes. Make these results of 1.0.0 again, or read them anew:

- Images of ALOS PALSAR quad-pol products (PLR), of any release so far: they are out of focus in range.
- Mosaics that `cuda` formed (`form_cphd` and `process_cphd` of moving beams, `patches.form_mosaic`) and images of
  `form_scansar` made on the GPU with `CUPY_CUDA_PER_THREAD_DEFAULT_STREAM=1`.
- Pictures by `remap.nrl`, the default, and `remap.log`, and SIDDs and displays made with them, of images that hold a
  NaN or an infinite pixel. FastSAR's complex images hold none; the maps of `form_scansar` and
  `products.geocode_image` do, where nothing was seen.
- Images of `backproject` at points some of which have a NaN height, on `jax` and on `cuda`, and on every backend with
  `beam=`; and those with voids coded as a number (-9999) at frequencies under 700 MHz.
- The resolution stated in SIDDs of spotlights. The pixels hold; write the files again.
- Coherence, change and interferograms of pairs that `process_stack` formed with `reader_options=dict(samples=...)`:
  form them again with a larger `window`, since the ground resolution is now coarser and the coherence and its floor
  are both higher ([changelog](../CHANGELOG.md)).

The rest of the [changelog](../CHANGELOG.md) for 1.0.1 changes one result, by little: ALOS PALSAR stripmaps (FBS and FBD)
keep echoes at the end of one line in 400 to 930 that 1.0.0 left out. On two scenes the difference lies 49 to 52 dB
under the signal over the whole read, and 22 to 25 dB under it at the far edge of the swath, where it is largest.

## From 0.5 to 1.0

1.0.0 removes every call that 0.5.0 deprecated and refuses some that 0.5.0 took for something else ([calls to
change](#calls-to-change)). Other calls run as they are and give another result ([behavior that
changes](#behavior-that-changes)). Some results of 0.5.0 and earlier were wrong and are worth [making
again](#results-to-make-again). The [changelog](https://github.com/saulpingerman/FastSAR/blob/main/CHANGELOG.md) gives
the measurements.

1.0.0 needs Python 3.11 or later.

### Calls to change

0.5 warns about the calls in the first nine rows. To find them in your code, run it once under 0.5 with the warning
turned into an error:

```bash
python -W error::DeprecationWarning your_script.py
```

The other rows are calls that 0.5 took without a warning.

| 0.5 | 1.0 |
|---|---|
| options passed by position: `io.read_cphd(path, None, 'VV', True)` | by keyword: `io.read_cphd(path, channel='VV', meta=True)`; by position they raise `TypeError` |
| `troposphere=None` | `'auto'` in `form_cphd`, `process_cphd`, `process_stack`, `io.read_cphd`, `quicklook`'s `reader_options` and `form_sentinel1`; `False` in the raw-data readers. `None` raises `ValueError` |
| `io.read_cphd(path, troposphere=True)` | `troposphere='file'` (`True` raises `ValueError`) |
| `tops.write_ground(out, 'scene')`, `tops.write_slc(slc, 'burst0')` | the path first: `tops.write_ground('scene', out)`, `tops.write_slc('burst0', slc)` |
| `form_scansar(...)['seconds']` | `['timing']['total']` |
| extra keywords to `products.project` | left out (they raise `TypeError`) |
| `ImageFormer(..., padded=...)` | nothing: it served `patches.form_mosaic` alone |
| `FFBP_CPU_FLAGS=...` | `FASTSAR_CPU_FLAGS=...` (the old name is no longer read) |
| `FASTSAR_PFA_PROGRAM=jax` (0.3.0's polar format program), `FASTSAR_PFA_CZT`, `FASTSAR_PFA_GATHER` | nothing: polar format forms by its stages on every backend, and the variables are no longer read |
| `window=None`, or a name such as `window='uniform'` | `window=False` for none, `True` for the Taylor window; anything else raises `TypeError`. 0.5 took `None` for `False` and every name for `True` |
| `process_cphd(autofocus=None)` | `autofocus='auto'`, the default, for what `None` meant (`'quadratic'`), or `False` for none; `None` raises `ValueError` |
| `form_cphd(autofocus='none')`, or another name | `autofocus=False` or `True`; a name raises `TypeError` (0.5 ran the autofocus for every name) |
| `process_cphd(cphd, 'image.tif')`, or a name in `.tiff`, `.png`, `.jpg` or `.jpeg` | a name in `.nitf` or `.ntf`, which is what it writes; the others raise `ValueError`. A GeoTIFF is `products.write_geotiff(path, **products.geocode_image(out))` |
| `products.locate(out, lat, lon)` | `products.locate(out, lat, lon, height)`; without the height it now takes the image plane instead of 0 m, which `height=0.0` still gives |
| `stack.ground_grid((lat, lon), ...)` | `(lat, lon, height)`; without the height the grid still lies at 0 m, now with a warning |
| `patches.form_mosaic(...)` and `form_stripmap(...)` without a `backend` | `backend='cpu'` to stay on the CPU: the default is now `'auto'`, a GPU or a TPU where there is one |
| `sentinel1.beam_gain(..., polarisation=)`, `range_gain(..., polarisation=)` | `polarization=` (the old spelling raises `TypeError`) |
| `form_image(..., pfa_guard=)` | left out: it has no effect and warns |
| `io.read_radarsat1(path)`, `sim.write_radarsat1(...)` (experimental) | nothing: RADARSAT-1 raw data are not read in 1.0 (the reader never ran on a real frame), and `io.read_collection` refuses them with a `ValueError` |

### Behavior that changes

Images and positions:

- The raw readers take the co-polarized channel by default. `io.read_sentinel1`, `form_sentinel1` and
  `io.sentinel1_bursts` read VV of a product with VV and VH, where 0.5 read VH; `io.read_nisar`, `io.read_palsar` and
  `form_scansar` do so too where the transmitter is V. Products with H transmitted read as before. `polarization='VH'`
  gives 0.5's image.
- `form_image(..., algorithm='pfa')`'s image has backprojection's scale, 84,000 to 905,000 times 0.5's on three
  spaceborne spotlights; 0.5's followed the collection, the grid and `pfa_guard`. To keep an old threshold, multiply
  it by one gain: the ratio of the new image to the old on that grid. The picture itself is slightly closer to
  backprojection's, and `pfa_subimages=` corrects the wavefront curvature.
- `stack.interferogram`'s `displacement_per_radian` is negative: the phase times it is motion toward the radar. With
  `dem=` the topographic phase is right at a squint and on steep ground too.
- `products.geolocate(height=)` follows each pixel until its point is on the surface, and `geocode_image`'s map holds
  the whole image. A pixel that shows no point of the surface (no height in the DEM, a height out of reach, the face
  of a step) is NaN, with a `FastSARWarning` that counts them. `tops.zero_doppler_grid` and
  `form_sentinel1(grid='slc', height=dem)` do the same, and such pixels are 0 in the image and in
  `stack.interferogram(dem=)`.
- `form_scansar` with a DEM leaves pixels without a height NaN, with a warning that counts them; 0.5 formed them at 0
  m. Over the sea, where many DEMs have no tile, give a function that returns the sea's height there:
  `lambda lat, lon: np.nan_to_num(dem(lat, lon), nan=geoid)`.
- `products.geolocate`, `locate` and `geocode_image` take the center of the pulses formed after
  `form_cphd(aperture=)`, where 0.5 took that of all the pulses read: up to about a meter along the track for ground
  200 m off the image plane.
- `io.read_cphd` takes only the samples that hold the band where the file's stated band fills 95% or less of its
  sample grid: ICEYE's files, whose images, resolutions and calibration change. `samples=(0, K)` with the file's
  sample count K reads them all, as 0.5 did.
- `quality.point_target` finds the band of an unweighted image in clutter, so its widths and peaks change there. A
  width that does not end inside the patch is NaN.
- `io.read_nisar` places each pulse's reference point at the beam's center (`doppler='auto'`); `doppler=None` keeps
  0.5's zero Doppler.
- Sentinel-1 stripmap images lie about 1.1 m farther in slant range than 0.5's, where ESA's current SLCs do.
  `range_calibration=False` gives 0.5's.
- ALOS PALSAR images move by up to half a meter in slant range, by a different amount in each ScanSAR beam. A new
  `DataWarning` says when a product has interference at the carrier; `carrier_notch=True` cuts it out.
- The raw readers' troposphere delay is taken at each pixel by `backproject(troposphere=meta['troposphere'])`,
  `form_cphd` and `form_sentinel1`.
- `process_stack` forms a coherent pair from its common support also with a channel given by its name, and counts the
  pulses of a file as `read_cphd` does, so pairs with such a channel, or with a file that leaves pulses out, are more
  coherent.

Files and metadata:

- `products.write_sicd(path, img, template)` leaves out what the template says of its own pixels: the weighting, the
  valid area and the `Radiometric` block, this one with a `FastSARWarning`. `radiometric='template'` keeps the block,
  as 0.5 did, and `radiometric=` also takes a calibration of the image.
- A spotlight product's `bandwidth`, and its SICD's `ImpRespBW`, `ImpRespWid`, `DeltaK1` and `DeltaK2`, are of the band
  at the center of the aperture; 0.5 gave the extent of the whole spectrum. `impulse_width` is the image's own -3 dB
  width.
- SICDs and SIDDs of NISAR, PALSAR and ERS raw data state their start, and the SICD's times count from it.
  `meta['start']` of the raw readers is ISO 8601 UTC, as `read_cphd`'s, no longer `'<day> + <s> s'` or `'GPS <s> s'`.
- The burst IDs of Sentinel-1 data from before 2017 (`meta['burst']['burst_id']`, `form_sentinel1`'s `burst_ids`)
  differ from 0.5's in more than a third of the bursts: 0.5 counted 1 or 2 leap seconds too many. `io.gps_seconds`
  raises `ValueError` before 2012-07-01.

Errors and warnings:

- `io.read_collection` raises a `TypeError` for a keyword that no reader takes, where 0.5 dropped it. One that only
  another format's reader takes is still dropped with a note.
- The focusers of `stripmap` and `burst`, and `patches.echoes_to_fx`, `form_stripmap` and `backproject`, raise a
  `TypeError` for real-valued echoes, as `form_image` does.
- `process_cphd` with an `area` other than `'tasked'` raises a `ValueError` where the file's antenna block points off
  the scene and the data do not confirm it, as in most Capella files of processors before 2.59; 0.5 gave areas that
  were wrong or empty.
- An image larger than the machine's memory raises a `MemoryError` before any work; 0.5 began it, and the process was
  killed. `ImageFormer(backend='tpu')` raises its `MemoryError` when it is built, not at the first call.
- New `FastSARWarning`s: `rwin=` given with `compressed=True`, polar format on an uneven pulse train, a grid deeper
  than the range the samples resolve, c / (2 df), a grid that misses the scene, frequencies under 1 MHz, look counts
  that `geocode_image` cannot tell from the shapes, and a pair of raw files in `process_stack`. A `MemoryWarning` says
  that an image needs more memory than is free. Where warnings are turned into errors these calls now stop.
- Sentinel-1 EW bursts no longer warn with `ExperimentalWarning`: EW is supported in 1.0.

Speed and devices:

- `stripmap.omegak`, `rda`, `focus_stripmap` and `burst.focus_burst` take `backend='auto'` (a GPU or a TPU where there
  is one) and run wholly on the device.
- `quicklook(backend='auto')` and polar format's `'auto'` choose the device by a cost model.
- Calls of one former from several threads take turns, and a former runs on the GPU it was made on.
- Factorized backprojection's default is `pmax='auto'`, the default plan of the device class
  ([precision.md](precision.md#the-default-plan)), which in 1.0 is 0.5's plan, 0.4, on every device. `pmax` also pins
  the plan of `form_cphd`, `process_cphd`, `process_stack` and `patches.form_mosaic`; `pmax=0.4` keeps 0.5's plan in
  every 1.x release.

### Results to make again

If they were made with 0.5 or earlier:

- Images of Sentinel-1 products with VV and VH that were made without `polarization=`: they are VH.
- Points and maps that `products.geolocate` or `geocode_image` made at a height a few hundred meters from the image
  plane, or on steep terrain; pixels that `products.locate` gave without a height, and images on a `stack.ground_grid`
  whose center had none.
- Interferograms made with `dem=` of pairs seen at a squint, or on steep ground.
- Displacements computed with `displacement_per_radian` since 0.3.0: multiply them by -1.
- Images of `form_image(..., algorithm='pfa')`, and thresholds set on them: multiply them by one gain (above).
- Resolutions and sidelobes that `quality.point_target` measured on unweighted images.
- Images of ICEYE's CPHDs, and what was calibrated or measured on them.
- SICDs written with `products.write_sicd` on a vendor's template, and SICDs and SIDDs of NISAR, PALSAR and ERS raw
  data. Their pixels hold; write the files again.
- The resolution and bandwidth in the ground-plane SICDs of squinted spotlights: up to 31% too fine along range. The
  pixels and the calibration hold; write the files again.
- Images that several threads formed at the same time with one `ImageFormer` or `ExactFormer`, and those that
  `ExactFormer` or polar format formed on a GPU another thread was using.
- Images of `form_scansar` on a DEM with gaps, and positions taken from `form_sentinel1(grid='slc', height=dem)` on
  steep ground.
- Images formed with a name for `window=`: they have the Taylor window.
- ALOS PALSAR FBD and FBS images, where their last 500 m of slant range matter: over dark ground a false bright strip lies
  there. The rest of the image holds.
- Coherent pairs that `process_stack` formed with a channel given by its name or from a file with missing pulses, and
  burst IDs of Sentinel-1 data from before 2017.

## From 0.4 to 0.5

0.5.0 settles the API that 1.0.0 freezes ([versioning.md](versioning.md)). Code written for 0.4 keeps working in
0.5: every call that changed still runs, with a `fastsar.FastSARDeprecationWarning` at your line that names the
replacement. Those old forms stop working in 1.0.0. To find them all, run your scripts once with the warning turned
into an error:

```bash
python -W error::DeprecationWarning your_script.py
```

or, in a test suite, `warnings.simplefilter('error', fastsar.FastSARDeprecationWarning)`.

### Calls

| 0.4 | 0.5 |
|---|---|
| options passed by position: `io.read_cphd(path, None, 'VV', True)` | by keyword: `io.read_cphd(path, channel='VV', meta=True)`. The readers (`io.read_*`), the simulators (`sim.write_*`) and other functions with many options take their leading data positionally and every option by keyword |
| `tops.write_ground(out, 'scene')`, `tops.write_slc(slc, 'burst0')` | the path first, as every other writer: `tops.write_ground('scene', out)`, `tops.write_slc('burst0', slc)` |
| `troposphere=None` | an explicit value with one meaning everywhere: `'auto'` (the default), `'file'` (the delay the file states), `'model'` (a standard atmosphere) or `False` (none). `None` still means what it meant in each function: `'auto'` in `form_cphd`, `process_cphd`, `process_stack`, `io.read_cphd`, `quicklook`'s `reader_options` and `form_sentinel1`; `False` (no correction) in the raw-data readers `io.read_nisar`, `read_palsar`, `read_ers`, `read_radarsat1` and `read_sentinel1` |
| `io.read_cphd(path, troposphere=True)` | `troposphere='file'` |
| `form_scansar(...)['seconds']` | `['timing']['total']`, as every other product |
| extra keywords to `products.project`, ignored | left out (they warn) |
| `ImageFormer(..., padded=...)` | nothing: it serves `patches.form_mosaic` alone, whose plans it needs |
| `FFBP_CPU_FLAGS=...` | `FASTSAR_CPU_FLAGS=...` |
| `FASTSAR_PFA_PROGRAM=jax` (0.3.0's polar format program) | nothing: the program goes in 1.0.0 |

### Warnings

FastSAR's warnings now have classes. Filter them by class instead of by their text, which may change in any
release: `warnings.simplefilter('ignore', fastsar.DataWarning)` in place of
`warnings.filterwarnings('ignore', message=...)`.

| Class | Raised for |
|---|---|
| `fastsar.FastSARWarning` | the base of the classes below except the last |
| `fastsar.MemoryWarning` | a slower path taken for lack of memory (as before) |
| `fastsar.TerrainWarning` | a DEM that disagrees with the collection (now exported at the top level) |
| `fastsar.DataWarning` | an anomaly of a vendor's file that the reader works around (a band off its sample grid, a Capella moving beam of processor 3.10 to 3.19, an ERS-2 Doppler centroid that may be ambiguous) |
| `fastsar.ExperimentalWarning` | the first use in a process of an experimental feature |
| `fastsar.FastSARDeprecationWarning` | a call that stops working in 1.0.0 |

### Behavior

- Experimental features warn once per process with `ExperimentalWarning`: the ERS and RADARSAT-1 raw readers,
  time-of-arrival CPHD files, CPHD 0.3, Sentinel-1 EW and the Metal backend. They work as in 0.4; the warning says
  they sit outside the stability promise.
- `backend='auto'` no longer picks the Metal backend of `ExactFormer` on a Mac. Ask for it with `backend='metal'`.
- `form_sentinel1`, `tops.BurstFormer` and `tops.slc_burst` refuse the `jax` and `tpu` backends with a `ValueError`
  before reading anything: Sentinel-1 bursts have no JAX former in this release (one is planned for 1.1). The SLC
  grid ran on JAX in 0.4, untested; `backend='auto'` on a TPU host now forms on its CPU.
- `form_scansar` refuses `backend='tpu'`, and `backend='jax'` where JAX's device is a TPU, with a `ValueError` before
  reading anything; in 0.4 they ran JAX's program, which takes about ten times as long as the CPU on a TPU v6e. A
  ScanSAR kernel for the TPU is planned for 1.1. `backend='auto'` on a TPU host forms on its CPU.
- Parameters meant for FastSAR's own calls left the public signatures, without a deprecation since they were
  never public: `form_cphd`'s `_plan` and the `_cuda` and `_jax` keywords of `planes.deramp`, `to_slant`,
  `to_ground`, `regrid`, `weighting.sva` and `moving.baseband`.
- Names outside a module's `__all__` are internal. Modules that had no `__all__` (io, sim, sentinel1, tops,
  products and five others) now have one; the rest of their names may change in any release.

### Platforms

Python 3.14 is supported and tested. Python 3.10 still is, for the last time: 1.0.0 needs 3.11 or later. CI now
also runs the CPU suite on macOS with Apple silicon. [platforms.md](platforms.md) lists what is supported,
experimental and out.
