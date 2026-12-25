# Migrating

## From 0.5 to 1.0

1.0.0 removes every call that 0.5.0 deprecated. To find those in your code, run it once under 0.5 with the
`fastsar.FastSARDeprecationWarning` turned into an error:

```bash
python -W error::DeprecationWarning your_script.py
```

| 0.5 (deprecated) | 1.0 |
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
| `sentinel1.beam_gain(..., polarisation=)`, `range_gain(..., polarisation=)` (not deprecated in 0.5) | `polarization=`, as everywhere else; the old spelling raises `TypeError` |
| `io.read_radarsat1(path)`, `sim.write_radarsat1(...)` (experimental) | nothing: RADARSAT-1 raw data are not read in 1.0 (the reader never ran on a real frame), and `io.read_collection` refuses them with a `ValueError` |

Python 3.11 or later: 1.0.0 drops Python 3.10.

Code that runs under 0.5 without that warning runs on 1.0 but for the changes of behavior below. Among them are calls that 0.5
took in silence and 1.0 refuses or reads otherwise:

- `window=` that is neither `True` nor `False`, `form_cphd(autofocus=)` likewise, and `process_cphd(autofocus=None)`;
- `products.locate` without a height;
- `patches.form_mosaic` and `form_stripmap` without a `backend` on a machine with a GPU or a TPU;
- `polarisation=` of `sentinel1.beam_gain` and `range_gain`;
- an `output` of `process_cphd` named as a GeoTIFF or a picture;
- an image larger than the machine's memory, which raises a `MemoryError`.

What to make again, if it was made with 0.5 or earlier:

- interferograms with `dem=` of pairs seen at a squint, and those with `dem=` on steep ground;
- SICDs written with `products.write_sicd` on a vendor's template, and SICDs of raw data (their metadata; the pixels hold);
- images that several threads formed at the same time with one `ImageFormer` or `ExactFormer`;
- resolutions and sidelobes measured with `quality.point_target` on unweighted images;
- images of ICEYE's CPHDs, and what was calibrated or measured on them.

Behavior that changes without a change of call (the
[changelog](https://github.com/saulpingerman/FastSAR/blob/main/CHANGELOG.md) gives the measurements):

- `form_image(..., algorithm='pfa')`'s image has backprojection's scale, 84,000 to 905,000 times 0.5's on three
  spaceborne spotlights; 0.5's followed the collection, the grid and `pfa_guard`. To keep an old threshold, multiply it
  by one gain: the ratio of the new image to the old on that grid. `pfa_guard` has no effect and warns. Its raster
  reaches past the band's edges, its displacement polynomial takes the degree its fit needs, and `pfa_subimages=`
  corrects the wavefront curvature.
- `stack.interferogram`'s `displacement_per_radian` is negative: the phase times it is motion toward the radar.
  Displacements computed with it since 0.3.0 have the wrong sign: multiply them by -1.
- `window=` takes `True` or 1 (a Taylor window) and `False` or 0 (none), and raises a `TypeError` for anything else. `None` counted
  as `False`, and every name, `'uniform'` and `'none'` too, as `True`: images formed that way have the Taylor window.
- `process_cphd(autofocus=None)` raises a `ValueError`: write `autofocus='auto'`, the default, for what `None` meant (`'quadratic'`),
  and `False` for none. `form_cphd(autofocus=)` takes `True` or `False` and raises a `TypeError` for a name: any name ran its
  phase gradient autofocus, `'none'` too, and `None` did not.
- `process_cphd` refuses an `output` that ends in `.tif`, `.tiff`, `.png`, `.jpg` or `.jpeg` with a `ValueError`: it writes a NITF
  file, and did so under those names.
- `patches.form_mosaic` and `form_stripmap` take `backend='auto'` by default, as `form_image`, a GPU or a TPU where there is one;
  `backend='cpu'` gives 0.5's default.
- An image larger than the machine's memory raises a `MemoryError` before any work; 0.5 began it, and the process was killed.
- New `FastSARWarning`s for a grid that misses the scene (an all-zero image), a `stack.ground_grid` center without a height and
  frequencies under 1 MHz, and a `MemoryWarning` for an image larger than the free memory. Where warnings are turned into errors
  these calls now stop.
- `products.locate(out, lat, lon)` without a height takes the point of the image plane at that latitude and longitude, so that
  it undoes `geolocate(out, i, j)`. 0.5 took a point at 0 m on the ellipsoid, which appears about the scene's height times
  the tangent of the grazing angle away (279 m on a squinted scene at 265 m); `height=0.0` still gives it.
  `stack.ground_grid((lat, lon), ...)` still takes 0 m where the center has no height, now with a `FastSARWarning`: give
  `(lat, lon, height)`.
- `products.geolocate(height=)` follows each pixel until its point is on the surface, where 0.5 returned the point it had reached after
  ten steps, up to hundreds of meters off. A pixel that shows no point of the surface (no height off a DEM, a height out
  of reach, the face of a step) is NaN, with a `FastSARWarning` that counts them. `tops.zero_doppler_grid` and
  `form_sentinel1(grid='slc', height=dem)` do the same, and such pixels are 0 in the image; 0.5 took the height at the start
  there. In `stack.interferogram(dem=)` they hold no phase.
- `io.read_cphd` takes the samples that hold the band where a file fills 95% or less of its sample grid with it: ICEYE's files, whose
  images, resolutions and calibration change. `samples=(0, K)` with the file's sample count K reads them all, as 0.5.
- `products.write_sicd(path, img, template)` writes the image's own valid area and place of the spectrum, and leaves out what the
  template says of its own pixels: the weighting, and the `Radiometric` block with a `FastSARWarning`; `radiometric='template'` keeps
  that block, as 0.5.
- `meta['start']` of the raw readers is ISO 8601 UTC, as `read_cphd`'s, no longer `'<day> + <s> s'` or `'GPS <s> s'`.
- `io.read_nisar` places each pulse's reference point at the beam's center (`doppler='auto'`); `doppler=None` keeps
  0.5's zero Doppler.
- A CPHD whose `Channel/Parameters` blocks are in another order than its channels gives each channel its own polarization.
- The raw readers' troposphere delay is taken at each pixel by `backproject(troposphere=meta['troposphere'])`,
  `form_cphd` and `form_sentinel1`.
- `stack.geometry` and `stack.common_support` number the pulses of a file that leaves vectors out of its pulse train as `read_cphd`
  makes them, so that a pair with such a file is formed from slightly different pulses than 0.5's, and is more coherent.
- `stripmap.omegak`, `rda`, `focus_stripmap` and `burst.focus_burst` take `backend='auto'` (a GPU or a TPU where
  there is one) and run wholly on the device.
- `process_stack`'s coherent pairs with a channel given by its name and a grid are formed from their common support, as with its
  index: 0.5 left the support out and did not say so. A planning error it hid is now raised.
- `quicklook(backend='auto')` and polar format's `'auto'` choose the device by a cost model.
- The raw readers' default polarization is the co-polarized one. `io.read_sentinel1`, `form_sentinel1` and
  `io.sentinel1_bursts` take VV of a VV and VH product (0.5 took VH, whose file comes first by name), and `io.read_nisar`,
  `io.read_palsar` and `form_scansar` likewise where the transmitter is V. Products with H transmitted read as before;
  `polarization='VH'` gives 0.5's.
- The burst IDs of Sentinel-1 data from before 2017 (`meta['burst']['burst_id']`, `form_sentinel1`'s `burst_ids`) differ from 0.5's in more than a
  third of the bursts: 0.5 counted their ascending node 1 or 2 s late. `io.gps_seconds` raises `ValueError` before 2012-07-01.
- `form_scansar` with a DEM: pixels where the DEM has no height are NaN, with a warning that counts them; 0.5 formed them at height 0,
  kilometres from their place in high terrain. Over the sea, where many DEMs have no tile, give a function that returns
  the sea's height there: `lambda lat, lon: np.nan_to_num(dem(lat, lon), nan=geoid)`.
- Sentinel-1 EW bursts no longer warn with `ExperimentalWarning`: EW is supported in 1.0.
- Sentinel-1 stripmap images lie about 1.1 m farther in slant range than 0.5's: `read_sentinel1` takes ESA's SWST
  bias out and adds the range calibration in stripmap as it does in IW and EW, which places them where ESA's current
  SLCs do. `range_calibration=False` gives 0.5's.
- `ImageFormer(backend='tpu')` raises its `MemoryError` for a history beyond the TPU's memory when it is built,
  where 0.5 raised it from the first call.
- Factorized backprojection's default is `pmax='auto'`, the default plan of the device class
  ([precision.md](precision.md#the-default-plan)), which in 1.0 is 0.5's plan, 0.4, on every device: its images are
  0.5's. `pmax` also pins the plan of `form_cphd`, `process_cphd`, `process_stack` and `patches.form_mosaic` since
  1.0; `pmax=0.4` gives 0.5's images in every 1.x release.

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
