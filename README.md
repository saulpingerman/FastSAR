# FastSAR

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/saulpingerman/FastSAR/blob/main/LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://github.com/saulpingerman/FastSAR/blob/main/pyproject.toml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25644123.svg)](https://doi.org/10.5281/zenodo.25644123)

FastSAR forms synthetic aperture radar (SAR) images on x86 and ARM CPUs, Nvidia GPUs and Google Cloud TPUs from
Python. It reads CPHD files (versions 1.0 and 1.1 in the frequency and time-of-arrival domains, 0.3 in the
frequency domain) and NISAR, Sentinel-1, ALOS PALSAR and ERS raw data, forms spotlight,
stripmap and sliding spotlight images by factorized backprojection and Sentinel-1 IW and EW and ALOS PALSAR
ScanSAR scenes burst by burst by exact backprojection, and provides autofocus, terrain-informed
focusing, radiometric calibration, products of several collections of one scene, interferometry, geolocation,
map GeoTIFFs and SICD and SIDD output.

> **Coming from 1.0.0?** Form images of ALOS PALSAR quad-pol products again: they were out of focus in range. A few other
> results of 1.0.0 are to be made again:
> [the list](https://github.com/saulpingerman/FastSAR/blob/main/docs/migrating.md#from-100-to-101).
>
> **Coming from 0.5.0 or earlier?** 1.0.0 fixes errors that gave wrong results in silence. Among results you may have:
>
> - Sentinel-1 images of products with VV and VH, made without `polarization=`, are VH.
> - `products.geolocate(height=)` could be hundreds of meters off on steep ground or far from the image plane, and
>   `products.locate` without a height was off by the scene's height times the tangent of the grazing angle.
> - Displacements computed with `stack.interferogram`'s `displacement_per_radian` (0.3.0 to 0.5.0) have the wrong sign:
>   multiply them by -1. Interferograms made with `dem=` of pairs seen at a squint kept topographic phase: form them
>   again.
> - Pixels of `form_image(algorithm='pfa')` were on a scale of their own, 84,000 to 905,000 times too small on real
>   spotlights. One gain corrects an image or a threshold; it changes with the grid.
> - Range widths from `quality.point_target` on unweighted images could be up to five times too narrow in clutter.
> - Images of ICEYE's files, and SICDs written on a vendor's template or from NISAR, PALSAR or ERS raw data: make them
>   again. The default SICD of a squinted spotlight stated a range resolution up to 31% too fine; its pixels hold.
>
> [Results to make again](https://github.com/saulpingerman/FastSAR/blob/main/docs/migrating.md#results-to-make-again) is
> the whole list, on the page that also has every call to change.

![FastSAR image of the Panama Canal's Pacific entrance from an Umbra spotlight collection](https://raw.githubusercontent.com/saulpingerman/FastSAR/main/docs/images/hero_panama.jpg)

*Panama Canal, Pacific entrance (Umbra open data, 2023-07-18): 12,207 by 8,808 pixels in 2.9 s on an Nvidia L4 (warm
former, transfers included; float32, -59.9 dB against the float64 reference of
[precision.md](https://github.com/saulpingerman/FastSAR/blob/main/docs/precision.md)), downsampled. A c4d-highmem-16 CPU
instance (16 vCPUs, 8 cores) takes 11.0 s. The fastest open-source exact backprojection that forms this collection, the
`sar_bp` example of NVIDIA's MatX, takes 12.5 s on the L4 as shipped and 11.6 s with float64 pixel coordinates, against
10.8 s for FastSAR's exact backprojection at the same accuracy; on the CPU, ISCE3 would take an estimated 4.8 h.*

![Cost per 1000 images against error for FastSAR and six open-source implementations](https://raw.githubusercontent.com/saulpingerman/FastSAR/main/docs/images/teaser.png)

*Cost per 1000 Panama images (October 2026 prices) against error over the lock, port and ship regions (FastSAR relative to
a float64 backprojection at 64 times oversampling, the open-source codes to the float64 reference; [performance](https://github.com/saulpingerman/FastSAR/blob/main/docs/performance.md), [comparison](https://github.com/saulpingerman/FastSAR/blob/main/docs/comparison.md)).*

![Seconds per Panama image against cost per 1000 images, with the Pareto front of each accuracy regime](https://raw.githubusercontent.com/saulpingerman/FastSAR/main/docs/images/speed_cost.png)

*Seconds per Panama image (warm, host memory to host memory) against cost per 1000 images (back to back, October
2026 on-demand us-central1 prices) for the configurations of the figure above, with the polar format on the A100 and
H100 as well. The regimes are those of the figure above, set
by each image's coherence with the reference: regime 1 (no visible change) holds every backprojection at float32
class, float16 or exact; regime 2 (coherence loss beside bright returns) adds single-pass bfloat16 on the TPUs and
the polar format; regime 3 (striped coherence loss) has held no configuration since 0.3.1. The dashed and solid
lines are the Pareto fronts of regimes 1 and 2, the dash-dot line that of exact backprojection alone (cubic, 8 times,
-67.4 dB), and faded points are off every front. Polar format in subimages, new in 1.0.0, is not drawn
([performance](https://github.com/saulpingerman/FastSAR/blob/main/docs/performance.md#time-and-cost-per-image)).*

## Install

Linux on x86-64 or 64-bit ARM and macOS on Apple silicon, Python 3.11 to 3.14
([platforms](https://github.com/saulpingerman/FastSAR/blob/main/docs/platforms.md): what is supported,
experimental and out). The wheels for these platforms
carry the CPU kernels prebuilt, so the CPU backend needs no compiler: on x86-64 at three instruction-set levels
(x86-64-v2, x86-64-v3 with AVX2, x86-64-v4 with AVX-512), of which the best one the processor runs is loaded. Where
a C++ compiler is present the kernels are compiled on first use for the exact processor instead: `g++` with OpenMP
on Linux (GCC 12 or later on ARM; Debian and Ubuntu: `apt install g++`), Apple's clang on macOS (the command line
tools, `xcode-select --install`, which also serve the experimental Metal backend of `ExactFormer` on Apple GPUs). Other
platforms (Linux with musl such as Alpine, other processors) have no wheel: pip installs the source distribution
there, which has no prebuilt kernels, so the CPU backend needs the compiler. The GPU backend needs an
Nvidia driver for CUDA 12 or later and the `tpu` extra a Cloud TPU VM.

```bash
pip install fastsar                  # CPU, Nvidia GPU, and the CPHD, SICD and SIDD files (no other package)
pip install "fastsar[tpu]"           # tpu: jax[tpu] for Cloud TPUs
pip install "fastsar[geo]"           # geo: rasterio for GeoTIFFs and DEMs
pip install "fastsar[raw]"           # raw: h5py for the NISAR raw reader
```

On Linux x86-64 the installation includes CuPy and the CUDA runtime libraries (about 2 GB), so a machine with an
Nvidia driver uses its GPU with no system CUDA toolkit; on other platforms `pip install "fastsar[cuda]"` adds
CuPy where its wheels exist. An environment that already holds another CuPy build should install FastSAR with
`--no-deps` and its dependencies by hand, since two CuPy wheels cannot share an environment.

What a machine needs beyond pip's packages depends on its hardware. After installing, `python -m fastsar.doctor`
reports which backends are ready (the CPU kernels in use, prebuilt or built by the C++ compiler; CuPy for the GPU's
CUDA version; the TPU build of JAX; the readers' packages) and prints the command that installs each missing piece;
`python -m fastsar.doctor --install` runs the pip commands among them.

From a clone: `pip install -e ".[cuda,io]"` or `uv sync`. The CUDA tensor-core kernels (float16, and float32 on compute capability 8.0 and later) need `nvcc` from the CUDA toolkit; without it float32 runs on the CUDA cores, more slowly. On the CPU set
`OMP_NUM_THREADS=<physical cores> OMP_PLACES=cores OMP_PROC_BIND=close` (the prebuilt kernels read `OMP_NUM_THREADS` only). Importing `fastsar` sets
`XLA_PYTHON_CLIENT_PREALLOCATE=false` unless it is already set, so that JAX does not reserve most of a GPU's memory
before the CUDA kernels run ([performance.md](https://github.com/saulpingerman/FastSAR/blob/main/docs/performance.md#environment-variables)).

## Quickstart

The chain below reads a CPHD file and writes a GeoTIFF and a SICD, so it needs `pip install "fastsar[io,geo]"`.

```python
import fastsar
from fastsar import products

out = fastsar.form_cphd('scene_CPHD.cphd')        # mode, grid and window from the file
img = out['image']                                # complex64 [nx, ny] on a ground plane at the scene height
lat, lon, h = products.geolocate(out, 100, 200)   # pixel (100, 200) on the ground
products.write_geotiff('amp.tif', **products.geocode_image(out))   # amplitude on a north-up UTM grid
products.write_sicd('scene.nitf', out)            # complex image with its geometry
```

`process_cphd` goes from the file to a finished product in one call, with the processed area, the image plane,
autofocus, sidelobe weighting and the display remap as options
([product-options.md](https://github.com/saulpingerman/FastSAR/blob/main/docs/product-options.md)):

```python
fastsar.process_cphd('scene_CPHD.cphd', 'scene_SICD.nitf')                   # ground-plane SICD: the image as
                                                                             # formed, unweighted, autofocused
fastsar.process_cphd('scene_CPHD.cphd', 'slant.nitf', plane='slant')         # slant-plane SICD, as most
                                                                             # producers deliver
fastsar.process_cphd('scene_CPHD.cphd', 'scene_SIDD.nitf', product='sidd')   # ground-plane SIDD: apodized, NRL
                                                                             # remap, shadows down
fastsar.process_cphd('scene_CPHD.cphd', 'wide.nitf', product='sidd', area='black')   # out to where -10 dB
                                                                                     # terrain meets the noise
```

The default SICD is on the ground plane (`Grid.Type` PLANE, `Grid.ImagePlane` GROUND, rows along ground range away
from the radar, the view from above), because that is the plane FastSAR forms on: exact for any track, and one
resampling fewer. Most producers deliver slant-plane SICDs, and a tool that assumes one without reading
`Grid.ImagePlane` needs `plane='slant'`
([what to check](https://github.com/saulpingerman/FastSAR/blob/main/docs/product-options.md#the-ground-plane-sicd-the-default)).
Every stage after formation runs where the image lives, on the CPU, an Nvidia GPU or a TPU.

The same call takes stripmap and sliding-spotlight collections, with the weightings, autofocus along the track
and the quality areas in ground range. Three more things it does, each where the data allow it:

```python
fastsar.process_cphd('scene_CPHD.cphd', 'focused.nitf', dem='dem.tif', geoid=22.4)   # terrain off the image
                                                                                     # plane, focused from a DEM
fastsar.process_stack(['a_CPHD.cphd', 'b_CPHD.cphd', 'c_CPHD.cphd'], 'mean_SIDD.nitf')   # several collections
                                                                                         # of one scene, averaged
fastsar.process_stack(['a_CPHD.cphd', 'b_CPHD.cphd'], 'coherence.tif', product='coherence')   # or a coherent pair
```

- Terrain-informed focusing (`dem=`, spotlight collections) removes the defocus of terrain above or below the
  image plane, computed from the collection geometry and the DEM
  ([product-options.md](https://github.com/saulpingerman/FastSAR/blob/main/docs/product-options.md#terrain-informed-focusing)).
- Calibration: where a CPHD file states its reference level (`PTRef`; Umbra's do, Capella's do not), a spotlight
  SICD carries the `Radiometric` block, with the antenna pattern pointed as the data confirm it
  ([product-options.md](https://github.com/saulpingerman/FastSAR/blob/main/docs/product-options.md#radiometric-calibration)).
- Several collections of one scene: `process_stack` forms them on one ground grid, registers them, and writes
  their incoherent average, or the coherence, interferogram, coherent sum or change of a pair
  ([stack.md](https://github.com/saulpingerman/FastSAR/blob/main/docs/stack.md)).

For a look at a spotlight collection without the full chain, `quicklook` reads only the pulses and samples its
resolution needs and forms a picture of the tasked scene by polar format: a 2048-pixel picture of a 9.1 GB Capella
file in 0.15 s on 16 CPU threads, from 112 MB of its samples, and the whole scene at full resolution (175
megapixels) in 7 s, or 1.7 s on a GPU
([processing-chain.md](https://github.com/saulpingerman/FastSAR/blob/main/docs/processing-chain.md#quick-look)).

```python
fastsar.quicklook('scene_CPHD.cphd', 'look.png')        # 2048 pixels on the longer side; size=, resolution=
```

[Getting started](https://github.com/saulpingerman/FastSAR/blob/main/docs/getting-started.md) goes from the
installation to products from real data. [`examples/`](https://github.com/saulpingerman/FastSAR/tree/main/examples)
holds scripts for whole workflows: this chain (`chain.py`), the SICD and SIDD options (`sicd_sidd.py`), vendor grids
(`form_umbra.py`, `form_capella_stripmap.py`), quick looks, a coherent pair and a stack (`stack_pair.py`),
Sentinel-1 IW (`sentinel1_iw.py`), ALOS PALSAR ScanSAR (`palsar_scansar.py`) and NISAR L0B (`nisar_l0b.py`). Each
runs without data with `--simulate`, and CI runs every one of them, and every Python block of this README and the
docs, on small simulated files.

## Supported data, modes and devices

| Data | Modes | Status |
|---|---|---|
| Capella CPHD | stripmap, spotlight, sliding spotlight | checked against vendor SICDs; files of Capella's processor 2.45 to 2.58 read on the grid their samples hold (since 0.4.1: earlier releases compressed them by a sixth in range, [details](https://github.com/saulpingerman/FastSAR/blob/main/docs/real-data.md#capellas-older-cphd-files)); stripmaps and sliding spotlights of processor 3.10 to 3.19 hold inconsistent phase histories and are read with a warning (since 0.5.0 from 3.16 on as well); a 2022 dynamic stripmap's file holds 1.3 km of the 2.4 km of slant range its vendor imaged: checked over that part (0.8 m, coherence 0.8), empty beyond it |
| Umbra CPHD | spotlight | three open-data collections on the vendor's grid |
| ICEYE CPHD | dwell spotlight, spot | a 28 GB dwell checked against the vendor's SICD on 52 chips over its 5 km scene: within 0.3 m at the center, coherence 0.63 after autofocus, which these files need (`process_cphd` autofocuses by default; since 0.5.0 the modeled troposphere delay, which their files do not state, is removed by default); ground range within 3.3 parts in 10,000 of ICEYE's; the same check passed on three files held out from the development; since 1.0 only the samples that hold the band are read, 63 or 90% of a file's (earlier releases took all of them for the band, with higher sidelobes in weighted images and levels up to 4 dB low) |
| NISAR L0B (RRSD) | stripmap | `io.read_nisar`; formed about the center of the beam since 1.0; corner reflectors placed against the survey and JPL's RSLC |
| Sentinel-1 Level-0 | stripmap, wave | `io.read_sentinel1`; a 2019 stripmap within 0.1 m of ESA's SLC in slant range (since 1.0: up to 0.5.0 stripmap images lay about 1.1 m nearer to the radar on Sentinel-1A); wave is experimental: ESA distributes no wave Level-0 product, so no wave read has been compared with ESA's WV SLC |
| Sentinel-1 Level-0 | IW (TOPS) | [`form_sentinel1`](https://github.com/saulpingerman/FastSAR/blob/main/docs/sentinel1.md) (no longer experimental since 0.4.1): bursts by exact backprojection on one ground plane in beta nought or on ESA's SLC grid (CPU and GPU); 15 held-out Sentinel-1A, 1C and 1D datatakes checked against ESA's SLCs (on the ten formed after the internal-delay fix of 0.4.0, coherence 0.946 to 0.981 and subswath seams within 0.5 dB), nine of them also against surveyed corner reflectors in California and Oklahoma: every reflector within 0.7 m of its surveyed position along the track, where ESA's SLCs place them 0.2 to 5.5 m off, and each pass's mean slant-range offset -0.13 to +0.26 m once the ionosphere's modeled delay is removed ([accuracy](https://github.com/saulpingerman/FastSAR/blob/main/docs/sentinel1.md#accuracy)) |
| Sentinel-1 Level-0 | EW (TOPS) | `form_sentinel1` as for IW (no longer experimental since 1.0, on its agreement with ESA's SLCs); 9 held-out datatakes checked against ESA's SLCs (coherence 0.969 to 0.985 on the six formed after the internal-delay fix of 0.4.0); no corner reflector measured, since none at the Alaska array stood out enough from its surroundings in an EW image; Sentinel-1A EW seams up to about 0.6 dB at high latitude, as in ESA's products ([limits](https://github.com/saulpingerman/FastSAR/blob/main/docs/sentinel1.md#status-and-known-limits)) |
| ALOS PALSAR level 1.0 | stripmap (FBS, FBD, quad-pol since 1.0.1) | `io.read_palsar`: an FBD and an FBS scene checked against JAXA's level 1.1 SLCs (coherence 0.89 to 0.95, HH and HV, within 1.2 m in slant range), three quad-pol scenes against theirs (0.91 to 0.97 in all channels) and Rosamond's corner reflectors (within 0.2 m along the track in those two, and to about 2.5 m on the seven scenes checked across the mission; slant range as JAXA's, the FBS mode 5 m short before the ionosphere); lower coherence on scenes of weak backscatter ([details](https://github.com/saulpingerman/FastSAR/blob/main/docs/real-data.md#alos-palsar-level-10)) |
| ALOS PALSAR level 1.0 | ScanSAR (WB1, WB2) | `form_scansar` (CPU, GPU, JAX): bursts by exact backprojection on a map grid; three WB1 scenes (two held out) checked against JAXA's level 1.5 images, the terrain and Rosamond's corner reflectors: within 10 m of the reflectors, the across-track part being the L-band ionosphere FastSAR does not model; two WB2 scenes within 30 m of the terrain (JAXA's WB2 level 1.5 images lie 390 to 560 m off) ([accuracy](https://github.com/saulpingerman/FastSAR/blob/main/docs/real-data.md#alos-palsar-scansar)) |
| ERS-1/2 raw (CEOS) | stripmap | `io.read_ers`; experimental: seven held-out ASF frames of 2008 to 2011 (all over Alaska; ASF's ERS archive is mostly Alaska) read and lie 10 to 30 m from the terrain along the track; they found two changes in 0.4.1 (the chirp rate; a warning that ERS-2 data from February 2000 on needs its Doppler centroid with its ambiguity, `doppler=`), not yet confirmed on fresh frames; the Canadian station's layout, fixed in 0.4.0, not yet confirmed either and needs a precise orbit (`orbit=`) |
| TOA-domain CPHD (1.0, 1.1) | those of the FX form | experimental: each vector transformed to the frequency domain on reading (`fastsar.toa`); checked against FastSAR's own writer only; no public TOA file exists |
| CPHD 0.3 | those of the FX form, frequency domain | experimental: read on simulated files only; no real 0.3 file has been available |
| Simulated echoes | stripmap, ScanSAR, TOPS, any track | `fastsar.stripmap`, `burst`, `patches` |

| | CPU (`cpu`) | Nvidia GPU (`cuda`) | Cloud TPU (`tpu`) | Any JAX device (`jax`) |
|---|---|---|---|---|
| Factorized backprojection | C++ (OpenMP on Linux): AVX-512 or AVX2 on x86-64, NEON on ARM | CUDA via CuPy | Pallas | JAX program |
| Precision | float32 | float32, float16 | three-pass (default), single-pass | float32, float16 |
| Exact backprojection (`ExactFormer`) | C++ (OpenMP on Linux), float32 with float64 tile centers | CUDA, the same | falls back to `jax` | float32, float64 block centers |

Polar format (`algorithm='pfa'`, also with its wavefront curvature corrected in subimages, `pfa_subimages=`) and
`quicklook` run as C++ stages on the CPU, CUDA kernels on a GPU and compiled float32 programs on a TPU or any JAX
device. So do omega-k and the range-Doppler algorithm (`fastsar.stripmap`, `burst.focus_burst`), and
`stripmap.focus_orbit`, which focuses a stripmap collected along an orbit with an effective velocity per block of
slant range ([stripmap-burst.md](https://github.com/saulpingerman/FastSAR/blob/main/docs/stripmap-burst.md)).

## Documentation

[docs/README.md](https://github.com/saulpingerman/FastSAR/blob/main/docs/README.md) lists every page; start with the [processing chain](https://github.com/saulpingerman/FastSAR/blob/main/docs/processing-chain.md).
Since 1.0.0 FastSAR follows semantic versioning:
[versioning](https://github.com/saulpingerman/FastSAR/blob/main/docs/versioning.md) says what the public API is, what a
release may change, how deprecations work and what "experimental" means; [migrating](https://github.com/saulpingerman/FastSAR/blob/main/docs/migrating.md)
lists the changes of 0.5.0 and of 1.0.0 (which removes 0.5.0's deprecated calls) and the line to write instead of
each. The
[changelog](https://github.com/saulpingerman/FastSAR/blob/main/CHANGELOG.md) states what each release changes and
its known limits. Two to know before starting: the `tpu` backend holds the whole phase history in device memory, about
23 to 29 GB of float32 planes on a v6e and 7.5 to 12.5 GB on a v5e (by grid), and raises `MemoryError` beyond that,
where the `cuda`, `jax` and `cpu` backends stream it from host memory
([platforms](https://github.com/saulpingerman/FastSAR/blob/main/docs/platforms.md)); and most Capella
files of processors before 2.59 state an antenna pointing that misses the scene, so their quality areas are refused and
their predicted RNIIRS does not hold away from the scene center
([product options](https://github.com/saulpingerman/FastSAR/blob/main/docs/product-options.md#limitations)).
Measurement records are in [sar-accel-study](https://github.com/saulpingerman/sar-accel-study). To cite FastSAR, use
[CITATION.cff](https://github.com/saulpingerman/FastSAR/blob/main/CITATION.cff).

## Contributing and license

[CONTRIBUTING.md](https://github.com/saulpingerman/FastSAR/blob/main/CONTRIBUTING.md) explains how to run the tests
(GitHub Actions runs the CPU suite on Linux x86-64 and ARM and on macOS; the CUDA and TPU tests run on those machines
before a release). MIT license ([LICENSE](https://github.com/saulpingerman/FastSAR/blob/main/LICENSE)).
