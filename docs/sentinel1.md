# Sentinel-1 IW and EW from Level-0

FastSAR forms Sentinel-1 interferometric wide swath (IW) and extra wide swath (EW) data, the TOPS modes, from
ESA's Level-0 products: every complete burst of every subswath, by exact backprojection with each pixel weighted
by the steered beam that saw it. Stripmap and wave products are read as before (`io.read_sentinel1`, one swath
at a time).

IW and EW are experimental in 0.4.0. The reader, the kernels and the bursts' agreement with ESA's SLCs passed on
datatakes that played no part in the development; subswath seams at high latitude, geolocation against corner
reflectors outside the development, and products whose auxiliary files ESA has not published are still open
([status and known limits](#status-and-known-limits)).

## What is supported

- Missions: Sentinel-1A, 1C and 1D, checked on their datatakes; Sentinel-1B's packets follow Sentinel-1A's format
  but no datatake of it has been formed and it has no beta-nought constant (its images are then uncalibrated).
  Modes: IW (IW1 to IW3) and EW (EW1 to EW5), one polarization per call.
- Backends: `cpu` and `cuda` (`tops.BurstFormer`). The `jax` and `tpu` backends have no burst former. On the
  `cpu` backend the burst kernel is compiled on first use, so it needs a C++ compiler even where FastSAR was
  installed from a wheel ([below](#status-and-known-limits)).
- Outputs:
  - one ground plane under the whole datatake (`grid='ground'`), each pixel from the burst and subswath that sees
    it nearest the middle of its band, as ESA's deburst and merge do (`overlap='sum'` adds overlapping bursts
    coherently instead);
  - each burst on its SLC grid of zero-Doppler lines and slant-range samples (`grid='slc'`), the grid placed by
    ESA's definitions from the Level-0 product or taken from an ESA SLC annotation, with ESA's processing (band and
    Hamming windows), so that the bursts compare with ESA's and join ESA's stacks.
- Writers: `tops.write_ground` (SICD, a GeoTIFF of the amplitude on a north-up map, a JSON sidecar) and
  `tops.write_slc` (a SICD of the burst on its range and zero-Doppler grid, a complex GeoTIFF with ground control
  points as an option, and a JSON sidecar with the deramp in the form of ESA's deramp function).

## Calling it

```python
import fastsar

out = fastsar.form_sentinel1('S1A_IW_RAW__0SDV_....SAFE', orbit='S1A_OPER_AUX_POEORB_....EOF',
                             grid='ground', spacing=(10.0, 5.0), backend='cuda',
                             aux_cal=cal, aux_ins=ins, aux_pp1=pp1,
                             dem=fastsar.products.read_dem(tiles), image='scene.npy')
fastsar.tops.write_ground(out, 'scene', formats=('sicd', 'geotiff'))

slcs = fastsar.form_sentinel1(safe, orbit=poeorb, swaths=['IW2'], grid='slc')    # or annotation=<ESA SLC file>
fastsar.tops.write_slc(slcs[0], 'iw2_burst0')
```

- `path`: the `.SAFE` directory of a Level-0 product, its zip, or one measurement `.dat` file. `orbit`: ESA's
  precise or restituted orbit file (AUX_POEORB or AUX_RESORB, the `.EOF` file or its path); without it the
  packets' own position records are used, which agreed with the precise orbit to 1.4 m on a stripmap datatake.
  Give the precise orbit when it exists (ESA publishes it about three weeks after the acquisition).
- `swaths` and `bursts` limit the call to some subswaths and bursts; `spacing` is the ground pixel (along, across
  the track, m); `height` the plane's height (default 0).
- `image='<file>.npy'` forms into a memory-mapped file, so a whole datatake (1.3 gigapixels for an IW datatake at
  10 by 4 m) need not fit in memory; `tops.write_ground` writes from it in row blocks.
- `window='esa'` and `range_hamming='esa'` weight each subswath with ESA's Hamming windows in azimuth and range.
  The default is unweighted, as FastSAR's other products are.
- `quicklook=(la, lr)` adds a power image of `la` by `lr` looks and a map of the burst each pixel came from.

One burst at a time: `io.sentinel1_bursts(path)` lists the bursts of each subswath, and
`io.read_sentinel1(path, swath='IW2', burst=k, meta=True, orbit=...)` reads one as `read_cphd` reads a CPHD (a
TOPS product without `burst=` is refused). `io.read_collection(path, swath='IW2', burst=k, meta=True)` dispatches
to it. `tops.BurstFormer(col, meta, backend='cuda')` keeps a burst's range profiles on the device and forms any
part of a ground plane (`plane(origin, nx, ny, spx, spy, e1, e2)`); `fastsar.backproject(..., beam=)` takes a
burst's beam (`sentinel1.tops_beam(meta)`) for points of any shape.

## Calibration inputs

Nothing is fetched. Images are in beta nought when ESA's auxiliary files of the mission are given (the `.SAFE`
directory, its zip or the XML file). The right ones for a datatake are those valid at its date; ESA's SLC of the
same datatake names them in its `manifest.safe`. ESA publishes them, and the orbit files, on the Copernicus Data
Space Ecosystem and on the server of the SAR Mission Performance Cluster (sar-mpc.eu). The arguments:

- `aux_cal` (AUX_CAL) and `aux_ins` (AUX_INS): the elevation and element patterns, the receiver's gain and its
  variation over the sampling window, and one constant per mission and mode (`sentinel1.BETA_CALIBRATION`). These
  two give beta nought.
- `aux_pp1` (AUX_PP1): ESA's calibration of each beam and polarization, and the nadir ESA counts the elevation
  angle from. Without it the subswaths of a mission can sit up to 0.5 dB apart. A file without the nadir flag
  (Sentinel-1C's of early 2025, made before ESA's IPF 003.92) takes the mission's convention
  (`sentinel1.elevation_nadir`), not the geocentric angle ESA's products of that time were made with: at 65
  degrees of latitude that angle is 0.046 degrees short, and their EW subswaths step up by 0.3 to 0.5 dB.
- `dem`: a function `dem(lat, lon)` of heights above the ellipsoid (`products.read_dem`). The elevation pattern
  is then read at the surface under each pixel; without it, at the plane's height (0.08 dB at a subswath's edge per
  100 m of relief).

Without AUX_CAL and AUX_INS the image keeps each subswath's pattern and gain, and the notes say so; the scalloping
along the track is taken out either way. SLC bursts are in ESA's digital numbers (|DN|^2 is beta nought times
237^2 in IW, 543^2 in EW).

`nadir='geodetic'` or `'geocentric'` overrides the convention of the elevation angle for a call. Some Sentinel-1A
products of 2025 name an AUX_INS in their manifest that ESA has not published
(S1A_AUX_INS_V20231201T000000_G20250116T092837); only its regeneration, G20251015T084505, can be downloaded. The
fields FastSAR reads are the same in every published Sentinel-1A AUX_INS, so the regeneration can be passed as
`aux_ins=`; three such datatakes formed with it agreed with ESA's SLCs as well as the others did.

## The noise floor

`noise=True` (with `quicklook=`) adds `out['noise_quicklook']`, the receiver's noise in the image on the quick
look's looks (the noise-equivalent beta nought when calibrated), from each burst's noise-only packets and the gains
of its processing (`tops.noise_floor`). `out['quicklook'] - out['noise_quicklook']` is the scene's power. A burst
whose noise-only packets hold more than 1 dB above the median of its subswath's bursts (interference) takes that
median, and its notes say so. Unweighted, the noise floor differs across a subswath seam (by about 2 dB in IW and
up to 8 dB in EW), which is most of the seam steps left in dark scenes.

## Accuracy

On the development datatakes (Sentinel-1A, 1C and 1D, IW and EW):

- bursts on ESA's grid agree with ESA's SLCs at a median block coherence of 0.95 to 0.98 in IW and 0.975 to 0.987
  in EW, and at ESA's level along range and azimuth to 0.1 dB with all the calibration inputs;
- surveyed corner reflectors at Rosamond and Oklahoma: the mean range offset of each pass is within 0.11 m of the
  survey once the ionosphere's delay is allowed for, and every reflector lies within 0.6 m in azimuth;
- the median intensity step across a subswath seam of a beta-nought mosaic is within 0.3 dB on four IW datatakes
  and up to 0.5 dB on three EW datatakes, unweighted, and less under ESA's windows; with the noise floor
  subtracted, 19 of the 22 seams are within 0.2 dB, and ESA's own SLCs step by similar amounts where two
  subswaths image the same ground.

Before the release, three draws of eight datatakes each that played no part in the development were formed and
compared with ESA's SLCs (Sentinel-1A, 1C and 1D; IW and EW; corner-reflector sites in Alaska, Oklahoma and
California, and land in Greenland, Canada, Svalbard, Japan and California). On all 24:

- every burst of ESA's SLCs inside the Level-0 product was found, its timing within 0.031 ms;
- the CPU and CUDA kernels agree with a float64 backprojection to -60.5 to -65.4 dB;
- the first draw found an error in the internal delay estimate (up to 3.9 ns, which put one datatake's images
  1.1 m of range off ESA's SLCs) and the second an elevation angle counted from the wrong nadir for early
  Sentinel-1C files; both are fixed in 0.4.0 (see the changelog).

On the last draw, at the code of the release: bursts agree with ESA's SLCs at a median block coherence of 0.946 to
0.985 on the seven datatakes whose auxiliary files are published, FastSAR's estimate of the internal delay is ESA's
annotated delay to 0.07 ns on all eight, and six of seven datatakes keep every seam within 0.5 dB with the noise
floor subtracted (the seventh: [below](#status-and-known-limits)).

Wall times of `form_sentinel1` on a whole datatake, beta nought with the AUX files, a DEM and the noise floor
(`noise=True`), the first datatake of a process left out:

| | IW datatake (3 subswaths, 34 or 35 bursts) | EW datatake (5 subswaths, 40 to 111 bursts) |
|---|---|---|
| Nvidia L4 (g2-standard-16), `cuda` | 70 to 76 s | 20 to 58 s |
| c4d-highmem-16 (16 vCPUs), `cpu` | 210 to 219 s | 43 to 115 s |
| Workstation GPU (RTX PRO 6000), `cuda` | 21.5 to 26.4 s | 7.3 to 20.9 s |

An IW datatake of 34 bursts is 1.3 gigapixels at 10 by 4 m; on the workstation GPU half of its time is reading.

## Status and known limits

- **Experimental.** The checks above passed but for the points below; the API may still change.
- Subswath seams at high latitude. On the last draw a Sentinel-1A EW datatake at 79 degrees north steps by +0.57 dB
  between EW4 and EW5 (ESA's own SLC +0.71 dB there). ESA reads Sentinel-1A's elevation patterns at the angle
  counted from the Earth's center, and FastSAR follows it; at high latitude that angle departs from the antenna's
  own, and Sentinel-1A EW mosaics, FastSAR's and ESA's, step by up to about 0.6 dB. `nadir='geodetic'` brought one
  such datatake's seams within 0.2 dB, against ESA's convention for Sentinel-1A; which is right is open.
- Corner reflectors outside the development have not been measured: JPL's reflector server could not be reached
  during any of the three draws. Geolocation rests on the development passes (above).
- Products whose manifest names an auxiliary file ESA has not published: pass the published regeneration
  ([above](#calibration-inputs)); this was checked on three datatakes, outside the registered checks.
- No `jax` or `tpu` path: IW and EW form on `cpu` and `cuda` only (a TPU can run `fastsar.backproject(...,
  beam=)` on one burst's points, 321 to 353 s per IW burst on a v6e).
- The `cpu` backend needs a C++ compiler (g++ with OpenMP on Linux, Apple's clang on macOS): the burst former's
  single-precision block kernel is not among the kernels the wheels carry prebuilt. Without one the call stops and
  says what to install; `python -m fastsar.doctor` reports the `cpu` backend ready all the same. The `cuda` backend
  needs no compiler.
- Ionosphere and solid-earth tides are not corrected; the troposphere model is on for the ground image and off on
  ESA's SLC grid, as ESA's SLCs keep it.
