# Sentinel-1 IW and EW from Level-0

FastSAR forms Sentinel-1 interferometric wide swath (IW) and extra wide swath (EW) data, the TOPS modes, from
ESA's Level-0 products: every complete burst of every subswath, by exact backprojection with each pixel weighted
by the steered beam that saw it. Stripmap and wave products are read as before (`io.read_sentinel1`, one swath
at a time).

IW and EW are supported. IW left "experimental" in 0.4.1, and EW in 1.0 on its bursts' agreement with ESA's SLCs.
In both modes the reader, the kernels and the bursts' agreement with ESA's SLCs passed on datatakes that played no
part in the development, and on such IW datatakes FastSAR's images place surveyed corner reflectors within 0.7 m of
their positions along the track ([accuracy](#accuracy)). EW has no corner-reflector measurement yet, and
Sentinel-1A EW seams at high latitude are open ([status and known limits](#status-and-known-limits)).

## What is supported

- Missions: Sentinel-1A, 1C and 1D, checked on their datatakes; Sentinel-1B's packets follow Sentinel-1A's format
  but no datatake of it has been formed and it has no beta-nought constant (its images are then uncalibrated).
  Modes: IW (IW1 to IW3) and EW (EW1 to EW5), one polarization per call: `polarization='VH'` picks one, and the
  default is the co-polarized one, VV of a VV and VH product (SDV) and HH of an HH and HV one (SDH).
- Backends: `cpu` and `cuda` (`tops.BurstFormer`). The `jax` and `tpu` backends have no burst former.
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

<!-- snippet: sentinel1 -->
```python
import fastsar

out = fastsar.form_sentinel1('S1A_IW_RAW__0SDV_....SAFE', orbit='S1A_OPER_AUX_POEORB_....EOF',
                             grid='ground', spacing=(10.0, 5.0), backend='cuda',
                             aux_cal=cal, aux_ins=ins, aux_pp1=pp1,
                             dem=fastsar.products.read_dem(tiles), image='scene.npy')
fastsar.tops.write_ground(path='scene', out=out, formats=('sicd', 'geotiff'))

slcs = fastsar.form_sentinel1(safe, orbit=poeorb, swaths=['IW2'], grid='slc')    # or annotation=<ESA SLC file>
fastsar.tops.write_slc(path='iw2_burst0', result=slcs[0])
```

- `path`: the `.SAFE` directory of a Level-0 product, its zip, or one measurement `.dat` file. `orbit`: ESA's
  precise or restituted orbit file (AUX_POEORB or AUX_RESORB, the `.EOF` file or its path); without it the
  packets' own position records are used, which agreed with the precise orbit to 1.45 m rms (2.46 m at most) on a
  stripmap datatake.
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
- surveyed corner reflectors at Rosamond and Oklahoma, three IW passes, measured with the code of 0.4.0: the mean
  slant-range offset of each pass and subswath lies -0.11 to +0.10 m from the survey once the ionosphere's modeled
  delay is removed (FastSAR's range constant was set on these passes), and the reflectors lie -0.57 to +0.88 m from
  the survey along the track (the mean of each pass and subswath -0.46 to +0.63 m);
- the median intensity step across a subswath seam of a beta-nought mosaic is within 0.3 dB on four IW datatakes
  and up to 0.5 dB on three EW datatakes, unweighted, and less under ESA's windows; with the noise floor
  subtracted, 19 of the 22 seams are within 0.2 dB, and ESA's own SLCs step by similar amounts where two
  subswaths image the same ground.

Correction (2026-12-13): the 0.4.0 version of this page said that on these passes every reflector lay within 0.6 m
in azimuth and that the mean range offset of each pass was within 0.11 m once the ionosphere is allowed for.
Measured again with the code of 0.4.0, it is the mean of each pass and subswath that lies within 0.63 m along the
track (-0.46 to +0.63 m); single reflectors lie up to 0.88 m off. The range figure holds on these passes, but they
are the ones the range constant was set on; on the held-out passes below the means lie -0.13 to +0.26 m.

### Held-out datatakes

Before the release of 0.4.0, three draws of eight datatakes each that played no part in the development were formed
and compared with ESA's SLCs (Sentinel-1A, 1C and 1D; 15 IW and 9 EW; corner-reflector sites in Alaska, Oklahoma
and California, and land in Greenland, Canada, Svalbard, Japan and California). The Sentinel-1 code of 0.4.1 is
that of 0.4.0. On all 24:

- every burst of ESA's SLCs inside the Level-0 product was found, its timing within 0.031 ms;
- the CPU and CUDA kernels agree with a float64 backprojection to -60.5 to -65.4 dB;
- the first draw found an error in the internal delay estimate (up to 3.9 ns, which put one datatake's images
  1.1 m of range off ESA's SLCs) and the second an elevation angle counted from the wrong nadir for early
  Sentinel-1C files; both are fixed in 0.4.0 (see the changelog). On the 16 datatakes of the last two draws,
  formed after the first fix, FastSAR's estimate of the internal delay is ESA's annotated delay to 0.07 ns.

IW, on the ten datatakes of the last two draws:

- bursts agree with ESA's SLCs at a median block coherence of 0.955 to 0.981 on seven, and of 0.946 to 0.980 on
  the three whose manifests name an AUX_INS that ESA has not published, formed with its regeneration
  ([calibration inputs](#calibration-inputs));
- every subswath seam of the beta-nought mosaic steps by 0.32 dB or less (the median step, noise floor
  subtracted), and by up to 0.48 dB on the three with the regenerated AUX_INS, the largest where ESA's own SLC
  steps by 0.48 dB too; burst seams step by 0.07 to 0.15 dB.

IW against surveyed corner reflectors, on all three draws, measured with the code of 0.4.0:

- nine datatakes at Rosamond (California) and Oklahoma, Sentinel-1A, 1C and 1D, ascending and descending (113
  reflector images in 15 subswaths): every reflector lies within 0.7 m of its surveyed position along the track
  (-0.66 to +0.59 m), where ESA's SLCs of the same datatakes place them 0.2 to 5.5 m off. The mean slant-range
  offset of each pass and subswath is +0.10 to +0.61 m, and -0.13 to +0.26 m once the ionosphere's modeled delay
  (0.11 to 0.36 m on these passes; FastSAR does not correct it) is removed. FastSAR's 3 dB widths are 0.8 to 2.4%
  narrower than ESA's along the track and within 1.6% of them across it, and its peak sidelobe ratios lie within
  1.4 dB of ESA's.
- The check set before the draws (mean offsets within 1.0 m along the track and 0.75 m in slant range, widths
  within 5% and peak sidelobe ratios within 1.5 dB of ESA's) passed on eight of the nine. On the ninth, a
  Sentinel-1D pass over Rosamond of May 2026, the mean width along the track in IW1 came out 0.88 of ESA's because
  of one reflector beyond the last valid sample of ESA's burst, where ESA's own image is degraded: ESA's width there
  is 39 m against 22 m at the other six reflectors, while FastSAR's is 21.3 to 21.7 m at all seven.
- On three Sentinel-1C descending datatakes ESA's SLC does not reach the Rosamond array, so they have no reflector
  measurement.

EW, on the six datatakes of the last two draws:

- bursts agree with ESA's SLCs at a median block coherence of 0.969 to 0.985;
- on the last draw, formed with the code of 0.4.0, two of the three datatakes keep every seam within 0.5 dB with the
  noise floor subtracted (the third: [below](#status-and-known-limits));
- no corner reflector has been measured: at the Alaska array, the only reflector site of the EW draws, no
  reflector stood out from its surroundings by the 25 dB the check asks for in any EW image (12 to 17 dB).

### Wall times

Wall times of `form_sentinel1` on a whole datatake, beta nought with the AUX files, a DEM and the noise floor
(`noise=True`), the first datatake of a process left out:

| | IW datatake (3 subswaths, 34 or 35 bursts) | EW datatake (5 subswaths, 40 to 111 bursts) |
|---|---|---|
| Nvidia L4 (g2-standard-16), `cuda` | 70 to 76 s | 20 to 58 s |
| c4d-highmem-16 (16 vCPUs), `cpu` | 210 to 219 s | 43 to 115 s |
| Workstation GPU (RTX PRO 6000), `cuda` | 21.5 to 26.4 s | 7.3 to 20.9 s |

An IW datatake of 34 bursts is 1.3 gigapixels at 10 by 4 m; on the workstation GPU half of its time is reading.

## Status and known limits

- **IW and EW are supported.** EW left "experimental" in 1.0 on its bursts' agreement with ESA's SLCs; it passed
  the checks above but for the next two points, which still hold.
- Subswath seams at high latitude. On the last draw a Sentinel-1A EW datatake at 79 degrees north steps by +0.57 dB
  between EW4 and EW5 (ESA's own SLC +0.71 dB there). ESA reads Sentinel-1A's elevation patterns at the angle
  counted from the Earth's center, and FastSAR follows it; at high latitude that angle departs from the antenna's
  own, and Sentinel-1A EW mosaics, FastSAR's and ESA's, step by up to about 0.6 dB. `nadir='geodetic'` brought one
  such datatake's seams within 0.2 dB, against ESA's convention for Sentinel-1A; which is right is open.
- No EW corner reflector has been measured ([above](#held-out-datatakes)). EW geolocation rests on the reader and
  former it shares with IW and on its agreement with ESA's SLCs.
- Products whose manifest names an auxiliary file ESA has not published: pass the published regeneration
  ([above](#calibration-inputs)); this was checked on three datatakes, outside the registered checks.
- No `jax` or `tpu` path: IW and EW form on `cpu` and `cuda` only (a TPU can run `fastsar.backproject(...,
  beam=)` on one burst's points, 321 to 353 s per IW burst on a v6e).
- Ionosphere and solid-earth tides are not corrected (the ionosphere added 0.11 to 0.36 m of slant range at the
  held-out reflector passes); the troposphere model is on for the ground image and off on ESA's SLC grid, as ESA's
  SLCs keep it.
