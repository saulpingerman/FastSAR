# Sentinel-1 IW and EW from Level-0

FastSAR forms Sentinel-1 interferometric wide swath (IW) and extra wide swath (EW) data, the TOPS modes, from
ESA's Level-0 products: every complete burst of every subswath, by exact backprojection with each pixel weighted
by the steered beam that saw it. Stripmap and wave products are read as before (`io.read_sentinel1`, one swath
at a time).

## What is supported

- Missions: Sentinel-1A, 1C and 1D, checked on their datatakes; Sentinel-1B's packets follow Sentinel-1A's format
  but no datatake of it has been formed and it has no beta-nought constant (its images are then uncalibrated).
  Modes: IW (IW1 to IW3) and EW (EW1 to EW5), one polarization per call.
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
  precise or restituted orbit file (AUX_POEORB or AUX_RESORB); without it the packets' own position records are
  used.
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
directory, its zip or the XML file; an SLC of the same date names the right ones in its manifest):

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
- surveyed corner reflectors in IW lie within 0.6 m of their survey in azimuth;
- the median intensity step across a subswath seam of a beta-nought mosaic is within 0.3 dB on four IW datatakes
  and up to 0.5 dB on three EW datatakes, unweighted, and less under ESA's windows; with the noise floor
  subtracted, 19 of the 22 seams are within 0.2 dB, and ESA's own SLCs step by similar amounts where two
  subswaths image the same ground.

The pre-registered held-out datatakes are run at the release gate; their results and the timings of record (a
whole IW and EW datatake on the CPU of record and the GPUs) will be published with the release. As an indication,
an IW datatake of 34 bursts (1.3 gigapixels at 10 by 4 m, beta nought with a DEM) formed in 23 s on a
workstation GPU, half of it reading, and in 3.4 minutes on 12 CPU threads.

## Known limits

- No `jax` or `tpu` path.
- Ionosphere and solid-earth tides are not corrected; the troposphere model is on for the ground image and off on
  ESA's SLC grid, as ESA's SLCs keep it.
- The seam steps above are not yet in the held-out record.
