# Real data: CPHD, SICD and vendor collections

CPHD (1.0.1, 1.1.0 and 0.3), SICD and SIDD files are read and written by FastSAR itself; no SAR-format library
is needed. `io.read_sicd(path)` returns a SICD's pixels (a memory map) and its metadata.

## Reading CPHD

`io.read_cphd` returns the arguments of `form_image` and, with `meta=True`, metadata ([api.md](api.md#fastsario)). Its
local frame has y along ground range away from the radar at mid-aperture, z along the ellipsoid normal and x across
both (y x z): along the track at broadside, in the direction of flight for a radar that looks left and against it for
one that looks right. Its origin is the (mid-aperture) scene reference point. The reader handles:

- per-pulse frequency grids, resampled by a 16-tap Kaiser sinc (-80 dB on a test signal); on Panama the largest
  offset is 0.0045 samples and the image changes by -65 dB (-63 to -70 dB on 512-pixel regions)
- a moving scene reference point, re-referenced to mid-aperture when the range change is small, else left for
  `backproject` with `ref=meta['ref']`
- channels by index, identifier or polarization
- a part of the file: `pulses=(first, last + 1)` and `samples=(first, last + 1)` read those vectors and those
  samples of each alone, with `pread` on all cores, and only those vectors' parameters. For a collection with one
  scene reference point and one frequency grid the result equals the rows and columns of the whole read, value
  for value; `fmin` is the frequency of the first sample kept, and the local frame is that of the pulses read.
  `fastsar.quicklook` reads this way
- invalid positions (trimmed at the ends, interpolated inside), empty or flagged pulses (reported in `notes`)
- a vendor SICD's grid: the image is the SICD array (transposed when range runs along rows); non-planar SICD grids
  need `io.sicd_points` and `backproject` ([processing-chain.md](processing-chain.md#2-form))
- the troposphere delay at the scene reference point, removed by default when the file gives a nonzero delay
  (`troposphere=False` keeps it). Umbra's SICD images keep it, and so does Capella's image of the 2024 spotlight
  below, while a Capella stripmap of the 0.1.1 checks removed it (Capella's stripmaps and sliding spotlights differ by
  file: [below](#capellas-images-and-the-stated-delay)); with the default, FastSAR's image of a file whose
  vendor image keeps the delay lies nearer the radar than the vendor's by the delay (3.8 m of slant range on the
  Umbra Panama collection, 2.0 m on that Capella spotlight). ICEYE's files give no delay
  (`TDTropoSRP` is zero) while ICEYE's images include the correction, so an uncorrected image lies about 6 m in
  ground range from theirs at 26 degrees of incidence. For an ICEYE file that gives none, the default removes the
  delay of a standard atmosphere (`io.troposphere_delay`, hydrostatic, about 2.3 m at the zenith at sea level), with
  a note; `troposphere='model'` does so for any file, and `troposphere=False` keeps the delay. Other files that give
  none are read as before: the 2022 Capella dynamic stripmap gives none and its image lies 0.79 m from Capella's
  without the model, 1.8 m with it
- pulse slots the file leaves out: where the transmit times step by two or more pulse intervals in a train of
  constant rate, `read_cphd` puts an empty pulse in each missing slot, its position and times interpolated, so that
  the pulses are evenly spaced in time, as the factorized former's pulse filters and polar format's pulse
  resampling take them; exact backprojection gets the same image either way. A note gives the count, and
  `meta['vectors']` maps each row to the file's vector (-1 for an empty pulse put in a slot). A 2026 Capella
  spotlight (C13, 2026-01-05) leaves out 7,776 slots of 88,133, in steps of two and three intervals: read as the file
  holds it (0.4.1 and earlier), factorized backprojection lay -45.7 dB from exact backprojection on criterion 8's
  grid of the release checks and polar format -10.6 dB; with the slots filled, -64.1 dB and -39.1 dB. A quick look
  on a device converts such a file on the host, and says so
- the range window: frequency samples df apart hold one period c / (2 df) of slant range, and repeat it beyond.
  `read_cphd` takes the period about each pulse's scene reference point (`meta['range_window']` and
  `meta['range_period']`: its center and width; `io.range_window`), and `form_cphd` leaves the pixels beyond it zero,
  with a note, where a grid is wider than the file's samples reach. The delay window a file states (TOA1 to TOA2) does
  not place the period: Umbra's files and Capella's spotlights state a window about the reference point, ICEYE's one
  that starts at it, a Capella stripmap's drifts past it, and the images of all of them lie about the reference point. A
  stated window wider than the period is reported with a warning. A time-of-arrival file's vectors are the delays they
  hold, so its period lies where `SC0` puts their first sample, about the reference point or not. `backproject`
  and `form_image` take the samples as periodic. The window has been checked on one real collection, the 2022
  Capella dynamic stripmap [below](#capella-dynamic-stripmap-of-2022), on which it was developed, and on
  simulated files. Of the 1,177 Capella CPHD files of the open archive surveyed for the 0.4.0 release, no other
  holds less slant range than the vendor's image of it, so no collection outside its development could test it.
  The quality areas of `process_cphd` (`area` other than `'tasked'`) take their full-bandwidth delay window the same
  way: a stated window that holds the reference point in its middle, or lies within the
  period, as stated; one that does neither (ICEYE's 0 to 2,809 m, the 2022 Capella file's 4.1 to 7.1 km) is
  replaced by one as wide about the reference point, with a note. Both are cut to the period. Up to 0.4.1 the
  stated window was taken as it is, which put the near half of an ICEYE scene and the whole of the 2022 Capella
  scene outside it
- the band's place on the sample grid: where a file's SC0 does not put the band it states (FX1 to FX2) on its
  samples, the grid is taken with the stated band's middle on the middle sample, with a warning
  (`io.band_on_grid`; ICEYE's files, [below](#iceye-dwell-spotlight))
- a grid wider than the band whose samples hold the band over all of them: where a file states its band centered
  in a grid 5% or more wider than it, the samples' power is measured across the stated band edges, and a Capella
  file whose power has no edge there is read with the band over all samples, with a warning
  (`io.band_over_samples`; Capella's older files, [below](#capellas-older-cphd-files))

A part of a file read with `pulses=` forms like any other history, with one exception: the `cuda` factorized former
refuses a history whose plan leaves more than about 200 frequency samples per final tile, because its final stage's
tables must fit in the GPU's shared memory (99 KB per block on an L4). That happens on short cuts of wide-band
collections, for example fewer than about 20,000 pulses of a Capella spotlight of 29,161 samples per pulse, where
the plan decimates the samples little. The message names `backend='cpu'` and `'jax'`, which form such histories;
whole collections are not affected. `backend='auto'` forms such a history on the cpu backend, in a mosaic the patches
that need it, and says so in a note (`former.fallback`, the notes of `form_cphd` and `process_cphd`, and those of each
input of `process_stack`).

Time-of-arrival (TOA) CPHD, versions 1.0.1 and 1.1.0. A file whose `Global.DomainType` is `TOA` holds each pulse
as a range profile: sample s lies at the delay `SC0 + SCSS s` (seconds) from the echo of the scene reference point.
`read_cphd` transforms each vector to the frequency domain as it reads it and returns what it returns for an FX
file, so `form_cphd`, `process_cphd` and `quicklook` take the file unchanged; `meta['domain']` is `'TOA'` and a
note says what was done. The standard relates the two domains by "the DFT" without a formula; the transform
follows from its phase model (CPHD 1.0.1, sections 1.3, 4.2 and 4.5): a scatterer at the delay T has the phase
`SGN fx T` across the band of an FX vector, and in a TOA vector a compressed response that peaks at T with the
phase `SGN fx_C T`, `fx_C = (FX1 + FX2) / 2` of the vector. The frequency at the transform's zero bin is therefore
`fx_C`, the exponent has SGN's sign, and the delay origin is the sample at zero delay, wherever `SC0` puts it:

    X(fx_C + m / (N SCSS)) = (1 / N) sum over s of x(s) exp(2 pi j SGN m (SC0 + SCSS s) / (N SCSS))

Of the N frequencies of a vector those of the band `FX1 .. FX2` are kept; the rest is the transform's guard band,
which the standard says to discard (4.2). `samples=` and `meta['samples']` count in the frequencies kept. A file
sampled more coarsely than its band (`1 / SCSS` under `FX2 - FX1`), a CPHD 0.3 file in the TOA domain and a
compressed signal block are refused. Two things the standard leaves open are settled as follows
([`fastsar/toa.py`](../fastsar/toa.py) has the reasoning):

- the normalization, which the standard does not give: a TOA sample is taken as the plain sum of the frequency
  samples, so the image is the sum over the pulses of the file's own range profiles, and a scatterer whose
  compressed peak has the amplitude a in the file has the amplitude a / K in each of its K frequency samples.
  `PTRef` and `PNRef`, which the standard defines per domain (the peak power of the compressed point, the noise
  power of a delay sample; 7.2.9, 7.2.10), are divided among the frequency samples the same way, so the
  `Radiometric` block of a product is that of the FX file of the collection;
- the micro parameters `aFDOP`, `aFRR1`, `aFRR2`, which FastSAR does not apply to an FX file either: with them
  the delay axis is conjugate to the received frequency `(1 + aFDOP) fx`, a factor within 1e-5 of one.

The transform costs one FFT of the vector's length per pulse, on the host's threads, in the same pass that reads
the file: a read takes about twice an FX file's (0.60 s against 0.29 s for 10,000 pulses of 36,450 delay samples
on 12 threads). The CUDA quick look sends the file's own samples up and transforms them on the GPU (0.15 s
against 0.08 s for a 2,048-pixel look of those pulses). A quick look of a TOA file reads the pulses of its cut
whole, since a band is cut from whole vectors: the saving of the frequency cut in bytes read is an FX file's
alone. No vendor publishes TOA files that we could find (Capella, Umbra and ICEYE
open data are FX); the reader was checked on simulated collections written in both domains
(`sim.write_cphd(domain='TOA')`), whose images agree to float32 rounding, and on a Capella spotlight rewritten
in the TOA domain.

## form_cphd against vendor images

`form_cphd` was checked against the vendors' SICD images on 600 m grids around the scene center, at the spacing of
the table (`spacing=`, along by across the track): correlation over the 256 by 256 vendor pixels nearest the grid's
center, projected by the SICD's own model onto the surface at the grid's height. Measured at 0.5.0 on the files of
the first check (0.1.0), with the troposphere delay the files state kept (`troposphere=False`), as these vendor
images keep it.

| Collection (SICD given) | Spacing (m) | Amplitude | Intensity, 5 by 5 average |
|---|---|---|---|
| Capella stripmap, 2021-11-12 (no) | 0.3 by 0.6 | 0.920 | 0.979 |
| Capella stripmap, 2021-11-12 (yes) | 0.3 by 0.6 | 0.892 | 0.973 |
| Umbra spotlight, Panama Canal (no) | 0.25 by 0.29 | 0.624 | 0.896 |
| Capella spotlight, mountains (no) | 0.15 by 0.3 | 0.466 | 0.878 |
| Capella spotlight, mountains (yes) | 0.15 by 0.3 | 0.710 | 0.922 |
| Capella dynamic stripmap, 2022 (yes) | 0.45 by 0.5 | 0.209 | 0.724 |

The first check, before 0.1.0, gave 0.921 and 0.979, 0.891 and 0.973, 0.621 and 0.897, 0.440 and 0.868, 0.605 and
0.904, 0.224 and 0.752. Every release from 0.1.1 on gives the values of the table. Between the first check and 0.1.1
the dynamic stripmap's values fell by 0.015 and 0.028, all of it at the change of `read_cphd`'s z axis from the
geocentric radial to the ellipsoid normal, which makes the grid horizontal at the scene; the spotlight's rose by
0.026 and 0.010 (0.105 and 0.018 with the SICD) in the same interval, which also moved `form_cphd`'s spotlight phase
reference; the stripmap and Panama rows moved by 0.003 at most. With the default, which
removes the delay a file states, FastSAR's image lies nearer the radar than the vendor's by that delay: the Panama
image by 3.8 m of slant range (11 of the SICD's range pixels), where the correlations fall to 0.005 and 0.021, and
the Capella spotlight's by 2.0 m (8 pixels), where they fall to 0.044 and 0.081 without the SICD and 0.238 and 0.449
with it. The two stripmaps state no delay.

Amplitude correlation is limited by speckle where the two processors' windows or azimuth bands differ; the averaged
intensity is the better indicator of common structure. The 2022 dynamic stripmap (Capella's name for sliding spotlight)
is the collection [below](#capella-dynamic-stripmap-of-2022), measured there over its whole scene.

## Umbra spotlight

Three Umbra open-data spotlight collections were formed on the vendor's grid:

| Scene | Image (az by rg) | Pulses by samples | Bandwidth | Range |
|---|---|---|---|---|
| Panama Canal, 2023-07-18 | 12,207 by 8,808 | 15,186 by 14,399 | 337 MHz | 738 km |
| Melbourne, 2023-02-08 | 10,077 by 10,273 | 15,948 by 14,399 | 405 MHz | 760 km |
| Iowa farmland, 2023-10-20 | 8,521 by 8,465 | 13,003 by 11,663 | 356 MHz | 653 km |

![The Panama Canal, Melbourne and Iowa collections, with four regions marked on Panama](images/scenes.png)

*Float64 exact backprojection, downsampled (45 dB, azimuth horizontal, 1 km bar). Boxes: the regions of
[precision.md](precision.md).*

Near the scene center FastSAR's pixels match the vendor's to a fiftieth of a pixel (0.003, 0.02 and 0.008 pixel on
Panama, Melbourne and Iowa, 512 by 512 pixels at the center) with the troposphere delay the files state kept
(`troposphere=False`), as Umbra's images keep it; with the default, which removes it, FastSAR's image lies 10.7,
12.2 and 9.7 range pixels nearer the radar. The vendor's polar format does not correct the planar-wavefront
displacement: on 512 by 512 pixel tiles over the image (a 7 by 7 lattice reaching to 256 pixels of its edges) the
vendor's Panama image is displaced from FastSAR's by up to 16.8 pixels in azimuth and 11.2 in range, Melbourne's by
9.2 and 9.0, Iowa's by 8.3 and 10.0. Measured with 0.1.0 against the displacement the geometry
predicts, Panama's reached 13.2 pixels in azimuth and 9.0 in range (13.2 and 9.1 predicted), and after resampling
the vendor image through that model the residual was at most 0.25 pixel rms on all three collections.

![Panama port, lock and ship regions: reference, vendor SICD, resampled vendor SICD and their coherence](images/sicd_panama.png)

*Port, lock and ship regions (512 by 512 pixels): the reference, the vendor image as delivered and resampled through
the displacement model, and their 5 by 5 coherence (0 to 1).*

The coherence in these panels is limited by differences in aperture weighting and motion compensation between the
two processors.

### Geolocation

A 2048 by 2048 crop of the vendor's GEC GeoTIFF about the scene center, with FastSAR's image formed on the crop's
pixels by exact backprojection and the surface at the scene reference point's height (-0.34 m), lands 0.004 m from
the GEC when the troposphere delay the file states is kept (`troposphere=False`), as Umbra's products keep it. The
vendor's SICD projected through its own model onto the same pixels lands 0.002 m from it. The offset grows by
1.33 m per meter of assumed height, and the image focuses best at the scene reference point's height. With the
default, which removes the delay (25.1 ns), the image lies 5.1 m from the GEC on the ground, the 3.8 m of slant range
that Umbra's products keep. Up to 0.4.1 these docs gave 6.98 m at the scene reference point's height, vanishing
5.3 m higher. That check had placed the surface at the height of `read_cphd`'s local origin, which with `sicd=` is
the center of the vendor's slant-plane grid, 5.3 m below the scene reference point.

## Capella

Two Capella Open Data collections were compared with the vendor's SICD:

- Stripmap (2021-11-12, 39,898 pulses of 6,003 samples, scene reference point moving 27.5 km):
  [`examples/form_capella_stripmap.py`](../examples/form_capella_stripmap.py) forms a 512 by 512 crop of the
  vendor's range / zero-Doppler grid by the patch mosaic (165 patches of about 10,300 pulses). The amplitude images
  correlate at 0.993.
- Spotlight (2024-10-04, 74,203 pulses of 17,282 samples): exact backprojection onto the vendor's pixels correlates
  with the vendor's polar-format image at 0.78 at the scene center and 0.54 off center, where the vendor's image
  carries the polar-format distortion, with the troposphere delay the file states kept (`troposphere=False`), as
  Capella's image of this collection keeps it.

A 2025 Capella spotlight (54,267 pulses of 17,282 samples) serves the timings of
[performance.md](performance.md#memory).

### Capella phase sign

Capella's open-data CPHDs declare SGN = +1, but both collections follow SGN = -1 (with +1, correlation with the
vendor's image is -0.01 to 0.05). `read_cphd` takes -1 for Capella and says so in `notes`; `phase_sign` overrides.

### Capella's older CPHD files

Capella's CPHD files from its processor 2.45 to 2.58 (per-vector records of 280 bytes; in the open archive,
collections of 2021 to mid-2024) state a sample grid as wide as the receiver's sample rate: (K - 1) SCSS is 240,
360 or 600 MHz for a band FX2 - FX1 of 5/6 of it, with SC0 a tenth of the band below FX1. Their samples hold the
band FX1 to FX2 spread over all K of them. The power runs on to both ends of the grid with no edge where FX1 and
FX2 fall: it changes by -0.4 to +0.5 dB across the stated edges on the eight files checked, where a band held as
stated falls by tens of dB beside it. Read as stated, every scatterer lies at 5/6 of its range distance from the
scene reference point. Where that point moves in range (stripmaps and sliding spotlights), each echo's envelope
also walks against its range history while its phase follows it, and the returns are smeared along the track.
Every release through 0.4.0 read these files so.

Since 0.4.1 `read_cphd` checks every file whose stated band sits centered in a grid 5% or more wider than it. It
measures the mean power of each sample over 16 pulses (or over up to 64 rows already read, when the whole file is
read) and compares 3% of the samples on either side of each stated band edge, a half percent kept clear of the
edge. Where the power changes by less than 3 dB across both edges, a Capella file is read with SC0 = FX1 and SCSS
= (FX2 - FX1) / (K - 1), with a warning that gives the stated grid and the measured steps
(`io.band_over_samples`). Another producer's file in that state is read as stated, with a note. `quicklook`,
`stack.geometry` and the RGIQE noise measure take the same grid. Nothing is read for Capella's later files
(264-byte records, processor 2.59 on), which state SC0 = FX1 and a grid as wide as the band, or for Umbra's, whose
grids are 0.05 to 1.9% wider than their bands.

#### The antenna's pointing in the older files

The headers of the 1,175 Capella CPHD files in the open archive in December 2026 were compared with their geometry:
the boresight the antenna block gives, against the direction of the scene reference point, in half-power radii of
the one-way pattern. Of the 902 files of processor 2.59 on, 4 are more than one radius off at mid-aperture. Of the
241 files written before 2.59 in records of 272 or 280 bytes, 202 are more than one radius off:

| Processor | Spotlight | Sliding spotlight | Stripmap |
|---|---|---|---|
| to 2.55 | 142 of 142 | 17 of 17 | 18 of 27 |
| 2.56 to 2.58 | 9 of 32 | 3 of 8 | 13 of 15 |

The offset lies along the track: about 0.069 in direction cosine (4 degrees, 11 radii) on the spotlights and 0.14 on the
sliding spotlights. One shift in time per file puts the boresight on the reference point through the whole aperture, to
half a radius on 177 of the 202, and on 170 of the 175 files where it can be compared that shift is, within a second,
the time from the start in the file's core name to its first pulse. So the antenna's axis polynomials appear to count
from the scheduled start, and the pulses from the first pulse. CPHD gives both one origin, and the files state the
scheduled start to whole seconds only, so FastSAR does not correct the block. `rgiqe.Radiometry` finds no beam where
such a file points the pattern and uses none. The data seldom settle where the beam is instead: of 35 older spotlights
checked, 10 showed it within 0.4 radii of the scene reference point, 13 farther from it and 12 not at all
([product-options.md](product-options.md#the-antenna-patterns-pointing)). Only the quality areas and the predicted
RNIIRS depend on it: no Capella file of the archive states a reference level, so no SICD made from one carries scale
factors, and the images do not use the block unless it agrees with the reference points.

#### The band against the vendor's images

Three such collections were formed by `form_cphd` on the CPU and compared with Capella's SICDs of the same
collections, each FastSAR pixel projected into the SICD by the SICD's own model. The range scale is the one that
best matches the two images; 5/6 is 0.8333.

| Collection (processor) | Cut | Range scale, stated grid | Range scale, 0.4.1 | Offset from the vendor's image, 0.4.1 |
|---|---|---|---|---|
| Stripmap, 2023-11-08 (2.50.0) | 2 by 5.2 km | 0.8344 | 1.0000 | +0.39 m across, -0.14 m along the track |
| Spotlight, 2023-08-15 (2.49.0) | 5 by 5.2 km | 0.8346 | 1.0002 | +1.3 to +1.9 m along the line of sight |
| Sliding spotlight, 2024-04-05 (2.56.5) | 1 by 3 km | 0.8335 | 1.0000 | +4.0 to +4.2 m across the track |

On the stated grid the offsets grow by a sixth of the distance from the scene reference point: 414 m at 2.6 km
across the track on the stripmap, 422 m at 2.4 km on the spotlight. On the grid the samples hold they are the same
over each scene (rms 0.02, 0.18 and 0.07 m over 192, 428 and 165 tiles). The moving beams come into focus: the
twelve brightest returns of the sliding spotlight's cut are 0.35 to 0.65 m long along the track, against 0.35 to
0.85 m in Capella's image and 0.35 to 4.6 m on the stated grid. That collection is the one of
[product-options.md](product-options.md#real-collections), whose long returns were explained there as specular
up to 0.4.0.

**Moving beams of processor 3.10 to 3.19.** The Capella stripmaps and sliding spotlights of processor 3.10 to 3.16
examined (3.10.0, 3.13.0, 3.15.0 and 3.16.2) hold phase histories that do not agree with their own per-vector
geometry. On a stripmap of 3.15 each point's envelope walks 38 to 51 m/s against its range history while its phase
follows it, with a Doppler rate error of about 150 Hz/s besides; on one of 3.10 the phase wanders by radians, with
jumps. No field of the file accounts for either, and `form_cphd`, and `process_cphd` with its quadratic autofocus,
leave these images smeared along the track: with Capella's SICD for the band (`process_cphd(sicd=)`), the twelve
brightest returns are 5.2 times as long along the track as in Capella's image on the 3.15 stripmap and 3.2 times
on the 3.16 sliding spotlight (the only moving beam of 3.16 in the open archive), where moving beams of other
versions measure 0.96 to 1.10 times (three stripmaps of 3.0.0, one of 3.20.1; a 2024 sliding spotlight 1.04).
`read_cphd` warns for a moving beam of 3.10 to 3.19 (`io.capella_moving_beam_note`, from the version the XML gives
in its `capella_software_version` parameter) and reads it as it is; the open archive holds no moving beam of 3.1 to
3.9 or 3.17 to 3.19, and 3.20 is the first version after 3.16 found consistent. Moving beams of 2.59 to 2.67, 3.0
and 3.20 focus.

### Capella dynamic stripmap of 2022

The 2022 Capella dynamic stripmap collection (mode SS, the sliding spotlight of the study's paper; 123,799 pulses
of 2,629 samples) differs from the vendor's image in two ways, and both are properties of the files.

The CPHD file holds 1,311 m of slant range and the vendor's image 2,387 m. The samples are 114.3 kHz apart, so each
pulse holds one period c / (2 df) = 1,311 m of slant range, which is 6,561 samples of the radar's 750 MHz sampling:
the compressed echo cut to that window about the scene reference point before the transform to frequency. The
file's own delay window (TOA1 to TOA2) reads 4.1 to 7.1 km beyond the reference point, a length the samples
cannot hold, and `read_cphd` reports it. Against the vendor's SICD, FastSAR's image matches where the slant range
is within 656 m of the reference point's (half the period; the edges were located within 25 m of it) and nowhere else.
Up to 0.3.1 the rest of the grid showed the same 1,311 m again, a period away and out of focus; the scene the vendor
imaged there is not in the file. `form_cphd` now leaves those pixels zero (45% of the vendor's footprint) and
says so.

The vendor formed its image about zero Doppler, and the beam was elsewhere. The antenna follows the scene
reference points, whose look turns from 3.3 degrees ahead of broadside to 3.8 degrees behind it over the
collection: half-second blocks of pulses are brightest at a pixel when the reference point passes it, 3.5 s into
the collection 0.7 km along the scene and 7.5 s at 7.4 km. The same blocks correlate with the vendor's image where
the pixel is at zero Doppler, 5.0 s and 6.1 s into the collection at those two places, and 6.7 s at 9.9 km, where
the beam's center passes at 9.6 s. The vendor's SICD states one center of aperture for the whole scene (within
14 ms) and a Doppler centroid of zero there. `form_cphd` and `process_cphd` center each pixel's band on the beam,
as the file's antenna block and reference points place it, and the two images then share their looks in the
middle of the scene alone: over open water the amplitude correlation on 512 by 512 pixel tiles of the vendor's
grid is 0.48 at 4.5 km along the track and 0.01 at the ends. `process_cphd(sicd=)` with that SICD takes its word
for zero Doppler and forms the vendor's band, 1.204 cycles/m about each pixel's zero-Doppler time.

With both accounted for, the two images agree over the whole of the window the file holds. The amplitude
correlation over open water is 0.41 to 0.50 along the first 9 km of the track and 0.23 to 0.38 over the last
1.3 km, where the vendor's image fades; the product is unweighted and on its own ground grid, the vendor's
weighted and on a slant grid. Formed by exact backprojection onto the vendor's own pixels, from the vendor's band
and with the vendor's range weighting, 24 chips of 256 by 256 pixels at three slant ranges are coherent with the
vendor's image at 0.78 to 0.89 (0.53 to 0.60 at the scene's far end). FastSAR's image lies 0.79 m
farther in slant range (0.77 to 0.80 m over the chips and the tiles) and 0.5 to 0.8 m along the track from the
vendor's. The file gives no troposphere delay (`TDTropoSRP` is zero) and none is removed. Most of the slant-range
offset is in the vendor's metadata: Capella's SICD of this collection states an aperture (`Position.ARPPoly`)
1.81 m from the CPHD's antenna phase centers, 0.965 m of it along the line of sight away from the scene (and
0.01 m along the track), so a pixel projected through the SICD's model, as the comparison projects it, lands
0.965 m nearer than the CPHD's geometry puts it. On Capella's 2024 files the two agree within millimeters (a
spotlight and a sliding spotlight). The remaining 0.2 m in slant range and the 0.5 to 0.8 m along the track are
not explained. A SICD of this collection now states the part the samples hold as its `ValidData` polygon (in pixels
and in latitude and longitude), as every SICD whose image has pixels left 0 does.

### Capella's images and the stated delay

Against Capella's own images, FastSAR's images of Capella moving beams lie within 5 m in the median over a scene
when the troposphere delay the file states is kept (`troposphere=False`), except on one stripmap of processor 2.50.2,
where that puts them 5.77 m off and the default 0.75 m. Capella's images do not all treat the delay alike. Offsets
across the track, as absolute medians (m), on the stripmaps (SM) and sliding spotlights (SS) with a stated delay:

| Capella processor | Collection | Delay removed (the default) | Delay kept | Closer with the delay |
|---|---|---|---|---|
| 2.49.0 | SS, 2023-06-27 | 4.36 | 0.5 (computed) | kept |
| 2.50.0 | SM, 2023-11-08 | 0.39 | 4.5 (computed) | removed |
| 2.50.0 | SM, 2023-11-09 | 0.21 | 4.1 (computed) | removed |
| 2.50.2 | SM, 2023-11-18 | 0.75 | 5.77 | removed |
| 2.56.5 | SS, 2024-04-05 | 4.04 | 0.7 (computed) | kept |
| 2.57.4 | SM, 2024-05-25 | 2.63 | 1.7 (computed) | kept |
| 2.57.4 | SM, 2024-06-07 | 2.44 | 2.1 (computed) | kept |
| 2.57.4 | SM, 2024-06-12 | 2.26 | 1.8 (computed) | kept |
| 2.60.3 | SS, 2024-09-07 | 2.68 | 2.04 | kept |
| 2.61.0 | SM, 2024-09-23 | 7.64 | 0.13 | kept |
| 2.63.2 | SM, 2024-11-15 | 4.64 | 2.70 | kept |
| 2.64.3 | SM, 2024-12-15 | 2.45 | 1.24 | kept |

The offsets with the delay removed are measured. Those marked computed are the measured one moved by the stated delay's
projection on the ground, not a second image. To overlay an image on Capella's, form it both ways and keep the one that
lies closer; the file does not say which its image follows.

Two more held-out moving beams, of the 0.5.0 release checks, lie 0.08 and 0.11 m along the track and 1.9 and 4.3 m
across it from Capella's images with the delay kept. FastSAR's default (`troposphere='auto'`) removes the delay the
file states, which moves the image across the track by the delay's projection on the ground, so the 5 m does not hold by
default where that projection is large. A 2024 stripmap whose file states 16.06 ns (2.41 m of slant range) at 71.9
degrees of grazing lies 7.6 m across the track from Capella's image with the default (7.75 m predicted), as it did in
0.4.1. With the default, the four held-out stripmaps and sliding spotlights of the 0.4.1 release checks lay 0.04
to 0.12 m along the track and 0.01 to 4.4 m across it, constant over each scene to 0.15 to 0.3 m.

## ICEYE dwell spotlight

ICEYE dwell files declare the non-standard radar mode EXPERIMENTAL (`meta['mode']` None). `form_cphd` takes
ICEYE's SICD metadata `.xml` (`sicd='scene_SICD.xml'`). A 91,426-pulse dwell (28 GB) is read in place or streamed
([performance.md](performance.md#large-collections)); the plan of a 71,790 by 10,000 pixel image takes 0.1 s and
2.7 GB.

The X38 dwell of 2026-03-14 (Vandenberg, 1.2 GHz, 10.8 degrees of aperture) was compared with ICEYE's own SICD of
the acquisition (22,640 by 71,790 pixels of 0.221 by 0.070 m on the ground plane, unweighted) on chips of the
vendor's pixel grid: 25 chips of 512 by 1,024 pixels on a lattice over the 5 km scene, 25 more along a line in
range, and two of 1,024 by 2,048 pixels around bright point-like returns. Four things set these files apart.

The sample grid. The file states an SC0 (9.41875 GHz) with which its band (FX1 to FX2, 9.2 to 10.4 GHz) does not
lie on its samples: FX1 falls 4,451 samples before the first of 38,784, and the samples hold the 1.2 GHz in the
middle of the array. `read_cphd` takes the grid with the stated band's middle on the middle sample (first sample
8.84690 GHz), warns, and checks the band the samples hold (`io.band_on_grid`), and `quicklook` plans its cut on
that grid (samples 18,848 to 19,917, about the band's middle); up to 0.3.1 both took SC0 as stated, 572 MHz high. A
scatterer's range comes from the slope of the phase over the samples, which SC0 does not enter, and its cross-range from
the phase itself, in proportion to the frequency, so the image was in focus at the scene reference point alone: on the
lattice its coherence with the vendor's image was 0.006 (the median; 0.025 at most), and 22 of the 25 chips showed no
correlation peak at all. With the grid in place every chip matches, and the two images keep one scale along the track to
1 part in 100,000.

The band. The samples outside FX1 to FX2 hold no echo: 63% of the X38 dwell's samples hold its band (and 99.99% of its
power), 63% of an X47 dwell's, and 90% on three collections of X49, X50 and X56. `read_cphd` reads the samples of the
band alone, with a note, where a file's band is narrower than its grid by 5% or more and the power falls at both of
its edges; `samples=(0, K)` reads them all. Up to 0.5.0 all samples were taken for the band. On the X38 dwell the
Taylor window then ran past the band (range sidelobes of -18 dB for -35 dB), the SICD stated the grid's 1.9 GHz, and a
0 dBsm scatterer on the file's geometry came out of `process_cphd` at -4.0 dBsm (uniform) and -1.6 dBsm (Taylor); now
-0.06 and -0.01 dBsm. With `PTRef` as the file states it, sigma zero over the central 1.4 km is 1.9 dB under that of
ICEYE's SICD. That difference is not explained: ICEYE compensates its antenna pattern, which the file does not
describe, and the SICD's own factors for RCS and beta zero are 3.6 dB apart from the relation its resolution cell
gives.

The troposphere. The file gives no delay (`TDTropoSRP` is zero) and ICEYE's image includes the correction:
the modeled delay brings the image from 6.0 m of the vendor's in ground range to 0.3 m at the scene center. Since
0.5.0 `read_cphd` removes it by default for ICEYE's files, with a note (`troposphere=False` keeps the delay).

Autofocus. ICEYE's image carries a global azimuth autofocus (its SICD says `AzAutofocus` GLOBAL); the CPHD's samples do
not. As formed, FastSAR's image differs from the vendor's by a phase over the aperture, 18 to 22 rad at one end of the
azimuth band and under 1.1 rad at the other, on every chip; the coherence between the two images is 0.35 (0.27 to
0.39), and 0.63 (0.54 to 0.73) once that phase is taken out. Point-like returns are 0.16 to 0.17 m wide in azimuth
where the vendor's are 0.073 to 0.078 m, and 0.26 m in ground range in both. FastSAR's own phase gradient autofocus on
one chip with bright returns finds the same phase: its returns come to 0.09 m, and taken out of the 25 chips of the
lattice, as an autofocus of the whole image would, it leaves 0.36 rad rms against the vendor's image (the median over
the chips) and a coherence of 0.63 (0.27 to 0.74). On chips without bright returns the phase gradient estimate is not
to be trusted (the coherence falls). `form_cphd(autofocus=True)` and `process_cphd`, which autofocuses by default, are
the calls for these collections. On a second X38 dwell (2026-04-02, 11.0 degrees) the coherence as formed is 0.19, and
0.46 with FastSAR's own phase gradient estimate, one for the whole image; the points' width along the track goes from
0.25 to 0.10 m, ICEYE's.

Position, with the modeled troposphere and that autofocus: 0.07 m in azimuth (0.04 to 0.09 m), and 0.20 m in
ground range at the scene center, falling by 0.33 m per km of ground range (+0.9 m at the near edge of the lattice,
-0.4 m at the far edge) at every azimuth. The fall is a staircase: steps of 0.10 to 0.15 m about every 0.7 km of
ground range (305 m of slant range, a tenth of the period the samples hold), and the phase between the two images
at the band's end runs from 18.6 to 22.3 rad over each stretch, which points at blocks in the vendor's processing;
backprojection has none. Which of the two scales is the ground's would take surveyed points. The scale is not the
file's frequency spacing: the stated SCSS puts the stated band (1,200 MHz) across the band the samples hold to
1.2 parts in 100,000 (the -3 dB edges of the mean spectrum), where a scale of 3.3 parts in 10,000 would need 8
samples. As measured, FastSAR's ICEYE images agree with ICEYE's in ground range to 3.3 parts in 10,000 (1.6 m
across 4.8 km). The amplitude ratio
of the two images is level in range (within 0.07 dB over 4.8 km) and falls 1.6 dB toward 2 km on either side in
azimuth: the vendor's image compensates the antenna pattern (`ImageBeamComp` SV) and `form_cphd`'s does not.

## NISAR Level 0B

`io.read_nisar` reads a NISAR L0B RRSD granule (HDF5) as `read_cphd` reads a CPHD: one frequency (`A` or `B`) and
polarization at a time, the block-floating-point echoes decoded, range compressed with the chirp replica the file
carries, taken to the frequency domain over the chirp's band and compensated to each pulse's point at mid swath in
the beam's center (below), the antenna positions interpolated from the orbit state vectors. `form_cphd(path.h5)` then
forms the collection in moving mode over the swath (or an `extent`); `height` sets the ground plane. Samples in the
transmit gaps are zeroed; the per-receiver calibration tables (caltone, attenuation, TRM phases) are not applied.
At 0.5.0 a 3 s window of a 40 MHz granule with dithered pulses (6,000 pulses of 54,030 samples) read in 84 s on 8
cores (0.4.1 the same), and `form_cphd` formed a 6 km square of it (1,264 by 1,109 pixels) in 92 s, the read
included (1.0's resample is faster, below).

NISAR dithers its pulse timing (`isDithered`; intervals varying by a few percent). The factorized former's pulse
filters assume evenly spaced pulses, and on a dithered granule its image differed from exact backprojection by
-38 dB where an undithered one gave -58 dB; the reader therefore resamples the referenced history onto uniform
pulse times when the timing is dithered (the positions and reference delays with it), up to 0.5.0 by cubic splines
across pulses, which restored -60 dB (-58.7 dB at 0.5.0 on a 6 km square of the Rosamond pass of 2026-09-19, a
40 MHz granule), and since 1.0 with band-limited weights about the beam's center (below). Exact backprojection
needs none of this.

The file's slant ranges count from the transmit event, and the echoes arrive late by the instrument's delay, which
JPL's processor subtracts as a calibration constant: `commonDelay` in the calibration metadata of RSLC and GCOV
products, recorded with the correction's sign, -57.125 m for frequency A and -19.65 m for B in products processed
from September 2026 (products processed in August 2026 carry -53.24 m for A; the value is JPL's to revise).
`read_nisar(range_delay=)` subtracts it: a number, the path of an RSLC or GCOV product to take the value from
(`io.nisar_product` reads it, with the product's orbit), by default `io.NISAR_RANGE_DELAY`; 0 leaves the ranges as
the file has them. The L0B's own orbit is a forecast (`orbitType` FOE), 10 m off radially on a September 2026 pass,
which moves an image 14 m in ground range; `read_nisar(orbit=)` takes JPL's medium or precise orbit from an RSLC or
GCOV product of the pass instead (or state vectors given). The standard atmosphere's delay is removed by default
(`troposphere='model'`; JPL's processor applies a dry troposphere model); `troposphere=False` keeps it.

Checked against the surveyed corner reflectors of JPL's Rosamond calibration site (the thirteen 2.4 m trihedrals
facing the pass) on NISAR's descending track 13 of 2026-09-19 (pulses 494,400 to 500,400 of the granule), each
reflector imaged by exact backprojection on a 1 m grid at its surveyed position, and its offset from the survey
split along and across the track in the reflector's own east-north frame. Measured at 0.5.0, the median over the
reflectors: with the L0B's orbit, the 53.24 m delay and no troposphere correction the reflectors lie 0.0 m along
and 30.7 m across the track from the survey, away from the radar; with the 57.125 m delay and the troposphere
model 20.0 m across; with JPL's orbit from the RSLC of the pass and the 57.125 m delay 10.3 m; with the troposphere
model as well (the defaults, given the orbit) 5.8 m across and 0.3 m along the track, with a spread over the
reflectors of 0.15 m. JPL's own RSLC of the pass places the same reflectors 3.8 m beyond their geometric slant
range, which is the atmosphere its processor does not model, the L-band ionosphere mostly: FastSAR's 5.8 m across
the track at 39 degrees of incidence is 3.6 m of slant range, so the two images agree to 0.2 m in slant range. On
the pass of 2026-12-12 the reflectors lie 0.9 m behind their place along the track and 1.6 m across it, away from
the radar, the ionosphere of that date being smaller. The across-track values are those of 0.1.x to 0.15 m. The
along-track values published up to 0.5.0 (1.4 to 1.8 m) split the offsets in the east-north frame at the satellite,
whose north lies 3.25 degrees from the reflectors' 600 km away. The along-track offset also depended on the receiver's
position: the readers take it at the echo time of each pulse's reference point at mid swath, so that a target at
range r sat v (r_mid - r) / c along track from its true position, 2.5 m per 100 km of range from the reference
(+0.4 m at the reflectors' range with `reference_range=938e3`, +1.0 m from mid swath, +2.7 m with the reference
100 km away). Since 0.5.0 the readers also give the receiver's velocity and that delay
(`meta['receive']`), and `form_cphd` (each patch at its center's echo time), `form_scansar` and
`backproject(receive=)` (each pixel at its own) move the receiver to the echo's arrival, as JPL's processor does:
the Rosamond reflectors then lie +0.33, +0.37 and +0.31 m along the track for the three references, and on
look-alikes of every raw reader with scatterers 20 km of ground either side of mid swath, the edge scatterers lie
within 0.01 m of their place where the mid-swath receiver put them 0.25 to 0.29 m off.

The beam center. NISAR's beam does not point at zero Doppler: JPL's RSLCs of the Rosamond passes process about a
Doppler centroid of 981 Hz (2026-09-19) and 953 Hz (2026-12-12), from the pointing and a boresight 0.9 degrees
ahead, and the reflectors' spectra in those RSLCs put the beam's center at 950 and 945 Hz: half the PRF of 1,910 Hz.
Up to 0.5.0 the reader placed each pulse's reference point at zero Doppler, and `form_cphd`'s moving mode centers
each pixel's processed band on it, so NISAR images were formed from the side of the beam. Worse, the dithered
pulses were resampled onto uniform times by cubic splines while the history, referenced to a range per pulse, still
turns from pulse to pulse at each scatterer's Doppler, about that half PRF: the resample cost the reflectors 6 dB
of peak and widened them along the track from 5.2 to 8.4 m (exact backprojection over JPL's band with and without
it). Since 1.0 `read_nisar(doppler='auto')` (the default) estimates the centroid from the echoes, by the
correlation of neighboring pulses that `read_ers` uses, on blocks of 256 pulses spread over the read (about a
second); NISAR's dithered intervals (423 to 621 us) resolve the PRF's ambiguity, which evenly timed echoes leave
open (the reference points then stay at zero Doppler, with a warning). It places the reference points at the beam
center, and takes the centroid out of the history before the resample, which now uses band-limited weights from the
16 nearest pulses (as JPL's processor does), and puts it back after. `doppler=` also takes a frequency in Hz or an
RSLC or GCOV product for JPL's centroid; `doppler=None` keeps 0.5.0's zero Doppler and cubic splines. On the
thirteen Rosamond reflectors of both passes, formed by `form_cphd` on a 1 m grid with the defaults, the peaks rise
by 10.3 dB, the reflector-to-clutter ratio from 18 to 19 dB to 36 to 37 dB, the along-track width falls from 8.2
to 8.4 m to the band's 6.9 m and the peak sidelobe from -15 to -32 and -33 dB. The echo estimate came out 50 to 100 Hz
above the beam (the scene weights it), which costs under 0.1 dB against JPL's centroid. Formed over JPL's band with
JPL's (uniform) window, the reflectors are 5.17 m wide along the track with sidelobes at -17.0 and -17.1 dB, JPL's
RSLC 5.17 and 5.19 m and -17.05 and -17.2 dB. The resample is also faster: `form_cphd` of an 11,000-pulse window
takes 77 s against 160 s, the read included. Pulses evenly spaced at the mean PRF hold one PRF-wide band of
Doppler, now the one about the beam's center: a window of pulses about a target's zero Doppler, where the beam has
already passed it, keeps only the part of its echoes inside that band, so a window for a target should hold its beam
center (about 3,800 pulses before its zero Doppler at Rosamond in 2026).

Each pixel's troposphere. The raw readers (`read_nisar`, `read_palsar`, `read_ers`, `read_sentinel1`) remove the
standard atmosphere's delay (`troposphere='model'`) of each pulse's reference point, at mid swath and at the read's
`height`, from every range bin of the pulse. A pixel at another range sees the atmosphere at another elevation, and one
on higher ground has less of it above; up to 0.5.0 such pixels kept the difference. Since 1.0 the readers record the
delay they removed (`meta['troposphere']`) and the formers take each pixel's own instead: `backproject(troposphere=)`
for each point (on `cuda` and `jax` for each block of up to 256 points, at most 300 m from its center and 60 m in height,
with its first-order change across the block, on the device), `form_cphd` for each mosaic patch at its center, and
`form_sentinel1` for each block of 256
pixels; `form_scansar`'s 50 m power product keeps the burst's. On the Rosamond reflectors (above) the per-pulse removal
put the slant range at +3.648, +3.768 and +3.383 m with the reference at mid swath, at the reflectors' 938 km and at
1,040 km: right only at the reflectors' own range, and 0.39 m apart. Each pixel's own delay gives +3.769 m for all three
(-6.00 m across the track and +0.40 m along it, with 1.0's reader, the beam center included), 0.12 m short of JPL's RSLC
(+3.888 m), where the mid-swath reference left 0.24 m. On the pass of 2026-12-12, in a window of 6,000 pulses about the
beam, the three references gave +1.139, +1.251 and +0.889 m, and give +1.267 m for all three (JPL's RSLC: +1.367 m),
-2.02 m across the track and -0.49 m along it (JPL's: -0.45 m). On a PALSAR FBS scene of Rosamond (ALPSRP111180690,
2008-02-25; five reflectors facing the pass) the per-pulse removal put the reflectors at -4.110, -4.250 and -4.413 m of
slant range with the reference 60 km before mid swath, at mid swath and 60 km beyond; each pixel's delay gives -4.235 m
for all three. On look-alikes of every raw reader with scatterers across a 40 km swath, one of them 1,500 m above the
others, the per-pulse removal left the high one 0.42 to 0.46 m too near, and 0.61 to 0.67 m with the reference 60 km
away; each pixel's delay puts all of them within 1 cm of a twin look-alike without an atmosphere.

## ALOS PALSAR level 1.0

`io.read_palsar` reads a PALSAR level 1.0 product (the CEOS leader and image files JAXA and ASF distribute, as a
directory, a zip, or an `IMG-` file beside its leader): the 8-bit I and Q samples of one polarization, the DC bias
of the leader removed, range compressed with a linear FM replica from the leader's chirp rate and pulse length (but see below
for quad-pol),
then the same frequency-domain history, zero-Doppler reference and orbit interpolation as the NISAR reader. Line
times come from the 1PPS microsecond counter in each line's auxiliary data (the millisecond field alone is 7.5 m
along track). PALSAR's chirp sweeps downward; the leader gives the rate's magnitude, and the image descriptor
leaves the pixels-per-line field blank (the count comes from the data bytes per record): both learned from JAXA's
files, where the look-alike had followed the format description. `form_cphd(directory)` forms a stripmap
product (FBS, FBD, quad-pol).

Quad-pol products state the wrong chirp rate. PALSAR sent two chirps, 28 MHz sampled at 32 MHz and 14 MHz sampled at 16,
and the stated rate times the stated pulse length is that band in the FBS, FBD, WB1 and WB2 products looked at, to 4 parts in
10^8. The three quad-pol products looked at (of 2007, 2009 and 2011) state the rate of the 27 us pulse, 518.5 GHz/s, with
their own pulse length, 16 us: 8.3 MHz. Their echoes fill 14 MHz. In two of them the echoes compress sharpest at 14 MHz
over 16 us, 875 GHz/s, in all four channels (869 to 883); the third scene is too even to tell. Since 1.0.1 the reader takes that rate for such a product, with a `DataWarning`
that names both: it asks 1,024 lines spread over the product's first image file whether they fill the wider band, once for
all polarizations, and keeps the stated rate, with a warning, where they do not.

What was checked against JAXA's images: FBS, FBD and quad-pol against level 1.1 SLCs, by coherence block by block
(below), and FBS and FBD against corner reflectors; WB1 and WB2 against level 1.5 images, the terrain and, for WB1,
corner reflectors ([ScanSAR](#alos-palsar-scansar)). Quad-pol was compared on three scenes as the others were (exact
backprojection on the points of JAXA's grid, the range band unweighted). The coherence, the median of four blocks of
1024 by 1024 pixels, which on a swath this narrow cover almost the same range:

| scene | HH | HV | VH | VV |
|---|---|---|---|---|
| Ecuador, 2007-05-10 (ALPSRP068717150) | 0.972 | 0.957 | 0.969 | 0.962 |
| Alberta, 2009-05-05 (ALPSRP174631110) | 0.939 | 0.911 | 0.945 | 0.928 |
| Amazonia, 2011-04-03 (ALPSRP276427130) | 0.972 | 0.957 | 0.971 | 0.958 |

1.0.0 had 0.12 in HH, on the scenes of 2009 and 2011. The images lie 0.8 to 2.2 m from JAXA's in slant range, and JAXA's
lie 15 m from FastSAR's along the track, as in the other stripmap modes. No corner reflector was looked at in quad-pol.

Checks of 0.5.0, against JAXA's level 1.1 SLCs and Rosamond's corner reflectors, on an FBD scene
(ALPSRP237650680, 2010-07-11, ascending) and an FBS scene (ALPSRP170550680, 2009-04-07). JAXA's SLCs are in
Doppler-centroid geometry: a line holds the targets whose beam centroid (130.02 Hz less 0.0573 Hz per km of slant
range, in the leader's cross-track terms: 79 to 82 Hz here) passes at its time, not those at zero Doppler, and the
range band is unweighted. Formed by exact backprojection on the points of JAXA's grid, FastSAR's image agrees with
JAXA's in four 1024 by 1024 blocks across the swath at a block coherence of 0.945 to 0.953 (FBD HH), 0.878 to
0.928 (FBD HV) and 0.889 to 0.939 (FBS), 0.70 to 0.75 in the block at the far edge of the swath (median of the four
0.948, 0.888 and 0.900), and to 0.2 to 1.2 m in slant range. Along the track JAXA's images lie 15 to 18 m from
FastSAR's. FastSAR places the thirteen reflectors that face the pass within 0.2 m of their survey along the track in
both scenes. In slant range it places them +0.5 m (FBD) and -5.3 m (FBS) from the survey, as JAXA's images do to 0.5 m;
the L-band ionosphere of the two dates (2.7 and 2.8 m one way, CODE's maps) is not removed. The FBS mode's ranges are
thus about 8 m short once the ionosphere is accounted for, in JAXA's product and FastSAR's alike, an instrument delay
that neither processor removes. Until 0.5.0 the reader timed each echo one pulse interval early, which put the
reflectors 3.0 m behind their place along the track.

Along the track the reflectors' place depends on the scene's date more than on the processing. On the seven FBD and
FBS scenes of Rosamond checked so far, the median of the reflectors facing the pass lay from -0.26 to +2.15 m from
the survey (HH): +2.02 m on ALPSRP083320680 (FBD, 2007-08-18), +0.66 m on ALPSRP111180690 (FBS, 2008-02-25), -0.11 m
on ALPSRP170550680 (FBS, 2009-04-07), -0.26 m on ALPSRP183970680 (FBD, 2009-07-08), +2.15 m on ALPSRP191700690 (FBS,
2009-08-30), +0.71 m on ALPSRP230940680 (FBD, 2010-05-26) and +0.13 m on ALPSRP237650680 (FBD, 2010-07-11). 0.5.0's
reader gives the same +2.15 m on ALPSRP191700690, so the offset is not FastSAR's processing. PALSAR stripmap images
are accurate along the track to about 2.5 m of the survey across the mission.

Interference at the carrier. Transmitters on the ground share PALSAR's band, and in some scenes a band of noise 0.1 to
0.5 MHz wide stands at the carrier, 1270 MHz. All nine products of southern California looked at, of 2007 to 2010, have
it: 8 dB over the echoes' spectrum in HH and 10 dB in HV on ALPSRP237650680 (FBD), 9 dB on ALPSRP170550680 (FBS), 2 to 7
dB in the beams of three WB1 scenes. Of thirteen products of other places one has it: a quad-pol scene of northern
Alberta (ALPSRP174631110, 55.5 N, 115.8 W, 2009-05-05), in a part of its lines, where it reaches 4 to 6 dB in every
channel; over the whole scene that is 2 dB in HV, where the warning comes, and 0.4 to 1.1 dB in the others. The other
twelve do not have it, within 1 dB: Colombia, central Australia and the coast of Ecuador (2007), the coast of Peru, the
Sahara, Siberia and Tanzania (2008), Madagascar (2009), Texas (2010) and Amazonia (three products, 2010 and 2011).
JAXA's products leave the band out; FastSAR keeps the samples as they are, as 0.5.0 did, and a `DataWarning` says when
the band stands over the echoes.

The noise has about the same level whatever the ground returns, so it makes weakly scattering ground too bright. On a
scene of weak backscatter (ALPSRP241880680, FBD, 2010-08-09) `form_cphd`'s default HV image is 3.2 dB too bright in the
median of blocks of 1.3 by 2.6 km and 5 dB at most (HH: 1.4 and 3.2 dB); on ALPSRP083320680, of ordinary backscatter,
0.7 and 3.9 dB (HH: 0.5 and 2.5 dB). It does not touch the geometry or the focus. The median block coherence with
JAXA's level 1.1 SLC over four blocks follows the backscatter: 0.951 (HH) and 0.894 (HV) on ALPSRP083320680 (FBD,
2007-08-18), 0.910 on ALPSRP191700690 (FBS, 2009-08-30), 0.827 and 0.664 on ALPSRP241880680, and 0.845 and 0.661 on
ALPSRP255300680 (FBD, 2010-11-09).

`carrier_notch=True` sets the frequencies within 0.15 MHz of the carrier to zero, 2% of FBD's band:

<!-- snippet: palsar -->
```python
out = fastsar.form_cphd('ALPSRP241880680-L1.0', reader_options=dict(carrier_notch=True))
scene = fastsar.form_scansar('ALPSRS210882900-L1.0', carrier_notch=True)
```

It raises the median coherence with JAXA's image on ALPSRP241880680 from 0.827 to 0.933 in HH and from 0.664 to 0.823
in HV, and on ALPSRP089300690 (FBD, 2007-09-28) from 0.753 to 0.944 in HH and from 0.546 to 0.728 in HV. The cut takes
out what stands at the carrier and nothing else. That last scene's HV samples also hold pulsed interference about 5 MHz
above and 6 MHz below the carrier; it stays in FastSAR's image, and JAXA's has less of it. Elsewhere in the band the
two images agree at 0.98 to 0.99. The cut's price is a hole in the band where the default window weighs most. On 13
corner reflectors at Rosamond the nearest sidelobes rose by 2.5 dB in the median (FBD: from -25.8 to -23.3 dB; FBS:
from -26.8 to -24.3 dB), the peaks fell by 0.3 dB (FBD) and 0.1 dB (FBS), and ground without interference comes out 0.2
dB darker. Leave it off where points matter, and where no warning comes.

The ends of the lines. Each line states how many of its samples are pixels. In stripmap products the first samples past
that count (8 in FBD, 16 in FBS, up to 10 in quad-pol) still hold echo and are kept; what follows them, in FBD and FBS
lines and in some quad-pol products, is filling, I = Q = 0. Through 0.5.0 the filling was taken for echo, and with the bias removed it became a constant at
the end of every line. Images change by it only at the far edge: over most of the swath it lay 50 dB or more under the
signal, but in the last 500 m of slant range it came up to the signal or, over dark ground, 3 to 5 dB over it, a bright
strip along the edge. It is now left out. The reader takes for it the run of zeros up to the line's end that all lines of the
product have (34 samples in FBD, 24 in FBS, 4 in the quad-pol scene of Alberta and none in the two others). An echo that clips to I = Q = 0 in both channels stays
echo; 1.0.0 left it out past the count, in up to 88 of some 35,000 pulses of the scenes checked.

The small difference between 1.0 and 0.5.0 (0.005 in HH) comes from where the image falls on JAXA's grid, not from its
focus. 1.0 places the first sample 0.33 m farther than the whole meters the file states (the data window's position,
`raw.palsar_first_range`), and with 0.5.0's first-sample range it gives 0.5.0's value in every block of
ALPSRP255300680.

### ALOS PALSAR ScanSAR

A wide-swath product (WB1, WB2) holds the lines of all its beams in one image file, in the order they were
recorded: a burst of a few hundred lines of one beam, then the next beam's, each beam with its own PRF, receive
window and sample count. The 2008 development scene cycles five beams in bursts of 247 to 356 lines at 1672 to
2370 Hz, 357 bursts in 57 s. Each line's prefix names its beam (the scan number, bytes 61 to 64), its pixel count
and its PRF; the records are as long as the longest line and shorter lines are followed by fill.

The radar changes beam and PRF from one line to the next, and a line records the echo of the pulse sent about 5 ms
(8 to 12 pulse intervals) earlier. The first lines of a burst therefore hold echoes of the previous beam's pulses,
received through the new beam: on the real file the power of a line steps up where the burst's own echoes begin,
by 14 dB in the nearest beam and 1 to 3 dB in the farthest. `rank =
floor(2 r PRF / c)` lines are left out at the start of each burst (`io.palsar_bursts` lists every burst with its
`valid` lines), and `io.read_palsar(path, burst=k)` returns the rest as a collection with one scene reference
point, which `fastsar.backproject` forms on any points.

`fastsar.form_scansar(path, spacing=50.0)` forms the scene. A burst lasts 0.15 s, an aperture of about 1 km that
resolves 100 m along track over the 20 km the azimuth beam covers, so each burst is formed by exact backprojection
directly on the output map grid: the pixels whose slant range lies in the burst's window and whose look direction
lies within `azimuth_fraction` of the band the PRF samples, at the height given (the ellipsoid, a constant, or a
DEM, on which the image is terrain corrected without a resampling step). A ground point is seen by three to six
bursts of a beam through different parts of the azimuth pattern; the beam's estimate is the sum of the bursts'
powers over the sum of the pattern's gains, sinc^4 for PALSAR's 8.9 m antenna, which leaves no scalloping at the
burst period. The chirp is split into `range_looks` sub-bands (four by default: 43 m of slant range) whose powers
add. Each beam is divided by a range profile fitted to its own median power and the beams are leveled where they
overlap; this is an empirical flattening, and the result is not radiometrically calibrated.

Speed. Each burst's range looks are formed in one pass on the pixels of its footprint (the geometry of a pixel
and a pulse shared by the looks, the receiver moved to each pixel's echo time), the range profiles stay on the
device, the map's positions are computed once per scene, and the next bursts are read while one forms. On a GPU
the map's rows are computed while the bursts form (the interpolation and the conversion to ECF on the device; the
height function, which may be any Python function, on the host), and the beams are combined on the device. The
2008 WB1 scene ALPSRS104252900 (357 bursts, 9,374 by 8,796 pixels at 50 m on the Copernicus 90 m DEM) took 16.7 s
with `backend='cuda'` on one workstation GPU (an RTX PRO 6000 Blackwell) with the host held to four cores, where
the 0.5.0 candidate took 33.6 s (7.8 s of it for the map's positions and 13.1 s for the combination). It took
141 s on 16 CPU threads of the same machine while other jobs ran, and 88 s on the 16 threads of a
c4d-highmem-16; 0.4.x took 15 minutes on the CPU, and longer on an L4 GPU than on 16 CPU threads. The backends
agree to -80 dB. JAX compiles a handful of programs per scene (one per beam's profile shape and one per padded
pulse count), however many bursts it has. On a TPU the JAX program took 918 s (a v6e-1), so the TPU is refused
for 1.0 ([platforms.md](platforms.md)).

Accuracy. Against surveyed corner reflectors at Rosamond (JPL's array; the ten 2.4 m trihedrals that face
descending passes) in three WB1 scenes of 2007, 2008 and 2010, imaged at 5 m with one range look: along the track
+3.8, -1.1 and -1.6 m in the median (the 2007 scene's reflectors stand only 8 to 12 dB over their surroundings),
across the track +9.8, +8.5 and +6.6 m farther from the radar (beams 1, 2 and 2; the spread between reflectors 0.6
to 1.4 m). In slant range that is 3.2 to 4.2 m, of which the L-band ionosphere of each date (CODE's global maps)
accounts for 2.9 to 3.2 m: FastSAR does not model the ionosphere, so a PALSAR image lies about 3 m of slant range
(7 to 10 m of ground range) too far from the radar, and within 1.2 m once the ionosphere is removed. Until 0.5.0
the reader timed each echo one pulse interval early, which put PALSAR images about 3 m behind their place along
the track (`io.read_palsar` below). Against the terrain (512-pixel tiles of the mosaic formed on the DEM, correlated
with an image simulated from the DEM) the 2008 scene lies +2.1 m along the track and +12.5 m across it in the
median of 130 tiles: +28, +16, +9, +7 and 0 m in beams 1 to 5 against a reference that shades each pixel by its
local incidence, and +17, +6.5, +6.7, +5.9 and -1.8 m against one that models layover and foreshortening (beams 2
to 4 then match the ionosphere within 1 m; the steep near-range relief of beam 1 still biases the reference). The two
WB1 scenes held out for 0.4.0 lie +1.0 and 0.0 m along and +9.3 and +11.5 m across the track (+17.3 and +23.2 m in
the nearest beam) from the shaded terrain. FastSAR's PALSAR ScanSAR mosaics therefore lie within 15 m along and 35 m
across the track of the terrain in the median of each beam at 50 m pixels (the limits of that check are below), and
within 10 m of surveyed reflectors.
The beams agree with each other. Formed apart on one 10 m grid, each beam lies within 0.4 m along and 0.25 m across
the track of the next where their swaths overlap, on the 2008 scene and a 2009 one (551 to 2,313 tiles a pair), and
within 0.4 m along and 0.16 m across on a WB2 scene (ALPSRS054783450). Up to 0.5.0 the reader placed each beam's
first sample by the slant range that JAXA's records give in whole meters, which put pairs up to 1.04 m apart across
the track (that WB2 scene's beams 2 and 3); it now takes the window position, given in whole nanoseconds. Ground
seen by beam 5 of one pass and by beams 2 or 3 of another lies within 1.1 m along the track in both mosaics. The
terrain check reads the farthest beam 4 to 15 m along the track on three scenes. That
offset is the simulated references': it comes from that beam's few tiles of low relief, where the radar image
shows land cover that an image simulated from the DEM does not.
Against JAXA's level 1.5 images (zero height) they lie 41 m west and 25 to 31 m south in the median, the
along-track part running from +75 m to -25 m across the 2008 swath; JAXA gives 70 m rms for the geometric accuracy
of its ScanSAR products. The azimuth pattern model fits the looks to 0.2 to 0.6 dB in every beam.

Two limits of the terrain check, from the WB1 and WB2 scenes held out for 0.5.0. Over steep relief the shaded
reference biases the across-track check: on ALPSRS103522900 (2008) beam 1 lies +45.6 m across the track against the
shaded terrain and +20.9 m against the reference that models layover, while the scene's Rosamond reflectors (in
beam 4) lie +2.3 m along and +5.0 m across the track, about the ionosphere's share. Over flat ground the terrain
check has little to hold on to: on a WB2 scene of Amazon forest and rivers (ALPSRS056383650, 2.1 S, 64.0 W) only
21 tiles correlate with the terrain, where the other WB2 scene held out (ALPSRS054783450) gave 122. JAXA's level
1.5 image still serves there: 51 of its tiles show texture, and all 51 correlate with the mosaic, 84 m east and
462 m north of it in the median, as JAXA's WB2 geocoding lies on the other WB2 scenes (below; 173 of 173 textured
tiles on ALPSRS054783450, 75 m east and 447 m north).

WB2. The 28 MHz ScanSAR mode reads and forms the same way (five beams in bursts of 480 to 698 lines, sampled at
32 MHz). Two WB2 scenes were checked: ALPSRS218884000 (2010, mostly sea off southern Peru) and ALPSRS055654050
(2007, the Altiplano). On the land scene the mosaic formed on the DEM lies -11 m east and +7 m north of the terrain
in the median of 116 tiles (every beam within 30 m). JAXA's level 1.5 images of both scenes agree with the mosaics
in content (151 and 189 tiles correlate) but lie 390 to 560 m along the track from them and from the terrain,
growing from the nearest beam to the farthest the same way on both scenes: far beyond the 70 m rms JAXA gives for
its ScanSAR products, so their geocoding, not FastSAR's, is off. The mosaics' along-track banding over sea is 0.1
dB rms (the pattern normalization's noise), as with WB1.

## ERS-1 and ERS-2 raw (CEOS)

Experimental. In the 0.4.0 release checks a frame of the Canadian station that played no part in the reader's
development failed to read; the reader now reads that layout (below), but no fresh frame of that station has
confirmed it. In the 0.4.1 checks seven ASF frames of 2008 to 2011 that played no part in the reader's development
read and formed; they found the two changes of 0.4.1 below (the chirp rate, the Doppler warning), which no fresh
frame has confirmed yet.

`io.read_ers` reads the raw signal product of the two ERS radars in CEOS format: the data file and its leader as
ESA's processing facilities wrote them (`DAT_01.001`, `LEA_01.001`; ERS SAR.RAW CCT and EXABYTE format
specifications, ER-IS-EPO-GS-5902.1), as ASF's level 0 frames carry them (`.raw`, `.ldr`) and as the Canadian
station (CCRS, Gatineau) wrote them (`.dat`, `.ldr`). ESA's and ASF's differ in details a reader has to tolerate
(the record type code, the prefix length the descriptor declares, a leader without chirp coefficients,
left-justified numbers); their 11644-byte signal records are the same: 5616 samples of 5-bit I and Q after a
412-byte prefix whose auxiliary bytes hold the image format counter, the sampling window start time and pulse
repetition interval codes, and the on-board time counter. CCRS's records are 12060 bytes, the auxiliary bytes ten
bytes earlier and 416 bytes of zero suffix after the samples; the reader takes the layout from the file's
descriptor and finds the auxiliary bytes by their fixed code. CCRS's leader rounds the sampling rate to 18.96 MHz
(the reader uses the instrument's 18.962468 MHz, which the window codes count in) and holds a single state vector.

The format counter numbers the pulses, so the lines go onto a uniform pulse train and the lines a file lacks stay
zero (the 1999 development scene lacks two). A change of the window start code moves a line within a window
opened from the earliest start. The echo of a line is of the pulse sent nine intervals before it, and its first
sample lies 9 PRI + start - 6.622 us after that pulse (Mohr and Madsen 2001), in units of four sample periods,
210.943 ns. The on-board counter ticks every 1/256 s and is latched into the lines every fourth pulse interval;
the first line's time is the latest that no line's counter contradicts, converted by the leader's satellite clock
pair. A line is stamped when its window is sampled: with the pulse placed one echo delay earlier, the middle of
the first echo's travel falls on the zero-Doppler time of the first line in ESA's leader to 0.1 ms.

The range replica is a linear FM chirp over the leader's pulse length at 4.18988e11 Hz/s (`chirp_rate=` sets
another). ESA's leaders annotate 4.17788e11 Hz/s and ASF's leave the chirp out; on seven ERS-2 frames (ESA's of
1999, ASF's of 2008 to 2011) the isolated points come out 4 to 9% narrower in range and 0.1 to 0.4 dB brighter at
4.19e11 than at 4.17788e11 (15.55 MHz over 37.12 us is 4.189e11).

The reference points are placed at the beam center, whose Doppler centroid the reader estimates from the echoes
within half a PRF of zero. That holds for the yaw-steered years. ERS-2 was piloted on one gyroscope from February
2000 and on none from 2001, and its centroid then often lies a PRF or more from zero: on seven frames of 2008 to
2011 over Alaska it lay 1.1 to 2.5 kHz from zero, one PRF from the reader's estimate, every time. For such data
the caller gives the centroid with its ambiguity (`doppler=`); at the wrong ambiguity the image forms some 5.7 km
along the track from its place and blurred, and `doppler='auto'` on ERS-2 data from February 2000 on warns. The orbit is
the leader's five state vectors in ESA's and ASF's products, which are a restituted or predicted orbit; `orbit=` takes
better ones. CCRS's leader holds one vector, at the ascending node 40 minutes before the frame (labelled inertial, but
Earth-fixed by its speed, without the time interval or hour angle the format provides for): the reader integrates the
orbit from it (central gravity and J2) and warns that the result is only as good as that vector.

Checks. An ERS-2 frame over the Mojave (orbit 23027, frame 2907, 1999; ESA's flavor) was formed over a 30 km
square, geocoded on the Copernicus 30 m DEM, and correlated in 45 tiles against an image simulated from the DEM:
the FastSAR image lies 12 m ahead along the track and 13 m toward the radar (5 m of slant range), with a spread of
6 to 7 m between tiles. The second pass of the same frame (orbit 23528, 1999-10-20) is CCRS's: its leader's
vector, integrated, lies 420 m along the track and 250 m below the DEOS precise orbit (DGM-E04), and the image
0.3 km along and 0.7 km across the track from the terrain. Formed with the DEOS orbit (`orbit=`), the image lies
36 m behind along the track and 18 m toward the radar in 49 tiles, where orbit 23027 with the same orbit lies
15 m ahead and 13 m toward the radar. The 51 m between the two passes is 7.6 ms; both are timed the same way from
the on-board counter and differ only in their leaders' satellite clock pairs, so the difference lies between ESA's
and CCRS's clock pairs, and one CCRS frame does not establish CCRS's convention (`time_bias=` shifts the times). A
2011 ERS-2 frame in ASF's flavor reads and gives an image with a sharp coastline, but the terrain check found at
most three usable tiles in a 30 km square, at the estimated Doppler centroid and one PRF to either side of it
(ERS-2 flew without gyroscopes by then). Since October 2026 ASF serves ERS and RADARSAT-1 data on request only; the
development scenes are the openly posted ones (GMTSAR's example, MathWorks' example).

For the 0.4.1 checks ASF supplied seven ERS-2 frames of 2008 to 2011 on request, all from its Alaska station (its
ERS archive is mostly Fairbanks and McMurdo downlinks): three over the Delta Junction reflector array, two over the
Alaska Range, two over the Wrangell Mountains, with a rule for them fixed before any was opened (FastSAR 0.4.0).
Every frame read, in ASF's layout, with 28,621 to 28,699 lines, a gap of two lines in one and a change of the
sampling window in another. On every frame the Doppler centroid lay 1.1 to 2.5 kHz from zero, one PRF from the
reader's estimate; formed at the centroid with its ambiguity resolved (`doppler=`), the terrain check found 17 to
72 tiles per frame, and the images lie 9.8 to 29.6 m behind the terrain along the track (median 20.4 m) and 11.8 to
17.3 m toward the radar on five frames (4.6 to 6.8 m of slant range, as on ESA's 1999 frame), with +24.9 and
-31.7 m on the other two. At the reader's own estimate one frame gave 1 tile where the resolved centroid gave 72.
Points of opportunity on the four frames away from Delta Junction were 1.10 to 1.36 times the theoretical width
across the track at 0.4.0's chirp rate; five of the held-out frames, ASF's development frame and ESA's 1999 frame
all compress 4 to 9% narrower at 4.19e11 Hz/s, the rate 0.4.1 takes. No reflector stood out at Delta Junction (16
or 17 listed inside each frame; the brightest pixel of each patch 10.8 to 19.6 dB over its median, where a 2.5 m
trihedral facing the radar would stand some 30 dB over it), so reflector geolocation is not measured. ASF's leaders give
line times that scatter by about 2 ms against the lines' own pulse interval. The two changes are to be confirmed on
frames not yet seen. ERS data: ESA 1999 and 2011, ASF 2008 to 2011.

## RADARSAT-1 raw (CEOS)

FastSAR 1.0 does not read RADARSAT-1 raw data: the reader (`io.read_radarsat1` in 0.4 and 0.5) has never read a real
frame, so it left the public API at 1.0.0 and `io.read_collection` (and so `form_cphd`) refuses a RADARSAT-1 product
with a `ValueError`. It stays in the package as an internal reader, described here for the record. It reads the raw
signal product of RADARSAT-1 (RADARSAT-1 Data Products Specifications, RSI-GS-026, section 4.2) for the single-beam
modes. The leader of a raw product says little; each line carries 50 bytes of auxiliary data after its prefix, and the
reader takes the radar's state from them: the beam, the ADC rate (the master oscillator over 4, 7 or 10), the PRF and
receive window codes in units of six sample periods, the time stamp, the receiver's attenuation and whether the line
carries the pulse replica. Every eighth line does, ahead of its echo, and its record is longer by the replica, so the
reader walks the records by their own length fields. Samples are 4-bit two's complement I and Q, one per byte.

The lines are scaled by their attenuation, placed on the pulse train their time stamps give (missing lines stay
zero), and range compressed with a linear FM pulse of the nominal 42 us whose rate is fitted to the file's
replicas. The fit searches for the rate that turns the replica into a tone; the second difference of the phase is
too noisy at 4 bits. The pulse length stays nominal because the range delay (4.04 us, ASF's calibration) was
measured with it, and a reference shorter by dT moves every echo by dT/2. The number of pulse intervals an echo
spans is chosen so that mid swath falls nearest the beam's nominal incidence angle from the orbit's height.
RADARSAT-1 is not yaw steered, and its Doppler centroid is several kHz: the fraction of the PRF comes from the
echoes and the number of PRFs from the geometry of a beam perpendicular to the inertial velocity. State vectors
in an inertial frame are turned by the leader's hour angle; where they are minutes apart, as in the Canadian
products, the orbit is integrated from the nearest vector under central gravity and J2, since interpolation across
8 minutes is kilometers off.

This reader has not been run on a real file. No RADARSAT-1 raw scene is posted openly: ASF's archive is request
only since October 2026, and the Canadian archive (EODMS) produces CEOS raw products on demand for account holders.
The look-alike in the tests follows the format documents and the two public readers (ASF's MapReady, the
programs of Cumming and Wong's CD), which disagree on a few points the X-band interface document would settle
(the attenuation code above 31, the microsecond field, the pulse intervals of beam F3). The time stamp is taken
as the time the line's window was sampled, as ERS's proved to be; that and the delay are unverified here. ScanSAR
products are refused.

## Sentinel-1 Level-0

`io.read_sentinel1` reads a Level-0 product's measurement file: the space packets are parsed (`fastsar.sentinel1`:
datation, radar configuration, the SES and SAS messages, the sample count), the echo packets' user data decoded
(FDBAQ with the five Huffman trees and the reconstruction tables of the packet protocol, BAQ, or bypass) by a C++
decoder that was checked bit for bit against a public decoder on a real S1 stripmap file, and each echo range
compressed with the replica the headers describe (start frequency, ramp rate, length). The antenna positions come from
the position and velocity records sub-commutated in the packets, interpolated at the transmit time of each echo. A
packet's time stamp is latched 1.439 µs before the rising edge of the packet's own transmit pulse (ESA's Level 1
Detailed Algorithm Definition, 9.23.2), and the echo is of the pulse sent RANK intervals before that one, so the
transmit time is the stamp plus the latch offset less RANK times the PRI; sample 0 of the window lies RANK times the
PRI plus SWST plus the decimation filter's suppressed transient after that pulse, less the instrument's internal time
delay. ESA's processor takes the stamp as the receive time of the window's first sample unless its instrument timing
correction is applied (9.23.1, 9.23.2; not applied by default), so the azimuth times annotated in a Level-1 product
lie SWST plus the latch offset, about 123 µs or 0.8 m of track, before the physical ones; Schmidt et al. (2018) found
an azimuth bias of about 2 m in Level-1 stripmap products of that era and 0.15 m when they processed the Level-0 data
themselves. The reader keeps the physical convention. On the 2014 San Francisco stripmap datatake (60,510 echo
packets of 25,756 samples) the decoder runs at 93 million samples per second on one core; 1,500 pulses read in
1.0 s, and `form_cphd` reads and forms them on a 6 by 20 km grid in 9.9 s on 8 cores. Stripmap (S1 to S6) and wave
products are read whole
(wave reads are experimental and warn: neither ASF nor the Copernicus Data Space distributes wave Level-0 data,
so none has been compared with ESA's WV SLC; a wave file's imagettes of the swath read come as one collection,
and `pulses=` picks one);
an IW or EW product is read one burst at a time (`burst=`, `io.sentinel1_bursts`) and formed by
`fastsar.form_sentinel1` ([sentinel1.md](sentinel1.md)).

The internal time delay (about 0.43 µs two way, 65 m in range) is what ESA's processor estimates from the
calibration packets of each datatake and annotates in Level-1 products as `internalTimeDelay`.
`sentinel1.internal_delay` makes the same estimate from the Level-0 file, as ESA's processor does (Level 1 Detailed
Algorithm Definition, 4.2.1.4): it reconstructs the replica from the calibration pulses (each type's pulses averaged
and their spectra combined with the replica's signs, tx, rx and ta less epdn and apdn; tx and rx less epdn on
Sentinel-1C and 1D), correlates it once with the nominal chirp, and places the peak on a grid 8 times finer than the
samples. On 16 IW and EW products of Sentinel-1A, 1C and 1D it gives ESA's annotated delay to 0.06 ns.
`read_sentinel1(internal_delay=)` takes a value in seconds instead, 0 for none, or an ESA SLC annotation file for
ESA's value. In every mode the reader also takes out ESA's SWST bias of the mission and adds a range calibration
found against surveyed corner reflectors (`sentinel1.echo_delay_correction`, [sentinel1.md](sentinel1.md));
stripmap takes them since 1.0, IW and EW bursts since 0.4.0. The packets' position records agree with ESA's precise
orbit to 1.5 m rms (2.5 m at most) on the 2014 San Francisco stripmap datatake; `read_sentinel1(orbit=)` takes an ESA
orbit file (AUX_POEORB or AUX_RESORB, `sentinel1.orbit_from_file`) or state vectors instead. The standard atmosphere's
delay is removed by default (`troposphere=False` keeps it, as ESA's products do).

Checked against ESA's SLC of the same datatake in the SLC's own coordinates (each SLC pixel's zero-Doppler time and
slant range mapped to a ground point through ESA's annotation, our image formed on those points by exact
backprojection, the two amplitude images cross-correlated): on two 1024 by 1024 patches at 23 and 25 degrees of
incidence of the 2014 San Francisco datatake, 1.0's image lies +1.00 and +1.16 m from ESA's in slant range and 1.3
and 1.4 m behind it along track with ESA's precise orbit. ESA made that SLC (IPF 2.36) without taking out the SWST
bias. 0.5.0, which did not take the bias out of stripmap either, lay -0.03 and -0.06 m from it; 1.0 lies farther by
the bias less the range calibration (7.26 ns, 1.09 m). ESA's later processing takes the bias out of stripmap as
well. On an S2 datatake of 2019-03-23 off French Guiana (IPF 2.91), 1.0's image lies -0.09 m from ESA's SLC in slant
range on both patches checked, where 0.5.0's lay -1.44 m. FastSAR's stripmap range thus follows ESA's current
instrument timing, about 1.1 m from SLCs that ESA processed without the bias, such as 2014's. The replica's
internal-delay estimate gives ESA's annotated value on both datatakes (433.2 against 433.16 ns, and 444.6 against
444.57 ns). 0.3.1's estimate, 3.5 ns shorter, put the 2014 image 0.52 m farther, and nothing else in the reader
moved it. The 1.3 to 1.5 m along the track is ESA's azimuth-time convention described above. ESA's GRD, compared
the same way through its slant-to-ground polynomials, agreed with 0.5.0's image to 2.0 m in slant range and 6.7 m
along track at its 10 m posting. That SLC's annotated state vectors lie 450 m from the precise orbit (50 ms
along track); the comparison maps through the annotation and removes the annotated orbit's departure from the
precise one, and a check that geocodes against such a product must do the same.
