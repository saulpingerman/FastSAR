# Products: interferometry, geolocation and output

Methods and test results; the calls are in [processing-chain.md](processing-chain.md).

## Interferometry and change detection

Two passes formed onto one grid are coregistered as far as their geometry is known, and a scatterer on the grid
surface then has zero interferometric phase. No flat-earth phase needs removing, and the remaining phase measures the
height above the grid surface. With simulated tracks the geometry is exact. Real repeat collections are placed by
their orbit and timing knowledge, which left six small-satellite spotlights 9 to 22 m apart on one grid: they need one
translation each first, and a pair is coherent only inside the critical baseline ([stack.md](stack.md)). `pauli` gives
double-bounce, volume and surface powers. Test results (`tests/test_insar.py`, X-band clutter at 5 km):

- change detection: median coherence 0.981 on unchanged ground (true value 0.98) and 0.275 inside disturbed areas
  and a vehicle track (7 by 7 windows)
- passes 3.5 m apart vertically (height of ambiguity 22.3 m), a 6 m block on flat ground, formed onto the ground
  plane: the phase converts to 5.98 m on the block (at its layover position) and 0.00 m on flat ground (coherence
  0.999); formed by exact backprojection onto the terrain, median phase 0.008 rad on the block and 0.003 rad on
  flat ground

## Geolocation and terrain correction

A point off the image plane appears where the plane has its range and Doppler cone angle at the aperture center.
`project` solves the two conditions in closed form; under this model the terrain correction has no approximation
error. It also holds for moving-beam mosaics on a straight track, and on an orbit while the track over the image is
close to a line. The aperture is that of the pulses formed (`form_cphd(aperture=)`), as in the SICD written from the
same product. There is one center of aperture for the whole image. Over a strip or a sliding spotlight each ground
point has its own, so points off the image plane near the ends of a collection of 16 to 19 s are placed 0.5 to 0.9 m
off along the track per 100 m of height.

`geolocate` inverts the model by Newton iteration, and follows points that need more steps until they are on the
surface to 2 mm. Where no point of the surface appears at a pixel (no height in the DEM, a height out of reach, the
face of a vertical step) it returns NaN, with a warning that counts them. `geocode_image` projects every map pixel
center into the image and samples there, NaN outside; give it `looks=(la, lr)` for data of many looks, since the shape
alone may leave them open. DEM heights are often above the geoid (Copernicus DEM: EGM2008); `read_dem`'s `offset`
converts them to ellipsoid heights.

Test results:

- `tests/test_products.py`: targets 0 to 30 m above the image plane appear within 0.5 cm of their projection, with
  layover up to 21 m.
- `tests/test_chain.py` (X-band spotlight at 6 km written as CPHD, targets on terrain up to 9.6 m off the grid
  plane, 0.4 m pixels): peaks lie 0.4 cm from `locate`'s prediction; geolocated on the DEM they lie 0.4 cm from the
  truth, against up to 6.7 m of layover; round trips agree to 1e-8 pixels; UTM and latitude/longitude GeoTIFFs place
  each target to 1e-4 pixels, amplitude peaks within 0.16 m; a stripmap mosaic geolocates to 0.4 cm.
- `tests/test_chain.py`, `form_cphd(..., autofocus=True)` on a quadratic plus cubic phase error (8 and 4 rad at
  the two aperture ends): peaks rise from 0.63 to 0.999 of the focused ones, residual 0.034 rad rms.

Real-data geolocation is in [real-data.md](real-data.md#geolocation).

## Amplitude and radiometric calibration

Images are not normalized. A scatterer of sample amplitude a peaks at a times the window sum (a Np K for the mean-1
Taylor windows; 0.996 Np K measured in `tests/test_chain.py`), whichever algorithm forms the image and on whatever grid
(polar format, exact and factorized backprojection to 0.2%, `tests/test_pfa_paths.py`). The exception is polar format
with `pfa_support='inscribed'`, which forms only the band that every pulse reaches: its peaks are lower by the band left
out, 0.6% at broadside and 2 to 11% at 10 to 45 degrees of squint in simulations of 0.5 m resolution. Noise of power s^2 per sample
gives s^2 times the sum of the squared window. The pixels are therefore in the units of the phase history.

A CPHD file can tie those units to RCS: `PTRef` is the per-sample power of a 1 m^2 target at the scene reference
point, and `PNRef` the noise power. Where a file states `PTRef` (Umbra's do, Capella's do not), `process_cphd`
writes the SICD `Radiometric` block of a spotlight product: the noise level and the polynomials that turn pixel
power into RCS, sigma zero, beta zero and gamma zero
([product-options.md](product-options.md#radiometric-calibration) has the definitions and what was measured).
The polynomials follow the antenna pattern only where the data confirm how it is pointed: the beam's footprint
in the phase history must lie within 0.4 of a half-power radius of the pattern as the file points it, or with
each boresight on its scene reference point. A collection whose footprint fits neither gets constant factors, and
no quality area beyond the tasked one ([the check](product-options.md#the-antenna-patterns-pointing)).
Without `PTRef` there is no block, and beta0 or sigma0 need the vendor's constant. `form_cphd` and `write_sicd`
alone do not calibrate.

## SICD output

`write_sicd(path, out)` builds the metadata with `sicd_meta`: a PLANE grid on the ground plane (`form_cphd`'s
images, and the default SICD of `process_cphd`) or, for a slant-plane product of `process_cphd(plane='slant')`,
the slant plane; rows along range away from the radar and columns so that
row x column points up (the view from above, for either look side); `AzAutofocus` GLOBAL or SV when autofocus
ran; the aperture position as a polynomial in time and one center-of-aperture time, so
SICD's projection is the model of `geolocate`. Impulse response parameters are nominal. A `Radiometric` block is
written for a product that carries a calibration (`out['radiometric']`, which `process_cphd` sets where the CPHD
file supports it); a `form_cphd` output has none. The file is written by FastSAR's own NITF writer (no SAR-format
library is needed), and `tests/` read it back
with sarpy and sarkit. ImageFormAlgo is OTHER, which sarpy's `is_valid` rejects; sarkit's consistency check passes. In
`tests/test_chain.py` the round trip keeps every pixel, and sarpy's projection of the peaks agrees with
`geolocate` to better than a micrometer.

`write_sicd(path, img, template)` writes an image formed on a vendor SICD's grid with what that SICD says of the
collection and the grid, ImageFormAlgo OTHER and Grid.Type PLANE. What it says of the vendor's own pixels is left out:
the `Radiometric` block (its factors do not hold for FastSAR's pixels; `radiometric=` takes a calibration of the
image, or `'template'` to keep the block), their weighting, valid area, processing steps and compensations. The place
of the spectrum (`DeltaKCOAPoly`) is written for backprojection's phase at the template's center of aperture: where
the image was made of other pulses than the vendor's, its column band lies 0.04 to 0.4 cycles per pixel from where the
file says. The impulse response widths and bands stay the template's, which hold for an image of the same pulses and
band under the same weighting. An RGZERO template keeps its grid type, for an image backprojected onto
`io.sicd_points`; an image formed on a polar-format template's points in that way, not on its plane, is up to 6 m from
where PLANE puts its corners. A round trip of the Umbra Panama SICD keeps every pixel. As with
`write_sicd(path, out)`, sarpy 2.1's `is_valid` rejects ImageFormAlgo OTHER. The projection matches the vendor's at
the center and differs by up to about 6 m at the corners. There the vendor's polar-format image carries a distortion
that its own projection model includes.
