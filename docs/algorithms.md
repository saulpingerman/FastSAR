# Spotlight image formation

## Factorized backprojection

`form_image` puts pixel (i, j) at `(i - nx/2) spx e1 + (j - ny/2) spy e2` relative to the scene reference point
and applies a Taylor window (-35 dB, nbar 4) unless `window=False`. It plans and compiles on every call, an
`ImageFormer` once per antenna path; on JAX and TPU, equal plans share one program.

The image is divided recursively into tiles (three levels by default). At each level the phase history of a parent
tile is re-referenced to each child tile's center by a phase ramp, then low-pass filtered and decimated in frequency
and pulse index by a Kaiser-windowed sinc (70 dB design attenuation), whose passband, a fraction `pmax` of the
level's output band, sets how far it decimates (the default plan of each device:
[precision.md](precision.md#the-default-plan)). At the last level the range to each pixel is
linearized about the tile center, so each final T by T tile is a product of two matrices and a per-pixel quadratic
phase correction. 

The TPU kernels fuse rotation and decimation and run the final stage on the matrix units; the CUDA kernels use
shared-memory filters and run the final stage on the tensor cores (float16, and float32 as three bfloat16 products on
compute capability 8.0 and later). CUDA and C++ use float64 geometry at every level and their float32 images agree to
about -87 dB where both take the same history (on small grids CUDA gates it in range by default:
[precision.md](precision.md#the-backends-against-each-other)); the JAX program and the TPU kernels compute the last
level's geometry in float32.

### Tile size and range

The final stage models each tile with a plane wave plus an aperture-mean curvature term. The residual grows as the
square of the tile size and falls with range. With `T='auto'` the error of each tile size is predicted from the
geometry; the larger of 32 and 16 that meets `target_db` (default -40 dB) is used, with a warning when neither does
(`ImageFormer.predicted_error_db`). Spaceborne collections keep T=32 (16 on ARM CPUs, whose four-lane vectors make the
32-pixel final stage the slower one); CUDA float16 always uses 32. Test results
(`tests/test_accuracy.py`, 128 by 128 pixels of 0.5 m): at 1 km, T=16 gives -34.8 dB (T=32: -22.5 dB); at 4 km,
T=16 gives -47.0 dB (T=32: -35.7 dB); at 16 km, T=32 gives -47.7 dB. The prediction is within 1.3 dB of these. At
600 km both tile sizes give about -63 dB, set by errors other than the tile model.

## Exact backprojection

`ExactFormer` forms an exact backprojection on the `form_image` grid. The window, the pixel tiles with their centers,
and the range bins each pulse can reach depend only on the geometry and are computed when the former is built (from the
grid's nearest point to the antenna, by projection onto the plane, to its farthest corner). Each pixel's range is its
tile center's, in float64 once per tile and pulse, plus a third-order expansion in its offset `d` from the center: with
`u` the unit vector from the antenna to the center, `r` their distance, `du = d.u` and `D2 = |d|^2 - du^2`,
`|w + d| - |w| = du + D2 / (2 r) - du D2 / (2 r^2)`; no division or square root is evaluated per pixel. The next term is
at most `h^4 / (8 r^3)` for a tile of half-diagonal `h`. Each former takes the largest tile (32 by 32 down to 4 by 4
pixels on the CPU, 8 by 8 on CUDA) whose bound `h^4 / (2 r^3)`, with `r` the smallest pixel-to-antenna distance, stays
below 3e-4 rad of phase at the highest frequency, and warns when none does. Orbital collections keep 32 by 32 tiles; at
X band with 1 m pixels, ranges of 1 to 2 km take 8 by 8 tiles. On simulated 128 by 128 pixel scenes (cubic at 4 times,
against a float64 backprojection at 64 times oversampling) the error was -67 to -68 dB from 0.5 to 20 km and at 600 km.
Range profiles are kept only over the reachable bins and read with cubic Lagrange interpolation at `upsample=8`
(default) or linear interpolation at `upsample=8`. On the Umbra Panama collection cubic interpolation measures -67.4 dB
against the float64 reference (that reference's own accuracy: against a 64 times float64 truth the regions are -77.5 to
-81.7 dB), and linear -56.9 dB (`tests/test_exact.py` checks -65 and -52 dB on simulated scenes at 20 and 600 km). The
CUDA and C++ kernels implement this; on TPU, `ExactFormer` runs `backproject`'s JAX program with linear interpolation,
at four times the cubic oversampling (`upsample=32` for the default 8; linear keeps its own).

`backproject` forms the image at any points, such as `plane_points(...)` on a DEM; `rcv` makes it bistatic (`ant` is
then the transmitter) and `ref` handles a moving reference point. Its cost is pulses times points. Each pulse is
range compressed by an FFT zero-padded `upsample` times (default 8) and read with linear interpolation. Ranges are
float64 at the centers of 256-point blocks and float32 within a block, so float32 kernels stay accurate at orbital
range. The CPU kernel works in float64; `backend='tpu'` runs the JAX program.

Test results (`tests/test_bp.py`, `upsample=16`, against float64): CPU -77 to -82 dB, JAX and CUDA -72 to -76 dB,
monostatic and bistatic, at 5 and 600 km; a moving reference point matches a fixed one to -60 dB. Against a 128x
reference at 4 km (`tests/test_accuracy.py`) the error falls by 12 dB per doubling of `upsample`: -38.7 dB at 2,
-62.8 dB at 8, -87.7 dB at 32.

## Polar format

`algorithm='pfa'` resamples the data onto a rectangular wavenumber grid and applies a 2-D FFT. On every backend it
runs the stages of the quick look below (each pulse gated to the scene's range bins and read at the raster's range
wavenumbers, each range wavenumber gated to the scene's azimuth extent and read at the raster's azimuth
wavenumbers at the pulses' own spacing, with no separate pulse resampling): in C++ on the `cpu` backend, in CUDA
kernels on `cuda`, in compiled float32 programs on `jax` and `tpu`. They replaced 0.3.0's JAX program, which
resampled the pulses, then the two axes by chirp-z transforms (`FASTSAR_PFA_PROGRAM=jax` kept it through 0.5;
1.0.0 removed it). The stages give the program's image at backprojection's scale
([products.md](products.md#amplitude-and-radiometric-calibration)), and were the closer of the two to exact
backprojection ([performance.md](performance.md#polar-format-by-stages)); on a ground-plane grid, where a meter of range
is not a meter along the range axis, the program's image carried a phase that backprojection's does not, and the stages'
image has backprojection's phase. `pfa_support` chooses the raster's spectral support: `'union'` (default) keeps every
pulse's band, the trapezoid backprojection sees, with zeros where a pulse has no sample; `'inscribed'` keeps the
rectangle common to all pulses, a clean window at the cost of the bandwidth outside it (about half the range bandwidth
in the ground plane of a squinted orbital spotlight, little in the slant plane).
Two gates keep echoes from beyond the image out of it (`pfa_guard`, the margin that 0.3.0's JAX program kept free of
wrap-around, has no effect since 1.0.0 and is deprecated): each pulse's range profile is cut to the picture's delays and
each range wavenumber's azimuth profile to the picture's extent, with a raised-cosine edge of the larger of 8 pixels and
3% of the half extent beyond the picture and its displacement, and the raster's periods hold the picture, the
displacement and a gate's far edge, so what an edge passes wraps to beyond the picture's opposite edge. A scatterer
placed from 3 pixels beyond the grid to a raster period beyond it, in azimuth and in range, adds to the picture what
exact backprojection shows of it, its sidelobes, to 3 dB; beyond the gates that is less than -50 dB of its peak, where a
fold would add 0 dB. A scatterer inside a gate's edge leaves its near sidelobes in the far half of the picture,
50 dB below its peak with the Taylor window (`tests/test_pfa_paths.py`). The polar raster is taken about the grid's
range axis `e2`, which must point along the mid-aperture line of sight in the image plane (the vendors' image grids do,
whatever the squint of the collection); a grid rotated from it degrades quickly (15 degrees on a squinted Umbra
spotlight gave -5 dB against backprojection where the aligned grid gave -27 dB) and FastSAR warns beyond 2 degrees.
Backprojection takes any grid. FastSAR also warns (`DataWarning`) where the azimuth extent formed at once, the grid or a
tile's window, exceeds the pulse train's unambiguous azimuth extent (the wavelength times the range over twice the pulse
spacing, at the band's top): one polar-format picture then wraps its azimuth edges onto each other (the North Dakota
spotlight of [precision.md](precision.md#polar-format-with-subimages): 5.0 km tasked against 4.4 km, its outer ring at
-6 dB), which tiles narrower than the extent, a smaller grid or backprojection avoid. The planar-wavefront assumption
displaces scatterers away from the center: on Panama by up to 18 pixels in azimuth and 12 in range at the corners.
FastSAR removes the displacement predicted from the geometry by a final resampling. The error is then -33.7 dB on Panama
(Melbourne -35.3 dB, Iowa -37.6 dB). It grows by 13 to 17 dB from the inner to the outer ring around the scene center;
the factorized image's error stays level:

![Error of polar format and factorized backprojection in four rings around the scene center](images/rings.png)

*Error relative to the float64 reference in four rings around the scene center, for polar format and the float32
factorized image on the L4.*

### Subimages: curvature correction

What the displacement correction leaves of polar format's planar-wavefront error grows as the square of a
scatterer's distance from the point the picture is formed about. `pfa_subimages` forms the picture in `kx` by `ky`
tiles instead, each about its own center (the subimage processing of Doerry, SAND2007-0046, section 3.8). For each
tile the history is referenced to the tile's center by a phase per sample, which the range stage applies with its
weights, and the antenna positions are taken relative to that center, so that the raster, the displacement and the
residual are all about it and the residual falls as the square of the tile's size. Each tile's window reaches 128
pixels beyond its part of the picture on every side, a lone tile's too, and two neighboring parts are blended over
the 32 pixels centered on their seam with raised-cosine weights that add to one. Every tile has the same size (the
windows of the outer tiles reach beyond the scene, and those pixels are dropped), so a backend plans its transforms
and compiles its programs once for all of them, and every tile has backprojection's scale. On the `cuda`,
`jax` and `tpu` backends the history goes to the device once and stays there for all the tiles, where it takes at
most 35% of the device's memory; the `cpu` backend reads it in place.

The margin lets the scene beyond a part reach the part's edges. Polar format's two gates pass the window and their
own edges, while backprojection's image of a pixel also holds the sidelobes of every scatterer along its row and
column, which the Taylor window leaves falling only as the distance, so that what the scene beyond a distance `d`
leaves at a pixel falls as `1 / d`. Formed on the grid alone, the 1,024 pixels (170 m) of the North Dakota Umbra
spotlight's grid in the release checks come within -38 dB of exact backprojection over their outer 32 pixels and
-50 dB inside them, and the picture misses the interferometric grade by its edges (amplitude 0.137 dB); with the
margin they come within -48 and -55 dB (-54.1 dB over the grid, 0.055 dB). More tiles do not help there: every
part of 2 by 2 to 4 by 4 tiles lies within a few hundred pixels of its window's edges (-49.3 to -46.8 dB).

`pfa_subimages='auto'` takes the fewest tiles whose worst residual is -48 dB or less: the estimate of `quicklook`'s
`corner_error` (the relative energy of the change the residual phase makes to a scatterer's weighted response),
taken at 9 points along each edge of each tile's part and blend, about the tile's center. The loss grows as the
fourth power of the distance from that center, so its worst lies on the edges, though not always at a corner:
broadside and near, where the residual's two quadratic terms have opposite signs, the corners of a 307 m picture at
1 m resolution seen from 2.5 km are at -48 dB and the middle of its edges at -36 dB (a scatterer there, formed alone
by one tile: -36.6 dB against exact backprojection). Of the layouts, `'auto'` takes those whose windows lie within
the pulse train's unambiguous azimuth extent, where any do. Panama gets 5 by 3 tiles, the tasked 5 km of the North
Dakota spotlight 5 by 2, and the release checks' grids of 1,024 pixels on Umbra and 2,048 on Capella one tile. The rule
weighs curvature alone, not what bright targets beyond the window leave: for ships over open sea use factorized
backprojection ([precision.md](precision.md#polar-format-with-subimages)).

`pfa_read` chooses the read at the apparent positions, and with `pfa_subimages` it is an 8-tap Kaiser-windowed
sinc (beta 6) on the padding of 2. Over the band that padding leaves the image (at most half the padded period),
its error averages -67 dB, and -57 dB at the worst position and frequency; the 6-tap Lanczos read of a single
picture averages -46 dB, and -31 dB at the worst. The 8-tap Lanczos read on a padding of 4 that the first analysis
used averages -56 dB, at four times the work in the padded transforms.

Since 1.0 the corrected image of `form_image`'s polar format, tiled or not, differs from 0.5.0's in two more ways
(the quick look keeps 0.5.0's):

- The raster reaches 8 samples beyond the band on each side, where its period has room. The two gates band-limit
  each pulse's range profile and each range wavenumber's run of pulses, which spreads the hard edges of the band
  and of the aperture over a few samples; 0.5.0's raster stopped at the edges and cut that spread off. On a
  collection of 580 pulses of 580 samples formed on 320 by 320 pixels, a single scatterer at the center comes
  within -71 dB of exact backprojection, against -45 dB with the raster cut at the edges; on Panama the difference
  is small.
- The displacement polynomial takes the lowest degree from 3 to 7 whose fit, checked also halfway between its
  points, puts every point within 2e-4 rad of carrier phase (divided by the highest range wavenumber) of its
  apparent position. The read is multiplied by the carrier at the fitted position, so a position error of `d` turns
  the pixel's phase by the wavenumber times `d`: one degree for 43 micrometers at X band. 0.5.0's cubic left up to
  0.7 degrees over the whole Panama picture and 28 degrees over a 230 m scene seen from 4 km; degree 4 leaves
  0.002 degrees on Panama.

[precision.md](precision.md#polar-format-with-subimages) gives the errors and grades on Panama and on a simulated
squinted scene, and [performance.md](performance.md#polar-format-with-subimages) the times per device.

### Quick look

`fastsar.quicklook` runs polar format on a cut of the collection, in a form whose cost follows the picture and not
the collection ([processing-chain.md](processing-chain.md#quick-look)). The cut is the central run of frequency
samples and the central run of pulses whose bands are 0.96 over the pixel. Contiguous runs keep the sample and
pulse spacings, so the unambiguous extents stay those of the collection. The grid is on the ground, its range axis
along the mid-aperture line of sight. The stages:

1. Range. Each pulse is weighted, transformed to a range profile, cut to the bins the picture spans (a raised-cosine
   edge beyond them) and transformed back, to a spectrum sampled 1.5 times finer than the gate needs. A 16-tap
   Kaiser-windowed sinc reads it at the range wavenumbers of the raster. A file whose frequency step leaves 34 km
   unambiguous for a 2 km swath (the Umbra collection) is cut to the swath here.
2. Azimuth. The pulses of each range wavenumber are transformed, cut to the picture's azimuth extent and
   transformed back at the pulse spacing that extent needs. The cut is set in meters for each range wavenumber:
   the bins of that transform scale with the wavenumber, by 5% and more across a wide band, and a cut set in bins
   lets the low end of the band wrap content from beyond the picture into its far edge. The same kernel reads the
   result at the raster's azimuth wavenumbers, at positions taken from the pulses' own spacing in the tangent of
   the look angle, which is uneven by 1.4% on Panama. The pulses are not resampled separately.
3. The raster's two-dimensional transform, cut to the picture. With `correct=False` this is the image.
4. With `correct=True` the transform is taken on a raster padded to twice the sampling and read at each pixel's
   apparent position with a 6-tap Lanczos kernel.

The gates leave the picture inside 0.65 of each transform's period, the part the kernel reads to -58 dB, and a
picture is cut to 0.92 of an unambiguous extent that the tasked area exceeds.

Three things make the stages hold on any collection and any pair of grid axes:

- A sheared raster. The raster's wavenumbers are the components of the samples' along the grid's axes. On the
  ground under a slant plane twisted about the line of sight, a meter along the range axis is a different
  fraction of a meter of range for each pulse, so the band of a pulse drifts along the aperture and the samples
  fill a sheared parallelogram (on the Umbra collection the bands together span 2.4 times one pulse's). Each pulse
  is resampled on its own rows; the rows are then taken across the pulses that reach them, and they fold into the
  transform's period, which holds one pulse's band. A transform samples at multiples of its period's reciprocal,
  where rows a period apart are the same, so the fold is exact at the pixels. The baseband image is then smooth
  along sheared lines, and the final kernel reads each row of taps where such a line through the position meets it.
- The apparent position. With ur the fraction of a meter of range in a meter along the range axis and t the
  tangent of the look angle, a scatterer's range history dR gives the raster phase kr (-dR / ur); the weighted
  least-squares line of -dR / ur in t over the aperture is its apparent position, and it leaves no mean phase, so
  the corrected image has backprojection's phase on any axes.
- Missing pulses. A collection may lack pulses of its evenly timed sequence (the Umbra collection lacks 6 of
  9,038). Along the pulses that are there the phase of a scatterer away from the center steps across a gap. Each
  pulse is set at its place and a missing one's place stays zero, as backprojection sums nothing for it. On the
  Umbra collection's full-resolution slant grid this took the error at the corners from -26 to -36 dB. A train with more
  than a twentieth of its slots empty is taken as it is, and one with a jitter in its spacing cannot be placed: the error
  on simulated scenes is then -18 dB with a quarter of the pulses missing in one gap, -23 to -32 dB with 6 to 14% missing
  and up to -31 dB with a jitter of a tenth of the spacing, and FastSAR warns with an estimate of it. `algorithm='bp'` sums the pulses where they are; `io.read_cphd` puts
  empty pulses into missing slots, and then nothing is lost.

Devices. On the CPU each of the first two stages is one pass per block of rows on a thread pool, every transform
runs along the rows of its array, and the kernels read their weights from polyphase tables of 2048 positions per
sample. On a GPU the history goes up in blocks of pulses through page-locked buffers, as the file holds it (16-bit
integers in half the bytes of complex64, 8-bit ones in a quarter), while the device converts and forms the block
before; each pass that is not a transform is one CUDA kernel that also turns the array where the next transform
needs it turned, and every stage works in blocks sized from the device's free memory; of the four large arrays
(the range stage's output, the raster, its range transform and the picture) those that do not fit stay on the host
and cross in blocks. On a JAX device the stages are compiled programs over blocks of one shape, in float32 with
every complex array as two real planes, the positions sent as parabolas over blocks of 32 outputs (integer part,
remainder, step and curvature), and the four large arrays on the host. Nothing is compiled per geometry on the CPU
and the GPU.

The GPU's transforms take their own lengths. cuFFT (11.4) runs a transform whose points fit in a block's shared
memory as one kernel, and ships that kernel compiled only for powers of 2, 3 and 5; for any other length it
compiles one when the first plan of that length is made, 30 to 240 ms, which the driver keeps in its cache of
compiled code (`~/.nv/ComputeCache`, up to `CUDA_CACHE_MAXSIZE`). The CPU's lengths, products of 2, 3 and 5, are
mostly of that kind, so each new size of picture cost 0.3 to 0.4 s of compilation for its six transform lengths on
a machine whose cache did not hold them. On the GPU a length up to the shared memory's points (12,672 on an L4) is
therefore a power of 2, 3 or 5, and a longer one the CPU's; the gates are longer by 25% on average, and the
corrected picture keeps the CPU's raster and reads from padded transforms 2 to 4 times its periods instead of
exactly twice (an uncorrected one, which is the raster's transform itself, takes such lengths for the periods).
The final kernel then interpolates the baseband image at other points, so the GPU's corrected picture differs from
the CPU's by that kernel's own error, -43 dB on the collections below at 1024 to 4096 pixels (-43 to -47 dB on the
simulated scenes of `tests/test_quicklook.py`), at the same distance from exact backprojection. Where both raster
periods exceed 6,336 points (the full image of a large scene) the padded transforms are the CPU's and the images
agree to rounding: longer gates change nothing beyond it. The plans are kept between calls, their work areas
taken from CuPy's pool for a stage and given back at its end.

Against exact backprojection of the same cut history on the same grid (`ExactFormer`, the same Taylor window; the
rms of the complex difference over that of the exact image, with one complex gain fitted), the corrected picture
measures -42.0, -42.9 and -41.2 dB at 1024, 2048 and 4096 pixels on the first Capella collection of the table in
[performance.md](performance.md#quick-look), -42.7, -42.1 and -36.0 dB on the Umbra collection, and -43.2 and
-43.5 dB at 1024 pixels and at full resolution on the Capella collection at 84 degrees. The fitted gain is 0.997
to 0.998, so the image has backprojection's scale.

At a fine resolution over several kilometers the corners show polar format's own limit, a defocus that the
displacement correction does not remove: the phase that planar wavefronts leave over the aperture and the band for
a scatterer there, once its linear part (the displacement) is taken out. `quicklook` computes that estimate for
each picture (`corner_error`) and adds a note when it passes -30 dB; it predicted -13.0 dB at the worst corners of
a 6 by 3.8 km slant grid of 0.3 m pixels where -13.1 dB was measured, and -22.6 dB for -22.9 dB on Panama.
`form_cphd` forms such corners exactly. The estimate is of the defocus, and it gives the complex error where the
scene is a small part of the range, as from orbit; on a simulated scene 358 m deep at 2 km the amplitudes at the
corners follow it and the complex error is larger.

Left uncorrected (`correct=False`), the image carries a phase that varies over the scene and the scatterers are
displaced: by up to 8.4 by 3.9 pixels at the corners of the 2048-pixel picture of the first Capella collection, 24
by 14 pixels on the Umbra picture and 41 pixels in range on the picture at 84 degrees of grazing. On the ground the
displacement in range is the slant one over the cosine of the grazing angle.

## Wide-angle and circular apertures

Factorized backprojection makes no small-angle assumption and forms wide-angle and circular collections. Test
results (`tests/test_wide_angle.py`): 256 by 256 images at the resolution of 10, 45, 120 and 360 degree apertures (X
band, 1.5 GHz, pixels of 72 to 6 mm) agree with exact backprojection to -53.1, -62.2, -63.8 and -65.2 dB.

## Autofocus

`autofocus.autofocus` runs phase gradient autofocus (PGA) along azimuth on a factorized backprojection image,
first multiplied by `exp(-1j * deramp_phase(...))` so each pulse falls in one azimuth bin. The brightest pixel of
each range line is centered, the lines with the highest peak-to-mean intensity are windowed, and the phase
difference between adjacent bins is estimated jointly, with a window that narrows as the image focuses. The
estimate is mapped to pulses, the history corrected and the image re-formed, twice by default.

Test results (`tests/test_autofocus.py`, 128 by 128 pixels of 0.5 m, 40 targets over 3,000 clutter scatterers at
5 km; error against the error-free image, residual rms without constant and linear terms):

- quadratic, 5.3 rad peak: -2.7 dB before, -30.1 dB after, residual 0.037 rad
- fifth-order polynomial, 4.1 rad peak: -6.8 dB before, -30.2 dB after, residual 0.036 rad
- low-pass random walk, 3.0 rad peak: -0.2 dB before, -30.3 dB after, residual 0.036 rad

On the error-free image the procedure changes the image by -30.1 dB, a floor set by clutter and by scatterers
sharing a range line. It needs azimuth pixels finer than the resolution and a bin spacing, 1/(nx spx), fine enough
to follow the phase error. It is tested on simulated images only.
