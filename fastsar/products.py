"""Products from formed images: multilooked detection, interferograms and coherence (interferometry and coherent change
detection), range-Doppler projection of 3-D points into the image (geocoding and terrain correction), latitude and
longitude of pixels, map-projected GeoTIFF and SICD output.

    amp_db = products.to_db(products.multilook(img, 2, 2))
    vals = products.geocode(img, grid, ant, points)           # image sampled at 3-D points (e.g. a map grid on a DEM)
    products.write_sicd('out.nitf', img, 'vendor_SICD.nitf')  # image formed on the vendor's grid by read_cphd

    out = fastsar.form_cphd('scene_CPHD.cphd')                # from form_cphd's output:
    lat, lon, h = products.geolocate(out, i, j, height=0.0)   # where pixels (i, j) are on the ground
    i, j = products.locate(out, lat, lon, h)                  # and where ground points appear in the image (h: m above
                                                              # the ellipsoid; without it, points of the image plane)
    products.write_geotiff('pow.tif', **products.geocode_image(out, products.multilook(out['image'], 2, 2)))
    products.write_sicd('out.nitf', out)                      # complex image with its geometry
    dem = products.read_dem('dem.tif', offset=geoid)          # terrain for geolocate and geocode_image (height=dem)

grid is the dict of nx, ny, spx, spy, e1, e2 the image was formed on (read_cphd's output carries them), and ant the
antenna positions in the same local frame. A point x off the image plane appears where the plane has the same range
and the same Doppler cone angle at the aperture center: |p - a_c| = |x - a_c| and (p - a_c) . v = (x - a_c) . v,
with a_c and v the mid-aperture antenna position and the direction of motion. project solves the two conditions in
closed form (a line in the plane intersected with a circle), so terrain correction is exact for that model; for
apertures much longer than the image is wide it holds to second order in the angle the aperture subtends. For a
straight track the conditions do not depend on which point of the track is a_c, so the model also holds for the
moving-beam mosaics of form_cphd; for an orbit it holds as long as the track over the image stays close to a line.

Amplitude. form_image and form_cphd sum the phase history without normalization: a point scatterer whose samples
have amplitude a peaks at a sum(w), and noise of power s^2 per sample gives a mean pixel power s^2 sum(w^2), with w
the window over pulses times the window over frequency (both ones for window=False). The pixels are therefore in
the phase history's units. Where the CPHD file states the per-sample power of a 1 m^2 target (PTRef), process_cphd
ties them to RCS and sigma zero and write_sicd writes the SICD Radiometric block (fastsar.rgiqe.calibration); a
file without PTRef (Capella's) gives no calibration, and beta0 or sigma0 then need the vendor's constant.
"""
import numpy as np
from . import _deps
from . import _warnings

__all__ = ['multilook', 'interferogram', 'coherence', 'pauli', 'to_db', 'project', 'sample', 'geocode',
           'write_geotiff', 'write_sicd', 'sicd_meta', 'locate', 'geolocate', 'geocode_image', 'read_dem']


def multilook(img, la=1, lr=1):
    """Power |img|^2 averaged over la x lr pixel boxes (axis 0, axis 1) and decimated by them."""
    n = np.shape(img)
    if len(n) != 2 or not all(np.ndim(v) == 0 and v == int(v) and 1 <= v <= m for v, m in zip((la, lr), n)):
        raise ValueError(f'multilook: la and lr must be whole numbers of looks from 1 to the pixels of their axis, got {la!r} and '
                         f'{lr!r} for an image {n}')
    la, lr = int(la), int(lr)
    p = np.abs(np.asarray(img)) ** 2
    nx, ny = (p.shape[0] // la) * la, (p.shape[1] // lr) * lr
    return p[:nx, :ny].reshape(nx // la, la, ny // lr, lr).mean((1, 3))


def _box(x, w1, w2):
    """Moving average over w1 x w2 windows, same shape (edges average what is there)."""
    from scipy.ndimage import uniform_filter
    f = lambda v: uniform_filter(v, (w1, w2), mode='nearest')
    return f(x.real) + 1j * f(x.imag) if np.iscomplexobj(x) else f(x)


def interferogram(a, b, la=1, lr=1):
    """Multilooked interferogram: a conj(b) averaged over la x lr boxes and decimated, complex (np.angle is the
    interferometric phase). a and b must be formed on the same grid, which registers them as far as the geometry of
    the two collections is known: exactly for simulated tracks, to the meters of orbit and timing knowledge for real
    repeat passes, which need one translation first (fastsar.stack.register)."""
    x = np.asarray(a) * np.conj(np.asarray(b))
    nx, ny = (x.shape[0] // la) * la, (x.shape[1] // lr) * lr
    return x[:nx, :ny].reshape(nx // la, la, ny // lr, lr).mean((1, 3))


def coherence(a, b, w1=5, w2=5):
    """Sample coherence |<a b*>| / sqrt(<|a|^2> <|b|^2>) over moving w1 x w2 windows, same shape as the images:
    the coherent change detection statistic (low where the scene changed between passes). It is biased upward: an
    incoherent pair gives about 0.89 / sqrt(n) for n independent samples in the window, and the window holds
    w1 w2 of those only when the pixels are a resolution cell apart. On images sampled at 0.7 of a cell, 7 x 7
    pixels gave a median of 0.25, not 0.13. fastsar.stack.coherence measures that floor on the pair at hand,
    keeps the common band of the two images and removes a fringe first."""
    a, b = np.asarray(a).astype(np.complex128), np.asarray(b).astype(np.complex128)
    num = np.abs(_box(a * np.conj(b), w1, w2))
    den = np.sqrt(_box(np.abs(a) ** 2, w1, w2) * _box(np.abs(b) ** 2, w1, w2))
    return num / np.maximum(den, 1e-300)


def pauli(hh, hv, vv, vh=None, la=1, lr=1):
    """Pauli decomposition of a quad-polarization image set (formed on one grid): the powers of
    (HH - VV)/sqrt(2) (double bounce), 2 HV/sqrt(2) with HV the mean of HV and VH when both are given (volume), and
    (HH + VV)/sqrt(2) (surface), multilooked over la x lr boxes; stacked [..., 3] in the usual red, green, blue order."""
    x = np.asarray(hv) if vh is None else 0.5 * (np.asarray(hv) + np.asarray(vh))
    k = [(np.asarray(hh) - np.asarray(vv)) / np.sqrt(2), np.sqrt(2) * x, (np.asarray(hh) + np.asarray(vv)) / np.sqrt(2)]
    return np.stack([multilook(c, la, lr) for c in k], -1)


def to_db(power, floor=1e-30):
    """10 log10 of power, with power held at floor or above (no -inf for zeros)."""
    return 10 * np.log10(np.maximum(power, floor))


def _aperture(ant):
    ant = np.asarray(ant, np.float64)
    m = len(ant) // 2
    v = ant[min(m + 1, len(ant) - 1)] - ant[max(m - 1, 0)]
    return ant[m], v / np.linalg.norm(v)


def project(points, ant, nx, ny, spx, spy, e1, e2):
    """Fractional pixel coordinates (i, j) [..., 2] at which points [..., 3] appear in an image formed on the grid
    (nx, ny, spx, spy, e1, e2); NaN where no plane point has the point's range and Doppler."""
    a, v = _aperture(ant)
    e1, e2 = np.asarray(e1, np.float64), np.asarray(e2, np.float64)
    x = np.asarray(points, np.float64)
    R2 = ((x - a) ** 2).sum(-1)
    D = (x - a) @ v
    # p = s e1 + t e2: s (e1.v) + t (e2.v) = D + a.v defines a line p0 + l d in the plane
    g1, g2 = e1 @ v, e2 @ v
    nrm = np.hypot(g1, g2)
    d = (-g2 * e1 + g1 * e2) / nrm
    p0 = ((D + a @ v) / nrm ** 2)[..., None] * (g1 * e1 + g2 * e2)
    # |p0 + l d - a|^2 = R2, with d a unit vector in the plane: l^2 + 2 l (p0 - a).d + |p0 - a|^2 - R2 = 0
    w = p0 - a
    b = w @ d
    c = (w * w).sum(-1) - R2
    disc = b * b - c
    sq = np.sqrt(np.where(disc >= 0, disc, np.nan))
    # the root on the far side of the antenna's footprint on the plane, nearest to the point's own projection
    l1, l2 = -b - sq, -b + sq
    lx = (x - p0) @ d
    l = np.where(np.abs(l1 - lx) < np.abs(l2 - lx), l1, l2)
    p = p0 + l[..., None] * d
    return np.stack([p @ e1 / spx + nx / 2.0, p @ e2 / spy + ny / 2.0], -1)


def sample(img, ij, order=1):
    """img at fractional pixel coordinates ij [..., 2]: bilinear (order=1) or nearest (0); NaN outside."""
    img = np.asarray(img)
    i, j = ij[..., 0], ij[..., 1]
    ok = (i >= 0) & (j >= 0) & (i <= img.shape[0] - 1) & (j <= img.shape[1] - 1)
    i, j = np.where(ok, i, 0), np.where(ok, j, 0)
    if order == 0:
        out = img[np.rint(i).astype(int), np.rint(j).astype(int)]
    else:
        i0 = np.minimum(np.floor(i).astype(int), img.shape[0] - 2)
        j0 = np.minimum(np.floor(j).astype(int), img.shape[1] - 2)
        fi, fj = i - i0, j - j0
        out = ((1 - fi) * (1 - fj) * img[i0, j0] + fi * (1 - fj) * img[i0 + 1, j0]
               + (1 - fi) * fj * img[i0, j0 + 1] + fi * fj * img[i0 + 1, j0 + 1])
    return np.where(ok, out, np.nan)


_GRID = ('nx', 'ny', 'spx', 'spy', 'e1', 'e2')


def geocode(img, grid, ant, points, order=1):
    """img (any real or complex array on the grid, e.g. amplitude or multilooked power at full resolution) at the
    3-D points [..., 3] of a map grid (local frame of the image; see io.geodetic_to_ecf and io.ecf_to_local), with
    terrain correction through the points' heights. grid: the image's grid as project takes it, a dict with nx, ny,
    spx, spy, e1, e2 (other keys are ignored)."""
    return sample(img, project(points, ant, **{k: v for k, v in grid.items() if k in _GRID}), order)


def write_geotiff(path, data, transform, crs='EPSG:4326', nodata=np.nan):
    """GeoTIFF of data [rows, cols] or [bands, rows, cols], float32 or, for complex data, complex64 (GDAL CFloat32),
    with an affine transform (rasterio.Affine or its 6 coefficients a, b, c, d, e, f: x = a col + b row + c,
    y = d col + e row + f) in crs. write_geotiff(path, **geocode_image(...)) writes a geocoded image. Needs rasterio."""
    _deps.require('rasterio')
    import rasterio
    from rasterio.transform import Affine
    tr = transform if isinstance(transform, Affine) else Affine(*transform)
    data = np.asarray(data)
    data = data.astype(np.complex64 if np.iscomplexobj(data) else np.float32)
    data = data[None] if data.ndim == 2 else data
    with rasterio.open(path, 'w', driver='GTiff', height=data.shape[1], width=data.shape[2], count=data.shape[0],
                       dtype=data.dtype.name, crs=crs, transform=tr, nodata=nodata, compress='deflate') as dst:
        dst.write(data)


def write_sicd(path, img, template=None, transpose=None, *, radiometric='auto'):
    """Write a complex image as a SICD (a NITF 2.1 file with the image as 32-bit floating point I and Q).

    write_sicd(path, out): form_cphd's output, with metadata built from it (sicd_meta).
    write_sicd(path, img, template): img formed on the grid of the template SICD (path, .xml, or SICD metadata;
    read_cphd(..., sicd=template)) from the pulses and the band its image was formed from; transpose as
    meta['sicd_transpose'] (default: when the template's rows run along range). The file takes from the template what
    holds for any image of the collection on that grid, and not what describes the template's own pixels
    (_for_our_pixels lists both): it carries no Radiometric block, whose factors belong to the template's pixels, and a
    FastSARWarning says so where the template has one. radiometric: a calibration of img, as fastsar.rgiqe.calibration
    gives it, written as that block; 'template': the template's own block, for an image scaled to the template's pixels
    or a block set there by the caller; None: no block, and no warning.
    ImageFormAlgo becomes OTHER and Grid.Type PLANE: the pixels are backprojection's on the template's image plane
    (the grid read_cphd gives), which carry each scatterer's phase. A range and zero-Doppler template (RGZERO) is
    no plane, and img lies on its pixels where it was backprojected onto io.sicd_points: its grid type and the RMA
    block that places its pixels are kept. An image backprojected onto io.sicd_points of a polar-format template
    (RGAZIM), whose pixels lie off the plane toward the corners (6 m on a 4 km spotlight), is not described by PLANE.

    -> the metadata written (io.SICDMetadata, see sicd_meta)."""
    from . import _nitf, _sicdxml
    if template is None:
        if radiometric != 'auto':
            raise ValueError("write_sicd: radiometric= goes with a template; a product's own calibration is out['radiometric']")
        sm, a = sicd_meta(img)
    else:
        if not (radiometric is None or isinstance(radiometric, dict) or radiometric in ('auto', 'template')):
            raise ValueError("write_sicd: radiometric must be 'auto', None, 'template' or a calibration (the dict of fastsar.rgiqe.calibration), "
                             f'not {type(radiometric).__name__} {radiometric!r:.60}')
        sm = _sicdxml.require(_sicdxml.read(template, core=True), 'ImageFormation', 'ImageData/PixelType').copy()
        rows, cols = int(sm.ImageData.NumRows), int(sm.ImageData.NumCols)
        a = np.asarray(img)
        if transpose is None:
            # the image's rows run along track (form_cphd, read_cphd with a sicd): transpose when the template's
            # rows run along range, judged from the row vector's component along the line of sight (as read_cphd)
            try:
                los = np.array(sm.GeoData.SCP.ECF.get_array()) - np.array(sm.SCPCOA.ARPPos.get_array())
                row_r = abs(np.array(sm.Grid.Row.UVectECF.get_array()) @ los)
                col_r = abs(np.array(sm.Grid.Col.UVectECF.get_array()) @ los)
                transpose = row_r > col_r
            except AttributeError:
                transpose = a.shape == (cols, rows) and rows != cols
            if a.shape != ((cols, rows) if transpose else (rows, cols)) and a.shape == ((rows, cols) if transpose else (cols, rows)):
                transpose = not transpose            # a square or pre-transposed array: trust its shape
        a = a.T if transpose else a
        if a.shape != (rows, cols):
            raise ValueError(f'image {a.shape} does not match the template grid {(rows, cols)}')
        if radiometric == 'auto':
            radiometric = None
            if sm.Radiometric is not None:
                _warnings.warn("write_sicd: the template's Radiometric block belongs to its own pixels and is left out. If it holds "
                               "for this image, or is a calibration of your own, pass radiometric='template'; radiometric= also "
                               'takes a calibration (fastsar.rgiqe.calibration), and None leaves the block out without this warning')
        _for_our_pixels(sm, radiometric)
        _valid_data(sm, None, a)
        _sicdxml.carrier(sm)
    corners = sm.GeoData.ImageCorners
    if corners is None:
        _sicdxml.derive_corners(sm)
        corners = sm.GeoData.ImageCorners
    _nitf.write_sicd(path, a, sm.to_xml_bytes(), corners=corners.get_array(), spec=_sicdxml.specification(sm))
    return sm


def _for_our_pixels(sm, radiometric=None):
    """A template SICD's metadata, in place, for an image FastSAR formed on its grid. Block by block:

    - Kept, since they describe the collection and the grid: CollectionInfo, GeoData (without ValidData), Timeline,
      Position, RadarCollection, SCPCOA, Antenna, ErrorStatistics and MatchInfo; ImageData's size and place in the
      full image; Grid's plane, vectors, spacings, TimeCOAPoly, Sgn and KCtr; ImageFormation's channel, polarization,
      times and frequencies. ImpRespBW and ImpRespWid, which a SICD must state, stay the template's: they hold for an
      image of the same pulses and band with the same weighting.
    - Dropped, since they describe the template's pixels: Radiometric (unless asked for: write_sicd's radiometric);
      Grid's WgtType and WgtFunct; ImageData.AmpTable; ImageData.ValidData and GeoData.ValidData (set again where img has
      pixels that are exactly 0); ImageCreation's Site and Profile; ImageFormation's Processing steps and
      PolarizationCalibration; PFA and RgAzComp, and RMA but for an RGZERO grid, whose pixels it places.
    - Set: PixelType, Grid.Type and ImageFormAlgo (write_sicd); ImageCreation's application and date; the place
      of the spectrum, DeltaKCOAPoly, DeltaK1 and DeltaK2, to that of backprojection's image, which keeps the phase of each
      scatterer's range (_sicdxml.carrier); the beam compensations and autofocus to NO."""
    from datetime import datetime, timezone
    from . import __version__, _sicdxml
    if radiometric != 'template':
        sm.Radiometric = None
        if radiometric is not None:
            _sicdxml.insert(sm.element, _sicdxml.radiometric(radiometric))
    rgzero = str(sm.Grid.Type) == 'RGZERO' and sm.RMA is not None
    sm.PFA = sm.RgAzComp = None
    if not rgzero:
        sm.RMA = None
        sm.Grid.Type = 'PLANE'                       # pixels on a plane, linear in its coordinates
    for d in (sm.Grid.Row, sm.Grid.Col):
        d.DeltaKCOAPoly = d.WgtType = d.WgtFunct = None
        half = 0.5 / float(d.SS)
        d.DeltaK1, d.DeltaK2 = -half, half           # (write_sicd: _sicdxml.carrier)
    f = sm.ImageFormation
    f.ImageFormAlgo = 'RMA' if rgzero else 'OTHER'
    f.Processing = f.PolarizationCalibration = None
    for k in ('STBeamComp', 'ImageBeamComp', 'AzAutofocus', 'RgAutofocus'):
        if getattr(f, k) is not None:
            setattr(f, k, 'NO')
    sm.ImageData.PixelType = 'RE32F_IM32F'
    sm.ImageData.AmpTable = sm.ImageData.ValidData = sm.GeoData.ValidData = None
    if sm.ImageCreation is not None:
        c = sm.ImageCreation
        c.Site = c.Profile = None
        for k, v in (('Application', f'FastSAR {__version__}'),
                     ('DateTime', datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ'))):
            if getattr(c, k) is not None:
                setattr(c, k, v)


def sicd_meta(out):
    """SICD metadata (io.SICDMetadata: attribute access by the XML's element names, as sm.Grid.Row.SS, and
    the SICD's own projection) for a form_cphd output, or a slant-plane image (planes.to_slant), and its image
    arranged as the SICD array [rows, cols].

    Rows run along the grid axis nearer the line of sight, away from the radar (e2 or -e2; e1 or -e1 for a grid on
    track axes squinted past 45 degrees, or one whose first axis is the range axis), and columns along the other axis
    in the sense that makes the array the view from above (row x column upward: the left of the image is the left of
    an observer at the radar, for either look side); shadows fall down the rows. The scene center point is the grid's
    center pixel, or the product's own (scp,
    scp_pixel). Grid.Type PLANE on the ground plane of the grid, or the slant plane (plane 'slant'), ImageFormAlgo
    OTHER, the aperture position as a polynomial in time fitted to the pulses (degree 5 at most), and one center of
    aperture time for the whole image (the mid-aperture pulse's): SICD's projection of a pixel is then the
    range-Doppler model of geolocate and locate, and for a slant-plane image the map of fastsar.planes. Impulse
    response bandwidths and widths are nominal (the data's spatial frequency support, and the 3 dB width that
    support and the window give), or the band measured from the collection where the product carries it (center_band, or support).
    ImpRespBW is the band at the center of the aperture, as the standard has it, and ImpRespWid the window's factor over it
    (0.886 for a uniform one). On ground axes a squint shears the spectrum, and ImpRespWid is then wider than the image's own width
    along range, by up to a quarter on real spotlights; out['impulse_width'] is the image's own. DeltaK1 and DeltaK2 are the
    band's ends, as sarkit and sarpy check them, not the sheared spectrum's.
    An image as formed keeps backprojection's phase: the band of each axis is centered at its spatial frequency,
    KCtr, modulo the sampling rate, and DeltaK1 and DeltaK2 are that center less and plus half of ImpRespBW, or the
    whole sampled band when it wraps. A baseband image (planes.deramp) has its band where its support entry says,
    or centered at zero. Times count from the collection start, moved to the first pulse if that precedes it.
    A Radiometric block (NoiseLevel, RCSSFPoly, SigmaZeroSFPoly, BetaZeroSFPoly, GammaZeroSFPoly) is written when
    the product carries a calibration (out['radiometric'] from process_cphd: fastsar.rgiqe.calibration's dict) made
    for this scene center point and these row and column vectors; otherwise there is none (see the module
    docstring). Where some pixels are exactly 0 (beyond the slant range a collection's samples hold, outside a
    quality area), ImageData.ValidData and GeoData.ValidData give the convex hull of the others."""
    from datetime import datetime, timezone
    from .io import local_to_ecf
    from . import _sicdxml
    from . import __version__
    if not isinstance(out, dict):
        raise TypeError(f'a SICD needs the product dict of form_cphd or process_cphd, with its grid and geometry, not {type(out).__name__}: '
                        'write_sicd(path, out), or write_sicd(path, image, template) for an array on the grid of a template SICD')
    C = 299792458.0
    meta = out['meta']
    from ._xp import host
    img = host(out['image'])                       # a product still on its device is brought to the host
    nx, ny = img.shape
    R = np.asarray(meta['R'], np.float64)
    e1, e2 = np.asarray(out['e1'], np.float64), np.asarray(out['e2'], np.float64)
    i0, j0 = (int(v) for v in out['scp_pixel']) if out.get('scp_pixel') is not None else (nx // 2, ny // 2)
    scp_l = np.asarray(out['origin'], np.float64) + i0 * out['spx'] * e1 + j0 * out['spy'] * e2
    ant = 0.5 * (np.asarray(meta['tx'], np.float64) + np.asarray(meta['rcv'], np.float64))
    t = np.asarray(meta['tx_time'], np.float64)
    t = t - float(meta.get('start_tx_time') or 0.0)       # the raw readers' pulse times count from another epoch
    # SICD counts time from the collection start and has no time before it: where the first pulse precedes the start
    # the file states (Capella: by nanoseconds), the start is moved to that pulse
    early = min(float(t.min()), 0.0)
    t = t - early
    p0, p1 = (int(v) for v in (out.get('pulses') or (0, len(t))))     # the pulses used
    m = (p0 + p1) // 2
    # rows along the grid axis nearer the line of sight, away from the radar (e2 for a grid on track axes unless the
    # squint passes 45 degrees, and for one on line-of-sight axes), columns so that row x column is upward (e1 x e2
    # is): shadows then fall down the rows, and the array is the view from above
    look = scp_l - ant[m]
    rows_e2 = abs(look @ e2) >= abs(look @ e1)
    srow = 1 if look @ (e2 if rows_e2 else e1) > 0 else -1
    # e1 x e2 up for most grids; a grid whose second axis points to the right of the first (a ground plane with e2
    # away from a right-looking radar) has it down, and the columns run the other way
    sup = 1 if np.cross(e1, e2)[2] >= 0 else -1
    if rows_e2:
        scol = -srow * sup                                      # columns along scol e1
        a = img.T[::srow, ::scol]
        urow, ucol = srow * e2 @ R, scol * e1 @ R
        scp_pixel = (j0 if srow > 0 else ny - 1 - j0, i0 if scol > 0 else nx - 1 - i0)
    else:
        scol = srow * sup                                       # columns along scol e2
        a = img[::srow, ::scol]
        urow, ucol = srow * e1 @ R, scol * e2 @ R
        scp_pixel = (i0 if srow > 0 else nx - 1 - i0, j0 if scol > 0 else ny - 1 - j0)
    scp = local_to_ecf(scp_l, meta)
    # aperture position against time
    deg = int(min(5, len(t) - 1))
    tc = 0.5 * (t[0] + t[-1])
    apc = local_to_ecf(ant, meta)
    coef = [np.polynomial.Polynomial.fit(t - tc, apc[:, k], deg).convert().coef for k in range(3)]
    shift = np.polynomial.Polynomial([-tc, 1.0])                      # poly(t - tc) -> poly in t
    arp = [np.polynomial.Polynomial(cf)(shift).coef for cf in coef]
    # spatial frequencies: (2 / lambda) along the line of sight from the mid-aperture antenna, projected on the axes
    f0, f1 = out['band']
    los = (scp - apc[m]) / np.linalg.norm(scp - apc[m])
    kr, kc = (2 * 0.5 * (f0 + f1) / C * (los @ u) for u in (urow, ucol))
    win = tuple(None if w == 'uniform' else w for w in (out.get('window') or (None, None)))
    width = {'taylor': 1.184, 'hann': 1.441, None: 0.8859, 'sva': 0.8859}         # 3 dB width times bandwidth
    base = bool(out.get('baseband'))
    # the band's limits at the center of the aperture along e1 and e2, on the SICD's axes
    sup = (out.get('center_band') or out.get('support')) if base else None
    flip = lambda lim, sgn: None if lim is None else tuple(sgn * v for v in lim)[::sgn]
    # (spacing, bandwidth, window, measured limits) of the row and the column axis
    along = {1: (out['spx'], out['bandwidth'][0], win[0], None if sup is None else sup[0]),
             2: (out['spy'], out['bandwidth'][1], win[1], None if sup is None else sup[1])}
    (ss_r, bw_r, w_r, lim_r), (ss_c, bw_c, w_c, lim_c) = (along[2], along[1]) if rows_e2 else (along[1], along[2])
    lim_r, lim_c = flip(lim_r, srow), flip(lim_c, scol)

    def axis(u, ss, bw, kctr, w, lim):
        """One direction's parameters, tied together as SICD defines them: the band's center in the sampled image
        (DeltaKCOAPoly), its width (ImpRespBW, at most the sampling rate 1 / SS), and its limits DeltaK1 and DeltaK2,
        the center less and plus half the width, or the whole of -1 / (2 SS) to 1 / (2 SS) for a band that wraps
        around the sampling rate."""
        half = 0.5 / ss
        if lim is not None:                         # the band as measured from the collection: its center, and its width or the
            dk, bw = 0.5 * (lim[0] + lim[1]), min(bw, lim[1] - lim[0])     # stated one (a slant SIDD's support is wider)
        else:                                       # its center folded into the sampled band, nominal width
            dk = 0.0 if base else (kctr * ss + 0.5) % 1.0 / ss - half
        bw = min(bw, 1.0 / ss)                      # 'sva': apodized after formation, no one aperture weighting
        k1, k2 = dk - bw / 2, dk + bw / 2
        if k1 < -half * (1 + 1e-9) or k2 > half * (1 + 1e-9):
            k1, k2 = -half, half
        k1, k2 = max(k1, -half), min(k2, half)
        if w in width:
            wid = width[w]
        else:                                       # ('hamming', a) or a coefficient a: a + (1 - a) cos(2 pi x)
            a_ = float(w[1] if isinstance(w, (tuple, list)) else w)
            wid = _sicdxml.hamming_width(a_)
            w = ('hamming', a_)
        return dict(u=u, ss=ss, wid=wid / bw, bw=bw, kctr=kctr, k1=k1, k2=k2, dk=dk, window=w)
    pol = str(meta.get('polarization') or '').upper()
    if len(pol) == 2 and set(pol) <= set('HVLRX'):          # 'HV' -> SICD's 'H:V'
        pol = f'{pol[0]}:{pol[1]}'
    elif not (len(pol) == 3 and pol[1] == ':'):
        pol = 'UNKNOWN'
    mode = str(meta.get('mode') or '').upper()
    if mode not in ('SPOTLIGHT', 'STRIPMAP', 'DYNAMIC STRIPMAP'):
        mode = 'SPOTLIGHT' if out.get('mode') == 'spotlight' else 'DYNAMIC STRIPMAP'
    focus = out.get('autofocus')                  # the mode process_cphd ran, or form_cphd's phase-history estimate
    focus = ('SV' if 'variant' in str(focus) or out.get('mode') == 'moving' else 'GLOBAL') if focus else (
        'GLOBAL' if out.get('phase_error') is not None else 'NO')
    stamp = lambda d: d.strftime('%Y-%m-%dT%H:%M:%S.%fZ')
    start = str(meta.get('start')).strip()
    try:                                            # the collection start as SICD's date and time, to the microsecond
        start = str(np.datetime64(start.rstrip('Z'), 'ns') + np.timedelta64(int(round(early * 1e9)), 'ns'))
        start = str(np.datetime64(start, 'us')) + 'Z'
    except ValueError:
        pass
    sm = _sicdxml.build(dict(
        collector=meta.get('collector') or 'UNKNOWN', core_name=meta.get('core_name') or 'UNKNOWN', mode=mode,
        application=f'FastSAR {__version__}', created=stamp(datetime.now(timezone.utc)), rows=a.shape[0],
        cols=a.shape[1], scp_pixel=scp_pixel, scp=scp,
        plane='SLANT' if out.get('plane') == 'slant' else 'GROUND', t_coa=float(t[m]),
        row=axis(urow, ss_r, bw_r, kr, w_r, lim_r), col=axis(ucol, ss_c, bw_c, kc, w_c, lim_c),
        start=start, duration=float(t.max()), arp=arp, f0=f0, f1=f1, pol=pol, t0=float(t[p0]), t1=float(t[p1 - 1]),
        autofocus=focus))
    if (out.get('terrain') or {}).get('applied'):   # focused with a DEM's heights, on the same plane
        from .terrain import _record
        _record(sm, out['terrain'])
    cal = out.get('radiometric')
    if cal and cal.get('rcs') is not None and all(np.allclose(cal[k], v, rtol=0, atol=tol) for k, v, tol in (
            ('scp', scp, 1e-3), ('urow', urow, 1e-9), ('ucol', ucol, 1e-9))):     # made in this image's coordinates
        _sicdxml.insert(sm.element, _sicdxml.radiometric(cal))
    _valid_data(sm, out, a)
    return sm, a


def _valid_data(sm, out, a):
    """ImageData.ValidData and GeoData.ValidData, in place, for an image with pixels it does not hold: the convex
    hull of the pixels that are not exactly 0 (sidd._hull, clockwise from the vertex of least row, then least
    column), its geographic vertices at the scene center point's height. A collection whose samples hold less slant
    range than the grid (the 2022 Capella dynamic stripmap: 1.3 km of the vendor's 2.4 km) leaves the pixels beyond
    them 0, and so does a quality area (process_cphd's area other than 'tasked'). Where fewer than a thousandth of the
    pixels are 0 nothing, or, for a chip of a larger image, the chip (a file without the element is valid all over the full
    image); nothing where all are 0."""
    from . import _sicdxml
    from .sidd import _hull
    v = np.asarray(a) != 0
    if not v.any():
        return
    if np.count_nonzero(~v) < 1e-3 * v.size:                    # (a few stray zeros are not a region left empty)
        full = sm.ImageData.FullImage
        n0, n1 = v.shape
        if full is not None and (int(full.NumRows), int(full.NumCols)) != (n0, n1):
            _sicdxml.valid_data(sm, [(0, 0), (0, n1 - 1), (n0 - 1, n1 - 1), (n0 - 1, 0)])
        return
    _sicdxml.valid_data(sm, _hull(v))


def _plane(out):
    """Grid center c (local), the grid dict project takes (centered on c) and the antenna phase centers of the pulses
    formed relative to c, of a form_cphd output."""
    nx, ny = np.shape(out['image'])
    e1, e2 = np.asarray(out['e1'], np.float64), np.asarray(out['e2'], np.float64)
    c = np.asarray(out['origin'], np.float64) + nx / 2.0 * out['spx'] * e1 + ny / 2.0 * out['spy'] * e2
    ant = 0.5 * (np.asarray(out['meta']['tx'], np.float64) + np.asarray(out['meta']['rcv'], np.float64)) - c
    if out.get('pulses') is not None:                   # the aperture formed (form_cphd's aperture=), as sicd_meta takes it
        ant = ant[int(out['pulses'][0]):int(out['pulses'][1])]
    return c, dict(nx=nx, ny=ny, spx=out['spx'], spy=out['spy'], e1=e1, e2=e2), ant


def _llh(x, meta):
    from .io import local_to_ecf, ecf_to_geodetic
    return ecf_to_geodetic(local_to_ecf(x, meta))


def _height(height, lat, lon):
    if not callable(height):
        return np.broadcast_to(height, np.shape(lat)).astype(np.float64)
    ok = np.isfinite(lat) & np.isfinite(lon)
    if np.all(ok):
        return np.broadcast_to(height(lat, lon), np.shape(lat)).astype(np.float64)
    out = np.full(np.shape(lat), np.nan)                        # a function is asked for places alone (one may index an array)
    if np.any(ok):
        out[ok] = height(lat[ok], lon[ok])
    return out


def locate(out, lat, lon, height=None):
    """Fractional pixel coordinates (i, j) [..., 2] at which the ground points (lat, lon in degrees) appear in a
    form_cphd image (range-Doppler projection onto its plane, layover included). height: the points' height above the
    WGS-84 ellipsoid in m, a number or an array; None: the points of the image plane at that latitude and longitude, so
    that locate(out, *geolocate(out, i, j)[:2]) is (i, j)."""
    from .io import geodetic_to_ecf, ecf_to_local
    c, grid, ant = _plane(out)
    if height is None:                                  # where the ellipsoid's normal at (lat, lon) meets the plane
        lat, lon = np.broadcast_arrays(np.asarray(lat, np.float64), np.asarray(lon, np.float64))
        a, b = (ecf_to_local(geodetic_to_ecf(lat, lon, np.full(lat.shape, h)), out['meta']) - c for h in (0.0, 1e3))
        n = np.cross(grid['e1'], grid['e2'])
        return project(a - (a @ n / ((b - a) @ n))[..., None] * (b - a), ant, **grid)
    lat, lon, h = np.broadcast_arrays(*(np.asarray(v, np.float64) for v in (lat, lon, height)))
    return project(ecf_to_local(geodetic_to_ecf(lat, lon, h), out['meta']) - c, ant, **grid)


_H_TOL = 2e-3            # m: a point is on the surface when its height is the surface's to this


def geolocate(out, i, j, height=None, iterations=10, tol=1e-4):
    """Latitude, longitude (degrees) and height above the WGS-84 ellipsoid (m) of pixels (i, j) (fractional, any
    shape) of a form_cphd image. height None: the pixel's own position on the image plane. A number, or a function
    dem(lat, lon) -> height (m) of arrays: the point on that surface which appears at the pixel, found on the circle
    of the pixel's range and Doppler cone angle at the aperture center (the inverse of locate).

    The search starts at the image plane: `iterations` Newton steps of at most 100 m along the circle, which settle within
    `tol` (m) on most scenes; points that need more are followed until they are on the surface to 2 mm, at any height
    the circle reaches. Where a surface lays over itself several of its points appear at the pixel, and one is returned.
    NaN, with a FastSARWarning that counts them, where the function gives no height at the point (off a DEM, in a gap of
    it) and where no point of the surface appears at the pixel: a number that the circle does not reach, or a vertical step
    of the surface, whose face the pixel shows and the function does not describe. Beside gaps in a DEM the search looks every
    12 m along the circle, and every 3 m where that has met a known height: an isolated patch of known heights narrower than that
    can be missed. A surface function is searched from 500 m below the ellipsoid up."""
    llh, why = _geolocate(out, i, j, height, iterations, tol)
    if why:
        _warnings.warn(f'geolocate: {why}')
    return llh


def _geolocate(out, i, j, height, iterations=10, tol=1e-4):
    """geolocate's result, and what to say of its NaN points (None: there is none)."""
    c, grid, ant = _plane(out)
    i, j = np.broadcast_arrays(np.asarray(i, np.float64), np.asarray(j, np.float64))
    p = (c + (i - grid['nx'] / 2.0)[..., None] * grid['spx'] * grid['e1']
         + (j - grid['ny'] / 2.0)[..., None] * grid['spy'] * grid['e2'])
    if height is None:
        return _llh(p, out['meta']), None
    a, v = _aperture(ant)
    x, bare, step = _on_surface(p, a + c, v, lambda x: _llh(x, out['meta']), height, iterations, tol)
    return _llh(x, out['meta']), _nan_note(np.size(i), bare, step, 'the height given is out of reach' if not callable(height) else None)


def _nan_note(n, bare, step, why=None):
    """The words for `bare` points without a height and `step` points without a place on the surface among n, or None."""
    parts = []
    if bare:
        parts.append(f'{bare} where the surface has no height (off a DEM, or in a gap of it)')
    if step:
        parts.append(f'{step} where ' + (why or 'no point of the surface appears (the face of a vertical step)'))
    return f'{bare + step} of {n} points have no position on the surface given and are NaN: ' + ' and '.join(parts) if parts else None


def _on_surface(p, a, v, llh, height, iterations=10, tol=1e-4):
    """The points of a surface that appear at the points p [..., 3] of an image plane: those of the same range and Doppler
    cone angle from the aperture center a with the direction of flight v (unit), on the circle about the track's line through
    p. llh(x) -> latitude, longitude, height above the ellipsoid; height: a number (or an array), or a function of latitude
    and longitude. The one relation between height and place that geolocate, the topographic phase of an interferogram and,
    in closed form, project use; along it a raised point moves across the line of sight and the track, which is along the
    line of sight's ground direction at broadside alone. -> (x, NaN where there is none; how many of those have no
    height; how many no point of the surface)."""
    q = a + ((p - a) @ v)[..., None] * v                       # circle center on the track's line, radius rho
    r = p - q
    rho = np.linalg.norm(r, axis=-1, keepdims=True)
    u = r / rho
    w = np.cross(v, u)

    def circle(q, rho, u, w, height):
        x = lambda t: q + rho * (np.cos(t)[..., None] * u + np.sin(t)[..., None] * w)

        def f(t):
            la, lo, h = llh(x(t))
            return h - _height(height, la, lo), h
        return x, f

    x, f = circle(q, rho, u, w, height)
    t = _newton(f, rho[..., 0], np.zeros(p.shape[:-1]), int(iterations), tol)
    v, hp = f(t)
    off = ~(np.abs(v) <= _H_TOL)
    if not off.any():
        return x(t), 0, 0
    # the points not there yet, on their own
    fixed = not callable(height)
    hs = np.broadcast_to(np.asarray(height, np.float64), p.shape[:-1])[off] if fixed else height
    qo, rh, uo, wo = q[off], rho[off], u[off], w[off]
    if fixed:
        # the height along the circle climbs from its lowest point to its highest: one crossing on the pixel's side
        up = _up_at(llh, x(np.zeros(p.shape[:-1]))[off])
        top = np.arctan2(np.einsum('ij,ij->i', wo, up), np.einsum('ij,ij->i', uo, up))
        lo, hi = (np.where(top >= 0, top - np.pi, top), np.where(top >= 0, top, top + np.pi))
        _, fo = circle(qo, rh, uo, wo, hs)
        s = _crossing(lambda s: fo(s)[0], lo, hi, np.zeros(lo.shape))
        bare = np.isnan(hs)
    else:
        s, bare = _settle(lambda k, s: circle(qo[k], rh[k], uo[k], wo[k], hs)[1](s), rh[:, 0], t[off], v[off], hp[off],
                          where=(lambda k, s: llh(circle(qo[k], rh[k], uo[k], wo[k], hs)[0](s)), height))
    t = np.array(t)
    t[off] = s
    none = ~np.isfinite(s)
    return x(t), int(np.count_nonzero(none & bare)), int(np.count_nonzero(none & ~bare))


def _up_at(llh, x):
    """Unit vectors [n, 3] along which the height above the ellipsoid climbs at the points x, by differences."""
    d = np.stack([llh(x + 10.0 * e)[2] - llh(x - 10.0 * e)[2] for e in np.eye(3)], -1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def _newton(f, rho, t, steps, tol):
    """At most `steps` Newton steps from the angles t on circles of radius rho (m) toward the zero of f(t)[0], the height above
    a surface; f(t)[1] is the height itself. Ends where every step is under tol (m)."""
    dt = 1e-6
    for _ in range(steps):
        (f0, h0), (f1, h1) = f(t), f(t + dt)
        # where the terrain's slope along the circle cancels the circle's own climb (steep walls facing the radar,
        # layover), Newton's derivative vanishes: step with the climb alone there, at most 100 m along the circle
        d, g = (f1 - f0) / dt, (h1 - h0) / dt
        d = np.where(np.isfinite(d) & (np.abs(d) > 0.1 * np.abs(g)), d, g)
        step = np.clip(f0 / d, -100.0 / rho, 100.0 / rho)
        t = t - step
        if np.max(np.abs(step) * rho) < tol:
            break
    return t


def _settle(f, rho, t, v, h, before=None, where=None):
    """The surface points on circles [n] that a first search has not reached. f(k, t): (height above the surface, height) of
    the points k at their angles t; t, v, h [n]: where the search stands and the two heights there; before: t and v of its
    last step but one, if it has them; where: (place(k, t) -> latitude, longitude and height, dem(lat, lon)), or None where the
    surface is one height a point. For those that stand over the surface secant steps, one evaluation each, in which a place
    without a height counts as as high as the surface where the point last met it; then, for every point left and each on its
    own, _scan over the heights the surface has, between the heights that its own way over the ground has
    under it (_ground). -> (t [n], NaN where
    the surface has no point; whether the point has no height at its place on the image plane [n])."""
    n = len(rho)
    t, bare = np.where(np.isfinite(t), t, 0.0), ~np.isfinite(v)
    k = np.flatnonzero(~bare)
    r, t1, v1, g, done = rho[k], t[k], v[k], (h - v)[k], np.zeros(n, bool)
    a, b = (np.full(len(k), np.nan),) * 2 if before is None else (before[0][k], before[1][k])
    known = g                                                   # the surface's height where the points last met it
    for _ in range(10):
        if not len(k):
            break
        with np.errstate(divide='ignore', invalid='ignore'):
            d = -v1 * (t1 - a) / (v1 - b)
        d = np.clip(np.where(np.isfinite(d), d, np.where(v1 > 0, 5.0, -5.0) / r), -300.0 / r, 300.0 / r)
        a, b, t1 = t1, v1, t1 + d
        z, hk = f(k, t1)
        ok = np.isfinite(z)
        g = np.where(ok, hk - z, g)
        v1 = np.where(ok, z, hk - g)
        end = np.abs(v1) <= _H_TOL
        t[k[ok & end]], done[k[ok & end]] = t1[ok & end], True
        m = ~end
        k, r, g, a, b, t1, v1 = k[m], r[m], g[m], a[m], b[m], t1[m], v1[m]
    t[~done] = np.nan
    left = np.flatnonzero(~done & (~bare if where is None else True))
    known = np.append(known, g)
    if not len(left):
        return t, bare
    # each point's whole way over the heights there are on Earth (and beyond, for a surface that is): the answer does not depend
    # on the heights that the other points of the call have met
    lo, hi = (known.min(), known.max()) if len(known) else (0.0, 0.0)
    full = (lo - 5000.0 if lo < -500.0 else -500.0, hi + 5000.0 if hi > 9000.0 else 9000.0)
    hgt = (lambda k, s: f(k, s)[1]) if where is None else (lambda k, s: where[0](k, s)[2])
    way = _way(hgt, left, rho[left])
    a, b = way(full[0]), way(full[1])
    if where is not None:
        under = _ground(where, left, a, b)
        pad = 30.0 + (2.0 * under.step if under.coarse else 0.0)         # (a summit stands above the lattice's highest sample)
        for _ in range(3):                          # then between the heights that its own way has under it, and once more
            lo, hi = under(a, b)
            m = np.isfinite(lo)
            left, lo, hi = left[m], np.maximum(lo[m] - pad, full[0]), np.minimum(hi[m] + pad, full[1])
            if not len(left):
                return t, bare
            under, way = under.of(m), way.of(m)
            a, b = way(lo), way(hi)
    t[left] = _scan(f, left, rho[left], a, b)
    return t, bare


class _way:
    """The heights along the circles k, h(k, t) = c + A cos t + B sin t to some metres (the ellipsoid's curve aside), as a function
    of a height (one, or one a circle) -> the angle at which each circle passes it on the pixel's side of its lowest and
    highest points, or the angle of that point where the circle does not reach it. of(m): the same for the circles m alone."""

    def __init__(self, h, k, rho):
        e = np.full(len(k), 1e-3)
        h0, h1, h2 = h(k, 0.0 * e), h(k, e), h(k, -e)
        B, A = (h1 - h2) / (2 * np.sin(e)), (h1 + h2 - 2 * h0) / (2 * (np.cos(e) - 1))
        top = np.arctan2(B, A)
        self.h, self.v = h, (k, h0, A, B, top, np.maximum(np.hypot(A, B), 1e-9), np.where(top >= 0, -1.0, 1.0))

    def of(self, m):
        w = object.__new__(_way)
        w.h, w.v = self.h, tuple(v[m] for v in self.v)
        return w

    def __call__(self, want):
        k, h0, A, B, top, size, side = self.v
        t, miss = np.zeros(len(k)), want - h0
        for _ in range(3):                                      # (the curve of the ellipsoid put right)
            t = top + side * np.arccos(np.clip((A * np.cos(t) + B * np.sin(t) + miss) / size, -1.0, 1.0))
            t = np.clip(t, -0.7, 0.7)
            miss = want - self.h(k, t)
        return t


class _ground:
    """The heights of a surface under the ways of the circles k over the ground between their angles a and b: looked up once, on a
    lattice of 8 m that lies along the ways. (a, b) -> the least and the greatest height beside the way of each circle between
    these angles, NaN where there is none; of(m): the same for the circles m alone. Where the lattice would be larger than the
    points' own samples it is made coarser, and gives the heights of the whole lattice to all."""

    def __init__(self, where, k, a, b, step=8.0):
        self.place, dem = where
        self.k = k
        at = self._at(a, b)
        m = 6371e3 * np.pi / 180.0
        lat, lon = float(np.mean(at[0][0])), float(at[0][1][0])
        mx = m * max(np.cos(np.radians(lat)), 1e-3)
        x, y = (np.stack(v) for v in zip(*((((lo - lon + 180.0) % 360.0 - 180.0) * mx, (la - lat) * m) for la, lo in at)))
        d = np.array([np.median(x[-1] - x[0]), np.median(y[-1] - y[0])])
        d = d / np.linalg.norm(d) if np.linalg.norm(d) > 0 else np.array([1.0, 0.0])
        self.frame = lat, lon, m, mx, d
        p, q, self.coarse = x * d[0] + y * d[1], y * d[0] - x * d[1], False
        while (np.ptp(p) / step + 4) * (np.ptp(q) / step + 4) > 64 * len(k) + 1000000:
            step, self.coarse = 2 * step, True
        p0, q0 = np.floor(p.min() / step) - 1, np.floor(q.min() / step) - 1
        n0, n1 = int(np.ceil(p.max() / step) + 2 - p0), int(np.ceil(q.max() / step) + 2 - q0)
        i, j = (np.arange(n0) + p0)[:, None] * step, (np.arange(n1) + q0) * step
        h = _height(dem, np.clip(lat + (i * d[1] + j * d[0]) / m, -90.0, 90.0).ravel(), ((lon + (i * d[0] - j * d[1]) / mx + 180.0) % 360.0 - 180.0).ravel())
        self.step, self.origin, self.shape = step, (p0, q0), (n0, n1)
        ok = np.isfinite(h)
        self.whole = (float(h[ok].min()), float(h[ok].max())) if ok.any() else (np.nan, np.nan)
        # the greatest height, and the greatest of the heights' negatives, over 1, 2, 4, ... of the lattice's lines along the ways
        self.levels = [np.where(ok, np.stack([h, -h]), -np.inf).reshape(2, n0, n1).astype(np.float32)]

    def _at(self, a, b):
        """Latitude and longitude at points of the ways: the ends, and three between (near the horizontal a way turns back)."""
        return [self.place(self.k, a + (b - a) * u)[:2] for u in (0.0, 0.25, 0.5, 0.75, 1.0)]

    def of(self, m):
        g = object.__new__(_ground)
        g.__dict__.update(self.__dict__, k=self.k[m])
        return g

    def __call__(self, a, b):
        if self.coarse or not np.isfinite(self.whole[0]):
            return tuple(np.full(len(self.k), v) for v in self.whole)
        lat, lon, m, mx, d = self.frame
        x, y = (np.stack(v) for v in zip(*((((lo - lon + 180.0) % 360.0 - 180.0) * mx, (la - lat) * m) for la, lo in self._at(a, b))))
        p, q = (x * d[0] + y * d[1]) / self.step - self.origin[0], (y * d[0] - x * d[1]) / self.step - self.origin[1]
        n0, n1 = self.shape
        cut = lambda v, n: np.clip(v, 0, n - 1).astype(np.int64)
        i0, i1, j0, j1 = cut(np.floor(p.min(0)) - 1, n0), cut(np.ceil(p.max(0)) + 1, n0), cut(np.floor(q.min(0)) - 1, n1), cut(np.ceil(q.max(0)) + 1, n1)
        level = np.floor(np.log2(i1 - i0 + 1)).astype(np.int64)
        while len(self.levels) <= int(level.max()):
            v, w = self.levels[-1], 1 << (len(self.levels) - 1)
            u = v.copy()
            np.maximum(v[:, :-w], v[:, w:], out=u[:, :-w])
            self.levels.append(u)
        best = np.full((2, len(self.k)), -np.inf, np.float32)
        for l in np.unique(level):
            g = np.flatnonzero(level == l)
            for r in range(int((j1[g] - j0[g]).max()) + 1):     # line by line across the way, few
                j = np.minimum(j0[g] + r, j1[g])
                for i in (i0[g], i1[g] + 1 - (1 << int(l))):
                    best[:, g] = np.maximum(best[:, g], self.levels[l][:, i, j])
        hi, lo = best[0].astype(np.float64), -best[1].astype(np.float64)
        none = ~np.isfinite(hi)
        return np.where(none, np.nan, lo), np.where(none, np.nan, hi)


def _look(f, k, rho, a, b, step):
    """The surface on the circles k between their angles a and b, at every `step` metres (at whole multiples of it from the image
    plane's point, so that a point's samples are its own): where the height above it changes sign between two samples, nearest to
    the image plane first. -> t (NaN: none), the angle of the sample closest to the surface and its distance from it (m; inf
    where no sample has a height)."""
    lo, hi = np.minimum(a, b) * rho / step, np.maximum(a, b) * rho / step
    n0, n1 = np.floor(lo).astype(np.int64), np.ceil(hi).astype(np.int64)
    m = int((n1 - n0).max()) + 1
    t = (n0[:, None] + np.arange(m)) * (step / rho)[:, None]
    z = np.full(t.shape, np.nan)
    own = np.arange(m) <= (n1 - n0)[:, None]
    z[own] = f(np.repeat(k, (n1 - n0) + 1), t[own])[0]
    out, i = np.full(len(k), np.nan), np.arange(len(k))
    far = np.where(np.sign(z[:, 1:]) * np.sign(z[:, :-1]) <= 0, np.minimum(np.abs(t[:, 1:]), np.abs(t[:, :-1])), np.inf)
    for _ in range(4):
        c = np.argmin(far, 1)
        q = np.flatnonzero(np.isfinite(far[i, c]) & np.isnan(out))
        if not len(q):
            break
        c = c[q]
        out[q] = _crossing(lambda s: f(k[q], s)[0], t[q, c], t[q, c + 1], 0.5 * (t[q, c] + t[q, c + 1]))
        far[q, c] = np.inf
    near = np.where(np.isfinite(z), np.abs(z), np.inf)
    c = np.argmin(near, 1)
    return out, t[i, c], near[i, c]


def _blocks(n, size=2000000):
    """Slices of points in their order, each of about `size` samples in all: n samples a point, the longest first."""
    order = np.argsort(-n, kind='stable')
    at = 0
    while at < len(order):
        k = max(1, int(size // max(int(n[order[at]]), 1)))
        yield order[at:at + k]
        at += k


def _scan(f, k, rho, a, b):
    """The surface's points on the circles k between the angles a and b, looked for (_look) at every 12 m; where no two neighbors
    tell (the surface has gaps), at every 3 m, then at every 1.5 m about the sample closest to the surface, and from the closest of
    those by secant steps. -> t, NaN where the surface is not met."""
    out, at, near = np.full(len(k), np.nan), np.zeros(len(k)), np.full(len(k), np.inf)
    length = np.abs(b - a) * rho
    for step in (12.0, 3.0):
        m = np.flatnonzero(np.isnan(out) & (np.isfinite(near) | (step == 12.0)))
        for q in _blocks(length[m] / step + 2):
            q = m[q]
            out[q], at[q], near[q] = _look(f, k[q], rho[q], a[q], b[q], step)
    m = np.flatnonzero(np.isnan(out) & np.isfinite(near))
    for q in _blocks((6.0 + 4.0 * near[m]) / 1.5 + 2) if len(m) else ():
        q = m[q]
        w = (3.0 + 2.0 * near[q]) / rho[q]
        out[q], t1, _ = _look(f, k[q], rho[q], at[q] - w, at[q] + w, 1.5)
        l = np.isnan(out[q])
        q, t1 = q[l], t1[l]
        if not len(q):
            continue
        dt = 0.05 / rho[q]
        for _ in range(8):                                                 # the slope from whichever side has a height
            z, z1, z0 = f(k[q], t1)[0], f(k[q], t1 + dt)[0], f(k[q], t1 - dt)[0]
            with np.errstate(divide='ignore', invalid='ignore'):
                d = np.clip(z / np.where(np.isfinite(z1), z1 - z, z - z0) * dt, -3.0 / rho[q], 3.0 / rho[q])
            t1 = np.where((np.abs(z) <= _H_TOL) | ~np.isfinite(d), t1, t1 - d)
        out[q] = np.where(np.abs(f(k[q], t1)[0]) <= _H_TOL, t1, np.nan)
    return out


def _crossing(f, lo, hi, t):
    """The zero of f [n] between lo and hi, where it changes sign once: secant steps kept inside the bracket, halved where
    they stall. NaN where f has one sign at both ends or its value at the end is not on the surface (a step)."""
    flo, fhi = f(lo), f(hi)
    none = ~(np.sign(flo) * np.sign(fhi) <= 0)
    lo, hi, t = np.array(lo, np.float64), np.array(hi, np.float64), np.array(t, np.float64)
    ft = f(t)
    for k in range(200):
        left = np.sign(ft) == np.sign(flo)
        lo, flo, hi, fhi = np.where(left, t, lo), np.where(left, ft, flo), np.where(left, hi, t), np.where(left, fhi, ft)
        with np.errstate(divide='ignore', invalid='ignore'):
            s = lo - flo * (hi - lo) / (fhi - flo)
        mid = 0.5 * (lo + hi)
        s = np.where(np.isfinite(s) & (s > lo) & (s < hi) & (k % 3 != 2), s, mid)
        done = (np.abs(ft) <= 1e-6) | (hi - lo <= 1e-15 * np.maximum(np.abs(mid), 1e-3)) | none
        if done.all():
            break
        t = np.where(done, t, s)
        ft = np.where(done, ft, f(t))
    return np.where(none | ~(np.abs(ft) <= _H_TOL), np.nan, t)


def _utm(lat, lon):
    return f'EPSG:{(32600 if lat >= 0 else 32700) + int((lon + 180) // 6) % 60 + 1}'


def _looks(shape, got, looks):
    """The integer look factors (la, lr) between an image of `shape` and data of shape `got` multilooked from it."""
    if len(got) != 2 or not all(0 < m <= n for n, m in zip(shape, got)):
        raise ValueError(f'geocode_image: data of shape {tuple(got)} is not on the image grid {tuple(shape)} nor multilooked from it')
    if looks is not None:
        try:
            la, lr = (int(v) for v in looks)
            fits = (la, lr) == tuple(looks) and la > 0 and lr > 0 and (shape[0] // la, shape[1] // lr) == tuple(got)
        except (TypeError, ValueError):
            fits = False
        if not fits:
            raise ValueError(f'geocode_image: looks={looks!r} does not take an image of {tuple(shape)} pixels to data of shape {tuple(got)} '
                             '(looks: the whole factors (la, lr) given to multilook)')
        return la, lr
    big = tuple(n // m for n, m in zip(shape, got))
    small = tuple(n // (m + 1) + 1 for n, m in zip(shape, got))
    if small != big:
        _warnings.warn(f'geocode_image: data of shape {tuple(got)} from an image of {tuple(shape)} pixels fits {small[0]} to {big[0]} by '
                       f'{small[1]} to {big[1]} looks; {big[0]} by {big[1]} are taken, and with other factors the map is stretched by up to '
                       f'{100 * max(b / s - 1 for b, s in zip(big, small)):.0f}%. Give looks=(la, lr)')
    return big


def geocode_image(out, data=None, *, spacing=None, crs=None, height=None, order=1, looks=None):
    """Resample a form_cphd image, or data derived from it, onto a north-up map grid with terrain correction.

    data: an array on the image grid [nx, ny] (default |image|), or multilooked from it by integer factors
    (multilook(img, la, lr): its pixel (k, l) is the mean over pixels k la .. k la + la - 1 and l lr ...); real or
    complex. looks: those factors (la, lr); without them they are taken from the shapes, which leave them open beyond
    about the square root of the image's pixels on an axis (1,000 pixels in 25 rows are 39 looks or 40): the
    largest that fit are then taken, with a FastSARWarning. crs: the map's coordinate reference system, default the UTM zone of the scene center; 'EPSG:4326' for
    longitude and latitude. spacing: the map's pixel size in crs units, one number or (x, y); default the data's
    coarser pixel spacing (for EPSG:4326 converted to degrees of longitude and latitude at the scene). height:
    the surface (m above the WGS-84 ellipsoid) the map lies on: a number, a function dem(lat, lon) -> height
    (a DEM), or None for the ellipsoid height of the image center. order: 1 bilinear, 0 nearest. Every map pixel
    center is projected through its range and Doppler onto the image plane (locate), so scatterers on the surface
    land at their true map position; NaN where the image has no data. Other crs than EPSG:4326 need rasterio.

    -> dict(data [rows, cols] (row 0 north), transform (rasterio Affine, or its 6 coefficients without rasterio;
    pixel corners), crs), the arguments of write_geotiff."""
    img = np.abs(out['image']) if data is None else np.asarray(data)
    nx, ny = np.shape(out['image'])
    l1, l2 = _looks((nx, ny), img.shape, looks)
    if height is None:
        height = float(geolocate(out, nx / 2.0, ny / 2.0)[2])
    lat0, lon0, _ = (float(v) for v in geolocate(out, nx / 2.0, ny / 2.0))
    crs = _utm(lat0, lon0) if crs is None else crs
    geo = str(crs).upper() in ('EPSG:4326', 'OGC:CRS84')
    if geo:
        fwd = inv = lambda xs, ys: (np.asarray(xs, np.float64), np.asarray(ys, np.float64))
    else:
        _deps.require('rasterio')
        from rasterio.warp import transform as warp
        fwd = lambda lon, lat: tuple(np.asarray(v) for v in warp('EPSG:4326', crs, np.ravel(lon), np.ravel(lat)))
        inv = lambda xs, ys: tuple(np.asarray(v) for v in warp(crs, 'EPSG:4326', np.ravel(xs), np.ravel(ys)))
    # map extent: the image's edges, on the plane and on the surface
    a, b = np.linspace(-0.5, nx - 0.5, 33), np.linspace(-0.5, ny - 0.5, 33)
    I = np.concatenate([a, np.full(33, nx - 0.5), a, np.full(33, -0.5)])
    J = np.concatenate([np.full(33, -0.5), b, np.full(33, ny - 0.5), b])
    ll = [geolocate(out, I, J), _geolocate(out, I, J, height)[0]]
    if callable(height):                                           # relief inside the image can reach past its edges' map
        k = np.meshgrid(a, b, indexing='ij')
        ll.append([v.ravel() for v in _geolocate(out, *k, height)[0]])
    xs, ys = (np.concatenate(v) for v in zip(*(fwd(g[1], g[0]) for g in ll)))
    ok = np.isfinite(xs) & np.isfinite(ys)                         # edge pixels off the DEM (NaN) do not set the extent
    xs, ys = xs[ok], ys[ok]
    if spacing is None:
        d = max(out['spx'] * l1, out['spy'] * l2)
        spacing = (d / (111320.0 * np.cos(np.radians(lat0))), d / 111132.0) if geo else d
    dx, dy = (spacing, spacing) if np.isscalar(spacing) else spacing
    x0, y1 = np.floor(xs.min() / dx) * dx, np.ceil(ys.max() / dy) * dy
    ncol, nrow = int(np.ceil((xs.max() - x0) / dx)), int(np.ceil((y1 - ys.min()) / dy))
    res = np.full((nrow, ncol), np.nan, np.result_type(img.dtype, np.float32))
    rows = max(1, (1 << 20) // ncol)                               # a million map pixels at a time
    for r0 in range(0, nrow, rows):
        X, Y = np.meshgrid(x0 + (np.arange(ncol) + 0.5) * dx, y1 - (np.arange(r0, min(nrow, r0 + rows)) + 0.5) * dy)
        lon, lat = (v.reshape(X.shape) for v in inv(X, Y))
        ij = locate(out, lat, lon, _height(height, lat, lon))
        ij = (ij - [(l1 - 1) / 2.0, (l2 - 1) / 2.0]) / [l1, l2]
        res[r0:r0 + len(X)] = sample(img, ij, order)
    try:
        from rasterio.transform import Affine
        tr = Affine(dx, 0.0, x0, 0.0, -dy, y1)
    except ImportError:
        tr = (dx, 0.0, x0, 0.0, -dy, y1)
    return dict(data=res, transform=tr, crs=crs)


def read_dem(path, offset=0.0):
    """A DEM GeoTIFF (any crs), or a list of tiles, as the function dem(lat, lon) -> height that geolocate and
    geocode_image take: bilinear between posts, NaN outside, plus offset. DEMs often give heights above the geoid
    (Copernicus DEM: EGM2008); offset, the geoid's height above the ellipsoid at the scene, makes them ellipsoid
    heights. The whole raster is read into memory. Tiles on one grid (the same crs and post spacing, their posts
    aligned: the adjacent tiles of Copernicus GLO-30 at a latitude) are joined into one raster, so that the
    interpolation runs across their seams; others are tried in turn, the first that covers a point giving its
    height. Needs rasterio."""
    _deps.require('rasterio')
    import rasterio
    from rasterio.warp import transform as warp
    rasters = []
    for p in (path if isinstance(path, (list, tuple)) else [path]):
        with rasterio.open(p) as src:
            rasters.append((src.read(1, masked=True).astype(np.float64).filled(np.nan), src.transform, src.crs))
    rasters = _join(rasters)

    def one(z, tr, crs):
        def dem(lat, lon):
            lat, lon = np.broadcast_arrays(np.asarray(lat, np.float64), np.asarray(lon, np.float64))
            x, y = lon, lat
            if not crs.is_geographic:
                x, y = (np.reshape(v, lat.shape) for v in warp('EPSG:4326', crs, lon.ravel(), lat.ravel()))
            it = ~tr                              # the coefficients, not affine's '*' on arrays (deprecated)
            col, row = it.a * x + it.b * y + it.c, it.d * x + it.e * y + it.f
            return sample(z, np.stack([row - 0.5, col - 0.5], -1)) + offset
        return dem
    tiles = [one(*r) for r in rasters]
    if len(tiles) == 1:
        return tiles[0]

    def dem(lat, lon):
        h = tiles[0](lat, lon)
        for t in tiles[1:]:
            h = np.where(np.isfinite(h), h, t(lat, lon))
        return h
    return dem


def _join(rasters):
    """Rasters (z, transform, crs) that share a grid, joined into one on the union of their extents (NaN where none
    has data; where they overlap the first one's data); the others as they are, after it, in their order."""
    if len(rasters) < 2:
        return rasters
    z0, t0, c0 = rasters[0]
    a, e = t0.a, t0.e
    same, rest = [], []
    for z, t, c in rasters:
        i, j = (t.f - t0.f) / e, (t.c - t0.c) / a                          # the tile's first post in rows, columns
        ok = (c == c0 and t.b == 0 and t.d == 0 and t0.b == 0 and t0.d == 0 and abs(t.a - a) <= 1e-9 * abs(a)
              and abs(t.e - e) <= 1e-9 * abs(e) and abs(i - round(i)) < 1e-6 and abs(j - round(j)) < 1e-6)
        (same if ok else rest).append((z, int(round(i)), int(round(j))))
    if len(same) < 2:
        return rasters
    i0, j0 = min(q[1] for q in same), min(q[2] for q in same)
    n = max(q[1] + q[0].shape[0] for q in same) - i0, max(q[2] + q[0].shape[1] for q in same) - j0
    big = np.full(n, np.nan)
    for z, i, j in same[::-1]:                                              # the first one's data last: it wins
        view = big[i - i0:i - i0 + z.shape[0], j - j0:j - j0 + z.shape[1]]
        np.copyto(view, z, where=np.isfinite(z))
    return [(big, t0 * t0.translation(j0, i0), c0)] + [r for r in rasters if not any(r[0] is q[0] for q in same)]
