"""Radiometric quality model of a CPHD collection and the processing areas that follow from it.

The radar generalized image quality equation (RGIQE) predicts an RNIIRS rating from the information density of an
image, bandwidth_area * log2(1 + SNR), with bandwidth_area = |Row.ImpRespBW * Col.ImpRespBW * cos(SlopeAng)| in
cycles^2 / m^2 (the ground-plane area of the image's spatial-frequency support). The four functions rniirs,
information_density, snr_to_rniirs and rniirs_to_snr reproduce sarpy 2.1.1 (sarpy.processing.sicd.rgiqe), including
its linear branch at low information density.

Radiometry models the signal-to-noise ratio of a uniformly weighted backprojection image over the ground. With
N = pulses x samples phase-history values, a 1 m^2 point at the scene reference point has the per-sample power PTRef
and adds coherently to N^2 PTRef, while thermal noise of per-sample power PN adds to N PN, so the noise-equivalent
sigma zero is

    NESZ(x) = PN * bandwidth_area / (N * PTRef * G(x)),

G the two-way antenna gain at the ground point x relative to the reference point, averaged over the aperture as
(mean pulse amplitude gain)^2 and including the (R_ref / R)^4 spreading loss. The image is not corrected for the
antenna pattern: its impulse response and its noise level are the same everywhere and the signal fades toward the
edges, so RNIIRS varies over the image through the SNR alone. area_mask and area_bounds turn the model into the
region to process: the tasked area, the area at least as good as the tasked one, the area above a given RNIIRS, or
the area out to black.

Two reference signals. An RNIIRS is a rating against a fixed reference scene, the RGIQE's: a sigma zero of 0 dB for a
co-polarized channel and -6.02 dB for a cross-polarized one, sarpy's convention, so that an RNIIRS computed here is
the one sarpy's PREDICTED_RNIIRS states for the same image. The edge of the 'black' area is a statement about the
ground itself: where terrain of an ordinary brightness, black_sigma0_db (-10 dB by default), no longer stands above
the noise and the ambiguities, that is, where the noise-equivalent sigma zero plus the ambiguity level reaches
black_sigma0_db. The two therefore differ by the 10 dB between the references: 'black' ends where the SNR of the
RGIQE's reference scene is about 10 dB, not 0 dB.

Calibration. The same levels tie the image's pixel power to RCS and sigma zero: calibration gives the content of the
SICD Radiometric block (the noise level and the four scale factor polynomials) for an image of a collection whose
file states PTRef, and reference_levels says what a file states.
"""
import os

import numpy as np
from . import _warnings


__all__ = ['rniirs', 'information_density', 'snr_to_rniirs', 'rniirs_to_snr', 'Radiometry', 'area_mask', 'area_bounds',
           'reference_levels', 'support_area', 'clutter_gain', 'calibration']

C = 299792458.0
RNIIRS_FIT = (3.4761, 0.4357)          # RNIIRS = a0 + a1 log2(information density), sarpy's fit of 2022-02-01
_FLOOR_DB = 15.0                       # one-way depth below the peak to which an antenna gain polynomial is trusted
_NOISE_BLOCKS, _NOISE_BLOCK_PULSES = 4, 128
_NOISE_BUDGET = 8e6                    # about the most phase-history samples the noise measurement transforms
_FOOTPRINT_RATIO = 0.4                 # measured against modeled beam center, in half-power radii: beyond it, they disagree
_FOOTPRINT_CLUTTER = 4.0               # least clutter over the noise floor (power ratio) for the footprint's width
_CELL_SAMPLES = 1000                   # least number of power samples averaged into a cell of the range-Doppler map
_MOVING_SRP = 1.0                      # spread of the pulses' scene reference points (m) beyond which the beam moves
_FOOTPRINT_TURN = 0.2                  # most a moving beam's center may turn between the measured blocks, half-power radii


def _transition():
    a0, a1 = RNIIRS_FIT
    t = np.exp(1 - np.log(2) * a0 / a1)
    return t, a1 / (t * np.log(2))


def rniirs(information_density):
    """RNIIRS of an information density (cycles^2 / m^2 times bits): a0 + a1 log2(d) above the transition density
    exp(1 - ln(2) a0 / a1), and the tangent line through the origin below it, which keeps the rating positive."""
    a0, a1 = RNIIRS_FIT
    t, slope = _transition()
    d = np.asarray(information_density, np.float64)
    out = np.where(d > t, a0 + a1 * np.log2(np.where(d > t, d, t)), slope * d)
    return float(out) if out.ndim == 0 else out


def information_density(rniirs):
    """The information density that gives an RNIIRS: the inverse of rniirs()."""
    a0, a1 = RNIIRS_FIT
    t, slope = _transition()
    r = np.asarray(rniirs, np.float64)
    out = np.where(r > slope * t, np.exp2((r - a0) / a1), r / slope)
    return float(out) if out.ndim == 0 else out


def snr_to_rniirs(bandwidth_area, snr):
    """RNIIRS of an image with the bandwidth area (cycles^2 / m^2) and the signal-to-noise power ratio snr."""
    return rniirs(np.asarray(bandwidth_area, np.float64) * np.log2(1 + np.asarray(snr, np.float64)))


def rniirs_to_snr(bandwidth_area, rniirs):
    """The signal-to-noise power ratio an image of the bandwidth area needs for an RNIIRS: the inverse of
    snr_to_rniirs()."""
    with np.errstate(over='ignore'):                                # an RNIIRS out of reach needs an infinite ratio
        out = np.exp2(np.asarray(information_density(rniirs), np.float64) / np.asarray(bandwidth_area, np.float64)) - 1
    return float(out) if out.ndim == 0 else out


def _find(seq, key):
    return next((a for a in (seq or []) if str(a.Identifier) == str(key)), None)


def _pvp(pv, name):
    """A per-vector parameter as a float array [P] or [P, n]."""
    a = pv[name]
    if a.dtype.names:
        a = np.stack([a[n] for n in a.dtype.names], -1)
    return np.asarray(a, np.float64)


def _held_window(w1, w2, h1, h2):
    """A pulse's delay window (s, two-way, from its scene reference point's echo) as the samples hold it, from the
    window a file states, w1 to w2, and the period the samples hold, h1 to h2 (about the reference point). Producers
    fill TOA1 and TOA2 differently (io.range_window), while the samples of all of them lie about the reference
    point: a window about the reference point in Umbra's files and Capella's spotlights, which is taken as stated;
    one that starts at the reference point in ICEYE's (0 to 2,809 m, where the samples hold 3,050 m about it with a
    gap of 241 m in the range profile at the period's edges); one beyond the samples in the 2022 Capella dynamic
    stripmap (4.1 to 7.1 km for 1.3 km held). A stated window that reaches beyond the period and does not hold the
    reference point in its middle 80% is moved: one as wide, about the period's center, is taken. Any other is taken
    as stated. Both are cut to the period.
    -> ((lower, upper) [P], where the stated window was moved (bool [P]))."""
    w1, w2 = np.asarray(w1, np.float64), np.asarray(w2, np.float64)
    h1 = np.broadcast_to(np.asarray(h1, np.float64), w1.shape)
    h2 = np.broadcast_to(np.asarray(h2, np.float64), w1.shape)
    edge = 0.1 * (w2 - w1)
    holds = ((w1 + edge <= 0) & (w2 - edge >= 0)) | ((w1 >= h1) & (w2 <= h2))
    c, half = 0.5 * (h1 + h2), 0.5 * (w2 - w1)
    a, b = np.where(holds, w1, c - half), np.where(holds, w2, c + half)
    return (np.maximum(a, h1), np.minimum(b, h2)), ~holds


class _Rows:
    """The rows `rows` of a history [pulses, samples] read as if they were the whole of it (h[a:b, c:d] gives the
    rows rows[a:b]): the pulses of a read that hold a vector of the file, where the reader filled empty slots."""

    def __init__(self, history, rows):
        self.history, self.rows = history, np.asarray(rows)
        self.shape = (len(self.rows), np.shape(history)[1])

    def __getitem__(self, key):
        r, c = key if isinstance(key, tuple) else (key, slice(None))
        return self.history[self.rows[r], c]


def _poly1(p, t):
    return np.polynomial.polynomial.polyval(t, np.atleast_1d(np.asarray(p.get_array(), np.float64)))


def _xyz_poly(p, t):
    return np.stack([_poly1(getattr(p, c), t) for c in 'XYZ'], -1)


def antenna_frames(m, par, pv, fi, t_tx, t_rcv, R):
    """The antenna block of a CPHD 1.x file at its pulses fi (the file's numbers) at times t_tx and t_rcv: for 'tx'
    and 'rcv', (pattern entry, X axes [n, 3] and Y axes [n, 3] (unit, local frame: ECF rotated by R), electrical
    boresight steering [n, 2] (DCX, DCY), where the axes come from), or None where the file has no usable block.
    The mechanical boresight is X x Y and the electrical one has the direction cosines of the steering on X and Y."""
    ant, pa = getattr(m, 'Antenna', None), getattr(par, 'Antenna', None)
    if ant is None or pa is None:
        return None
    names, R = pv.dtype.names, np.asarray(R, np.float64)
    out = {}
    for k, K, t in (('tx', 'Tx', t_tx), ('rcv', 'Rcv', t_rcv)):
        pat = _find(getattr(ant, 'AntPattern', None), getattr(pa, K + 'APATId', None))
        apc = _find(getattr(ant, 'AntPhaseCenter', None), getattr(pa, K + 'APCId', None))
        acf = _find(getattr(ant, 'AntCoordFrame', None), getattr(apc, 'ACFId', None))
        pvp_axes = K + 'ACX' in names and K + 'ACY' in names
        if pat is None or (acf is None and not pvp_axes):
            return None
        if pvp_axes:
            ax, ay = _pvp(pv, K + 'ACX')[fi], _pvp(pv, K + 'ACY')[fi]
            how = 'per-pulse antenna axes'
        else:
            ax, ay = _xyz_poly(acf.XAxisPoly, t), _xyz_poly(acf.YAxisPoly, t)
            how = 'antenna axis polynomials'
        ax, ay = ax @ R.T, ay @ R.T
        ax, ay = ax / np.linalg.norm(ax, axis=1, keepdims=True), ay / np.linalg.norm(ay, axis=1, keepdims=True)
        ebp = getattr(pat, 'EB', None)
        if K + 'EB' in names:
            eb = _pvp(pv, K + 'EB')[fi].reshape(len(fi), 2)
        elif ebp is not None and getattr(ebp, 'DCXPoly', None) is not None:
            eb = np.stack([_poly1(ebp.DCXPoly, t), _poly1(ebp.DCYPoly, t)], -1) * np.ones((len(fi), 1))
        else:
            eb = np.zeros((len(fi), 2))
        out[k] = (pat, ax, ay, eb, how)
    return out


class _Pattern:
    """A one-way antenna gain (dB, up to a constant) over direction cosines, held as a table read bilinearly, with
    its edge values beyond the table. A gain polynomial is trusted from its peak outward until it has fallen
    _FLOOR_DB or turns upward again, and keeps its value at that boundary beyond it (polynomials fitted to a main
    lobe diverge outside the lobe)."""

    def __init__(self, table, x0, y0, xss, yss, clamp=None):
        self.table, self.clamp = np.ascontiguousarray(table, np.float64), clamp
        self.x0, self.y0, self.xss, self.yss = float(x0), float(y0), float(xss), float(yss)

    @classmethod
    def from_poly(cls, coef, n=513):
        c = np.atleast_2d(np.asarray(coef, np.float64))
        if c.size == 1 or not np.any(c.ravel()[1:]):
            return None                                             # a constant: no pattern
        pv2 = np.polynomial.polynomial.polyval2d
        phi = np.linspace(-np.pi, np.pi, 721)
        r = np.r_[0.0, np.logspace(-6, 0, 1201)]
        g = pv2(np.outer(np.cos(phi), r), np.outer(np.sin(phi), r), c)
        drop = np.maximum.accumulate(g, axis=1) - g
        rows, low = np.arange(len(phi)), drop >= _FLOOR_DB
        j = np.maximum(low.argmax(1), 1)                            # the floor, at the radius where it is crossed
        d0, d1 = drop[rows, j - 1], drop[rows, j]
        rt = np.where(low.any(1), r[j - 1] + (r[j] - r[j - 1]) * (_FLOOR_DB - d0) / np.maximum(d1 - d0, 1e-300), 1.0)
        up = np.zeros(g.shape, bool)
        up[:, 1:] = (g[:, 1:] > g[:, :-1] + 1e-9) & (drop[:, :-1] > 1e-9)       # rising again after a fall
        rt = np.where(up.any(1), np.minimum(rt, r[np.maximum(up.argmax(1) - 1, 0)]), rt)
        xm, ym = 1.02 * float((rt * np.abs(np.cos(phi))).max()), 1.02 * float((rt * np.abs(np.sin(phi))).max())
        x, y = np.linspace(-xm, xm, n), np.linspace(-ym, ym, n)
        X, Y = np.meshgrid(x, y, indexing='ij')
        rr = np.hypot(X, Y)
        lim = np.interp(np.arctan2(Y, X), phi, rt)
        s = np.minimum(1.0, lim / np.maximum(rr, 1e-30))
        return cls(pv2(X * s, Y * s, c), -xm, -ym, x[1] - x[0], y[1] - y[0], clamp=rr > lim)

    @classmethod
    def from_array(cls, gain, x0, y0, xss, yss):
        g = np.array(gain, np.float64)
        if g.ndim != 2 or min(g.shape) < 2 or np.ptp(g[np.isfinite(g)]) == 0:
            return None
        g[~np.isfinite(g)] = g[np.isfinite(g)].min()
        return cls(g, x0, y0, xss, yss)

    def __call__(self, dx, dy, clamped=False):
        from scipy.ndimage import map_coordinates
        ij = np.stack([(dx - self.x0) / self.xss, (dy - self.y0) / self.yss])
        g = map_coordinates(self.table, ij, order=1, mode='nearest')
        if not clamped:
            return g
        n1, n2 = self.table.shape
        out = (ij[0] < 0) | (ij[0] > n1 - 1) | (ij[1] < 0) | (ij[1] > n2 - 1)
        if self.clamp is not None:
            k = np.clip(np.rint(ij), 0, [[n1 - 1], [n2 - 1]]).astype(np.intp)
            out |= self.clamp[k[0], k[1]]
        return g, out


def _parameters(m, meta, ch):
    """The Channel.Parameters entry of the channel that meta describes (by its identifier, else by index), or None."""
    pars = getattr(getattr(m, 'Channel', None), 'Parameters', None)
    par = _find(pars, meta.get('channel')) if meta.get('channel') is not None else None
    if par is None:
        par = pars[ch] if pars is not None and len(pars) > ch else None
    return par


def reference_levels(cphd_path, meta, channel=0):
    """(PTRef, PNRef / BNRef) of the channel of a CPHD file that meta (read_cphd's) describes: the per-sample power
    of a 1 m^2 point target at the scene reference point, and the noise power per sample. None for a level the file
    does not state. A file with PTRef supports the radiometric calibration of its image (calibration); with PNRef
    as well, its noise level needs no measurement."""
    if hasattr(cphd_path, 'cphd_meta'):
        r = cphd_path
    else:
        from .io import _open_cphd
        r = _open_cphd(str(cphd_path))
    ch = int(meta.get('channel_index', channel))
    return _levels(r, _parameters(r.cphd_meta, meta, ch), ch)


def _toa(r, ch):
    """The frequency grid the reader makes of a time-of-arrival channel (io._toa_grid), or None for a
    frequency-domain file."""
    m = r.cphd_meta
    if str(getattr(getattr(m, 'Global', None), 'DomainType', 'FX')) != 'TOA':
        return None
    from .io import _toa_grid
    return _toa_grid(r, ch, int(m.Data.Channels[ch].NumSamples))


def _levels(r, par, ch):
    """(PTRef, PNRef / BNRef) of a channel as the levels of its frequency samples, None for one the file does not
    state. A time-of-arrival file states them for its own domain (CPHD 1.0.1, sections 7.2.9 and 7.2.10): PTRef is
    the power at the peak of the compressed point, PNRef the noise power of a delay sample, on the fraction BNRef of
    the sample bandwidth. The reader makes K frequency samples of a vector of N delay samples, each delay sample
    their plain sum (fastsar.toa): a point of peak power PTRef has PTRef / K^2 in each of them, and noise of power
    PNRef on BNRef N of the transform's N frequencies has PNRef / (BNRef N) in each."""
    pt = getattr(getattr(par, 'TgtRefLevel', None), 'PTRef', None)
    nl = getattr(par, 'NoiseLevel', None)
    pn = getattr(nl, 'PNRef', None)
    pt = None if pt is None else float(pt)
    pn = None if pn is None else float(pn) / float(getattr(nl, 'BNRef', None) or 1.0)
    tg = _toa(r, ch) if pt is not None or pn is not None else None
    if tg is not None:
        pt = None if pt is None else pt / float(tg['K']) ** 2
        pn = None if pn is None else pn / float(tg['N'])
    return pt, pn


def _sicd_meta(sicd):
    if isinstance(sicd, (str, bytes, os.PathLike)):
        from . import _sicdxml
        return _sicdxml.read(sicd)
    s = getattr(sicd, 'sicd_meta', sicd)                 # a reader's metadata, or the metadata themselves
    return s[0] if isinstance(s, (tuple, list)) else s


def _sicd_levels(sicd, notes):
    """(NESZ at the scene center point as a power ratio or None, PREDICTED_RNIIRS or None) of a SICD."""
    s = _sicd_meta(sicd)
    nesz, pred = None, None
    rad = getattr(s, 'Radiometric', None)
    nl = getattr(rad, 'NoiseLevel', None)
    sf = getattr(rad, 'SigmaZeroSFPoly', None)
    if nl is None or sf is None or getattr(nl, 'NoisePoly', None) is None:
        notes.append('The SICD has no Radiometric block with a noise level and a sigma zero scale factor.')
    elif str(nl.NoiseLevelType).upper() != 'ABSOLUTE':
        notes.append('The SICD noise level is not of type ABSOLUTE and was not used.')
    else:
        nesz = float(10.0 ** (0.1 * float(nl.NoisePoly[0, 0])) * float(sf[0, 0]))
        if not 1e-6 <= nesz <= 10.0:
            notes.append(f'The SICD Radiometric block gives a noise-equivalent sigma zero of {10 * np.log10(nesz):.1f} dB '
                         'at the scene center point, outside the plausible range of -60 to +10 dB, and was not used.')
            nesz = None
    par = getattr(getattr(s, 'CollectionInfo', None), 'Parameters', None)
    try:
        v = None if par is None else par.get('PREDICTED_RNIIRS', None)
        pred = None if v is None else float(v)
    except (TypeError, ValueError, AttributeError):
        pred = None
    return nesz, pred


class Radiometry:
    """Signal-to-noise model of the image a CPHD collection forms.

    cphd_path: the CPHD file (or an open reader of it: fastsar's own or sarpy's). meta: the dict read_cphd or
    read_collection returned for the same channel; ground points are given in its local frame (io.ecf_to_local,
    io.local_to_ecf). pulses: a slice (or (first, last + 1)) of meta's pulses when the image uses only some of them.
    channel: the channel index when meta does not carry one.

    The noise level at the scene reference point comes from the first of: nesz_db (dB, given by the caller); sicd, a
    SICD of the same collection (path, reader or metadata) with a Radiometric block; the file's PTRef with PNRef;
    PTRef with the noise measured from the data; and, for a file with no reference level, the clutter-to-noise ratio
    measured from the data together with an assumed mean scene sigma zero, scene_sigma0_db. level_source names the
    one used ('argument', 'sicd', 'cphd', 'cphd+measured', 'uncalibrated') and notes lists what was done in plain
    sentences. sigma0_db is the reference signal of the SNR; the default follows sarpy's RGIQE, 0 dB for a
    co-polarized channel and -6.02 dB for a cross-polarized one.

    The antenna gain is evaluated on at most eval_pulses pulses spread over the aperture (fewer for large point
    sets, never under 8), from the gain arrays of the file when it has them and from its gain polynomials otherwise.

    history: the phase history of the pulses used [pulses, samples], as read_cphd returned it (before any window);
    a noise measurement then takes its pulses from it and does not read the file a second time.

    pointing and footprint. The antenna block is checked against the data, and the data decide how the pattern is
    pointed. The beam's footprint is measured as the range-Doppler power map of a few hundred pulses (those of the
    noise measurement; from `history`, else from the file) and compared with the modeled gain over the ground,
    binned into the same cells. footprint is a dict: status ('consistent', 'inconsistent' or 'unchecked', with
    reason), correlation (of the logarithms of the measured map and of the model, with a fitted scale and floor),
    fitted_correlation (with the beam moved to where it fits best), offset (that move: the direction cosines along
    the antenna's X and Y axes to add to every direction), offset_m (its size on the ground at the reference
    range), radius, radius_m (the half-power radius of the two-way beam), ratio (offset over radius), and under
    file and reference_point the same numbers for each of the two pointings (the top level holds those of the
    pointing in use; the file's when none is trusted). A pointing fails when the fitted beam center lies more than
    0.4 of a half-power radius from the modeled one (2 to 3 dB of gain at the half-power radius, and twice the 0.2
    radii by which scene content alone moves the fitted center). width is the footprint's measured width over
    that of the modeled two-way beam along the antenna's X and Y axes (None where the clutter stands less than
    6 dB over the noise in the map): near 1 where transmit and receive each apply the pattern, as the model
    does, and near 1.4 for a beam that only one of them shapes. It is a record and changes nothing. pointing
    says which is in use:
      'file'             the antenna frames as the file states them: they pass, or could not be checked (a scene
                         of a few point scatterers, clutter under the noise, no samples to measure: a note says
                         the pattern is unverified);
      'reference point'  the file's frames fail, or no beam is found about where they point, and the same pattern
                         with each pulse's boresight turned onto that pulse's scene reference point, where a
                         tracking beam is steered, passes: gain_db, snr and the areas use it;
      None               neither passes, or the check could not be made and the file's boresight misses the scene
                         reference point by more than the pattern is trusted to (15 dB one-way), or there is no
                         pattern: the model has no trusted antenna pattern,
                         area_mask and area_bounds refuse every kind but 'tasked', and calibration writes
                         constant scale factors.

    A moving beam (stripmap, sliding spotlight: the pulses' scene reference points differ, `moving`) is checked the
    same way. Its echoes are referred to each pulse's own reference point and its footprint moves over the ground
    with the pulses, so the model of the map takes the antenna's position and frame at the pulses of the measured
    block and looks at the ground around their reference point. The blocks of a measurement are added into one map
    in the echoes' own coordinates, so they show one footprint only while the beam center keeps its direction
    from the platform: where it turns by more than 0.2 half-power radii between the first block and the last (a
    sliding spotlight, a squint that drifts) the check is not made and the note says so. adopt: a Radiometry of
    another stretch of the same
    collection's pulses whose check is taken over (its pointing and footprint) in place of a measurement; the
    stretches of one collection share one antenna, and process_cphd decides its pointing once, on the pulses of the
    middle of the strip (fastsar.moving).
        """

    def __init__(self, cphd_path, meta, *, channel=0, pulses=None, nesz_db=None, sicd=None, sigma0_db=None,
                 scene_sigma0_db=-10.0, eval_pulses=64, history=None, adopt=None):
        if hasattr(cphd_path, 'cphd_meta'):
            r = cphd_path
        else:
            from .io import _open_cphd
            r = _open_cphd(str(cphd_path))
        m = r.cphd_meta
        self.notes, self.meta = [], meta
        ch = int(meta.get('channel_index', channel))
        lo, hi = meta.get('pulses', (0, len(meta['tx'])))
        if pulses is None:
            pulses = slice(None)
        elif not isinstance(pulses, slice):
            pulses = slice(*pulses)
        t_all = np.asarray(meta['tx_time'], np.float64)[pulses]
        # the rows that hold a vector of the file: all, but where the reader filled slots of the pulse train that the
        # file leaves out with empty pulses (meta['vectors'] -1), which add no signal and no noise
        vec = meta.get('vectors')
        real = slice(None) if vec is None else np.flatnonzero(np.asarray(vec)[pulses] >= 0)
        fsel = np.arange(lo, hi)[pulses] if vec is None else np.asarray(vec)[pulses][real]   # the file's pulse numbers
        tx, rcv = np.asarray(meta['tx'], np.float64)[pulses][real], np.asarray(meta['rcv'], np.float64)[pulses][real]
        srp = np.asarray(meta['srp_pulses'], np.float64)[pulses][real]
        t_tx = t_all[real]
        t_rcv = np.asarray(meta['rcv_time'], np.float64)[pulses][real] if 'rcv_time' in meta else t_tx
        if vec is not None and history is not None:
            history = _Rows(history, real)
        P = len(fsel)
        if P < 2:
            raise ValueError('the radiometric model needs at least two pulses')
        self.pulses_used = P
        self.ref_point = (np.asarray(meta['srp'], np.float64) - meta['origin']) @ np.asarray(meta['R']).T
        par = _parameters(m, meta, ch)
        pv = r.read_pvp_array(ch)
        names = pv.dtype.names
        v1 = par is not None and 'TOA1' in names                    # a CPHD 1.x channel
        fc = getattr(par, 'FxC', None)
        if fc is None:
            f1 = 'FX1' if 'FX1' in names else 'Fx1'
            fc = 0.5 * float(np.mean(_pvp(pv, f1)[fsel]) + np.mean(_pvp(pv, f1[:2] + '2')[fsel]))
        self.wavelength = C / float(fc)
        self.prf = (len(t_all) - 1) / float(t_all[-1] - t_all[0]) if t_all[-1] > t_all[0] else None
        # mid-aperture geometry: the antenna phase center, its velocity, the ground range and cross range directions
        apc = 0.5 * (tx + rcv)
        mid = P // 2
        self._apc = apc[mid]
        self._vel = np.gradient(apc, t_tx, axis=0)[mid] if self.prf else np.zeros(3)
        los = self.ref_point - self._apc
        rg = np.array([los[0], los[1], 0.0]) / max(np.hypot(los[0], los[1]), 1e-9)
        self.range_dir, self.cross_dir = rg, np.array([-rg[1], rg[0], 0.0])
        self.graze = float(np.arcsin(-los[2] / np.linalg.norm(los)))
        # the reference signal: sarpy's default, 1 for a co-polarized and 0.25 for a cross-polarized channel
        pol = getattr(par, 'Polarization', None)
        txp, rcp = getattr(pol, 'TxPol', None), getattr(pol, 'RcvPol', None)
        if txp is None or rcp is None:
            p2 = str(meta.get('polarization') or '')
            txp, rcp = (p2[0], p2[1]) if len(p2) == 2 else (None, None)
        cross = txp is not None and str(txp) != str(rcp)
        self.sigma0_db = float(sigma0_db) if sigma0_db is not None else (-6.02 if cross else 0.0)
        self._sigma_ref = 10.0 ** (0.1 * self.sigma0_db) if sigma0_db is not None else (0.25 if cross else 1.0)
        # the pulses the gain is evaluated on, with their geometry and delay windows
        self.eval_pulses = int(max(1, eval_pulses))
        idx = np.unique(np.rint(np.linspace(0, P - 1, min(self.eval_pulses, P))).astype(int))
        fi = fsel[idx]
        e = dict(tx=tx[idx], rcv=rcv[idx], srp=srp[idx], index=idx)
        # a moving beam (stripmap, sliding spotlight): the scene reference point moves with the pulses
        self.moving = bool(np.linalg.norm(srp.max(0) - srp.min(0)) > _MOVING_SRP)
        e['rt'], e['rr'] = np.linalg.norm(srp[idx] - tx[idx], axis=1), np.linalg.norm(srp[idx] - rcv[idx], axis=1)
        e['mono'] = bool(np.abs(tx[idx] - rcv[idx]).max() <= 1e-9 * e['rt'].min())
        inf = np.full(len(idx), np.inf)
        # the delays the samples hold: one period 1 / df about each pulse's reference point (io.range_window), within
        # which the window the file states is taken where it holds the reference point; where it does not (ICEYE's
        # files state 0 to 2,809 m beyond it, the 2022 Capella dynamic stripmap 4.1 to 7.1 km), the period is
        rw, rp = meta.get('range_window'), meta.get('range_period')
        rows = np.arange(len(meta['tx']))[pulses][real][idx]
        held = None
        if rp is not None and np.isfinite(rp):
            c0 = 0.0 if rw is None else 2.0 * (np.asarray(rw, np.float64)[rows] - 0.5 * (e['rt'] + e['rr'])) / C
            held = (c0 - rp / C, c0 + rp / C)
        e['toa'] = (_pvp(pv, 'TOA1')[fi], _pvp(pv, 'TOA2')[fi]) if v1 else (-inf, inf)
        self.has_extended = v1 and 'TOAE1' in names and 'TOAE2' in names
        e['toae'] = (_pvp(pv, 'TOAE1')[fi], _pvp(pv, 'TOAE2')[fi]) if self.has_extended else e['toa']
        if v1 and held is not None:
            stated = e['toa']
            e['toa'], off = _held_window(*stated, *held)
            e['toae'] = _held_window(*e['toae'], *held)[0] if self.has_extended else e['toa']
            if off.any():
                self.notes.append(
                    f'The delay window the file states (TOA1 to TOA2: {0.5 * C * float(np.median(stated[0])):.0f} to '
                    f'{0.5 * C * float(np.median(stated[1])):.0f} m of slant range from the scene reference point) does '
                    'not hold the reference point in its middle and reaches beyond the samples, which lie about it: the '
                    f'full-bandwidth window is taken as wide, about the reference point, within the {rp:.0f} m they '
                    'hold.')
        self._held = held
        if not v1:
            self.notes.append('The file gives no delay window per pulse (TOA1, TOA2), so the range swath is not limited.')
        self._e = e
        self._ant = self._antenna(r, m, par, pv, fi, t_tx[idx], t_rcv[idx]) if v1 else None
        self.has_antenna = self._ant is not None
        if self._ant is None:
            self.notes.append('The file has no antenna description that could be used, so the antenna gain is taken '
                              'as 0 dB everywhere and only the spreading loss shapes the signal.')
        self.pointing = 'file' if self._ant is not None else None
        self._reference_gain()
        # the noise level
        self.noise_per_sample = self.clutter_per_sample = self.area_eff = self.measurement = self.footprint = None
        self._blocks = dict(reader=r, ch=ch, pv=pv, fsel=fsel, history=history, tx=tx, rcv=rcv, srp=srp)
        self.pt_ref = self.sicd_rniirs = self._nesz_fixed = None
        self.scene_sigma0_db = float(scene_sigma0_db)
        pt, pn = _levels(r, par, ch)
        toa = _toa(r, ch) is not None
        sicd_nesz = None
        if sicd is not None:
            sicd_nesz, self.sicd_rniirs = _sicd_levels(sicd, self.notes)
        if nesz_db is not None:
            self.level_source, self._nesz_fixed = 'argument', 10.0 ** (0.1 * float(nesz_db))
            self.notes.append(f'The noise-equivalent sigma zero at the reference point is the given {float(nesz_db):.2f} dB.')
        elif sicd_nesz is not None:
            self.level_source, self._nesz_fixed = 'sicd', sicd_nesz
            self.notes.append(f'The noise-equivalent sigma zero at the reference point, {10 * np.log10(sicd_nesz):.2f} dB, '
                              'is the noise level of the SICD at its scene center point.')
        elif pt is not None and pn is not None:
            self.level_source, self.pt_ref, self.noise_per_sample = 'cphd', float(pt), float(pn)
            self.notes.append('The noise level is PNRef / BNRef of the file (the noise power per sample at the delay '
                              'of the scene) and the signal level is its PTRef.'
                              + (' The file is in the time-of-arrival domain: both are its levels at the peak of a '
                                 'compressed response, divided among the frequency samples its vectors are '
                                 'transformed to.' if toa else ''))
        else:
            if not v1 or (toa and history is None):
                raise ValueError('the noise level can be measured only from a frequency-domain CPHD 1.x file, or from '
                                 'the history of a time-of-arrival one as read_cphd returns it; give nesz_db or a '
                                 'SICD with a Radiometric block')
            K = int(m.Data.Channels[ch].NumSamples) if history is None else int(np.shape(history)[1])
            self.measurement = _measure_noise(r, ch, pv, fsel, K, history)
            self.noise_per_sample, self.clutter_per_sample = self.measurement['noise'], self.measurement['clutter']
            self.notes.append(self.measurement['note'])
            if adopt is None:
                self._check_footprint(self.measurement['footprint'])
            if self._ant is not None and self.clutter_per_sample > 0:
                self.area_eff = self._effective_area()
            if pt is not None:
                self.level_source, self.pt_ref = 'cphd+measured', float(pt)
                self.notes.append('The signal level is PTRef of the file; it has no PNRef, so the noise power per '
                                  'sample was measured from the data.')
                if self.area_eff:
                    s0 = 10 * np.log10(self.clutter_per_sample / (self.pt_ref * self.area_eff))
                    self.notes.append(f'The echo power implies a mean scene sigma zero of {s0:.1f} dB.')
            else:
                if not self.area_eff:
                    raise ValueError('the file has no reference level, and the clutter level cannot be turned into a '
                                     'sigma zero without an antenna pattern and measurable clutter; give nesz_db')
                self.level_source = 'uncalibrated'
                self.notes.append('The file is not radiometrically calibrated (no PTRef). The noise-equivalent sigma '
                                  'zero is the assumed mean scene sigma zero of '
                                  f'{self.scene_sigma0_db:.1f} dB divided by the clutter-to-noise ratio measured '
                                  'from the data, and is only as good as that assumption.')

        if adopt is not None:                                       # the check another stretch of the pulses made
            self.footprint = adopt.footprint
            if self._ant is not None:
                self.pointing = adopt.pointing
                if adopt.pointing == 'reference point':
                    self._repoint()
        self.measure_footprint()                                    # the pointing, where no noise measurement set it
        self._blocks['history'] = None                              # used here only: the caller goes on to change it

    def _reference_gain(self):
        """The gain of each evaluation pulse toward its scene reference point, to which every gain is referred."""
        e = self._e
        e['gref'] = np.zeros(len(e['rt']))
        if self._ant is not None:
            for i in range(len(e['rt'])):
                e['gref'][i] = sum(float(self._oneway(k, i, e['srp'][i][None], np.array([e['rt' if k == 'tx' else 'rr'][i]]))[0][0])
                                   for k in ('tx', 'rcv'))

    def _repoint(self):
        """Turn the antenna frame of every evaluation pulse, by the least rotation, so that its boresight (X x Y) is
        on that pulse's scene reference point. The pattern, its orientation about the boresight and the electrical
        boresight terms stay as the file states them."""
        e = self._e
        for k in ('tx', 'rcv'):
            a = self._ant[k]
            z = e['srp'] - e[k]
            z /= np.linalg.norm(z, axis=1, keepdims=True)
            x = a['ax'] - np.einsum('ij,ij->i', a['ax'], z)[:, None] * z
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            a['ax'], a['ay'] = x, np.cross(z, x)
        self._reference_gain()

    def measure_footprint(self):
        """Measure the beam's footprint from the phase history and decide the pointing with it (see the class), when
        a noise measurement has not done so already (a file with PNRef, or a level that was given) ->
        self.footprint."""
        if self.footprint is None:
            b, fp = self._blocks, None
            if self._ant is not None:
                try:
                    K = int(np.shape(b['history'])[1]) if b['history'] is not None else \
                        int(b['reader'].cphd_meta.Data.Channels[b['ch']].NumSamples)
                    fp = _measure_noise(b['reader'], b['ch'], b['pv'], b['fsel'], K, b['history'])['footprint']
                except (AttributeError, KeyError, TypeError, ValueError, IndexError):   # no samples to measure from
                    fp = None
            self._check_footprint(fp)
        return self.footprint

    def _pattern_db(self, k, u, v, i):
        """One-way gain (dB) of the antenna k at the direction cosines u, v along its axes, at evaluation pulse i."""
        a = self._ant[k]
        g = 0.0
        for p, sx, sy in ((a['array'], a['eb'][i, 0], a['eb'][i, 1]), (a['elem'], 0.0, 0.0)):
            if p is not None:
                g = g + p(u - sx, v - sy)
        return g

    def _footprint_pulse(self, fp):
        """The evaluation pulse whose antenna frame and position model the measured map fp: the middle one. For a
        moving beam the one nearest the middle of the block of pulses the model takes its delays and Doppler
        shifts from: each pulse has its own scene reference point there, the echoes are referred to it, and the
        footprint moves over the ground with the pulses, so the gain and the cells must belong to the same pulses."""
        e = self._e
        if not self.moving:
            return len(e['rt']) // 2
        mid = int(fp['start']) - int(self._blocks['fsel'][0]) + (int(fp['nb']) - 1) / 2
        return int(np.argmin(np.abs(e['index'] - mid)))

    def _footprint_turn(self, fp):
        """How far the beam center of a moving beam turns between the first and the last block of pulses of the
        measured map fp, as a direction cosine: the change of the unit vector from the antenna to the scene
        reference point, seen from the platform (along its velocity and across it). The blocks are added into one
        map in the echoes' own coordinates, delay and Doppler about each pulse's reference point, in which the
        footprint of a stripmap stays where it is and that of a beam steered along the track (a sliding spotlight)
        does not. 0 for a beam held on one point, and for a single block."""
        starts = fp.get('starts') or []
        if not self.moving or len(starts) < 2:
            return 0.0
        b = self._blocks
        apc = 0.5 * (b['tx'] + b['rcv'])
        first, half = int(b['fsel'][0]), (int(fp['nb']) - 1) // 2
        look = []
        for p in (starts[0], starts[-1]):
            j = int(np.clip(p - first + half, 1, len(apc) - 2))
            v = apc[j + 1] - apc[j - 1]
            v /= np.linalg.norm(v)
            u = b['srp'][j] - apc[j]
            u /= np.linalg.norm(u)
            across = np.cross(v, np.cross(u, v))
            look.append((u, v, across / max(np.linalg.norm(across), 1e-30)))
        (u0, v0, a0), (u1, v1, a1) = look
        return float(np.hypot(u1 @ v1 - u0 @ v0, u1 @ a0 - u0 @ a0))

    def _footprint_model(self, fp, reach=3.0):
        """The model of the measured range-Doppler map fp (_measure_noise's) -> dict(D, the map; radius, the
        half-power radius of the two-way beam in direction cosine; r0, the reference range; predict(ox, oy, wx,
        wy), the modeled gain over a ground lattice out to `reach` radii binned into the map's cells, with the
        beam moved by (ox, oy) in direction cosine and widened by (wx, wy) along the antenna's X and Y about its
        peak), or the reason there is none."""
        b, e = self._blocks, self._e
        i = self._footprint_pulse(fp)
        D = np.asarray(fp['power'], np.float64)
        ndf, nt = D.shape
        nb, edges = int(fp['nb']), np.asarray(fp['edges'], np.float64)
        # the two-way beam about its peak: the half-power radius, in direction cosines
        gp = np.linspace(-0.02, 0.02, 161)
        U, V = np.meshgrid(gp, gp, indexing='ij')
        two = self._pattern_db('tx', U, V, i) + self._pattern_db('rcv', U, V, i)
        if not np.isfinite(two).all() or np.ptp(two) < 6.0:
            return 'the pattern has no beam within 0.02 of its origin in direction cosine'
        cell = (gp[1] - gp[0]) ** 2
        radius = float(np.sqrt((two >= two.max() - 3.0).sum() * cell / np.pi))
        if not 1e-4 < radius < 0.015:
            return 'the pattern has no beam within 0.02 of its origin in direction cosine'
        pu, pv = (float(v.ravel()[int(two.argmax())]) for v in (U, V))
        # a ground lattice out to `reach` radii, with its direction cosines and its delay and Doppler cells
        r0 = float(e['rt'][i])
        half = reach * radius * r0 / max(np.sin(self.graze), 0.2)
        g = np.linspace(-half, half, int(round(40 * reach)) + 1)
        at = e['srp'][i] if self.moving else self.ref_point         # where the beam of that pulse is held
        X = (at + g[:, None, None] * self.range_dir + g[None, :, None] * self.cross_dir).reshape(-1, 3)
        j0 = int(fp['start']) - int(b['fsel'][0])
        j1 = j0 + nb - 1

        def dtau(j):
            return (np.linalg.norm(X - b['tx'][j], axis=1) + np.linalg.norm(X - b['rcv'][j], axis=1)
                    - np.linalg.norm(b['srp'][j] - b['tx'][j]) - np.linalg.norm(b['srp'][j] - b['rcv'][j])) / C
        d0, d1 = dtau(j0), dtau(j1)
        tmid = 0.5 * (d0 + d1)
        nu = fp['sgn'] * fp['f0'] * (d1 - d0) / max(nb - 1, 1)       # cycles per pulse
        # each lattice point is shared between the four cells about it (the lattice is no finer than the cells):
        # Doppler cell c holds the bins c nb / ndf .. (c + 1) nb / ndf - 1 (its middle lies half a bin under that
        # of the frequencies c / ndf .. (c + 1) / ndf) and wraps, delay cell k is edges[k]..[k+1]
        fd = (nu % 1.0) * ndf - 0.5 + 0.5 * ndf / nb
        ft = (tmid - edges[0]) / (edges[1] - edges[0]) - 0.5
        d_lo, t_lo = np.floor(fd).astype(int), np.floor(ft).astype(int)
        wd, wt = fd - d_lo, ft - t_lo
        splat = []
        for dd, wdd in ((0, 1.0 - wd), (1, wd)):
            for dt, wtt in ((0, 1.0 - wt), (1, wt)):
                kt = t_lo + dt
                ok = (kt >= 0) & (kt < nt)
                splat.append((np.where(ok, ((d_lo + dd) % ndf) * nt + np.clip(kt, 0, nt - 1), ndf * nt), wdd * wtt))
        dc = {}
        for k in ('tx', 'rcv'):
            a, pos = self._ant[k], e[k][i]
            rng = np.linalg.norm(X - pos, axis=1)
            dc[k] = ((X - pos) @ a['ax'][i] / rng, (X - pos) @ a['ay'][i] / rng, rng)
        weight = (r0 * float(e['rr'][i]) / (dc['tx'][2] * dc['rcv'][2])) ** 2
        if fp.get('extended') is not None:                          # the part of the band an echo keeps, by its delay
            (a1, a2), (e1, e2) = fp['window'], fp['extended']
            with np.errstate(divide='ignore', invalid='ignore'):
                tap = np.where(tmid < a1, (tmid - e1) / (a1 - e1), np.where(tmid > a2, (e2 - tmid) / (e2 - a2), 1.0))
            weight = weight * np.clip(np.nan_to_num(tap, nan=1.0), 0.0, 1.0)
        same = bool(self._ant['same'])

        def predict(ox=0.0, oy=0.0, wx=1.0, wy=1.0):
            at = lambda k: self._pattern_db(k, pu + (dc[k][0] + ox - pu) / wx, pv + (dc[k][1] + oy - pv) / wy, i)
            gdb = 2.0 * at('tx') if same else at('tx') + at('rcv')
            v = 10.0 ** (0.1 * gdb) * weight
            return sum(np.bincount(ix, weights=v * wv, minlength=ndf * nt + 1) for ix, wv in splat)[:ndf * nt].reshape(ndf, nt)
        return dict(D=D, radius=radius, r0=r0, predict=predict)

    def _footprint_width(self, fp, ox, oy):
        """Widths of the measured footprint over those of the modeled two-way beam along the antenna's X and Y axes
        -> (wx, wy), or None where the clutter does not stand _FOOTPRINT_CLUTTER times over the noise floor.

        The model of the map (out to 4.5 radii) with the beam moved by about (ox, oy) and widened about its peak,
        over the noise floor of the measurement, is fitted to the map by least squares of the logarithms with one
        scale: each width in turn on a grid from 0.6 to 2, the center once more, then the widths to 0.025. One
        pattern applied where two are (transmit and receive) would show as widths of about 1.4."""
        floor = fp.get('floor')
        model = self._footprint_model(fp, 4.5) if floor is not None else ''
        if isinstance(model, str):
            return None
        D, predict, radius = model['D'], model['predict'], model['radius']
        F = np.broadcast_to(np.maximum(np.asarray(floor, np.float64), 1e-9 * D.max())[None, :], D.shape)
        if np.percentile(D / F, 95) < _FOOTPRINT_CLUTTER:
            return None
        logd = np.log(np.maximum(D, 1e-300))
        gold = 0.5 * (np.sqrt(5.0) - 1.0)

        def cost(ox, oy, wx, wy):
            """Mean squared difference of the logarithms at the scale that makes it least (golden section)."""
            M = predict(ox, oy, wx, wy)
            if not M.any():
                return np.inf
            j = lambda ls: float(np.mean((logd - np.log(np.exp(ls) * M + F)) ** 2))
            a = float(np.log(D.max() / M.max())) - 9.0
            b = a + 18.0
            c, d = b - gold * (b - a), a + gold * (b - a)
            jc, jd = j(c), j(d)
            for _ in range(28):
                if jc < jd:
                    b, d, jd = d, c, jc
                    c = b - gold * (b - a)
                    jc = j(c)
                else:
                    a, c, jc = c, d, jd
                    d = a + gold * (b - a)
                    jd = j(d)
            return min(jc, jd)
        w = [1.0, 1.0]
        best = cost(ox, oy, *w)

        def widths(grid):
            nonlocal best
            for axis in (0, 1):
                for v in grid(w[axis]):
                    t = list(w)
                    t[axis] = float(v)
                    c = cost(ox, oy, *t)
                    if c < best:
                        best, w[axis] = c, float(v)
        widths(lambda v: np.arange(0.6, 2.01, 0.1))
        cx, cy = ox, oy
        for px in (cx - radius / 8, cx, cx + radius / 8):
            for py in (cy - radius / 8, cy, cy + radius / 8):
                c = cost(px, py, *w)
                if c < best:
                    best, ox, oy = c, px, py
        for _ in range(2):
            widths(lambda v: v + np.arange(-0.075, 0.076, 0.025))
        return float(w[0]), float(w[1])

    def _off_pattern(self, fp):
        """The angle (degrees) by which the file's boresight misses the scene reference point at the pulse the footprint
        is checked at (the middle one without a map fp), where that point lies beyond the part of the pattern that
        is trusted (_FLOOR_DB one-way under its peak); None where it lies within it."""
        e = self._e
        i = self._footprint_pulse(fp) if fp is not None else len(e['rt']) // 2
        off = None
        for k in ('tx', 'rcv'):
            u = e['srp'][i] - e[k][i]
            rng = np.linalg.norm(u)
            if self._oneway(k, i, e['srp'][i][None], np.array([rng]), True)[1][0]:
                a = self._ant[k]
                d = np.hypot(u @ a['ax'][i] / rng - a['eb'][i, 0], u @ a['ay'][i] / rng - a['eb'][i, 1])
                off = max(off or 0.0, float(np.degrees(np.arcsin(min(d, 1.0)))))
        return off

    def _check_footprint(self, fp):
        """Set self.footprint and self.pointing from the measured range-Doppler map fp (_measure_noise's), turn the
        antenna frames when the data ask for it, and add the note."""
        out = dict(status='unchecked', reason=None, correlation=None, fitted_correlation=None, offset=None,
                   offset_m=None, radius=None, radius_m=None, ratio=None, file=None, reference_point=None, width=None)
        self.footprint = out
        if self._ant is None:
            out['reason'] = 'the file describes no antenna pattern'
            return out

        def unchecked(reason):
            out['reason'] = reason
            miss = self._off_pattern(fp)
            if miss is not None:                                    # a boresight nothing confirms, off the scene
                self.pointing = None
                self.notes.append(
                    f"The antenna block could not be checked against the beam's footprint in the phase history "
                    f'({reason}), '
                    f'and as the file points it the boresight passes {miss:.1f} degrees from the scene reference point, '
                    f'beyond the {_FLOOR_DB:.0f} dB one-way to which the pattern is trusted. The model has no trusted '
                    'antenna pattern: only the tasked area can be processed, and scale factors do not follow it.')
                return out
            self.notes.append(f"The antenna block could not be checked against the beam's footprint in the phase "
                              f"history ({reason}): the pattern is used as the file points it, unverified.")
            return out
        if fp is None:
            return unchecked('no pulses could be measured for it')
        model = self._footprint_model(fp)
        if isinstance(model, str):
            return unchecked(model)
        e = self._e
        i = self._footprint_pulse(fp)
        D, radius, r0, predict = model['D'], model['radius'], model['r0'], model['predict']
        turn = self._footprint_turn(fp)
        if turn > _FOOTPRINT_TURN * radius:
            return unchecked(f'the beam center turns by {turn / radius:.1f} half-power radii of the two-way beam between '
                             'the blocks of pulses measured (a sliding spotlight, or a squint that drifts), so they '
                             'show no one footprint')
        logd = np.log(np.maximum(D, 1e-300 + 1e-12 * D.max()))
        floor = 0.2 * float(np.percentile(D, 5))
        A = D.ravel()

        def corr(M):
            """Correlation of the logarithms of the map and of the model with the scale and floor that fit it best."""
            m = M.ravel()
            if not m.any():
                return -1.0
            sc, fl = np.linalg.lstsq(np.stack([m, np.ones(m.size)], 1), A, rcond=None)[0]
            q = np.log(max(sc, 1e-300) * M + max(fl, floor, 1e-300))
            q, d = q - q.mean(), logd - logd.mean()
            den = np.sqrt((q * q).sum() * (d * d).sum())
            return float((q * d).sum() / den) if den > 0 else -1.0

        def shown(M):
            """Whether the map holds clutter where the model M puts the beam, not a few point scatterers."""
            foot = M >= 0.25 * M.max()
            return foot.sum() >= 8 and np.median(D[foot]) >= 0.02 * np.percentile(D[foot], 95)

        def search(best):
            """The move of the modeled beam that fits the map best, about that of best (correlation, ox, oy)."""
            for span, step in ((1.5 * radius, radius / 4), (radius / 4, radius / 16)):
                cx, cy = best[1], best[2]
                for ox in np.arange(cx - span, cx + span + 1e-12, step):
                    for oy in np.arange(cy - span, cy + span + 1e-12, step):
                        v = corr(predict(ox, oy))
                        if v > best[0]:
                            best = (v, float(ox), float(oy))
            return best

        M0 = predict()
        if not shown(M0):
            return unchecked('the scene is a few point scatterers, which show no footprint')
        c0 = corr(M0)
        best = search((c0, 0.0, 0.0))
        out.update(fitted_correlation=best[0], radius=radius, radius_m=radius * r0)

        def judged(c, ox, oy):
            """One pointing against the fit: the model's own correlation, and the move that would fit it best."""
            off = float(np.hypot(ox, oy))
            bad = off > _FOOTPRINT_RATIO * radius and best[0] - c > 0.02
            return dict(status='inconsistent' if bad else 'consistent', correlation=c, offset=(ox, oy),
                        offset_m=off * r0, ratio=off / radius)
        file = out['file'] = judged(c0, best[1], best[2])
        out.update(file)
        # the same pattern with each boresight on its scene reference point: the reference point's direction cosines
        # in the file's frame are taken from every direction, and the fitted move is counted from there
        a, pos = self._ant['tx'], e['tx'][i]
        o = np.array([(e['srp'][i] - pos) @ a['ax'][i], (e['srp'][i] - pos) @ a['ay'][i]]) / r0
        turned = bool(np.hypot(*o) > 0.02 * radius)                 # else the file's frames are on it already
        ref = out['reference_point'] = judged(corr(predict(-o[0], -o[1])), best[1] + o[0], best[2] + o[1]) if turned \
            else dict(file)
        km = lambda v: f"{v['offset_m'] / 1e3:.2f} km ({v['ratio']:.2f} of the half-power radius of the two-way beam)"
        # nothing found about the file's pointing: no beam in the map there, or a fit to the flat gain far off the pattern
        lost = best[0] < 0.5 or (file['status'] == 'consistent' and self._off_pattern(fp) is not None)
        seen = f'the pattern is flat over the scene, and fits the map by chance at a correlation of {best[0]:.2f}' \
            if lost and best[0] >= 0.5 else None
        if lost and turned:
            # the same search about the reference point (a file whose antenna axes are timed from before its first pulse
            # points the pattern several radii off the beam)
            M1 = predict(-o[0], -o[1])
            near = search((corr(M1), -float(o[0]), -float(o[1]))) if shown(M1) else (-1.0, 0.0, 0.0)
            if near[0] >= 0.5:
                first, best = best, near
                at_ref = judged(ref['correlation'], best[1] + o[0], best[2] + o[1])
                if at_ref['status'] == 'consistent':
                    file = out['file'] = dict(judged(c0, best[1], best[2]), status='inconsistent')
                    ref = out['reference_point'] = at_ref
                    self._repoint()
                    self.pointing = 'reference point'
                    out.update(ref, fitted_correlation=best[0], width=self._footprint_width(fp, best[1], best[2]))
                    self.notes.append(
                        "The beam's footprint in the phase history is not where the antenna block, as the file points "
                        f'it, puts the beam: none is found about there (correlation {first[0]:.2f} at the best fit'
                        f"{', to a gain that is flat over the scene' if first[0] >= 0.5 else ''}), and "
                        f"its center lies {km(file)} away. With each boresight on its scene reference point, where a "
                        f'tracking beam is steered, it lies {km(ref)} away, at a correlation of {best[0]:.2f}: the '
                        'pattern is used with that pointing.')
                    return out
                best, seen = first, (f'a beam shows, at a correlation of {near[0]:.2f}, but {km(at_ref)} from the scene '
                                     'reference point, and none about where the file points')
        if lost:                                                    # no beam to be seen in the map
            contrast = 10 * np.log10(np.percentile(D, 95) / max(np.percentile(D, 5), 1e-300))
            out['status'] = file['status'] = ref['status'] = 'unchecked'
            if seen is not None and self._off_pattern(fp) is not None:
                return unchecked(seen)
            return unchecked(f'the clutter stands only {contrast:.1f} dB above the noise in the range-Doppler map, '
                             f'and the fit explains too little of it (correlation {best[0]:.2f})' if contrast < 3.0 else
                             f'the map does not resemble a beam (correlation {best[0]:.2f} at the best fit)')
        out['width'] = self._footprint_width(fp, best[1], best[2])
        if out['width'] is not None:
            self.notes.append("The beam's footprint in the phase history is %.2f and %.2f times as wide as the modeled "
                              "two-way beam along the antenna's X and Y axes." % out['width'])
        if file['status'] == 'consistent':
            self.notes.append(f"The beam's footprint in the phase history agrees with the antenna block as the file "
                              f'points it: its fitted center lies {km(file)} from the modeled one.')
            return out
        if ref['status'] == 'consistent' and turned:                # the file's pointing fails, this one passes
            self._repoint()
            self.pointing = 'reference point'
            out.update(ref)
            self.notes.append(
                f"The beam's footprint in the phase history does not agree with the antenna block as the file points "
                f'it: fitted to the range-Doppler power of the measured pulses, its center lies {km(file)} from the '
                f'modeled one. With each boresight on its scene reference point, where a tracking beam is steered, '
                f'it lies {km(ref)} away: the pattern is used with that pointing.')
        else:
            self.pointing = None
            self.notes.append(
                f"The beam's footprint in the phase history does not agree with the antenna block: fitted to the "
                f'range-Doppler power of the measured pulses, its center lies {km(file)} from the modeled one as the '
                f'file points it, and {km(ref)} with each boresight on its scene reference point. The model has no '
                'trusted antenna pattern: only the tasked area can be processed, and scale factors do not follow it.')
        return out

    def _antenna(self, r, m, par, pv, fi, t_tx, t_rcv):
        """The transmit and receive patterns and their per-pulse axes (local frame) and steering, or None."""
        frames = antenna_frames(m, par, pv, fi, t_tx, t_rcv, self.meta['R'])
        if frames is None:
            return None
        sup = getattr(getattr(m, 'SupportArray', None), 'AntGainPhase', None)
        out, src = {}, set()
        for k in ('tx', 'rcv'):
            pat, ax, ay, eb, how = frames[k]
            src.add(how)
            parts = {}
            for part, tags in (('array', ('Array',)), ('elem', ('Elem', 'Element'))):
                gp = next((g for g in (getattr(pat, tag, None) for tag in tags) if g is not None), None)
                p, gid = None, getattr(gp, 'AntGPId', None)
                sa = _find(sup, gid) if gid else None
                if sa is not None:
                    try:
                        a = r.read_support_array(gid)
                        p = _Pattern.from_array(a['Gain'] if a.dtype.names else a[..., 0], sa.X0, sa.Y0, sa.XSS, sa.YSS)
                    except Exception:                              # an unreadable array: fall back on the polynomial
                        p = None
                    if p is not None:
                        src.add('gain arrays')
                if p is None and getattr(gp, 'GainPoly', None) is not None:
                    p = _Pattern.from_poly(gp.GainPoly.get_array())
                    if p is not None:
                        src.add('gain polynomials (held at their value 15 dB one-way below the peak beyond it)')
                parts[part] = p
            out[k] = dict(parts, ax=ax, ay=ay, eb=eb)
        if all(out[k][p] is None for k in out for p in ('array', 'elem')):
            return None
        same = lambda a, b: (a is None and b is None) or (a is not None and b is not None and a.table.shape == b.table.shape
                                                           and np.array_equal(a.table, b.table)
                                                           and (a.x0, a.y0, a.xss, a.yss) == (b.x0, b.y0, b.xss, b.yss))
        out['same'] = bool(self._e['mono'] and all(same(out['tx'][p], out['rcv'][p]) for p in ('array', 'elem'))
                           and all(np.allclose(out['tx'][q], out['rcv'][q], rtol=0, atol=1e-9) for q in ('ax', 'ay', 'eb')))
        self.notes.append('The antenna gain comes from the ' + ' and '.join(sorted(src)) + ' of the file.')
        return out

    def _oneway(self, k, i, X, rng, clamped=False):
        """One-way gain (dB) of the transmit ('tx') or receive ('rcv') antenna at evaluation pulse i toward the
        points X [n, 3] at the ranges rng [n] from it, and where it lies beyond the trusted pattern.

        CPHD 1.x (and SICD) convention: the direction cosines DCX, DCY are the components along the antenna X and Y
        axes of the unit vector from the phase center to the point, the mechanical boresight is X x Y (toward the
        scene), the array pattern is a function of (DCX - EB_DCX, DCY - EB_DCY) with EB the direction cosines of the
        electrical boresight, and the element pattern a function of (DCX, DCY). A gain array holds DCX along its
        rows (X0 + row XSS) and DCY along its columns."""
        a, pos = self._ant[k], self._e[k][i]
        dx, dy = (X @ a['ax'][i] - pos @ a['ax'][i]) / rng, (X @ a['ay'][i] - pos @ a['ay'][i]) / rng
        g, cl = 0.0, np.zeros(len(X), bool) if clamped else None
        for p, sx, sy in ((a['array'], a['eb'][i, 0], a['eb'][i, 1]), (a['elem'], 0.0, 0.0)):
            if p is not None:
                v = p(dx - sx, dy - sy, clamped)
                if clamped:
                    cl |= v[1]
                g = g + (v[0] if clamped else v)
        return g, cl

    def _evaluate(self, points, clamp=False):
        """Two-way gain relative to the reference point at points [..., 3]: 'gain' the square of the pulse-mean
        amplitude gain, 'power' the pulse-mean power gain, 'margin' and 'margin_ext' the least time (s) by which
        the echo lies inside the full-bandwidth and the extended delay window over the pulses evaluated (negative
        outside), 'clamped' where the pattern is not known (clamp=True)."""
        pts = np.asarray(points, np.float64)
        X = pts.reshape(-1, 3)
        ok = np.isfinite(X).all(1)
        if not ok.all():
            X = np.where(ok[:, None], X, self.ref_point)
        n, e = len(X), self._e
        m = len(e['rt'])
        take = np.unique(np.rint(np.linspace(0, m - 1, int(np.clip(4e6 / max(n, 1), min(8, m), m)))).astype(int))
        x2 = np.einsum('ij,ij->i', X, X)
        amp, pw, cl = np.zeros(n), np.zeros(n), np.zeros(n, bool)
        mg, mge = np.full(n, 1.0), np.full(n, 1.0)
        for i in take:
            rt = np.sqrt(np.maximum(x2 - 2 * (X @ e['tx'][i]) + e['tx'][i] @ e['tx'][i], 1e-12))
            rr = rt if e['mono'] else np.sqrt(np.maximum(x2 - 2 * (X @ e['rcv'][i]) + e['rcv'][i] @ e['rcv'][i], 1e-12))
            a = (e['rt'][i] * e['rr'][i]) / (rt * rr)
            if self._ant is not None:
                want = clamp and i == take[len(take) // 2]
                g, c1 = self._oneway('tx', i, X, rt, want)
                g2, c2 = (g, c1) if self._ant['same'] else self._oneway('rcv', i, X, rr, want)
                a *= 10.0 ** (0.05 * (g + g2 - e['gref'][i]))
                if want:
                    cl = c1 | c2
            amp += a
            pw += a * a
            dt = (rt + rr - e['rt'][i] - e['rr'][i]) / C
            mg = np.minimum(mg, np.minimum(dt - e['toa'][0][i], e['toa'][1][i] - dt))
            mge = np.minimum(mge, np.minimum(dt - e['toae'][0][i], e['toae'][1][i] - dt))
        shape = pts.shape[:-1]
        gain, power = np.where(ok, (amp / len(take)) ** 2, 0.0), np.where(ok, pw / len(take), 0.0)
        mg, mge = np.where(ok, mg, -1.0), np.where(ok, mge, -1.0)
        return dict(gain=gain.reshape(shape), power=power.reshape(shape), margin=mg.reshape(shape),
                    margin_ext=mge.reshape(shape), clamped=cl.reshape(shape))

    def gain_db(self, points):
        """Two-way antenna gain (dB) at the ground points [..., 3] (local frame) relative to the scene reference
        point: the square of the amplitude gain averaged over the pulses, with the (R_ref / R)^4 spreading loss."""
        return 10 * np.log10(np.maximum(self._evaluate(points)['gain'], 1e-30))

    def _nesz_ref(self, bandwidth_area, samples):
        if self._nesz_fixed is not None:
            return self._nesz_fixed
        k = float(bandwidth_area) / float(samples)
        if self.pt_ref is not None:
            return self.noise_per_sample * k / self.pt_ref
        return 10.0 ** (0.1 * self.scene_sigma0_db) * k * self.area_eff * self.noise_per_sample / self.clutter_per_sample

    def nesz_db(self, points, bandwidth_area, samples):
        """Noise-equivalent sigma zero (dB) at the ground points of the uniformly weighted image formed from
        `samples` phase-history values (pulses x samples per pulse) with the given bandwidth area."""
        return 10 * np.log10(self._nesz_ref(bandwidth_area, samples)) - self.gain_db(points)

    def cnr_db(self, bandwidth_area, samples):
        """Clutter-to-noise ratio (dB) the image has at the reference point for the mean clutter level measured
        from the data, or None when the noise was not measured or there is no antenna pattern."""
        if self.measurement is None or not self.area_eff or self.clutter_per_sample <= 0:
            return None
        return float(10 * np.log10(self.clutter_per_sample * float(samples)
                                   / (self.area_eff * float(bandwidth_area) * self.noise_per_sample)))

    def _ambiguity(self, points, k):
        """The ground points at the range and height of `points` whose Doppler frequency at mid-aperture differs by
        k times the pulse repetition frequency, on the same side of the track; NaN where there is none."""
        X = np.asarray(points, np.float64)
        d = X - self._apc
        rng, rho = np.linalg.norm(d, axis=-1), np.maximum(np.hypot(d[..., 0], d[..., 1]), 1e-9)
        vh, pv = max(np.hypot(self._vel[0], self._vel[1]), 1e-12), np.arctan2(self._vel[1], self._vel[0])
        psi = np.arctan2(d[..., 1], d[..., 0]) - pv
        c = np.cos(psi) + k * self.wavelength * self.prf * rng / (2 * rho * vh)
        pk = np.where(np.sin(psi) < 0, -1.0, 1.0) * np.arccos(np.clip(c, -1, 1)) + pv
        out = np.stack([self._apc[0] + rho * np.cos(pk), self._apc[1] + rho * np.sin(pk), X[..., 2]], -1)
        out[np.abs(c) > 1] = np.nan
        return out

    def _fields(self, points, bandwidth_area, samples, ambiguities=True, sigma0_db=None):
        """The SNR before the delay window is applied, the two window margins and the unknown-pattern flag.
        sigma0_db: the scene's sigma zero in place of the reference one."""
        ev = self._evaluate(points, clamp=True)
        sigma = self._sigma_ref if sigma0_db is None else 10.0 ** (0.1 * float(sigma0_db))
        den = self._nesz_ref(bandwidth_area, samples) / sigma
        if ambiguities and self.prf:
            for k in (-2, -1, 1, 2):
                den = den + self._evaluate(self._ambiguity(points, k))['power']
        return ev['gain'] / den, ev['margin'], ev['margin_ext'], ev['clamped']

    def snr(self, points, bandwidth_area, samples, ambiguities=True, *, extended=False, sigma0_db=None):
        """Signal-to-noise power ratio at the ground points for a scene of the reference sigma zero (self.sigma0_db),
        or of sigma0_db (dB) when given. With ambiguities, the echoes of the first two azimuth ambiguities on either
        side (a uniform scene of the same sigma zero is assumed) count as noise, which makes the ratio one of signal
        to noise and clutter: SNR = G(x) / (NESZ_ref / sigma + sum_k G(x_k)). It is at least 1 exactly where the
        noise-equivalent sigma zero plus the ambiguity level, NESZ(x) + sigma sum_k G(x_k) / G(x), is at most sigma.
        Points outside the full-bandwidth delay window TOA1..TOA2 of the pulses get 0; extended=True admits the
        extended window TOAE1..TOAE2 instead."""
        snr, mg, mge, _ = self._fields(points, bandwidth_area, samples, ambiguities, sigma0_db)
        return np.where((mge if extended else mg) >= 0, snr, 0.0)

    def rniirs(self, points, bandwidth_area, samples, ambiguities=True, *, extended=False):
        """RNIIRS the RGIQE predicts at the ground points: snr_to_rniirs(bandwidth_area, snr(...))."""
        return snr_to_rniirs(bandwidth_area, self.snr(points, bandwidth_area, samples, ambiguities, extended=extended))

    def _effective_area(self):
        """Gain-weighted ground area (m^2) inside the full-bandwidth delay window: the area whose echoes, at the
        gain of the reference point, would give the clutter power of one pulse."""
        e = self._e
        mid = len(e['rt']) // 2
        t1, t2 = float(e['toa'][0][mid]), float(e['toa'][1][mid])
        if not np.isfinite(t1 + t2) or t2 <= t1:
            return None
        cg = max(np.cos(self.graze), 0.05)
        g1, g2 = 0.5 * C * t1 / cg, 0.5 * C * t2 / cg
        w = g2 - g1
        rg = np.linspace(g1 - 0.25 * w, g2 + 0.25 * w, 96)
        dr, dc = rg[1] - rg[0], w / 64
        half, last = w, None
        while True:
            cr = np.arange(-half, half + 0.5 * dc, dc)
            pts = self.ref_point + rg[:, None, None] * self.range_dir + cr[None, :, None] * self.cross_dir
            ev = self._evaluate(pts, clamp=True)
            area = float(ev['power'][(ev['margin'] >= 0) & ~ev['clamped']].sum() * dr * dc)
            if (last is not None and area - last <= 0.01 * area) or half >= 16 * w:
                return area
            last, half = area, 2 * half


def _phase_sign(m):
    """The phase sign of the file's samples as fastsar.io reads them: Global.SGN, except for Capella collections,
    which declare +1 while their phase follows -1 (see io.read_cphd). -1: a later echo has the phase
    exp(-j 2 pi f delay)."""
    try:
        sgn = int(m.Global.SGN)
    except (AttributeError, TypeError, ValueError):
        return -1
    collector = str(getattr(getattr(m, 'CollectionID', None), 'CollectorName', '') or '')
    return -1 if collector.lower().startswith('capella') else sgn


def _line_fit(tau, prof, lo, hi):
    """Robust straight line through the range profile between the delays lo and hi: medians of 3 to 24 groups of
    bins, least squares, and one pass that drops groups standing well above the line (echoes). None when the
    interval holds too few bins."""
    sel = np.flatnonzero((tau >= lo) & (tau <= hi))
    if len(sel) < 48:
        return None
    sel = sel[np.argsort(tau[sel])]
    groups = np.array_split(sel, int(np.clip(len(sel) // 64, 3, 24)))
    x, y = np.array([tau[g].mean() for g in groups]), np.array([np.median(prof[g]) for g in groups])
    c = np.polyfit(x, y, 1)
    if len(x) >= 6:
        res = y - np.polyval(c, x)
        keep = res <= 2.5 * 1.4826 * np.median(np.abs(res - np.median(res))) + np.median(res)
        if 4 <= keep.sum() < len(x):
            c = np.polyfit(x[keep], y[keep], 1)
    return c


def _measure_noise(r, ch, pv, fsel, K, history=None):
    """Noise and clutter power per phase-history sample of the pulses fsel, from a few blocks of consecutive pulses.

    Each block is compressed in range (a unitary transform over the samples, so white noise keeps its per-sample
    power in every delay bin) and the powers are averaged into a range profile. Thermal noise is taken, where the
    file saves an extended delay swath well beyond the scene (TOAE1, TOAE2), from straight lines fitted to the
    profile on either side of the scene and continued under it: after compression against a pulse of finite length
    the noise floor falls linearly toward the ends of the saved swath. Otherwise, and as an upper bound in every
    case, it is the least cell of a coarse, smoothed range-Doppler power map of the scene swath, which sees the
    noise wherever the pulse repetition frequency exceeds the Doppler band of the beam. Clutter is the rest of the
    power in the scene swath TOA1..TOA2, expressed per sample.

    Cost. Up to _NOISE_BLOCKS blocks of _NOISE_BLOCK_PULSES pulses are transformed, and fewer or shorter blocks
    when a pulse is long, so that about _NOISE_BUDGET samples are: two blocks for a pulse of 31,250 samples, one
    from 62,500, and one of 64 pulses beyond that. Every pulse keeps its whole band, since the floor's shape in
    delay, which the fit relies on, is that of the whole band. A block holds over a million noise samples, a
    statistical error of the noise power under 0.1%; on an Umbra collection of 120,736 samples per pulse 64 pulses
    give the level of 512 to 0.03 dB. history: the pulses fsel as read_cphd returned them [len(fsel), K]
    (FastSAR's sign: a later echo has the phase exp(-j 2 pi f delay)); they are used in place of reading the
    pulses from the file a second time.

    -> dict(noise, clutter, method, ..., footprint): footprint is the range-Doppler power map of the same blocks
    over a delay window three times the scene swath wide (within the saved delays), for the comparison with the
    antenna model (Radiometry.footprint), or None when the window holds too few bins."""
    from scipy import fft as sfft
    names = pv.dtype.names
    sgn = -1 if history is not None else _phase_sign(r.cphd_meta)   # the delay axis mirrors with the wrong sign
    first, span = int(fsel[0]), int(fsel[-1]) - int(fsel[0]) + 1
    nb = int(min(_NOISE_BLOCK_PULSES, span))
    if nb * int(K) > _NOISE_BUDGET and nb >= 128:                   # a long pulse: half a block
        nb //= 2
    nblk = int(max(1, min(_NOISE_BLOCKS, span // nb, _NOISE_BUDGET // (nb * int(K)))))
    starts = np.unique(np.rint(np.linspace(first, first + span - nb, nblk)).astype(int)) if nblk > 1 else \
        np.array([first + (span - nb) // 2])                        # one block: the middle of the aperture
    rows = np.concatenate([np.arange(p, p + nb) for p in starts])
    tg = _toa(r, ch)
    if tg is not None and history is None:
        raise ValueError('a time-of-arrival file is measured from its history as read_cphd returns it')
    scss = float(np.mean(_pvp(pv, 'SCSS')[rows])) if tg is None else float(np.mean(tg['df'][rows]))
    if tg is None and 'FX1' in names and 'FX2' in names and 'SC0' in names:
        # the delays the samples hold on the grid the reader takes (a grid wider than the band whose samples hold it
        # over all of them: Capella, processor 2.45 to 2.58; io.band_over_samples)
        from .io import band_over_samples, _mean_power
        coll = getattr(r.cphd_meta, 'CollectionID', None)
        got = band_over_samples(_pvp(pv, 'SC0')[rows], _pvp(pv, 'SCSS')[rows], _pvp(pv, 'FX1')[rows],
                                _pvp(pv, 'FX2')[rows], int(K), getattr(coll, 'CollectorName', None),
                                lambda: _mean_power(r, ch, int(K), first, first + span, history))[1]
        scss = float(np.mean(got))
    Ku, k0 = int(K), 0
    tau = np.fft.fftfreq(Ku, scss)
    t1, t2 = float(np.mean(_pvp(pv, 'TOA1')[rows])), float(np.mean(_pvp(pv, 'TOA2')[rows]))
    (t1, t2), _ = _held_window(t1, t2, float(tau.min()), float(tau.max()))     # as the samples hold it
    t1, t2 = float(t1), float(t2)
    sw = (tau >= t1) & (tau <= t2)
    if sw.sum() < 8:
        sw = np.ones(Ku, bool)
    nsw, total = int(sw.sum()), len(rows) * int(sw.sum())
    nd, nr = max(min(32, nb // 4), 1), max(min(16, nsw // 8), 1)
    while nd * nr * _CELL_SAMPLES > total and nr > 1:
        nr //= 2
    while nd * nr * _CELL_SAMPLES > total and nd > 4:
        nd //= 2
    w = np.hanning(nb + 2)[1:-1]
    prof, cells = np.zeros(Ku), np.zeros((nd, nr))
    # the footprint map: Doppler cells by delay cells over a window about the scene swath
    ext = 'TOAE1' in names and 'TOAE2' in names
    e1, e2 = (float(np.mean(_pvp(pv, 'TOAE1')[rows])), float(np.mean(_pvp(pv, 'TOAE2')[rows]))) if ext else (t1, t2)
    if ext:
        (e1, e2), moved = _held_window(e1, e2, float(tau.min()), float(tau.max()))
        e1, e2, ext = float(e1), float(e2), not bool(moved)     # (an extended window placed elsewhere is not used)
        if not ext:
            e1, e2 = t1, t2
    lo, hi = max(e1, t1 - (t2 - t1), float(tau.min())), min(e2, t2 + (t2 - t1), float(tau.max()))
    fwi = np.flatnonzero((tau >= lo) & (tau < hi))
    nt, ndf = int(min(48, len(fwi) // 4)), int(min(32, nb))
    while nb % ndf:
        ndf -= 1
    fmap = None
    if nt >= 8 and ndf >= 8 and hi > lo:
        edges = np.linspace(lo, hi, nt + 1)
        order = np.argsort(tau[fwi], kind='stable')
        fwi = fwi[order]
        bounds = np.searchsorted(tau[fwi], edges[:-1], side='left')
        fmap = np.zeros((ndf, nt))
    for p0 in starts:
        if history is not None:
            s = np.asarray(history[int(p0) - first:int(p0) - first + nb, k0:k0 + Ku])
        else:
            s = np.asarray(r.read_chip((int(p0), int(p0) + nb), (k0, k0 + Ku), index=ch)).reshape(nb, Ku)
        rc = sfft.ifft(s, axis=1, workers=-1) * np.sqrt(Ku) if sgn < 0 else sfft.fft(s, axis=1, workers=-1) / np.sqrt(Ku)
        del s
        pw = rc.real * rc.real
        pw += rc.imag * rc.imag
        prof += pw.sum(0, dtype=np.float64)
        rd = sfft.fft(rc[:, sw] * w[:, None].astype(rc.real.dtype), axis=0, workers=-1)
        pw = (rd.real ** 2 + rd.imag ** 2) / float(np.sum(w * w))
        del rd
        pw = pw[:nd * (nb // nd), :nr * (nsw // nr)].reshape(nd, nb // nd, nr, nsw // nr)
        cells += pw.mean((1, 3), dtype=np.float64)
        del pw
        if fmap is not None:
            rd = sfft.fft(rc[:, fwi] * w[:, None].astype(rc.real.dtype), axis=0, workers=-1)
            pw = (rd.real.astype(np.float64) ** 2 + rd.imag.astype(np.float64) ** 2).reshape(ndf, nb // ndf, -1).sum(1)
            fmap += np.add.reduceat(pw, bounds, axis=1)
            del rd, pw
        del rc
    prof /= len(rows)
    cells /= len(starts)
    if nd >= 6:
        cells = (np.roll(cells, 1, 0) + cells + np.roll(cells, -1, 0)) / 3
    rd_min = float(cells.min())
    model, method, ext_level = None, 'range-Doppler minimum', None
    if ext:
        e1, e2, width = max(e1, float(tau.min())), min(e2, float(tau.max())), t2 - t1
        lines = [c for c in (_line_fit(tau, prof, e1 + 0.15 * (t1 - e1), t1 - width) if t1 - width - e1 > 0.6 * width else None,
                             _line_fit(tau, prof, t2 + width, e2 - 0.15 * (e2 - t2)) if e2 - t2 - width > 0.6 * width else None)
                 if c is not None]
        if lines:
            m = np.min([np.polyval(c, tau[sw]) for c in lines], axis=0)
            ext_level = float(m.mean())
            if np.isfinite(ext_level) and 0 < ext_level <= 1.05 * rd_min and m.min() > 0:
                model, method = m, 'extended swath'
    if model is None:
        model = np.full(nsw, rd_min)
    noise = float(model.mean())
    clutter = float(np.maximum(prof[sw] - model, 0).sum() / Ku)
    how = ('straight lines fitted to the range-compressed power in the extended delay swath on either side of the '
           'scene and continued under it' if method == 'extended swath' else
           'the least cell of a smoothed %d x %d range-Doppler power map of the scene swath, an upper bound' % (nd, nr))
    note = (f'The noise power per sample ({noise:.4g}) was measured from {len(rows)} pulses in {len(starts)} blocks as {how}. '
            f'The clutter power per sample from the scene swath is {clutter:.4g}.')
    foot = None
    if fmap is not None:
        # the frequency a Doppler shift is counted at: in one delay bin the phase of an echo turns at the middle of
        # its band, not at the first sample's frequency
        fx = [n for n in ('FX1', 'FX2', 'Fx1', 'Fx2') if n in names]
        f0 = 0.5 * float(np.mean(_pvp(pv, fx[0])[rows]) + np.mean(_pvp(pv, fx[1])[rows])) if len(fx) >= 2 else \
            float(np.mean(_pvp(pv, 'SC0')[rows])) + (k0 + 0.5 * (Ku - 1)) * scss
        # the noise under the map: the per-bin floor (the fitted lines, else the least cell) summed over each cell
        per_bin = np.maximum(np.min([np.polyval(c, tau[fwi]) for c in lines], axis=0), 0.0) if method == 'extended swath' \
            else np.full(len(fwi), rd_min)
        floor = np.add.reduceat(per_bin, bounds) * (nb // ndf) * float(np.sum(w * w))
        foot = dict(power=fmap / len(starts), edges=edges, nb=nb, start=int(starts[len(starts) // 2]), sgn=sgn, f0=f0,
                    window=(t1, t2), extended=(e1, e2) if ext else None, floor=floor,
                    starts=[int(p) for p in starts])
    return dict(noise=noise, clutter=clutter, method=method, rd_min=rd_min, extended=ext_level, pulses=len(rows),
                swath=(t1, t2), profile_mean=float(prof.mean()), note=note, footprint=foot, samples=Ku)


def _ring(tasked):
    """The corners of the tasked area [4, 3] ordered around their centroid."""
    q = np.asarray(tasked, np.float64).reshape(-1, 3)
    d = q[:, :2] - q[:, :2].mean(0)
    return q[np.argsort(np.arctan2(d[:, 1], d[:, 0]))]


def _in_polygon(xy, poly):
    """Even-odd test of the points xy [..., 2] against the polygon poly [n, 2]."""
    x, y = xy[..., 0], xy[..., 1]
    inside = np.zeros(x.shape, bool)
    for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, 0)):
        if y1 != y2:
            inside ^= ((y1 > y) != (y2 > y)) & (x < x1 + (y - y1) * (x2 - x1) / (y2 - y1))
    return inside


def _weights(nodes, i):
    """Left node and weight of the right node for linear interpolation at the indices i between sorted nodes."""
    if len(nodes) == 1:
        return np.zeros(len(i), np.intp), np.zeros(len(i))
    k = np.clip(np.searchsorted(nodes, i, side='right') - 1, 0, len(nodes) - 2)
    return k, (i - nodes[k]) / (nodes[k + 1] - nodes[k])


def _untrusted(kind):
    """Why a model without a trusted antenna pattern gives no area but the tasked one."""
    return (f'area {kind!r}: the antenna block of the file does not describe the beam the data show, as the file '
            'points it or with each boresight on its scene reference point, or it points off the scene where the data '
            'could not be checked (Radiometry.footprint, Radiometry.notes), so the signal '
            "has no modeled edge to follow; only 'tasked' can be processed")


def area_mask(rad, points, kind, bandwidth_area, samples, tasked=None, tasked_rniirs=None, *, ambiguities=True,
              black_sigma0_db=-10.0):
    """The part of a ground grid to process, as a boolean mask [n1, n2], and a dict describing it.

    rad: a Radiometry. points: a regular ground grid [n1, n2, 3] in the local frame (the grid is needed, not a list
    of points: the area is a connected region of it). bandwidth_area, samples and ambiguities describe the image as
    in Radiometry.snr. tasked: the four corners [4, 3] of the tasked area (cphd._image_area). kind selects the area:

      'tasked'          the tasked polygon;
      'tasked_quality'  where the predicted RNIIRS is at least the tasked one: tasked_rniirs when given, else the
                        PREDICTED_RNIIRS parameter of the SICD given to rad, else the lowest RNIIRS the model
                        predicts inside the tasked polygon;
      a number          where the predicted RNIIRS is at least that number;
      'black'           where a scene of sigma zero black_sigma0_db (dB) has an SNR of at least 1, ambiguities
                        counted as noise: where the noise-equivalent sigma zero plus the ambiguity level is at most
                        black_sigma0_db. The range swath is opened to the extended delay window TOAE1..TOAE2 of
                        the file when it has one.

    The RNIIRS of the two middle kinds is the RGIQE's, for its own reference scene (rad.sigma0_db: 0 dB for a
    co-polarized channel, -6.02 dB for a cross-polarized one), so that it is the rating sarpy's PREDICTED_RNIIRS
    states; black_sigma0_db does not enter it. The black edge refers to the ground instead: with the default of
    -10 dB it lies where terrain of that brightness sinks into the noise and the ambiguities, which keeps most of
    what an image out to an SNR of 1 of the reference scene would show at less area.

    Apart from 'tasked', the mask is the union of the tasked polygon with the connected region that meets the
    criterion and contains the scene reference point or touches the polygon, so it never falls short of the tasked
    area. Points where the antenna pattern is not known do not meet any criterion, and a model whose antenna
    pattern the data contradict (rad.pointing None) gives no area but 'tasked': a ValueError says so. A lower RNIIRS
    threshold gives a larger area, and so does a lower black_sigma0_db. 'black' contains the area of every RNIIRS threshold that needs
    a reference SNR of at least rad.sigma0_db - black_sigma0_db (10 dB for a co-polarized channel at the default);
    a threshold that needs less, a low RNIIRS at a large bandwidth area or a tasked quality met at a low SNR, gives
    an area that reaches beyond 'black' across the beam. Grids of more than about 300,000 points are evaluated on
    a lattice of at most 257 nodes per axis and interpolated.

    The dict holds kind, criterion ('polygon', 'rniirs' or 'snr'), threshold, snr_threshold, black_sigma0_db (for
    'black', else None), tasked_rniirs and tasked_rniirs_source, center_rniirs, center_snr_db and nesz_ref_db (model
    values at the reference point, for the reference scene), level_source, border (whether the mask reaches the
    first and last row and the first and last column of the grid), notes and level.

    level is a float32 array of the mask's shape with level >= 0 exactly where the mask is set, for drawing the
    boundary more finely than the grid: interpolate it bilinearly and keep what is >= 0. Inside the mask it is the
    margin by which the criterion is met (0 where a point of the tasked polygon does not meet it), outside the
    margin by which it is missed, at most -0.001 (also for points that meet the criterion in a region not connected
    to the scene). The margin is the lesser of the predicted RNIIRS minus the threshold (for 'black' the SNR in dB
    of a scene of black_sigma0_db) and the time in microseconds by which the echo lies inside the delay window, so
    only its sign and its zero crossing mean the same thing everywhere. For 'tasked' it is +1 inside the polygon and
    -1 outside."""
    from scipy import ndimage
    pts = np.asarray(points, np.float64)
    if pts.ndim != 3 or pts.shape[-1] != 3:
        raise ValueError('points must be a ground grid of shape [n1, n2, 3]')
    n1, n2 = pts.shape[:2]
    ring = None if tasked is None else _ring(tasked)
    notes = []
    c_snr = float(rad.snr(rad.ref_point[None], bandwidth_area, samples, ambiguities)[0])
    info = dict(kind=kind, criterion='polygon', threshold=None, snr_threshold=None, black_sigma0_db=None,
                tasked_rniirs=None,
                tasked_rniirs_source=None, center_rniirs=float(snr_to_rniirs(bandwidth_area, c_snr)),
                center_snr_db=float(10 * np.log10(max(c_snr, 1e-30))),
                nesz_ref_db=float(10 * np.log10(rad._nesz_ref(bandwidth_area, samples))),
                level_source=rad.level_source, border=(False,) * 4, notes=notes)
    if tasked_rniirs is not None:
        info['tasked_rniirs'], info['tasked_rniirs_source'] = float(tasked_rniirs), 'argument'
    elif rad.sicd_rniirs is not None:
        info['tasked_rniirs'], info['tasked_rniirs_source'] = float(rad.sicd_rniirs), 'sicd'
    if isinstance(kind, str) and kind not in ('tasked', 'tasked_quality', 'black'):
        try:
            kind = float(kind)
        except ValueError:
            raise ValueError("kind must be 'tasked', 'tasked_quality', 'black' or an RNIIRS value") from None

    def polygon(rows=slice(None)):
        return _in_polygon(pts[rows, :, :2], ring[:, :2])

    def border(mask):
        return bool(mask[0].any()), bool(mask[-1].any()), bool(mask[:, 0].any()), bool(mask[:, -1].any())

    if isinstance(kind, str) and kind == 'tasked':
        if ring is None:
            raise ValueError("kind 'tasked' needs the tasked area")
        mask = polygon()
        info['border'], info['level'] = border(mask), np.where(mask, 1.0, -1.0).astype(np.float32)
        return mask, info
    if getattr(rad, 'pointing', 'file') is None and getattr(rad, 'has_antenna', True):
        raise ValueError(_untrusted(kind))
    extended, scene = False, None
    if isinstance(kind, str) and kind == 'black':
        if not np.isfinite(float(black_sigma0_db)):
            raise ValueError(f'black_sigma0_db must be a sigma zero in dB, got {black_sigma0_db!r}')
        info['criterion'], thr = 'snr', 1.0
        info['threshold'], info['black_sigma0_db'] = 1.0, float(black_sigma0_db)
        scene = float(black_sigma0_db)                              # the SNR of this scene, not of the RGIQE's
        extended = bool(rad.has_extended)
        if extended:
            notes.append('The range swath is opened to the extended delay window TOAE1..TOAE2 of the file, in which '
                         'the echoes do not have the full bandwidth everywhere, so the resolution degrades toward its ends.')
    else:
        if isinstance(kind, str):                                   # 'tasked_quality'
            if info['tasked_rniirs'] is None:
                if ring is None:
                    raise ValueError("kind 'tasked_quality' needs the tasked area, tasked_rniirs or a SICD that "
                                     'gives PREDICTED_RNIIRS')
                u = np.linspace(0, 1, 17)
                lat = ((1 - u)[:, None, None] * ((1 - u)[None, :, None] * ring[0] + u[None, :, None] * ring[1])
                       + u[:, None, None] * ((1 - u)[None, :, None] * ring[3] + u[None, :, None] * ring[2]))
                s_t, m_t, _, c_t = rad._fields(lat, bandwidth_area, samples, ambiguities)
                if c_t.all():
                    raise ValueError('the antenna pattern is not known anywhere in the tasked area; give tasked_rniirs')
                info['tasked_rniirs'] = float(snr_to_rniirs(bandwidth_area, s_t[~c_t].min()))
                info['tasked_rniirs_source'] = 'model'
                notes.append('No tasked RNIIRS was given and the SICD parameters hold none, so the tasked quality is '
                             f"the lowest RNIIRS the model predicts inside the tasked area, {info['tasked_rniirs']:.2f}.")
                if (m_t < 0).any():
                    notes.append('Part of the tasked area lies outside the delay window TOA1..TOA2 in which the '
                                 'echoes have the full bandwidth; the tasked quality ignores that loss.')
            r_min = info['tasked_rniirs']
        else:
            r_min = float(kind)
        info['criterion'], info['threshold'] = 'rniirs', r_min
        thr = float(rniirs_to_snr(bandwidth_area, r_min))
        if info['center_rniirs'] < r_min:
            notes.append(f"The model predicts RNIIRS {info['center_rniirs']:.2f} at the reference point, below the "
                         f'threshold of {r_min:.2f}, so no area beyond the tasked one qualifies.')
    info['snr_threshold'] = thr
    # the criterion on the grid, or on a lattice of its nodes
    direct = n1 * n2 <= 300000
    i1 = np.arange(n1) if direct else np.unique(np.rint(np.linspace(0, n1 - 1, min(n1, 257))).astype(int))
    i2 = np.arange(n2) if direct else np.unique(np.rint(np.linspace(0, n2 - 1, min(n2, 257))).astype(int))
    lat = pts if direct else pts[i1][:, i2]
    snr, mg, mge, cl = rad._fields(lat, bandwidth_area, samples, ambiguities, scene)
    mg = mge if extended else mg
    snr = np.where(cl, 0.0, snr)
    ok = (snr >= thr) & (mg >= 0)
    if info['criterion'] == 'snr':
        crit = 10 * np.log10(np.maximum(snr, 1e-6))                 # thr is 1
    else:
        crit = snr_to_rniirs(bandwidth_area, snr) - info['threshold']
    lev = np.minimum(crit, 1e6 * np.maximum(mg, -1e-4))
    if cl.any() and (ok & ndimage.binary_dilation(cl)).any():
        notes.append('The area is limited in places by the extent to which the antenna pattern is known.')
    lab, _ = ndimage.label(ok)
    seed = np.zeros(ok.shape, bool)
    d = lat[..., :2] - rad.ref_point[:2]
    j = np.unravel_index(np.argmin((d * d).sum(-1)), ok.shape)
    step = max(np.linalg.norm(lat[min(1, len(i1) - 1), 0] - lat[0, 0]), np.linalg.norm(lat[0, min(1, len(i2) - 1)] - lat[0, 0]))
    if np.hypot(*d[j]) <= 1.5 * step:
        seed[j] = True
    if ring is not None:
        seed |= _in_polygon(lat[..., :2], ring[:, :2])
    region = np.isin(lab, np.unique(lab[seed & ok])) & ok
    level = np.empty((n1, n2), np.float32)
    if direct:
        mask = region
        if ring is not None:
            mask = mask | polygon()
        level[:] = np.where(mask, np.maximum(lev, 0.0), np.minimum(lev, -1e-3))
    else:
        mask = np.zeros((n1, n2), bool)
        k2, w2 = _weights(i2, np.arange(n2))
        reg = region.astype(np.float64)
        for a in range(0, n1, 512):
            rows = slice(a, min(a + 512, n1))
            k1, w1 = _weights(i1, np.arange(rows.start, rows.stop))

            def up(f):
                g = f[k1] * (1 - w1)[:, None] + f[np.minimum(k1 + 1, len(i1) - 1)] * w1[:, None]
                return g[:, k2] * (1 - w2) + g[:, np.minimum(k2 + 1, len(i2) - 1)] * w2
            m = (up(snr) >= thr) & (up(mg) >= 0) & (up(reg) > 0)
            mask[rows] = m | polygon(rows) if ring is not None else m
            lv = up(lev)
            level[rows] = np.where(mask[rows], np.maximum(lv, 0.0), np.minimum(lv, -1e-3))
    info['border'], info['level'] = border(mask), level
    return mask, info


def area_bounds(rad, kind, center, e1, e2, bandwidth_area, samples, tasked=None, tasked_rniirs=None, *, step=50.0,
                limit=30e3, ambiguities=True, black_sigma0_db=-10.0):
    """Bounding rectangle (lo1, hi1, lo2, hi2), in meters from `center` along the horizontal unit vectors e1 and e2
    (local frame), of the area area_mask selects; the other arguments are area_mask's. The mask is evaluated on a
    grid of spacing `step` (m) through the center that grows on every side the mask reaches until it no longer does
    or the side is `limit` (m) from the center; the result is padded by one step and always contains the tasked
    area."""
    center, e1, e2 = (np.asarray(v, np.float64) for v in (center, e1, e2))
    box = None
    if tasked is not None:
        d = np.asarray(tasked, np.float64).reshape(-1, 3) - center
        box = np.array([(d @ e1).min(), (d @ e1).max(), (d @ e2).min(), (d @ e2).max()])
    if isinstance(kind, str) and kind == 'tasked':
        if box is None:
            raise ValueError("kind 'tasked' needs the tasked area")
        return tuple(float(v) for v in box)
    sign = np.array([-1.0, 1.0, -1.0, 1.0])
    ext = np.full(4, 2000.0) if box is None else np.maximum(sign * box, 0) + 2 * step      # distance of each side
    ext = np.minimum(ext, limit)
    while True:
        a = np.arange(-np.ceil(ext[0] / step), np.ceil(ext[1] / step) + 1) * step
        b = np.arange(-np.ceil(ext[2] / step), np.ceil(ext[3] / step) + 1) * step
        pts = center + a[:, None, None] * e1 + b[None, :, None] * e2
        mask, info = area_mask(rad, pts, kind, bandwidth_area, samples, tasked, tasked_rniirs, ambiguities=ambiguities,
                               black_sigma0_db=black_sigma0_db)
        grow = np.array(info['border']) & (ext < limit)
        if not grow.any():
            break
        ext = np.where(grow, np.minimum(np.maximum(1.5 * ext, ext + 4 * step), limit), ext)
    if not mask.any():
        return tuple(float(v) for v in (box if box is not None else np.zeros(4)))
    r1, r2 = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    out = np.array([a[r1[0]] - step, a[r1[-1]] + step, b[r2[0]] - step, b[r2[-1]] + step])
    out = np.clip(out, -limit, limit)
    if box is not None:
        out = np.array([min(out[0], box[0]), max(out[1], box[1]), min(out[2], box[2]), max(out[3], box[3])])
    return tuple(float(v) for v in out)


def support_area(ant, band, point):
    """Ground-plane area (cycles^2 / m^2) of the spatial-frequency support of a spotlight image at the ground point
    `point` [3] (local frame): pulse p at frequency f lies at (2 f / c) times the horizontal part of the unit vector
    from the antenna (ant [P, 3]) to the point, and the support is the region these sweep over the pulses and over
    the band (first, last frequency in Hz). This is the area the samples fill, as the calibration needs it; the
    product of the bandwidths of its bounding rectangle is larger."""
    u = np.asarray(point, np.float64) - np.asarray(ant, np.float64)
    u = (u / np.linalg.norm(u, axis=1, keepdims=True))[:, :2]
    ring = np.concatenate([2 * band[0] / C * u, 2 * band[1] / C * u[::-1]])
    x, y = ring[:, 0], ring[:, 1]
    return float(0.5 * abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))))


def clutter_gain(ant, fmin, df, K, point, pulse_weights=None, frequency_weights=None):
    """The mean pixel power of clutter of sigma zero 1 whose samples have unit power for a 1 m^2 point, in an image
    that sums the samples with the weights w_p w_k: the sum over the samples of w^2 times the density of the samples
    in the ground plane's spatial frequencies (samples per cycle^2 / m^2) at the ground point `point` [3]. A sample
    of pulse p at frequency f fills the cell (2 f / c) (2 df / c) |u_p x du_p|, u_p the horizontal part of the unit
    vector from the antenna (ant [P, 3]) to the point and du_p its step from pulse to pulse. For samples spread
    evenly over the support this is samples sum(w^2) / support_area; pulses spaced unevenly in angle (a squinted or
    curved track) move it by up to 0.1 dB under a Taylor window. Weights default to ones."""
    u = np.asarray(point, np.float64) - np.asarray(ant, np.float64)
    u = (u / np.linalg.norm(u, axis=1, keepdims=True))[:, :2]
    du = np.gradient(u, axis=0)
    cell_p = np.abs(u[:, 0] * du[:, 1] - u[:, 1] * du[:, 0])
    cell_k = (2 * (fmin + df * np.arange(int(K))) / C) * (2 * df / C)
    wp = np.ones(len(u)) if pulse_weights is None else np.asarray(pulse_weights, np.float64)
    wk = np.ones(int(K)) if frequency_weights is None else np.asarray(frequency_weights, np.float64)
    return float((wp * wp / np.maximum(cell_p, 1e-300)).sum() * (wk * wk / cell_k).sum())


def _fit_2d(u, v, f, order):
    """Least squares in the relative error of a polynomial of the given order in each of u and v (in [-1, 1]) to the
    positive values f: coefficients [order + 1, order + 1] in powers of u and v."""
    cheb = np.polynomial.chebyshev
    V = cheb.chebvander2d(u, v, [order, order])
    c = np.linalg.lstsq(V / f[:, None], np.ones(len(f)), rcond=None)[0].reshape(order + 1, order + 1)
    T = np.zeros((order + 1, order + 1))                           # Chebyshev to power basis, by columns
    for k in range(order + 1):
        p = cheb.cheb2poly(np.eye(order + 1)[k])
        T[:len(p), k] = p
    return T @ c @ T.T


def calibration(rad, sicd, samples, bandwidth_area, coherent=None, noise=None, *, clutter=None, tasked=None,
                region=None, tolerance_db=0.1, max_order=8, constant=None):
    """The content of the SICD Radiometric block of an image of the collection, from the collection's own levels.

    rad: a Radiometry with the file's PTRef (level_source 'cphd': with its PNRef; 'cphd+measured': with the noise
    measured from the phase history; a measurement that finds no noise leaves the noise level out). sicd: the
    image's SICD metadata (io.SICDMetadata), whose projection gives each pixel's ground point. samples: the
    number of phase-history values the image sums (pulses x samples per pulse). bandwidth_area: the ground-plane
    area of their spatial-frequency support (support_area). coherent, noise: the sum of the aperture weights over
    the samples and the sum of their squares (both `samples` for an unweighted image, the default). clutter: the
    sum of the squared weights times the samples' density in spatial frequency (clutter_gain); default samples
    noise / bandwidth_area, its value for samples spread evenly over the support.

    The formers sum the weighted samples without normalization. With PTRef the per-sample power of a 1 m^2 point at
    the scene reference point, PN the noise power per sample and G(x) the two-way gain at the ground point x
    relative to the reference point (Radiometry.gain_db: the image is not corrected for the antenna pattern), the
    image has

        peak power of a point of 1 m^2             coherent^2 PTRef G(x)
        mean power of clutter of sigma zero 1      clutter PTRef G(x)
        mean power of thermal noise                noise PN

    so pixel power times 1 / (coherent^2 PTRef G(x)) is RCS in m^2, and times 1 / (clutter PTRef G(x)) it is
    sigma zero. Beta zero is sigma zero / cos(SlopeAng) and gamma zero sigma zero / sin(GrazeAng),
    SICD's relations, with the angles of the scene center point. The four factors are properties of the ground
    point, the same for a ground-plane and a slant-plane image of it. Each is written as a polynomial in SICD's
    image coordinates (meters from the scene center point along rows and along columns), a constant times one fit
    of 1 / G(x) by least squares in the relative error on a lattice over the image; the order, the same in both
    coordinates, is the lowest for which the fit is within tolerance_db of the model on a finer lattice, up to
    max_order (order 8 follows a gain that falls some 30 dB over the image; where no order reaches the tolerance, the
    one with the least error is taken and residual_db says what it is). tasked: the corners [4, 3] of the tasked area,
    for the residual there. region: a function of lattice points [n1, n2, 3] (local) -> the mask of those to fit
    and to judge: the pixels that hold data (default: all of them; a slant-plane image is zero beyond the ground
    that was formed, and the polynomials mean nothing there). Points where the antenna pattern is not known are
    left out. constant: write the factors as constants, their values at the scene reference point (G = 1), without
    the modeled gain's variation over the image; None: when the model has no trusted antenna pattern
    (rad.pointing None: the data contradict the antenna block as the file points it and pointed at the scene
    reference point, or the file has none), in which case the variation would be wrong.

    -> dict(source (rad.level_source), noise_db (thermal noise power of a pixel, dB: NoisePoly, a constant; None
    without a noise power), rcs, sigma0, beta0, gamma0 (coefficients [n + 1, n + 1], exponent of the row coordinate
    first), order, residual_db (largest error of the fit over the region), tasked_residual_db (over the tasked
    area, or None), gain_span_db (the range of G over the region), nesz_db (noise-equivalent sigma zero at the
    scene center point, or None), constant (whether the factors were written without the gain's variation; order is
    then 0 and residual_db None), scp, urow, ucol (the frame the polynomials are in, ECF))."""
    from .io import ecf_to_local
    if getattr(rad, 'pt_ref', None) is None:
        raise ValueError('the calibration needs the PTRef of the CPHD file '
                         f"(level_source 'cphd' or 'cphd+measured', not {rad.level_source!r})")
    n = float(samples)
    coherent, noise = (n if v is None else float(v) for v in (coherent, noise))
    rows, cols = int(sicd.ImageData.NumRows), int(sicd.ImageData.NumCols)
    r0, c0 = float(sicd.ImageData.SCPPixel.Row), float(sicd.ImageData.SCPPixel.Col)
    ssr, ssc = float(sicd.Grid.Row.SS), float(sicd.Grid.Col.SS)
    hx, hy = (max(abs(a), abs(b), 1.0) for a, b in ((-r0 * ssr, (rows - 1 - r0) * ssr),
                                                    (-c0 * ssc, (cols - 1 - c0) * ssc)))

    def lattice(m):
        """m x m pixels over the image: coordinates in [-1, 1], 1 / G, and which of them count."""
        r, c = np.meshgrid(np.linspace(0, rows - 1, m), np.linspace(0, cols - 1, m), indexing='ij')
        pts = ecf_to_local(sicd.project_image_to_ground(np.stack([r, c], -1)), rad.meta)
        ev = rad._evaluate(pts, clamp=True)
        ok = np.isfinite(pts).all(-1) & ~ev['clamped'] & (ev['gain'] > 0)
        if region is not None:
            ok &= np.asarray(region(pts), bool)
        inside = None if tasked is None else _in_polygon(pts[..., :2], _ring(tasked)[:, :2])
        return ((r - r0) * ssr / hx)[ok], ((c - c0) * ssc / hy)[ok], 1.0 / ev['gain'][ok], \
            None if inside is None else inside[ok]

    if constant is None:
        constant = getattr(rad, 'pointing', 'file') is None
    u, v, f, _ = lattice(33)
    uu, vv, ff, inside = lattice(64)                               # the fit is judged between its own nodes
    if len(f) < 4 or len(ff) < 4:
        raise ValueError('the antenna pattern is known at too few points of the image for a fit of the scale factors')
    best = (None, 0, np.ones((1, 1)), np.zeros(len(ff))) if constant else None
    for order in range(0, 0 if constant else int(max_order) + 1):
        if (order + 1) ** 2 > len(f):
            break
        coef = _fit_2d(u, v, f, order)
        p = np.polynomial.polynomial.polyval2d(uu, vv, coef)
        err = np.abs(10 * np.log10(np.where(p > 0, p, 1e-300) / ff))
        res = float(err.max())
        if best is None or res < best[0]:
            best = (res, order, coef, err)
        if res <= tolerance_db:
            break
    res, order, coef, err = best
    k = np.arange(order + 1)
    inv_gain = coef / (hx ** k[:, None] * hy ** k[None, :])         # 1 / G in meters from the scene center point
    rcs = 1.0 / (coherent ** 2 * rad.pt_ref)
    sigma = 1.0 / ((n * noise / float(bandwidth_area) if clutter is None else float(clutter)) * rad.pt_ref)
    slope, graze = np.radians(float(sicd.SCPCOA.SlopeAng)), np.radians(float(sicd.SCPCOA.GrazeAng))
    pn = rad.noise_per_sample
    noise_db = float(10 * np.log10(noise * pn)) if pn is not None and pn > 0 else None
    return dict(source=rad.level_source, noise_db=noise_db, rcs=rcs * inv_gain, sigma0=sigma * inv_gain,
                beta0=sigma / np.cos(slope) * inv_gain, gamma0=sigma / np.sin(graze) * inv_gain, order=int(order),
                residual_db=res, constant=bool(constant),
                tasked_residual_db=None if constant or inside is None or not inside.any() else float(err[inside].max()),
                gain_span_db=float(10 * np.log10(ff.max() / ff.min())),
                nesz_db=None if noise_db is None else float(noise_db + 10 * np.log10(sigma * inv_gain[0, 0])),
                scp=np.asarray(sicd.GeoData.SCP.ECF.get_array(), np.float64),
                urow=np.asarray(sicd.Grid.Row.UVectECF.get_array(), np.float64),
                ucol=np.asarray(sicd.Grid.Col.UVectECF.get_array(), np.float64))
