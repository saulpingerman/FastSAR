"""Read a collection from CPHD and, optionally, the image grid of the matching SICD, into the arrays form_image
takes. The CPHD and SICD files are parsed by fastsar._cphdxml and fastsar._sicdxml. A CPHD 1.x file in the
time-of-arrival domain (range profiles: Global.DomainType TOA) is transformed to the frequency domain as it is
read (fastsar.toa), and everything below then applies to its frequency samples.

    col = fastsar.io.read_cphd('x_CPHD.cphd', sicd='x_SICD.nitf')
    img = fastsar.form_image(**col)

    col, meta = fastsar.io.read_cphd('x_CPHD.cphd', channel='HV', meta=True)  # a channel by polarization or identifier
    img = fastsar.backproject(col['S'], meta['tx'], col['fmin'], col['df'], points, rcv=meta['rcv'], ref=meta['ref'])

The local frame has y along ground range away from the radar, z up (the ellipsoid normal) and x = y x z, across the line of
sight (in the direction of flight for a radar that looks left, against it for one that looks right), with its
origin at the scene reference point (the mid-aperture one when it moves). With a SICD the output grid is the vendor's
own (pixel counts, spacings and image-plane axes) and the origin moves to the point under the grid's center pixel, so
that pixel (i, j) of the image is the SICD's column i and row j (when range runs along rows): img.T is the SICD
array. Without one, pass nx, ny, spx, spy, e1, e2 to form_image yourself.

Per-pulse frequency grids (FXFixed false: SC0 and SCSS vary from pulse to pulse) are resampled onto the common
grid of the median start frequency and spacing with a 16-tap Kaiser-windowed sinc, when the largest offset exceeds
regrid_tol samples. A moving scene reference point (SRPFixed false) is re-referenced to the mid-aperture point when
the change of range stays within a quarter of the unambiguous range; otherwise the data keep their per-pulse
reference, meta['ref'] gives it, and the collection must be imaged with backproject (form_image would refuse).

A file that leaves out vectors of an evenly timed pulse train (transmit-time steps of two or more pulse intervals:
a 2026 Capella spotlight leaves out 7,776 of 88,133 slots) is read with an empty pulse in each slot, its position
and times interpolated, so that the pulses are evenly spaced in time as the factorized former's pulse filters and
polar format's pulse resampling take them; exact backprojection gets the same image either way. A note gives the
count, and meta['vectors'] the file vector of each row (-1 for an empty pulse put in a slot).

phase_sign overrides the file's SGN (-1: the phase of a scatterer falls with frequency, the convention of
form_image; +1: the data are conjugated on reading). By default the file's SGN is used, except for Capella
collections, whose files declare +1 while their phase follows -1 (checked against the vendor's SICD).

The frequency of each sample is the file's SC0 + k SCSS, except where the file's grid does not hold its band as
stated: a band off the grid (ICEYE's dwell files, band_on_grid), or a grid wider than the band whose samples hold
the band over all of them (Capella's files of processor 2.45 to 2.58, band_over_samples). Both are read with a
warning that says what was changed.

troposphere ('auto', the default: where the file gives a nonzero delay) removes the per-pulse troposphere delay at
the scene reference point (PVP TDTropoSRP); 'file' does the same and notes a delay's absence; False keeps it; 'model'
removes the delay of a standard atmosphere (troposphere_delay) for files that give none. ICEYE's files give none
while ICEYE's own images include the correction and lie about 6 m in ground range from an uncorrected image at 26
degrees of incidence, so for an ICEYE file that gives none 'auto' removes the modeled delay, with a note. An uncorrected
delay displaces scatterers in range, by 3.8 m on the Umbra Panama collection (25.1 ns mean), 1.4 m at Silver Peak,
Nevada (9.1 ns), where the correction moves FastSAR's geocoded image 2 m toward its position in Sentinel-2 and NAIP
imagery. Removing it also
sharpens 1024 x 1024 Panama crops by 1 to 7 percent (fourth moment of the amplitude). Capella's SICD images include
the correction (a stripmap registers to within a pixel of Capella's SICD with it, 6 pixels or 3.7 m off without);
Umbra's do not. The ICEYE file checked (X38, 2026) gives a zero delay; without the modeled one its image would keep
the delay, 2.6 m in range, which places it 5.9 m from ICEYE's SICD in ground range.
"""
import numpy as np
from . import _deps

__all__ = ['read_cphd', 'read_collection', 'read_nisar', 'nisar_product', 'NISAR_RANGE_DELAY', 'read_palsar',
           'palsar_bursts', 'read_ers', 'ERS_CHIRP_RATE', 'read_sentinel1', 'sentinel1_bursts',
           'sentinel1_manifest', 'sentinel1_slc_delay', 'gps_seconds', 'read_sicd', 'SICDMetadata', 'sicd_points',
           'local_to_ecf', 'ecf_to_local', 'ecf_to_geodetic', 'geodetic_to_ecf', 'troposphere_delay', 'rereference',
           'range_window', 'band_on_grid', 'band_over_samples', 'capella_moving_beam_note']

from ._sicdxml import SICD as SICDMetadata  # noqa: E402  (the type of read_sicd's and products.sicd_meta's metadata)
from .raw import ERS_CHIRP_RATE  # noqa: E402  (read_ers's default chirp rate, Hz/s)
from . import _warnings  # noqa: E402

C = 299792458.0


def _sinc_regrid(S, u, taps=16, beta=8.0, nbins=4096, out=None, first=0, total=None):
    """Resample each row of S [P, K] at fractional sample positions u [P, K] (Kaiser-windowed sinc from a table of
    nbins fractional offsets; zero outside the row). u may be a function of a row slice returning its rows of u, so
    that the full array is never built; out=S resamples in place (rows are independent). first, total: S holds the
    samples first .. first + K - 1 of rows of `total` samples (a reader's sample selection), and u counts in the
    whole row: the weights and the samples that count as outside the row are then the whole row's."""
    P, K = S.shape
    total = K if total is None else total
    h = taps // 2
    fr = np.arange(nbins + 1) / nbins
    x = fr[:, None] - np.arange(-h + 1, h + 1)[None, :]
    W = (np.sinc(x) * np.i0(beta * np.sqrt(np.clip(1 - (x / h) ** 2, 0, None))) / np.i0(beta)).astype(np.float32)
    out = np.zeros_like(S) if out is None else out
    for p0 in range(0, P, 256):
        sl = slice(p0, min(P, p0 + 256))
        us = u(sl) if callable(u) else u[sl]
        i0 = np.floor(us).astype(np.int64)
        b = np.rint((us - i0) * nbins).astype(np.int64)
        acc = np.zeros(i0.shape, S.dtype)
        for j, t in enumerate(range(-h + 1, h + 1)):
            i = i0 + t
            ok = (i >= 0) & (i < K)
            if first or total != K:                 # a window of the row: its own samples, the row's bounds
                ok = (i >= 0) & (i < total) & (i >= first) & (i < first + K)
                i = i - first
            acc += np.where(ok, W[b, j] * np.take_along_axis(S[sl], np.clip(i, 0, K - 1), axis=1), 0)
        out[sl] = acc
    return out


def troposphere_delay(tx, rcv, srp):
    """Two-way troposphere delay (s) [P] at the scene reference point from a standard atmosphere, for the transmitter
    and receiver positions tx, rcv [P, 3] and the point srp [P, 3] (ECF, m): the Saastamoinen hydrostatic zenith
    delay at the point's latitude and height (about 2.3 m at sea level, from the 1976 standard atmosphere's pressure),
    mapped by the cosecant of the elevation of each antenna above the point's horizon. The wet delay (0.05 to 0.3 m
    at the zenith, from the water vapor of the day) is not modeled. For a file whose TDTropoSRP is zero
    (ICEYE's), read_cphd(troposphere='model') removes this delay."""
    return _troposphere_delay(*(np.asarray(a, np.float64) for a in (tx, rcv, srp)))


def _troposphere_delay(tx, rcv, srp, xp=np):
    """troposphere_delay on float64 arrays of the array module xp (NumPy, or CuPy for the GPU's own copy)."""
    lat, lon, h = _ecf_to_geodetic(srp, xp)
    lat, lon = xp.radians(lat), xp.radians(lon)
    up = xp.stack([xp.cos(lat) * xp.cos(lon), xp.cos(lat) * xp.sin(lon), xp.sin(lat)], -1)
    hpa = 1013.25 * xp.maximum(1.0 - 2.25577e-5 * h, 0.0) ** 5.25588
    zenith = 0.0022768 * hpa / (1.0 - 0.00266 * xp.cos(2.0 * lat) - 0.00028 * h / 1e3)      # m, one way
    out = xp.zeros(len(srp))
    for pos in (tx, rcv):
        d = pos - srp
        sin_el = xp.clip((d * up).sum(1) / xp.linalg.norm(d, axis=1), float(np.sin(np.radians(5.0))), 1.0)
        out += zenith / sin_el
    return out / C


_MODES = ('SPOTLIGHT', 'STRIPMAP', 'DYNAMIC STRIPMAP')


def _open_cphd(path):
    """The reader of a CPHD file (fastsar._cphdxml.Reader): the one place the readers open a CPHD by path."""
    from ._cphdxml import open_cphd
    return open_cphd(path)


def _mode_type(r, m, notes):
    """CollectionID/RadarMode/ModeType as the XML gives it, with a note when the value is outside the CPHD enumeration
    (ICEYE's CPHD 1.1.0 files write EXPERIMENTAL). A reader that reports None for such a value has it taken from the
    XML's own text."""
    coll = getattr(m, 'CollectionID', None) or getattr(m, 'CollectionInfo', None)       # 1.x, 0.3
    mode = getattr(getattr(coll, 'RadarMode', None), 'ModeType', None)
    if mode is not None and str(mode) in _MODES:
        return mode
    if mode is None:
        try:
            import xml.etree.ElementTree as ET
            root = ET.fromstring(r.cphd_details.get_cphd_bytes())
            for e in root.iter():
                if e.tag.split('}')[-1] == 'ModeType' and e.text and e.text.strip():
                    mode = e.text.strip()
                    break
        except Exception:
            pass
    if mode is not None:
        notes.append(f'radar mode {mode!r} is outside the CPHD enumeration (SPOTLIGHT, STRIPMAP, DYNAMIC STRIPMAP); '
                     'taken from the XML')
    return mode


def _cphd1_samples(r, m, channel, pv=None):
    """The signal array of one channel of a CPHD 1.x file as it lies in the file: (a read-only memory map [P, K, 2]
    of the real and imaginary parts in the file's big-endian sample type, AmpSF per vector as float32 or None), or
    None where the reader gives no such map (a compressed signal block, whose read then raises; a stand-in reader)
    and read_chip is used. Reading through the map on all cores is some ten times faster than a conversion on
    one. pv: the per-vector parameters of a selection of pulses (AmpSF is then theirs)."""
    try:
        if not hasattr(r, 'signal_map') or getattr(r, 'compression', None) is not None:
            return None
        sig = r.signal_map(channel)
        amp = r.read_pvp_variable('AmpSF', channel) if pv is None else pv('AmpSF')
    except (KeyError, AttributeError, TypeError, ValueError, OSError):
        return None
    if amp is not None:
        amp = np.asarray(amp, np.float64)
        amp = None if np.all(amp == 1.0) else amp.astype(np.float32)
    return sig, amp


def _cphd03_channel(r, m, arrays, channel, pulses=None, samples=None):
    """CPHD 0.3 per-vector parameters and samples of one channel, read at the offsets the 0.3 layout gives:
    channel c's vector block starts NumBytesVBP times the vectors of the channels before it into the vector-based
    block, and its samples after those channels' samples (fastsar._cphdxml).
    -> (pv(name) -> float64 array or None, read_rows(p0, p1) -> complex64 [rows, K]). pulses, samples: (first,
    last + 1) of the vectors and of the samples of each that pv and read_rows count in (default all)."""
    K = int(arrays[channel].NumSamples)
    pa = 0 if pulses is None else int(pulses[0])
    ka, kb = (0, K) if samples is None else (int(samples[0]), int(samples[1]))
    vb = r.read_pvp_array(channel) if pulses is None else r.read_pvp_rows(channel, pa, int(pulses[1]))
    names = vb.dtype.names
    K = kb - ka
    sig = r.signal_map(channel)
    amp = np.asarray(vb['AmpSF'], np.float64) if 'AmpSF' in names else None

    def pv(name):
        return np.array(vb[name], np.float64) if name in names else None

    def read_rows(p0, p1):
        b = sig[pa + p0:pa + p1] if samples is None else sig[pa + p0:pa + p1, ka:kb]
        out = np.empty((p1 - p0, K), np.complex64)
        out.real, out.imag = b[..., 0], b[..., 1]
        if amp is not None:
            out *= amp[p0:p1, None].astype(np.float32)
        return out
    return pv, read_rows


_LIB = []


def _lib():
    """The C++ row passes (io_cpu.cpp), compiled on first use as the other CPU kernels; None where there is no compiler
    or FASTSAR_IO_KERNEL=0, and the NumPy passes then run."""
    if not _LIB:
        import ctypes
        import os
        L = None
        if os.environ.get('FASTSAR_IO_KERNEL', '1') != '0':
            try:
                from ._build import shared_object, default_flags
                with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'io_cpu.cpp')) as fh:
                    src = fh.read()
                L = ctypes.CDLL(shared_object('io_cpu', src, default_flags() + ['-std=c++17', '-fopenmp-simd']))
                n, i, p = ctypes.c_long, ctypes.c_int, ctypes.c_void_p
                L.phase_ramp.argtypes = [p, n, n, p, p]
                L.cphd_load.argtypes = [p, i, n, n, p, i, p, p, p, p]
                L.phase_ramp.restype = L.cphd_load.restype = None
                L.phase_ramp_from.argtypes = [p, n, n, p, p, n, n]
                L.phase_ramp_from.restype = None
                L.cphd_read.argtypes = [i, ctypes.c_longlong, i, n, n, n, n, n, p, i, p, p]
                L.cphd_read.restype = ctypes.c_longlong
                L.cphd_raw.argtypes = [i, ctypes.c_longlong, i, n, n, n, n, n, p, p, p]
                L.cphd_raw.restype = ctypes.c_longlong
            except (RuntimeError, OSError, AttributeError):
                L = None
        _LIB.append(L)
    return _LIB[0]


class RawSignal:
    """The signal array of a CPHD channel left in the file, for a device that converts it (the CUDA quick look):
    what _read_cphd(device=True) returns as S in place of the complex64 array. The reader's passes over the samples
    are recorded here instead of made: the per-vector scale, the conjugation, the rows it zeroes and its phase
    ramps (the troposphere delay, the re-reference to one scene reference point), which are all linear in the
    sample number and add up to one ramp per pulse. The device then takes the file's own integers or floats (half
    the bytes of complex64 for 16-bit samples, a quarter for 8-bit ones), read in blocks into page-locked memory
    while the block before goes up, and applies everything in one pass.

    shape (pulses, samples) and dtype (complex64) are those of the array it stands for; S[rows] and S[rows, cols]
    (slices) give a part; kind is the bytes of a sample's part in the file (1 or 2: big-endian integers; 4:
    big-endian floats); scale() -> float32 [pulses] or None, conj, and phase() -> (ph0, ph1) [pulses] in cycles
    (sample k of pulse p is to be multiplied by exp(2 pi j (ph0[p] + k ph1[p])), after the scale and the conjugation)
    say what the conversion is; read(first, n, address) copies n pulses of the part as the file holds them to a
    buffer and notes the rows that hold nothing in empty; load() -> the complex64 array as the host converts it,
    by the host's own passes in their order (a fallback, and the reference of the tests).

    A time-of-arrival file (toa: dict(N, first)). The array it stands for is the frequency samples the reader makes
    of the vectors (fastsar.toa), and its shape, its parts and its phase ramps count in those; the file holds each
    vector as N delay samples, so read() copies whole vectors (stored = N samples a pulse, whatever columns the
    part is) and the device does the transform as well: the scale times 1 / N and the conjugation on the delay
    samples, the forward transform of each vector, and of its bins, counted from the zero bin, the columns
    bins()[0] .. bins()[1] - 1 as the part's samples, which then take the phase ramps."""

    dtype = np.dtype(np.complex64)

    def __init__(self, path, offset, kind, Kfile, p0, P, k0, K, amp, toa=None):
        self.path, self.offset, self.kind, self.Kfile = path, int(offset), int(kind), int(Kfile)
        self.toa = None if toa is None else dict(N=int(toa['N']), first=int(toa['first']))
        self.window = (int(p0), int(P), int(k0), int(K))      # the file's rows and samples the host would read
        self.rows, self.cols = (0, int(P)), (0, int(K))       # the part of them this object is
        self.amp = None if amp is None else np.ascontiguousarray(amp, np.float32)
        self.keep = None                                      # False for the rows zeroed
        self.conj = False
        self.ramps = []                                       # _phase_rows' arguments, in the order they came
        self.ph0, self.ph1 = np.zeros(int(P)), np.zeros(int(P))          # cycles, by sample of the window
        self.empty = np.zeros(int(P), np.uint8)
        self._fd = None

    @property
    def shape(self):
        return self.rows[1] - self.rows[0], self.cols[1] - self.cols[0]

    @property
    def itemsize(self):
        return 2 * self.kind

    @property
    def stored(self):
        """Samples of a pulse as read() copies them: the part's own, or a time-of-arrival file's whole vector."""
        return self.shape[1] if self.toa is None else self.toa['N']

    @property
    def nbytes(self):
        return self.shape[0] * self.stored * self.itemsize

    def bins(self):
        """Of a time-of-arrival file: the transform bins (first, last + 1) that are this part's samples, counted
        from the zero bin (negative ones lie at the transform's end)."""
        m0 = self.toa['first'] + self.cols[0] - self.toa['N'] // 2
        return m0, m0 + self.shape[1]

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key, slice(None))
        if len(key) != 2 or not all(isinstance(k, slice) and k.step in (None, 1) for k in key):
            raise IndexError('a RawSignal takes S[rows] or S[rows, cols] with plain slices; load() gives the array')
        out = RawSignal.__new__(RawSignal)
        out.__dict__.update(self.__dict__)
        (ra, rb, _), (ca, cb, _) = key[0].indices(self.shape[0]), key[1].indices(self.shape[1])
        out.rows = (self.rows[0] + ra, self.rows[0] + max(ra, rb))
        out.cols = (self.cols[0] + ca, self.cols[0] + max(ca, cb))
        return out

    def _whole(self):
        if (self.rows, self.cols) != ((0, self.window[1]), (0, self.window[3])):
            raise ValueError('the reader\'s passes apply to the whole of a RawSignal, before a part is taken')

    def conjugate(self):
        self._whole()
        self.conj = not self.conj

    def zero(self, rows):
        """Zero the rows of a boolean mask (the pulses a reader drops)."""
        self._whole()
        self.keep = ~np.asarray(rows, bool) if self.keep is None else self.keep & ~np.asarray(rows, bool)

    def ramp(self, coef, sign, linear, first, total):
        """_phase_rows(S, ., coef, sign, linear=linear, first=first, total=total), recorded."""
        self._whole()
        P = self.window[1]
        c = sign * np.asarray(coef, np.float64)
        l0, l1 = (np.broadcast_to(np.asarray(v, np.float64), (P,)) for v in linear)
        self.ph0 = self.ph0 + c * l0 + first * (c * l1)
        self.ph1 = self.ph1 + c * l1
        self.ramps.append((np.array(coef, np.float64), sign, (np.array(l0), np.array(l1)), int(first), total))

    def scale(self):
        """The factor of each pulse of this part (the file's AmpSF, 0 for a row zeroed), float32, or None for 1."""
        if self.amp is None and self.keep is None:
            return None
        g = np.ones(self.window[1], np.float32) if self.amp is None else self.amp.copy()
        if self.keep is not None:
            g[~self.keep] = 0
        return g[self.rows[0]:self.rows[1]]

    def phase(self):
        """(ph0, ph1) [pulses] of this part, in cycles: sample k of pulse p times exp(2 pi j (ph0[p] + k ph1[p]))."""
        r = slice(*self.rows)
        a = self.ph0[r] + self.cols[0] * self.ph1[r]
        return a - np.floor(a), self.ph1[r].copy()

    def open(self):
        import os
        if self._fd is None:
            self._fd = os.open(self.path, os.O_RDONLY)
            if self.window[3] < self.Kfile and hasattr(os, 'posix_fadvise'):    # rows apart in the file
                os.posix_fadvise(self._fd, 0, 0, os.POSIX_FADV_RANDOM)
        return self

    def close(self):
        import os
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def read(self, first, n, address):
        """The pulses first .. first + n - 1 of this part as the file holds them, to the buffer at `address`
        (n times the samples times itemsize bytes); the rows that convert to zeros are noted in empty. With the
        file open (open(); else it is opened for this call)."""
        import os
        mine = self._fd is None
        self.open()
        try:
            p0, _, k0, _ = self.window
            r, K = self.rows[0] + first, self.stored
            got = _lib().cphd_raw(self._fd, self.offset, self.kind, self.Kfile, p0 + r, n,
                                  0 if self.toa is not None else k0 + self.cols[0], K,
                                  None if self.amp is None else self.amp.ctypes.data + 4 * r, address,
                                  self.empty.ctypes.data + r)
        finally:
            if mine:
                self.close()
        if got != n * K * self.itemsize:
            raise ValueError(f'{self.path}: reading pulses {p0 + r} to {p0 + r + n - 1} of the signal array failed: '
                             + (os.strerror(int(-got)) if got < 0 else f'{got} of {n * K * self.itemsize} bytes read'))

    def load(self):
        """The complex64 array this stands for, converted on the host by the reader's own passes."""
        import os
        from .patches import _rows
        p0, P, k0, K = self.window
        S, flags = np.empty((P, K), np.complex64), np.zeros(P, np.uint8)
        if self.toa is not None:                    # the reader's own transform (conjugated before it)
            sig = np.memmap(self.path, dtype=f'>{"f" if self.kind == 4 else "i"}{self.kind}', mode='r', offset=self.offset,
                            shape=(p0 + P, self.toa['N'], 2))
            flags = _toa_read(None, None, (sig, self.amp), dict(N=self.toa['N'], first=self.toa['first']), p0, P, 0, K,
                              self.conj, S)[0]
            del sig
        else:
            fd = os.open(self.path, os.O_RDONLY)
            try:
                got = _lib().cphd_read(fd, self.offset, self.kind, self.Kfile, p0, P, k0, K,
                                       None if self.amp is None else self.amp.ctypes.data, 0, S.ctypes.data, flags.ctypes.data)
            finally:
                os.close(fd)
            if got != P * K * self.itemsize:
                raise ValueError(f'{self.path}: reading the signal array failed: '
                                 + (os.strerror(int(-got)) if got < 0 else f'{got} of {P * K * self.itemsize} bytes read'))
        self.empty[:] = flags
        if self.conj and self.toa is None:
            def conj(sl):
                np.conjugate(S[sl], out=S[sl])
            _rows(conj, P, int(max(1, min(256, (1 << 21) // max(K, 1)))))
        if self.keep is not None:
            S[~self.keep] = 0
        for coef, sign, linear, first, total in self.ramps:
            _phase_rows(S, None, coef, sign, linear=linear, first=first, total=total)
        if (self.rows, self.cols) != ((0, P), (0, K)):
            S = np.ascontiguousarray(S[self.rows[0]:self.rows[1], self.cols[0]:self.cols[1]])
        return S


def _raw_signal(direct, sel, v03, sicd, Kfile, pa, P, ka, K, posbad, tg=None):
    """The signal array left in the file for a device (RawSignal), or the reason the host converts it: (raw, None)
    or (None, why). tg: the grid of a time-of-arrival channel (_toa_grid), whose vectors the device then
    transforms as well."""
    if v03:
        return None, 'a CPHD 0.3 file'
    if sicd is not None or not sel:
        return None, 'the whole array is read, or it is moved onto a SICD grid'
    lib = _lib()
    if direct is None or lib is None or not hasattr(lib, 'cphd_raw'):
        return None, 'the signal array cannot be read in place (it is compressed, or the compiled reader is missing)'
    sig, amp = direct
    if sig.dtype.itemsize not in (1, 2, 4):
        return None, f'samples of {2 * sig.dtype.itemsize} bytes'
    if tg is not None and not (tg['valid'][pa:pa + P].all() and np.all(tg['lo'][pa:pa + P] <= ka)
                               and np.all(tg['hi'][pa:pa + P] >= ka + K)):
        return None, 'the vectors of the time-of-arrival file have bands of their own, which are cut on the host'
    raw = RawSignal(sig.filename, sig.offset, sig.dtype.itemsize, sig.shape[1], pa, P, ka, K, amp,
                    None if tg is None else dict(N=tg['N'], first=tg['first'] + ka))
    ends = np.empty((2, raw.stored * raw.itemsize), np.uint8)
    for i, p in enumerate((0, P - 1)):                        # the two pulses that decide what is trimmed
        raw.read(p, 1, ends[i].ctypes.data)
    if posbad[0] or posbad[-1] or raw.empty[0] or raw.empty[P - 1]:
        return None, 'the first or the last pulse read holds no samples or no valid position, and the ends are trimmed'
    return raw, None


def _toa_grid(r, channel, N):
    """The frequency grid of a channel of a time-of-arrival CPHD 1.x file (toa.grid, with sc0: the delay of each
    vector's sample 0): the samples io.read_cphd returns for it, K of each vector's N. From SC0, SCSS, FX1 and FX2
    of every vector of the channel, whatever pulses are read afterwards, so that the frequency samples have one
    numbering for the quick look's plan, a part of the pulses and the whole file. Kept on the reader."""
    from . import toa
    cache = getattr(r, '_toa_grids', None)
    if cache is not None and channel in cache:
        return cache[channel]
    if hasattr(r, 'read_pvp_variable'):
        v = {n: r.read_pvp_variable(n, channel) for n in ('SC0', 'SCSS', 'FX1', 'FX2')}
    else:                                           # a reader with the whole block alone
        vb = r.read_pvp_array(channel)
        v = {n: np.array(vb[n]) if n in vb.dtype.names else None for n in ('SC0', 'SCSS', 'FX1', 'FX2')}
    lacking = [n for n, a in v.items() if a is None]
    if lacking:
        raise ValueError(f'time-of-arrival CPHD without the per-vector parameter{"s" if len(lacking) > 1 else ""} '
                         f'{", ".join(lacking)}: SC0 and SCSS place its samples in delay, FX1 and FX2 its band in '
                         'frequency')
    g = toa.grid(v['SC0'], v['SCSS'], v['FX1'], v['FX2'], N)
    g['sc0'] = np.where(g['valid'], np.asarray(v['SC0'], np.float64), 0.0)
    try:
        if cache is None:
            r._toa_grids = cache = {}
        cache[channel] = g
    except AttributeError:                          # a reader that takes no attributes
        pass
    return g


_TOA_BLOCK = 8            # megabytes of delay samples (complex64) a worker of _toa_read holds at a time


def _toa_read(r, channel, direct, tg, pa, P, ka, K, conj, S):
    """The vectors pa .. pa + P - 1 of a time-of-arrival channel into S [P, K] complex64 as the frequency samples
    ka .. ka + K - 1 of the grid tg (_toa_grid), less the phase of the delay of sample 0, which is the caller's
    ramp (fastsar.toa has the transform and its source in the standard). In blocks of pulses on the host's threads
    (quick._workers: the CPUs the process may use, OMP_NUM_THREADS, a control group's quota), each worker with its
    own few megabytes: the file's samples through the memory map to complex64 (byte order, AmpSF
    with the transform's 1 / N, the conjugation of a file with SGN = +1, zeros for samples that are not finite),
    one transform per vector, and the band's bins into S; a block stays in a core's cache from the file to S, and
    the whole vectors are never held. (Blocks of 256 MB with each of the three passes on all cores in turn took
    twice as long on a 2.9 GB file.) direct: _cphd1_samples' map and scales, or None (a reader without a map: its
    read_chip). -> (empty [P] uint8, 1 for a vector that holds nothing; the bytes read from the file)."""
    import queue
    import scipy.fft as sf
    from .quick import _blocks, _workers
    N = int(tg['N'])
    m0 = tg['first'] + ka - N // 2                  # the first transform bin kept, the zero bin (fx_C) at 0
    nneg = int(min(max(-m0, 0), K))                 # the kept bins below the zero bin lie at the transform's end
    empty = np.zeros(P, np.uint8)
    isz, isfloat = 4, True
    if direct is not None:
        sig, amp = direct
        isz, isfloat = sig.dtype.itemsize, sig.dtype.kind == 'f'
        scale = np.full(P, 1.0 / N, np.float32) if amp is None else (np.asarray(amp, np.float64) / N).astype(np.float32)
    workers = _workers()
    rows = int(max(1, min((_TOA_BLOCK << 20) // (8 * N), -(-P // (2 * workers)))))

    def blk(sl, b):
        n = sl.stop - sl.start
        b = b[:n]
        v = b.view(np.float32).reshape(n, N, 2)
        if direct is not None:
            v[...] = sig[pa + sl.start:pa + sl.stop]
            v *= scale[sl, None, None]
        else:
            b[...] = r.read_chip((pa + sl.start, pa + sl.stop), (0, N), index=channel)
            b *= np.float32(1.0 / N)
        if isfloat and not np.isfinite(v.sum(dtype=np.float64)):
            v[~np.isfinite(v)] = 0
        if conj:
            np.negative(v[..., 1], out=v[..., 1])
        empty[sl] = ~v.reshape(n, -1).any(axis=1)
        F = sf.fft(b, axis=1, overwrite_x=True, workers=1)
        out = S[sl]
        if nneg:
            out[:, :nneg] = F[:, N + m0:N + m0 + nneg]
        if nneg < K:
            out[:, nneg:] = F[:, max(m0, 0):m0 + K]
    scratch = queue.SimpleQueue()                   # made here: what a worker thread allocates stays in its arena
    for _ in range(min(workers, -(-P // rows))):
        scratch.put(np.empty((rows, N), np.complex64))

    def run(sl):
        b = scratch.get()
        try:
            blk(sl, b)
        finally:
            scratch.put(b)
    _blocks(run, P, rows)
    return empty, int(P) * N * 2 * isz


def _phase_rows(S, f, coef, sign, linear=None, first=0, total=None):
    """In place, in row blocks on all cores: S[p, k] *= exp(sign 2j pi f[p, k] coef[p]) with f(slice, out) writing the
    frequencies (Hz) of a row slice into out [rows, K] (no full-size temporary). The phase is formed in float64 and its
    cosine and sine taken straight into complex64 (on one core a 17 GB history took 100 s, the most of a read).
    linear: (f0, df), numbers or arrays [P], when the frequencies are f0[p] + k df[p]: the compiled pass then steps
    the phasor along each row instead of taking a cosine and a sine per sample, in a fifth of the time. first: a
    multiple of 16, when S holds the samples from `first` on of longer rows (a reader's sample selection) and the
    frequencies are f0[p] + (first + k) df[p]; f writes those. total: the samples of those longer rows; the compiled
    pass then gives each sample the value it has in the pass over the whole row, also in the last block of 16 when
    the selection ends inside it."""
    from .patches import _rows_with
    if isinstance(S, RawSignal):                   # left in the file: the ramp is the device's
        S.ramp(coef, sign, linear, first, total)
        return S
    c = sign * 2 * np.pi * np.asarray(coef, np.float64)
    P, K = S.shape
    lib = _lib() if linear is not None and S.dtype == np.complex64 and S.flags.c_contiguous else None
    if lib is not None and (not first or (first % 16 == 0 and hasattr(lib, 'phase_ramp_from'))):
        a = np.ascontiguousarray(np.broadcast_to(np.asarray(linear[0], np.float64) * c, (P,)))
        b = np.ascontiguousarray(np.broadcast_to(np.asarray(linear[1], np.float64) * c, (P,)))
        if first or (total is not None and total > K):
            lib.phase_ramp_from(S.ctypes.data, P, K, a.ctypes.data, b.ctypes.data, first, int(total or first + K))
        else:
            lib.phase_ramp(S.ctypes.data, P, K, a.ctypes.data, b.ctypes.data)
        return S
    rows = 128

    def blk(sl, scratch):
        ph, e = scratch[0][:sl.stop - sl.start], scratch[1][:sl.stop - sl.start]
        f(sl, ph)
        ph *= c[sl, None]
        np.cos(ph, out=e.real, casting='same_kind')
        np.sin(ph, out=e.imag, casting='same_kind')
        S[sl] *= e
    _rows_with(blk, P, lambda: (np.empty((min(rows, P), K)), np.empty((min(rows, P), K), np.complex64)), chunk=rows)
    return S


def rereference(S, fmin, df, dref, first=0):
    """Move the motion-compensation point of each pulse: S [P, K] compensated to ranges ref_old becomes compensated
    to ref_new, given dref = ref_old - ref_new [P] (one way, or the mean of the two legs). Returns a new complex64
    array (S is not modified), built in row blocks without a full-size temporary. first: S holds the samples from
    `first` on of rows whose sample 0 lies at fmin."""
    S = np.asarray(S)
    P, K = S.shape
    f = fmin + df * np.arange(first, first + K)
    dref = np.asarray(dref, np.float64)
    out = np.empty((P, K), np.complex64)
    for p0 in range(0, P, 1024):
        sl = slice(p0, min(P, p0 + 1024))
        np.multiply(S[sl], np.exp(-4j * np.pi * f[None, :] / C * dref[sl, None]).astype(np.complex64), out=out[sl])
    return out


def _opt(m, path, conv=None):
    """An optional metadata field by dotted path, or None when any part is missing."""
    for k in path.split('.'):
        m = getattr(m, k, None)
        if m is None:
            return None
    return conv(m) if conv else m


def _start(v):
    """The collection start as 'YYYY-MM-DDThh:mm:ss.ffffff' (UTC) from the XML's text; other values as str()."""
    if isinstance(v, str):
        from ._cphdxml import start_time
        return start_time(v)
    return str(v)


def _leap_seconds(gps):
    """GPS less UTC (s) at a GPS time of the Sentinel-1 years: 16 to mid 2015, 17 to 2017, 18 since."""
    return 16.0 if gps < 1119744016 else 17.0 if gps < 1167264017 else 18.0


def _first_pulse(epoch, t0):
    """A raw reader's meta['start'], the UTC of its first pulse as 'YYYY-MM-DDThh:mm:ss.ffffff', and
    meta['start_tx_time'], the value of tx_time there. t0 (s) counts from epoch (a date or date-time, UTC), or as GPS
    seconds for 'GPS'."""
    if epoch == 'GPS':
        t0 = float(f'{float(t0):.6f}')
        epoch, off = '1980-01-06', t0 - _leap_seconds(t0)
    else:                                        # the microsecond it falls in, so that no pulse precedes the start
        off = t0 = float(np.floor(float(t0) * 1e6 + 1e-3) / 1e6)
    utc = np.datetime64(str(epoch).strip().rstrip('Z'), 'ns') + np.timedelta64(int(round(off * 1e9)), 'ns')
    return dict(start=str(np.datetime64(utc, 'us')), start_tx_time=t0)


def _assemble(S, tx, rcv, srp, f0, df, notes, sicd, meta, info, first=0, keep=None, total=None, receive=None,
              troposphere=None):
    """The tail shared by the readers: the local frame at the mid-aperture scene reference point, the reference
    range of each pulse (re-referenced to one point when the scene reference point barely moves), the SICD grid
    when one is given, and the (col, meta) outputs. S [P, K] is the frequency-domain phase history on the grid
    f0 + k df compensated to each pulse's srp [P, 3] (ECF), tx and rcv [P, 3] the antenna positions (ECF), info
    the source-specific metadata fields. first, keep: a reader's sample selection, S holding the samples from
    `first` on of the grid (a multiple of 16) and the columns keep = (first, last + 1) of S the ones returned;
    total: the samples of the whole grid. receive: (velocity [P, 3] ECF, delay [P] s) of a raw reader's receiver,
    whose positions rcv were taken `delay` after each pulse's transmit time (the echo time of its reference point):
    meta['receive'] in the local frame, for fastsar.backproject(receive=), which moves each pixel's receiver to the
    time its own echo arrives. troposphere: the two-way delay [P] (s) a raw reader removed from each pulse (the
    standard atmosphere's at its reference point, _tropo): meta['troposphere'] = dict(delay, origin, R) (the frame
    in which the positions are given), from which the formers remove each pixel's own delay (_troposphere_offset)."""
    P, K = S.shape
    # local frame at the mid-aperture scene reference point, z along the ellipsoid normal (not the geocentric radial,
    # which leans up to 0.19 degrees from it: 3 m of height across 1 km)
    s0 = srp[P // 2]
    phi, lam, _ = (np.radians(float(v)) for v in ecf_to_geodetic(s0))
    up = np.array([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)])
    apc = 0.5 * (tx + rcv)
    mid = apc[P // 2] - s0
    los_h = mid - (mid @ up) * up
    yhat = -los_h / np.linalg.norm(los_h)
    xhat = np.cross(yhat, up)
    R = np.stack([xhat, yhat, up])
    ref = 0.5 * (np.linalg.norm(tx - srp, axis=1) + np.linalg.norm(rcv - srp, axis=1))
    ref0 = 0.5 * (np.linalg.norm(tx - s0, axis=1) + np.linalg.norm(rcv - s0, axis=1))
    moved = float(np.abs(ref - ref0).max())
    fixed_ref = True
    if moved > 1e-6:
        if moved < 0.25 * C / (2 * df):
            # exp(-j 4 pi f (|x - a| - ref)) -> exp(-j 4 pi f (|x - a| - ref0))
            fk = f0 + df * np.arange(first, first + K)

            def freq(sl, out):
                out[:] = fk
            _phase_rows(S, freq, 2 * (ref - ref0) / C, -1, linear=(f0, df), first=first, total=total)
            notes.append(f're-referenced to the mid-aperture scene reference point (range change up to {moved:.1f} m)')
        else:
            fixed_ref = False
            notes.append(f'scene reference point moves (range change up to {moved:.0f} m): image with backproject and ref')
    moving_note = notes[-1] if not fixed_ref else None
    cur_ref = ref if not fixed_ref else ref0           # the range each pulse is compensated to from here on
    origin = s0
    if sicd is not None:
        from . import _sicdxml
        sm = _sicdxml.read(sicd, core=True)
        if sm.Grid.Type not in ('RGAZIM', 'PLANE', 'XRGYCR', 'XCTYAT'):
            raise ValueError((f'{sm.source}: ' if sm.source else '') + f'the SICD grid is {sm.Grid.Type}, not a plane: '
                             'read without sicd and form its pixels with '
                             'fastsar.backproject(S, ..., io.sicd_points(sicd, rows, cols, meta))')
        rows, cols = int(sm.ImageData.NumRows), int(sm.ImageData.NumCols)
        row_ss, col_ss = float(sm.Grid.Row.SS), float(sm.Grid.Col.SS)
        row_u = np.array(sm.Grid.Row.UVectECF.get_array()) @ R.T
        col_u = np.array(sm.Grid.Col.UVectECF.get_array()) @ R.T
        range_is_row = abs(row_u[1]) > abs(row_u[0])
        e2, e1 = (row_u, col_u) if range_is_row else (col_u, row_u)
        grid = dict(nx=cols if range_is_row else rows, ny=rows if range_is_row else cols,
                    spx=col_ss if range_is_row else row_ss, spy=row_ss if range_is_row else col_ss,
                    e1=e1 / np.linalg.norm(e1), e2=e2 / np.linalg.norm(e2))
        # the grid's center pixel (nx / 2, ny / 2) on the SICD's pixel grid: SICD pixel (r, c) lies at
        # SCP + (r - SCPRow) row_ss row_u + (c - SCPCol) col_ss col_u (first row and column of the full image)
        scp = np.array(sm.GeoData.SCP.ECF.get_array())
        r0 = float(sm.ImageData.SCPPixel.Row - sm.ImageData.FirstRow)
        c0 = float(sm.ImageData.SCPPixel.Col - sm.ImageData.FirstCol)
        origin = (scp + (rows / 2.0 - r0) * row_ss * np.array(sm.Grid.Row.UVectECF.get_array())
                  + (cols / 2.0 - c0) * col_ss * np.array(sm.Grid.Col.UVectECF.get_array()))
        grid['transpose'] = range_is_row
    shift = (origin - s0) @ R.T
    if np.abs(shift).max() > 0:
        ref1 = 0.5 * (np.linalg.norm(tx - origin, axis=1) + np.linalg.norm(rcv - origin, axis=1))
        S = rereference(S.load() if isinstance(S, RawSignal) else S, f0, df, cur_ref - ref1, first)
        cur_ref = ref1
        notes.append(f'grid origin moved {np.linalg.norm(shift):.2f} m from the scene reference point onto the SICD pixel grid')
    if keep is not None and tuple(keep) != (0, K):                 # the samples asked for, of those read
        S = S[:, keep[0]:keep[1]] if isinstance(S, RawSignal) else np.ascontiguousarray(S[:, keep[0]:keep[1]])
    k0 = first + (0 if keep is None else keep[0])
    out = dict(S=S, ant=(apc - origin) @ R.T, fmin=f0 + k0 * df if k0 else f0, df=df)
    if sicd is not None:
        out.update({k: v for k, v in grid.items() if k != 'transpose'})
    if not meta:
        if not fixed_ref:
            raise ValueError(moving_note + '; call read_cphd(..., meta=True)')
        return out
    info = dict(info, tx=(tx - origin) @ R.T, rcv=(rcv - origin) @ R.T, ref=cur_ref, fixed_ref=fixed_ref,
                R=R, origin=origin, srp=s0, srp_pulses=(srp - origin) @ R.T,
                sicd_transpose=None if sicd is None else grid['transpose'], notes=notes)
    if info.get('range_window') is not None:    # a reader's offsets from the range of each pulse's own reference point
        info['range_window'] = ref + np.asarray(info['range_window'], np.float64)
    if receive is not None:
        info['receive'] = dict(vel=np.asarray(receive[0], np.float64) @ R.T, delay=np.asarray(receive[1], np.float64))
    if troposphere is not None and np.ndim(troposphere) == 1:
        info['troposphere'] = dict(delay=np.asarray(troposphere, np.float64), origin=np.asarray(origin, np.float64),
                                   R=np.asarray(R, np.float64))
    return out, info


def band_on_grid(sc0, scss, fx1, fx2, K, S=None):
    """The frequency of each pulse's first sample, where the file's own does not hold its band. A CPHD file gives
    each pulse a sample grid (SC0 + k SCSS for k = 0 .. K - 1) and the band of the transmitted waveform kept on it
    (FX1 to FX2), which by the standard lies on the grid. ICEYE's files (dwell collections of 2026) state an SC0
    with which it does not: FX1 falls 4,400 samples before the first one, and the samples hold a band of the stated
    width in the middle of the array, 572 MHz below where SC0 puts it. Formed with SC0 as stated, an image is in
    focus at the scene reference point alone: the range of a scatterer comes from the phase's slope over the
    samples, which SC0 does not enter, and its cross-range from the phase itself, in proportion to the frequency,
    so a scatterer off the reference point is sought 6% from where its range walk is.
    Where a pulse's stated band leaves its grid by more than a sample and a thousandth of the samples, the grid is
    taken with the band's middle, (FX1 + FX2) / 2, on the middle sample K // 2. S [P, K] (the samples, when the
    whole grid was read): the band they hold is measured (the half-power edges of the mean spectrum of up to 64
    pulses), and where its middle is more than 1% of K from the middle sample, the grid is taken with the stated
    band's middle on the measured one instead; samples whose band is not of the stated width (within a tenth)
    leave SC0 as the file has it, with a warning that says so.
    -> (SC0 [P], a note or None)."""
    sc0, scss, fx1, fx2 = (np.asarray(v, np.float64) for v in (sc0, scss, fx1, fx2))
    lo, hi = (fx1 - sc0) / scss, (fx2 - sc0) / scss
    fin = np.isfinite(lo) & np.isfinite(hi)
    tol = 1.0 + 1e-3 * K
    if not fin.any() or not np.any((lo[fin] < -tol) | (hi[fin] > K - 1 + tol)):
        return sc0, None
    k = int(np.flatnonzero(fin)[0])
    stated = (f'the band the file states (FX1 to FX2: {fx1[k] / 1e9:.5f} to {fx2[k] / 1e9:.5f} GHz) does not lie on its '
              f'sample grid as SC0 gives it ({sc0[k] / 1e9:.5f} GHz for the first of {K} samples {scss[k] / 1e3:.3f} kHz apart: '
              f'FX1 at sample {lo[k]:.0f}, FX2 at sample {hi[k]:.0f})')
    mid, where = float(K // 2), 'the middle sample'
    if S is not None and S.shape[1] == K:
        idx = np.unique(np.linspace(0, len(S) - 1, min(len(S), 64)).astype(np.int64))
        p = np.zeros(K)
        for i in idx:
            p += np.abs(S[i]).astype(np.float64) ** 2
        w = max(1, K // 512)
        p = np.convolve(p, np.ones(w) / w, 'same')
        if p.max() > 0:
            on = np.flatnonzero(p > 0.5 * np.median(p[p > 0.5 * p.max()]))
            held = (on[-1] - on[0]) * float(np.median(scss[fin]))
            want = float(np.median((fx2 - fx1)[fin]))
            if abs(held / want - 1) > 0.1:
                return sc0, (f'{stated}, and the samples hold a band {held / 1e6:.0f} MHz wide, not the {want / 1e6:.0f} MHz '
                             'stated: the grid is left as the file gives it, and an image formed on it is in focus at '
                             'the scene reference point alone if the band lies elsewhere')
            if abs(0.5 * (on[0] + on[-1]) - K // 2) > 0.01 * K:
                mid = 0.5 * (on[0] + on[-1])
                where = f'sample {mid:.0f}, the middle of the band the samples hold'
    new = np.where(fin, 0.5 * (fx1 + fx2) - mid * scss, sc0)
    return new, (f'{stated}: the samples hold a band of that width about {where}, and the grid is taken with the stated '
                 f"band's middle there (first sample {new[k] / 1e9:.5f} GHz)")


def band_over_samples(sc0, scss, fx1, fx2, K, collector=None, power=None):
    """The sample grid of each pulse, where the file states one wider than its band while the samples hold the band
    over all of them. Capella's older CPHD writer (280-byte per-vector records with FXN1 and FXN2, seen from
    processor 2.45 to 2.58, 2021 to 2024) states a grid as wide as the receiver's sample rate, (K - 1) SCSS = 240,
    360 or 600 MHz, with SC0 a tenth of the band below FX1, while its samples hold the band FX1 to FX2 spread over all K
    of them: their power runs on smoothly to both ends of the grid, with no edge where FX1 and FX2 fall. Read as
    stated, the frequencies are 6/5 of their true spacing, and an image is compressed by a sixth in range about the
    scene reference point (400 m at the edges of a 5 km stripmap of 2023, against the vendor's SICD); where that
    point moves in range (stripmap, sliding spotlight) every echo's envelope also walks against its range history
    while its phase follows it, and points spread into discs. Capella's later writer (264-byte records, processor
    2.59 on) states SC0 = FX1 and a grid as wide as the band.
    The rule: where the stated band lies on the grid, narrower than the grid by 5% or more (Umbra's grids are up to
    2% wider than their bands) and centered on it (within 1% of K), the power of the samples is measured: power [K]
    (the mean power of each sample over some pulses' whole rows), or a function returning it, called only then.
    Where the power changes by less than 3 dB across both stated band edges (3% of the samples on either side), the
    band fills the grid. For a Capella collection the grid is then taken as the band over all samples, SC0 = FX1 and
    SCSS = (FX2 - FX1) / (K - 1); also when the power cannot be measured (power None, or returning None), since
    Capella's only writer that states a grid wider than the band is this one. Samples whose power falls at the
    band's edges hold the band as stated, and the grid is left alone. Another producer's grid is left as the file
    states it, with a note that its samples look like Capella's.
    -> (SC0 [P], SCSS [P], a note or None)."""
    sc0, scss, fx1, fx2 = (np.asarray(v, np.float64) for v in (sc0, scss, fx1, fx2))
    with np.errstate(invalid='ignore', divide='ignore'):
        lo, hi = (fx1 - sc0) / scss, (fx2 - sc0) / scss
        span, band = (K - 1) * scss, fx2 - fx1
        fin = np.isfinite(lo) & np.isfinite(hi) & (scss > 0) & (band > 0)
        tol = 1.0 + 1e-3 * K
        wide = fin & (span >= 1.05 * band) & (lo >= -tol) & (hi <= K - 1 + tol) & \
            (np.abs(0.5 * (lo + hi) - 0.5 * (K - 1)) <= 0.01 * K)
    if K < 16 or not wide.any() or wide.sum() < 0.5 * fin.sum():
        return sc0, scss, None
    k = int(np.flatnonzero(wide)[0])
    stated = (f'the file states a sample grid {span[k] / 1e6:.1f} MHz wide ({K} samples {scss[k] / 1e3:.3f} kHz '
              f'apart from {sc0[k] / 1e9:.5f} GHz) about a band {band[k] / 1e6:.1f} MHz wide (FX1 to FX2: '
              f'{fx1[k] / 1e9:.5f} to {fx2[k] / 1e9:.5f} GHz, at samples {lo[k]:.0f} and {hi[k]:.0f})')
    p = power() if callable(power) else power
    steps = _edge_steps(p, int(np.ceil(np.median(lo[wide]))), int(np.floor(np.median(hi[wide]))), K)
    if steps is not None and min(steps) < -3.0:
        return sc0, scss, None                  # an edge where the band ends: the samples hold the band as stated
    capella = str(collector or '').lower().startswith('capella')
    measured = (f'the samples hold power over the whole grid, with no edge where FX1 and FX2 fall (the power changes '
                f'by {steps[0]:+.1f} and {steps[1]:+.1f} dB across them)') if steps is not None else None
    if not capella:
        if measured is None:
            return sc0, scss, None
        return sc0, scss, (f'{stated}, and {measured}, as Capella\'s files of its older writer do, whose band '
                           'fills the grid; the grid is left as the file states it (an image on it is compressed in '
                           f'range by {1 - band[k] / span[k]:.3f} about the scene reference point if the samples do '
                           'hold the band over all of them)')
    new_scss = np.where(wide, band / (K - 1), scss)
    new_sc0 = np.where(wide, fx1, sc0)
    how = measured or ("the samples were not measured, and Capella's older writer (processor 2.45 to 2.58) states its "
                       'grid this way while its samples hold the band over all of them')
    return new_sc0, new_scss, (f'{stated}: {how}. The band is taken over all samples (SC0 = FX1, SCSS = '
                               f'(FX2 - FX1) / (K - 1) = {new_scss[k] / 1e3:.3f} kHz); on the grid as stated the '
                               f'image would be compressed in range by {1 - band[k] / span[k]:.3f} about the scene '
                               'reference point, and blurred where that point moves in range')


def _edge_steps(p, a, b, K):
    """The change of the power p [K] across the edges a and b (samples) of a band, outward (dB, two numbers): the mean
    over 3% of the samples just outside an edge against that just inside it, a half percent kept clear of the edge (a
    receiver's roll-off of a few dB over the grid is no edge; a band held as stated falls by tens of dB beside it).
    None where p is None or there are no samples to compare."""
    if p is None or np.shape(p) != (K,):
        return None
    p = np.asarray(p, np.float64)
    g, w = max(2, int(0.005 * K)), max(8, int(0.03 * K))
    parts = [(p[max(0, a - w):max(0, a - g)], p[a + g:a + w]), (p[b + g + 1:b + w + 1], p[b - w + 1:b - g + 1])]
    if not all(o.size and i.size and i.mean() > 0 for o, i in parts):
        return None
    return [10 * np.log10(max(o.mean(), 1e-30 * i.mean()) / i.mean()) for o, i in parts]


def _band_part(r, channel, K, whole=None):
    """The samples that hold the band, of a frequency-domain CPHD 1.x channel whose file states a band (FX1 to FX2)
    narrower than its sample grid by 5% or more and whose samples fall by 3 dB or more across its edges (an edge at
    the end of the grid needs no fall): dict(samples=(first, last + 1), share (of the K samples), power [1, K] (the mean
    amplitude of a few pulses' rows, band_on_grid's S)), or None for any other channel: the whole grid is the band. r: the
    open file. whole: a list; where the file states such a band and the grid is taken whole all the same, the reason is
    appended. ICEYE's files fill 63% or 90% of their samples; Umbra's grids, up to 2% wider than their bands, are taken whole.
    The samples given are those that the bands of 99 pulses in 100 all hold (a band that moves from pulse to pulse loses its
    ends), so a few pulses that state another band do not count; the power is the median over 48 pulses' rows, so interference in some of them
    does not either. They come from the whole channel, so that any part of its pulses gives the same."""
    m = r.cphd_meta
    if str(getattr(r, 'cphd_version', '') or '').startswith('0.3') or str(getattr(m.Global, 'DomainType', 'FX')) == 'TOA':
        return None
    P, names = int(m.Data.Channels[channel].NumVectors), ('SC0', 'SCSS', 'FX1', 'FX2')
    step = max(1, P // 512)
    if hasattr(r, 'read_pvp_rows'):
        vb = r.read_pvp_rows(channel, 0, P, step)
        v = [np.array(vb[n], np.float64) if n in vb.dtype.names else None for n in names]
    else:
        v = [r.read_pvp_variable(n, channel) for n in names]
        v = [None if a is None else np.array(a, np.float64)[::step] for a in v]
    if any(a is None for a in v) or K < 64:
        return None
    ok = np.isfinite(v).all(0) & (v[1] > 0) & (v[3] > v[2])
    if not ok.any():
        return None
    sc0, scss, fx1, fx2 = (a[ok] for a in v)
    share = float(np.median((fx2 - fx1) / (scss * K)))
    if share > 0.95:
        return None
    say = (lambda why: whole.append(f'the file states a band (FX1 to FX2) that fills {100 * share:.0f}% of its {K} samples, and all of '
                                    f'them are taken for the band: {why}. If only a part of them holds echoes, the resolution, the '
                                    'weighting and the calibration are off; samples=(first, last + 1) reads a part')) \
        if whole is not None else (lambda why: None)
    p = _mean_power(r, channel, K, 0, P)
    if p is None or not p.max() > 0:
        say('its samples could not be measured')
        return None
    if band_over_samples(sc0, scss, fx1, fx2, K, getattr(getattr(m, 'CollectionID', None), 'CollectorName', None), p)[2]:
        return None                                          # the samples hold the band over all of them (its note says so)
    amp = np.sqrt(p)[None]
    sc0 = band_on_grid(sc0, scss, fx1, fx2, K, amp)[0]
    a, b = (fx1 - sc0) / scss, (fx2 - sc0) / scss
    a, b = int(np.ceil(np.percentile(a, 99) - 1e-6)), int(np.floor(np.percentile(b, 1) + 1e-6))
    if a < -1 or b > K or b - a < 16:
        say(f'the band does not lie on the samples (FX1 at sample {a}, FX2 at sample {b})')
        return None
    a, b = max(a, 0), min(b, K - 1)
    rows = np.unique(np.linspace(0, P - 1, min(P, 48)).astype(np.int64))
    q = np.median([np.abs(np.asarray(r.read_chip((int(i), int(i) + 1), (0, int(K)), index=channel))[0]).astype(np.float64) ** 2
                   for i in rows], axis=0)
    g, w = max(2, int(0.005 * K)), max(8, int(0.03 * K))
    inside = (q[a + g:a + w].mean(), q[b - w + 1:b - g + 1].mean())
    outside = (q[max(0, a - w):max(0, a - g)], q[b + g + 1:b + w + 1])
    fall = [None if not o.size else 10 * np.log10(max(o.mean(), 1e-30) / max(i, 1e-30)) for i, o in zip(inside, outside)]
    if fall == [None, None] or any(f is not None and f > -3.0 for f in fall):
        say('the power of the samples does not fall at both edges of the band as stated (it changes by '
            + ' and '.join('no measure' if f is None else f'{f:+.1f} dB' for f in fall) + ' there)')
        return None
    return dict(samples=(a, b + 1), share=(b + 1 - a) / K, power=amp)


def _mean_power(r, channel, K, first, last, S=None, n=16, why=None):
    """The mean power of each of the K samples over n pulses spread over first .. last - 1: from S [pulses, K] (the
    whole rows read), else read from the file's signal array (the pulses' whole rows); None where they cannot be
    read (a compressed signal block), the reason then appended to the list `why`."""
    if last - first < 1:
        return None
    if S is not None and isinstance(S, np.ndarray) and S.ndim == 2 and S.shape[1] == K and len(S):
        rows = np.unique(np.linspace(0, len(S) - 1, min(len(S), 4 * n)).astype(np.int64))
        return np.mean([np.abs(S[i]).astype(np.float64) ** 2 for i in rows], axis=0)
    rows = np.unique(np.linspace(first, last - 1, min(last - first, n)).astype(np.int64))
    try:
        got = [np.abs(np.asarray(r.read_chip((int(p), int(p) + 1), (0, int(K)), index=channel))[0])
               .astype(np.float64) ** 2 for p in rows]
    except Exception as e:                                  # noqa: BLE001 (a compressed block, a reader without rows)
        if why is not None:
            why.append(f'{type(e).__name__}: {e}')
        return None
    return np.mean(got, axis=0) if got else None


def _capella_version(r):
    """The Capella SAR processor version a CPHD's XML gives (CollectionID Parameter capella_software_version), as
    a tuple of ints, or None."""
    import re
    try:
        t = r.cphd_details.get_cphd_bytes()
    except Exception:                                       # noqa: BLE001
        return None
    t = t.decode('utf-8', 'replace') if isinstance(t, (bytes, bytearray)) else str(t)
    v = re.search(r'name="capella_software_version"\s*>\s*([0-9][0-9.]*)', t)
    if not v:
        return None
    try:
        return tuple(int(x) for x in v.group(1).strip('.').split('.'))
    except ValueError:
        return None


def capella_moving_beam_note(collector, version, mode):
    """A note for a Capella moving beam (stripmap, dynamic stripmap or sliding spotlight) from processor 3.10 to 3.19,
    whose phase history does not agree with its own per-vector geometry: on a stripmap of processor 3.15 (2026) each
    point's envelope walks 38 to 51 m/s against its range history while its phase follows the history, with a
    Doppler rate error of about 150 Hz/s besides; on one of 3.10 (2025) the phase wanders by radians with jumps. No
    field of the file accounts for either; form_cphd and process_cphd with its quadratic autofocus leave the 3.15
    stripmap smeared along the track. Against Capella's own images (the twelve brightest returns' length along the
    track, process_cphd with the vendor's SICD): 5.2 times Capella's on that 3.15 stripmap, 3.2 times on the one
    sliding spotlight of 3.16 in the open archive (2026), and 0.96 to 1.10 on the three stripmaps of 3.0 there and
    one of 3.20. The open archive holds no moving beam of 3.1 to 3.9 or of 3.17 to 3.19; the note covers 3.10 up to
    3.20, the first version found consistent after them. version: a tuple (from the XML's capella_software_version)
    or None. -> the note, or None."""
    if not str(collector or '').lower().startswith('capella') or version is None:
        return None
    if str(mode or '').upper() not in ('STRIPMAP', 'DYNAMIC STRIPMAP'):
        return None
    if not (3, 10) <= tuple(version[:2]) <= (3, 19):
        return None
    return (f'Capella moving beam from processor {".".join(map(str, version))}: the moving beams of Capella\'s '
            'processor 3.10 to 3.16 examined hold phase histories that do not agree with their own per-vector '
            'geometry (an envelope that walks against the range history while the phase follows it, phase errors of '
            'radians), which no field of the file explains; their images are smeared along the track, and this file '
            'is read as it is')


def _iceye_zero_delay(coll, td):
    """Whether a CPHD file is ICEYE's and states no troposphere delay (TDTropoSRP absent or zero): ICEYE's files
    state none while ICEYE's images include the correction (an image without it lies about 6 m from theirs in ground
    range on the files checked), so read_cphd removes the modeled delay by default. Other producers' files that
    state none are read as they are: simulated files carry no delay, and the 2022 Capella dynamic stripmap, which
    states none, agrees with Capella's image to 0.79 m without the model and would lie 1.8 m from it with it."""
    name = str(getattr(coll, 'CollectorName', '') or '')
    return name.upper().startswith('ICEYE') and (td is None or not np.any(td))


def _pulse_slots(t):
    """Each pulse's slot in an evenly timed pulse train, for a file that leaves out vectors of its train: a transmit
    time step within 0.1 of a whole number k >= 2 of the median step spans k slots, k - 1 of them without a vector
    (a 2026 Capella spotlight leaves out 7,776 of 88,133, in steps of two and three pulse intervals). The factorized
    former's pulse filters and polar format's pulse resampling take the pulses as evenly spaced in time, so the
    reader puts an empty pulse in each such slot; exact backprojection gets the same image either way.
    t: the transmit times [P] (s). -> int64 [P] (slot of each pulse, the first 0), or None where no slot is
    missing, the times are not finite and increasing, or the train is not one of a constant pulse rate (fewer than
    95% of the steps within 0.05 of a whole number of the median step)."""
    if t is None or len(t) < 3:
        return None
    dt = np.diff(np.asarray(t, np.float64))
    if not np.all(np.isfinite(dt)) or not np.all(dt > 0):
        return None
    q = dt / float(np.median(dt))
    k = np.rint(q)
    gap = (np.abs(q - k) < 0.1) & (k >= 2)
    if not gap.any() or np.mean((np.abs(q - k) < 0.05) & (k >= 1)) < 0.95:
        return None
    return np.concatenate([[0], np.cumsum(np.where(gap, k, 1).astype(np.int64))])


def _spread_rows(buf, lo, sl, chunk=512):
    """Rows buf[lo:lo + n] moved to buf[lo + sl] in place (sl [n] increasing, sl[0] = 0, so sl[i] >= i), the last
    run of consecutive slots first, and the rows between them set to 0: no second copy of the history."""
    n = len(sl)
    br = np.flatnonzero(np.diff(sl) > 1) + 1
    starts, ends = np.r_[0, br], np.r_[br, n]
    for a, b in zip(starts[::-1].tolist(), ends[::-1].tolist()):
        d = int(sl[a]) - a
        if d:
            for e in range(b, a, -chunk):           # (NumPy copies through a buffer where a block overlaps itself)
                s = max(a, e - chunk)
                buf[lo + s + d:lo + e + d] = buf[lo + s:lo + e]
    for a, b in zip(ends[:-1].tolist(), starts[1:].tolist()):
        buf[lo + int(sl[a - 1]) + 1:lo + int(sl[b])] = 0


def _fill_rows(x, sl):
    """Per-pulse values x [n] or [n, m] on the slots sl, interpolated linearly at the empty slots."""
    x = np.asarray(x)
    u = np.arange(int(sl[-1]) + 1)
    if x.ndim == 1:
        return np.interp(u, sl, x.astype(np.float64))
    return np.stack([np.interp(u, sl, x[:, c].astype(np.float64)) for c in range(x.shape[1])], 1)


def _rows_read(r, m, arrays, channel, v03, tg, t, good, pulses=None):
    """The rows _read_cphd makes of a channel's vectors, from their parameters and the samples of a few at either end: the ends
    of the aperture without positions or samples trimmed (_scan_beyond), and an empty row in each slot of the pulse train the
    file leaves out (_pulse_slots). t [P]: the transmit times; good [P]: the vectors with finite positions; pulses: a selection
    of the vectors, (first, last + 1). -> (lo, hi): the vectors kept, first and last + 1; the row of each [hi - lo]."""
    P = len(t)
    pa, pb = _selection(pulses, P, 'pulses')
    try:
        ends = [_scan_beyond(r, m, arrays, channel, v03, tg, int(arrays[channel].NumSamples), *s)['kept'] for s in ((0, P, 1), (P - 1, -1, -1))]
    except (ValueError, OSError):                  # no samples to look at: a compressed block, a file cut after its parameters
        ends = [None if not good.any() else int(k) for k in (np.argmax(good), P - 1 - np.argmax(good[::-1]))]
    lo, hi = (pa, pb) if None in ends else (max(pa, ends[0]), min(pb, ends[1] + 1))
    if hi - lo < 2:
        lo, hi = pa, pb
    slots = _pulse_slots(t[pa:pb])
    return (lo, hi), np.arange(hi - lo) if slots is None else slots[lo - pa:hi - pa] - slots[lo - pa]


def range_window(toa1, toa2, df, P):
    """The slant range the frequency samples of each pulse hold. Samples df apart are periodic in range with the
    period c / (2 df): they hold one period of slant range and do not say which, and an echo from beyond it would
    read as one inside it. The period is taken about each pulse's scene reference point. The delay window a file
    states (TOA1 to TOA2 [P], seconds about the reference point's delay, or None) does not place it: producers fill
    those fields differently (a window about the reference point in Umbra's files and Capella's spotlights, one
    that starts at the reference point in ICEYE's, one that drifts past it over a Capella stripmap), while the
    images of all of them lie about the reference point. A stated window wider than the period is reported: the
    file's samples cannot hold it. A 2022 Capella dynamic stripmap states 4.2 to 7.1 km beyond the reference point
    for samples that hold 1.3 km, and its image agrees with the vendor's over the 1.3 km about the reference points
    and no farther. (A time-of-arrival file's vectors are the delays they hold: read_cphd adds the offset of
    their middle, SC0 + (N - 1) SCSS / 2, to the zeros returned here.)
    -> (offset [P] of each pulse's period's center from the range of its reference point (m, one way; zeros), a
    note or None)."""
    Ru = C / (2 * df)
    if toa1 is None or toa2 is None:
        return np.zeros(P), None
    r1, r2 = 0.5 * C * np.asarray(toa1, np.float64), 0.5 * C * np.asarray(toa2, np.float64)
    span = np.where(np.isfinite(r1) & np.isfinite(r2), r2 - r1, -np.inf)
    k = int(np.argmax(span))
    if not span[k] > 1.001 * Ru:
        return np.zeros(P), None
    return np.zeros(P), (f'the delay window the file states (TOA1 to TOA2: {r1[k]:.0f} to {r2[k]:.0f} m of slant range from '
                         f'the scene reference point) is wider than the {Ru:.0f} m its frequency spacing holds '
                         f'(c / (2 df)): the samples are taken to hold the {Ru:.0f} m about each pulse\'s reference '
                         'point, and form_cphd leaves an image empty beyond it')


def read_cphd(cphd, sicd=None, *, channel=0, meta=False, regrid_tol=1e-3, drop_flagged=False, troposphere='auto', phase_sign=None,
              ref_freq=None, pulses=None, samples=None):
    """-> dict(S, ant, fmin, df[, nx, ny, spx, spy, e1, e2]) ready for form_image(**d), and with meta=True also a
    dict: tx, rcv [P, 3] (local frame, m), ref [P] (the one-way range each pulse is compensated to after this
    function's corrections, m), fixed_ref (False when the scene reference point moves and the image needs
    backproject with ref), R (local axes as ECF rows), origin and srp (ECF, m), srp_pulses [P, 3] (each pulse's
    scene reference point, local frame, positions interpolated where the file lacks them), tx_time and rcv_time
    [P] (s), range_window [P] and range_period (the one-way slant range about which each pulse's samples hold one
    period c / (2 df), and that period in m: the function range_window below, and for a time-of-arrival file the
    delays its vectors hold, SC0 on; form_cphd leaves pixels beyond it empty, while backproject and form_image
    take the samples as periodic),
    pulses (the (first, last + 1) kept of the file's), channel_index, sicd_transpose (with a SICD: whether
    its rows run along range), the channel's polarization and identifier, the collector, core name and radar mode,
    the file's CPHD version, its domain ('FX' or 'TOA'), and notes on what was done to the data. Reads CPHD 1.0.x
    and 1.1.0 in the frequency and time-of-arrival domains and 0.3 in the frequency domain. A time-of-arrival
    file's vectors are transformed to the frequency domain as they are read (fastsar.toa: the standard's phase
    model fixes the transform), in blocks of pulses on all cores, and S, fmin, df and samples= are those of the
    frequencies of its band FX1 .. FX2. A 0.3 file's channels are identified by index or polarization, and its
    TropoSRP field, whose units 0.3 does not define, is reported but not applied. A 0.3 file with RefFreqIndex
    set declares its frequencies to be offsets from a reference frequency it does not contain, and is refused
    unless ref_freq gives that reference in Hz; ref_freq=0.0 asserts that the file's frequencies are absolute
    despite the flag.
    pulses, samples: (first, last + 1) of the channel's vectors, and of the samples of each, to read (default all;
    of a file whose stated band FX1 .. FX2 is narrower than its sample grid by 5% or more, the samples that hold the
    band, with a note: ICEYE's dwell files fill 63% of theirs, and the empty ones would count in the window, the
    resolution and the calibration. samples=(0, K) reads them all).
    Only those per-vector parameters and those samples are read from the file, so a part of a large collection costs
    the reading of that part. The result is the collection those pulses and samples make: fmin is the frequency of
    the first sample kept, the local frame and the reference range are those of the pulses read (their mid-aperture
    scene reference point), and for a collection with one scene reference point and one frequency grid S equals
    the rows and columns of the whole read's S. So pulses without samples or valid positions at the ends of a
    selection are trimmed only where they are ends of the aperture (the whole read keeps no pulse beyond them,
    which the reader looks for past the selection); inside the aperture they are kept, as zeros and with
    interpolated positions, as the whole read keeps them. meta['pulses'] and meta['samples'] count in the file's
    vectors and samples; meta['signal_bytes'] is the size of the samples read as the file stores them. Where the
    file leaves out slots of its pulse train (see the module's docstring), S holds an empty pulse in each slot within
    the pulses read, and meta['vectors'] [P] gives each row's vector of the file, -1 for an empty pulse put there;
    the key is absent otherwise.
    A file that cannot be read as the format describes it (a header or XML that does not parse, blocks or arrays
    that do not fit the file, a compressed signal array, a time-of-arrival file of CPHD 0.3 or one whose vectors
    are sampled more coarsely than their band) raises a ValueError that starts with the file's path."""
    from ._xmlmeta import reading
    troposphere = _troposphere_arg(troposphere, 'io.read_cphd')
    with reading(cphd, 'CPHD file', wrap=False):
        return _read_cphd(cphd, sicd, channel, meta, regrid_tol, drop_flagged, troposphere, phase_sign, ref_freq,
                          pulses, samples)


def _selection(sel, n, name):
    """A reader's pulses= or samples= argument, (first, last + 1) among n, checked -> (first, last + 1); None: all."""
    if sel is None:
        return 0, int(n)
    try:
        a, b = sel
        if a != int(a) or b != int(b):
            raise ValueError
        a, b = int(a), int(b)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be (first, last + 1), two whole numbers, got {sel!r}') from None
    if not 0 <= a < b - 1 < n:
        raise ValueError(f'{name}=({a}, {b}): (first, last + 1) of at least 2 among the {n} of the channel')
    return a, b


def _scan_beyond(r, m, arrays, channel, v03, tg, Kfile, start, stop, step, ref_freq=None):
    """The pulses start, start + step, .. (stop excluded) of a channel, outside a reader's selection, looked at in
    blocks until one is found that the whole read keeps as an end of the aperture: finite positions and a vector
    that is not all zero (AmpSF applied, non-finite samples counted as zero, a time-of-arrival vector's parameters
    valid), the test of _read_cphd's trimming. -> dict(kept: that pulse's number or None, anchor: the first pulse
    met with finite positions, dict(p, tx, rcv, srp, sc0, scss), or None), so that a selection keeps the rows the
    whole read keeps and gives an interior pulse without positions the whole read's interpolation."""
    out = dict(kept=None, anchor=None)
    rows = int(max(1, min(256, (32 << 20) // max(8 * int(Kfile), 1))))
    p = start
    while (p - stop) * step < 0:
        q = p + step * (rows - 1)
        q = max(q, stop + 1) if step < 0 else min(q, stop - 1)
        p0, p1 = min(p, q), max(p, q) + 1
        if v03:
            pv, read_rows = _cphd03_channel(r, m, arrays, channel, (p0, p1))
            sc0, scss = pv('Fx0'), pv('Fx_SS')
            if sc0 is not None and ref_freq is not None:
                sc0 = sc0 + float(ref_freq)
        else:
            if hasattr(r, 'read_pvp_rows'):
                vb = r.read_pvp_rows(channel, p0, p1)
                pv = lambda n, vb=vb: np.array(vb[n], np.float64) if n in vb.dtype.names else None
            else:
                pv = lambda n, p0=p0, p1=p1: (lambda a: None if a is None else np.array(a[p0:p1], np.float64))(
                    r.read_pvp_variable(n, channel))
            sc0, scss = (tg['f0'][p0:p1], tg['df'][p0:p1]) if tg is not None else (pv('SC0'), pv('SCSS'))
        tx, rcv, srp = (np.asarray(pv(n), np.float64) for n in ('TxPos', 'RcvPos', 'SRPPos'))
        posok = np.isfinite(tx).all(1) & np.isfinite(rcv).all(1) & np.isfinite(srp).all(1)
        if v03:
            blk = read_rows(0, p1 - p0)
            full = np.isfinite(blk) & (blk != 0)
            nonempty = full.any(axis=1)
        else:
            direct = _cphd1_samples(r, m, channel, pv)
            if direct is None:
                blk = np.asarray(r.read_chip((p0, p1), (0, int(r.cphd_meta.Data.Channels[channel].NumSamples)), index=channel))
                nonempty = (np.isfinite(blk) & (blk != 0)).reshape(p1 - p0, -1).any(axis=1)
            else:
                sig, amp = direct
                b = np.asarray(sig[p0:p1])
                b = b.astype(np.float32) if b.dtype.kind == 'f' else b
                nonempty = ((b != 0) & (np.isfinite(b) if b.dtype.kind == 'f' else True)).reshape(p1 - p0, -1).any(axis=1)
                if amp is not None:
                    nonempty &= np.isfinite(amp) & (amp != 0)
        if tg is not None:
            nonempty &= tg['valid'][p0:p1]
        order = range(p1 - p0) if step > 0 else range(p1 - p0 - 1, -1, -1)
        for i in order:
            if out['anchor'] is None and posok[i]:
                out['anchor'] = dict(p=p0 + i, tx=tx[i], rcv=rcv[i], srp=srp[i],
                                     sc0=float(sc0[i]) if sc0 is not None else np.nan,
                                     scss=float(scss[i]) if scss is not None else np.nan)
            if posok[i] and nonempty[i]:
                out['kept'] = p0 + i
                return out
        p = q + step
    return out


def _cphd_channel(r, m, v03, channel):
    """A channel given by index, identifier or polarization -> (its index, the file's channel entries, their
    identifiers, their polarizations)."""
    if v03:
        arrays = list(m.Data.ArraySize)
        ids = [str(i) for i in range(len(arrays))]
        # 0.3 does not tie RadarCollection's receive channels to its arrays, so they are taken as one per array, in
        # order, only when the counts agree; otherwise the polarizations are left unknown
        rcvch = list(_opt(m, 'RadarCollection.RcvChannels') or [])
        pols = [None] * len(arrays)
        if len(rcvch) == len(arrays):
            for i, c in enumerate(rcvch):
                tr = getattr(c, 'TxRcvPolarization', None)
                pols[i] = None if tr is None or ':' not in str(tr) else str(tr).replace(':', '')
        elif len(arrays) == 1:
            # some producers (SARCASTIC) give a single channel's polarization only as a CollectionInfo parameter
            prm = _opt(m, 'CollectionInfo.Parameters')
            for key in ('Polarization', 'Polarisation', 'TxRcvPolarization'):
                v = prm.get(key) if prm is not None and hasattr(prm, 'get') else None
                if v and len(str(v).replace(':', '')) == 2 and set(str(v).replace(':', '').upper()) <= set('HVRLX'):
                    pols[0] = str(v).replace(':', '').upper()
                    break
    else:
        arrays = list(m.Data.Channels)
        ids = [c.Identifier for c in arrays]
        # the parameters of a channel are those of its identifier: the standard gives them no order. A file whose identifiers
        # do not match is read by position
        prm = list(m.Channel.Parameters)
        names = [getattr(p, 'Identifier', None) for p in prm]
        at = [names.index(i) if i in names else k if k < len(prm) and names[k] not in ids else None for k, i in enumerate(ids)]
        pols = [None if k is None or getattr(prm[k], 'Polarization', None) is None else
                f'{prm[k].Polarization.TxPol}{prm[k].Polarization.RcvPol}' for k in at]
    if isinstance(channel, str):
        if channel in ids:
            channel = ids.index(channel)
        elif channel.upper() in pols:
            channel = pols.index(channel.upper())
        else:
            raise ValueError(f'channel {channel!r} not among identifiers {ids} or polarizations {pols}')
    if not 0 <= channel < len(arrays):
        raise ValueError(f'channel {channel} out of range: the file has {len(arrays)} channels')
    return channel, arrays, ids, pols


def _read_cphd(cphd, sicd, channel, meta, regrid_tol, drop_flagged, troposphere, phase_sign, ref_freq, pulses=None,
               samples=None, reader=None, device=False):
    """read_cphd's work. device: the samples are for a device that converts them itself: S is then a RawSignal, the
    array left in the file with the passes the reader would have made over it, wherever those passes are ones a
    device makes in one (see RawSignal); where they are not (the per-pulse frequency grids are resampled, the ends
    of the aperture are trimmed, a CPHD 0.3 or compressed array), S is the host's array as ever and a note says why."""
    r = _open_cphd(cphd) if reader is None else reader
    m = r.cphd_meta
    # CPHD 0.3 (the pre-standard NGA format) keeps the per-vector positions and times under the 1.x names but sizes
    # its channels in Data.ArraySize, gives the frequency grid as Fx0 and Fx_SS, the phase sign as Global.PhaseSGN and
    # the collection and polarization in SICD-style CollectionInfo and RadarCollection blocks
    v03 = str(getattr(r, 'cphd_version', '') or '').startswith('0.3')
    channel, arrays, ids, pols = _cphd_channel(r, m, v03, channel)
    ch = arrays[channel]
    P, K = ch.NumVectors, ch.NumSamples
    # a time-of-arrival file (CPHD 1.x): its vectors are transformed to the frequency domain as they are read
    # (fastsar.toa), and from here on its samples are those frequencies: K of them per vector, on the grid tg
    domain = str(getattr(m.Global, 'DomainType', None))
    if domain not in ('FX', 'TOA'):
        raise ValueError(f'Global.DomainType is {domain!r}: neither FX (frequency) nor TOA (time of arrival)')
    tg = None
    if v03:
        _warnings.experimental('cphd03')
    if domain == 'TOA':
        if v03:
            raise ValueError('a time-of-arrival (TOA) CPHD 0.3 file is not read; of time-of-arrival files, those of '
                             'CPHD 1.0.1 and 1.1.0 are')
        _warnings.experimental('toa')
        if getattr(r, 'compression', None) is not None:
            r.signal_map(channel)                   # (raises: a compressed signal block)
        tg = _toa_grid(r, channel, int(K))
        K = tg['K']
    # a file whose band is a part of its samples (ICEYE's): those that hold it, unless the caller says which
    taken = []                                   # why such a file's grid is taken whole
    part = _band_part(r, channel, int(K), taken) if samples is None and tg is None and not v03 else None
    if part is not None:
        samples = part['samples']
    # a selection: the vectors pa .. pb - 1 of the file's and of each the samples k0 .. k1 - 1; the samples read are
    # ka .. kb - 1, which hold them (set below, once the frequency grids are known)
    sel = pulses is not None or samples is not None
    Kfile = int(K)
    (pa, pb), (k0, k1) = _selection(pulses, P, 'pulses'), _selection(samples, K, 'samples')
    ka, kb = k0, k1
    if v03:
        if troposphere == 'file':
            raise ValueError("troposphere='file': CPHD 0.3's TropoSRP does not define its units, so it cannot be "
                             "applied; use troposphere='model', 'auto' or False")
        pv, read_rows = _cphd03_channel(r, m, arrays, channel, (pa, pb) if sel else None)
    elif sel:
        if hasattr(r, 'read_pvp_rows'):                 # those vectors' parameters alone
            vb = r.read_pvp_rows(channel, pa, pb)
            pv = lambda n: np.array(vb[n]) if n in vb.dtype.names else None
        else:
            def pv(n):
                a = r.read_pvp_variable(n, channel)
                return None if a is None else np.array(a[pa:pb])
        read_rows = lambda p0, p1: r.read_chip((pa + p0, pa + p1), (ka, kb), index=channel)
    else:
        pv = lambda n: r.read_pvp_variable(n, channel)
        read_rows = lambda p0, p1: r.read_chip((p0, p1), (0, K), index=channel)
    tx, rcv, srp = pv('TxPos'), pv('RcvPos'), pv('SRPPos')
    ref_note = []
    if v03:
        sc0, scss = pv('Fx0'), pv('Fx_SS')
        if int(getattr(m.Global, 'RefFreqIndex', 0) or 0):
            if ref_freq is None:
                raise ValueError('CPHD 0.3 file with RefFreqIndex set: by the format its frequencies are offsets from a '
                                 'reference frequency the file does not give, so the absolute grid is unknown '
                                 f'(Fx0 runs {sc0.min():.6g} to {sc0.max():.6g} Hz). Pass ref_freq (Hz) to add the reference '
                                 'frequency, or ref_freq=0.0 if the producer wrote absolute frequencies despite the flag')
            sc0 = sc0 + float(ref_freq)
            ref_note = [f'RefFreqIndex set; {float(ref_freq):.6g} Hz added to Fx0 (ref_freq)']
    elif tg is not None:
        sc0, scss = tg['f0'][pa:pb].copy(), tg['df'][pa:pb].copy()
    else:
        sc0, scss = pv('SC0'), pv('SCSS')
    if sel:
        P = pb - pa
        if samples is not None:
            # the compiled phase ramps step in blocks of 16 samples from the row's first: the samples are read from
            # a multiple of 16, so that every block, and every value, is the whole read's; where the per-pulse
            # frequency grids are resampled, the samples the kernel's taps reach are read as well
            ok = np.isfinite(sc0) & np.isfinite(scss) & (scss != 0)
            margin = 0
            if ok.any():
                fm, dm = float(np.median(sc0[ok])), float(np.median(scss[ok]))
                a_, b_ = (fm - sc0[ok]) / scss[ok], dm / scss[ok] - 1.0
                off = float(np.maximum(np.abs(a_), np.abs(a_ + (Kfile - 1) * b_)).max())
                margin = 10 + int(np.ceil(off)) if off > regrid_tol else 0
            ka, kb = max(0, (k0 - margin) // 16 * 16), min(Kfile, k1 + margin)
        K = kb - ka
        if v03:
            read_rows = _cphd03_channel(r, m, arrays, channel, (pa, pb), (ka, kb))[1]
    # read in pulse blocks into one complex64 array; every later step works in place on blocks of rows, so the
    # reader needs about the history's complex64 size (a 16.5 GB ICEYE file needed over 128 GB with whole-array steps)
    direct = None if v03 else _cphd1_samples(r, m, channel, pv if sel else None)
    loaded = None
    signal_bytes = None
    raw, on_host = None, None
    coll = m.CollectionInfo if v03 else m.CollectionID
    sgn, sgn_note = phase_sign, []
    if sgn is None:
        sgn = int(m.Global.PhaseSGN if v03 else m.Global.SGN)
        collector = str(getattr(coll, 'CollectorName', '') or '')
        if collector.lower().startswith('capella') and sgn > 0:
            # Capella's open-data CPHDs declare SGN = +1, but their phase follows -1: a 2021 stripmap and a 2024 spotlight
            # collection focus and match the vendor's SICD (amplitude correlation 0.96 and 0.78) only without conjugation
            sgn = -1
            sgn_note = ['Capella collection: SGN = +1 declared, phase taken as SGN = -1']
    # vectors the file leaves out of an evenly timed pulse train: an empty pulse in each slot (_pulse_slots), in
    # rows set aside now, so that the history is moved into its slots in place once read
    slots = _pulse_slots(pv('TxTime'))
    if device and slots is not None:
        raw, on_host = None, 'the pulse train has slots without a vector, which the reader fills with empty pulses'
    elif device:
        ends = ~np.isfinite(tx[[0, -1]]).all(1) | ~np.isfinite(rcv[[0, -1]]).all(1) | ~np.isfinite(srp[[0, -1]]).all(1)
        raw, on_host = _raw_signal(direct, sel, v03, sicd, Kfile, pa, P, ka, K, ends, tg)
    buf = None
    if raw is None:
        buf = np.empty((P if slots is None else int(slots[-1]) + 1, K), np.complex64)
    S = buf[:P] if raw is None else raw
    if tg is not None:
        # transformed as it is read (or by the device, from the vectors left in the file), conjugated first when
        # the file's phase grows with frequency; then the phase of the delay of each vector's sample 0,
        # exp(-2 pi j (f - fx_C) SC0), a ramp along the samples
        if raw is None:
            loaded, signal_bytes = _toa_read(r, channel, direct, tg, pa, P, ka, K, sgn > 0, S)
        else:
            raw.conj = sgn > 0
            loaded, signal_bytes = np.zeros(P, np.uint8), P * raw.stored * raw.itemsize
        off, step_, t0 = (tg['f0'] - tg['fxc'])[pa:pb], tg['df'][pa:pb], tg['sc0'][pa:pb]
        kk = np.arange(ka, ka + K)

        def offs(sl, out):                      # f - fx_C of each sample, formed in out
            np.multiply(step_[sl, None], kk[None, :], out=out)
            out += off[sl, None]
        _phase_rows(S, offs, t0, -1, linear=(off, step_), first=ka if sel else 0, total=Kfile if sel else None)
        lo_, hi_, ok_ = tg['lo'][pa:pb], tg['hi'][pa:pb], tg['valid'][pa:pb]
        for p in np.nonzero((lo_ > ka) | (hi_ < ka + K) | ~ok_)[0] if raw is None else ():      # a vector's own band
            S[p, :max(0, min(K, lo_[p] - ka))] = 0
            S[p, max(0, min(K, hi_[p] - ka)):] = 0
            loaded[p] |= not ok_[p] or not S[p].any()
    elif raw is not None:
        signal_bytes = P * K * raw.itemsize
        loaded = np.zeros(P, np.uint8)              # (rows without samples between the ends are counted as they go up)
    elif sel and direct is not None:
        # a part of the array: its bytes alone are asked of the file (pread on all cores), or, without the compiled
        # pass, taken through the memory map
        import os
        sig, amp = direct
        signal_bytes = P * K * 2 * sig.dtype.itemsize
        lib = _lib()
        if lib is not None and hasattr(lib, 'cphd_read'):
            loaded = np.zeros(P, np.uint8)
            fd = os.open(sig.filename, os.O_RDONLY)
            try:
                if K < Kfile and hasattr(os, 'posix_fadvise'):      # rows apart in the file: no read-ahead between them
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                got = lib.cphd_read(fd, sig.offset, sig.dtype.itemsize, Kfile, pa, P, ka, K,
                                    None if amp is None else amp.ctypes.data, 0, S.ctypes.data, loaded.ctypes.data)
            finally:
                os.close(fd)
            if got != signal_bytes:
                raise ValueError(f'reading pulses {pa} to {pb - 1}, samples {ka} to {kb - 1} of the signal array failed: '
                                 + (os.strerror(int(-got)) if got < 0 else f'{got} of {signal_bytes} bytes read'))
        else:
            Sv = S.view(np.float32).reshape(P, K, 2)

            def rows(sl):
                Sv[sl] = sig[pa + sl.start:pa + sl.stop, ka:kb]
                if amp is not None:
                    Sv[sl] *= amp[sl, None, None]
            from .patches import _rows
            _rows(rows, P, int(max(1, min(256, (1 << 21) // max(K, 1)))))
        del sig
    elif direct is not None and _lib() is not None:
        # one compiled pass on all cores: byte order, scale, conjugation, the check for non-finite and empty rows
        sig, amp = direct
        loaded = np.zeros(P, np.uint8)
        _lib().cphd_load(sig.ctypes.data, sig.dtype.itemsize, P, K,
                         None if amp is None else amp.ctypes.data, 0, None, None, S.ctypes.data, loaded.ctypes.data)
        del sig
    elif direct is not None:                    # the file's own bytes, converted on all cores
        sig, amp = direct
        Sv = S.view(np.float32).reshape(P, K, 2)

        def rows(sl):
            Sv[sl] = sig[sl]
            if amp is not None:
                Sv[sl] *= amp[sl, None, None]
        from .patches import _rows
        _rows(rows, P, int(max(1, min(256, (1 << 21) // max(K, 1)))))
        del sig
    else:
        for p0 in range(0, P, 2048):
            p1 = min(P, p0 + 2048)
            S[p0:p1] = read_rows(p0, p1)
    notes = (['CPHD 0.3 file'] if v03 else []) + ref_note
    if tg is not None:
        notes.append(f'time-of-arrival file: each vector of {tg["N"]} samples transformed to the frequency domain about '
                     f'(FX1 + FX2) / 2 (CPHD 1.0.1, sections 4.2 and 4.5); the {tg["K"]} frequencies of the band FX1 to '
                     'FX2 are its samples from here on')
    if on_host:
        notes.append(f'the samples were converted on the host, not on the device: {on_host}')
    notes += sgn_note
    conj = sgn > 0 and tg is None               # (a time-of-arrival vector was conjugated before its transform)
    # pulses without valid positions or samples at the ends of the aperture are trimmed; an invalid interior
    # position is interpolated from its neighbors, and non-finite interior samples are zeroed
    posbad = ~np.isfinite(tx).all(1) | ~np.isfinite(rcv).all(1) | ~np.isfinite(srp).all(1)
    empty = np.zeros(P, bool)

    def clean(sl):                              # in place, row blocks on all cores
        blk = S[sl]
        if conj:
            np.conjugate(blk, out=blk)
        if loaded is None:
            nonfinite = ~np.isfinite(blk)
            if nonfinite.any():
                blk[nonfinite] = 0
            empty[sl] = ~blk.view(np.float32).any(axis=1)
    from .patches import _rows
    if raw is not None:
        if conj:
            raw.conjugate()
    elif loaded is None or conj:
        _rows(clean, P, int(max(1, min(256, (1 << 21) // max(K, 1)))))
    if loaded is not None:
        empty[:] = loaded != 0
    bad = posbad | empty
    sig = pv('SIGNAL')
    flagged = np.zeros(P, bool) if sig is None else np.asarray(sig).ravel() == 0
    good = np.nonzero(~bad)[0]
    if len(good) < 2:
        raise ValueError(f'{len(good)} of {P} pulses have valid positions and nonzero samples: nothing to image')
    lo, hi = int(good[0]), int(good[-1]) + 1
    before = after = None
    if sel and (lo > 0 or hi < P):
        # a selection is the whole read's rows: a run of pulses without samples or valid positions at its start
        # (end) is an end of the aperture, and trimmed, only where the whole read keeps no pulse before (after) it;
        # otherwise it is interior, kept as the whole read keeps it (an ICEYE spotlight has 12 vectors with
        # AmpSF 0 in mid-aperture, and blocks of pulses cut there came back short)
        Pf = int(ch.NumVectors)
        if lo > 0 and pa > 0:
            before = _scan_beyond(r, m, arrays, channel, v03, tg, Kfile, pa - 1, -1, -1, ref_freq)
            if before['kept'] is not None:
                lo = 0
        if hi < P and pb < Pf:
            after = _scan_beyond(r, m, arrays, channel, v03, tg, Kfile, pb, Pf, 1, ref_freq)
            if after['kept'] is not None:
                hi = P
    if lo or hi < P:
        notes.append('trimmed pulses ' + ' and '.join(f'[{a}, {b})' for a, b in ((0, lo), (hi, P)) if b > a))
    S, tx, rcv, srp, sc0, scss, posbad, empty, flagged = (a[lo:hi] for a in (S, tx, rcv, srp, sc0, scss, posbad, empty, flagged))
    if posbad.any():
        idx = np.arange(len(tx))
        cols = [(tx, 'tx'), (rcv, 'rcv'), (srp, 'srp'), (sc0[:, None], 'sc0'), (scss[:, None], 'scss')]
        # beyond the selection, the pulses with positions nearest it, as the whole read interpolates between them
        ext = [(a_['p'] - pa - lo, a_) for a_ in (before and before['anchor'] if lo == 0 else None,
                                                  after and after['anchor'] if hi == P else None) if a_ is not None]
        for a, name in cols:
            for c in range(a.shape[1]):
                xp, fp = idx[~posbad], a[~posbad, c]
                if ext:
                    xs = np.array([x for x, _ in ext], np.float64)
                    vs = np.array([np.ravel(v[name])[c] for _, v in ext], np.float64)
                    o = np.argsort(np.concatenate([xs, xp]))
                    xp, fp = np.concatenate([xs, xp])[o], np.concatenate([vs, fp])[o]
                a[posbad, c] = np.interp(idx[posbad], xp, fp)
        notes.append(f'interpolated the positions of {int(posbad.sum())} interior pulses')
    if empty.any():
        notes.append(f'{int(empty.sum())} interior pulses have no samples')
    P = len(tx)
    if flagged.any():
        if drop_flagged and isinstance(S, RawSignal):
            S.zero(flagged)
        elif drop_flagged:
            S[flagged] = 0
        notes.append(f'{int(flagged.sum())} pulses flagged SIGNAL=0 (not normal): ' + ('zeroed' if drop_flagged else 'kept'))
    if troposphere is None:                      # (internal callers: the default)
        troposphere = 'auto'
    if troposphere not in ('auto', 'file', 'model', False):
        raise ValueError(f"troposphere must be 'auto', 'file', 'model' or False, not {troposphere!r}")
    if not v03:
        fx1, fx2 = pv('FX1'), pv('FX2')
        if fx1 is not None and fx2 is not None:
            whole, unread = isinstance(S, np.ndarray) and not (sel and (ka, kb) != (0, Kfile)), []
            # a grid wider than the band whose samples hold the band over all of them (Capella, processor 2.45 to
            # 2.58): measured on whole rows (the samples read, else a few rows of the file), only when stated so
            sc0, scss, onote = band_over_samples(
                sc0, scss, np.asarray(fx1, np.float64)[lo:hi], np.asarray(fx2, np.float64)[lo:hi], Kfile,
                getattr(coll, 'CollectorName', None),
                None if tg is not None else
                (lambda: _mean_power(r, channel, Kfile, pa + lo, pa + hi, S if whole else None, why=unread)))
            if unread:                                       # (asked for only where the grid is wider than the stated band)
                notes.append(f'the samples could not be measured to tell whether they hold the band over the whole grid ({unread[0]})')
            if onote:
                _warnings.warn(onote, _warnings.DataWarning)
                notes.append(onote)
            sc0, gnote = band_on_grid(sc0, scss, np.asarray(fx1, np.float64)[lo:hi], np.asarray(fx2, np.float64)[lo:hi],
                                      Kfile, S if whole else None if part is None else part['power'])
            if gnote:
                _warnings.warn(gnote, _warnings.DataWarning)
                notes.append(gnote)
            if taken and not onote:
                _warnings.warn(taken[0], _warnings.DataWarning)
                notes.append(taken[0])
    td = pv('TDTropoSRP') if troposphere is not False and not v03 else None
    td = None if td is None else np.asarray(td, np.float64)[lo:hi]
    if v03 and troposphere is not False:
        # 0.3's TropoSRP has no published definition of its units or of one-way against two-way, so it is not applied
        t3 = pv('TropoSRP')
        if t3 is not None and np.any(np.asarray(t3)[lo:hi]):
            t3 = np.asarray(t3, np.float64)[lo:hi]
            notes.append(f'the file gives TropoSRP (mean {t3.mean():.4g}, units not defined by CPHD 0.3): not applied; '
                         "troposphere='model' applies the modeled delay")
    iceye = troposphere == 'auto' and not v03 and _iceye_zero_delay(coll, td)
    if troposphere == 'model' or iceye:
        if td is not None and np.any(td):
            notes.append(f'the file gives a troposphere delay (mean {td.mean() * 1e9:.2f} ns); the modeled delay is applied '
                         'instead')
        if iceye:
            notes.append("an ICEYE file: it states no troposphere delay (TDTropoSRP zero) while ICEYE's images include "
                         'the correction, so the modeled delay is removed by default (troposphere=False keeps it)')
        td = troposphere_delay(tx, rcv, srp)
        what = 'a modeled troposphere delay (standard atmosphere, hydrostatic)'
    else:
        what = 'the troposphere delay'
    if td is None or not np.any(td):
        if troposphere == 'file':
            notes.append('no troposphere delay in the file (TDTropoSRP absent or zero): not applied')
    else:
        # the data hold the SRP's echo at its tropospheric delay td beyond the geometric one: exp(+j 2 pi f td)
        # moves it back, f from each pulse's own grid
        kk = np.arange(ka, ka + K) if sel else np.arange(K)

        def freq(sl, out):                      # sc0 + scss k, formed in out
            np.multiply(scss[sl, None], kk[None, :], out=out)
            out += sc0[sl, None]
        _phase_rows(S, freq, td, +1, linear=(sc0, scss), first=ka if sel else 0, total=Kfile if sel else None)
        notes.append(f'removed {what} at the SRP (mean {td.mean() * 1e9:.2f} ns, span {np.ptp(td) * 1e9:.3f} ns)')
    f0, df = float(np.median(sc0)), float(np.median(scss))
    # the stated delay window is compared with the period for a frequency-domain file alone: a time-of-arrival
    # vector is the delays it holds
    t1, t2 = (None, None) if tg is not None else (pv('TOA1'), pv('TOA2'))
    woff, wnote = range_window(None if t1 is None else np.asarray(t1, np.float64)[lo:hi],
                               None if t2 is None else np.asarray(t2, np.float64)[lo:hi], df, P)
    if tg is not None:
        # a time-of-arrival vector holds the delays SC0 .. SC0 + (N - 1) SCSS about its reference point's echo, and
        # its frequencies are periodic over just that span: the period's center is the middle of the vector,
        # wherever SC0 puts it, not the reference point
        woff = woff + 0.5 * C * (tg['sc0'][pa:pb][lo:hi] + 0.5 * (tg['N'] - 1) / (tg['N'] * tg['df'][pa:pb][lo:hi]))
    if td is not None and np.any(td):           # the delay removed above moved every echo c td / 2 nearer
        woff = woff - 0.5 * C * td
    if wnote:
        _warnings.warn(wnote, _warnings.DataWarning)
        notes.append(wnote)
    # u - k is linear in k for each pulse, so its largest magnitude is at the first or the last sample
    a_, b_ = (f0 - sc0) / scss, df / scss - 1.0
    shift = float(np.maximum(np.abs(a_), np.abs(a_ + (Kfile - 1) * b_)).max())
    if shift > regrid_tol and isinstance(S, RawSignal):
        S = S.load()
        notes.append('the samples were converted on the host, not on the device: the per-pulse frequency grids are '
                     'resampled')
        if raw.empty.any():
            notes.append(f'{int(raw.empty.sum())} interior pulses have no samples')
    if shift > regrid_tol and sel:              # in the file's sample numbers, from the samples read
        _sinc_regrid(S, lambda sl: (f0 + np.arange(ka, ka + K)[None, :] * df - sc0[sl, None]) / scss[sl, None], out=S,
                     first=ka, total=Kfile)
        notes.append(f'resampled per-pulse frequency grids (largest offset {shift:.3g} samples)')
    elif shift > regrid_tol:
        _sinc_regrid(S, lambda sl: (f0 + np.arange(K)[None, :] * df - sc0[sl, None]) / scss[sl, None], out=S)
        notes.append(f'resampled per-pulse frequency grids (largest offset {shift:.3g} samples)')
    cpath = 'CollectionInfo' if v03 else 'CollectionID'
    info = dict(tx_time=pv('TxTime')[lo:hi], rcv_time=pv('RcvTime')[lo:hi], pulses=(pa + lo, pa + hi),
                range_window=woff, range_period=C / (2 * df),
                polarization=pols[channel], channel=ids[channel], channel_index=channel,
                mode=_mode_type(r, m, notes), cphd_version=str(getattr(r, 'cphd_version', '') or '') or None,
                domain=domain,
                start=_opt(m, 'Global.CollectStart' if v03 else 'Global.Timeline.CollectionStart', _start),
                collector=_opt(m, f'{cpath}.CollectorName'), core_name=_opt(m, f'{cpath}.CoreName'))
    cnote = None if v03 else capella_moving_beam_note(info['collector'], _capella_version(r), info['mode'])
    if cnote:
        _warnings.warn(cnote, _warnings.DataWarning)
        notes.append(cnote)
    if slots is not None and slots[hi - 1] - slots[lo] + 1 > hi - lo:
        # the rows kept, in their slots of the pulse train (in place in the rows set aside), empty pulses between
        sl = slots[lo:hi] - slots[lo]
        n = int(sl[-1]) + 1
        if isinstance(S, np.ndarray) and np.shares_memory(S, buf) and S.ctypes.data == buf[lo:].ctypes.data:
            _spread_rows(buf, lo, sl)
            S = buf[lo:lo + n]
        else:                                   # (not reached by the paths above: a copy)
            out = np.zeros((n, S.shape[1]), np.complex64)
            out[sl] = S
            S = out
        tx, rcv, srp = _fill_rows(tx, sl), _fill_rows(rcv, sl), _fill_rows(srp, sl)
        for k_ in ('tx_time', 'rcv_time', 'range_window'):
            if info.get(k_) is not None:
                info[k_] = _fill_rows(info[k_], sl)
        vec = np.full(n, -1, np.int64)
        vec[sl] = np.arange(pa + lo, pa + hi)
        info['vectors'] = vec
        notes.append(f'{n - (hi - lo)} pulse slots of the train have no vector in the file (transmit-time steps of 2 '
                     f'or more pulse intervals, {int(np.count_nonzero(np.diff(sl) > 1))} of them): filled with empty '
                     f'pulses, so that the {n} pulses are evenly spaced in time as the formers take them')
    if part is not None:
        notes.append(f'the band the file states (FX1 to FX2) fills {100 * part["share"]:.0f}% of its {Kfile} samples: the '
                     f'{k1 - k0} that hold it are read, and the others, which hold no echo, are left out '
                     f'(samples=(0, {Kfile}) reads them all)')
    if not sel:
        return _assemble(S, tx, rcv, srp, f0, df, notes, sicd, meta, info)
    if signal_bytes is None:                    # read through the reader's own chips
        signal_bytes = (pb - pa) * K * 2 * (r.signal_map(channel).dtype.itemsize if hasattr(r, 'signal_map') else 4)
    info.update(samples=(k0, k1), signal_bytes=int(signal_bytes))
    notes.append(f'read pulses {pa} to {pb - 1} of {int(ch.NumVectors)} and '
                 f'{"frequency " if tg is not None else ""}samples {k0} to {k1 - 1} of {Kfile}')
    return _assemble(S, tx, rcv, srp, f0, df, notes, sicd, meta, info, first=ka, keep=(k0 - ka, k1 - ka), total=Kfile)


def _ceos_mission(path):
    """The mission a CEOS product's leader names in its data set summary record ('ERS2', 'ALOS', 'RSAT-1', ...), or
    '' when the path holds no leader."""
    import os
    import zipfile
    s = str(path)
    pats = lambda n: os.path.basename(n).lower().startswith(('lea', 'led-')) or n.lower().endswith('.ldr')
    try:
        if s.lower().endswith('.zip'):
            zf = zipfile.ZipFile(s)
            leds = sorted(n for n in zf.namelist() if pats(n))
            led = zf.read(leds[0])[:2048] if leds else b''
        else:
            d = s if os.path.isdir(s) else os.path.dirname(os.path.abspath(s))
            stem = os.path.basename(s).rsplit('.', 1)[0].lower()
            leds = sorted(n for n in os.listdir(d) if pats(n))
            leds = [n for n in leds if os.path.isdir(s) or n.lower().startswith(stem)] or leds
            led = open(os.path.join(d, leds[0]), 'rb').read(2048) if leds else b''
    except (OSError, zipfile.BadZipFile):
        return ''
    return led[720 + 396:720 + 412].decode('ascii', 'replace').strip().upper() if len(led) >= 1132 else ''


def _reader_of(path):
    """The reader of a collection by the name of its file and, for a CEOS product, the mission its leader names -> (read_nisar,
    read_sentinel1, read_ers, read_palsar or read_cphd, what the file is, in words). No sample is read."""
    import os
    s = str(path).lower()
    base = os.path.basename(s.rstrip('/'))
    ceos = s.endswith(('.zip', '.raw', '.dat', '.001', '.ldr')) or os.path.isdir(path) or base.startswith(('img-', 'led-', 'dat_', 'lea_'))
    mission = '' if s.endswith(('.h5', '.hdf5', '.safe')) or (base.startswith('s1') and 'raw' in base) else (_ceos_mission(path) if ceos else '')
    if s.endswith(('.h5', '.hdf5')):
        reader, kind = read_nisar, 'a NISAR file'
    elif base.startswith('s1') and ('raw' in base or base.endswith('.safe')):
        reader, kind = read_sentinel1, 'a Sentinel-1 Level-0 product'
    elif mission.startswith('ERS'):
        reader, kind = read_ers, 'an ERS raw product'
    elif mission.startswith(('RSAT', 'RADARSAT')):
        raise ValueError(f'{path}: a RADARSAT-1 raw product, which FastSAR 1.0 does not read: its reader has never '
                         'been checked on a real RADARSAT-1 frame (none is openly available)')
    elif s.endswith('.zip') or os.path.isdir(path) or base.startswith(('img-', 'led-')):
        reader, kind = read_palsar, 'an ALOS PALSAR product'
    else:
        reader, kind = read_cphd, 'a CPHD file'
    return reader, kind


def read_collection(path, **kw):
    """read_nisar for a NISAR L0B (HDF5, .h5) file, read_sentinel1 for a Sentinel-1 Level-0 product (a name starting
    with s1 that is raw or .SAFE); for a CEOS product (a zip, a directory, or a data file beside its leader) the
    reader of the mission its leader names: read_ers (ERS-1, ERS-2), read_palsar (ALOS, and any zip, directory or
    IMG-/LED- file otherwise); read_cphd for anything else. A RADARSAT-1 product is refused with a ValueError: its
    reader has never run on a real frame and is not part of 1.0. With the keyword arguments the reader called
    accepts: one that only another format's reader takes is dropped, with a note in meta when it was set, so that one call
    serves a folder of several formats; one that no reader takes raises TypeError."""
    import difflib
    import inspect
    known = {k for f in (read_cphd, read_nisar, read_sentinel1, read_ers, read_palsar) for k in list(inspect.signature(f).parameters)[1:]}
    for k in kw:
        if k not in known:
            near = difflib.get_close_matches(k, sorted(known), 1, 0.0)[0]
            raise TypeError(f'read_collection() got an unexpected keyword argument {k!r}: no reader takes it. Did you mean {near!r}?')
    reader, kind = _reader_of(path)
    allowed = set(inspect.signature(reader).parameters)
    dropped = sorted(k for k in kw if k not in allowed and kw[k] not in (None, 0, False))
    out = reader(path, **{k: v for k, v in kw.items() if k in allowed})
    if dropped and kw.get('meta'):
        out[1]['notes'].append(f'not applicable to {kind}: {", ".join(dropped)}')
    return out


def _troposphere_arg(value, where, allowed=('auto', 'file', 'model')):
    """A caller's troposphere= checked: one of `allowed` or False. (None and True, which 0.5 still took with a
    deprecation warning, were removed in 1.0.0.)"""
    if value is False or (isinstance(value, str) and value in allowed):
        return value
    raise ValueError(f'{where}: troposphere must be ' + ', '.join(repr(a) for a in allowed) + f' or False, not {value!r}')


def _tropo(troposphere, tx, rcv, srp, notes):
    """The two-way troposphere delay [P] (s) a raw reader subtracts from its echoes' delays: 'model' or 'auto' the
    standard atmosphere of troposphere_delay at each pulse's reference point, False nothing. The reader subtracts it from every range bin of the pulse; a pixel elsewhere in the swath has a delay
    of its own (larger at far range, where the line of sight is lower, and smaller on high ground), and the formers
    take each pixel's own in place of the reference point's from meta['troposphere'] (_troposphere_offset)."""
    if troposphere == 'auto':
        troposphere = 'model'
    if troposphere is False:
        return 0.0
    if troposphere != 'model':
        raise ValueError("troposphere must be 'model', 'auto' or False for raw data, which states no delay of its "
                         f"own, not {troposphere!r}")
    td = troposphere_delay(tx, rcv, srp)
    notes.append(f'modeled troposphere delay removed ({td.mean() * C / 2:.2f} m one way at the reference points, '
                 "standard atmosphere; form_cphd and backproject(troposphere=) take each pixel's own)")
    return td


def _troposphere_offset(trop, tx, points, rcv=None, chunk=1 << 16):
    """For points [..., 3] in the frame of a raw reader's positions tx [P, 3] (and rcv): the one-way range (m) by
    which each point's own troposphere delay exceeds the one the reader removed from its pulses, and the unit line
    of sight [..., 3] from the antenna to it. trop: the reader's meta['troposphere'] (dict(delay [P], two-way
    seconds removed from each pulse at its reference point; origin [3] and R [3, 3], local = (ecf - origin) @ R.T)).
    The delay is troposphere_delay's at the point (its latitude and height) from the antenna at the pulse nearest it
    along the track (a point's delay changes by about a millimeter over its aperture). An echo of the point arrives
    that much later than the reader's removal leaves it, so the point is imaged where its range from every pulse is
    that much longer: _troposphere_points moves it so, by the offset along the line of sight (exact to second order
    in the aperture's angle, under a micrometer here). points may be a CuPy array: the same in float64 on the GPU,
    the results CuPy arrays. -> (offset [...] m, los [..., 3])."""
    tx = np.asarray(tx, np.float64)
    P = len(tx)
    rx = tx if rcv is None else np.asarray(rcv, np.float64)
    delay = np.broadcast_to(np.asarray(trop['delay'], np.float64), (P,))
    R, o = np.asarray(trop['R'], np.float64), np.asarray(trop['origin'], np.float64)
    # the pulse nearest each point along the track: its place along the line from the first to the last pulse,
    # read on up to 257 pulses (a point's delay changes little over tens of kilometers of track)
    k = np.unique(np.linspace(0, P - 1, min(P, 257)).astype(np.int64))
    d = tx[k[-1]] - tx[k[0]]
    nd = float(np.linalg.norm(d))
    d = d / nd if nd > 0 else np.array([1.0, 0.0, 0.0])
    s = (tx[k] - tx[k[0]]) @ d
    mono = len(k) > 1 and np.all(np.diff(s) > 0)
    if type(points).__module__.split('.')[0] == 'cupy':
        import cupy as cp
        pts = cp.asarray(points, cp.float64)
        shape = pts.shape[:-1]
        x = pts.reshape(-1, 3)
        tk, rk, dk = (cp.asarray(a[k]) for a in (tx, rx, delay))
        j = (cp.rint(cp.interp((x - tk[0]) @ cp.asarray(d), cp.asarray(s), cp.arange(len(k), dtype=cp.float64))).astype(cp.int64)
             if mono else cp.zeros(len(x), cp.int64))
        Rd, od = cp.asarray(R), cp.asarray(o)
        td = _troposphere_delay(tk[j] @ Rd + od, rk[j] @ Rd + od, x @ Rd + od, cp)
        w = x - tk[j]
        return (0.5 * C * (td - dk[j])).reshape(shape), (w / cp.linalg.norm(w, axis=1, keepdims=True)).reshape(shape + (3,))
    pts = np.asarray(points, np.float64)
    shape = pts.shape[:-1]
    pts = pts.reshape(-1, 3)
    off = np.empty(len(pts))
    los = np.empty_like(pts)

    def one(a):
        x = pts[a:a + chunk]
        if mono:
            j = np.rint(np.interp((x - tx[k[0]]) @ d, s, np.arange(len(k), dtype=np.float64))).astype(np.int64)
        else:
            j = np.zeros(len(x), np.int64)
        kk = k[j]
        td = _troposphere_delay(tx[kk] @ R + o, rx[kk] @ R + o, x @ R + o)
        off[a:a + chunk] = 0.5 * C * (td - delay[kk])
        w = x - tx[kk]
        los[a:a + chunk] = w / np.linalg.norm(w, axis=1, keepdims=True)
    starts = list(range(0, len(pts), chunk))
    if len(starts) > 1:                         # chunks side by side on the process's threads (NumPy releases the GIL)
        from concurrent.futures import ThreadPoolExecutor
        from .exact import _threads
        with ThreadPoolExecutor(max(1, min(len(starts), _threads()))) as pool:
            list(pool.map(one, starts))
    else:
        for a in starts:
            one(a)
    return off.reshape(shape), los.reshape(shape + (3,))


def _troposphere_blocks(trop, tx, cen, d, rcv=None, step=10.0):
    """_troposphere_points for points in blocks (fastsar.bp's: centers cen [nb, 3] float64, each point's offset from
    its center d [nb, B, 3] float32), at a 64th of its cost: the offset and line of sight at each center, and the
    offset's gradient there (differences over `step` m along each axis), so that each point moves by the center's
    offset plus the gradient's part along its own offset, along the center's line of sight (within a block of a few
    hundred meters the offset is linear to a fraction of a millimeter, mostly in height, and the line of sight turns by
    a ten-thousandth of a radian). The arrays may live on a device: cen and d CuPy arrays (backproject's 'cuda':
    everything on the GPU, the centers' terms in float64), or cen NumPy and d a JAX array ('jax': the centers' terms
    on the host in float64, JAX's default being float32, and the points' term on the device). -> (cen, d) moved,
    each in its own array module."""
    mod = lambda a: type(a).__module__.split('.')[0]
    if mod(cen) == 'cupy':
        import cupy as xc
    else:
        xc = np
        cen = np.asarray(cen, np.float64)
    off, los = _troposphere_offset(trop, tx, cen, rcv)
    g = xc.stack([(_troposphere_offset(trop, tx, cen + step * xc.asarray(e), rcv)[0] - off) / step for e in np.eye(3)], -1)
    if mod(d) in ('jax', 'jaxlib'):
        import jax.numpy as xd
        g32, l32 = xd.asarray(g, xd.float32), xd.asarray(los, xd.float32)
    else:
        xd = xc
        d = xd.array(d, xd.float32)
        g32, l32 = g.astype(xd.float32), los.astype(xd.float32)
    # the change across a block, where it moves a point by more than a tenth of a millimeter (a flat grid's blocks
    # tens of meters across do not; points on terrain do, 0.3 mm per meter of height)
    if float(xc.abs(g).sum(1).max()) * float(xd.abs(d).max()) > 1e-4:
        dd = xd.einsum('nbk,nk->nb', d, g32)
        if xd is np or mod(d) == 'cupy':
            for k in range(3):
                d[..., k] += dd * l32[:, None, k]
        else:
            d = d + dd[..., None] * l32[:, None, :]
    return cen + off[:, None] * los, d


def _troposphere_points(trop, tx, points, rcv=None):
    """points [..., 3] each moved by its troposphere offset along its line of sight (_troposphere_offset): where
    fastsar.backproject evaluates the image of the point, so that the point is formed with its own delay removed
    (the reader having removed the delay at its pulses' reference points). None: the points as given."""
    if trop is None:
        return np.asarray(points, np.float64)
    off, los = _troposphere_offset(trop, tx, points, rcv)
    return np.asarray(points, np.float64) + off[..., None] * los


NISAR_RANGE_DELAY = {'A': 57.125, 'B': 19.65}
# m, JPL's common delay for L-band frequencies A and B as read_nisar subtracts it: the commonDelay of the calibration
# metadata of RSLC and GCOV products with the sign reversed (the products record the correction added to the ranges).
# A calibration JPL revises: products processed in August 2026 carry 53.24 m for frequency A, those processed from
# September 2026 carry 57.125 m. nisar_product(path) reads the values of any RSLC or GCOV file.


def nisar_product(path):
    """Ancillary data of a NISAR level 1 or 2 product (RSLC, GSLC, GCOV; HDF5) for read_nisar: dict(orbit=(time [n],
    position [n, 3], velocity [n, 3]) (ECF, m, m/s), epoch (the times' reference, 'YYYY-MM-DDThh:mm:ss'), orbit_type
    ('MOE', 'POE', ...), range_delay ({'A': m, 'B': m}, JPL's common delay per frequency as read_nisar subtracts it),
    product ('RSLC', ...), doppler ({'A': (time [nt] (s since doppler_epoch), slant range [nr] (m), centroid [nt, nr]
    (Hz)), ...}: the Doppler centroid JPL processed each frequency about, from the pointing and the antenna's
    boresight; empty for a product without it), doppler_epoch). The products carry JPL's medium or precise orbit
    where an L0B carries a forecast, and the delay calibration of their processing date. Needs h5py."""
    from . import _deps
    h5py = _deps.require('h5py')
    with h5py.File(path, 'r') as f:
        prods = [k for k in f['science/LSAR'] if k != 'identification' and 'metadata' in f['science/LSAR'][k]]
        if not prods:
            raise ValueError(f'{path}: no NISAR product with metadata under science/LSAR')
        m = f['science/LSAR'][prods[0]]['metadata']
        orb = m['orbit']
        out = dict(orbit=(orb['time'][()].astype(np.float64), orb['position'][()].astype(np.float64), orb['velocity'][()].astype(np.float64)),
                   epoch=_units_epoch(orb['time']), orbit_type=orbit_type(orb), range_delay={}, product=prods[0])
        cal = m.get('calibrationInformation')
        if cal is not None:
            for k in cal:
                if k.startswith('frequency') and 'commonDelay' in cal[k]:
                    out['range_delay'][k[-1]] = -float(cal[k]['commonDelay'][()])
        out['doppler'] = {}
        par = m.get('processingInformation/parameters')
        if par is not None:
            for k in par:
                g = par[k]
                if k.startswith('frequency') and isinstance(g, h5py.Group) and 'dopplerCentroid' in g:
                    t = g['zeroDopplerTime'] if 'zeroDopplerTime' in g else par['zeroDopplerTime']
                    r = g['slantRange'] if 'slantRange' in g else par['slantRange']
                    out['doppler'][k[-1]] = (t[()].astype(np.float64), r[()].astype(np.float64),
                                             g['dopplerCentroid'][()].astype(np.float64))
                    out['doppler_epoch'] = _units_epoch(t)
    return out


def _units_epoch(ds):
    """The epoch of an HDF5 time dataset whose units attribute reads 'seconds since <epoch>'."""
    u = ds.attrs.get('units', b'')
    u = u.decode() if isinstance(u, bytes) else str(u)
    return u.replace('seconds since', '').strip()


def _epoch_offset(a, b):
    """Seconds from epoch b to epoch a (ISO date-times): times counted since a, plus the offset, count since b."""
    a, b = (s.strip().rstrip('Z').replace(' ', 'T') for s in (a, b))
    if a == b:
        return 0.0
    try:
        return float((np.datetime64(a, 'ns') - np.datetime64(b, 'ns')) / np.timedelta64(1, 's'))
    except ValueError as e:
        raise ValueError(f'cannot relate the epochs {a!r} and {b!r}: {e}') from None


def _orbit_given(orbit, epoch):
    """read_nisar's orbit argument -> (time, position, velocity, epoch, orbit type, source)."""
    if isinstance(orbit, (str, bytes)) or hasattr(orbit, '__fspath__'):
        prod = nisar_product(orbit)
        t, p, v = prod['orbit']
        return t, p, v, prod['epoch'], prod['orbit_type'], f'the {prod["product"]} file'
    parts = list(orbit)
    if len(parts) not in (3, 4):
        raise ValueError('orbit must be the path of an RSLC or GCOV product or (time, position, velocity[, epoch])')
    t, p, v = (np.asarray(a, np.float64) for a in parts[:3])
    if t.ndim != 1 or p.shape != (len(t), 3) or v.shape != (len(t), 3):
        raise ValueError(f'orbit arrays of shapes {t.shape}, {p.shape}, {v.shape}: need [n], [n, 3], [n, 3]')
    return t, p, v, (str(parts[3]) if len(parts) == 4 else epoch), 'given', 'the orbit argument'


def read_nisar(path, *, frequency=None, polarization=None, meta=False, height=None, band_margin=1.0, block=1024, range_delay=None,
               troposphere='model', orbit=None, reference_range=None, doppler='auto'):
    """A NISAR L0B RRSD granule (HDF5) as read_cphd returns a CPHD: dict(S, ant, fmin, df) with the raw echoes of one
    frequency ('A' or 'B', default the file's first) and polarization ('HH', 'HV', 'VH', 'VV', default the file's first
    co-polarized one, HH or VV, else its first)
    range compressed with the file's chirp replica and taken to the frequency domain (fastsar.raw), compensated to
    each pulse's ground point at mid swath at the given height above the ellipsoid (default 0) in the center of the
    beam (a moving scene reference point, so the collection forms with form_cphd's moving mode, which centers each
    pixel's processed band on it), the antenna positions interpolated
    from the file's orbit state vectors at the transmit times (Hermite). band_margin: the fraction of the range
    bandwidth kept around the carrier (1.0: the chirp's band). With meta=True also the dict read_cphd gives, plus
    image_area (the swath's corners, local frame) and refpt. Transmit gaps (the file's valid-sample intervals) are
    zeroed; the per-receiver calibration (caltone, attenuation, TRM phases) is not applied. range_delay: the
    instrument's range delay in meters, subtracted from the file's slant ranges as JPL's processors subtract their
    calibrated common delay: a number, the path of an RSLC or GCOV product to take the value from (nisar_product),
    or by default NISAR_RANGE_DELAY for the frequency (57.125 m for A); 0 removes none. troposphere: 'model' (the
    default, as JPL's processor) removes the standard atmosphere's delay (troposphere_delay) at the reference points,
    and the formers each pixel's own (meta['troposphere']); False keeps it.
    orbit: state vectors in place of the L0B's, which are a forecast (10 m off radially on a September 2026 pass):
    the path of an RSLC or GCOV product of the pass (JPL's medium or precise orbit), or (time, position, velocity[,
    epoch]) in ECF with the times in seconds since the epoch ('YYYY-MM-DDThh:mm:ss', default the L0B's).
    reference_range: the slant range (m) of the reference points, default mid swath; the receiver
    positions are taken at the reference points' echo times, which displaces targets along track by v (r -
    reference) / c, 2.5 m per 100 km of range from the reference (backproject(receive=) and form_cphd take each
    pixel's own). doppler: the beam center's Doppler frequency (Hz), toward which the reference points are placed.
    NISAR's beam is not steered to zero Doppler: in 2026 it led it by about 1 kHz (JPL's RSLCs give 940 to 980 Hz at
    Rosamond, half the PRF), and a band centered on zero Doppler took the side of the beam, 5 dB down. 'auto' (the
    default) estimates it from the echoes (raw.doppler_centroid on up to 24 blocks of 256 pulses; linear in time
    when the read spans 20 s or more), whose dithered pulse timing resolves the PRF's ambiguity; echoes evenly timed
    give it only within the PRF, and the reference points then stay at zero Doppler, with a warning. A number gives
    it in Hz; the path of an RSLC or GCOV product of
    the pass takes JPL's centroid (nisar_product's doppler, at the reference range and each pulse's time); None
    places the reference points at zero Doppler (as before 1.0). Dithered pulse timing (NISAR varies its intervals
    from 423 to 621 us) is resampled onto uniform pulse times for the factorized formers with that centroid taken
    out of the history first (raw.resample_pulses): the history turns from pulse to pulse at the beam's Doppler,
    half the PRF, where the cubic splines of 0.5.0 (kept with doppler=None) lost 6 dB of the reflectors' peak and
    widened them along the track from 5.2 to 8.4 m. Needs h5py (pip install "fastsar[raw]")."""
    from . import _deps, raw
    h5py = _deps.require('h5py')
    f = h5py.File(path, 'r')
    try:
        ident = f['science/LSAR/identification']
        freqs = [x.decode() if isinstance(x, bytes) else str(x) for x in ident['listOfFrequencies'][()]]
        if frequency is None:
            frequency = freqs[0]
        if frequency not in freqs:
            raise ValueError(f'frequency {frequency!r} not in the file ({freqs})')
        sw = f[f'science/LSAR/RRSD/swaths/frequency{frequency}']
        txs = [k for k in sw if k.startswith('tx')]
        pols = []
        for tx in txs:
            for rx in [k for k in sw[tx] if k.startswith('rx')]:
                pols.append((tx[2:] + rx[2:], tx, rx))
        if polarization is None:
            polarization = _default_polarization([p[0] for p in pols])
        match = [p for p in pols if p[0] == polarization.upper()]
        if not match:
            raise ValueError(f'polarization {polarization!r} not in the file ({[p[0] for p in pols]})')
        pol, tx, rx = match[0]
        g, h = sw[tx], sw[tx][rx]
        ds = h[pol]
        P, n = ds.shape
        lut = h['BFPQLUT'][()]
        chirp = g['chirpWaveform'][()]
        sr = g['slantRange'][()].astype(np.float64)
        dr = float(g['slantRangeSpacing'][()])
        fs = C / (2.0 * dr)
        fc = float(g['centerFrequency'][()])
        bw = float(g['rangeBandwidth'][()])
        ut = g['UTCtime'][()].astype(np.float64)
        epoch = g['UTCtime'].attrs.get('units', b'')
        epoch = (epoch.decode() if isinstance(epoch, bytes) else str(epoch)).replace('seconds since ', '')
        bpc = h['basebandPhaseCorrection'][()].astype(np.complex64) if 'basebandPhaseCorrection' in h else None
        nsub = int(g['numberOfSubSwaths'][()]) if 'numberOfSubSwaths' in g else 1
        valid = [g[f'validSamplesSubSwath{k}'][()] for k in range(1, nsub + 1) if f'validSamplesSubSwath{k}' in g]
        orb = f['science/LSAR/RRSD/lowRateTelemetry/orbit']
        ot, op, ov = orb['time'][()].astype(np.float64), orb['position'][()], orb['velocity'][()]
        oepoch, otype, osrc = _units_epoch(orb['time']), orbit_type(orb), 'the file'
        if orbit is not None:
            ot, op, ov, oepoch, otype, osrc = _orbit_given(orbit, oepoch)
        ot = ot + _epoch_offset(oepoch, epoch)
        if ut.min() < ot[0] or ut.max() > ot[-1]:
            raise ValueError(f'the orbit from {osrc} spans {ot[0]:.1f} to {ot[-1]:.1f} s, the pulses {ut.min():.1f} to {ut.max():.1f} s')
        ephem = raw.hermite_orbit(ot, op, ov)
        side = ident['lookDirection'][()]
        side = (side.decode() if isinstance(side, bytes) else str(side)).lower()
        core = ident['granuleId'][()] if 'granuleId' in ident else b''
        core = core.decode() if isinstance(core, bytes) else str(core)
        notes = [f'NISAR L0B frequency {frequency}, {pol}, {P} pulses of {n} samples at {fs / 1e6:.1f} MHz, band '
                 f'{bw / 1e6:.0f} MHz at {fc / 1e9:.4f} GHz, {side}-looking; orbit {otype} with {len(ot)} state vectors'
                 + (f' from {osrc}' if orbit is not None else '')]
        if nsub > 1:
            notes.append(f'{nsub} sub-swaths: samples in the transmit gaps zeroed')
        # the instrument's range delay: the file's slant ranges count from the transmit event; the echo of a point at
        # range r arrives as if from r + delay, and JPL's processors subtract the calibrated delay
        dsrc = ''
        if range_delay is None:
            range_delay = NISAR_RANGE_DELAY.get(frequency, 0.0)
        elif isinstance(range_delay, (str, bytes)) or hasattr(range_delay, '__fspath__'):
            prod = nisar_product(range_delay)
            if frequency not in prod['range_delay']:
                raise ValueError(f'{range_delay}: no common delay for frequency {frequency} in its calibration metadata')
            dsrc, range_delay = f' (the {prod["product"]} file)', prod['range_delay'][frequency]
        range_delay = float(range_delay)
        if range_delay:
            sr = sr - range_delay
            notes.append(f'instrument range delay of {range_delay:.3f} m removed{dsrc}')
        else:
            notes.append('no instrument range delay removed')
        # geometry: transmitter at the pulse time, the beam center's point at mid swath, the receiver at the echo time
        tx_pos, tx_vel = ephem(ut)
        # the last chirp length of the window holds partial correlations: the far edge of the imaged swath is before it
        n_far = max(1, n - len(chirp))
        r_far = sr[n_far - 1]
        r_mid = 0.5 * (sr[0] + r_far) if reference_range is None else float(reference_range)
        if reference_range is not None:
            notes.append(f'reference points at {r_mid / 1e3:.1f} km slant range')
        height = 0.0 if height is None else float(height)
        fdc = _nisar_doppler(doppler, ds, lut, bpc, valid, ut, r_mid, epoch, frequency, notes)
        squint = (C / fc) * fdc / (2.0 * np.linalg.norm(tx_vel, axis=1))
        srp = raw.zero_doppler_points(tx_pos, tx_vel, r_mid, side, height=height, squint=squint)
        rcv_delay = 2.0 * np.linalg.norm(srp - tx_pos, axis=1) / C
        rcv_pos, rcv_vel = ephem(ut + rcv_delay)
        tau_ref = (np.linalg.norm(tx_pos - srp, axis=1) + np.linalg.norm(rcv_pos - srp, axis=1)) / C
        td = _tropo(troposphere, tx_pos, rcv_pos, srp, notes)
        tau0 = np.broadcast_to(2.0 * sr[0] / C - td, (P,))
        prf = float((P - 1) / (ut[-1] - ut[0])) if P > 1 else 0.0
        S = None
        for p0 in range(0, P, block):
            p1 = min(P, p0 + block)
            z = raw.decode_bfpq(ds[p0:p1], lut)
            if bpc is not None:
                z *= bpc[p0:p1, None]
            if valid:
                keep = np.zeros((p1 - p0, n), bool)
                cols = np.arange(n)[None, :]
                for v in valid:
                    a, b = v[p0:p1, 0][:, None], v[p0:p1, 1][:, None]
                    ok = (a < n) & (b <= n) & (a < b)
                    keep |= ok & (cols >= a) & (cols < b)
                z[~keep] = 0
            blk, fmin, df = raw.fx_history(raw.range_compress(z, chirp), fs, fc, tau0[p0:p1], tau_ref[p0:p1], bw, band_margin)
            if S is None:
                S = np.empty((P, blk.shape[1]), np.complex64)
            S[p0:p1] = blk
        # dithered pulse timing (NISAR varies the PRI by a few percent): the factorized former's pulse filters assume
        # pulses evenly spaced, so the referenced history is resampled onto uniform pulse times (cubic splines across
        # pulses, the positions and reference delays with it); exact backprojection needs none of this
        dt = np.diff(ut)
        if dt.size > 1 and np.ptp(dt) > 1e-3 * dt.mean():
            # the history, referenced to a range per pulse, turns at each scatterer's Doppler, about the beam's
            # centroid near half the PRF: the centroid comes out before the resample and goes back after it
            # (raw.resample_pulses); doppler=None keeps 0.5.0's cubic splines
            uu = np.linspace(ut[0], ut[-1], P)
            arrays = (tx_pos, rcv_pos, srp, tau_ref, rcv_vel, rcv_delay, squint) + ((td,) if np.ndim(td) else ())
            S, res = raw.resample_pulses(S, ut, uu, arrays, doppler=None if doppler is None else fdc,
                                         freqs=fmin + df * np.arange(S.shape[1]))
            tx_pos, rcv_pos, srp, tau_ref, rcv_vel, rcv_delay, squint = res[:7]
            if np.ndim(td):
                td = res[7]
            notes.append(f'pulse timing dithered ({dt.min() * 1e6:.0f} to {dt.max() * 1e6:.0f} us): history resampled to uniform pulse times'
                         + (' (cubic splines)' if doppler is None else
                            f' about the Doppler centroid (band-limited weights, {0.8 * prf:.0f} Hz)'))
            ut = uu
            tx_vel = ephem(ut)[1]
        # the swath's corners: near and far range at the beam center on the first and last pulses
        near_far = [raw.zero_doppler_points(tx_pos[[0, -1]], tx_vel[[0, -1]], r, side, height=height, squint=squint[[0, -1]])
                    for r in (sr[0], r_far)]
        corners = np.stack([near_far[0][0], near_far[1][0], near_far[1][1], near_far[0][1]])
        info = dict(tx_time=ut, rcv_time=ut + tau_ref, pulses=(0, P), polarization=pol, channel=f'{frequency}{pol}',
                    channel_index=[p[0] for p in pols].index(pol), mode='STRIPMAP', **_first_pulse(epoch, ut[0]),
                    collector='NISAR', core_name=core, doppler=float(np.mean(fdc)), prf=prf)
        out = _assemble(S, tx_pos, rcv_pos, srp, fmin, df, notes, None, meta, info, receive=(rcv_vel, rcv_delay),
                        troposphere=td)
        if meta:
            col, info = out
            info['image_area'] = (corners - info['origin']) @ info['R'].T
            info['refpt'] = np.zeros(3)
            return col, info
        return out
    finally:
        f.close()


def _nisar_doppler(doppler, ds, lut, bpc, valid, ut, r_mid, epoch, frequency, notes):
    """read_nisar's beam center: the Doppler centroid [P] (Hz) of each pulse, by its doppler= ('auto', a number, an
    RSLC or GCOV path, or None)."""
    from . import raw
    P = len(ut)
    if doppler is None:
        notes.append('reference points at zero Doppler (doppler=None)')
        return np.zeros(P)
    if isinstance(doppler, str) and doppler == 'auto':
        # blocks of 256 pulses spread over the read, every fourth range sample (the transmit gaps zeroed): the
        # correlation of neighbouring pulses, whose dithered intervals resolve the PRF's ambiguity
        n = ds.shape[1]
        L = min(256, P)
        if L < 3:
            notes.append('too few pulses to estimate the Doppler centroid: reference points at zero Doppler')
            return np.zeros(P)
        starts = np.unique(np.linspace(0, P - L, int(np.clip(P // 1024, 1, 24))).astype(np.int64))
        cols = np.arange(0, n, 4)
        cs, dts, tm = [], [], []
        for p0 in starts:
            p1 = int(p0) + L
            z = raw.decode_bfpq(ds[p0:p1][:, ::4], lut)
            if bpc is not None:
                z *= bpc[p0:p1, None]
            if valid:
                keep = np.zeros(z.shape, bool)
                for v in valid:
                    a, b = v[p0:p1, 0][:, None], v[p0:p1, 1][:, None]
                    keep |= (a < n) & (b <= n) & (a < b) & (cols[None, :] >= a) & (cols[None, :] < b)
                z[~keep] = 0
            cs.append(np.einsum('ij,ij->i', z[1:], np.conj(z[:-1])))
            dts.append(np.diff(ut[p0:p1]))
            tm.append(0.5 * (ut[p0] + ut[p1 - 1]))
        f, resolved, err = raw.doppler_centroid(np.concatenate(cs), np.concatenate(dts))
        prf = 1.0 / float(np.mean(np.concatenate(dts)))
        if not resolved:
            # without dither (or with echoes too weak to tell) the centroid is known only within the PRF, and NISAR's
            # lies near half of it, where either choice may take the wrong side of the beam: zero Doppler, as before
            msg = (f'the Doppler centroid of these NISAR echoes is known only within the PRF ({prf:.0f} Hz): '
                   f'{f:.0f} Hz from them, {"evenly timed" if not np.isfinite(err) else f"standard error {err:.0f} Hz"}. NISAR\'s beam led zero '
                   'Doppler by about 1 kHz in 2026, near half the PRF, so the reference points stay at zero Doppler: '
                   "give doppler= in Hz, or the path of the pass's RSLC for JPL's centroid")
            _warnings.warn(msg, _warnings.DataWarning)
            notes.append(msg)
            return np.zeros(P)
        fb = np.array([raw.doppler_centroid(c, d, near=f)[0] for c, d in zip(cs, dts)])
        tm = np.array(tm)
        if len(starts) >= 4 and ut[-1] - ut[0] >= 20.0:
            k = np.polyfit(tm - tm.mean(), fb, 1)
            fdc = np.polyval(k, ut - tm.mean())
            notes.append(f'Doppler centroid from the echoes, {fdc[0]:.0f} to {fdc[-1]:.0f} Hz over the read (linear in time '
                         f'through {len(starts)} blocks of {L} pulses; the PRF ambiguity resolved by the dithered pulse '
                         f'timing, standard error {err:.0f} Hz): reference points at the beam center')
            return fdc
        notes.append(f'Doppler centroid {f:.0f} Hz from the echoes ({len(starts)} blocks of {L} pulses, {fb.min():.0f} to '
                     f'{fb.max():.0f} Hz; the PRF ambiguity resolved by the dithered pulse timing, standard error {err:.0f} '
                     'Hz): reference points at the beam center')
        return np.full(P, f)
    if isinstance(doppler, (str, bytes)) or hasattr(doppler, '__fspath__'):
        prod = nisar_product(doppler)
        lutd = prod.get('doppler', {}).get(frequency)
        if lutd is None:
            raise ValueError(f'{doppler}: no Doppler centroid for frequency {frequency} in the product')
        t, r, D = lutd
        t = t + _epoch_offset(prod['doppler_epoch'], epoch)
        row = np.array([np.interp(r_mid, r, d) for d in D])
        fdc = np.interp(ut, t, row)
        notes.append(f'Doppler centroid {fdc.mean():.0f} Hz from the {prod["product"]} file (JPL\'s, at {r_mid / 1e3:.0f} km): '
                     'reference points at the beam center')
        return fdc
    f = float(doppler)
    if not np.isfinite(f):
        raise ValueError(f"doppler must be 'auto', a frequency in Hz, the path of an RSLC or GCOV product, or None, not {doppler!r}")
    notes.append(f'reference points at the beam center of {f:.0f} Hz')
    return np.full(P, f)


def _palsar_open(path, polarization=None):
    """The leader fields, the image file (a memory map, or bytes from a zip), its descriptor and the polarization of
    an ALOS PALSAR level 1.0 product: a directory or zip holding the LED- and IMG- files, or one IMG- file beside
    its leader."""
    import os
    import zipfile
    from . import raw
    members = {}
    if str(path).lower().endswith('.zip'):
        zf = zipfile.ZipFile(path)
        names = [n for n in zf.namelist() if os.path.basename(n).upper().startswith(('LED-', 'IMG-'))]
        get = lambda n, whole=True: zf.read(n)
    else:
        d = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
        names = [os.path.join(d, n) for n in os.listdir(d) if n.upper().startswith(('LED-', 'IMG-'))]
        get = lambda n, whole=True: open(n, 'rb').read() if whole else np.memmap(n, np.uint8, 'r')
    for n in names:
        members[os.path.basename(n).upper()] = n
    leds = [k for k in members if k.startswith('LED-')]
    imgs = sorted(k for k in members if k.startswith('IMG-'))
    if not os.path.isdir(path) and not str(path).lower().endswith('.zip'):      # one image file: that file
        imgs = [os.path.basename(str(path)).upper()] if os.path.basename(str(path)).upper().startswith('IMG-') else imgs
    if not leds or not imgs:
        raise ValueError(f'no LED- leader and IMG- image file in {path}')
    if polarization is not None:
        want = [k for k in imgs if k.startswith(f'IMG-{polarization.upper()}-')]
        if not want:
            raise ValueError(f'polarization {polarization!r} not in the product ({[k.split("-")[1] for k in imgs]})')
        imgs = want
    pol = _default_polarization([k.split('-')[1] for k in imgs])
    lead = raw.palsar_leader(get(members[leds[0]]))
    own = next(k for k in imgs if k.split('-')[1] == pol)
    data = get(members[own], whole=False)
    hdr = raw.palsar_image_header(bytes(data[:720]))

    def echoes():                                    # the product's first image file, whichever is read: one answer for all of them
        first = min(k for k in members if k.startswith('IMG-') and k.split('-', 2)[2:] == own.split('-', 2)[2:])
        if first == own:
            return data, hdr
        other = get(members[first], whole=False)
        return other, raw.palsar_image_header(bytes(other[:720]))
    lead['chirp_used'], lead['chirp_note'] = raw.palsar_chirp(lead, echoes)
    if hdr['bytes_per_group'] != 2 or hdr['bits_per_sample'] != 8:
        raise ValueError(f"expected 8-bit I and Q samples (2 bytes per pixel), the file has {hdr['bits_per_sample']} bits and "
                         f"{hdr['bytes_per_group']} bytes per pixel")
    return lead, data, hdr, pol


def _palsar_fields(data, hdr):
    """The prefix fields of every line of a PALSAR level 1.0 image file (raw.palsar_lines without the samples)."""
    from . import raw
    P = hdr['records']
    parts = [raw.palsar_lines(data, hdr, p0, min(P, p0 + 4096), samples=False)[0] for p0 in range(0, P, 4096)]
    return {k: np.concatenate([f[k] for f in parts]) for k in parts[0]}


class _PalsarScene:
    """A PALSAR level 1.0 product opened once: its leader, image file (a memory map, or the bytes of a zip's
    member), descriptor, polarization and the prefix fields of every line, for reading its bursts one after another
    (form_scansar) without parsing the file again for each."""

    def __init__(self, path, polarization=None):
        import threading

        from . import raw
        self.path, self.warned, self.tally, self.lock = path, False, {}, threading.Lock()
        self.told = False                                           # (of a chirp rate that is not the stated one)
        self.lead, self.data, self.hdr, self.pol = _palsar_open(path, polarization)
        self.fields = _palsar_fields(self.data, self.hdr)
        self.scansar = bool(np.ptp(self.fields['scan']) > 0)
        self.table = raw.palsar_burst_table(self.fields) if self.scansar else []
        self.times, self.time_note = raw.palsar_line_times(self.fields, self.lead['sv_day'])
        # samples of filling at the end of each line, which is no echo: told from the whole product, so that a part of it (a block)
        # is read as the whole is. A ScanSAR line holds its own pixels alone
        self.filling = 0 if self.scansar else raw.palsar_filling(self.data, self.hdr, int(self.fields['pixels'].min()))


def palsar_bursts(path, polarization=None):
    """The bursts of an ALOS PALSAR ScanSAR (WB1, WB2) level 1.0 product, in the order of the file: a list of dicts
    with index (the number read_palsar's burst= takes), beam (the scan number, 1 the nearest), first and lines (the
    burst's lines in the image file), valid ((first, last + 1): the lines that hold echoes of the burst's own
    pulses), rank, prf (Hz), samples, slant_range (m, to the first sample) and time (s of the day of the leader's
    platform position record, of the first valid line's pulse). An empty list for a stripmap product."""
    return _palsar_burst_list(_PalsarScene(path, polarization))


def _palsar_burst_list(scene):
    out = []
    for b in scene.table:
        k = min(b['valid'][0], b['first'] + b['lines'] - 1)
        out.append(dict(b, time=float(scene.times[k] - 2.0 * b['slant_range'] / C + 1.0 / b['prf'])))
    return out


def read_palsar(path, *, polarization=None, meta=False, height=None, band_margin=1.0, block=512, troposphere='model', reference_range=None,
                burst=None, carrier_notch=False):
    """An ALOS PALSAR level 1.0 product (raw signal data in CEOS format: a directory or zip holding the LED- leader
    and IMG- image files, or one IMG- file beside its leader) as read_cphd returns a CPHD: the 8-bit I and Q samples
    of one polarization (default the first co-polarized image file, HH or VV, else the first), DC bias removed, range
    compressed with a linear FM replica
    built from the leader's chirp rate and pulse length (a quad-pol product states the rate of another pulse: raw.palsar_chirp
    then takes the one its echoes have, with a DataWarning), taken to the frequency domain over the chirp's band
    (fastsar.raw) and compensated to each pulse's zero-Doppler ground point at mid swath at the given height
    (default the leader's terrain height); the antenna positions interpolated (Hermite) from the leader's
    platform position record at each line's time.
    carrier_notch: interference on the ground can put a band of noise at the carrier into a scene's samples, which makes
    weakly scattering ground too bright, above all in HV; a DataWarning says so where it stands over the echoes.
    True sets the frequencies within raw.PALSAR_NOTCH (0.15 MHz) of the carrier to zero in every pulse, 2% of a 14 MHz
    band; the nearest sidelobes of bright points then rise by about 2.5 dB, their peaks fall by up to 0.3 dB and ground
    without interference by 0.2 dB. False (default) keeps the samples.
    Stripmap (FBS, FBD) products read whole. A ScanSAR product (WB1, WB2: the lines of three to five beams in
    bursts, each beam with its own PRF, window and sample count) reads one burst at a time: burst= the index of
    palsar_bursts' list. The burst's collection holds the echoes of its own pulses (the first `rank` lines of a
    burst are echoes of the previous beam's pulses and are left out), its scene reference point barely moves, and
    fastsar.backproject forms it on any points with meta's tx, rcv and ref; meta['burst'] is the burst's entry
    of palsar_bursts and meta['mode'] 'SCANSAR'. fastsar.form_scansar forms and mosaics all bursts.
    Format: JAXA, ALOS/PALSAR Level 1.0 product format description (signal data record: the scan number of a
    ScanSAR line in bytes 61 to 64, its pixel count in bytes 25 to 28, PRF in bytes 57 to 60, slant range to the
    first sample in bytes 117 to 120, in whole meters, and the data window position in bytes 121 to 124, in whole
    nanoseconds, from which the first sample's range is taken: raw.palsar_first_range); JAXA EORC, ALOS/PALSAR
    Level 1.1/1.5 product format description
    (NEB-070062B) for the leader records shared with the processed products."""
    return _read_palsar(_PalsarScene(path, polarization), meta=meta, height=height, band_margin=band_margin, block=block,
                        troposphere=troposphere, reference_range=reference_range, burst=burst, carrier_notch=carrier_notch)


def _read_palsar(scene, meta=False, height=None, band_margin=1.0, block=512, troposphere='model', reference_range=None, burst=None,
                 carrier_notch=False):
    """read_palsar on a product opened once (_PalsarScene)."""
    from . import raw
    from .api import _check_flag
    carrier_notch = _check_flag('carrier_notch', carrier_notch, 'the band about the carrier cut out', 'the samples as they are')
    path, lead, data, hdr, pol = scene.path, scene.lead, scene.data, scene.hdr, scene.pol
    P, n = hdr['records'], hdr['samples']
    fs, fc = lead['sampling_rate'], C / lead['wavelength']
    T = lead['pulse_length']
    k = -lead['chirp_used']                          # PALSAR's chirp sweeps downward; the leader gives the rate's magnitude
    bw = abs(k) * T
    L = int(round(T * fs))
    u = (np.arange(L) - 0.5 * (L - 1)) / fs
    chirp = np.exp(1j * np.pi * k * u ** 2).astype(np.complex64)
    dr = C / (2.0 * fs)
    orbit = raw.hermite_orbit(lead['sv_time'], lead['sv_pos'], lead['sv_vel'])
    y, mo, d = lead['sv_day']
    # the geometry fields of every line first (small), the samples in blocks
    fields = scene.fields
    scansar = scene.scansar
    lo, hi, entry = 0, P, None
    if scansar:
        table = scene.table
        if burst is None:
            raise ValueError(f'{path}: a ScanSAR product ({len(table)} bursts of {len(set(b["beam"] for b in table))} beams): read one '
                             'burst with burst= (io.palsar_bursts lists them), or form the scene with fastsar.form_scansar')
        if not -len(table) <= int(burst) < len(table):
            raise ValueError(f'burst={burst!r}: the product has {len(table)} bursts')
        entry = dict(table[int(burst)], bursts=len(table))
        lo, hi = entry['valid']
        n = entry['samples']
        if hi - lo < 2:
            raise ValueError(f'burst {entry["index"]} has {hi - lo} lines after the {entry["rank"]} that echo the previous beam')
    elif burst is not None:
        raise ValueError(f'burst={burst!r}: {path} is not a ScanSAR product')
    ut, notes_time = scene.times, scene.time_note
    fields = {k_: v[lo:hi] for k_, v in fields.items()}
    ut, P = ut[lo:hi], hi - lo
    sr0 = fields['first_range']                      # from the window position (raw.palsar_first_range), not whole meters
    # the echo a line records is of the pulse sent one window delay (2 r0 / c, about 12 PRIs) before the line's
    # time, less one PRI: the time (the 1PPS microsecond counter 'to this PRI') falls a pulse interval after the
    # pulse it is counted from. Without the interval, the thirteen Rosamond reflectors facing an ascending FBD pass
    # of 2010 lay 3.01 m behind their surveyed positions along the track (spread 0.06 m); with it, 0.13 m ahead
    ut = ut - 2.0 * sr0 / C + 1.0 / fields['prf']
    height = float(lead['terrain_height'] if height is None else height)
    notes = [f'ALOS PALSAR level 1.0 {lead["scene_id"]}, {pol}, {P} lines of {n} samples at {fs / 1e6:.0f} MHz, chirp '
             f'{bw / 1e6:.0f} MHz over {T * 1e6:.0f} us, wavelength {lead["wavelength"]:.4f} m; orbit {len(lead["sv_time"])} '
             f'state vectors ({lead["sv_frame"].split()[0] if lead["sv_frame"] else "?"})']
    if entry is not None:
        notes.append(f'ScanSAR burst {entry["index"]} of {entry["bursts"]}, beam {entry["beam"]}: lines {lo} to {hi - 1} at '
                     f'{entry["prf"]:.1f} Hz, after {entry["rank"]} lines that echo the previous beam')
    notes.append(notes_time)
    if lead['chirp_note']:
        notes.append(lead['chirp_note'])
        with scene.lock:                                    # once a product, not at every burst form_scansar reads
            first_time, scene.told = not scene.told, True
        if first_time:
            _warnings.warn(lead['chirp_note'], _warnings.DataWarning)
    if np.ptp(fields['prf']) > 1e-3:
        notes.append(f'PRF changes within the scene ({fields["prf"].min():.1f} to {fields["prf"].max():.1f} Hz)')
    tx_pos, tx_vel = orbit(ut)
    n_far = max(1, n - L)
    r_mid = sr0 + 0.5 * n_far * dr if reference_range is None else float(reference_range)
    if reference_range is not None:
        notes.append(f'zero-Doppler reference points at {r_mid / 1e3:.1f} km slant range')
    srp = raw.zero_doppler_points(tx_pos, tx_vel, r_mid, 'right', height=height)
    rcv_delay = 2.0 * np.linalg.norm(srp - tx_pos, axis=1) / C
    rcv_pos, rcv_vel = orbit(ut + rcv_delay)
    tau_ref = (np.linalg.norm(tx_pos - srp, axis=1) + np.linalg.norm(rcv_pos - srp, axis=1)) / C
    td = _tropo(troposphere, tx_pos, rcv_pos, srp, notes)
    tau0 = 2.0 * sr0 / C - td
    bias = complex(lead['dc_bias_i'] or 0.0, lead['dc_bias_q'] or 0.0)
    S = cut = None
    power = 0.0                                      # over frequency, of every seventh pulse
    for p0 in range(0, P, block):
        p1 = min(P, p0 + block)
        _, z = raw.palsar_lines(data, hdr, lo + p0, lo + p1)
        z = z[:, :n]                                    # a ScanSAR line: its own pixels, not the record's fill
        # past the count of pixels each line states, PALSAR's stripmap lines hold a few more of echo and then filling, I = Q = 0, which
        # is no echo (with the bias taken off it would be a step at the end of every line)
        tail = z[:, n - scene.filling:]
        fill = np.logical_and.accumulate(tail[:, ::-1] == 0, axis=1)[:, ::-1]
        if bias == 0:
            z -= z.mean()                               # no bias in the leader: the block's own mean
        else:
            z -= np.complex64(bias)
        tail[fill] = 0
        blk, fmin, df = raw.fx_history(raw.range_compress(z, chirp), fs, fc, tau0[p0:p1], tau_ref[p0:p1], bw, band_margin)
        if cut is None:                                 # the same columns in every block: from the grid, not from the samples
            cut = np.abs(fmin + df * np.arange(blk.shape[1]) - fc) < raw.PALSAR_NOTCH
        if carrier_notch:
            blk[:, cut] = 0
        else:
            power = power + np.sum(np.abs(blk[-(lo + p0) % 7::7]) ** 2, axis=0, dtype=np.float64)
        if S is None:
            S = np.empty((P, blk.shape[1]), np.complex64)
        S[p0:p1] = blk
    if carrier_notch:
        notes.append(f'the band within {raw.PALSAR_NOTCH / 1e6:.2f} MHz of the carrier set to zero (carrier_notch=True)')
    else:
        beam = entry['beam'] if entry else 0                # (a beam's bursts add up over form_scansar's reads)
        with scene.lock:                                    # (its reads run ahead in several threads)
            power, seen = scene.tally[beam] = tuple(np.add(a, b) for a, b in zip(scene.tally.get(beam, (0.0, 0)), (power, P)))
        height_db, stands = raw.palsar_hump(power, fmin + df * np.arange(S.shape[1]) - fc, bw)
        stands = stands and seen >= 200                     # (fewer pulses of a few bright points are uneven by themselves)
    if not carrier_notch and stands:
        msg = (f'{lead["scene_id"]}, {pol}: a band of noise stands {height_db:.0f} dB over the echoes\' spectrum at '
               'the carrier, as interference from the ground does, and makes weakly scattering ground too bright. '
               'carrier_notch=True cuts it out: reader_options=dict(carrier_notch=True) in form_cphd and process_cphd, '
               'carrier_notch=True in form_scansar and io.read_palsar')
        notes.append(msg)
        with scene.lock:                                    # once a product, not at every burst form_scansar reads
            first_time, scene.warned = not scene.warned, True
        if first_time:
            _warnings.warn(msg, _warnings.DataWarning)
    near_far = [raw.zero_doppler_points(tx_pos[[0, -1]], tx_vel[[0, -1]], r, 'right', height=height)
                for r in (sr0[[0, -1]], sr0[[0, -1]] + n_far * dr)]
    corners = np.stack([near_far[0][0], near_far[1][0], near_far[1][1], near_far[0][1]])
    info = dict(tx_time=ut, rcv_time=ut + tau_ref, pulses=(lo, hi), polarization=pol, channel=pol, channel_index=0,
                mode='SCANSAR' if scansar else 'STRIPMAP', **_first_pulse(f'{y:04d}-{mo:02d}-{d:02d}', ut[0]),
                collector=lead['mission'] or 'ALOS', core_name=lead['scene_id'])
    if entry is not None:
        info.update(burst=entry, slant_range=(float(sr0[0]), float(sr0[0] + n_far * dr)), tx_velocity=None)
    out = _assemble(S, tx_pos, rcv_pos, srp, fmin, df, notes, None, meta, info, receive=(rcv_vel, rcv_delay),
                    troposphere=td)
    if meta:
        col, info = out
        info['image_area'] = (corners - info['origin']) @ info['R'].T
        info['refpt'] = np.zeros(3)
        if entry is not None:
            info['tx_velocity'] = tx_vel @ info['R'].T
        return col, info
    return out


def _ceos_pair(path, leader, data):
    """The leader (bytes) and the data file (a memory map, or bytes from a zip) of a CEOS raw product: a directory
    or zip holding them, or the data file with its leader beside it. leader, data: the name patterns (lower case
    prefixes and suffixes) that tell the two apart. -> leader bytes, data, data file name."""
    import os
    import zipfile

    def is_(name, pats):
        b = os.path.basename(name).lower()
        return any(b.startswith(q[:-1]) if q.endswith('*') else b.endswith(q[1:]) for q in pats)
    s = str(path)
    if s.lower().endswith('.zip'):
        zf = zipfile.ZipFile(s)
        names = zf.namelist()
        leds, dats = [n for n in names if is_(n, leader)], [n for n in names if is_(n, data)]
        if not leds or not dats:
            raise ValueError(f'no leader and data file in {path}')
        dat = max(dats, key=lambda n: zf.getinfo(n).file_size)
        return zf.read(sorted(leds)[0]), zf.read(dat), os.path.basename(dat)
    if os.path.isdir(s):
        names = [os.path.join(s, n) for n in sorted(os.listdir(s))]
        leds, dats = [n for n in names if is_(n, leader)], [n for n in names if is_(n, data)]
        if not leds or not dats:
            raise ValueError(f'no leader and data file in {path}')
        dat = max(dats, key=os.path.getsize)
    else:
        dat = s
        d, b = os.path.dirname(os.path.abspath(s)), os.path.basename(s)
        stem = b.rsplit('.', 1)[0]
        cands = [os.path.join(d, stem + e) for e in ('.ldr', '.LDR', '.L')] + [os.path.join(d, b.replace('DAT', 'LEA').replace('dat', 'lea'))]
        leds = [c for c in cands if os.path.exists(c) and os.path.abspath(c) != os.path.abspath(s)]
        if not leds:
            leds = [os.path.join(d, n) for n in sorted(os.listdir(d)) if is_(n, leader)]
        if not leds:
            raise ValueError(f'no leader file beside {path}')
    # the leader of the data file's own name when a directory holds several products
    stem = os.path.basename(dat).rsplit('.', 1)[0].lower()
    own = [n for n in leds if os.path.basename(n).lower().startswith(stem)]
    return open((own or leds)[0], 'rb').read(), np.memmap(dat, np.uint8, 'r'), os.path.basename(dat)


_CEOS_LEADERS = ('lea*', '*.ldr', 'led-*')
_CEOS_DATA = ('dat*', '*.raw', '*.dat')


def _ers_gyroless(lead):
    """True for ERS-2 data from the start of its mono-gyro piloting (2000-02-11) on: from then on (zero-gyro mode from
    June 2001) its yaw was held less tightly and its Doppler centroid can lie several PRFs from zero (ESA reports 90% of
    the zero-gyro centroids within +-4.5 kHz, ERS's PRF being 1.68 kHz)."""
    mission = str(lead.get('mission', '')).upper().replace('-', '').replace(' ', '')
    day = lead.get('sv_day')
    return mission.startswith('ERS2') and day is not None and tuple(int(v) for v in day) >= (2000, 2, 11)


def read_ers(path, *, meta=False, height=None, band_margin=1.0, block=1024, troposphere='model', reference_range=None, pulses=None,
             range_delay=None, time_bias=0.0, doppler='auto', orbit=None, chirp_rate=None):
    """An ERS-1 or ERS-2 SAR raw product in CEOS format (the data file and its leader: ESA's DAT_01.001 and
    LEA_01.001, or the .raw and .ldr files of ASF's level 0 frames; a directory or zip holding them, or the data
    file) as read_cphd returns a CPHD: the 5-bit I and Q samples with their mean removed, range compressed with a
    linear FM replica (chirp_rate: Hz/s, default ERS_CHIRP_RATE, 4.18988e11, whatever the leader annotates: on
    seven ERS-2 frames, ESA's of 1999 and ASF's of 2008 to 2011, isolated points come out 4 to 9% narrower in range
    and 0.1 to 0.4 dB brighter with it than with the 4.17788e11 of ESA's leaders, which ASF's leave out; the
    leader's pulse length), taken to the frequency domain over the chirp's band and compensated to a ground point
    per pulse at mid swath, at the given height above the ellipsoid (default 0); the antenna positions interpolated
    (Hermite) from the five state vectors of the leader's platform position record, or, where the leader holds one
    vector (CCRS's products: at the ascending node, 40 minutes before the frame), integrated from it under the
    Earth's central gravity and J2 (raw.propagate_orbit). The file's record layout is read from its descriptor and
    records (raw.ers_layout): ESA's and ASF's 11,644-byte records and CCRS's 12,060-byte ones.
    Each line's auxiliary bytes give the image format counter, the sampling window start time and pulse repetition
    interval codes (units of four samples, 210.94 ns) and the on-board time counter (1/256 s). The lines go onto the
    uniform pulse train the format counter numbers, lines the file lacks left zero (missing lines), each placed by
    its window start in a window from the earliest start (sampling window changes); the echo of a line is of the
    pulse sent nine intervals before it, so its first sample lies 9 PRI + start - range_delay after the pulse
    (range_delay: the instrument's electronic delay in s, default 6.622e-6, Mohr and Madsen 2001). The first line's
    time is the latest that no line's counter contradicts, converted to UTC by the leader's satellite clock pair.
    It is the time the line's window was sampled, so its pulse left one echo delay (5.5 ms) earlier: with this the
    middle of the first echo's travel falls on the zero-Doppler time of the first line that ESA's leader gives, to
    0.1 ms on a 1999 scene. time_bias (s) is added to the times.
    doppler: the beam center's Doppler frequency in Hz, toward which the reference points are placed (form_cphd
    takes each pulse's reference point for its beam center): 'auto' estimates it within half a PRF of zero from the
    echoes (pulse-pair phase), which holds for the yaw-steered years; ERS-2 from February 2000 (mono-gyro, then
    zero-gyro piloting) flew with larger centroids, often more than half a PRF from zero, whose PRF ambiguity the caller
    must give (a number in Hz): 'auto' on such data warns. None: zero Doppler.
    pulses: (first, last + 1) of the pulse train to read. orbit: (time, position, velocity) in place of the leader's
    state vectors, times in s of the day of the leader's vectors, ECF m and m/s.
    Format: ESA, ERS SAR.RAW CCT and EXABYTE format specifications, ER-IS-EPO-GS-5902.1, issue 3.0, 1998 (signal
    data record, Table 11; leader, Tables 5 and 7). Timing constants: J. J. Mohr and S. N. Madsen, Geometric
    calibration of ERS satellite SAR images, IEEE TGRS 39(4), 2001."""
    _warnings.experimental('ers')
    from . import raw
    led, data, name = _ceos_pair(path, _CEOS_LEADERS, _CEOS_DATA)
    lead = raw.ers_leader(led)
    if not lead['mission'].upper().startswith('ERS'):
        raise ValueError(f"{path}: the leader's mission is {lead['mission']!r}, not ERS")
    if lead['clock_code'] is None or len(lead['clock_utc']) < 14:
        raise ValueError(f"{path}: the leader's data set summary gives no satellite clock pair (the binary time code, "
                         'bytes 983 to 998, and its UTC, bytes 999 to 1030), which times the lines')
    try:
        lay = raw.ers_layout(data)
    except ValueError as e:
        raise ValueError(f'{path}: {e}') from None
    nrec, n = lay['records'], lay['samples']
    parts = [raw.ers_lines(data, a, min(nrec, a + 8192), samples=False, layout=lay)[0] for a in range(0, nrec, 8192)]
    f = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    fs, fc = lead['sampling_rate'], raw.ERS_CARRIER
    unit = 4.0 / fs
    pri_code = raw.steady_code(f['pri'])
    vals, cnt = np.unique(pri_code, return_counts=True)
    pri = (float(vals[np.argmax(cnt)]) + 2.0) * unit
    swst = raw.steady_code(f['swst'])
    t_line, k = raw.ers_line_times(f['icu'], f['ifc'], pri, lead['clock_code'], raw._utc_seconds(lead['clock_utc'], lead['sv_day']),
                                   lead['clock_step'])
    # the lines in the order of the pulse train: those out of order or repeated left out, and those whose format
    # count agrees with neither neighbour's (corrupt auxiliary data) kept out of the running count
    step = np.diff(k)
    near = (step >= 1) & (step <= 1000)
    sane = (k >= 0) & (k < k[0] + 4 * nrec + 30000) & (np.r_[near, False] | np.r_[False, near])
    keep = np.r_[True, np.diff(np.maximum.accumulate(np.where(sane, k, -1))) > 0] & sane
    echo = ((f['activity'] >> 5) & 0x7) == 0x5                # the activity task of an echo line
    rows, kk = np.nonzero(keep & echo)[0], k[keep & echo]
    if rows.size < 2:
        raise ValueError(f'{path}: {rows.size} echo lines whose format counts run in order')
    P_all = int(kk[-1]) + 1
    lo, hi = (0, P_all) if pulses is None else (max(0, int(pulses[0])), min(P_all, int(pulses[1])))
    sel = (kk >= lo) & (kk < hi)
    rows, kk = rows[sel], kk[sel] - lo
    P = hi - lo
    if P < 2 or rows.size < 2:
        raise ValueError(f'{path}: {rows.size} echo lines in the pulses selected')
    T = lead['pulse_length']
    rate = raw.ERS_CHIRP_RATE if chirp_rate is None else float(chirp_rate)
    bw = abs(rate) * T
    Lc = int(round(T * fs))
    u = (np.arange(Lc) - 0.5 * (Lc - 1)) / fs
    chirp = np.exp(1j * np.pi * rate * u ** 2).astype(np.complex64)
    s_min, s_max = int(swst[rows].min()), int(swst[rows].max())
    shift = 4 * (swst[rows] - s_min)                          # samples by which a line's window starts after the earliest
    n_ext = n + int(shift.max())
    delay = raw.ERS_RANGE_DELAY if range_delay is None else float(range_delay)
    tau0 = raw.ERS_RANK * pri + s_min * unit - delay          # two-way delay of the window's first sample
    dr = C / (2.0 * fs)
    n_far = max(1, n_ext - Lc)
    tau_mid = tau0 + 0.5 * n_far / fs
    # a line is stamped when its window is sampled: its pulse left one echo delay earlier
    tx_time = t_line[0] + (lo + np.arange(P)) * pri - tau0 + float(time_bias)
    orbit_note = None
    if orbit is None:
        ot, op, ov, osrc = lead['sv_time'], lead['sv_pos'], lead['sv_vel'], f'{len(lead["sv_time"])} state vectors of the leader'
        if len(ot) == 1:
            osrc = f'1 state vector of the leader ({ot[0]:.3f} s of the day)'
        t_a, t_b = float(tx_time.min()) - 2.0, float(tx_time.max()) + 2.0
        if len(ot) < 2 or np.diff(ot).max() > 60.0 or t_a < ot[0] - 60.0 or t_b > ot[-1] + 60.0:
            # CCRS's leader: one vector at the ascending node, some 40 minutes before the frame
            tt = np.arange(np.floor(t_a) - 4.0, np.ceil(t_b) + 5.0, 2.0)
            far = float(np.max(np.min(np.abs(tt[:, None] - np.asarray(ot)[None, :]), axis=1)))
            op, ov = raw.propagate_orbit(ot, op, ov, tt)
            ot = tt
            osrc += f', the orbit integrated from it over up to {far:.0f} s (central gravity and J2)'
            if far > 600.0:
                orbit_note = (f"the leader's orbit lies up to {far:.0f} s from the pulses: integrated that far it is only as good as its "
                              'vector, which can be hundreds of meters off (on orbit 23528 of 1999, 420 m along the track and 250 m '
                              'radially against the DEOS precise orbit, and the image 0.7 km from the terrain); give a precise orbit '
                              '(orbit=) where geolocation matters')
                _warnings.warn(orbit_note, _warnings.DataWarning)
    else:
        ot, op, ov = (np.asarray(a, np.float64) for a in orbit)
        osrc = f'{len(ot)} state vectors given'
        if tx_time.min() < ot[0] - 30.0 or tx_time.max() > ot[-1] + 30.0:
            raise ValueError(f'the orbit given spans {ot[0]:.1f} to {ot[-1]:.1f} s of the day, the pulses {tx_time.min():.1f} to {tx_time.max():.1f}')
    ephem = raw.hermite_orbit(ot, op, ov)
    sid = lead['scene_id'].strip(chr(0)).strip()
    notes = [f'{lead["mission"]} SAR raw ({lead["facility"]} {lead["system"]})' + (f' {sid}' if sid else '') + f': {rows.size} lines of {n} '
             f'samples at {fs / 1e6:.3f} MHz, chirp {bw / 1e6:.2f} MHz over {T * 1e6:.2f} us, PRF {1.0 / pri:.3f} Hz; orbit {osrc}'
             + (' (rotated from the inertial frame)' if lead['sv_rotated'] and orbit is None else '')]
    if lead['sv_note'] and orbit is None:
        notes.append(lead['sv_note'])
    if orbit_note:
        notes.append(orbit_note)
    if lead['chirp_rate'] and abs(lead['chirp_rate'] - rate) > 1e6:
        notes.append(f"the leader annotates the chirp at {lead['chirp_rate']:.5e} Hz/s; compressed at {rate:.5e} Hz/s"
                     + (' (the default: ERS echoes compress best near it)' if chirp_rate is None else ''))
    if fs != lead['sampling_rate_leader']:
        notes.append(f"the leader's sampling rate {lead['sampling_rate_leader'] / 1e6:.4f} MHz rounds the instrument's: "
                     f'{fs / 1e6:.6f} MHz used')
    if lay['record'] != 11644 or lay['aux'] != 202:
        notes.append(f"records of {lay['record']} bytes, the auxiliary data at byte {lay['aux'] + 1}, the samples at byte {lay['data'] + 1}")
    if rows.size < P:
        notes.append(f'{P - rows.size} of {P} pulses have no line in the file (missing lines): left zero')
    if nrec - int((keep & echo).sum()):
        notes.append(f'{nrec - int((keep & echo).sum())} lines out of order, repeated, corrupt or not echoes left out')
    if s_max > s_min:
        notes.append(f'sampling window start changes ({s_min} to {s_max}, {(s_max - s_min) * unit * 1e6:.2f} us): lines placed in a window of {n_ext} samples')
    notes.append(f'electronic delay of {delay * 1e6:.3f} us removed; first sample at {tau0 * C / 2:.1f} m')
    height = 0.0 if height is None else float(height)
    tx_pos, tx_vel = ephem(tx_time)
    speed = float(np.linalg.norm(tx_vel, axis=1).mean())
    # the beam center: the Doppler centroid of the echoes, within half a PRF of zero
    if isinstance(doppler, str):
        if doppler != 'auto':
            raise ValueError(f"doppler must be 'auto', a frequency in Hz or None, not {doppler!r}")
        mid = len(rows) // 2
        a_ = max(0, mid - 256)
        _, z = raw.ers_lines(data, int(rows[a_]), int(rows[a_]) + min(512, nrec - int(rows[a_])), layout=lay)
        z = z - z.mean()
        # the correlation of neighbouring pulses (raw.doppler_centroid, as read_nisar's): evenly timed, its phase
        # gives the centroid within half the PRF
        fdc = raw.doppler_centroid(np.einsum('ij,ij->i', z[1:], np.conj(z[:-1])), np.full(len(z) - 1, pri))[0]
        notes.append(f'Doppler centroid {fdc:.0f} Hz from the echoes (within half a PRF of zero): reference points at the beam center')
        if _ers_gyroless(lead):
            msg = (f"ERS-2 was piloted on one gyroscope from February 2000 and without gyroscopes from 2001 (data of "
                   f"{lead['sv_day'][0]:04d}-{lead['sv_day'][1]:02d}-{lead['sv_day'][2]:02d}): its Doppler centroid can lie one or more PRFs ({1.0 / pri:.0f} Hz) from zero, and "
                   f"doppler='auto' finds it only within half a PRF ({fdc:.0f} Hz). At the wrong ambiguity the image forms some "
                   "5.7 km along the track from its place for each PRF, and blurred: give doppler= in Hz with the ambiguity "
                   "resolved")
            _warnings.warn(msg, _warnings.DataWarning)
            notes.append(msg)
    else:
        fdc = 0.0 if doppler is None else float(doppler)
        if fdc:
            notes.append(f'reference points at the beam center of {fdc:.0f} Hz')
    squint = (C / fc) * fdc / (2.0 * speed)
    r_mid = C * tau_mid / 2.0 if reference_range is None else float(reference_range)
    if reference_range is not None:
        notes.append(f'reference points at {r_mid / 1e3:.1f} km slant range')
    srp = raw.zero_doppler_points(tx_pos, tx_vel, r_mid, 'right', height=height, squint=squint)
    rcv_delay = 2.0 * np.linalg.norm(srp - tx_pos, axis=1) / C
    rcv_pos, rcv_vel = ephem(tx_time + rcv_delay)
    tau_ref = (np.linalg.norm(tx_pos - srp, axis=1) + np.linalg.norm(rcv_pos - srp, axis=1)) / C
    td = _tropo(troposphere, tx_pos, rcv_pos, srp, notes)
    t0 = np.broadcast_to(tau0 - td, (P,))
    # the bias of the 5-bit samples from a spread of lines
    pick = rows[np.linspace(0, len(rows) - 1, min(64, len(rows))).astype(int)]
    bias = np.mean([raw.ers_lines(data, int(i), int(i) + 1, layout=lay)[1].mean() for i in pick])
    S = None
    for p0 in range(0, P, block):
        p1 = min(P, p0 + block)
        z = np.zeros((p1 - p0, n_ext), np.complex64)
        inb = np.nonzero((kk >= p0) & (kk < p1))[0]
        if inb.size:
            r0_, r1_ = int(rows[inb[0]]), int(rows[inb[-1]]) + 1
            _, zz = raw.ers_lines(data, r0_, r1_, layout=lay)
            zz -= np.complex64(bias)
            for j in inb:
                z[kk[j] - p0, shift[j]:shift[j] + n] = zz[rows[j] - r0_]
        blk, fmin, df = raw.fx_history(raw.range_compress(z, chirp), fs, fc, t0[p0:p1], tau_ref[p0:p1], bw, band_margin)
        if S is None:
            S = np.empty((P, blk.shape[1]), np.complex64)
        S[p0:p1] = blk
    r0 = C * tau0 / 2.0
    near_far = [raw.zero_doppler_points(tx_pos[[0, -1]], tx_vel[[0, -1]], r, 'right', height=height, squint=squint) for r in (r0, r0 + n_far * dr)]
    corners = np.stack([near_far[0][0], near_far[1][0], near_far[1][1], near_far[0][1]])
    y, mo, d = lead['sv_day']
    info = dict(tx_time=tx_time, rcv_time=tx_time + tau_ref, pulses=(lo, hi), polarization='VV', channel='VV', channel_index=0,
                mode='STRIPMAP', **_first_pulse(f'{y:04d}-{mo:02d}-{d:02d}', tx_time[0]), collector=lead['mission'],
                core_name=name.rsplit('.', 1)[0], doppler=fdc, prf=1.0 / pri, slant_range=(r0, r0 + n_far * dr))
    out = _assemble(S, tx_pos, rcv_pos, srp, fmin, df, notes, None, meta, info, receive=(rcv_vel, rcv_delay),
                    troposphere=td)
    if meta:
        col, info = out
        info['image_area'] = (corners - info['origin']) @ info['R'].T
        info['refpt'] = np.zeros(3)
        return col, info
    return out


def _sentinel1_data(path, polarization):
    """(measurement bytes or memory map, its file name) of a Level-0 product, its zip or one .dat file."""
    import os
    import zipfile
    s = str(path)
    if s.lower().endswith('.zip'):
        zf = zipfile.ZipFile(s)
        names = [n for n in zf.namelist() if n.lower().endswith('.dat') and '-annot' not in n and '-index' not in n]
        pick = _pick_measurement(names, polarization)
        return np.frombuffer(zf.read(pick), np.uint8), pick
    if os.path.isdir(s):
        names = [os.path.join(s, n) for n in os.listdir(s) if n.lower().endswith('.dat') and '-annot' not in n and '-index' not in n]
        pick = _pick_measurement(names, polarization)
        return np.memmap(pick, np.uint8, 'r'), pick
    return np.memmap(s, np.uint8, 'r'), s


_S1_OPEN = {}


def _sentinel1_open(path, polarization):
    """_sentinel1_data with the packet headers, the burst list and the internal delays found, kept for the last file
    opened: a datatake is read one burst at a time, and the headers of its 50,000 to 120,000 packets are parsed
    once (a zip's measurement file is also read once; sentinel1_release drops it). -> dict(data, pick, hdr, bursts,
    delays)."""
    import os
    from . import sentinel1 as s1
    s = str(path)
    try:
        st = os.stat(s)
        key = (os.path.abspath(s), polarization, st.st_size, st.st_mtime_ns)
    except OSError:
        key = None
    e = _S1_OPEN.get('entry')
    if key is None or e is None or e['key'] != key:
        data, pick = _sentinel1_data(path, polarization)
        hdr = s1.parse_packets(data)
        e = dict(key=key, data=data, pick=pick, hdr=hdr, bursts=s1.bursts(hdr), delays={})
        _S1_OPEN.clear()
        if key is not None:
            _S1_OPEN['entry'] = e
    return e


def sentinel1_release():
    """Drop the Level-0 file kept open by the Sentinel-1 reader (its headers; for a zip, its measurement bytes)."""
    _S1_OPEN.clear()


def sentinel1_manifest(path):
    """Fields of a Sentinel-1 Level-0 product's manifest.safe (path: the .SAFE directory, its zip, or a file in the
    directory): dict(anx: GPS seconds of the ascending node, relative_orbit, absolute_orbit, mode, pass), with None
    for what is missing (or for a file with no manifest beside it)."""
    import os
    import re
    import zipfile
    s = str(path)
    txt = None
    if s.lower().endswith('.zip'):
        with zipfile.ZipFile(s) as z:
            m = [n for n in z.namelist() if n.endswith('manifest.safe')]
            txt = z.read(m[0]).decode('utf-8', 'replace') if m else None
    else:
        d = s if os.path.isdir(s) else os.path.dirname(os.path.abspath(s))
        f = os.path.join(d, 'manifest.safe')
        txt = open(f, encoding='utf-8', errors='replace').read() if os.path.exists(f) else None
    out = dict(anx=None, relative_orbit=None, absolute_orbit=None, mode=None, pass_=None)
    if txt is None:
        return out
    g = lambda pat: (re.search(pat, txt).group(1) if re.search(pat, txt) else None)
    anx = g(r'<s1:ascendingNodeTime>([^<]+)<')
    if anx:
        out['anx'] = gps_seconds(anx)
    for k, pat in (('relative_orbit', r'relativeOrbitNumber type="start">(\d+)<'), ('absolute_orbit', r'orbitNumber type="start">(\d+)<')):
        v = g(pat)
        out[k] = int(v) if v else None
    out['mode'] = g(r'<s1sar:mode>([^<]+)<')
    out['pass_'] = g(r'<s1:pass>([^<]+)<')
    return out


_GPS_LESS_UTC = (('2012-07-01', 16), ('2015-07-01', 17), ('2017-01-01', 18))      # s, from each date on (none announced since)


def gps_seconds(utc):
    """GPS seconds (the packets' time scale, from 1980-01-06) of a UTC time 'YYYY-MM-DDThh:mm:ss.ffffff[Z]', with the leap
    seconds of its date (GPS less UTC: 16 s from 2012-07-01, 17 from 2015-07-01, 18 from 2017-01-01). ValueError before
    2012-07-01, two years before the first Sentinel-1 data, where the table begins."""
    t = np.datetime64(str(utc).rstrip('Z'), 'ns')
    leap = [s for day, s in _GPS_LESS_UTC if t >= np.datetime64(day, 'ns')]
    if not leap:
        raise ValueError(f'gps_seconds: {utc} is before {_GPS_LESS_UTC[0][0]}, where the table of leap seconds begins')
    return float((t - np.datetime64('1980-01-06T00:00:00', 'ns')) / np.timedelta64(1, 's')) + leap[-1]


def sentinel1_slc_delay(annotation):
    """The internal time delay (s) an ESA Sentinel-1 SLC annotation file records (replicaInformation/referenceReplica/
    timeDelay): read_sentinel1(internal_delay=<that file>) removes it instead of the estimate."""
    import xml.etree.ElementTree as ET
    r = ET.parse(annotation).getroot()
    e = r.find('generalAnnotation/replicaInformationList/replicaInformation/referenceReplica/timeDelay')
    if e is None:
        raise ValueError(f'{annotation}: no replicaInformation/referenceReplica/timeDelay')
    return float(e.text)


def sentinel1_bursts(path, polarization=None):
    """The bursts of a Sentinel-1 Level-0 product (a .SAFE directory, its zip or one measurement .dat file) as
    fastsar.sentinel1.bursts lists them, without the packet arrays: dict(name ('IW1', ...), swath (number), index
    (the burst's place among its subswath's bursts in the file; read_sentinel1's burst=), n (echoes), t0, t1 (GPS
    seconds), prf, rank, complete, steering_rate (deg/s, positive from backward to forward)). Stripmap and wave
    products have one run per swath."""
    from . import sentinel1 as s1
    out = []
    for b in _sentinel1_open(path, polarization)['bursts']:
        out.append(dict(name=b['name'], swath=b['swath'], index=b['index'], n=b['n'], t0=b['t0'], t1=b['t1'],
                        prf=1.0 / b['pri'], rank=b['rank'], complete=b['complete'],
                        steering_rate=float(np.degrees(b['steering']['rate']))))
    return out


def read_sentinel1(path, *, polarization=None, meta=False, height=None, band_margin=1.0, block=512, pulses=None, swath=None,
                   internal_delay=None, troposphere='model', reference_range=None, orbit=None, burst=None,
                   range_calibration=True, aux_ins=None):
    """A Sentinel-1 Level-0 product (a .SAFE directory or its zip, or one measurement .dat file) as read_cphd returns
    a CPHD: the echo packets of one polarization ('HH', 'HV', 'VV' or 'VH' picks the measurement file; default the
    co-polarized one, VV of a VV and VH product (SDV) and HH of an HH and HV one (SDH), or the only file there is), decoded (fastsar.sentinel1: FDBAQ, BAQ or bypass), range compressed with the replica of the
    transmitted pulse built from the packet headers (start frequency, ramp rate, length), taken to the frequency
    domain over the chirp's band and compensated to each pulse's zero-Doppler ground point at mid swath at the
    given height, the antenna positions interpolated (Hermite) from the position and velocity records
    sub-commutated in the packets, at the transmit time of each echo (the packet time, latched 1.439 us before the
    packet's own transmit pulse, less RANK pulse intervals).
    pulses: (first, last + 1) packet indices among the echo packets to read a part of the collection. swath: the swath
    number to keep when the file holds several (default the most frequent). internal_delay: the instrument's
    internal time delay (s, two way) subtracted from the echoes' delays as ESA's processor subtracts it; default
    estimated from the product's calibration packets (fastsar.sentinel1.internal_delay, about 0.43 us), 0 none, or
    the path of an ESA SLC annotation file to take ESA's value (sentinel1_slc_delay). range_calibration: in every
    mode (IW and EW bursts, stripmap, wave) with the estimated internal delay or an annotation's, add
    fastsar.sentinel1.echo_delay_correction (less ESA's SWST bias of the mission, plus the offset found against
    surveyed corner reflectors) to the echoes' delays (the estimate is ESA's annotated delay to 0.06 ns, so both give
    the same image); False leaves the delay alone. Since 1.0 stripmap takes it as the bursts do: ESA's current
    processing takes the SWST bias out in every mode (on a 2019 S2 SLC FastSAR lies 0.09 m from ESA in slant range,
    0.5.0 1.44 m), and stripmap images now lie about 1.1 m from SLCs processed without it (the 2014 one in
    docs/real-data.md).
    aux_ins: ESA's AUX_INS product of the mission (a path, or sentinel1.read_aux_ins's dict): the receiver's gain variation over the
    sampling window is divided out of the raw samples as ESA's processor does (sentinel1.receiver_gain; half a dB
    across an IW subswath of Sentinel-1A). troposphere: 'model' (default) removes the standard atmosphere's delay
    (troposphere_delay), and False keeps it (as ESA's products do). reference_range: as read_nisar. orbit: state vectors in place of the packets' own records (which
    agree with ESA's precise orbit to 1.45 m rms, 2.46 m at most, on a 2014 datatake): the path of an ESA orbit file (AUX_POEORB or
    AUX_RESORB .EOF, fastsar.sentinel1.orbit_from_file) or (time, position, velocity) in GPS seconds and ECEF.
    Stripmap (S1 to S6) and wave products, and one burst of an IW product at a time:
    burst: the burst of an IW (TOPS) file to read, its index among the bursts of the subswath given by swath (a
    number or 'IW1', 'IW2', 'IW3'; io.sentinel1_bursts lists them). The burst's echoes are its packets after the
    first RANK (whose windows close before the burst's first echo returns), pulses= counts within them, and with
    meta=True the meta gains burst (the subswath, index, steering rate and the residual Doppler centroid estimated
    from the data) and beam: the beam center of each pulse for fastsar.backproject's per-pixel azimuth window
    (fastsar.sentinel1.tops_beam): d [P, 3] the direction of flight in the local frame, s [P] the sine of the
    steered beam center's look angle from broadside (forward positive; the steering from the packets' azimuth beam
    addresses, fit_steering, plus the residual centroid), and the geometry that converts a processed Doppler band
    to a band of that sine."""
    import os
    from . import raw, sentinel1 as s1
    opened = _sentinel1_open(path, polarization)
    data, pick, hdr = opened['data'], opened['pick'], opened['hdr']
    base = os.path.basename(pick)
    pol = base.split('-')[4].upper() if base.count('-') >= 5 else ''        # s1a-s3-raw-s-hh-...
    if pol not in ('HH', 'HV', 'VH', 'VV'):          # a file not named as ESA names them: the packets' own fields
        pol = _sentinel1_packet_polarization(hdr)
    echo = np.nonzero((hdr['signal_type'] == 0) & (hdr['error_flag'] == 0) & (hdr['quads'] > 0))[0]
    if echo.size == 0:
        raise ValueError(f'{base}: no echo packets')
    sw = hdr['swath'][echo]
    if isinstance(swath, str):
        names = {v.upper(): k for k, v in s1.SWATH_NAMES.items()}
        if swath.upper() not in names:
            raise ValueError(f'swath {swath!r}: give a swath number or one of {sorted(names)}')
        swath = names[swath.upper()]
    if swath is None:
        vals, counts = np.unique(sw, return_counts=True)
        swath = int(vals[np.argmax(counts)])
    swath = int(swath)
    tops = swath in s1.SWATH_NAMES
    # wave mode (ESA's names: S1A_WV_RAW__0S..., s1a-wv1-raw-s-vv-...): no wave Level-0 product is distributed, so none
    # has been compared with ESA's WV SLC; its imagettes are read as one stripmap swath
    if '-wv' in base.lower() or '_wv_' in os.path.basename(str(path).rstrip('/')).lower():
        _warnings.experimental('sentinel1_wave')
    binfo = None
    if tops or burst is not None:
        bl = [b for b in opened['bursts'] if b['swath'] == swath]
        if burst is None:
            raise ValueError(f'{base}: subswath {s1.SWATH_NAMES.get(swath, swath)} is read one burst at a time: pass burst=k, '
                             f'k < {len(bl)} (io.sentinel1_bursts lists them)')
        if not 0 <= int(burst) < len(bl):
            raise ValueError(f'burst {burst}: the file holds {len(bl)} bursts of swath {s1.SWATH_NAMES.get(swath, swath)}')
        binfo = bl[int(burst)]
        e = binfo['echoes']
        echo = e[(hdr['error_flag'][e] == 0) & (hdr['quads'][e] > 0)]
    else:
        echo = echo[sw == swath]
    if pulses is not None:
        lo, hi = int(pulses[0]), int(pulses[1])
        echo = echo[lo:hi]
    P = len(echo)
    if P < 2:
        raise ValueError(f'{base}: {P} echo packets of swath {swath} selected')
    # constant radar configuration within a swath: the first echo packet's values
    k = int(echo[0])
    fs = s1.sampling_frequency(hdr['range_decimation'][k])
    txprr, txpsf, txpl = float(hdr['tx_ramp_rate'][k]), float(hdr['tx_start_frequency'][k]), float(hdr['tx_pulse_length'][k])
    bw = abs(txprr) * txpl
    chirp = s1.chirp(txpsf, txprr, txpl, fs)
    rank, pri = hdr['rank'][echo], hdr['pri'][echo]
    swst = hdr['swst'][echo]
    nq = hdr['quads'][echo]
    n = int(2 * nq.max())
    t_packet = hdr['time'][echo]
    # the stamp is latched T_LATCH before the packet's own transmit pulse, and the echo is of the pulse sent RANK
    # intervals before that one (ESA's Level 1 Detailed Algorithm Definition, 9.23.2)
    tx_time = t_packet + s1.T_LATCH - rank * pri
    if orbit is None:
        ot, op, ov = s1.orbit_from_packets(hdr)
        osrc = 'position records'
    elif isinstance(orbit, (str, bytes)) or hasattr(orbit, '__fspath__'):
        ot, op, ov = s1.orbit_from_file(orbit)
        osrc = 'state vectors of the orbit file'
    else:
        ot, op, ov = (np.asarray(a, np.float64) for a in orbit)
        osrc = 'state vectors given'
    if orbit is not None and (tx_time.min() < ot[0] - np.median(np.diff(ot)) or tx_time.max() > ot[-1] + np.median(np.diff(ot))):
        raise ValueError(f'the orbit given spans GPS seconds {ot[0]:.1f} to {ot[-1]:.1f}, the pulses {tx_time.min():.1f} to {tx_time.max():.1f}')
    ephem = raw.hermite_orbit(ot, op, ov)
    notes = [f'Sentinel-1 Level-0 {base.split("-")[0].upper()} {pol}, swath {swath}, {P} echo packets of {n} samples at {fs / 1e6:.2f} MHz, '
             f'chirp {bw / 1e6:.1f} MHz over {txpl * 1e6:.1f} us, PRI {pri[0] * 1e6:.1f} us, rank {int(rank[0])}; '
             f'{len(ot)} {osrc} at {np.diff(ot).mean():.1f} s']
    if internal_delay is None:
        dkey = round(float(hdr['tx_pulse_length'][k]) * 1e10)          # the calibration pulses of this pulse length
        if dkey not in opened['delays']:
            opened['delays'][dkey] = s1.internal_delay(data, hdr, k, mission=base.split('-')[0].upper())
        internal_delay, ncal = opened['delays'][dkey]
        if internal_delay is None:
            internal_delay = 0.0
            notes.append('no calibration packets: the internal time delay is not removed')
        else:
            notes.append(f'internal time delay {internal_delay * 1e9:.1f} ns from {ncal} calibration packets removed')
    elif isinstance(internal_delay, (str, bytes)) or hasattr(internal_delay, '__fspath__'):
        internal_delay = sentinel1_slc_delay(internal_delay)
        notes.append(f'internal time delay {internal_delay * 1e9:.1f} ns from the SLC annotation removed')
    else:
        internal_delay = float(internal_delay)
        notes.append(f'internal time delay {internal_delay * 1e9:.1f} ns removed' if internal_delay else 'no internal time delay removed')
        range_calibration = False
    if range_calibration and notes[-1].endswith(('calibration packets removed', 'from the SLC annotation removed')):
        mission = base.split('-')[0].upper()
        cal = s1.echo_delay_correction(mission)
        internal_delay = internal_delay - cal
        notes.append(f'range calibration {cal * 1e9:+.2f} ns ({cal * s1.C / 2:+.2f} m; the SWST bias of {mission} '
                     f'{s1.SWST_BIAS.get(mission, 0.0) * 1e9:+.2f} ns taken out) added to the echo delays')
    # two-way delay of sample 0 after that pulse: the window opens SWST after the transmit event, the decimation
    # filter's transient is dropped, and the instrument's internal delay makes echoes arrive late
    tau0 = rank * pri + swst + s1.T_SUPPRESSED - internal_delay
    if np.ptp(nq) > 0:
        notes.append(f'number of samples varies ({2 * nq.min()} to {2 * nq.max()}); shorter packets zero padded')
    if np.ptp(swst) > 1e-9:
        notes.append(f'sampling window start varies by {np.ptp(swst) * 1e6:.2f} us')
    height = 0.0 if height is None else float(height)
    tx_pos, tx_vel = ephem(tx_time)
    dr = C / (2.0 * fs)
    n_far = max(1, n - len(chirp))
    r0 = C * tau0 / 2.0
    r_mid = r0 + 0.5 * n_far * dr if reference_range is None else float(reference_range)
    if reference_range is not None:
        notes.append(f'zero-Doppler reference points at {r_mid / 1e3:.1f} km slant range')
    srp = raw.zero_doppler_points(tx_pos, tx_vel, r_mid, 'right', height=height)
    rcv_delay = 2.0 * np.linalg.norm(srp - tx_pos, axis=1) / C
    rcv_pos, rcv_vel = ephem(tx_time + rcv_delay)
    tau_ref = (np.linalg.norm(tx_pos - srp, axis=1) + np.linalg.norm(rcv_pos - srp, axis=1)) / C
    td = _tropo(troposphere, tx_pos, rcv_pos, srp, notes)
    tau0 = tau0 - td
    # the blocks of pulses side by side on the threads the process may use (decoding, the transforms and the phase
    # ramp release the interpreter), each block's transforms on its share of them
    from concurrent.futures import ThreadPoolExecutor
    from .exact import _threads
    pool_n = max(1, min(-(-P // block), _threads()))
    # blocks of equal size, a whole number of rounds of the threads (13 blocks on 12 threads would leave the last
    # one to run alone)
    nb = pool_n * -(-P // (pool_n * block))
    bsz = -(-P // nb)
    starts = list(range(0, P, bsz))
    fft_n = max(1, _threads() // pool_n)

    rxg = None
    if aux_ins is not None:
        ins = s1.read_aux_ins(aux_ins) if not isinstance(aux_ins, dict) else aux_ins
        name = s1.SWATH_NAMES.get(swath, f'S{swath}' if 1 <= swath <= 6 else None)
        co = ins.get('rx_variation', {}).get((name, pol[-1]))
        if co is None:
            notes.append(f'AUX_INS holds no receiver gain variation for swath {name} receiving {pol[-1]}: not corrected')
        else:
            # one gain vector per sampling window start (it does not change within a burst)
            rxg = {float(v): (1.0 / s1.receiver_gain(co, float(v), txpl, n, fs)).astype(np.float32) for v in np.unique(swst)}
            g0 = next(iter(rxg.values()))
            notes.append(f"the receiver's gain variation divided out (AUX_INS): {-20 * np.log10(g0[0]):+.2f} dB at the start of "
                         f'the sampling window to {-20 * np.log10(g0[-1]):+.2f} dB at its end')

    def one(p0):
        p1 = min(P, p0 + bsz)
        z, b = s1.decode_user_data(data, hdr, echo[p0:p1])
        if z.shape[1] < n:
            z = np.pad(z, ((0, 0), (0, n - z.shape[1])))
        if rxg is not None:
            z *= next(iter(rxg.values()))[None, :] if len(rxg) == 1 else np.stack([rxg[float(v)] for v in swst[p0:p1]])
        return (p0, p1, b) + raw.fx_history(raw.range_compress(z, chirp, workers=fft_n), fs, s1.F_CARRIER, tau0[p0:p1],
                                            tau_ref[p0:p1], bw, band_margin, workers=fft_n)
    S = None
    bad = 0
    with ThreadPoolExecutor(pool_n) as pool:
        for p0, p1, b, blk, fmin, df in pool.map(one, starts):
            bad += b
            if S is None:
                S = np.empty((P, blk.shape[1]), np.complex64)
            S[p0:p1] = blk
    if bad:
        notes.append(f'{bad} packets whose user data ended before their last code (samples partial)')
    noise_power = noise_spectrum = None
    if binfo is not None:
        # the receiver's noise: the burst's first RANK packets are windows that close before its first echo returns
        # (ESA takes its noise vectors from them); their mean power after the same gain correction, and the power
        # spectrum the range compression gives a sample of white noise (one impulse through it)
        def leading(b_, own=False):
            lead = np.asarray(b_['packets'][:int(b_['rank'])])
            if not len(lead):
                return lead
            ok_ = (hdr['error_flag'][lead] == 0) & (hdr['quads'][lead] > 0)
            return lead[ok_ & (hdr['swst'][lead] == swst[0])] if own else lead[ok_]
        lead = leading(binfo, own=True)
        if len(lead):
            zn, _ = s1.decode_user_data(data, hdr, lead)
            zn = zn[:, :n]
            raw_power = float(np.mean(np.abs(zn[:, 64:-64]) ** 2))
            if rxg is not None:
                zn = zn * rxg[float(swst[0])][None, :zn.shape[1]]
            noise_power = float(np.mean(np.abs(zn[:, 64:-64]) ** 2))
            # these windows are not always empty (in an EW datatake over the Amazon two bursts of EW2 and of EW3,
            # at the same time, held 11 and 5 dB more than their swaths' others): a burst more than 1 dB above the
            # median of its swath's bursts takes the median
            key = ('noise', swath)
            if key not in opened:
                opened[key] = {}
                for b_ in bl:
                    l_ = leading(b_)
                    if len(l_):
                        z_, _ = s1.decode_user_data(data, hdr, l_)
                        opened[key][b_['index']] = float(np.mean(np.abs(z_[:, 64:-64]) ** 2))
            med = float(np.median(list(opened[key].values()))) if opened[key] else raw_power
            if raw_power > med * 10 ** 0.1 and med > 0:
                notes.append(f"the burst's noise-only windows hold {10 * np.log10(raw_power / med):.1f} dB more than the median of the "
                             "swath's bursts (interference or stray echoes): the median taken for its noise power")
                noise_power *= med / raw_power
            imp = np.zeros((1, n), np.complex64)
            imp[0, n - 1] = 1.0                 # at the window's last sample its whole response lies inside the window
            Si, _, _ = raw.fx_history(raw.range_compress(imp, chirp, workers=1), fs, s1.F_CARRIER, tau0[:1], tau_ref[:1], bw,
                                      band_margin, workers=1)
            noise_spectrum = (np.abs(Si[0]) ** 2).astype(np.float32)
    near_far = [raw.zero_doppler_points(tx_pos[[0, -1]], tx_vel[[0, -1]], r, 'right', height=height) for r in (r0[[0, -1]], r0[[0, -1]] + n_far * dr)]
    corners = np.stack([near_far[0][0], near_far[1][0], near_far[1][1], near_far[0][1]])
    beam = None
    if binfo is not None:
        bl_c = [b for b in bl if b['complete'] and b['steering']['rate'] != 0]
        beam, bnote = _sentinel1_beam(binfo, bl_c, S, tx_time, tx_pos, tx_vel, rank * pri, ephem, (r0.min(), r0.max() + n_far * dr), height)
        notes.append(bnote)
    att = s1.attitude_from_packets(hdr)
    info = dict(tx_time=tx_time, rcv_time=tx_time + tau_ref, pulses=(int(echo[0]), int(echo[-1]) + 1), polarization=pol, channel=pol,
                attitude=(att[0], att[1]) if len(att[0]) else None,
                channel_index=0, mode='TOPS' if tops else 'STRIPMAP', **_first_pulse('GPS', tx_time[0]), collector=base.split('-')[0].upper(),
                core_name=base.rsplit('.', 1)[0])
    info['orbit'] = (ot, op, ov)                   # the state vectors used (GPS seconds, ECF), for zero-Doppler geometry
    if binfo is not None:
        man = sentinel1_manifest(path)
        t_mid = 0.5 * (binfo['t0'] + binfo['t1'])
        mode = binfo['name'][:2]
        info['burst'] = dict(swath=swath, name=binfo['name'], index=int(burst), echoes=binfo['n'], complete=binfo['complete'],
                             chirp_rate=txprr, chirp_length=txpl, chirp_samples=len(chirp), fs=fs, samples=n,
                             rx_gain_db=float(hdr['rx_gain_db'][k]), t_first=binfo['t0'], t_last=binfo['t1'],
                             t_mid=t_mid, window=(float((rank * pri + swst + s1.T_SUPPRESSED).min() - internal_delay),
                                                   float((rank * pri + swst + s1.T_SUPPRESSED).max() - internal_delay)),
                             internal_delay=float(internal_delay), anx=man['anx'], relative_orbit=man['relative_orbit'],
                             burst_id=(s1.burst_id(t_mid, man['anx'], man['relative_orbit'], mode)
                                       if man['anx'] is not None and man['relative_orbit'] is not None and mode in s1.BURST_CYCLE else None),
                             steering=binfo['steering'], prf=1.0 / binfo['pri'], rank=binfo['rank'],
                             noise_power=noise_power, noise_spectrum=noise_spectrum,
                             residual_doppler=beam.pop('residual_doppler'), coherence=beam.pop('coherence'))
    out = _assemble(S, tx_pos, rcv_pos, srp, fmin, df, notes, None, meta, info, troposphere=td)
    if meta:
        col, info = out
        info['image_area'] = (corners - info['origin']) @ info['R'].T
        info['refpt'] = np.zeros(3)
        if beam is not None:
            beam['d'] = beam['d'] @ info['R'].T
            info['beam'] = beam
        # the receiver's velocity and the delay at which its position was taken (mid swath), for receivers moved to
        # each pixel's own delay (fastsar.backproject's beam rcv_vel and rcv_delay)
        info['receive'] = dict(vel=rcv_vel @ info['R'].T, delay=rcv_delay)
        return col, info
    return out


def _read_radarsat1(path, *, meta=False, height=None, band_margin=1.0, block=1024, troposphere='model', reference_range=None, pulses=None,
                   range_delay=None, time_bias=0.0, doppler='auto', orbit=None, chirp='replica', agc=True, rank=None):
    """A RADARSAT-1 raw signal product in CEOS format (the data file and its leader: dat_01.001 and lea_01.001 of
    the Canadian processing facility's RAW product, or the .raw and .ldr files of a level 0 frame; a directory or
    zip holding them, or the data file) of a single-beam mode (standard, fine, wide) as read_cphd returns a CPHD.
    Everything about the radar is in the 50 bytes of auxiliary data each line carries after its 192-byte prefix:
    the beam, the ADC rate (32.3, 18.5 or 12.9 MHz), the PRF and receive window codes, the time stamp, whether the
    line carries the pulse replica (every eighth line does, ahead of its echo, and its record is longer by it),
    and the receiver's attenuation. The reader takes the 4-bit I and Q samples (two's complement, one per byte)
    past the replica, scales each line by its attenuation (agc=False: not), places the lines on the uniform pulse
    train their time stamps give (lines the file lacks stay zero) in a window from the earliest window start,
    range compresses with a linear FM pulse and references each pulse to a ground point at mid swath at the given
    height (default 0).
    chirp: 'replica' fits the pulse's rate to the replicas of the file (the mean of up to 64, searched within 4%
    of the nominal rate), falling back to 'nominal' (-7.214e11, -4.1619e11 or -2.7931e11 Hz/s by ADC rate) when
    the file has none or they hold no clear pulse; the pulse length is the nominal 42 us either way. The first sample lies start + rank PRI - range_delay after its pulse
    (range_delay default 4.04e-6 s, ASF's calibration on the Delta Junction reflectors); rank, the pulse intervals
    an echo spans, is the one that puts mid swath nearest the beam's nominal incidence angle from the orbit's
    height, unless given. A line's time stamp is taken as the time its window was sampled, one echo delay after
    its pulse, as ERS's proved to be (unverified for RADARSAT-1); time_bias (s) is added.
    doppler: the beam center's Doppler frequency (Hz) toward which the reference points are placed. RADARSAT-1 is
    not yaw steered and its centroid is several kHz: 'auto' takes the fraction of the PRF from the echoes
    (pulse-pair phase) and the number of PRFs from the geometry of a beam perpendicular to the inertial velocity
    (raw.broadside_doppler); a number gives it; None places the points at zero Doppler.
    State vectors: the leader's, turned from the inertial frame by its hour angle where the leader says so; where
    they are more than a minute apart (the Canadian products: 8 minutes) the orbit between them is integrated from
    the nearest vector (raw.propagate_orbit). orbit: (time, position, velocity) in their place (s of the leader's
    day, ECF). ScanSAR products (several beams in the auxiliary data) are refused.
    Format: RADARSAT International, RADARSAT-1 Data Products Specifications, RSI-GS-026 rev. 3/0 (2004), section
    4.2 and Appendix B (signal data record B-18, platform position B-13); the auxiliary data's bits as the readers
    of ASF's MapReady and of Cumming and Wong's CD (Digital Processing of Synthetic Aperture Radar Data, 2005,
    Appendix A) decode the X-band interface document, which is not public."""
    _warnings.experimental('radarsat1')
    import datetime
    from . import raw
    led, data, name = _ceos_pair(path, _CEOS_LEADERS, _CEOS_DATA)
    lead = raw.rsat_leader(led)
    starts, lengths, (year, doy), aux = raw.rsat_records(data)
    a = raw.rsat_aux(aux)
    if int(np.median(a['beams'])) > 1:
        raise ValueError(f'{path}: a ScanSAR product ({int(np.median(a["beams"]))} beams in the auxiliary data); the RADARSAT-1 reader reads single-beam modes')
    use = a['imaging'].copy()
    if not use.any():
        raise ValueError(f'{path}: no line with the payload imaging')
    adc = int(np.bincount(a['adc'][use]).argmax())
    if adc not in (0, 1, 2):
        raise ValueError(f'{path}: ADC rate code {adc}')
    fs = raw.RSAT_OSCILLATOR / (4.0, 7.0, 10.0)[adc]
    unit, fc = 6.0 / fs, raw.RSAT_CARRIER
    beam = int(np.bincount(a['beam'][use]).argmax())
    bname = raw.RSAT_BEAMS.get(beam, f'beam {beam}')
    pcode = raw.steady_code(a['prf_code'])
    pri = (2.0 + float(np.bincount(pcode[use]).argmax())) * unit
    scode = raw.steady_code(a['start_code'])
    dcode = int(np.bincount(raw.steady_code(a['duration_code'])[use]).argmax())
    nrep = int(raw.RSAT_REPLICA * fs)                                 # complex samples of a replica
    skip = np.where(a['replica'], 2 * nrep, 0)
    n = int(min(8 * (((dcode + 1) * 6 - 2) // 8), ((lengths - 242 - skip) // 2)[use].min()))
    if n < 64:
        raise ValueError(f'{path}: {n} echo samples per line')
    # the lines on the pulse train of their time stamps
    sec = a['seconds'] + 86400.0 * ((datetime.date(year, 1, 1) + datetime.timedelta(doy - 1)) - datetime.date(*lead['sv_day'])).days
    k = np.round((sec - sec[use][0]) / pri).astype(np.int64)
    use &= np.r_[True, np.diff(np.maximum.accumulate(k)) > 0] & (k >= 0)
    rows, kk = np.nonzero(use)[0], k[use]
    t_first = float(np.mean(sec[rows] - kk * pri))                    # the stamps' own microsecond steps averaged out
    P_all = int(kk[-1]) + 1
    lo, hi = (0, P_all) if pulses is None else (max(0, int(pulses[0])), min(P_all, int(pulses[1])))
    sel = (kk >= lo) & (kk < hi)
    rows, kk = rows[sel], kk[sel] - lo
    P = hi - lo
    if P < 2 or rows.size < 2:
        raise ValueError(f'{path}: {rows.size} imaging lines in the pulses selected')
    notes = [f'RADARSAT-1 raw {name}: beam {bname}, {rows.size} lines of {n} samples at {fs / 1e6:.3f} MHz, PRF {1.0 / pri:.2f} Hz, '
             f'{lead["side"]}-looking']
    # the pulse: fitted to the file's replicas, or nominal
    rate, T = raw.RSAT_CHIRP_RATE[adc], raw.RSAT_PULSE
    if chirp not in ('replica', 'nominal'):
        raise ValueError(f"chirp must be 'replica' or 'nominal', not {chirp!r}")
    reps = rows[a['replica'][rows]][:64]
    if chirp == 'replica' and reps.size:
        mean_rep = np.mean([raw.rsat_samples(data, starts[i], 0, nrep) for i in reps], 0)
        fit = raw.fit_chirp(mean_rep, fs, nominal=rate)
        if fit is not None and abs(fit[1] / T - 1.0) < 0.1:
            # the rate from the replica; the length stays the nominal one, which the range delay was calibrated with
            # (a reference shorter by dT moves every echo by dT / 2)
            rate = fit[0]
            notes.append(f'chirp rate from {reps.size} replicas: {rate / 1e11:.4f}e11 Hz/s (their pulse spans {fit[1] * 1e6:.2f} us; '
                         f'{T * 1e6:.1f} us used)')
        else:
            notes.append('the replicas do not fit a linear FM pulse near the nominal one: nominal chirp used')
    else:
        notes.append(f'nominal chirp: {rate / 1e11:.4f}e11 Hz/s over {T * 1e6:.1f} us' + ('' if reps.size or chirp == 'nominal' else ' (no replica in the file)'))
    bw = abs(rate) * T
    Lc = int(round(T * fs))
    u = (np.arange(Lc) - 0.5 * (Lc - 1)) / fs
    replica = np.exp(1j * np.pi * rate * u ** 2).astype(np.complex64)
    s_min = int(scode[rows].min())
    shift = 6 * (scode[rows] - s_min)
    n_ext = n + int(shift.max())
    n_far = max(1, n_ext - Lc)
    delay = raw.RSAT_RANGE_DELAY if range_delay is None else float(range_delay)
    dwp = (5.0 + s_min) * unit
    if orbit is None:
        ot, op, ov = lead['sv_time'], lead['sv_pos'], lead['sv_vel']
        osrc = f'{len(ot)} state vectors of the leader' + (' (rotated from the inertial frame)' if lead['sv_rotated'] else '')
        t_a, t_b = t_first + lo * pri - 2.0, t_first + hi * pri + 2.0
        if len(ot) < 2 or np.diff(ot).max() > 60.0 or t_a < ot[0] - 60.0 or t_b > ot[-1] + 60.0:
            tt = np.arange(np.floor(t_a) - 4.0, np.ceil(t_b) + 5.0, 2.0)
            op, ov = raw.propagate_orbit(ot, op, ov, tt)
            ot = tt
            osrc += ', the orbit integrated from the nearest of them'
    else:
        ot, op, ov = (np.asarray(v_, np.float64) for v_ in orbit)
        osrc = f'{len(ot)} state vectors given'
    ephem = raw.hermite_orbit(ot, op, ov)
    notes[0] += f'; orbit {osrc}'
    if lead['sv_note'] and orbit is None:
        notes.append(lead['sv_note'])
    mid_pos, mid_vel = ephem(np.array([t_first + 0.5 * (lo + hi) * pri]))
    if rank is None:
        r_nom = raw.nominal_range(mid_pos[0], raw.RSAT_INCIDENCE.get(bname, 35.0))
        rank = int(round((2.0 * r_nom / C - dwp - 0.5 * n_far / fs + delay) / pri))
    rank = int(rank)
    tau0 = dwp + rank * pri - delay
    tau_mid = tau0 + 0.5 * n_far / fs
    tx_time = t_first + (lo + np.arange(P)) * pri - tau0 + float(time_bias)      # stamped when the window is sampled
    notes.append(f'rank {rank}, electronic delay of {delay * 1e6:.2f} us removed; first sample at {tau0 * C / 2:.1f} m')
    if rows.size < P:
        notes.append(f'{P - rows.size} of {P} pulses have no line in the file (missing lines): left zero')
    if shift.max() > 0:
        notes.append(f'receive window start changes ({shift.max() / fs * 1e6:.2f} us): lines placed in a window of {n_ext} samples')
    gain = 10.0 ** (a['agc'] / 20.0) if agc else np.ones(len(a['agc']))
    if agc and np.ptp(a['agc'][rows]) > 0:
        notes.append(f'receiver attenuation {a["agc"][rows].min():.0f} to {a["agc"][rows].max():.0f} dB compensated per line')
    height = 0.0 if height is None else float(height)
    tx_pos, tx_vel = ephem(tx_time)
    speed = float(np.linalg.norm(tx_vel, axis=1).mean())
    lam = C / fc
    r_mid = C * tau_mid / 2.0 if reference_range is None else float(reference_range)
    side = lead['side']
    if isinstance(doppler, str):
        if doppler != 'auto':
            raise ValueError(f"doppler must be 'auto', a frequency in Hz or None, not {doppler!r}")
        plain = rows[~a['replica'][rows]]
        pair = plain[:-1][(np.diff(plain) == 1) & (np.diff(kk[~a['replica'][rows]]) == 1)]
        pair = pair[len(pair) // 2 - 128:len(pair) // 2 + 128] if len(pair) > 256 else pair
        acc = [np.vdot(raw.rsat_samples(data, starts[i], 0, n), raw.rsat_samples(data, starts[i + 1], 0, n)) for i in pair]
        f_bb = raw.doppler_centroid(acc, np.full(len(acc), pri))[0] if len(pair) else 0.0
        f_geo = float(raw.broadside_doppler(mid_pos, mid_vel, r_mid, side, lam, height)[0])
        fdc = f_bb + round((f_geo - f_bb) * pri) / pri
        notes.append(f'Doppler centroid {fdc:.0f} Hz: {f_bb:.0f} Hz from the echoes, the PRF ambiguity from the broadside geometry ({f_geo:.0f} Hz)')
    else:
        fdc = 0.0 if doppler is None else float(doppler)
    squint = lam * fdc / (2.0 * speed)
    if reference_range is not None:
        notes.append(f'reference points at {r_mid / 1e3:.1f} km slant range')
    srp = raw.zero_doppler_points(tx_pos, tx_vel, r_mid, side, height=height, squint=squint)
    rcv_delay = 2.0 * np.linalg.norm(srp - tx_pos, axis=1) / C
    rcv_pos, rcv_vel = ephem(tx_time + rcv_delay)
    tau_ref = (np.linalg.norm(tx_pos - srp, axis=1) + np.linalg.norm(rcv_pos - srp, axis=1)) / C
    td = _tropo(troposphere, tx_pos, rcv_pos, srp, notes)
    t0 = np.broadcast_to(tau0 - td, (P,))
    S = None
    for p0 in range(0, P, block):
        p1 = min(P, p0 + block)
        z = np.zeros((p1 - p0, n_ext), np.complex64)
        for j in np.nonzero((kk >= p0) & (kk < p1))[0]:
            i = rows[j]
            line = raw.rsat_samples(data, starts[i], skip[i], n)
            z[kk[j] - p0, shift[j]:shift[j] + n] = (line - line.mean()) * np.float32(gain[i])
        blk, fmin, df = raw.fx_history(raw.range_compress(z, replica), fs, fc, t0[p0:p1], tau_ref[p0:p1], bw, band_margin)
        if S is None:
            S = np.empty((P, blk.shape[1]), np.complex64)
        S[p0:p1] = blk
    r0, dr = C * tau0 / 2.0, C / (2.0 * fs)
    near_far = [raw.zero_doppler_points(tx_pos[[0, -1]], tx_vel[[0, -1]], r, side, height=height, squint=squint) for r in (r0, r0 + n_far * dr)]
    corners = np.stack([near_far[0][0], near_far[1][0], near_far[1][1], near_far[0][1]])
    y, mo, d = lead['sv_day']
    info = dict(tx_time=tx_time, rcv_time=tx_time + tau_ref, pulses=(lo, hi), polarization='HH', channel='HH', channel_index=0,
                mode='STRIPMAP', **_first_pulse(f'{y:04d}-{mo:02d}-{d:02d}', tx_time[0]), collector='RADARSAT-1',
                core_name=name.rsplit('.', 1)[0], doppler=fdc, prf=1.0 / pri, beam=bname, rank=rank, chirp_rate=rate, pulse_length=T,
                slant_range=(r0, r0 + n_far * dr))
    out = _assemble(S, tx_pos, rcv_pos, srp, fmin, df, notes, None, meta, info, receive=(rcv_vel, rcv_delay),
                    troposphere=td)
    if meta:
        col, info = out
        info['image_area'] = (corners - info['origin']) @ info['R'].T
        info['refpt'] = np.zeros(3)
        return col, info
    return out


def _sentinel1_beam(b, complete, S, tx_time, tx_pos, tx_vel, rank_pri, ephem, ranges, height):
    """The beam center of each pulse of a TOPS burst b (fastsar.sentinel1.bursts) for read_sentinel1: the steering
    angle psi = rate (t - t_c) at the time t midway between the pulse's transmission and its echo's reception (the
    beam of the transmit PRI and of the receive PRI, RANK intervals apart, each as its packet's beam address), t_c the
    time at which the fitted address of the burst equals the mean mid-burst address of the complete bursts of the
    subswath; the residual Doppler centroid f_r of the data after the steering's Doppler history is removed
    (sentinel1.doppler_centroid on S), added as the sine lambda f_r / (2 |v|). -> (dict(d [P, 3] ECF direction of
    flight, s [P], t [P], t_c, rate (rad/s), residual_doppler (Hz), coherence, band: (c0, c1) with the band of the
    sine dsin = B (c0 + c1 r) for a processed Doppler band B (Hz) at range r (m), speed [P]), a note)."""
    from . import raw, sentinel1 as s1
    st = b['steering']
    rate = st['rate']
    t = tx_time + 0.5 * rank_pri
    if rate != 0 and complete:
        mids = []
        for c in complete:
            tm = 0.5 * (c['t0'] + c['t1'])
            mids.append(c['steering']['aba_ref'] + c['steering']['rate'] / s1.ABA_STEP * (tm - c['steering']['t_ref']))
        t_c = st['t_ref'] + (np.mean(mids) - st['aba_ref']) / (rate / s1.ABA_STEP)
    else:
        t_c = 0.5 * (t[0] + t[-1])
    psi = rate * (t - t_c)
    speed = np.linalg.norm(tx_vel, axis=1)
    d = tx_vel / speed[:, None]
    lam = C / s1.F_CARRIER
    # the steering's Doppler history, removed before the correlation of neighbouring pulses
    fdc = 2.0 * speed * np.sin(psi) / lam
    phase = 2.0 * np.pi * np.r_[0.0, np.cumsum(0.5 * (fdc[1:] + fdc[:-1]) * np.diff(t))]
    prf = 1.0 / float(np.median(np.diff(tx_time)))
    # the correlation of each pulse with the next (one dot product per pair, turned by the pair's step of the known
    # phase) and the pulses' energies
    P = len(S)
    corr = np.array([np.vdot(S[p], S[p + 1]) for p in range(P - 1)], np.complex128)
    en = np.array([np.vdot(S[p], S[p]).real for p in range(P)], np.float64)
    acc = complex(np.sum(corr * np.exp(-1j * np.diff(phase))))
    e0, e1 = float(en[1:].sum()), float(en[:-1].sum())
    f_r = float(np.angle(acc) * prf / (2.0 * np.pi))
    coh = float(abs(acc) / np.sqrt(e0 * e1)) if e0 > 0 and e1 > 0 else 0.0
    s = np.sin(psi) + lam * f_r / (2.0 * speed)
    # the band of the sine a processed Doppler band takes at each range: a target's sine falls at rate_t (its Doppler
    # rate over 2 |v| / lambda) and the beam's rises at the steering rate, so the target stays in a band dsin for
    # dsin / (rate_t + rate_s) and its Doppler sweeps B = (2 |v| / lambda) rate_t dsin / (rate_t + rate_s)
    m = len(t) // 2
    rr = np.linspace(ranges[0], ranges[1], 5)
    X = raw.zero_doppler_points(np.repeat(tx_pos[m][None], 5, 0), np.repeat(tx_vel[m][None], 5, 0), rr, 'right', height=height)
    h = 0.05
    sines = []
    for dt in (-h, h):
        a, v = ephem(np.array([tx_time[m] + dt]))
        u = X - a
        sines.append((u @ (v[0] / np.linalg.norm(v[0]))) / np.linalg.norm(u, axis=1))
    rate_t = np.abs(sines[1] - sines[0]) / (2 * h)
    per_hz = lam / (2.0 * speed[m]) * (1.0 + abs(rate) * np.cos(psi[m]) / rate_t)
    c1, c0 = np.polyfit(rr, per_hz, 1)
    note = (f'TOPS burst {b["name"]} {b["index"]}: steering {np.degrees(rate):.4f} deg/s from {st["kept"]} beam address changes '
            f'(largest misfit {st["residual"]:.2f}); residual Doppler centroid {f_r:+.1f} Hz (correlation {coh:.2f}) after the '
            f'steering, swept {fdc.min():.0f} to {fdc.max():.0f} Hz')
    return dict(d=d, s=s, t=t, t_c=float(t_c), rate=float(rate), residual_doppler=f_r, coherence=coh, band=(float(c0), float(c1)),
                speed=speed), note


def _sentinel1_packet_polarization(hdr):
    """The polarization of a Level-0 measurement file from its echo packets: the transmit polarization in the
    secondary header's polarisation code (0 to 3 H, 4 to 7 V) and the receive channel in its rx channel id (0 V,
    1 H), the most frequent of each (ESA, Sentinel-1 SAR Space Packet Protocol Data Unit, S1-IF-ASD-PL-0007)."""
    echo = (hdr['signal_type'] == 0) & (hdr['error_flag'] == 0)
    if not echo.any():
        raise ValueError('no echo packets: the polarization cannot be read from the packets')
    code = int(np.bincount(np.asarray(hdr['polarisation'])[echo].astype(np.int64)).argmax())
    rx = int(np.bincount(np.asarray(hdr['rx_channel'])[echo].astype(np.int64)).argmax())
    if rx not in (0, 1):
        raise ValueError(f'rx channel id {rx} in the echo packets: not 0 (V) or 1 (H)')
    return ('H' if code < 4 else 'V') + ('H' if rx == 1 else 'V')


def _default_polarization(pols):
    """The one of the polarizations `pols` ('HH', 'HV', ...; None: not known) that the raw readers take where none is asked
    for: the first co-polarized one ('HH' or 'VV'), whatever the order the product lists them in, else the first."""
    return next((q for q in pols if q is not None and len(q) == 2 and q[0] == q[1]), pols[0])


def _pick_measurement(names, polarization):
    """The measurement file of a polarization among a Level-0 product's .dat files (names like
    s1a-s3-raw-s-hh-...dat); default the co-polarized one (_default_polarization: VV of a VV and VH product, whose VH
    file comes first by name)."""
    import os
    import re
    names = sorted(names)
    if not names:
        raise ValueError('no measurement .dat file in the product')
    if polarization is None:
        pols = [re.search('-(hh|hv|vh|vv)-', os.path.basename(n).lower()) for n in names]
        pols = [None if q is None else q.group(1).upper() for q in pols]
        return names[pols.index(_default_polarization(pols))]
    want = [n for n in names if f'-{polarization.lower()}-' in n.lower()]
    if not want:
        raise ValueError(f'polarization {polarization!r} not in the product (measurement files {[os.path.basename(n) for n in names]})')
    return want[0]


def orbit_type(orb):
    v = orb['orbitType'][()] if 'orbitType' in orb else b'?'
    return v.decode() if isinstance(v, bytes) else str(v)


def read_sicd(path, native=False):
    """A SICD file (NITF 2.1) -> (pixels [rows, cols], metadata). metadata: SICDMetadata, attribute access
    by the SICD XML's element names (meta.Grid.Row.SS, meta.GeoData.SCP.ECF.get_array()) and the SICD's projection
    (project_image_to_ground, project_ground_to_image). pixels: a read-only memory map in the file's big-endian
    type (complex64 for RE32F_IM32F; [rows, cols, 2] for RE16I_IM16I and AMP8I_PHS8I), or with native=True an array
    in memory, complex64 for every pixel type (AMP8I_PHS8I through the SICD's amplitude table, or the amplitude
    byte itself without one). ValueError, starting with the path, for a file that is not a readable SICD or whose
    image segments do not make the rows and columns its metadata state."""
    from . import _nitf, _sicdxml
    from ._xmlmeta import reading
    sm = _sicdxml.read(path)
    with reading(path, 'SICD'):
        table = sm.ImageData.AmpTable
        table = None if table is None else _sicdxml.amp_table(sm)
        return _nitf.read(path).pixels(native=native, amp_table=table), sm


def sicd_points(sicd, rows, cols, meta, hae=None):
    """Positions [..., 3] in read_cphd's local frame of the SICD pixels (rows, cols) (arrays of one shape), projected
    by the SICD's own model onto the surface at height hae above the ellipsoid (default: the SCP's). Any grid type,
    including range / zero-Doppler grids, which are not planes; backproject onto these points forms the image on the
    vendor's pixels."""
    from . import _sicdxml
    sm = _sicdxml.read(sicd, core=True)
    rows, cols = np.broadcast_arrays(np.asarray(rows, np.float64), np.asarray(cols, np.float64))
    h = float(sm.GeoData.SCP.LLH.HAE) if hae is None else float(hae)
    ecf = sm.project_image_to_ground(np.stack([rows.ravel(), cols.ravel()], 1), projection_type='HAE', hae0=h)
    return ecf_to_local(ecf.reshape(rows.shape + (3,)), meta)


def local_to_ecf(points, meta):
    """Points [..., 3] in the local frame of read_cphd -> ECF [..., 3] (m)."""
    return np.asarray(points, np.float64) @ meta['R'] + meta['origin']


def ecf_to_local(points, meta):
    """ECF points [..., 3] (m) -> read_cphd's local frame of meta (local_to_ecf's inverse)."""
    return (np.asarray(points, np.float64) - meta['origin']) @ meta['R'].T


def ecf_to_geodetic(ecf):
    """ECF [..., 3] -> latitude, longitude (degrees), height above the WGS-84 ellipsoid (m)."""
    return _ecf_to_geodetic(np.asarray(ecf, np.float64))


def _ecf_to_geodetic(ecf, xp=np):
    """ecf_to_geodetic on a float64 array of the array module xp (NumPy or CuPy)."""
    a, f = 6378137.0, 1 / 298.257223563
    b, e2 = a * (1 - f), f * (2 - f)
    ep2 = (a * a - b * b) / (b * b)
    x, y, z = xp.moveaxis(ecf, -1, 0)
    p = xp.hypot(x, y)
    th = xp.arctan2(z * a, p * b)
    lat = xp.arctan2(z + ep2 * b * xp.sin(th) ** 3, p - e2 * a * xp.cos(th) ** 3)
    n = a / xp.sqrt(1 - e2 * xp.sin(lat) ** 2)
    return xp.degrees(lat), xp.degrees(xp.arctan2(y, x)), p / xp.cos(lat) - n


def geodetic_to_ecf(lat, lon, h):
    """Latitude, longitude (degrees) and height above the WGS-84 ellipsoid (m), arrays of one shape -> ECF [..., 3]
    (m)."""
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    lat, lon = np.radians(lat), np.radians(lon)
    n = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return np.stack([(n + h) * np.cos(lat) * np.cos(lon), (n + h) * np.cos(lat) * np.sin(lon), (n * (1 - e2) + h) * np.sin(lat)], -1)
