"""Raw (level 0) radar data: the steps that turn recorded echoes into the frequency-domain phase history the rest
of fastsar consumes, shared by the level-0 readers in fastsar.io (read_nisar).

A raw line holds the baseband echo samples of one pulse at the sampling rate fs, sample 0 at the two-way delay
tau0 of the receive window. range_compress correlates each line with the transmitted chirp; fx_history takes the
spectrum of the compressed line over the chirp's band and references it to a delay per pulse, which gives the
CPHD convention (SGN = -1): a scatterer at delay tau contributes exp(-j 2 pi f (tau - tau_ref)) at the frequency f.
Referenced to each pulse's ground point at mid swath (zero_doppler_points: at zero Doppler, or at the beam center
for a squinted beam, as NISAR's), a stripmap collection reads like a CPHD with a moving scene reference point and
forms with form_cphd's moving mode. Such a history is referenced to a range per pulse and still turns from pulse to
pulse at each scatterer's Doppler; doppler_centroid estimates the beam's from the echoes, and resample_pulses takes
it out before it interpolates dithered pulses onto uniform times.

Orbits come as state vectors: hermite_orbit interpolates positions and velocities between them (a cubic Hermite
spline through the positions with the velocities as slopes, the interpolation NISAR's own products name).
"""
import numpy as np
import scipy.fft

C = 299792458.0


def range_compress(z, chirp, workers=-1):
    """z [P, n] complex baseband samples of P pulses, chirp [L] the replica at the same sampling rate: the matched
    filter output, complex64 [P, n], aligned so that an echo whose chirp starts at sample m peaks at sample m
    (the last L - 1 samples of each line hold partial correlations)."""
    z = np.asarray(z)
    P, n = z.shape
    L = len(chirp)
    nfft = scipy.fft.next_fast_len(n + L - 1)
    H = np.conj(scipy.fft.fft(np.asarray(chirp, np.complex64), nfft))
    X = scipy.fft.fft(z, nfft, axis=1, workers=workers)
    X *= H[None, :]
    return scipy.fft.ifft(X, axis=1, workers=workers, overwrite_x=True)[:, :n].astype(np.complex64)


def fx_history(rc, fs, fc, tau0, tau_ref, bandwidth, margin=1.0, workers=-1):
    """rc [P, n] range-compressed baseband lines sampled at fs (Hz), the carrier fc (Hz), sample 0 at the two-way
    delay tau0 (s, one value or [P]), referenced to the two-way delays tau_ref [P] (s): the frequency-domain phase
    history S [P, K] (complex64) on the grid fmin + k df, df = fs / n, over |f - fc| <= margin * bandwidth / 2,
    with the phase exp(-j 2 pi f (tau - tau_ref)) for an echo at delay tau. -> S, fmin, df. The unambiguous range
    c / (2 df) is the receive window's length."""
    rc = np.asarray(rc)
    P, n = rc.shape
    X = scipy.fft.fftshift(scipy.fft.fft(rc, axis=1, workers=workers), axes=1)
    fb = scipy.fft.fftshift(scipy.fft.fftfreq(n, 1.0 / fs))
    idx = np.nonzero(np.abs(fb) <= margin * bandwidth / 2)[0]
    k0, k1 = int(idx[0]), int(idx[-1]) + 1
    fb = fb[k0:k1]
    tau0 = np.broadcast_to(np.asarray(tau0, np.float64), (P,))
    tau_ref = np.asarray(tau_ref, np.float64)
    S = X[:, k0:k1].astype(np.complex64)
    # the phase 2 pi (fc tau_ref + fb (tau_ref - tau0)) in cycles, reduced to within half a cycle in float64 (fc tau_ref
    # is tens of millions of cycles), then its cosine and sine in float32: a seventh of the time of a complex128
    # exponential, 4e-7 rad from it
    ph = np.multiply.outer(tau_ref - tau0, fb)
    ph += np.mod(fc * tau_ref, 1.0)[:, None]
    ph -= np.rint(ph)
    ph = (2.0 * np.pi * ph).astype(np.float32)
    rot = np.empty(S.shape, np.complex64)
    np.cos(ph, out=rot.real)
    np.sin(ph, out=rot.imag)
    S *= rot
    return S, float(fc + fb[0]), float(fs / n)


def hermite_orbit(t_sv, pos, vel):
    """State vectors at times t_sv [n] (s) with positions pos [n, 3] and velocities vel [n, 3] (ECF, m and m/s)
    -> a function of times t [...] returning (positions [..., 3], velocities [..., 3]) by a cubic Hermite spline
    per axis (the positions as values, the velocities as slopes)."""
    from scipy.interpolate import CubicHermiteSpline
    t_sv, pos, vel = (np.asarray(a, np.float64) for a in (t_sv, pos, vel))
    spl = [CubicHermiteSpline(t_sv, pos[:, i], vel[:, i]) for i in range(3)]
    der = [s.derivative() for s in spl]

    def at(t):
        t = np.asarray(t, np.float64)
        return np.stack([s(t) for s in spl], -1), np.stack([d(t) for d in der], -1)
    return at


def zero_doppler_points(pos, vel, r, side, height=0.0, iterations=60, squint=0.0):
    """Ground points [P, 3] (ECF) at slant range r (m, one value or [P]) from the antenna positions pos [P, 3], in
    the plane perpendicular to the velocity vel [P, 3] (zero Doppler), on the given side of the track ('left' or
    'right' looking along the velocity), at the given height above the WGS-84 ellipsoid; by bisection on the look
    angle from nadir. squint: the sine of the angle of the line of sight from that plane, positive forward (one
    value or [P]; default 0): the points of a beam that does not look along zero Doppler."""
    from .io import ecf_to_geodetic
    pos, vel = np.asarray(pos, np.float64), np.asarray(vel, np.float64)
    P = len(pos)
    r = np.broadcast_to(np.asarray(r, np.float64), (P,))
    if side not in ('left', 'right'):
        raise ValueError(f"side must be 'left' or 'right', not {side!r}")
    v = vel / np.linalg.norm(vel, axis=1, keepdims=True)
    lat, lon, _ = ecf_to_geodetic(pos)
    lat, lon = np.radians(lat), np.radians(lon)
    up = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    down = -(up - np.sum(up * v, 1, keepdims=True) * v)
    down /= np.linalg.norm(down, axis=1, keepdims=True)
    right = np.cross(v, up)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    sign = 1.0 if side == 'right' else -1.0
    su = np.broadcast_to(np.asarray(squint, np.float64), (P,))
    cu = np.sqrt(1.0 - su ** 2)
    along = (r * su)[:, None] * v
    lo, hi = np.zeros(P), np.full(P, 0.5 * np.pi)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        p = pos + along + (r * cu)[:, None] * (np.cos(mid)[:, None] * down + sign * np.sin(mid)[:, None] * right)
        h = ecf_to_geodetic(p)[2]
        below = h < height                 # the point rises with the look angle
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    mid = 0.5 * (lo + hi)
    return pos + along + (r * cu)[:, None] * (np.cos(mid)[:, None] * down + sign * np.sin(mid)[:, None] * right)


def resample_pulses(S, t, tu, arrays=(), block=2048, doppler=None, freqs=None, band=0.8, taps=16):
    """The phase history S [P, K] (complex64) at the pulse times t [P] resampled onto the times tu [P'], in blocks of
    frequency samples; the arrays [P, ...] (positions, delays) interpolated by cubic splines. doppler: the Doppler
    centroid of the echoes [P] (Hz, at the carrier; or one value) and freqs [K] the samples' frequencies (Hz): a
    history referenced to a range per pulse still turns from pulse to pulse at each scatterer's Doppler, about the
    beam's centroid (NISAR's: half the PRF), so the centroid is taken out (exp(-j 2 pi fdc (f / fc) t) on each sample,
    fc the middle frequency) before the interpolation and put back at the new times after it, and the history is
    interpolated with the weights of the best linear unbiased estimate (kriging) of a process whose spectrum is flat
    over `band` times the mean pulse rate about zero, from the `taps` nearest pulses: the scatterers' band then
    lies about zero, well inside the rate of the longest interval (NISAR's dither: 423 to 621 us). doppler None:
    cubic splines across pulses with no centroid taken out (0.5.0's resample: right for a history that varies slowly,
    as a spotlight's referenced to its scene, and some 25 dB down for a band about zero that reaches 0.35 of the
    rate; at half the rate, NISAR's before 1.0, it lost 6 dB of the peak and 40% of the azimuth resolution).
    -> S' [P', K], tuple of interpolated arrays."""
    from scipy.interpolate import CubicSpline
    t, tu = np.asarray(t, np.float64), np.asarray(tu, np.float64)
    P, K = S.shape
    out = np.empty((len(tu), K), np.complex64)
    rest = tuple(CubicSpline(t, np.asarray(a, np.float64), axis=0)(tu) for a in arrays)
    if doppler is None:
        for k0 in range(0, K, block):
            k1 = min(K, k0 + block)
            blk = S[:, k0:k1]
            out[:, k0:k1] = CubicSpline(t, blk.real, axis=0)(tu) + 1j * CubicSpline(t, blk.imag, axis=0)(tu)
        return out, rest
    fdc = np.broadcast_to(np.asarray(doppler, np.float64), (P,))
    fdu = np.interp(tu, t, fdc)
    f = np.asarray(freqs, np.float64)
    fr = f / f[K // 2]                                  # the Doppler of each frequency sample, relative to the middle's
    B = band * (len(tu) - 1) / (tu[-1] - tu[0])
    N = min(int(taps), P)
    j0 = np.clip(np.searchsorted(t, tu) - N // 2, 0, P - N)
    idx = j0[:, None] + np.arange(N)[None]
    ti = t[idx]
    A = np.sinc(B * (ti[:, :, None] - ti[:, None, :])) + 1e-4 * np.eye(N)[None]
    w = np.linalg.solve(A, np.sinc(B * (ti - tu[:, None]))[..., None])[..., 0].astype(np.float32)
    # the centroid's phase in cycles, reduced in float64 before the float32 cosine and sine (fdc t is thousands of
    # cycles), per block of samples
    a_in, a_out = fdc * (t - t[0]), fdu * (tu - t[0])

    def rot(a, fk):
        ph = np.multiply.outer(a, fk)
        ph -= np.rint(ph)
        ph = (2.0 * np.pi * ph).astype(np.float32)
        r = np.empty(ph.shape, np.complex64)
        np.cos(ph, out=r.real)
        np.sin(ph, out=r.imag)
        return r

    def one(k0):
        k1 = min(K, k0 + block)
        fk = fr[k0:k1]
        D = S[:, k0:k1] * np.conj(rot(a_in, fk))
        acc = np.zeros((len(tu), k1 - k0), np.complex64)
        for n in range(N):
            acc += w[:, n, None] * D[idx[:, n]]
        acc *= rot(a_out, fk)
        out[:, k0:k1] = acc
    from concurrent.futures import ThreadPoolExecutor
    from .exact import _threads
    starts = list(range(0, K, block))
    with ThreadPoolExecutor(max(1, min(len(starts), _threads()))) as pool:
        list(pool.map(one, starts))
    return out, rest


def doppler_centroid(c, dt, near=None, bins=32):
    """The Doppler centroid (Hz) of a radar's echoes from the correlation of neighbouring pulses (the average
    cross-correlation coefficient method): c [m] complex, for each of m pairs the sum over range samples of
    z[p + 1] conj(z[p]), and dt [m] (s) the time from pulse p to pulse p + 1. The phase of a pair's correlation is
    2 pi f dt for a centroid f, which pulses evenly timed give only within half their PRF (1 / dt) of zero. Dithered
    pulse timing (NISAR varies its PRI by tens of percent) resolves it: the pairs are summed in bins of dt, the phase
    unwrapped over the bins in order of dt, and its slope over dt gives f whole; each bin's phase then gives f within
    its own ambiguity, taken nearest the slope's, and their mean weighted by the bins' correlation is returned. near:
    a centroid (Hz) toward which each bin's ambiguity is taken instead of the slope's (one block of pulses of a read
    whose centroid is known within a fraction of the PRF). -> (f (Hz), resolved (whether the PRF ambiguity was
    resolved, by the dither or by near), error (Hz: the slope's standard error; inf without dither or with near))."""
    c = np.asarray(c, np.complex128).ravel()
    dt = np.asarray(dt, np.float64).ravel()
    ok = np.isfinite(c) & np.isfinite(dt) & (dt > 0) & (c != 0)
    c, dt = c[ok], dt[ok]
    if not len(c):
        return 0.0, False, np.inf
    if np.ptp(dt) <= 1e-3 * float(np.median(dt)):               # evenly timed: within half the PRF of zero
        f = float(np.angle(c.sum()) / (2.0 * np.pi * dt.mean()))
        if near is None:
            return f, False, np.inf
        return f + round((float(near) - f) * dt.mean()) / dt.mean(), True, np.inf
    edges = np.linspace(dt.min(), dt.max(), bins + 1)
    k = np.clip(np.searchsorted(edges, dt, side='right') - 1, 0, bins - 1)
    n = np.bincount(k, minlength=bins)
    Ck = np.bincount(k, c.real, bins) + 1j * np.bincount(k, c.imag, bins)
    Dk = np.bincount(k, dt, bins) / np.maximum(n, 1)
    use = n > 0
    Ck, Dk = Ck[use], Dk[use]
    w = np.abs(Ck) / np.abs(Ck).mean()
    err = np.inf
    if near is None:
        if len(Ck) < 3:
            f = float(np.angle(Ck.sum()) / (2.0 * np.pi * Dk.mean()))
            return f, False, np.inf
        ph = np.unwrap(np.angle(Ck))
        A = np.stack([np.ones_like(Dk), 2.0 * np.pi * Dk], 1)
        AtW = A.T * w
        cov = np.linalg.inv(AtW @ A)
        sol = cov @ (AtW @ ph)
        r = ph - A @ sol
        s2 = float((w * r ** 2).sum() / max(len(Ck) - 2, 1))
        err = float(np.sqrt(s2 * cov[1, 1]))
        near = float(sol[1])
    m = np.rint(float(near) * Dk - np.angle(Ck) / (2.0 * np.pi))
    fk = (np.angle(Ck) / (2.0 * np.pi) + m) / Dk
    f = float((w * fk).sum() / w.sum())
    # the slope tells the ambiguity when its error is well under half the PRF (a tenth of it here)
    resolved = bool(err < 0.1 / float(Dk.mean())) if np.isfinite(err) else True
    return f, resolved, err


def decode_bfpq(block, lut):
    """NISAR's block floating point quantization: a compound array with uint16 fields 'r' and 'i' indexing the
    lookup table lut [65536] -> complex64."""
    lut = np.asarray(lut, np.float32)
    return (lut[block['r']] + 1j * lut[block['i']]).astype(np.complex64)


# ---------------------------------------------------------------------------------------------- CEOS (ALOS PALSAR 1.0)

def ceos_records(data):
    """The records of a CEOS file (bytes): (sequence number, subtype1, type, subtype2, subtype3, start, length) from
    each 12-byte record header (big-endian sequence number and length, four code bytes)."""
    out, pos, n = [], 0, len(data)
    while pos + 12 <= n:
        seq = int.from_bytes(data[pos:pos + 4], 'big')
        codes = tuple(data[pos + 4:pos + 8])
        length = int.from_bytes(data[pos + 8:pos + 12], 'big')
        if length < 12:
            break
        out.append((seq, codes[0], codes[1], codes[2], codes[3], pos, length))
        pos += length
    return out


def _ascii(rec, a, b):
    """The ASCII field at 1-based byte positions a to b of a record."""
    return rec[a - 1:b].decode('ascii', 'replace').strip()


def _num(rec, a, b, default=None):
    s = _ascii(rec, a, b).replace('D', 'E')
    try:
        return float(s)
    except ValueError:
        return default


def palsar_leader(data):
    """The fields of an ALOS PALSAR level 1.0 SAR leader file (bytes) that a reader needs: from the data set summary
    record the scene center (latitude, longitude, terrain height), the wavelength, the chirp (constant and linear
    terms, pulse length), the sampling rate, the range gate, the nominal PRF, the bits per sample; from the platform
    position record the state vectors (times as seconds of the record's day, positions and velocities, ECR) and the
    day. Positions follow JAXA's format description (Tables 3.3-5 and 3.3-6)."""
    recs = ceos_records(data)
    out = {}
    for seq, s1, typ, s2, s3, start, length in recs:
        rec = data[start:start + length]
        if typ == 10 and s1 == 18:                       # data set summary
            out.update(scene_lat=_num(rec, 117, 132), scene_lon=_num(rec, 133, 148), scene_heading=_num(rec, 149, 164),
                       terrain_height=_num(rec, 309, 324, 0.0) * 1e3, wavelength=_num(rec, 501, 516),
                       chirp_constant=_num(rec, 535, 550, 0.0), chirp_rate=_num(rec, 551, 566),
                       sampling_rate=_num(rec, 711, 726) * 1e6, range_gate=_num(rec, 727, 742) * 1e-6,
                       pulse_length=_num(rec, 743, 758) * 1e-6, bits_per_sample=_num(rec, 799, 806),
                       dc_bias_i=_num(rec, 819, 834), dc_bias_q=_num(rec, 835, 850), prf=_num(rec, 935, 950) * 1e-3,
                       scene_id=_ascii(rec, 21, 52), mission=_ascii(rec, 397, 412))
        elif typ == 30:                                  # platform position
            npts = int(_num(rec, 141, 144))
            year, month, day = int(_num(rec, 145, 148)), int(_num(rec, 149, 152)), int(_num(rec, 153, 156))
            t0, dt = _num(rec, 161, 182), _num(rec, 183, 204)
            frame = _ascii(rec, 205, 268)
            pv = np.array([_num(rec, 387 + 22 * k, 408 + 22 * k) for k in range(6 * npts)], np.float64).reshape(npts, 6)
            out.update(sv_time=t0 + dt * np.arange(npts), sv_pos=pv[:, :3], sv_vel=pv[:, 3:],
                       sv_day=(year, month, day), sv_frame=frame)
    if 'sampling_rate' not in out or 'sv_pos' not in out:
        raise ValueError('not an ALOS PALSAR level 1.0 leader file: data set summary or platform position record missing')
    return out


def palsar_image_header(data):
    """The SAR data file descriptor of an ALOS PALSAR level 1.0 image file (bytes): records, bits per sample, bytes
    per sample group, samples per line, prefix bytes, SAR data bytes per record, and the record length."""
    rec = data[:720]
    out = dict(records=int(_num(rec, 181, 186)), bits_per_sample=int(_num(rec, 217, 220)), bytes_per_group=int(_num(rec, 225, 228)),
               lines=int(_num(rec, 237, 244)), prefix=int(_num(rec, 277, 280)), data_bytes=int(_num(rec, 281, 288)))
    # the pixels per line (bytes 249 to 256) are blank in JAXA's level 1.0 files (the look-alikes fill them): the
    # data bytes per record over the bytes per sample group
    samples = _num(rec, 249, 256)
    out['samples'] = int(samples) if samples else out['data_bytes'] // out['bytes_per_group']
    out['record_length'] = out['prefix'] + out['data_bytes']
    return out


PALSAR_NOTCH = 0.15e6              # Hz to either side of the carrier that io.read_palsar(carrier_notch=True) sets to zero
PALSAR_HUMP = 1.5                  # dB, palsar_hump's threshold: beams with interference stood at 2.0 dB or more, scenes without at 0.1 or less


def palsar_hump(power, f, bandwidth):
    """Whether interference stands at the carrier: power [K] over frequency of range-compressed lines at the offsets f
    (Hz) from the carrier -> (height, stands). height: the mean within 50 kHz of the carrier, less the 10 kHz about it,
    where a constant offset of the samples stands, in dB over the median of windows as wide over the inner 80% of the
    band. stands: the same mean is more than PALSAR_HUMP dB over nine of ten of those windows (where a few bright points
    make the spectrum uneven, the windows are as uneven)."""
    c = np.arange(0.5e6, 0.4 * bandwidth, 0.1e6)
    at = lambda x: power[np.abs(f - x) < 0.05e6]
    w = np.array([at(x).mean() for x in np.r_[-c[::-1], c] if len(at(x))])
    if len(w) < 10 or np.count_nonzero((np.abs(f) < 0.05e6) & (np.abs(f) > 0.01e6)) < 3 or not np.median(w) > 0:
        return 0.0, False
    p = power[(np.abs(f) < 0.05e6) & (np.abs(f) > 0.01e6)].mean()
    return float(10 * np.log10(max(p, 1e-300) / np.median(w))), bool(p > 10 ** (PALSAR_HUMP / 10) * np.percentile(w, 90))


def palsar_lines(mm, header, lo, hi, samples=True):
    """Signal data records lo to hi of an ALOS PALSAR level 1.0 image file (a memory map or bytes): the per-line
    fields (line number, pixels of the line, year, day of year, milliseconds of day, PRF in Hz, the ScanSAR scan
    (beam) number, chirp length in s, slant range to the first sample in m as the record states it, window position
    in s, microseconds since the 1PPS pulse, and first_range: the slant range to the first sample from the window
    position, palsar_first_range) and the samples as complex64 [hi - lo, samples] (8-bit I and Q, the DC bias not
    removed; a ScanSAR line holds `pixels` samples and fill after them). samples=False: the fields alone (None for
    the samples)."""
    L = header['record_length']
    n = header['samples']
    recs = np.frombuffer(mm, np.uint8, count=(hi - lo) * L, offset=720 + lo * L).reshape(hi - lo, L)
    b4 = lambda a: recs[:, a - 1:a + 3].copy().view('>u4').ravel().astype(np.int64)
    fields = dict(line=b4(13), pixels=b4(25), year=b4(37), doy=b4(41), msec=b4(45), prf=b4(57) * 1e-3, scan=b4(61),
                  chirp_length=b4(69) * 1e-9, slant_range=b4(117).astype(np.float64), window=b4(121) * 1e-9,
                  # PALSAR auxiliary data (bytes 289 to 388): item 2, the microseconds since the 1PPS pulse, 20 bits of the
                  # second word (Appendix A-2)
                  pps_us=(b4(297) >> 8) & 0xFFFFF)
    fields['first_range'] = palsar_first_range(fields)
    if not samples:
        return fields, None
    raw_iq = recs[:, header['prefix']:header['prefix'] + 2 * n].reshape(hi - lo, n, 2).astype(np.float32)
    z = np.empty((hi - lo, n), np.complex64)
    z.real = raw_iq[:, :, 0]
    z.imag = raw_iq[:, :, 1]
    return fields, z


PALSAR_CHIRP = 0.05               # how far a stated rate times pulse length may lie from 14/16 of the sampling rate (palsar_chirp)


def palsar_chirp(lead, echoes):
    """The rate (Hz/s) of the chirp a level 1.0 product was sent with -> (rate, None), or (rate, what to tell of it) where the file
    does not agree with itself. PALSAR has two chirps, of 28 MHz sampled at 32 and of 14 MHz sampled at 16: rate times pulse length
    is 14/16 of the sampling rate. Of the ten products at hand the nine in FBS, FBD, WB1 and WB2 state it within 4e-8. The
    quad-pol one is 41% short: its leader and its lines state the rate of the 27 us pulse, and the pulse is of 16 us. There the
    echoes decide, whose spectrum is as wide as the chirp: they fill the band between the two widths as densely as the inner band
    (to 0.1 dB in all four channels, and 11 dB more than what lies beyond 14 MHz), or they do not, and the stated rate stays.
    echoes: a function that gives (map, header) of the image file whose echoes are asked, 1,024 lines spread over all of it."""
    k, T, fs = abs(lead['chirp_rate']), lead['pulse_length'], lead['sampling_rate']
    full = 14 / 16 * fs
    if min(abs(fs - 16e6), abs(fs - 32e6)) > 1.0 or abs(k * T / full - 1) <= PALSAR_CHIRP:
        return k, None
    mm, header = echoes()
    P, n = header['records'], 1024
    rows = np.unique(np.linspace(0, P - 1, min(P, 1024)).astype(np.int64))
    z = np.concatenate([palsar_lines(mm, header, int(i), int(i) + 1)[1][:, :n] for i in rows])
    power = np.mean(np.abs(np.fft.fft(z - z.mean(), n, axis=1)) ** 2, axis=0)
    f = np.abs(np.fft.fftfreq(n, 1 / fs))
    lo, hi = sorted((0.5 * k * T, 0.5 * full))
    between = np.median(power[(f > lo + 0.1 * (hi - lo)) & (f < hi - 0.1 * (hi - lo))])
    filled = between > 10 ** -0.1 * np.median(power[(f > 0.03 * fs) & (f < 0.9 * lo)])               # (within 1 dB)
    says = (f"{lead['scene_id']}: the file states a chirp of {k / 1e9:.1f} GHz/s over {T * 1e6:.0f} us, {k * T / 1e6:.1f} MHz, where PALSAR's has "
            f'{full / 1e6:.0f} MHz at a sampling rate of {fs / 1e6:.0f} MHz')
    if filled != (k * T < full):
        return k, says + (f', {full / T / 1e9:.1f} GHz/s. Its echoes do not show that band either, so they are range compressed at the rate '
                          'stated: the two disagree, and the image may be out of focus in range')
    return full / T, says + (f'. Its echoes have those {full / 1e6:.0f} MHz, so they are range compressed at {full / T / 1e9:.1f} GHz/s. Images that '
                             'FastSAR 1.0.0 or earlier made of this product are out of focus in range')


def palsar_filling(mm, header, stated):
    """The number of samples of filling, I = Q = 0, at the end of every line of a stripmap ALOS PALSAR level 1.0 image file (a
    memory map or bytes): the length of the run of zeros up to the line's end that most lines have (34 samples in the FBD products
    looked at, 24 in FBS, none in quad-pol, in all but one line in 10,000). A longer run ends in echo that both channels clip at the
    bottom of their scale, which is I = Q = 0 as well. stated: the pixels the lines state, within which there is no filling (0: no
    count stated)."""
    P, n, L = header['records'], header['samples'], header['record_length']
    if not 0 <= stated < n:
        return 0
    recs = np.frombuffer(mm, np.uint8, count=P * L, offset=720).reshape(P, L)
    end, w = header['prefix'] + 2 * n, n - stated if stated else min(n, 256)
    while True:
        some = (recs[:, end - 2 * w:end].reshape(P, w, 2) != 0).any(2)[:, ::-1]          # from the line's end
        run = np.where(some.any(1), np.argmax(some, axis=1), w)
        most = int(np.argmax(np.bincount(run)))
        if stated or most < w or w == n:
            return most
        w = min(n, 4 * w)


def palsar_first_range(fields):
    """The slant range (m) [n] to the first sample of each line of a PALSAR level 1.0 image file from its prefix
    fields (palsar_lines' slant_range, window and prf): c / 2 times the data window position (whole nanoseconds,
    bytes 121 to 124) plus the whole pulse intervals that precede it, which the stated slant range to the first
    sample (bytes 117 to 120) tells. The stated range is in whole meters, rounded from this one, so it misplaces each
    window by up to half a meter of slant range (about a meter on the ground at ScanSAR's incidence) and by another
    amount wherever the window steps: on a WB2 scene beam 2's stated range was 0.57 m beyond the window's and beam 3's
    0.32 m short of it, and the two beams' images lay 1.04 m apart across the track where they overlap (0.15 m with
    the window's). The pulse interval is 1 / PRF, taken as the whole multiple of 10 ns that the PRF field (whole
    millihertz) rounds where there is one (PALSAR's intervals are whole microseconds: 598 us is 1672.241 Hz). A line
    whose window position is zero, or gives a range more than a meter from the stated one, keeps the stated range."""
    sr = np.asarray(fields['slant_range'], np.float64)
    w = np.asarray(fields['window'], np.float64)
    prf = np.asarray(fields['prf'], np.float64)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        pri = 1.0 / prf
        whole = np.round(pri * 1e8) * 1e-8
        pri = np.where(np.abs(whole - pri) <= 0.5e-3 / prf ** 2, whole, pri)
        rank = np.round((2.0 * sr / C - w) / pri)
        r = 0.5 * C * (w + rank * pri)
    ok = np.isfinite(r) & (w > 0) & (rank >= 0) & (np.abs(r - sr) <= 1.0)
    return np.where(ok, r, sr)


def palsar_line_times(fields, day):
    """Times [n] (s of the platform position record's day, (year, month, day)) of signal data records from their
    prefix fields (palsar_lines): the millisecond field refined by the microsecond counter since the 1PPS pulse when
    the file has it, else the first line's time and the line count over the PRF. -> times, a note."""
    import datetime
    y, mo, d = day
    doy0 = datetime.date(y, mo, d).timetuple().tm_yday
    day_shift = (fields['year'] - y) * 365 + (fields['doy'] - doy0)       # same day in practice
    ut = fields['msec'] * 1e-3 + 86400.0 * day_shift
    # the millisecond field is too coarse (a millisecond is 7.5 m along track): the microsecond counter since the
    # 1PPS pulse refines it when present, else the line number and PRF
    us = fields['pps_us'] * 1e-6
    if np.any(us) and np.all(us < 1.0):
        fine = np.floor(ut) + us
        fine += np.where(fine - ut > 0.5, -1.0, np.where(ut - fine > 0.5, 1.0, 0.0))
        return fine, 'line times from the 1PPS microsecond counter'
    return (ut[0] + (fields['line'] - fields['line'][0]) / fields['prf'],
            'line times from the first line and the PRF (no microsecond counter)')


def palsar_burst_table(fields):
    """The bursts of an ALOS PALSAR ScanSAR (WB1, WB2) level 1.0 image file from the prefix fields of all its lines
    (palsar_lines): one dict per run of lines of one scan (beam) number, in file order, with index, beam (the scan
    number, 1 nearest), first (line index), lines, prf (Hz), samples (pixels per line), slant_range (m, to the first
    sample, of the burst's valid lines: palsar_first_range), rank (the pulse intervals an echo spans, floor(2 r PRF
    / c)) and valid
    ((first, last + 1) line indices of the echoes of the burst's own pulses). The radar switches beam and PRF from
    one line to the next, and a line records the echo of the pulse sent `rank` intervals before it: the first
    `rank` lines of a burst hold echoes of the previous beam's pulses through the new beam and are left out."""
    scan = np.asarray(fields['scan'])
    n = len(scan)
    cuts = np.r_[0, np.nonzero(np.diff(scan))[0] + 1, n]
    out = []
    for i, (a, e) in enumerate(zip(cuts[:-1], cuts[1:])):
        a, e = int(a), int(e)
        prf = float(fields['prf'][a])
        r0 = float((fields['first_range'] if 'first_range' in fields else palsar_first_range(fields))[e - 1])
        rank = int(np.floor(2.0 * r0 / C * prf))
        out.append(dict(index=i, beam=int(scan[a]), first=a, lines=e - a, prf=prf, samples=int(fields['pixels'][a]),
                        slant_range=r0, rank=rank, valid=(min(a + rank, e), e)))
    return out


# ------------------------------------------------------------------------------------- CEOS leaders (ERS, RADARSAT)

_EARTH_RATE = 7.2921158553e-5      # rad/s
_EARTH_MU = 3.986004418e14          # m^3/s^2


def orbit_eccentricity(pos, vel):
    """The eccentricity of the Keplerian orbit through inertial state vectors pos [..., 3] (m) and vel [..., 3]
    (m/s)."""
    pos, vel = np.asarray(pos, np.float64), np.asarray(vel, np.float64)
    h = np.cross(pos, vel)
    e = np.cross(vel, h) / _EARTH_MU - pos / np.linalg.norm(pos, axis=-1, keepdims=True)
    return np.linalg.norm(e, axis=-1)


def ceos_state_vectors(rec):
    """The platform position record of a CEOS leader (bytes): dict(time [n] (s of the day), pos [n, 3] (m), vel
    [n, 3] (m/s), day (year, month, day), frame, hour_angle (degrees, or None), rotated (turned from an inertial
    frame), note (how a record that departs from its format was read, or '')). Positions written in km and
    velocities in mm/s or km/s (RADARSAT's products) are brought to m and m/s by their magnitudes; vectors of an
    inertial frame are rotated to the Earth-fixed frame by the record's Greenwich hour angle, which holds at the
    first vector's time, advanced at the sidereal rate (the velocities lose the Earth's rotation).
    A record of one vector needs no time interval (the ascending node vector of CCRS's ERS products leaves it
    blank); several vectors without one raise ValueError, as do the other fields a record cannot do without. A
    record that names an inertial frame but gives no hour angle (CCRS's ERS products) cannot be turned: its
    vectors are read as Earth-fixed when their speed says they are (the orbit through them is circular to e < 0.01
    with the Earth's rotation added to the velocities, and not without it), and refused otherwise."""
    npts = _num(rec, 141, 144)
    if not npts or npts < 1:
        raise ValueError('the platform position record gives no number of data points (bytes 141 to 144)')
    npts = int(npts)
    day = tuple(_num(rec, a, a + 3) for a in (145, 149, 153))
    if None in day:
        raise ValueError('the platform position record gives no date of its first data point (bytes 145 to 156)')
    day = tuple(int(v) for v in day)
    t0, dt = _num(rec, 161, 182), _num(rec, 183, 204)
    if t0 is None:
        raise ValueError('the platform position record gives no time of its first data point (seconds of day, bytes 161 to 182)')
    if dt is None and npts > 1:
        raise ValueError(f'the platform position record holds {npts} data points but no time interval between them '
                         '(bytes 183 to 204); give the orbit (read_ers orbit=)')
    frame = _ascii(rec, 205, 268)
    gha = _num(rec, 269, 290)
    vals = [_num(rec, 387 + 22 * k, 408 + 22 * k) for k in range(6 * npts)]
    if None in vals:
        raise ValueError(f'the platform position record lacks data point {vals.index(None) // 6 + 1} of {npts} '
                         f'(bytes {387 + 22 * vals.index(None)} on)')
    pv = np.array(vals, np.float64).reshape(npts, 6)
    pos, vel = pv[:, :3].copy(), pv[:, 3:].copy()
    rmag, vmag = np.linalg.norm(pos, axis=1).mean(), np.linalg.norm(vel, axis=1).mean()
    if rmag < 1e5:
        pos *= 1e3                                   # km
    if vmag > 1e5:
        vel *= 1e-3                                  # mm/s
    elif vmag < 100.0:
        vel *= 1e3                                   # km/s
    t = t0 + (dt or 0.0) * np.arange(npts)
    inertial = 'INERTIAL' in frame.upper() and 'ROTAT' not in frame.upper()
    note = ''
    if inertial and (gha is None or gha <= -99.0):
        om = np.array([0.0, 0.0, _EARTH_RATE])
        e_fixed = float(orbit_eccentricity(pos, vel + np.cross(om, pos)).max())
        e_inert = float(orbit_eccentricity(pos, vel).max())
        if not (e_fixed < 0.01 <= e_inert):
            raise ValueError(f'state vectors in an inertial frame ({frame!r}) without a Greenwich mean hour angle '
                             '(bytes 269 to 290)')
        inertial = False
        note = (f'the platform position record names an inertial frame without an hour angle; its vectors are '
                f'Earth-fixed by their speed (orbit eccentricity {e_fixed:.4f} so read, {e_inert:.3f} as inertial)')
    if inertial:
        om = _EARTH_RATE
        th = np.radians(gha) + om * (t - t[0])
        c, s_ = np.cos(th), np.sin(th)
        x, y = c * pos[:, 0] + s_ * pos[:, 1], -s_ * pos[:, 0] + c * pos[:, 1]
        vx, vy = c * vel[:, 0] + s_ * vel[:, 1] + om * y, -s_ * vel[:, 0] + c * vel[:, 1] - om * x
        pos, vel = np.stack([x, y, pos[:, 2]], 1), np.stack([vx, vy, vel[:, 2]], 1)
    return dict(time=t, pos=pos, vel=vel, day=day, frame=frame, hour_angle=gha, rotated=inertial, note=note)


def _utc_seconds(stamp, day):
    """Seconds of `day` (year, month, day) of a CEOS time 'YYYYMMDDhhmmssttt'."""
    import datetime
    stamp = stamp.strip()
    d = datetime.date(int(stamp[0:4]), int(stamp[4:6]), int(stamp[6:8])) - datetime.date(*day)
    frac = stamp[14:]
    return d.days * 86400.0 + int(stamp[8:10]) * 3600.0 + int(stamp[10:12]) * 60.0 + int(stamp[12:14]) + (int(frac) / 10 ** len(frac) if frac else 0.0)


# ---------------------------------------------------------------------------------------------- CEOS (ERS-1/2 raw)

ERS_CARRIER = 5.300e9               # Hz, the AMI's SAR carrier
ERS_SAMPLING = 18.962468e6          # Hz, complex sampling rate
ERS_UNIT = 4.0 / ERS_SAMPLING       # s, the unit of the PRI and sampling window start codes (ESA's spec rounds it to 210.94 ns)
ERS_RANK = 9                        # pulse intervals between a pulse and the window that samples its echo
ERS_RANGE_DELAY = 6.622e-6          # s, electronic delay of the window (Mohr and Madsen 2001)
ERS_CHIRP_RATE = 4.18988e11         # Hz/s: the rate ERS-2's echoes compress best with (15.55 MHz over 37.12 us is
                                    # 4.189e11), where ESA's leaders annotate 4.17788e11 and ASF's none (io.read_ers)


def ers_leader(data):
    """The fields of an ERS-1/2 SAR raw (CEOS) leader file (bytes) a reader needs: from the data set summary record
    the mission, the pulse length (s), the chirp rate (Hz/s; twice the quadratic phase coefficient, None when the
    leader leaves it zero as ASF's does), the sampling rate, the PRF, the satellite clock (binary time code, its UTC
    and the clock step in s), the processing facility and system, the scene id and center time; from the platform
    position record the state vectors (ceos_state_vectors) and sv_note, how they were read when the record departs
    from its format. ESA, ERS SAR.RAW CCT and EXABYTE format specifications (ER-IS-EPO-GS-5902.1, issue 3.0, 1998),
    Tables 5 and 7. Three layouts are known: ESA's (ESRIN's VMP; 28,228 bytes: data set summary, platform position
    with five Earth-fixed vectors and two facility records), ASF's level 0 (the same layout) and CCRS's (the
    Gatineau station, 'GTS - ERS'; 13,776 bytes: a data set summary of 4,096 bytes and a platform position record
    of 8,960 bytes holding one vector, at the ascending node, labelled inertial, without interval or hour angle).
    A sampling rate that rounds the instrument's 18.962468 MHz (CCRS writes 18.96) is taken as the instrument's, the
    leader's kept as sampling_rate_leader: the window start and PRI codes count four of its periods, and the
    rounding would move the first sample by 110 m."""
    recs = ceos_records(data)
    out = {}
    for seq, s1, typ, s2, s3, start, length in recs:
        rec = data[start:start + length]
        if typ == 10 and length >= 1886 and 'sampling_rate' not in out:          # data set summary
            quad = _num(rec, 647, 662, 0.0) or 0.0
            fs = (_num(rec, 711, 726) or ERS_SAMPLING / 1e6) * 1e6
            out.update(scene_id=_ascii(rec, 37, 68), center_time=_ascii(rec, 69, 100), mission=_ascii(rec, 397, 412),
                       wavelength=_num(rec, 501, 516), chirp_rate=2.0 * quad if quad else None, sampling_rate_leader=fs,
                       sampling_rate=ERS_SAMPLING if 1.0 < abs(fs - ERS_SAMPLING) < 1e4 else fs,
                       pulse_length=(_num(rec, 743, 758) or 37.12) * 1e-6,
                       prf=_num(rec, 935, 950), clock_code=_num(rec, 983, 998), clock_utc=_ascii(rec, 999, 1030),
                       clock_step=(_num(rec, 1031, 1038) or 3906250.0) * 1e-9, facility=_ascii(rec, 1047, 1062),
                       system=_ascii(rec, 1063, 1070), first_line_time=_ascii(rec, 1815, 1838),
                       first_pixel_time=_num(rec, 1767, 1782))
        elif typ == 30 and 'sv_pos' not in out:
            sv = ceos_state_vectors(rec)
            out.update(sv_time=sv['time'], sv_pos=sv['pos'], sv_vel=sv['vel'], sv_day=sv['day'], sv_frame=sv['frame'], sv_rotated=sv['rotated'],
                       sv_note=sv['note'])
    if 'sampling_rate' not in out or 'sv_pos' not in out:
        raise ValueError('not an ERS SAR raw leader file: data set summary or platform position record missing')
    return out


_ERS_AUX = (202, 192, 206, 190)     # 0-based offsets of the auxiliary data's fixed code 0xAA in ERS raw records: ESA's
                                    # and ASF's (Table 11: byte 203), CCRS's (193), and two that GMTSAR's
                                    # ers_line_fixer lists for other stations (207, 191), tried first in that order


def ers_layout(mm, check=64):
    """The record layout of an ERS-1/2 SAR raw (CEOS) data file (a memory map or bytes), from its file descriptor
    record and its first `check` signal records: dict(descriptor (bytes of the descriptor record), record (bytes per
    signal record, the descriptor's bytes 187 to 192, checked against the first record's own length), records (in
    the file), declared (the descriptor's count, bytes 181 to 186), samples (I and Q pairs per line), data (0-based
    offset of the first sample in a record: the record less its suffix, bytes 289 to 292, and its SAR data, bytes 281
    to 288), suffix, aux (0-based offset of the auxiliary data's fixed code 0xAA)).
    The auxiliary data (ER-IS-EPO-GS-5902.1, Table 11: the fixed code, the on-board time counter, the activity
    task, the image format counter, the window start and PRI codes) lie at byte 203 in ESA's and ASF's records
    (11,644 bytes) and at byte 193 in CCRS's (12,060 bytes, 416 bytes of zero suffix after the samples, no IDHT
    header): they are found where the fixed code holds in nine lines of ten, the format counter steps by one and the
    PRI code gives a PRF of 1.5 to 1.8 kHz. ValueError when the file is not one of these."""
    if len(mm) < 720 or int(mm[5]) != 192:
        raise ValueError('not a CEOS data file: no file descriptor record')
    D = int.from_bytes(bytes(mm[8:12]), 'big')
    desc = bytes(mm[:D])
    L = _num(desc, 187, 192)
    first = int.from_bytes(bytes(mm[D + 8:D + 12]), 'big') if len(mm) >= D + 12 else 0
    if L is None:
        L = first
    L = int(L)
    if L != first:
        raise ValueError(f'the descriptor gives signal records of {L} bytes (bytes 187 to 192), the first record says {first}')
    if L < 1024 or len(mm) < D + 2 * L:
        raise ValueError(f'not an ERS raw data file (records of {L} bytes, {len(mm)} bytes in all)')
    nbytes, suffix = _num(desc, 281, 288), _num(desc, 289, 292)
    nbytes, suffix = int(nbytes or 2 * ((L - 412) // 2)), int(suffix or 0)
    data = L - suffix - nbytes
    if data < 224 or nbytes < 2:
        raise ValueError(f'the descriptor gives {nbytes} bytes of SAR data and a suffix of {suffix} in records of {L} bytes')
    records = (len(mm) - D) // L
    k = min(check, records)
    recs = np.frombuffer(mm, np.uint8, count=k * L, offset=D).reshape(k, L)
    aux = None
    for a in _ERS_AUX + tuple(o for o in range(12, data - 16) if o not in _ERS_AUX):
        b4 = recs[:, a + 8:a + 12].copy().view('>u4').ravel().astype(np.int64) & 0xFFFFFF
        prf = 1.0 / ((recs[:, a + 14:a + 16].copy().view('>u2').ravel() + 2.0) * ERS_UNIT)
        if np.mean(recs[:, a] == 0xAA) >= 0.9 and (k < 2 or np.median(np.diff(b4)) == 1) and 1500.0 < np.median(prf) < 1800.0:
            aux = a
            break
    if aux is None:
        raise ValueError('no ERS auxiliary data in the signal records (the fixed code 0xAA followed by the on-board time, '
                         'the image format counter and the PRI code): not an ERS raw data file, or a layout not known')
    return dict(descriptor=D, record=L, records=records, declared=int(_num(desc, 181, 186) or 0), samples=nbytes // 2,
                data=data, suffix=suffix, aux=aux)


def ers_lines(mm, lo, hi, samples=True, layout=None):
    """Signal data records lo to hi (counted after the file descriptor record) of an ERS-1/2 SAR raw data file (a
    memory map or bytes) of the given layout (ers_layout, found when None). -> fields (icu: the on-board time
    counter, 1/256 s; activity: the activity task byte; ifc: the image format counter, 24 bits; swst and pri: the
    sampling window start time and pulse repetition interval codes) and the samples as complex64 [hi - lo, 5616]
    (5-bit I and Q, the bias of 15.5 not removed). ER-IS-EPO-GS-5902.1, Table 11: in ESA's records bytes 205 to
    208, 209, 211 to 214, 215 to 216, 217 to 218 and from 413."""
    lay = ers_layout(mm) if layout is None else layout
    L, n, a = lay['record'], lay['samples'], lay['aux']
    recs = np.frombuffer(mm, np.uint8, count=(hi - lo) * L, offset=lay['descriptor'] + lo * L).reshape(hi - lo, L)
    b4 = lambda o: recs[:, o:o + 4].copy().view('>u4').ravel().astype(np.int64)
    b2 = lambda o: recs[:, o:o + 2].copy().view('>u2').ravel().astype(np.int64)
    fields = dict(icu=b4(a + 2), activity=recs[:, a + 6].astype(np.int64), ifc=b4(a + 8) & 0xFFFFFF, swst=b2(a + 12), pri=b2(a + 14))
    if not samples:
        return fields, None
    iq = recs[:, lay['data']:lay['data'] + 2 * n].reshape(hi - lo, n, 2).astype(np.float32)
    z = np.empty((hi - lo, n), np.complex64)
    z.real = iq[:, :, 0]
    z.imag = iq[:, :, 1]
    return fields, z


def steady_code(code, least=16):
    """A per-line instrument code that holds for long runs (window start, PRI) with the corrupt values of single
    lines replaced: runs shorter than `least` lines take the value of the run before them (the first run that long,
    for the file's first lines)."""
    code = np.asarray(code).copy()
    cuts = np.r_[0, np.nonzero(np.diff(code))[0] + 1, len(code)]
    runs = [(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:])]
    good = [r for r in runs if r[1] - r[0] >= least]
    if not good:
        vals, cnt = np.unique(code, return_counts=True)
        code[:] = vals[np.argmax(cnt)]
        return code
    last = code[good[0][0]]
    for a, b in runs:
        if b - a >= least:
            last = code[a]
        else:
            code[a:b] = last
    return code


def ers_line_times(icu, ifc, pri, clock_code, clock_utc_s, clock_step):
    """Times [n] (s, on the scale of clock_utc_s) of the lines of an ERS raw file from the on-board counter icu [n]
    (which advances every clock_step, 1/256 s, and is latched into the lines every fourth pulse interval), the
    image format counter ifc [n] and the pulse interval pri (s): the lines are pri apart by their format counts,
    and the first line's time is the latest that no line's counter contradicts, max(counter time - format count *
    pri): a counter reads the time of its last tick, never later than the line that carries it."""
    icu, ifc = np.asarray(icu, np.int64), np.asarray(ifc, np.int64)
    k = (ifc - ifc[0]) % (1 << 24)
    k = np.where(k > (1 << 23), k - (1 << 24), k)
    t = clock_utc_s + ((icu - int(clock_code)) % (1 << 32)) * clock_step
    d = t - k * pri                                       # each within one tick and one latch period below the first line's time
    ok = np.abs(d - np.median(d)) < 4.0 * clock_step      # corrupt counters and format counts aside
    t0 = np.max(d[ok])
    return t0 + k * pri, k


def propagate_orbit(t_sv, pos, vel, times):
    """Earth-fixed positions and velocities at `times` (s, the scale of t_sv) from sparse state vectors t_sv [n],
    pos [n, 3], vel [n, 3] (ECF, m and m/s): each time is reached from the nearest state vector by integrating the
    motion under the Earth's central gravity and its oblateness (J2) in the frame that coincides with the
    Earth-fixed one at that vector's time (fourth-order Runge-Kutta, steps of at most 2 s), then turned back.
    For leaders whose vectors are minutes apart (RADARSAT-1's CDPF products: 8 minutes), where interpolation
    between them is kilometers off. -> pos [m, 3], vel [m, 3]."""
    mu, re, j2, om = 3.986004418e14, 6378137.0, 1.08262668e-3, 7.2921158553e-5
    t_sv, pos, vel, times = (np.asarray(a, np.float64) for a in (t_sv, pos, vel, times))

    def acc(r):
        d = np.linalg.norm(r)
        zz = (r[2] / d) ** 2
        k = 1.5 * j2 * mu * re ** 2 / d ** 5
        return -mu * r / d ** 3 + k * np.array([r[0] * (5 * zz - 1), r[1] * (5 * zz - 1), r[2] * (5 * zz - 3)])

    out_p, out_v = np.empty((len(times), 3)), np.empty((len(times), 3))
    w = np.array([0.0, 0.0, om])
    for i, t in enumerate(times):
        j = int(np.argmin(np.abs(t_sv - t)))
        r, v = pos[j].copy(), vel[j] + np.cross(w, pos[j])
        dt = t - t_sv[j]
        steps = max(1, int(np.ceil(abs(dt) / 2.0)))
        h = dt / steps
        for _ in range(steps):
            k1r, k1v = v, acc(r)
            k2r, k2v = v + 0.5 * h * k1v, acc(r + 0.5 * h * k1r)
            k3r, k3v = v + 0.5 * h * k2v, acc(r + 0.5 * h * k2r)
            k4r, k4v = v + h * k3v, acc(r + h * k3r)
            r = r + h / 6.0 * (k1r + 2 * k2r + 2 * k3r + k4r)
            v = v + h / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        th = om * dt
        c, s_ = np.cos(th), np.sin(th)
        Rz = np.array([[c, s_, 0.0], [-s_, c, 0.0], [0.0, 0.0, 1.0]])
        out_p[i] = Rz @ r
        out_v[i] = Rz @ v - np.cross(w, out_p[i])
    return out_p, out_v


# ---------------------------------------------------------------------------------------------- CEOS (RADARSAT-1 raw)

RSAT_CARRIER = 5.300e9              # Hz
RSAT_OSCILLATOR = 129.2683e6        # Hz, the satellite's master oscillator: the ADC rates are 1/4, 1/7 and 1/10 of it
RSAT_RANGE_DELAY = 4.04e-6          # s, electronic delay of the receive window (ASF, from the Delta Junction reflectors)
RSAT_PULSE = 42.0e-6                # s, nominal pulse length
RSAT_REPLICA = 44.559e-6            # s, length of the replica window recorded with every eighth line
RSAT_CHIRP_RATE = {0: -7.214e11, 1: -4.1619e11, 2: -2.7931e11}       # Hz/s by ADC rate code (30.3, 17.5 and 11.7 MHz pulses)
RSAT_BEAMS = {1: 'S1', 2: 'S2', 3: 'S3', 4: 'S4', 5: 'S5', 6: 'S6', 7: 'S7', 8: 'W1', 9: 'W2', 10: 'W3',
              16: 'F1', 17: 'F2', 18: 'F3', 19: 'F4', 20: 'F5'}
RSAT_INCIDENCE = {'S1': 23.5, 'S2': 27.5, 'S3': 33.5, 'S4': 37.0, 'S5': 39.0, 'S6': 43.5, 'S7': 47.0, 'W1': 25.5, 'W2': 35.0,
                  'W3': 42.0, 'F1': 38.5, 'F2': 40.5, 'F3': 42.5, 'F4': 44.5, 'F5': 46.5}    # degrees at mid swath, nominal


def rsat_leader(data):
    """The fields of a RADARSAT-1 raw (CEOS) leader a reader needs: the mission, the look side from the clock angle
    (+90 degrees right, -90 left), the scene id, and the state vectors of the platform position record
    (ceos_state_vectors: CDPF products give them in an inertial frame, in m and mm/s, 8 minutes apart; ASF's in km
    and m/s). The radar's parameters are not in the leader of a raw product: they are in the auxiliary data of
    every line. RADARSAT International, RADARSAT-1 Data Products Specifications, RSI-GS-026 rev. 3/0, Appendix B."""
    out = {}
    for seq, s1, typ, s2, s3, start, length in ceos_records(data):
        rec = data[start:start + length]
        if typ == 10 and 'mission' not in out and length >= 1100:
            clock = _num(rec, 477, 484, 90.0)
            out.update(mission=_ascii(rec, 397, 412), scene_id=_ascii(rec, 21, 36) or _ascii(rec, 37, 68), side='left' if (clock or 90.0) < 0 else 'right')
        elif typ == 30 and 'sv_pos' not in out:
            sv = ceos_state_vectors(rec)
            out.update(sv_time=sv['time'], sv_pos=sv['pos'], sv_vel=sv['vel'], sv_day=sv['day'], sv_frame=sv['frame'], sv_rotated=sv['rotated'],
                       sv_note=sv['note'])
    if 'mission' not in out or 'sv_pos' not in out:
        raise ValueError('not a RADARSAT-1 raw leader file: data set summary or platform position record missing')
    return out


def rsat_aux(aux):
    """The fields of RADARSAT-1's auxiliary data, aux [n, 50] uint8 (the 50 bytes after the 192-byte prefix of each
    signal data record): imaging (the payload is imaging), beam (the beam sequence's first beam code: 1 to 7 S1 to
    S7, 8 to 10 W1 to W3, 16 to 20 F1 to F5), beams (the number of beams: more than 1 is ScanSAR), adc (the ADC
    rate code: 0, 1, 2 for the oscillator over 4, 7, 10), prf_code (13 bits; the interval is (2 + code) 6 sample
    periods), start_code (12 bits; the window opens (5 + code) 6 sample periods after a pulse), duration_code
    (12 bits; 8 floor(((code + 1) 6 - 2) / 8) samples), seconds (the time stamp, s of the day), replica (the line
    carries the pulse replica ahead of its echo) and agc (the receiver's attenuation in dB: the 6-bit setting, less
    24 above 31). Bit positions from the X-band interface as ASF's and the Cumming and Wong CD's readers decode it."""
    a = np.asarray(aux, np.int64)
    code = a[:, 49] & 0x3F
    return dict(imaging=((a[:, 8] >> 5) & 0x7) == 0x4, beam=((a[:, 18] << 8) | a[:, 19]) & 0x1F, beams=((a[:, 22] & 0xC0) >> 6) + 1,
                adc=(a[:, 22] & 0x30) >> 4, prf_code=(a[:, 25] << 5) | ((a[:, 26] & 0xF8) >> 3),
                start_code=(a[:, 27] << 4) | ((a[:, 28] & 0xF0) >> 4), duration_code=(a[:, 29] << 4) | ((a[:, 30] & 0xF0) >> 4),
                seconds=(((a[:, 44] & 0x1F) << 12) + (a[:, 45] << 4) + ((a[:, 46] & 0xF0) >> 4)
                         + 1e-3 * (((a[:, 46] & 0x0F) << 6) + ((a[:, 47] & 0xFC) >> 2)) + 1e-6 * (((a[:, 47] & 0x03) << 8) + a[:, 48])),
                replica=((a[:, 49] & 0x40) >> 6).astype(bool), agc=(code - 24 * (code > 31)).astype(np.float64))


def rsat_records(mm):
    """The signal data records of a RADARSAT-1 raw data file (a memory map or bytes): their start offsets and
    lengths (the records after the file descriptor; each record's header gives its own length, which grows on the
    lines that carry the replica), the acquisition year and day of year of the first (prefix bytes 37 to 44), and
    the auxiliary data [n, 50]."""
    size = len(mm)
    pos = int.from_bytes(bytes(mm[8:12]), 'big')              # past the file descriptor record
    starts, lengths = [], []
    while pos + 242 <= size:
        ln = int.from_bytes(bytes(mm[pos + 8:pos + 12]), 'big')
        if ln < 242 or pos + ln > size:
            break
        starts.append(pos), lengths.append(ln)
        pos += ln
    if not starts:
        raise ValueError('no signal data records')
    starts, lengths = np.array(starts, np.int64), np.array(lengths, np.int64)
    buf = np.frombuffer(mm, np.uint8)
    aux = buf[(starts[:, None] + 192 + np.arange(50)[None, :])]
    first = bytes(mm[starts[0]:starts[0] + 48])
    return starts, lengths, (int.from_bytes(first[36:40], 'big'), int.from_bytes(first[40:44], 'big')), aux


_RSAT_LUT = (np.r_[np.arange(8), np.arange(-8, 0)] + 0.5).astype(np.float32)      # 4-bit two's complement, mid-rise


def rsat_samples(mm, start, skip, n):
    """n complex samples of one record that starts at byte `start`, after `skip` bytes of replica: I and Q bytes
    that hold 4-bit two's complement values (0 to 7, then -8 to -1), decoded to value + 0.5. -> complex64 [n]."""
    b = np.frombuffer(mm, np.uint8, count=2 * n, offset=int(start) + 242 + int(skip)) & 0x0F
    v = _RSAT_LUT[b]
    return (v[0::2] + 1j * v[1::2]).astype(np.complex64)


def fit_chirp(rep, fs, nominal=None):
    """A linear FM pulse from a recorded replica rep [m] (complex, at the rate fs): the part of the window the pulse
    occupies (where the smoothed amplitude is above 0.4 of its largest), and the rate that best removes the pulse's
    sweep: the replica times the conjugate of a trial chirp is a tone when the rate is right, and the rate is the
    one whose product has the highest spectral peak, searched within 4% of `nominal` (Hz/s; without it, of the rate
    the mean second difference of the phase gives) and refined by a parabola through the peak.
    -> (rate in Hz/s, pulse length in s), or None when the replica holds no clear pulse."""
    rep = np.asarray(rep, np.complex128)
    a = np.abs(rep)
    if a.size < 64 or a.max() <= 0:
        return None
    sm = np.convolve(a, np.ones(16) / 16.0, 'same')
    on = np.nonzero(sm > 0.4 * sm.max())[0]
    i0, i1 = int(on[0]), int(on[-1]) + 1
    if i1 - i0 < 64:
        return None
    seg = rep[i0:i1]
    t = (np.arange(i0, i1) - 0.5 * (i0 + i1 - 1)) / fs
    if nominal is None:
        d2 = np.angle(np.sum(seg[2:] * np.conj(seg[1:-1]) * np.conj(seg[1:-1] * np.conj(seg[:-2]))))
        nominal = float(d2) * fs * fs / (2.0 * np.pi)
        if nominal == 0:
            return None
    trial = nominal * np.linspace(0.96, 1.04, 81)
    nfft = 4 * (1 << int(np.ceil(np.log2(len(seg)))))
    score = np.array([np.abs(np.fft.fft(seg * np.exp(-1j * np.pi * k * t * t), nfft)).max() for k in trial])
    j = int(np.argmax(score))
    if j in (0, len(trial) - 1):
        return None
    d = score[j - 1] - 2 * score[j] + score[j + 1]
    rate = trial[j] + (0.5 * (score[j - 1] - score[j + 1]) / d if d != 0 else 0.0) * (trial[1] - trial[0])
    return float(rate), (i1 - i0) / fs


def broadside_doppler(pos, vel, r, side, wavelength, height=0.0):
    """The Doppler frequency (Hz) of the ground at slant range r for an antenna that looks perpendicular to the
    satellite's inertial velocity (a platform that is not yaw steered, as RADARSAT-1): pos, vel [P, 3] Earth-fixed
    position and velocity. The Earth's rotation carries the ground across that plane, which gives a centroid of
    several kHz away from the equator-crossing geometry where it vanishes. -> [P]."""
    om = np.array([0.0, 0.0, 7.2921158553e-5])
    pos, vel = np.asarray(pos, np.float64), np.asarray(vel, np.float64)
    vi = vel + np.cross(om, pos)
    p = zero_doppler_points(pos, vi, r, side, height=height)
    u = (p - pos) / np.linalg.norm(p - pos, axis=1, keepdims=True)
    return 2.0 / wavelength * np.sum(vel * u, 1)


def nominal_range(pos, incidence_deg):
    """The slant range (m) from a satellite at pos [3] (ECF) to the ground seen at the given incidence angle, on a
    sphere of the ellipsoid's radius under the satellite."""
    from .io import ecf_to_geodetic, geodetic_to_ecf
    lat, lon, _ = ecf_to_geodetic(np.asarray(pos, np.float64))
    re = float(np.linalg.norm(geodetic_to_ecf(lat, lon, 0.0)))
    rs = float(np.linalg.norm(pos))
    th = np.radians(incidence_deg)
    look = np.arcsin(re * np.sin(th) / rs)
    return re * np.sin(th - look) / np.sin(look)
