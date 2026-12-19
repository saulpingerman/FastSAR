"""Synthetic spotlight SAR collects in float64: geometry, scenes, phase history.

The phase history follows the CPHD convention of motion compensation to the
scene center:  S[p, k] = sum_n sigma_n exp(-j 4 pi f_k dR_pn / c)  with
dR_pn = |x_n - a_p| - |a_p|.  It is synthesised with a type-1 NUFFT per pulse
(finufft), which is exact to the tolerance asked for (1e-12, or the number of
samples times machine epsilon where that is larger) and makes million-scatterer
clutter scenes cheap.
"""
from dataclasses import dataclass

import numpy as np
from . import _deps
from . import _warnings

__all__ = ['Collect', 'make_collect', 'simulate', 'simulate_brute', 'add_noise', 'enu_axes', 'to_ecf', 'from_ecf',
           'beam_gain', 'write_cphd', 'write_nisar', 'write_palsar', 'write_palsar_scansar', 'write_ers',
           'write_radarsat1', 'write_sentinel1', 'write_sentinel1_tops']

C = 299792458.0


@dataclass
class Collect:
    """A simulated spotlight collection (make_collect builds one): the frequency grid fmin + k df, k < K, the antenna
    positions ant [P, 3] (m) and the nominal resolution res (m)."""
    fmin: float          # Hz, frequency of sample k=0
    df: float            # Hz, frequency step
    K: int               # frequency samples per pulse
    ant: np.ndarray      # [Np, 3] antenna phase center, scene-centered meters
    res: float           # nominal slant-plane resolution, meters

    @property
    def Np(self):
        return self.ant.shape[0]

    @property
    def fref(self):
        """Frequency of sample K//2, used as the carrier after range compression."""
        return self.fmin + (self.K // 2) * self.df

    @property
    def freqs(self):
        return self.fmin + self.df * np.arange(self.K)


def _even(n):
    n = int(np.ceil(n))
    return n + (n % 2)


@_warnings.positional_options('res', 'scene', 'r0', 'graze_deg', 'fc', 'margin', 'offset')
def make_collect(*, res=0.3, scene=150.0, r0=10e3, graze_deg=30.0, fc=9.6e9,
                 margin=1.25, offset=(0.0, 0.0, 0.0)):
    """Broadside linear-track spotlight collect looking along +x.

    `scene` is the side of the square ground patch that must stay unaliased.
    `offset` shifts the whole track (repeat-pass baseline).
    """
    lam = C / fc
    bw = C / (2.0 * res)
    extent = margin * np.sqrt(2.0) * scene
    df = C / (2.0 * extent)
    K = _even(bw / df)
    psi = np.deg2rad(graze_deg)
    L = r0 * lam / (2.0 * res)                 # aperture length
    dy = lam * r0 / (2.0 * extent)             # pulse spacing along track
    Np = _even(L / dy)
    y = (np.arange(Np) - (Np - 1) / 2.0) * dy
    ant = np.stack([np.full(Np, -r0 * np.cos(psi)), y,
                    np.full(Np, r0 * np.sin(psi))], axis=1)
    ant = ant + np.asarray(offset, dtype=np.float64)[None, :]
    return Collect(fmin=fc - (K // 2) * df, df=df, K=K, ant=ant, res=res)


def delta_range(ant, pos):
    """dR[p, n] in float64 for antenna rows `ant` and scatterer rows `pos`."""
    d = pos[None, :, :] - ant[:, None, :]
    return np.sqrt(np.einsum('pnk,pnk->pn', d, d)) - np.linalg.norm(ant, axis=1)[:, None]


def simulate(col, pos, amp, eps=1e-12, nthreads=0):
    """Phase history [Np, K] complex128 via one type-1 NUFFT per pulse. eps: the tolerance asked of the NUFFT,
    raised to K times machine epsilon where it is smaller: the rounding of the phases limits a transform of K modes
    to about that. At 24,000 samples finufft 2.5 returned 2e-12 where 1e-12 was asked, and finufft 2.6 refuses
    a tolerance below 0.35 K times machine epsilon (1.9e-12 there) in place of returning less than was asked."""
    import finufft
    out = np.empty((col.Np, col.K), np.complex128)
    kw = dict(eps=max(float(eps), col.K * float(np.finfo(np.float64).eps)), isign=-1)
    if nthreads:
        kw['nthreads'] = nthreads
    r0 = np.linalg.norm(col.ant, axis=1)
    for p in range(col.Np):
        d = pos - col.ant[p]
        dr = np.sqrt(np.einsum('nk,nk->n', d, d)) - r0[p]
        x = (4.0 * np.pi * col.df / C) * dr
        c = amp * np.exp(-1j * (4.0 * np.pi * col.fref / C) * dr)
        out[p] = finufft.nufft1d1(x, c, col.K, **kw)
    return out


def simulate_brute(col, pos, amp):
    """Direct O(Np K N) sum, for validating `simulate` on small cases; in blocks of scatterers, so that the
    temporaries stay near 64 MB (one [Np, K, N] array is 5.8 GB at 2122 x 2122 x 80)."""
    dr = delta_range(col.ant, np.asarray(pos, np.float64))
    amp = np.asarray(amp)
    out = np.zeros((col.Np, col.K), np.complex128)
    nb = max(1, (1 << 22) // (col.Np * col.K))
    for n0 in range(0, dr.shape[1], nb):
        ph = -4.0 * np.pi / C * col.freqs[None, :, None] * dr[:, None, n0:n0 + nb]
        out += (amp[None, None, n0:n0 + nb] * np.exp(1j * ph)).sum(-1)
    return out


def add_noise(S, sigma, rng):
    """S plus circular complex white Gaussian noise of standard deviation sigma per sample (sigma^2 / 2 per real
    channel), drawn from rng (numpy.random.Generator)."""
    n = rng.standard_normal(S.shape) + 1j * rng.standard_normal(S.shape)
    return S + (sigma / np.sqrt(2.0)) * n



def enu_axes(lat, lon):
    """East, north and up unit vectors (rows, ECF) of the ellipsoid at a geodetic latitude and longitude (degrees)."""
    la, lo = np.radians(lat), np.radians(lon)
    return np.array([[-np.sin(lo), np.cos(lo), 0.0],
                     [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                     [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])


def to_ecf(points, lat, lon, height=0.0, heading=0.0):
    """Points [..., 3] of the simulator's frame (x across track toward the scene, y along track, z up, origin at the
    scene center) -> ECF, for a scene center at (lat, lon, height) and a track heading in degrees clockwise from
    north. The frame's ground plane is the ellipsoid's tangent plane there; the radar looks right."""
    from .io import geodetic_to_ecf
    h = np.radians(heading)
    M = np.array([[np.cos(h), np.sin(h), 0.0], [-np.sin(h), np.cos(h), 0.0], [0.0, 0.0, 1.0]])   # columns: x, y in ENU
    return np.asarray(points, np.float64) @ M.T @ enu_axes(lat, lon) + geodetic_to_ecf(lat, lon, height)


def from_ecf(points, lat, lon, height=0.0, heading=0.0):
    """ECF points [..., 3] -> the simulator's frame of to_ecf (its inverse)."""
    from .io import geodetic_to_ecf
    h = np.radians(heading)
    M = np.array([[np.cos(h), np.sin(h), 0.0], [-np.sin(h), np.cos(h), 0.0], [0.0, 0.0, 1.0]])
    return (np.asarray(points, np.float64) - geodetic_to_ecf(lat, lon, height)) @ (M.T @ enu_axes(lat, lon)).T


def _reference_geometry(arp, varp, srp):
    """CPHD ReferenceGeometry/Monostatic angles (CPHD 1.0.1, section 6.5.2) of an aperture position and velocity
    seen from a scene reference point (ECF)."""
    from .io import ecf_to_geodetic
    E, N, U = enu_axes(*(float(np.ravel(v)[0]) for v in ecf_to_geodetic(srp)[:2]))
    r = np.linalg.norm(arp - srp)
    ua, uv = (arp - srp) / r, varp / np.linalg.norm(varp)
    look = 1 if np.cross(arp / np.linalg.norm(arp), uv) @ ua < 0 else -1
    gpy = np.cross(U, ua)
    gpy /= np.linalg.norm(gpy)
    gpx = np.cross(gpy, U)
    spn = look * np.cross(ua, uv)
    spn /= np.linalg.norm(spn)
    graze = np.degrees(np.arccos(ua @ gpx))
    deg = lambda y, x: np.degrees(np.arctan2(y, x)) % 360
    return dict(SideOfTrack='L' if look == 1 else 'R', SlantRange=r,
                GroundRange=np.linalg.norm(srp) * np.arccos(arp @ srp / np.linalg.norm(arp) / np.linalg.norm(srp)),
                DopplerConeAngle=np.degrees(np.arccos(-ua @ uv)), GrazeAngle=graze, IncidenceAngle=90 - graze,
                AzimuthAngle=deg(gpx @ E, gpx @ N), TwistAngle=-np.degrees(np.arcsin(spn @ gpy)),
                SlopeAngle=np.degrees(np.arccos(U @ spn)), LayoverAngle=deg(-spn @ E, -spn @ N))


def _beam_axes(ant, boresight=(0.0, 0.0)):
    """The antenna's X and Y axes [Np, 3] at each pulse of a track ant [Np, 3] (simulator frame): X along the track,
    made normal to the line of sight, and Y = boresight x X, so that X x Y is the boresight, which follows the scene
    center (CPHD's antenna coordinate frame). boresight: direction cosines along X and Y by which the boresight is
    turned off the scene center instead."""
    ant = np.asarray(ant, np.float64)
    z = -ant / np.linalg.norm(ant, axis=1, keepdims=True)
    v = np.gradient(ant, axis=0)
    x = v - np.einsum('ij,ij->i', v, z)[:, None] * z
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(boresight):
        bx, by = (float(b) for b in boresight)
        z = np.sqrt(1.0 - bx * bx - by * by) * z + bx * x + by * np.cross(z, x)
        x = x - np.einsum('ij,ij->i', x, z)[:, None] * z
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x, np.cross(z, x)


def beam_gain(col, pos, beam):
    """Two-way amplitude gain [Np, N] of the scatterers pos [N, 3] at each pulse, relative to the scene center, for
    the antenna write_cphd(beam=) describes. beam = (a, dcx, dcy): the one-way power gain is
    -a ((DCX - dcx)^2 + (DCY - dcy)^2) dB in the direction cosines along the antenna's axes (_beam_axes), so the beam
    peaks dcx, dcy off the scene center; the gain includes the spreading loss (R0 / R)^2. Multiply a scatterer's
    amplitude by it pulse by pulse, or by its mean over the pulses."""
    a, dcx, dcy = (float(v) for v in beam)
    ant = np.asarray(col.ant, np.float64)
    x, y = _beam_axes(ant)
    d = np.asarray(pos, np.float64)[None] - ant[:, None]
    r = np.linalg.norm(d, axis=-1)
    u = d / r[..., None]
    ux, uy = np.einsum('pnk,pk->pn', u, x), np.einsum('pnk,pk->pn', u, y)
    g = -a * ((ux - dcx) ** 2 + (uy - dcy) ** 2 - dcx ** 2 - dcy ** 2)
    return 10.0 ** (0.1 * g) * (np.linalg.norm(ant, axis=1)[:, None] / r) ** 2


@_warnings.positional_options('speed', 'srp', 'scene', 'pol', 'start', 'tropo', 'pt_ref', 'pn_ref', 'beam',
                              'boresight', 'domain', 'sample_format', 'sgn', 'toa_samples', 'toa_osr')
def write_cphd(path, col, S, lat, lon, height=0.0, heading=0.0, *, speed=200.0, srp=None, scene=None, pol='VV',
               start='2026-01-01T00:00:00.000000Z', tropo=0.0, pt_ref=None, pn_ref=None, beam=None,
               boresight=(0.0, 0.0), domain='FX', sample_format='CF8', sgn=-1, toa_samples=None, toa_osr=1.25):
    """Write a simulated phase history S [Np, K] (this module's convention: compensated to the scene center, phase
    exp(-j 4 pi f dR / c)) as a monostatic CPHD 1.0.1 file (frequency domain by default), placed by to_ecf, with the pulses
    `speed` m/s apart in time along the track. srp: per-pulse scene reference points [Np, 3] in the simulator's
    frame for a moving beam (S compensated to them), default the scene center. scene: side (m) of the square image
    area, default the extent the collection's frequency step leaves unambiguous. tropo: the two-way troposphere
    delay (s, one value or one per pulse) written as TDTropoSRP; S should already hold it (exp(-j 2 pi f tropo)).
    pt_ref, pn_ref: the reference levels written as TgtRefLevel.PTRef (the power per sample of a 1 m^2 point at the
    scene center: a scatterer of RCS s then has the amplitude sqrt(s pt_ref)) and NoiseLevel.PNRef (the noise power
    per sample, with BNRef 1); None writes neither. beam: (a, dcx, dcy) writes an antenna block with the pattern of
    beam_gain (a spotlight: the boresight follows the scene center); S should hold that gain. None: no antenna.
    boresight: direction cosines along the antenna's X and Y by which the frames written are turned off the scene
    center, for a file whose stated pointing is not the beam's (S holds the gain of the beam on the scene center).
    domain: 'FX', or 'TOA' for the same collection as a time-of-arrival file (CPHD 1.0.1 sections 4.2 and 4.5):
    each vector is the transform of its frequency samples about fx_C = (FX1 + FX2) / 2 (fastsar.toa.from_fx: a TOA
    sample is the plain sum of the frequency samples), toa_samples of them (default the least even count with
    1 / (SCSS FX_BW) at least toa_osr) over one period 1 / df, the sample at dTOA = 0 in the middle; SC0 and SCSS
    are then in seconds, and FX1, FX2, TOA1 and TOA2 are the FX file's. The reference levels are written as the
    standard defines them for the domain (7.2.9, 7.2.10): PTRef the peak power of the compressed point, K^2 pt_ref,
    and PNRef the noise power of a TOA sample, K pn_ref, on the fraction BNRef = K / toa_samples of the sample
    bandwidth. sample_format: 'CF8', or 'CI4' or 'CI2' (16- and 8-bit integers, each vector scaled to the
    format's range by its AmpSF, section 2.5). sgn: the file's SGN; +1 writes the conjugate samples.
    The file is written by fastsar._cphdxml.write_cphd."""
    from . import _cphdxml
    from .io import ecf_to_geodetic
    if domain not in ('FX', 'TOA') or sample_format not in ('CF8', 'CI4', 'CI2') or sgn not in (-1, 1):
        raise ValueError("domain 'FX' or 'TOA', sample_format 'CF8', 'CI4' or 'CI2', sgn -1 or 1")
    P, K = S.shape
    sig, sc0, scss, nsamp = np.asarray(S), col.fmin, col.df, K
    if domain == 'TOA':
        from . import toa
        sig, sc0, scss = toa.from_fx(sig, col.fmin, col.df, osr=toa_osr, n=toa_samples)
        nsamp = sig.shape[1]
        pt_ref = None if pt_ref is None else K * K * pt_ref
        pn_ref = None if pn_ref is None else K * pn_ref
    if sgn > 0:
        sig = np.conj(sig)
    amp = None
    if sample_format != 'CF8':                      # each vector on the integers' range, its scale in AmpSF
        top = 32767.0 if sample_format == 'CI4' else 127.0
        amp = np.maximum(np.abs(sig.real).max(1), np.abs(sig.imag).max(1)) / top
        amp[amp == 0] = 1.0
        sig = sig / amp[:, None]
    ant = np.asarray(col.ant, np.float64)
    srp = np.zeros_like(ant) if srp is None else np.asarray(srp, np.float64)
    tx, sr = to_ecf(ant, lat, lon, height, heading), to_ecf(srp, lat, lon, height, heading)
    s0 = to_ecf(np.zeros(3), lat, lon, height, heading)
    t = 1.0 + (np.cumsum(np.r_[0.0, np.linalg.norm(np.diff(ant, axis=0), axis=1)]) / speed)
    vel = np.gradient(tx, t, axis=0)
    rng = np.linalg.norm(tx - sr, axis=1)
    half = 0.5 * (C / (2 * col.df) / np.sqrt(2) if scene is None else scene)
    E, N, U = enu_axes(lat, lon)
    h = np.radians(heading)
    ux, uy = np.cos(h) * E - np.sin(h) * N, np.sin(h) * E + np.cos(h) * N      # across and along track
    corners = [s0 + a * ux + b * uy for a, b in ((-half, -half), (-half, half), (half, half), (half, -half))]
    ll = lambda x: tuple(float(np.ravel(v)[0]) for v in ecf_to_geodetic(x))
    g = lambda v: repr(float(v))
    xyz = lambda tag, v: f'<{tag}><X>{g(v[0])}</X><Y>{g(v[1])}</Y><Z>{g(v[2])}</Z></{tag}>'
    m = P // 2
    geom = _reference_geometry(tx[m], vel[m], sr[m])
    names = ['TxTime', 'TxPos', 'TxVel', 'RcvTime', 'RcvPos', 'RcvVel', 'SRPPos'] + ([] if amp is None else ['AmpSF']) + [
        'aFDOP', 'aFRR1', 'aFRR2', 'FX1', 'FX2', 'TOA1', 'TOA2', 'TDTropoSRP', 'SC0', 'SCSS']       # (the schema's order)
    pvp, off = [], 0
    for n in names:
        size = 3 if n.endswith(('Pos', 'Vel')) else 1
        pvp.append(f'<{n}><Offset>{off}</Offset><Size>{size}</Size><Format>{"X=F8;Y=F8;Z=F8;" if size == 3 else "F8"}</Format></{n}>')
        off += size
    fmin, fmax = col.fmin, col.fmin + (K - 1) * col.df
    poly = lambda tag, v: f'<{tag} order1="0" order2="0"><Coef exponent1="0" exponent2="0">{g(v)}</Coef></{tag}>'
    levels = ('' if pt_ref is None else f'<TgtRefLevel><PTRef>{g(pt_ref)}</PTRef></TgtRefLevel>') + (
        '' if pn_ref is None else f'<NoiseLevel><PNRef>{g(pn_ref)}</PNRef><BNRef>{g(K / nsamp)}</BNRef></NoiseLevel>')
    chan_ant = antenna = ''
    if beam is not None:
        a_db, dcx, dcy = (float(b) for b in beam)
        poly1 = lambda tag, c: f'<{tag} order1="{len(c) - 1}">' + ''.join(
            f'<Coef exponent1="{i}">{g(b)}</Coef>' for i, b in enumerate(c)) + f'</{tag}>'
        M = np.array([[np.cos(h), np.sin(h), 0.0], [-np.sin(h), np.cos(h), 0.0], [0.0, 0.0, 1.0]]).T
        M = M @ enu_axes(lat, lon)                                  # the simulator's axes in ECF, as to_ecf
        tm = 0.5 * (t[0] + t[-1])
        shift = np.polynomial.Polynomial([-tm, 1.0])
        axis = lambda tag, v: f'<{tag}>' + ''.join(poly1(k, np.polynomial.Polynomial(np.polynomial.polynomial.polyfit(
            t - tm, (v @ M)[:, i], min(5, P - 1)))(shift).coef) for i, k in enumerate('XYZ')) + f'</{tag}>'
        xa, ya = _beam_axes(ant, boresight)
        gain = np.array([[0.0, 2 * a_db * dcy, -a_db], [2 * a_db * dcx, 0.0, 0.0], [-a_db, 0.0, 0.0]])
        poly2 = lambda tag, c: f'<{tag} order1="{c.shape[0] - 1}" order2="{c.shape[1] - 1}">' + ''.join(
            f'<Coef exponent1="{i}" exponent2="{j}">{g(c[i, j])}</Coef>' for i in range(c.shape[0])
            for j in range(c.shape[1])) + f'</{tag}>'
        flat = poly2('GainPoly', np.zeros((1, 1))) + poly2('PhasePoly', np.zeros((1, 1)))
        chan_ant = ('<Antenna><TxAPCId>APC</TxAPCId><TxAPATId>PAT</TxAPATId><RcvAPCId>APC</RcvAPCId>'
                    '<RcvAPATId>PAT</RcvAPATId></Antenna>')
        antenna = f"""<Antenna><NumACFs>1</NumACFs><NumAPCs>1</NumAPCs><NumAntPats>1</NumAntPats>
<AntCoordFrame><Identifier>ACF</Identifier>{axis('XAxisPoly', xa)}{axis('YAxisPoly', ya)}</AntCoordFrame>
<AntPhaseCenter><Identifier>APC</Identifier><ACFId>ACF</ACFId>{xyz('APCXYZ', np.zeros(3))}</AntPhaseCenter>
<AntPattern><Identifier>PAT</Identifier><FreqZero>{g(0.5 * (fmin + fmax))}</FreqZero><EBFreqShift>false</EBFreqShift>
<MLFreqDilation>false</MLFreqDilation>{poly1('GainBSPoly', [0.0])}
<EB>{poly1('DCXPoly', [0.0])}{poly1('DCYPoly', [0.0])}</EB>
<Array>{poly2('GainPoly', gain)}{poly2('PhasePoly', np.zeros((1, 1)))}</Array><Elem>{flat}</Elem></AntPattern>
</Antenna>"""
    xml = f"""<CPHD xmlns="http://api.nsgreg.nga.mil/schema/cphd/1.0.1">
<CollectionID><CollectorName>FastSAR simulator</CollectorName><CoreName>SIMULATED</CoreName><CollectType>MONOSTATIC</CollectType>
<RadarMode><ModeType>{'SPOTLIGHT' if not np.any(srp) else 'STRIPMAP'}</ModeType></RadarMode><Classification>UNCLASSIFIED</Classification><ReleaseInfo>UNRESTRICTED</ReleaseInfo></CollectionID>
<Global><DomainType>{domain}</DomainType><SGN>{sgn}</SGN><Timeline><CollectionStart>{start}</CollectionStart><TxTime1>{g(t[0])}</TxTime1><TxTime2>{g(t[-1])}</TxTime2></Timeline>
<FxBand><FxMin>{g(fmin)}</FxMin><FxMax>{g(fmax)}</FxMax></FxBand><TOASwath><TOAMin>{g(-0.45 / col.df)}</TOAMin><TOAMax>{g(0.45 / col.df)}</TOAMax></TOASwath></Global>
<SceneCoordinates><EarthModel>WGS_84</EarthModel><IARP>{xyz('ECF', s0)}<LLH><Lat>{g(lat)}</Lat><Lon>{g(lon)}</Lon><HAE>{g(height)}</HAE></LLH></IARP>
<ReferenceSurface><Planar>{xyz('uIAX', ux)}{xyz('uIAY', uy)}</Planar></ReferenceSurface>
<ImageArea><X1Y1><X>{g(-half)}</X><Y>{g(-half)}</Y></X1Y1><X2Y2><X>{g(half)}</X><Y>{g(half)}</Y></X2Y2></ImageArea>
<ImageAreaCornerPoints>{''.join(f'<IACP index="{k + 1}"><Lat>{g(ll(c)[0])}</Lat><Lon>{g(ll(c)[1])}</Lon></IACP>' for k, c in enumerate(corners))}</ImageAreaCornerPoints></SceneCoordinates>
<Data><SignalArrayFormat>{sample_format}</SignalArrayFormat><NumBytesPVP>{8 * off}</NumBytesPVP><NumCPHDChannels>1</NumCPHDChannels>
<Channel><Identifier>{pol}</Identifier><NumVectors>{P}</NumVectors><NumSamples>{nsamp}</NumSamples><SignalArrayByteOffset>0</SignalArrayByteOffset><PVPArrayByteOffset>0</PVPArrayByteOffset></Channel><NumSupportArrays>0</NumSupportArrays></Data>
<Channel><RefChId>{pol}</RefChId><FXFixedCPHD>true</FXFixedCPHD><TOAFixedCPHD>true</TOAFixedCPHD><SRPFixedCPHD>{'false' if np.any(srp) else 'true'}</SRPFixedCPHD>
<Parameters><Identifier>{pol}</Identifier><RefVectorIndex>{m}</RefVectorIndex><FXFixed>true</FXFixed><TOAFixed>true</TOAFixed><SRPFixed>{'false' if np.any(srp) else 'true'}</SRPFixed>
<Polarization><TxPol>{pol[0]}</TxPol><RcvPol>{pol[1]}</RcvPol></Polarization><FxC>{g(0.5 * (fmin + fmax))}</FxC><FxBW>{g(fmax - fmin)}</FxBW><TOASaved>{g(0.9 / col.df)}</TOASaved>
<DwellTimes><CODId>COD</CODId><DwellId>DWELL</DwellId></DwellTimes>{chan_ant}{levels}</Parameters></Channel>
<PVP>{''.join(pvp)}</PVP>
<Dwell><NumCODTimes>1</NumCODTimes><CODTime><Identifier>COD</Identifier>{poly('CODTimePoly', 0.5 * (t[0] + t[-1]))}</CODTime>
<NumDwellTimes>1</NumDwellTimes><DwellTime><Identifier>DWELL</Identifier>{poly('DwellTimePoly', t[-1] - t[0])}</DwellTime></Dwell>
<ReferenceGeometry><SRP>{xyz('ECF', sr[m])}{xyz('IAC', (sr[m] - s0) @ np.stack([ux, uy, U]).T)}</SRP><ReferenceTime>{g(t[m] + rng[m] / C)}</ReferenceTime>
<SRPCODTime>{g(0.5 * (t[0] + t[-1]))}</SRPCODTime><SRPDwellTime>{g(t[-1] - t[0])}</SRPDwellTime><Monostatic>{xyz('ARPPos', tx[m])}{xyz('ARPVel', vel[m])}
<SideOfTrack>{geom.pop('SideOfTrack')}</SideOfTrack>{''.join(f'<{k}>{g(v)}</{k}>' for k, v in geom.items())}</Monostatic></ReferenceGeometry>
{antenna}</CPHD>"""
    v = np.zeros(P, _cphdxml.pvp_dtype(_cphdxml.ET.fromstring(xml).find('{http://api.nsgreg.nga.mil/schema/cphd/1.0.1}PVP'),
                                       8 * off))
    v['TxTime'], v['TxPos'], v['TxVel'] = t, tx, vel
    v['RcvTime'], v['RcvPos'], v['RcvVel'] = t + 2 * rng / C, tx, vel
    v['SRPPos'], v['FX1'], v['FX2'], v['SC0'], v['SCSS'] = sr, fmin, fmax, sc0, scss
    v['TOA1'], v['TOA2'] = -0.45 / col.df, 0.45 / col.df
    v['TDTropoSRP'] = tropo
    if amp is not None:
        v['AmpSF'] = amp
    _cphdxml.write_cphd(path, xml, [v], [sig if amp is not None else np.asarray(sig, np.complex64)])


def raw_echoes(col, pos, amp, fs, chirp, r_near, n, lat, lon, height=0.0, heading=0.0, vel=None, troposphere=False, gain=None):
    """Baseband raw echo lines [Np, n] (complex64) of scatterers pos [N, 3] (simulator frame) with amplitudes amp
    [N], for a collection placed by to_ecf: the receive window starts at the slant range r_near (m) and holds n
    samples at the rate fs (Hz); each echo is the chirp [L] (baseband replica at fs) delayed by the two-way time
    and carrying the carrier phase exp(-j 2 pi fc tau) with fc the collection's center frequency. With vel [Np, 3]
    (ECF, m/s) the receiver has moved on by the echo's travel time, as a satellite does. troposphere: the echoes also
    carry the standard atmosphere's delay (io.troposphere_delay), as real ones do. The sum is exact (direct
    O(Np N L)). gain [Np, N]: a complex gain of each scatterer in each pulse (an antenna pattern), on top of amp."""
    ant = to_ecf(np.asarray(col.ant, np.float64), lat, lon, height, heading)
    pts = to_ecf(np.asarray(pos, np.float64), lat, lon, height, heading)
    fc = col.fmin + (col.K // 2) * col.df
    chirp = np.asarray(chirp, np.complex64)
    L = len(chirp)
    out = np.zeros((len(ant), n), np.complex64)
    tau0 = 2.0 * r_near / C
    spec = np.fft.fft(chirp, 4 * L)                        # the replica, shifted by fractions of a sample through its spectrum
    fq = np.fft.fftfreq(4 * L)
    for i, a in enumerate(ant):
        tau = 2.0 * np.linalg.norm(pts - a, axis=1) / C
        if vel is not None:                     # the receiver at the echo's arrival: one refinement of the delay
            tau = (np.linalg.norm(pts - a, axis=1) + np.linalg.norm(pts - (a[None] + vel[i][None] * tau[:, None]), axis=1)) / C
        if troposphere:
            from .io import troposphere_delay
            rcv = a[None] + (vel[i][None] if vel is not None else 0.0) * tau[:, None]
            tau = tau + troposphere_delay(np.repeat(a[None], len(pts), 0), rcv, pts)
        line = np.zeros(n, np.complex128)
        amp_i = np.asarray(amp) if gain is None else np.asarray(amp) * gain[i]
        for d, A in zip(tau, amp_i):
            if A == 0:
                continue
            m = (d - tau0) * fs                            # fractional start sample of this echo
            m0 = int(np.floor(m))
            frac = m - m0
            shifted = np.fft.ifft(spec * np.exp(-2j * np.pi * fq * frac))[:L]
            lo, hi = max(0, m0), min(n, m0 + L)
            if hi > lo:
                line[lo:hi] += A * np.exp(-2j * np.pi * fc * d) * shifted[lo - m0:hi - m0]
        out[i] = line
    return out


@_warnings.positional_options('speed', 'bandwidth', 'fs', 'chirp_duration', 'r_margin', 'pol', 'frequency', 'epoch',
                              'range_delay', 'dither', 'troposphere')
def write_nisar(path, col, pos, amp, lat, lon, height=0.0, heading=0.0, *, speed=7500.0, bandwidth=None, fs=None,
                chirp_duration=10e-6, r_margin=200.0, pol='HH', frequency='A', epoch='2026-01-01T00:00:00', range_delay=None,
                dither=0.0, troposphere=True, beam=None):
    """Write a NISAR L0B RRSD look-alike (HDF5) of scatterers pos [N, 3] (simulator frame) with amplitudes amp:
    the raw echoes of a linear-FM chirp (bandwidth default the collection's, sampled at fs, default 1.2 times the
    bandwidth) in a receive window from r_margin m before the nearest scatterer to r_margin m past the farthest,
    block-floating-point encoded; the pulse times speed m/s apart along the track; the orbit as nine state vectors
    along the (straight) track; the datasets and attributes io.read_nisar reads. The radar looks right (to_ecf).
    range_delay: the instrument's range delay (m, default io.NISAR_RANGE_DELAY for the frequency): the echoes
    arrive late by it, so each sample's slant range labels a target that far nearer. dither: the pulse timing varied
    at random by up to this fraction of the interval (NISAR dithers its PRI), the antenna positions following the
    times along the track. troposphere: the echoes carry the standard atmosphere's delay, which the reader removes
    by default. beam: (Doppler centroid Hz, antenna length m): each echo weighted by the two-way azimuth pattern of
    a uniform aperture of that length, sinc^2(L (sin theta - sin theta_c) / lambda), its center at that Doppler (a
    beam that leads zero Doppler, as NISAR's); None: every scatterer in every pulse, with no beam (the reader's
    doppler='auto' has then no centroid to find, and the collection is read with doppler=None). Needs h5py."""
    _deps.require('h5py')
    import h5py
    ant_l = np.asarray(col.ant, np.float64)
    ant = to_ecf(ant_l, lat, lon, height, heading)
    pts = to_ecf(np.asarray(pos, np.float64), lat, lon, height, heading)
    P = len(ant)
    bw = float(col.K * col.df if bandwidth is None else bandwidth)
    fs = float(1.2 * bw if fs is None else fs)
    fc = col.fmin + (col.K // 2) * col.df
    L = int(round(chirp_duration * fs))
    u = (np.arange(L) - 0.5 * (L - 1)) / fs
    slope = bw / chirp_duration
    chirp = np.exp(1j * np.pi * slope * u ** 2).astype(np.complex64)
    from .io import NISAR_RANGE_DELAY
    delay = float(NISAR_RANGE_DELAY.get(frequency, 0.0) if range_delay is None else range_delay)
    r = np.linalg.norm(pts[None, :, :] - ant[:, None, :], axis=2)
    r_near = r.min() - r_margin + delay              # the labeled slant range of sample 0 (the echoes arrive late)
    n = int(np.ceil(2.0 * (r.max() + r_margin - (r_near - delay)) / C * fs)) + L     # the physical window
    t = 1.0 + np.cumsum(np.r_[0.0, np.linalg.norm(np.diff(ant_l, axis=0), axis=1)]) / speed
    if dither:
        rng = np.random.default_rng(7)
        dt = float(np.median(np.diff(t)))
        tj = t + rng.uniform(-dither, dither, len(t)) * dt           # the pulses fire at jittered times
        tj[0], tj[-1] = t[0], t[-1]
        from scipy.interpolate import CubicSpline
        ant = CubicSpline(t, ant, axis=0)(tj)                         # on the same straight track, where the platform is then
        ant_l = CubicSpline(t, ant_l, axis=0)(tj)
        t = tj
        col = Collect(col.fmin, col.df, col.K, ant_l, col.res)
    vel = np.gradient(ant, t, axis=0)
    gain = None
    if beam is not None:
        fdc, length = (float(v) for v in beam)
        lam = C / fc
        d = np.gradient(ant_l, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        w = np.asarray(pos, np.float64)[None] - ant_l[:, None]
        sn = (w * d[:, None]).sum(-1) / np.linalg.norm(w, axis=-1)
        gain = np.sinc(length / lam * (sn - lam * fdc / (2.0 * speed))) ** 2
    z = raw_echoes(col, pos, amp, fs, chirp, r_near - delay, n, lat, lon, height, heading, vel=vel, troposphere=troposphere,
                   gain=gain)
    # nine state vectors on the straight track, one second apart around the aperture
    ts = np.linspace(t[0] - 4.0, t[-1] + 4.0, 9)
    v0 = vel[P // 2]
    sv_pos = ant[P // 2][None] + (ts - t[P // 2])[:, None] * v0[None]
    sv_vel = np.repeat(v0[None], 9, 0)
    scale = 32000.0 / max(np.abs(z.real).max(), np.abs(z.imag).max(), 1e-30)
    lut = ((np.arange(65536) - 32768) / scale).astype(np.float32)
    enc = np.empty(z.shape, dtype=[('r', '<u2'), ('i', '<u2')])
    enc['r'] = np.clip(np.round(z.real * scale) + 32768, 0, 65535).astype(np.uint16)
    enc['i'] = np.clip(np.round(z.imag * scale) + 32768, 0, 65535).astype(np.uint16)
    with h5py.File(path, 'w') as f:
        ident = f.create_group('science/LSAR/identification')
        ident['listOfFrequencies'] = np.array([frequency.encode()], dtype='S1')
        ident['lookDirection'] = np.bytes_(b'Right')
        ident['granuleId'] = np.bytes_(b'SIMULATED')
        ident['isDithered'] = np.bytes_(b'True' if dither else b'False')
        g = f.create_group(f'science/LSAR/RRSD/swaths/frequency{frequency}/tx{pol[0]}')
        g['listOfRxPolarizations'] = np.array([pol[1].encode()], dtype='S1')
        g['chirpWaveform'] = chirp
        g['chirpDuration'] = chirp_duration
        g['chirpSlope'] = slope
        g['centerFrequency'] = fc
        g['rangeBandwidth'] = bw
        g['slantRangeSpacing'] = C / (2.0 * fs)
        g['slantRange'] = r_near + np.arange(n) * C / (2.0 * fs)
        d = g.create_dataset('UTCtime', data=t)
        d.attrs['units'] = f'seconds since {epoch}'
        g['numberOfSubSwaths'] = np.uint8(1)
        g['validSamplesSubSwath1'] = np.tile(np.array([[0, n]], np.uint32), (P, 1))
        h = g.create_group(f'rx{pol[1]}')
        h['BFPQLUT'] = lut
        h.create_dataset(pol, data=enc)
        h['basebandPhaseCorrection'] = np.ones(P, np.complex64)
        orb = f.create_group('science/LSAR/RRSD/lowRateTelemetry/orbit')
        d = orb.create_dataset('time', data=ts)
        d.attrs['units'] = f'seconds since {epoch}'
        orb['position'] = sv_pos
        orb['velocity'] = sv_vel
        orb['orbitType'] = np.bytes_(b'POE')
        orb['interpMethod'] = np.bytes_(b'Hermite')
    return dict(fs=fs, chirp=chirp, r_near=r_near, n=n, tx=ant, times=t)


@_warnings.positional_options('speed', 'bandwidth', 'fs', 'chirp_duration', 'r_margin', 'pol', 'scene_id',
                              'troposphere')
def write_palsar(directory, col, pos, amp, lat, lon, height=0.0, heading=0.0, *, speed=7500.0, bandwidth=None, fs=None,
                 chirp_duration=27e-6, r_margin=200.0, pol='HH', scene_id='SIMULATED', troposphere=True):
    """Write an ALOS PALSAR level 1.0 look-alike (CEOS: LED- leader and IMG- image files in the directory) of
    scatterers pos [N, 3] (simulator frame): the raw echoes of a linear FM chirp (bandwidth default the
    collection's; sampled at fs, default 1.2 times the bandwidth; negative chirp rate as PALSAR's), 8-bit I and Q
    with a DC bias of 16; the per-line prefix fields (time, PRF, slant range to the first sample) and the leader's
    data set summary and platform position records that io.read_palsar reads. The radar looks right (to_ecf). troposphere: the echoes carry the standard atmosphere's delay, which the reader removes by default."""
    import datetime
    import os
    ant_l = np.asarray(col.ant, np.float64)
    ant = to_ecf(ant_l, lat, lon, height, heading)
    pts = to_ecf(np.asarray(pos, np.float64), lat, lon, height, heading)
    P = len(ant)
    bw = float(col.K * col.df if bandwidth is None else bandwidth)
    fs = float(1.2 * bw if fs is None else fs)
    fc = col.fmin + (col.K // 2) * col.df
    L = int(round(chirp_duration * fs))
    u = (np.arange(L) - 0.5 * (L - 1)) / fs
    k = -bw / chirp_duration
    chirp = np.exp(1j * np.pi * k * u ** 2).astype(np.complex64)
    r = np.linalg.norm(pts[None, :, :] - ant[:, None, :], axis=2)
    r_near = r.min() - r_margin
    n = int(np.ceil(2.0 * (r.max() + r_margin - r_near) / C * fs)) + L
    t = 1.0 + np.cumsum(np.r_[0.0, np.linalg.norm(np.diff(ant_l, axis=0), axis=1)]) / speed
    vel = np.gradient(ant, t, axis=0)
    z = raw_echoes(col, pos, amp, fs, chirp, r_near, n, lat, lon, height, heading, vel=vel, troposphere=troposphere)
    scale = 15.0 / max(np.abs(z.real).max(), np.abs(z.imag).max(), 1e-30)
    iq = np.empty((P, n, 2), np.uint8)
    iq[:, :, 0] = np.clip(np.round(z.real * scale) + 16, 0, 255)
    iq[:, :, 1] = np.clip(np.round(z.imag * scale) + 16, 0, 255)
    prf = 1.0 / np.median(np.diff(t))
    day = datetime.date(2026, 1, 1)

    def header(seq, codes, length):
        return seq.to_bytes(4, 'big') + bytes(codes) + length.to_bytes(4, 'big')

    def put(buf, a, s):
        s = s.encode('ascii') if isinstance(s, str) else s
        buf[a - 1:a - 1 + len(s)] = s

    def num(v, w, prec=7):
        return f'{v:{w}.{prec}f}'[:w].rjust(w)

    def sci(v, w=22):
        return f'{v:.15E}'.rjust(w)

    # leader: file descriptor (720), data set summary (4096), platform position (4680)
    fd = bytearray(720); fd[:12] = header(1, (11, 192, 18, 18), 720); put(fd, 17, 'CEOS-SAR-CCT')
    ds = bytearray(4096); ds[:12] = header(2, (18, 10, 18, 20), 4096)
    put(ds, 13, '   1'); put(ds, 21, scene_id.ljust(32)); put(ds, 117, num(lat, 16)); put(ds, 133, num(lon, 16))
    put(ds, 149, num(heading, 16)); put(ds, 309, num(height / 1e3, 16)); put(ds, 397, 'ALOS'.ljust(16))
    put(ds, 501, num(C / fc, 16)); put(ds, 519, 'LINEAR FM CHIRP '); put(ds, 535, f'{0.0:16.7E}'); put(ds, 551, f'{abs(k):16.7E}')     # JAXA writes the magnitude
    put(ds, 711, num(fs / 1e6, 16)); put(ds, 727, num(2 * r_near / C * 1e6, 16)); put(ds, 743, num(chirp_duration * 1e6, 16))
    put(ds, 759, 'YES '); put(ds, 763, 'NOT '); put(ds, 799, '       5'); put(ds, 819, num(16.0, 16)); put(ds, 835, num(16.0, 16))
    put(ds, 935, num(prf * 1e3, 16)); put(ds, 1095, '1.0'.ljust(16))
    pp = bytearray(4680); pp[:12] = header(3, (18, 30, 18, 20), 4680)
    ts = np.linspace(t[0] - 4.0, t[-1] + 4.0, 9)
    v0 = vel[P // 2]
    sv_pos = ant[P // 2][None] + (ts - t[P // 2])[:, None] * v0[None]
    put(pp, 141, f'{9:4d}'); put(pp, 145, f'{day.year:4d}'); put(pp, 149, f'{day.month:4d}'); put(pp, 153, f'{day.day:4d}')
    put(pp, 157, f'{day.timetuple().tm_yday:4d}'); put(pp, 161, sci(ts[0])); put(pp, 183, sci(ts[1] - ts[0])); put(pp, 205, 'ECR'.ljust(64))
    for j in range(9):
        for c in range(3):
            put(pp, 387 + 22 * (6 * j + c), sci(sv_pos[j, c]))
            put(pp, 387 + 22 * (6 * j + 3 + c), sci(v0[c]))
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, f'LED-{scene_id}'), 'wb') as fh:
        fh.write(bytes(fd) + bytes(ds) + bytes(pp))
    # image file: descriptor (720) then one record per line, 412 bytes of prefix and 2 n bytes of samples
    rl = 412 + 2 * n
    idf = bytearray(720); idf[:12] = header(1, (50, 192, 18, 18), 720); put(idf, 17, 'CEOS-SAR-CCT')
    put(idf, 181, f'{P:6d}'); put(idf, 217, f'{8:4d}'); put(idf, 221, f'{2:4d}'); put(idf, 225, f'{2:4d}'); put(idf, 237, f'{P:8d}')
    put(idf, 249, f'{n:8d}'); put(idf, 273, ' 1'); put(idf, 275, ' 1'); put(idf, 277, f'{412:4d}'); put(idf, 281, f'{2 * n:8d}')
    put(idf, 289, f'{0:4d}')
    recs = np.zeros((P, rl), np.uint8)
    # the lines' times (seconds of the day, the scale of the platform position record): one window delay after the
    # pulse, less one pulse interval, as PALSAR's are (io.read_palsar)
    secs = t + 2.0 * r_near / C - (np.median(np.diff(t)) if len(t) > 1 else 0.0)
    for i in range(P):
        pre = bytearray(412)
        pre[:12] = header(i + 2, (50, 10, 18, 20), rl)
        for a, v in ((13, i + 1), (17, 1), (25, n), (33, 1), (37, day.year), (41, day.timetuple().tm_yday),
                     (45, int(round(secs[i] * 1e3))), (49, 1 << 16), (57, int(round(prf * 1e3))), (69, int(round(chirp_duration * 1e9))),
                     (117, int(round(r_near))), (121, int(round(2 * r_near / C * 1e9)))):
            pre[a - 1:a + 3] = int(v).to_bytes(4, 'big')
        pre[49:51] = (1).to_bytes(2, 'big')          # SAR channel indicator
        pre[296:300] = (int(round((secs[i] - np.floor(secs[i])) * 1e6)) << 8).to_bytes(4, 'big')      # 1Mpps counter (aux item 2)
        recs[i, :412] = np.frombuffer(bytes(pre), np.uint8)
        recs[i, 412:] = iq[i].reshape(-1)
    with open(os.path.join(directory, f'IMG-{pol}-{scene_id}'), 'wb') as fh:
        fh.write(bytes(idf)); fh.write(recs.tobytes())
    return dict(fs=fs, chirp=chirp, r_near=r_near, n=n, tx=ant, times=t, sv_time=ts)


@_warnings.positional_options('beams', 'cycles', 'speed', 'altitude', 'ground_range', 'bandwidth', 'fs',
                              'chirp_duration', 'wavelength', 'antenna_length', 'pol', 'scene_id', 'troposphere',
                              'junk')
def write_palsar_scansar(directory, pos, amp, lat, lon, height=0.0, heading=0.0, *, beams=None, cycles=12, speed=7500.0,
                         altitude=100e3, ground_range=100e3, bandwidth=14e6, fs=16e6, chirp_duration=27e-6, wavelength=0.2360571,
                         antenna_length=8.9, pol='HH', scene_id='SIMSCANSAR', troposphere=True, junk=True):
    """Write an ALOS PALSAR ScanSAR (WB1) level 1.0 look-alike (CEOS: LED- leader and IMG- image files in the
    directory) of scatterers pos [N, 3] (simulator frame) with amplitudes amp, as io.read_palsar(burst=) and
    form_scansar read it. The radar flies a straight track at the given altitude above the scene's tangent plane,
    ground_range m from the scene center, and cycles through the beams: each a dict(prf, lines, samples, near)
    with the PRF (Hz), the lines of a burst, the samples of a line and the slant range of its first sample (m);
    default two beams whose range windows overlap about the scene center. One image file holds all lines in time
    order, each record as long as the longest line needs (shorter lines are followed by fill), the prefix carrying
    the line's scan number, pixel count, PRF, slant range and time as JAXA's files do; the pixels-per-line field of
    the file descriptor is blank. A line stamped t holds the echo of the pulse sent at t - 2 near / c + 1 / PRF; the pulses
    of a burst are sent from its first stamp on, so the first floor(2 near PRF / c) lines of a burst, which on the
    instrument record the previous beam's pulses, hold no echo of the burst (junk=True fills them with noise at
    full scale). Each echo is weighted by the two-way pattern sinc^2(L u / lambda) of an antenna of length
    antenna_length at the sine u of the angle from the zero-Doppler plane. 5-bit I and Q about 15.5; the chirp
    sweeps downward. -> dict(fs, chirp, beams (with rank), bursts (beam, first line, lines), tx (ECF, per line; NaN
    for the lines without an echo), times (the pulses' times), wavelength)."""
    import datetime
    import os
    from .io import troposphere_delay
    fc = C / wavelength
    L = int(round(chirp_duration * fs))
    uu = (np.arange(L) - 0.5 * (L - 1)) / fs
    k = -bandwidth / chirp_duration
    chirp = np.exp(1j * np.pi * k * uu ** 2).astype(np.complex64)
    r_c = float(np.hypot(altitude, ground_range))                # slant range of the scene center
    dr = C / (2.0 * fs)
    if beams is None:
        beams = [dict(prf=2400.0, lines=64, samples=1300, near=r_c - 700 * dr), dict(prf=1900.0, lines=56, samples=1200, near=r_c - 200 * dr)]
    beams = [dict(b, rank=int(np.floor(2.0 * b['near'] / C * b['prf']))) for b in beams]
    n_max = max(b['samples'] for b in beams)
    pts = to_ecf(np.asarray(pos, np.float64), lat, lon, height, heading)
    amp = np.asarray(amp, np.complex128)
    # the lines' stamps: burst after burst, each at its own PRF
    stamp, scan, first = [], [], []
    t = 100.0
    for c in range(cycles):
        for ib, b in enumerate(beams):
            first.append((ib, len(stamp), b['lines']))
            stamp.extend(t + np.arange(b['lines']) / b['prf'])
            scan.extend([ib] * b['lines'])
            t += b['lines'] / b['prf']
    stamp, scan = np.array(stamp), np.array(scan)
    P = len(stamp)
    t_mid = 0.5 * (stamp[0] + stamp[-1])
    vhat = to_ecf(np.array([0.0, 1.0, 0.0]), lat, lon, height, heading) - to_ecf(np.zeros(3), lat, lon, height, heading)
    a0 = to_ecf(np.array([-ground_range, 0.0, altitude]), lat, lon, height, heading)
    where = lambda tt: a0[None] + (np.atleast_1d(tt)[:, None] - t_mid) * speed * vhat[None]
    spec = np.fft.fft(chirp, 4 * L)
    fq = np.fft.fftfreq(4 * L)
    rng = np.random.default_rng(5)
    z = np.zeros((P, n_max), np.complex128)
    tx_all = np.full((P, 3), np.nan)
    t_tx = np.full(P, np.nan)
    for ib, a, n in first:
        b = beams[ib]
        for j in range(n):
            i = a + j
            if j < b['rank']:
                if junk:
                    z[i, :b['samples']] = 15.0 * np.exp(2j * np.pi * rng.random(b['samples']))
                continue
            tt = stamp[i] - 2.0 * b['near'] / C + 1.0 / b['prf']     # PALSAR's line times: a pulse interval late
            tx = where(tt)[0]
            d1 = np.linalg.norm(pts - tx, axis=1)
            tau = 2.0 * d1 / C
            rcv = where(tt + tau)
            tau = (d1 + np.linalg.norm(pts - rcv, axis=1)) / C
            if troposphere:
                tau = tau + troposphere_delay(np.repeat(tx[None], len(pts), 0), where(tt + tau), pts)
            u = ((pts - tx) @ vhat) / d1
            g = np.sinc(antenna_length * u / wavelength) ** 2
            line = np.zeros(b['samples'], np.complex128)
            for dly, A in zip(tau, amp * g):
                m = (dly - 2.0 * b['near'] / C) * fs
                m0 = int(np.floor(m))
                sh = np.fft.ifft(spec * np.exp(-2j * np.pi * fq * (m - m0)))[:L]
                lo, hi = max(0, m0), min(b['samples'], m0 + L)
                if hi > lo:
                    line[lo:hi] += A * np.exp(-2j * np.pi * fc * dly) * sh[lo - m0:hi - m0]
            z[i, :b['samples']] = line
            tx_all[i], t_tx[i] = tx, tt
    ok = np.isfinite(t_tx)
    peak = max(np.abs(z[ok].real).max(), np.abs(z[ok].imag).max(), 1e-30)
    scale = 15.0 / peak
    z[ok] *= scale
    iq = np.empty((P, n_max, 2), np.uint8)
    iq[:, :, 0] = np.clip(np.floor(z.real + 16.0), 0, 31)       # level q stands for q - 15.5
    iq[:, :, 1] = np.clip(np.floor(z.imag + 16.0), 0, 31)
    for i in range(P):
        iq[i, beams[scan[i]]['samples']:] = 0                   # fill after a shorter line's pixels
    day = datetime.date(2026, 1, 1)

    def header(seq, codes, length):
        return seq.to_bytes(4, 'big') + bytes(codes) + length.to_bytes(4, 'big')

    def put(buf, a, s_):
        s_ = s_.encode('ascii') if isinstance(s_, str) else s_
        buf[a - 1:a - 1 + len(s_)] = s_

    def num(v, w, prec=7):
        return f'{v:{w}.{prec}f}'[:w].rjust(w)

    def sci(v, w=22):
        return f'{v:.15E}'.rjust(w)

    fd = bytearray(b' ' * 720); fd[:12] = header(1, (11, 192, 18, 18), 720); put(fd, 17, 'CEOS-SAR-CCT')
    ds = bytearray(b' ' * 4096); ds[:12] = header(2, (18, 10, 18, 20), 4096)
    put(ds, 13, '   1'); put(ds, 21, scene_id.ljust(32)); put(ds, 309, num(height / 1e3, 16)); put(ds, 397, 'ALOS'.ljust(16))
    put(ds, 501, num(wavelength, 16)); put(ds, 519, 'LINEAR FM CHIRP '); put(ds, 535, f'{fc:16.7E}'); put(ds, 551, f'{abs(k):16.7E}')
    put(ds, 711, num(fs / 1e6, 16)); put(ds, 727, num(2 * beams[0]['near'] / C * 1e6, 16)); put(ds, 743, num(chirp_duration * 1e6, 16))
    put(ds, 799, '       5'); put(ds, 819, num(15.5, 16)); put(ds, 835, num(15.5, 16)); put(ds, 935, num(beams[0]['prf'] * 1e3, 16))
    pp = bytearray(b' ' * 4680); pp[:12] = header(3, (18, 30, 18, 20), 4680)
    ts = np.linspace(stamp[0] - 4.0, stamp[-1] + 4.0, 9)
    sv_pos = where(ts)
    put(pp, 141, f'{9:4d}'); put(pp, 145, f'{day.year:4d}'); put(pp, 149, f'{day.month:4d}'); put(pp, 153, f'{day.day:4d}')
    put(pp, 157, f'{day.timetuple().tm_yday:4d}'); put(pp, 161, sci(ts[0])); put(pp, 183, sci(ts[1] - ts[0])); put(pp, 205, 'ECR'.ljust(64))
    for j in range(9):
        for c in range(3):
            put(pp, 387 + 22 * (6 * j + c), sci(sv_pos[j, c]))
            put(pp, 387 + 22 * (6 * j + 3 + c), sci(speed * vhat[c]))
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, f'LED-{scene_id}'), 'wb') as fh:
        fh.write(bytes(fd) + bytes(ds) + bytes(pp))
    rl = 412 + 2 * n_max
    idf = bytearray(b' ' * 720); idf[:12] = header(1, (50, 192, 18, 18), 720); put(idf, 17, 'CEOS-SAR-CCT')
    put(idf, 181, f'{P:6d}'); put(idf, 187, f'{rl:6d}'); put(idf, 217, f'{8:4d}'); put(idf, 221, f'{2:4d}'); put(idf, 225, f'{2:4d}')
    put(idf, 237, f'{P:8d}'); put(idf, 277, f'{412:4d}'); put(idf, 281, f'{2 * n_max:8d}'); put(idf, 289, f'{0:4d}')
    recs = np.zeros((P, rl), np.uint8)
    for i in range(P):
        b = beams[scan[i]]
        pre = bytearray(412)
        pre[:12] = header(i + 2, (50, 10, 18, 20), rl)
        for a, v in ((13, i + 1), (17, 1), (25, b['samples']), (29, n_max - b['samples']), (33, 1), (37, day.year), (41, day.timetuple().tm_yday),
                     (45, int(np.floor(stamp[i] * 1e3))), (57, int(round(b['prf'] * 1e3))), (61, scan[i] + 1), (69, int(round(chirp_duration * 1e9))),
                     (117, int(round(b['near']))), (121, int(round((2 * b['near'] / C % (1.0 / b['prf'])) * 1e9)))):
            pre[a - 1:a + 3] = int(v).to_bytes(4, 'big')
        pre[48:50] = (1).to_bytes(2, 'big')
        pre[296:300] = (int(round((stamp[i] - np.floor(stamp[i])) * 1e6)) << 8).to_bytes(4, 'big')
        recs[i, :412] = np.frombuffer(bytes(pre), np.uint8)
        recs[i, 412:] = iq[i].reshape(-1)
    with open(os.path.join(directory, f'IMG-{pol}-{scene_id}'), 'wb') as fh:
        fh.write(bytes(idf)); fh.write(recs.tobytes())
    return dict(fs=fs, chirp=chirp, beams=beams, bursts=[dict(beam=ib + 1, first=a, lines=n) for ib, a, n in first], tx=tx_all, times=t_tx,
                wavelength=wavelength)


def _ceos_header(seq, codes, length):
    return int(seq).to_bytes(4, 'big') + bytes(codes) + int(length).to_bytes(4, 'big')


def _ceos_put(buf, a, text):
    """ASCII text at the 1-based byte position a of a record."""
    text = text.encode('ascii') if isinstance(text, str) else text
    buf[a - 1:a - 1 + len(text)] = text


def _ceos_position_record(length, codes, times, pos, vel, day, frame='EARTH CENTERED ROTATING', hour_angle=None, pos_scale=1.0, vel_scale=1.0):
    """A CEOS platform position record: the state vectors (m and m/s, divided by the scales when written) at evenly
    spaced times (s of the day)."""
    pp = bytearray(b' ' * length)
    pp[:12] = _ceos_header(3, codes, length)
    sci = lambda v: f'{v:.15E}'.rjust(22)
    for a, v in ((141, len(times)), (145, day.year), (149, day.month), (153, day.day), (157, day.timetuple().tm_yday)):
        _ceos_put(pp, a, f'{v:4d}')
    _ceos_put(pp, 161, sci(times[0])); _ceos_put(pp, 183, sci(times[1] - times[0])); _ceos_put(pp, 205, frame.ljust(64))
    _ceos_put(pp, 269, sci(-9999.0 if hour_angle is None else hour_angle))
    for j in range(len(times)):
        for c in range(3):
            _ceos_put(pp, 387 + 22 * (6 * j + c), sci(pos[j, c] / pos_scale))
            _ceos_put(pp, 387 + 22 * (6 * j + 3 + c), sci(vel[j, c] / vel_scale))
    return pp


def _ceos_d(v, w=22):
    """A number as CCRS's leaders write it: a mantissa below one and a D exponent ('0.638957360000000D+05')."""
    e = int(np.floor(np.log10(abs(v)))) + 1 if v else 0
    return f'{v / 10.0 ** e:.15f}D{e:+03d}'.rjust(w)


@_warnings.positional_options('flavor', 'prf', 'missing', 'swst_step', 'r_margin', 'troposphere', 'name',
                              'clock_code', 'corrupt', 'day')
def write_ers(directory, col, pos, amp, lat, lon, height=0.0, heading=0.0, *, flavor='esa', prf=1679.9, missing=(), swst_step=None,
              r_margin=1500.0, troposphere=True, name=None, clock_code=1228527366, corrupt=(), day=None):
    """Write an ERS-1/2 SAR raw (CEOS) look-alike of scatterers pos [N, 3] (simulator frame) under the track of the
    collection col (its antenna positions, one per pulse, flown at the PRF nearest `prf` that the PRI code can hold):
    the data file (a descriptor record, then one 11644-byte record per line: 412 bytes of header and prefix with
    the auxiliary bytes io.read_ers reads, and 5616 samples of 5-bit I and Q about 15.5) and the leader (data set
    summary and platform position records). flavor 'esa': DAT_01.001 and LEA_01.001 as ESA's processing facilities
    write them (record type 11, the chirp's quadratic coefficient in the leader); 'asf': <name>.000.raw and
    <name>.000.ldr as ASF's level 0 frames (record type 10, no chirp coefficient, left-justified numbers); 'ccrs':
    <name>.dat and <name>.ldr as the Canadian station's (CCRS, Gatineau: 'GTS - ERS') of the GMTSAR archive: records
    of 12,060 bytes (the auxiliary bytes at byte 193, ten before ESA's; the samples at 413 and 416 bytes of zero
    suffix after them; each record's time in milliseconds of the day), a leader of 13,776 bytes whose data set
    summary rounds the sampling rate to 18.96 MHz and leaves out the scene id and the first line's time, and whose
    platform position record holds one vector 2,430 s before the lines, labelled inertial but Earth-fixed, without
    time interval or hour angle. A 'ccrs' look-alike flies, in place of col's track, the orbit through its middle
    (an Earth-fixed velocity along the track with the speed of a circular orbit, integrated by raw.propagate_orbit),
    so that the reader's integration from that one vector can reproduce it.
    The chirp is ERS's (4.17788e11 Hz/s over 37.12 us, 37.10 for 'asf' and 'ccrs', sampled at 18.962468 MHz,
    upward) at 5.3 GHz whatever the collection's band. Each line records the echo of the pulse sent nine intervals
    earlier, the window opening after the sampling window start time code less the electronic delay of 6.622 us; a
    line's time (when its window is sampled) is written as the on-board counter of 1/256 s, latched every fourth
    line, against the leader's satellite clock pair. missing: indices of pulses whose lines are left out of the
    file (the image format counter skips them). corrupt: indices of pulses whose lines carry random auxiliary bytes
    (two such lines in CCRS's frame of orbit 23528). swst_step: (pulse index, code step): the window start code
    changes there, as when the instrument follows the terrain. troposphere: the echoes carry the standard
    atmosphere's delay. day: the date of the lines (datetime.date; default 1999-09-15)."""
    import datetime
    import os
    from . import raw
    if flavor not in ('esa', 'asf', 'ccrs'):
        raise ValueError(f"flavor must be 'esa', 'asf' or 'ccrs', not {flavor!r}")
    fs, fc, unit = raw.ERS_SAMPLING, raw.ERS_CARRIER, raw.ERS_UNIT
    T = 37.12e-6 if flavor == 'esa' else 37.10e-6
    rate = raw.ERS_CHIRP_RATE
    L = int(round(T * fs))
    uu = (np.arange(L) - 0.5 * (L - 1)) / fs
    chirp = np.exp(1j * np.pi * rate * uu ** 2).astype(np.complex64)
    n = 5616
    ant_l = np.asarray(col.ant, np.float64)
    ant = to_ecf(ant_l, lat, lon, height, heading)
    pts = to_ecf(np.asarray(pos, np.float64), lat, lon, height, heading)
    P = len(ant)
    pri_code = int(round(1.0 / prf / unit)) - 2
    pri = (pri_code + 2) * unit
    ccrs = flavor == 'ccrs'
    if ccrs:
        t = 66000.0 + np.arange(P) * pri
        p_mid = ant[P // 2]
        up = p_mid / np.linalg.norm(p_mid)
        y = to_ecf(np.array([0.0, 1.0, 0.0]), lat, lon, height, heading) - to_ecf(np.zeros(3), lat, lon, height, heading)
        y -= (y @ up) * up
        y /= np.linalg.norm(y)
        w = np.cross([0.0, 0.0, raw._EARTH_RATE], p_mid)
        b, c = y @ w, w @ w - raw._EARTH_MU / np.linalg.norm(p_mid)
        v_mid = (-b + np.sqrt(b * b - c)) * y                               # inertial speed that of a circular orbit
        ant, vel_orbit = raw.propagate_orbit(t[P // 2:P // 2 + 1], p_mid[None], v_mid[None], t)
        ant_l = from_ecf(ant, lat, lon, height, heading)
        node_t = t[P // 2] - 2430.0
        node_p, node_v = raw.propagate_orbit(t[P // 2:P // 2 + 1], p_mid[None], v_mid[None], np.array([node_t]))
    r = np.linalg.norm(pts[None, :, :] - ant[:, None, :], axis=2)
    swst0 = int(np.floor((2.0 * (r.min() - r_margin) / C - raw.ERS_RANK * pri + raw.ERS_RANGE_DELAY) / unit))
    if not 0 < swst0 < 65535:
        raise ValueError('the scene is too near or too far for nine pulse intervals at this PRF')
    swst = np.full(P, swst0)
    if swst_step is not None:
        swst[int(swst_step[0]):] += int(swst_step[1])
    tau0 = raw.ERS_RANK * pri + swst * unit - raw.ERS_RANGE_DELAY          # first-sample delay of each line
    day = datetime.date(1999, 9, 15) if day is None else day
    t = 66000.0 + np.arange(P) * pri                                        # the pulses' times
    vel = vel_orbit if ccrs else np.gradient(ant, t, axis=0)
    fake = Collect(fc - 8 * 1e3, 1e3, 16, ant_l, 1.0)                        # raw_echoes takes the carrier from fmin + (K // 2) df
    z = np.zeros((P, n), np.complex64)
    for code in np.unique(swst):
        m = swst == code
        sub = Collect(fake.fmin, fake.df, fake.K, ant_l[m], 1.0)
        z[m] = raw_echoes(sub, pos, amp, fs, chirp, C * tau0[m][0] / 2.0, n, lat, lon, height, heading, vel=vel[m], troposphere=troposphere)
    scale = 15.0 / max(np.abs(z.real).max(), np.abs(z.imag).max(), 1e-30)
    iq = np.empty((P, n, 2), np.uint8)
    iq[:, :, 0] = np.clip(np.floor(z.real * scale + 16.0), 0, 31)
    iq[:, :, 1] = np.clip(np.floor(z.imag * scale + 16.0), 0, 31)
    t_line = t + tau0.min()                                                  # a line is stamped when its window is sampled
    clock_utc = 65000.0                                                      # the clock pair: this second of the day at clock_code
    tick = 1.0 / 256.0
    icu = clock_code + np.floor((t_line - clock_utc) / tick).astype(np.int64)
    icu = icu[(np.arange(P) // 4) * 4]                                       # latched every fourth line
    left = flavor == 'asf'
    num = lambda v, w, prec=7: (f'{v:.{prec}f}'.ljust(w) if left else f'{v:{w}.{prec}f}')[:w]
    fd = bytearray(b' ' * 720); fd[:12] = _ceos_header(1, (63, 192, 18, 18), 720)
    ds = bytearray(b' ' * 1886); ds[:12] = _ceos_header(2, (10, 10, 31, 20), 1886)
    hms = lambda sec: f'{int(sec // 3600):02d}{int(sec % 3600 // 60):02d}{int(sec % 60):02d}{int(round(sec % 1 * 1000)):03d}'
    _ceos_put(ds, 37, 'ORBIT=00001-FRAME=0001'.ljust(32)); _ceos_put(ds, 69, (day.strftime('%Y%m%d') + hms(t_line[P // 2])).ljust(32))
    _ceos_put(ds, 397, 'ERS2'.ljust(16)); _ceos_put(ds, 501, num(C / fc if left else 0.056666, 16)); _ceos_put(ds, 519, 'LINEAR FM CHIRP ')
    if flavor == 'esa':
        _ceos_put(ds, 647, f'{rate / 2.0:16.7E}')
    _ceos_put(ds, 711, num(fs / 1e6, 16)); _ceos_put(ds, 743, num(T * 1e6, 16)); _ceos_put(ds, 799, '       5'); _ceos_put(ds, 935, num(1.0 / pri, 16))
    _ceos_put(ds, 983, (str(clock_code).ljust(16) if left else f'{clock_code:16d}')); _ceos_put(ds, 999, (day.strftime('%Y%m%d') + hms(clock_utc)).ljust(32))
    _ceos_put(ds, 1031, f'{3906250:8d}'); _ceos_put(ds, 1047, ('ASF' if left else 'ES').ljust(16)); _ceos_put(ds, 1063, ('SKY' if left else 'VMP').ljust(8))
    if ccrs:
        # CCRS's leader: a 4,096-byte data set summary (sampling rate rounded, no scene id, no first line time) and
        # an 8,960-byte platform position record of one vector without interval or hour angle
        ds = bytearray(b' ' * 4096); ds[:12] = _ceos_header(2, (18, 10, 18, 20), 4096)
        _ceos_put(ds, 21, 'ERS-2 -SAR-RAW  '); _ceos_put(ds, 69, (day.strftime('%Y%m%d') + hms(t_line[P // 2])).ljust(32))
        _ceos_put(ds, 397, 'ERS-2'.ljust(16)); _ceos_put(ds, 501, f'{0.05656:16.7f}'); _ceos_put(ds, 519, 'LINEAR FM CHIRP ')
        _ceos_put(ds, 647, f'{rate / 2.0:16.7E}'); _ceos_put(ds, 711, f'{18.9599991:16.7f}'); _ceos_put(ds, 743, f'{37.0999985:16.7f}')
        _ceos_put(ds, 935, f'{1680.0:16.7f}'); _ceos_put(ds, 983, f'{clock_code:16d}')
        _ceos_put(ds, 999, (day.strftime('%Y%m%d') + hms(clock_utc)).ljust(32)); _ceos_put(ds, 1031, f'{3906250:8d}')
        _ceos_put(ds, 1047, 'GTS - ERS'.ljust(16)); _ceos_put(ds, 1063, 'GTS-ERS ')
        pp = bytearray(b' ' * 8960); pp[:12] = _ceos_header(3, (18, 30, 18, 20), 8960)
        _ceos_put(pp, 141, f'{1:4d}{day.year:4d}{day.month:4d}{day.day:4d}{day.timetuple().tm_yday:4d}')
        _ceos_put(pp, 161, _ceos_d(node_t)); _ceos_put(pp, 205, 'INERTIAL'.ljust(64))
        for c_ in range(3):
            _ceos_put(pp, 387 + 22 * c_, _ceos_d(node_p[0, c_])); _ceos_put(pp, 453 + 22 * c_, _ceos_d(node_v[0, c_]))
    else:
        ts = np.linspace(t_line[0], t_line[-1], 5)                           # five vectors over the lines, as the products carry
        v0 = vel[P // 2]
        sv_pos = ant[P // 2][None] + (ts - t[P // 2])[:, None] * v0[None]
        pp = _ceos_position_record(1046, (10, 30, 31, 20), ts, sv_pos, np.repeat(v0[None], 5, 0), day,
                                   'EARTH CENTERED ROTATING' if left else 'Earth Centred Rotating')
    os.makedirs(directory, exist_ok=True)
    if ccrs:
        name = name or 'e2_000_0000_00001'
        led_name, dat_name = f'{name}.ldr', f'{name}.dat'
    else:
        name = name or 'E2_00001_STD_L0_F001'
        led_name, dat_name = ('LEA_01.001', 'DAT_01.001') if flavor == 'esa' else (f'{name}.000.ldr', f'{name}.000.raw')
    with open(os.path.join(directory, led_name), 'wb') as fh:
        fh.write(bytes(fd) + bytes(ds) + bytes(pp))
    rl = 412 + 2 * n + (416 if ccrs else 0)
    a = 192 if ccrs else 202                                                 # the auxiliary data's fixed code
    keep = np.setdiff1d(np.arange(P), np.asarray(missing, int))
    idf = bytearray(b' ' * rl); idf[:12] = _ceos_header(1, (63, 192, 18, 18), rl)
    _ceos_put(idf, 181, f'{len(keep):6d}'); _ceos_put(idf, 187, f'{rl:6d}'); _ceos_put(idf, 249, f'{n:8d}')
    _ceos_put(idf, 277, ' 412' if left else ' 400'); _ceos_put(idf, 281, f'{2 * n:8d}')
    if ccrs:
        _ceos_put(idf, 289, ' 416')
    recs = np.zeros((len(keep), rl), np.uint8)
    ifc0 = 713385
    rng = np.random.default_rng(7)
    for j, i in enumerate(keep):
        pre = bytearray(412)
        pre[:12] = _ceos_header(j + 2, (50, 10 if left or ccrs else 11, 18 if ccrs else 31, 20), rl)
        pre[12:16] = (j + 1).to_bytes(4, 'big'); pre[24:28] = n.to_bytes(4, 'big')
        if ccrs:                                                             # the record's time, milliseconds of the day
            pre[36:40] = day.year.to_bytes(4, 'big'); pre[40:44] = day.timetuple().tm_yday.to_bytes(4, 'big')
            pre[44:48] = int(t_line[i] * 1e3).to_bytes(4, 'big')
        pre[a] = 0xAA; pre[a + 2:a + 6] = int(icu[i]).to_bytes(4, 'big'); pre[a + 6] = 0xAA; pre[a + 7] = 0xC0
        pre[a + 8:a + 12] = ((ifc0 + int(i)) & 0xFFFFFF).to_bytes(4, 'big'); pre[a + 12:a + 14] = int(swst[i]).to_bytes(2, 'big')
        pre[a + 14:a + 16] = pri_code.to_bytes(2, 'big'); pre[a + 16] = 28; pre[a + 17] = 38
        if i in corrupt:
            pre[a:a + 18] = rng.integers(0, 256, 18, dtype=np.uint8).tobytes()
        recs[j, :412] = np.frombuffer(bytes(pre), np.uint8)
        recs[j, 412:412 + 2 * n] = iq[i].reshape(-1)
    with open(os.path.join(directory, dat_name), 'wb') as fh:
        fh.write(bytes(idf)); fh.write(recs.tobytes())
    return dict(fs=fs, chirp=chirp, tx=ant, times=t, pri=pri, swst=swst, data=os.path.join(directory, dat_name), lines=len(keep),
                leader=os.path.join(directory, led_name))


@_warnings.positional_options('beam', 'prf', 'samples', 'missing', 'agc', 'start_step', 'beams', 'r_margin',
                              'troposphere', 'replica_first', 'dense_orbit')
def write_radarsat1(directory, col, pos, amp, lat, lon, height=0.0, heading=0.0, *, beam=17, prf=1257.0, samples=6000, missing=(),
                    agc=(8, None), start_step=None, beams=1, r_margin=1500.0, troposphere=True, replica_first=6, dense_orbit=True):
    """Write a RADARSAT-1 raw signal product look-alike (CEOS, as the Canadian processing facility's RAW product:
    dat_01.001 and lea_01.001 in the directory) of scatterers pos [N, 3] (simulator frame) under the track of the
    collection col, flown at the PRF nearest `prf` that the PRF code can hold. beam: the beam code (17: F2; 16 to 20
    the fine beams at 32.3 MHz with the 30.3 MHz pulse; 1 and 2 at 18.5 MHz; 3 to 10 at 12.9 MHz); the pulse is
    the nominal one (42 us, sweeping downward). Each signal record holds the 192-byte header and prefix, the 50
    bytes of auxiliary data io.read_radarsat1 decodes (payload status, beam sequence, number of beams, ADC rate,
    PRF, window start and duration codes, time stamp, replica flag, receiver attenuation), on every eighth line
    from replica_first the pulse replica (44.559 us of samples), and the echo as 4-bit two's complement I and Q
    bytes; the records with a replica are longer. agc: (attenuation in dB, None) or (dB, (pulse index, dB after
    it)): the samples of a line are recorded through its attenuation. missing: pulses left out of the file.
    start_step: (pulse index, code step) of the receive window start. beams: the number of beams written to the
    auxiliary data (more than 1 marks ScanSAR). The leader's state vectors are in the inertial frame with the
    Greenwich hour angle, positions in m and velocities in mm/s as the facility writes them: nine vectors 2 s
    apart around the collection (dense_orbit; a simulator track is a straight line, not an orbit that could be
    integrated across the facility's 8 minutes). The line's time stamp is the time its window is sampled."""
    import datetime
    import os
    from . import raw
    adc = 0 if beam >= 16 else (1 if beam in (1, 2) else 2)
    fs = raw.RSAT_OSCILLATOR / (4.0, 7.0, 10.0)[adc]
    unit, fc = 6.0 / fs, raw.RSAT_CARRIER
    T, rate = raw.RSAT_PULSE, raw.RSAT_CHIRP_RATE[adc]
    L = int(round(T * fs))
    uu = (np.arange(L) - 0.5 * (L - 1)) / fs
    chirp = np.exp(1j * np.pi * rate * uu ** 2).astype(np.complex64)
    dcode = int(np.ceil((samples + 2) / 6.0)) - 1
    n = 8 * (((dcode + 1) * 6 - 2) // 8)
    ant_l = np.asarray(col.ant, np.float64)
    ant = to_ecf(ant_l, lat, lon, height, heading)
    pts = to_ecf(np.asarray(pos, np.float64), lat, lon, height, heading)
    P = len(ant)
    pcode = int(round(1.0 / prf / unit)) - 2
    pri = (pcode + 2) * unit
    r = np.linalg.norm(pts[None, :, :] - ant[:, None, :], axis=2)
    tau_near = 2.0 * (r.min() - r_margin) / C + raw.RSAT_RANGE_DELAY
    rank = int(tau_near // pri)
    scode0 = int(np.floor((tau_near - rank * pri) / unit)) - 5
    if not 0 <= scode0 < 4000:
        raise ValueError('the near range leaves no receive window start code at this PRF; change r_margin')
    scode = np.full(P, scode0)
    if start_step is not None:
        scode[int(start_step[0]):] += int(start_step[1])
    tau0 = (5 + scode) * unit + rank * pri - raw.RSAT_RANGE_DELAY
    att = np.full(P, float(agc[0]))
    if agc[1] is not None:
        att[int(agc[1][0]):] = float(agc[1][1])
    day = datetime.date(2002, 6, 16)
    t = 7400.0 + np.arange(P) * pri
    vel = np.gradient(ant, t, axis=0)
    fake = Collect(fc - 8 * 1e3, 1e3, 16, ant_l, 1.0)
    z = np.zeros((P, n), np.complex64)
    for code in np.unique(scode):
        m = scode == code
        sub = Collect(fake.fmin, fake.df, fake.K, ant_l[m], 1.0)
        z[m] = raw_echoes(sub, pos, amp, fs, chirp, C * tau0[m][0] / 2.0, n, lat, lon, height, heading, vel=vel[m], troposphere=troposphere)
    z *= 7.0 / max(np.abs(z.real).max(), np.abs(z.imag).max(), 1e-30) * 10.0 ** (att.max() / 20.0)      # full scale at the largest attenuation
    z *= (10.0 ** (-att / 20.0))[:, None]
    enc = lambda v: (np.clip(np.floor(v), -8, 7).astype(np.int64) & 0x0F).astype(np.uint8)
    t_line = t + tau0.min()                                          # a line is stamped when its window is sampled
    nrep = int(raw.RSAT_REPLICA * fs)
    rep = np.zeros(nrep, np.complex64)
    rep[40:40 + L] = 7.0 * chirp
    rep_bytes = np.stack([enc(rep.real), enc(rep.imag)], 1).reshape(-1)
    # leader: descriptor, data set summary, platform position (inertial, hour angle, m and mm/s)
    fd = bytearray(b' ' * 720); fd[:12] = _ceos_header(1, (63, 192, 18, 18), 720)
    ds = bytearray(b' ' * 4096); ds[:12] = _ceos_header(2, (10, 10, 18, 20), 4096)
    _ceos_put(ds, 21, 'SIMULATED-R1'.ljust(16)); _ceos_put(ds, 397, 'RSAT-1'.ljust(16)); _ceos_put(ds, 477, f'{90.0:8.3f}')
    _ceos_put(ds, 501, f'{0.05656:16.7f}'); _ceos_put(ds, 1111, 'UNPROCESSED SIGNAL DATA'.ljust(32))
    ts = t_line[P // 2] + 2.0 * np.arange(-4, 5) if dense_orbit else t_line[P // 2] + 480.0 * np.arange(-7, 8)
    v0 = vel[P // 2]
    pe = ant[P // 2][None] + (ts - t[P // 2])[:, None] * v0[None]
    ve = np.repeat(v0[None], len(ts), 0)
    gha, om = 71.25, 7.2921158553e-5
    th = np.radians(gha) + om * (ts - ts[0])
    c, s_ = np.cos(th), np.sin(th)
    pi = np.stack([c * pe[:, 0] - s_ * pe[:, 1], s_ * pe[:, 0] + c * pe[:, 1], pe[:, 2]], 1)
    wx, wy = ve[:, 0] - om * pe[:, 1], ve[:, 1] + om * pe[:, 0]
    vi = np.stack([c * wx - s_ * wy, s_ * wx + c * wy, ve[:, 2]], 1)
    pp = _ceos_position_record(8960, (10, 30, 18, 20), ts, pi, vi, day, 'INERTIAL', hour_angle=gha, vel_scale=1e-3)
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, 'lea_01.001'), 'wb') as fh:
        fh.write(bytes(fd) + bytes(ds) + bytes(pp))
    out = bytearray(b' ' * 16252); out[:12] = _ceos_header(1, (63, 192, 18, 18), 16252)
    _ceos_put(out, 277, ' 180')
    keep = np.setdiff1d(np.arange(P), np.asarray(missing, int))
    doy = day.timetuple().tm_yday
    nrec = 0
    for i in keep:
        has = i >= replica_first and (i - replica_first) % 8 == 0
        a = bytearray(50)
        a[0:4] = (0x352EF853).to_bytes(4, 'big'); a[8] = 0x80; a[18:20] = int(beam).to_bytes(2, 'big')
        a[22] = ((beams - 1) << 6) | (adc << 4)
        a[25] = pcode >> 5; a[26] = (pcode & 0x1F) << 3
        a[27] = int(scode[i]) >> 4; a[28] = (int(scode[i]) & 0x0F) << 4
        a[29] = dcode >> 4; a[30] = (dcode & 0x0F) << 4
        sec = int(np.floor(t_line[i])); ms = int(np.floor((t_line[i] - sec) * 1e3)); us = int(round(((t_line[i] - sec) * 1e3 - ms) * 1e3))
        if us == 1000:
            us = 999
        a[43] = (doy >> 3) & 0xFF; a[44] = ((doy & 0x7) << 5) | ((sec >> 12) & 0x1F); a[45] = (sec >> 4) & 0xFF
        a[46] = ((sec & 0x0F) << 4) | ((ms >> 6) & 0x0F); a[47] = ((ms & 0x3F) << 2) | ((us >> 8) & 0x03); a[48] = us & 0xFF
        a[49] = (0x40 if has else 0) | (int(att[i]) & 0x3F)
        body = (rep_bytes.tobytes() if has else b'') + np.stack([enc(z[i].real), enc(z[i].imag)], 1).reshape(-1).tobytes()
        length = 192 + 50 + len(body)
        pre = bytearray(192)
        pre[:12] = _ceos_header(nrec + 2, (50, 10, 18, 20), length)
        pre[12:16] = (nrec + 1).to_bytes(4, 'big'); pre[24:28] = (len(body) // 2).to_bytes(4, 'big')
        pre[36:40] = day.year.to_bytes(4, 'big'); pre[40:44] = doy.to_bytes(4, 'big'); pre[44:48] = int(t_line[i] * 1e3).to_bytes(4, 'big')
        out += bytes(pre) + bytes(a) + body
        nrec += 1
    with open(os.path.join(directory, 'dat_01.001'), 'wb') as fh:
        fh.write(bytes(out))
    return dict(fs=fs, chirp=chirp, tx=ant, times=t, pri=pri, rank=rank, samples=n, lines=nrec, data=os.path.join(directory, 'dat_01.001'),
                rate=rate, attenuation=att)


@_warnings.positional_options('speed', 'bandwidth', 'range_decimation', 'chirp_duration', 'r_margin', 'rank', 'pol',
                              'swath', 'gps_start', 'internal_delay', 'cal_packets', 'troposphere', 'bursts', 'aba',
                              'gain')
def write_sentinel1(path, col, pos, amp, lat, lon, height=0.0, heading=0.0, *, speed=7500.0, bandwidth=None, range_decimation=0,
                    chirp_duration=20e-6, r_margin=200.0, rank=None, pol='HH', swath=1, gps_start=1.4e9, internal_delay=433e-9,
                    cal_packets=4, troposphere=True, bursts=None, aba=None, gain=None):
    """Write a Sentinel-1 Level-0 measurement file look-alike of scatterers pos [N, 3] (simulator frame): one
    space packet per pulse with the primary and secondary headers io.read_sentinel1 reads (datation, radar
    configuration with the chirp encoded as start frequency, ramp rate and length, rank, PRI, SWST, SWL, SES
    message with the echo signal type, number of quads) and the echoes as 10-bit decimation-only user data (BAQ mode
    0); the position and velocity records sub-commutated over the first 22 packets of every 64. The sampling rate
    follows the range decimation code (default 0: 112.6 MHz) and the chirp bandwidth is the collection's unless
    given; internal_delay (s) the instrument's internal delay, which delays the echoes and positions the chirp in the
    cal_packets calibration packets of each type written ahead of the echoes (io.read_sentinel1 estimates it from
    them; in burst modes the echoes arrive sentinel1.echo_delay_correction earlier than that, for the mission the file
    name starts with, as the instrument's do and the reader corrects); the data of each packet are the echo of the
    pulse sent `rank` intervals earlier (default: as many as the near range spans), and the packet is stamped at the latch time before its own pulse. The radar looks right. troposphere: the echoes carry the standard atmosphere's delay, which the reader removes by default.
    Burst modes: bursts [(swath number, first pulse, pulses), ...] writes only those pulses, each run with its swath
    number and with the first `rank` packets of each run empty (their windows close before the run's first echo
    returns, as in IW); aba [Np] the azimuth beam address of each packet; gain [Np, N] the scatterers' gain in each
    pulse's echo (raw_echoes; a steered beam's pattern). write_sentinel1_tops builds all three."""
    from . import sentinel1 as s1
    ant_l = np.asarray(col.ant, np.float64)
    ant = to_ecf(ant_l, lat, lon, height, heading)
    pts = to_ecf(np.asarray(pos, np.float64), lat, lon, height, heading)
    P = len(ant)
    fs = s1.sampling_frequency(range_decimation)
    bw = float(col.K * col.df if bandwidth is None else bandwidth)
    if bw > 0.9 * fs:
        raise ValueError(f'bandwidth {bw / 1e6:.1f} MHz exceeds the sampling rate of decimation code {range_decimation} ({fs / 1e6:.1f} MHz)')
    # the chirp as the headers encode it: ramp rate and start frequency quantized like the instrument's fields
    prr_code = int(round(bw / chirp_duration * 2 ** 21 / s1.F_REF ** 2))
    txprr = prr_code * s1.F_REF ** 2 / 2 ** 21
    psf_code = int(round((bw / 2 - txprr / (4 * s1.F_REF)) * 2 ** 14 / s1.F_REF))
    txpsf = txprr / (4 * s1.F_REF) - psf_code * s1.F_REF / 2 ** 14
    pl_code = int(round(chirp_duration * s1.F_REF))
    txpl = pl_code / s1.F_REF
    chirp = s1.chirp(txpsf, txprr, txpl, fs)
    L = len(chirp)
    t = gps_start + np.cumsum(np.r_[0.0, np.linalg.norm(np.diff(ant_l, axis=0), axis=1)]) / speed
    pri = float(np.median(np.diff(t)))
    pri_code = int(round(pri * s1.F_REF)); pri = pri_code / s1.F_REF
    t = gps_start + np.arange(P) * pri                          # the instrument's own uniform timing
    vel = np.gradient(ant, t, axis=0)
    r = np.linalg.norm(pts[None, :, :] - ant[:, None, :], axis=2)
    r_near = r.min() - r_margin
    # the window starts SWST + the suppressed transient after the pulse sent `rank` intervals before the packet's own
    tau_first = 2.0 * r_near / C + internal_delay          # the window's label: the echoes arrive late by the delay
    if rank is None:                        # the pulse intervals the echo spans (default: as many as fit)
        rank = max(0, int((tau_first - s1.T_SUPPRESSED) // pri))
    swst_code = int(round((tau_first - rank * pri - s1.T_SUPPRESSED) * s1.F_REF))
    if swst_code < 0:
        raise ValueError('the near range is too short for this rank and PRI')
    tau0 = rank * pri + swst_code / s1.F_REF + s1.T_SUPPRESSED
    # in burst modes the echoes' delay is the calibration packets' less the reader's correction, as found for the
    # instrument (sentinel1.echo_delay_correction of the mission the file name starts with, which io.read_sentinel1
    # adds back)
    import os
    mission = os.path.basename(str(path)).split('-')[0].upper()
    echo_delay = internal_delay - (s1.echo_delay_correction(mission) if bursts is not None else 0.0)
    n = int(np.ceil(2.0 * (r.max() + r_margin) / C * fs - (tau0 - echo_delay) * fs)) + L
    n += n % 2
    nq = n // 2
    # the instrument's internal delay: echoes arrive late by it, and the calibration packets (the chirp through the
    # internal paths, the packet data starting at the nominal transmit time) show it as the chirp's position
    z = raw_echoes(col, pos, amp, fs, chirp, C * (tau0 - echo_delay) / 2.0, n, lat, lon, height, heading, vel=vel, troposphere=troposphere,
                   gain=gain)
    scale = 400.0 / max(np.abs(z.real).max(), np.abs(z.imag).max(), 1e-30)
    zi = np.clip(np.round(z.real * scale), -511, 511).astype(int); zq = np.clip(np.round(z.imag * scale), -511, 511).astype(int)
    swl_code = int(round(n / fs * s1.F_REF))
    n_cal = L + 2 * int(round(1.5e-6 * fs)); n_cal += n_cal % 2
    tc_ = np.arange(n_cal) / fs - internal_delay
    zc = np.where((tc_ >= 0) & (tc_ < txpl), np.exp(2j * np.pi * (txpsf * tc_ + 0.5 * txprr * tc_ ** 2)), 0) * 400.0
    zci = np.clip(np.round(zc.real), -511, 511).astype(int); zcq = np.clip(np.round(zc.imag), -511, 511).astype(int)
    # sub-commutated position and velocity records: the state vector at the start of each 64-packet cycle
    words = {}
    for c0 in range(0, P, 64):
        tc = t[c0] - rank * pri
        pos_c, vel_c = ant[c0], vel[c0]
        raw = pos_c.astype('>f8').tobytes() + vel_c.astype('>f4').tobytes() + bytes([0]) + int(np.floor(tc)).to_bytes(4, 'big') + int(round((tc - np.floor(tc)) * 2 ** 24)).to_bytes(3, 'big')
        for i in range(22):
            words[c0 + i] = int.from_bytes(raw[2 * i:2 * i + 2], 'big')

    def codes(vals):
        return ''.join(('1' if v < 0 else '0') + format(abs(int(v)), '09b') for v in vals)

    def align(b):
        return b + '0' * (-len(b) % 16)

    def packet(seq, time, zr, zq_, signal_type, nq_, subcom=0, swath_=swath, aba_=0):
        user_bits = align(codes(zr[0::2])) + align(codes(zr[1::2])) + align(codes(zq_[0::2])) + align(codes(zq_[1::2]))
        user_bits += '0' * (-len(user_bits) % 32)
        user = bytes(int(user_bits[k:k + 8], 2) for k in range(0, len(user_bits), 8))
        h = bytearray(68)
        pdl = 62 + len(user) - 1
        h[0:2] = (0x0800 | 1052).to_bytes(2, 'big'); h[2:4] = (0xC000 | (seq & 0x3FFF)).to_bytes(2, 'big'); h[4:6] = pdl.to_bytes(2, 'big')
        coarse = int(np.floor(time)); fine = int(np.floor((time - coarse) * 65536)) & 0xFFFF     # read back as (code + 0.5) lsb
        h[6:10] = coarse.to_bytes(4, 'big'); h[10:12] = fine.to_bytes(2, 'big'); h[12:16] = (0x352EF853).to_bytes(4, 'big')
        h[16:20] = (1).to_bytes(4, 'big'); h[20] = 11; h[21] = 1 if pol[1] == 'H' else 0
        h[26] = subcom; h[27:29] = words.get(seq, 0).to_bytes(2, 'big') if subcom else b'\0\0'
        h[29:33] = seq.to_bytes(4, 'big'); h[33:37] = seq.to_bytes(4, 'big')
        h[37] = 0; h[38] = 31; h[40] = range_decimation; h[41] = 0
        h[42:44] = (0x8000 | prr_code).to_bytes(2, 'big'); h[44:46] = (psf_code & 0x7FFF).to_bytes(2, 'big'); h[46:49] = pl_code.to_bytes(3, 'big')
        h[49] = rank; h[50:53] = pri_code.to_bytes(3, 'big'); h[53:56] = swst_code.to_bytes(3, 'big'); h[56:59] = swl_code.to_bytes(3, 'big')
        h[59] = ({'HH': 1, 'HV': 2, 'VH': 5, 'VV': 6}[pol.upper()] << 4); h[62] = 0; h[63] = signal_type << 4; h[64] = swath_
        h[60] = (aba_ >> 6) & 0xF; h[61] = (aba_ & 0x3F) << 2
        h[65:67] = nq_.to_bytes(2, 'big')
        return bytes(h) + user

    out = bytearray()
    # the calibration sequence ahead of the echoes: tx, rx, epdn, ta and apdn calibration packets (bypass encoded)
    ncal = 0
    for st in (8, 9, 10, 11, 12):
        for _ in range(cal_packets):
            out += packet(0, t[0] - (5 * cal_packets - ncal) * pri - s1.T_LATCH, zci, zcq, st, n_cal // 2)
            ncal += 1
    runs = [(swath, 0, P)] if bursts is None else bursts
    for sw_, first, count in runs:
        for i in range(first, first + count):
            empty = bursts is not None and i - first < rank
            out += packet(i, t[i] - s1.T_LATCH, 0 * zi[i] if empty else zi[i], 0 * zq[i] if empty else zq[i], 0, nq, (i % 64) + 1,
                          swath_=sw_, aba_=0 if aba is None else int(aba[i]))     # stamped at the latch before the pulse
    with open(path, 'wb') as fh:
        fh.write(bytes(out))
    return dict(fs=fs, chirp=chirp, n=n, tx=ant, times=t - rank * pri, tau0=tau0, rank=rank, pri=pri)


@_warnings.positional_options('r0', 'graze_deg', 'speed', 'prf', 'bandwidth', 'bursts', 'gap', 'steering_rate_deg',
                              'antenna_length')
def write_sentinel1_tops(path, pos, amp, lat, lon, height=0.0, heading=0.0, *, r0=850e3, graze_deg=48.0, speed=7500.0, prf=1450.0,
                         bandwidth=40e6, bursts=((11, 400),), gap=0, steering_rate_deg=1.0, antenna_length=12.3, **kw):
    """An IW (TOPS) Level-0 look-alike of scatterers pos [N, 3] (simulator frame): a straight track at `speed` m/s
    whose mid point lies at slant range r0 and grazing angle graze_deg from the scene center, pulses at the PRF, and
    bursts [(swath number, pulses), ...] one after the other (gap pulses between them) on that pulse train. In each
    burst the beam is steered from backward to forward at steering_rate_deg deg/s about its mid time, in steps of
    the azimuth beam address (sentinel1.ABA_STEP, the addresses centered on 125), and each echo carries the two-way
    pattern sinc^2(L (sin(look) - sin(steer)) / lambda) of a uniform aperture of length antenna_length, the look
    angle from broadside counted along the track (forward positive). Other keywords as write_sentinel1.
    -> write_sentinel1's dict and bursts: [(swath, first pulse, pulses, mid time)], steer [Np] (rad, the addresses'
    angles), track_times."""
    from . import sentinel1 as s1
    fc = s1.F_CARRIER
    lam = C / fc
    total = sum(n for _, n in bursts) + gap * (len(bursts) - 1)
    g = np.radians(graze_deg)
    yy = (np.arange(total) - (total - 1) / 2.0) * speed / prf
    ant = np.stack([np.full(total, -r0 * np.cos(g)), yy, np.full(total, r0 * np.sin(g))], 1)
    K = _even(bandwidth / 1e5)
    col = Collect(fmin=fc - (K // 2) * 1e5, df=1e5, K=K, ant=ant, res=C / (2 * bandwidth))
    t = np.arange(total) / prf
    runs, steer, aba = [], np.zeros(total), np.zeros(total, int)
    p0 = 0
    for sw, n in bursts:
        tm = t[p0] + (n - 1) / (2 * prf)
        a = np.round(125 + np.radians(steering_rate_deg) * (t[p0:p0 + n] - tm) / s1.ABA_STEP).astype(int)
        aba[p0:p0 + n] = a
        steer[p0:p0 + n] = (a - 125) * s1.ABA_STEP
        runs.append((sw, p0, n, tm))
        p0 += n + gap
    pts = np.asarray(pos, np.float64)
    u = pts[None, :, :] - ant[:, None, :]
    sin_look = u[..., 1] / np.linalg.norm(u, axis=2)
    gain = np.sinc(antenna_length * (sin_look - np.sin(steer)[:, None]) / lam) ** 2
    info = write_sentinel1(path, col, pts, amp, lat, lon, height, heading, speed=speed, bandwidth=bandwidth,
                           bursts=[(sw, f, n) for sw, f, n, _ in runs], aba=aba, gain=gain, **kw)
    info.update(bursts=runs, steer=steer, track_times=t)
    return info


# ---------------------------------------------------------------- scenes

def change_mask(x, y, scene, part='all'):
    """True where the ground was disturbed between passes.

    Two rectangles plus a 1 m wide diagonal track, all expressed as fractions
    of the scene so the layout scales.
    """
    s = scene
    r1 = (np.abs(x - 0.22 * s) < 0.06 * s) & (np.abs(y + 0.20 * s) < 0.04 * s)
    r2 = (np.abs(x + 0.25 * s) < 0.03 * s) & (np.abs(y - 0.15 * s) < 0.09 * s)
    d = (x + y) / np.sqrt(2.0)
    along = (x - y) / np.sqrt(2.0)
    track = (np.abs(d + 0.05 * s) < 0.5) & (np.abs(along) < 0.3 * s)
    return track if part == 'track' else r1 | r2 | track


def clutter_pair(scene, res, rng, per_cell=4, gamma_t=0.98, n_bright=3,
                 bright_db=30.0):
    """Scatterers for a repeat-pass pair: positions, pass-1 and pass-2 amplitudes.

    Unchanged clutter keeps coherence `gamma_t`; clutter inside the change mask
    is redrawn. A few bright stable reflectors are added to load the dynamic
    range the way corner reflectors and buildings do in real scenes.
    """
    n = int(per_cell * (scene / res) ** 2)
    xy = (rng.random((n, 2)) - 0.5) * scene
    pos = np.concatenate([xy, np.zeros((n, 1))], axis=1)

    def cn(m):
        return (rng.standard_normal(m) + 1j * rng.standard_normal(m)) / np.sqrt(2.0)

    a1 = cn(n)
    a2 = gamma_t * a1 + np.sqrt(1.0 - gamma_t ** 2) * cn(n)
    ch = change_mask(xy[:, 0], xy[:, 1], scene)
    a2[ch] = cn(int(ch.sum()))

    bxy = (rng.random((n_bright, 2)) - 0.5) * 0.7 * scene
    bpos = np.concatenate([bxy, np.zeros((n_bright, 1))], axis=1)
    # amplitude such that the focused peak sits bright_db above mean clutter
    bamp = np.full(n_bright, np.sqrt(per_cell) * 10 ** (bright_db / 20.0), np.complex128)
    pos = np.concatenate([pos, bpos])
    return pos, np.concatenate([a1, bamp]), np.concatenate([a2, bamp])


def point_scene(scene):
    """Isolated unit point targets at off-grid positions (center, mid, corner)."""
    s = scene
    xy = np.array([[0.013, -0.021], [0.21 * s + 0.07, 0.19 * s - 0.04],
                   [-0.36 * s + 0.03, -0.37 * s + 0.11], [0.35 * s, -0.1 * s + 0.05],
                   [-0.12 * s + 0.09, 0.33 * s]])
    pos = np.concatenate([xy, np.zeros((len(xy), 1))], axis=1)
    return pos, np.ones(len(xy), np.complex128)


def taylor_2d(Np, K, nbar=4, sll=35.0):
    from scipy.signal.windows import taylor
    return taylor(Np, nbar=nbar, sll=sll, norm=False)[:, None] * \
        taylor(K, nbar=nbar, sll=sll, norm=False)[None, :]


def ground_grid(n, spacing):
    """Flattened ground-plane pixel coordinates for an n x n image, x = axis 0."""
    ax = (np.arange(n) - n / 2.0) * spacing
    X, Y = np.meshgrid(ax, ax, indexing='ij')
    return X.ravel(), Y.ravel(), np.zeros(n * n)


# ------------------------------------------------- harder change-detection scene

STRATA_DB = (0.0, -10.0, -20.0, -30.0)
CLASSES = (0.9, 0.7, 0.5)          # pass-to-pass coherence of the partially changed patches


def hdr_layout(scene):
    """Geometry of the high-dynamic-range scene: four reflectivity strata as
    bands in y, a grid of 4 m patches with reduced coherence in every stratum,
    and a 1 m wide strip that crosses all strata."""
    s = scene
    edges = np.linspace(-0.44 * s, 0.44 * s, len(STRATA_DB) + 1)
    patches = []                                    # (x0, x1, y0, y1, class index)
    for b in range(len(STRATA_DB)):
        yc = 0.5 * (edges[b] + edges[b + 1])
        for i in range(9):
            xc = (-0.36 + 0.09 * i) * s
            patches.append((xc - 2.0, xc + 2.0, yc - 2.0, yc + 2.0, i % len(CLASSES)))
    return edges, patches


def hdr_stratum(y, scene):
    edges, _ = hdr_layout(scene)
    return np.clip(np.searchsorted(edges, y) - 1, 0, len(STRATA_DB) - 1)


def hdr_change_class(x, y, scene):
    """-1 unchanged, 0..len(CLASSES)-1 partial-change class, len(CLASSES) the strip."""
    _, patches = hdr_layout(scene)
    cls = np.full(np.shape(x), -1)
    for x0, x1, y0, y1, c in patches:
        cls = np.where((x >= x0) & (x < x1) & (y >= y0) & (y < y1), c, cls)
    strip = (np.abs(x - 0.40 * scene) < 0.5) & (np.abs(y) < 0.42 * scene)
    return np.where(strip, len(CLASSES), cls)


def clutter_pair_hdr(scene, res, rng, per_cell=4, gamma_t=0.98, bright_db=50.0):
    """Repeat-pass scatterers with reflectivity strata 0 to -30 dB, patches of
    partial decorrelation, a fully changed 1 m strip, and two reflectors
    `bright_db` above the brightest stratum's clutter power per resolution cell."""
    n = int(per_cell * (scene / res) ** 2)
    xy = (rng.random((n, 2)) - 0.5) * scene
    pos = np.concatenate([xy, np.zeros((n, 1))], axis=1)

    def cn(m):
        return (rng.standard_normal(m) + 1j * rng.standard_normal(m)) / np.sqrt(2.0)

    amp = 10.0 ** (np.asarray(STRATA_DB)[hdr_stratum(xy[:, 1], scene)] / 20.0)
    cls = hdr_change_class(xy[:, 0], xy[:, 1], scene)
    gam = np.full(n, gamma_t)
    for c, g in enumerate(CLASSES):
        gam[cls == c] = g
    gam[cls == len(CLASSES)] = 0.0
    e1 = cn(n)
    e2 = gam * e1 + np.sqrt(1.0 - gam ** 2) * cn(n)
    bxy = np.array([[-0.41 * scene, -0.30 * scene], [-0.41 * scene, 0.31 * scene]])
    bpos = np.concatenate([bxy, np.zeros((2, 1))], axis=1)
    bamp = np.full(2, np.sqrt(per_cell) * 10 ** (bright_db / 20.0), np.complex128)
    return (np.concatenate([pos, bpos]), np.concatenate([amp * e1, bamp]), np.concatenate([amp * e2, bamp]),
            float(n))                               # n = clutter power per sample of a uniformly bright scene
