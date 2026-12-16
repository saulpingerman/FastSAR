"""Small simulated inputs for the examples' --simulate mode, written with fastsar.sim.

None of these is a real radar's file. Each stands in for the product an example names, with a few point targets
whose true positions are known, and is small enough to process in seconds on a laptop's CPU. They need only
FastSAR (and h5py for the NISAR look-alike); with finufft installed the clutter is simulated faster.
"""
import os

import numpy as np

from fastsar import io, sim

LAT, LON, H0 = 40.7934, -77.86, 351.0         # State College, Pennsylvania
C = 299792458.0


def _frame(heading):
    """East, north, up -> the simulator's frame of a track with this heading (degrees)."""
    h = np.radians(heading)
    return np.array([[np.cos(h), np.sin(h), 0.0], [-np.sin(h), np.cos(h), 0.0], [0.0, 0.0, 1.0]])


def _echoes(col, pos, amp):
    """The phase history of scatterers pos [N, 3] (simulator frame): by NUFFT where finufft is installed, else
    exactly in blocks of 50 scatterers."""
    try:
        import finufft  # noqa: F401
        return sim.simulate(col, pos, amp)
    except ImportError:
        return sum(sim.simulate_brute(col, pos[i:i + 50], amp[i:i + 50]) for i in range(0, len(pos), 50))


def scene(seed=0, clutter=1500):
    """Nine bright points 30 m apart over weak clutter on the ground: (east, north, up) [N, 3] from the scene
    center, amplitudes [N]."""
    rng = np.random.default_rng(seed)
    g = np.linspace(-30.0, 30.0, 3)
    pts = np.stack([*np.meshgrid(g, g), np.zeros((3, 3))], -1).reshape(-1, 3)
    cl = np.concatenate([rng.uniform(-45, 45, (clutter, 2)), np.zeros((clutter, 1))], 1)
    amp = 0.5 * (rng.standard_normal(clutter) + 1j * rng.standard_normal(clutter))
    return np.concatenate([pts, cl]), np.concatenate([np.full(9, 30.0 + 0j), amp])


def spotlight(path, heading=30.0, graze=35.0, day=1, noise=0.0, seed=0, beam=None):
    """A 100 m spotlight scene at 6 km (0.5 m resolution) as a CPHD file, the radar on a track of this heading.
    noise: the standard deviation of receiver noise per sample (with its own seed per day). beam: (a, dcx, dcy) an
    antenna pattern the file states (sim.write_cphd), with a reference level, as calibrated products carry."""
    col = sim.make_collect(res=0.5, scene=100.0, r0=6e3, graze_deg=graze)
    enu, amp = scene(seed)
    pos = enu @ _frame(heading)
    if beam is not None:
        amp = amp * sim.beam_gain(col, pos, beam).mean(0)
    S = _echoes(col, pos, amp)
    if noise:
        S = sim.add_noise(S, noise, np.random.default_rng(100 + day))
    kw = dict(pt_ref=1.0, pn_ref=noise ** 2 or 1e-6, beam=beam) if beam is not None else {}
    sim.write_cphd(path, col, S.astype(np.complex64), LAT, LON, height=H0, heading=heading, scene=90.0,
                   start=f'2026-01-{day:02d}T00:00:00.000000Z', **kw)
    return path


def vendor_sicd(cphd, path, plane='slant'):
    """A SICD of the collection, FastSAR's own, standing in for the vendor's: on the slant plane, as most vendors
    deliver a spotlight, or on the ground plane (plane='ground', which a moving beam needs)."""
    import fastsar
    fastsar.process_cphd(cphd, path, plane=plane, autofocus=False, backend='cpu')
    return path


def stripmap(path, heading=30.0):
    """A stripmap (moving beam) CPHD: the scene reference point follows the antenna along the track; five points."""
    col = sim.make_collect(res=0.5, scene=100.0, r0=6e3, graze_deg=35.0)
    srp = np.zeros_like(col.ant)
    srp[:, 1] = col.ant[:, 1]
    tg = np.array([[0.0, 0.0, 0.0], [12.0, -15.0, 0.0], [-15.0, 18.0, 0.0], [10.0, 10.0, 0.0], [-20.0, -20.0, 0.0]])
    dr = np.linalg.norm(tg[None] - col.ant[:, None], axis=-1) - np.linalg.norm(srp - col.ant, axis=1)[:, None]
    S = np.exp(-4j * np.pi / C * col.freqs[None, :, None] * dr[:, None, :]).sum(-1).astype(np.complex64)
    sim.write_cphd(path, col, S, LAT, LON, height=H0, heading=heading, srp=srp)
    return path


def sentinel1_iw(directory, heading=193.0):
    """A Sentinel-1 IW Level-0 look-alike, one measurement file named as ESA names them (the reader takes the
    polarization from the name) in the directory: a burst of each subswath IW1 to IW3, three scatterers in the
    middle subswath. -> its path."""
    path = os.path.join(directory, 's1z-iw-raw-s-vv-sim.dat')
    tg = np.array([[0.0, 0.0, 0.0], [-300.0, 200.0, 0.0], [250.0, -150.0, 0.0]])
    sim.write_sentinel1_tops(path, tg, np.ones(len(tg), complex), LAT, LON, height=H0, heading=heading,
                             bursts=((10, 400), (11, 400), (12, 400)), range_decimation=0)
    return path


def palsar_scansar(directory, heading=30.0):
    """An ALOS PALSAR WB1 level 1.0 look-alike (two beams, three burst cycles) with four scatterers; -> (directory,
    their latitudes, longitudes and heights)."""
    os.makedirs(directory, exist_ok=True)
    tg = np.array([[0.0, 0.0, 0.0], [-4000.0, -900.0, 0.0], [4500.0, -500.0, 0.0], [1000.0, 1400.0, 0.0]])
    sim.write_palsar_scansar(directory, tg, np.ones(len(tg)), LAT, LON, height=H0, heading=heading, cycles=3)
    return directory, io.ecf_to_geodetic(sim.to_ecf(tg, LAT, LON, H0, heading))


def nisar_l0b(path, heading=-12.0):
    """A NISAR L0B RRSD look-alike (HDF5; needs h5py) of a 20 km collection with eight scatterers; -> (path, their
    latitudes, longitudes and heights)."""
    rng = np.random.default_rng(11)
    col = sim.make_collect(res=0.5, scene=60.0, r0=20e3)
    gx, gy = np.meshgrid([-16.0, -2.0, 14.0], [-15.0, 1.0, 17.0], indexing='ij')
    tg = np.stack([gx.ravel()[:8], gy.ravel()[:8], np.zeros(8)], 1)
    sim.write_nisar(path, col, tg, np.exp(1j * rng.uniform(0, 2 * np.pi, 8)), LAT, LON, height=H0, heading=heading)
    return path, io.ecf_to_geodetic(sim.to_ecf(tg, LAT, LON, H0, heading))
