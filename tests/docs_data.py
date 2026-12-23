"""Small simulated files under the names the README and the docs use, for tests/test_docs.py.

    write(directory)    # writes every file of FILES into the directory; returns the paths

All collections look at one scene near Fargo, North Dakota (the center stack.md's ground grid names): nine point
targets over clutter, 100 m across, seen at 6 km in spotlight mode at 0.5 m resolution, with receiver noise and an
antenna pattern the files state. They are small enough
that every block of the docs runs in seconds on two CPU cores, and none of them is a real radar's file: they stand
in for the vendor files the docs name.
"""
import dataclasses
import os
import shutil

import numpy as np

from fastsar import sim

LAT, LON, H0 = 46.9043, -96.8288, 247.7
RES, SCENE = 0.5, 100.0
GEOID = 22.4                       # the docs' geoid height (m); the DEM below is written in heights above it
PT_REF, PN_REF = 3.0e-4, 2.0e-3    # power per sample of a 1 m^2 point at the scene center; noise power per sample
SIGMA0 = 0.1                       # of the clutter (-10 dB)
BEAM = (3.0e4, 0.0, 0.0)           # one-way dB per squared direction cosine, peaking on the scene center

FILES = {
    'scene_CPHD.cphd': 'a spotlight, heading 30 degrees, grazing 35, with PTRef, PNRef and an antenna pattern',
    'collect.cphd': 'the same collection under the name product-options.md uses',
    'scene_SICD.nitf': "a slant-plane SICD of scene_CPHD.cphd (FastSAR's), standing in for the vendor's",
    'a_CPHD.cphd': 'the first pass of a stack: scene_CPHD.cphd',
    'b_CPHD.cphd': 'a repeat pass on the same track nine days later: the same scatterers, new noise',
    'c_CPHD.cphd': 'a pass from another direction (heading 42, grazing 36)',
    'dem.tif': f'a DEM GeoTIFF (EPSG:4326, heights above a geoid {GEOID} m above the ellipsoid) over the scene',
    'Copernicus_DSM_COG_10_N19_00_W156_00_DEM.tif': 'the same DEM under the name of a Copernicus tile',
    's1z-iw-raw-s-vv-sim.dat': 'a Sentinel-1 IW Level-0 look-alike: one IW2 burst of three scatterers',
}


def _targets(rng, density=1.0):
    """Nine 100 m^2 points on a 3 by 3 grid 30 m apart over clutter of sigma zero -10 dB, `density` scatterers per
    m^2, on the ground (east, north, up from the scene center); amplitudes as the file's PTRef states them."""
    g = np.linspace(-30.0, 30.0, 3)
    pts = np.stack([*np.meshgrid(g, g), np.zeros((3, 3))], -1).reshape(-1, 3)
    n = int(density * 90.0 ** 2)
    cl = np.concatenate([rng.uniform(-45, 45, (n, 2)), np.zeros((n, 1))], 1)
    amp = np.sqrt(SIGMA0 / density * PT_REF / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return np.concatenate([pts, cl]), np.concatenate([np.full(9, np.sqrt(100.0 * PT_REF) + 0j), amp])


def _frame(heading):
    """East, north, up -> the simulator's frame of a track with this heading."""
    h = np.radians(heading)
    return np.array([[np.cos(h), np.sin(h), 0.0], [-np.sin(h), np.cos(h), 0.0], [0.0, 0.0, 1.0]])


def _pass(path, enu, amp, heading, graze, day, rng):
    """One collection of the scene under the antenna pattern BEAM (each scatterer's gain averaged over the
    pulses), with receiver noise of PN_REF per sample."""
    col = sim.make_collect(res=RES, scene=SCENE, r0=6e3, graze_deg=graze)
    pos = enu @ _frame(heading)
    S = sim.simulate(col, pos, amp * sim.beam_gain(col, pos, BEAM).mean(0))
    S = sim.add_noise(S, np.sqrt(PN_REF), rng)
    sim.write_cphd(path, col, S.astype(np.complex64), LAT, LON, height=H0, heading=heading, scene=90.0,
                   start=f'2026-01-{day:02d}T00:00:00.000000Z', pt_ref=PT_REF, pn_ref=PN_REF, beam=BEAM)


def _dem(path):
    """A gentle slope (2 m per km to the east) about the scene height, 0.0005 degree posts, as heights above the
    geoid."""
    import rasterio
    from rasterio.transform import from_origin
    n, step = 241, 0.0005
    west, north = LON - step * (n - 1) / 2, LAT + step * (n - 1) / 2
    x = (np.arange(n) - (n - 1) / 2) * step * 111e3 * np.cos(np.radians(LAT))
    h = (H0 - GEOID + 2e-3 * x)[None, :].repeat(n, 0).astype(np.float32)
    with rasterio.open(path, 'w', driver='GTiff', width=n, height=n, count=1, dtype='float32', crs='EPSG:4326',
                       transform=from_origin(west - step / 2, north + step / 2, step, step)) as f:
        f.write(h, 1)


def uneven_orbit(step=0.01):
    """echoes, p, ant, meta, true for stripmap-burst.md's resampling example: the airborne simulation with a pulse
    interval that grows by `step` of itself partway through the collection. p has the mean rate, meta['tx_time'] the
    pulses' own times (which p.eta does not show), true is p with those times as its eta, for a reference."""
    from fastsar import stripmap as sm
    p = sm.make_params(swath=300.0)
    d = np.where(np.arange(p.na - 1) < p.na // 2, 1.0, 1.0 + step)
    t = p.eta0 + np.concatenate([[0.0], np.cumsum(d)]) * (p.na - 1) / d.sum() / p.prf

    class Uneven(sm.StripParams):
        eta = property(lambda self: t)
    true = Uneven(**{f.name: getattr(p, f.name) for f in dataclasses.fields(p)})
    echoes = sm.range_compress(sm.simulate(true, [[0.0, p.r0], [5.0, p.r0 + 60.0]]), p, rwin='taylor')
    ant = np.stack([p.v * t, np.full(p.na, -4000.0), np.full(p.na, 3000.0)], 1)
    return echoes, p, ant, dict(tx_time=t), true


def write(directory):
    """Write every file of FILES into directory (made if missing); -> {name: path}."""
    import fastsar
    os.makedirs(directory, exist_ok=True)
    p = {name: os.path.join(directory, name) for name in FILES}
    rng = np.random.default_rng(7)
    enu, amp = _targets(rng)
    _pass(p['scene_CPHD.cphd'], enu, amp, 30.0, 35.0, 1, rng)
    shutil.copy(p['scene_CPHD.cphd'], p['collect.cphd'])
    shutil.copy(p['scene_CPHD.cphd'], p['a_CPHD.cphd'])
    _pass(p['b_CPHD.cphd'], enu, amp, 30.0, 35.0, 10, rng)
    _pass(p['c_CPHD.cphd'], enu, amp, 42.0, 36.0, 19, rng)
    fastsar.process_cphd(p['scene_CPHD.cphd'], p['scene_SICD.nitf'], plane='slant', backend='cpu')
    _dem(p['dem.tif'])
    shutil.copy(p['dem.tif'], p['Copernicus_DSM_COG_10_N19_00_W156_00_DEM.tif'])
    tg = np.array([[0.0, 0.0, 0.0], [-300.0, 200.0, 0.0], [250.0, -150.0, 0.0]])
    sim.write_sentinel1_tops(p['s1z-iw-raw-s-vv-sim.dat'], tg, np.ones(len(tg), complex), LAT, LON, height=H0,
                             heading=193.0, bursts=((11, 400),), range_decimation=0)
    return p
