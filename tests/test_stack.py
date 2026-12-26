"""Several collections of one scene (fastsar.stack): passes of one simulated scene from different tracks, written as
CPHD with a known geolocation error each (the whole collection displaced by meters), formed on one Earth-fixed
grid, registered, averaged and compared: where the grid puts the targets, the translations recovered, the two
ways of applying them, the looks of the average, the coherence of a coherent and of an incoherent pair against
their true values, process_stack on each device, and the options' refusals. Coherent pairs: apertures that
overlap in part and grazing angles that differ, formed on their common support (the coherence of stable clutter
against its true value, beside the cut of the images), the interferometric phase of a height step against the
height of ambiguity, the gain of the coherent sum, and the registration refined on the complex images. Needs
finufft (sim.simulate)."""
import dataclasses
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import fastsar
from fastsar import io, products, quality, sim, stack

pytestmark = pytest.mark.needs('finufft')

LAT, LON, H0 = 40.79, -77.86, 351.0
SCENE, RES = 110.0, 0.5
# heading (degrees), grazing angle (degrees), the geolocation error written into the file (east, north; m)
PASSES = [(30.0, 35.0, (0.0, 0.0)), (30.0, 35.0, (3.1, -2.2)), (42.0, 36.0, (-4.4, 1.7)), (56.0, 34.0, (1.9, 5.3))]
SNR = 8.0                                  # of the clutter in the noisy pass of the coherent pair


def frame(heading):
    """East, north, up -> the simulator's frame of a track with this heading."""
    h = np.radians(heading)
    return np.array([[np.cos(h), np.sin(h), 0.0], [-np.sin(h), np.cos(h), 0.0], [0.0, 0.0, 1.0]])


def write(path, col, S, heading, err=(0.0, 0.0), day=1):
    """The collection as a CPHD, displaced as a whole by err (east, north; m): what an orbit known to meters does."""
    E, N, U = sim.enu_axes(LAT, LON)
    c = io.geodetic_to_ecf(LAT, LON, H0) + err[0] * E + err[1] * N
    lat, lon, h = (float(np.ravel(v)[0]) for v in io.ecf_to_geodetic(c))
    sim.write_cphd(str(path), col, S.astype(np.complex64), lat, lon, h, heading=heading, scene=90.0,
                   start=f'2026-01-{day:02d}T00:00:00.000000Z')
    return str(path)


@pytest.fixture(scope='module')
def scene(tmp_path_factory):
    """Four passes over forty points on the ground and fields of two brightnesses: the second on the first's track,
    the others from other directions, each file with its own geolocation error."""
    from scipy.ndimage import gaussian_filter
    d = tmp_path_factory.mktemp('stack')
    rng = np.random.default_rng(5)
    points = (rng.random((40, 2)) - 0.5) * 84
    n = int(2.0 * (SCENE / RES) ** 2)
    xy = (rng.random((n, 2)) - 0.5) * SCENE
    f = gaussian_filter(rng.standard_normal((128, 128)), 7.0)        # fields: the sign of smoothed noise, 1 m posts
    bright = f[np.clip((xy[:, 0] + 64).astype(int), 0, 127), np.clip((xy[:, 1] + 64).astype(int), 0, 127)] > 0
    amp = np.where(bright, 1.5, 0.5) * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    en = np.concatenate([np.concatenate([points, xy]), np.zeros((len(points) + n, 1))], 1)
    amp = np.concatenate([np.full(len(points), 150.0 + 0j), amp])
    paths = []
    for k, (heading, graze, err) in enumerate(PASSES):
        col = sim.make_collect(res=RES, scene=SCENE, r0=10e3, graze_deg=graze)
        paths.append(write(d / f'pass{k}.cphd', col, sim.simulate(col, en @ frame(heading), amp), heading, err, 1 + 3 * k))
    grid = stack.ground_grid((LAT, LON, H0), 96.0, 0.4, azimuth=120.0)
    E, N, U = sim.enu_axes(LAT, LON)
    # east, north (m from the center) -> pixel offsets along e1, e2
    A = np.linalg.inv(np.array([[grid['e1'] @ E, grid['e2'] @ E], [grid['e1'] @ N, grid['e2'] @ N]])) / grid['spx']
    nx, ny = grid['shape']
    inside = [p for p in points if np.all(np.abs(p @ A.T) < nx / 2 - 30)
              and np.sort(np.linalg.norm(points - p, axis=1))[1] > 8.0]                 # isolated, away from the edge
    return SimpleNamespace(dir=d, paths=paths, grid=grid, A=A, points=np.array(inside),
                           errs=np.array([p[2] for p in PASSES]))


@pytest.fixture(scope='module')
def clutter(tmp_path_factory):
    """Uniform clutter, formed on one grid: a pass, the same track again with noise (a coherent pair), and three
    passes from other directions over clutter drawn anew (speckle independent of the first's)."""
    d = tmp_path_factory.mktemp('clutter')
    rng = np.random.default_rng(11)
    grid = stack.ground_grid((LAT, LON, H0), 96.0, 0.4, azimuth=120.0)
    outs, density = [], 3.0
    for k, (heading, graze) in enumerate(((30.0, 35.0), (30.0, 35.0), (42.0, 36.0), (56.0, 34.0), (70.0, 35.5))):
        col = sim.make_collect(res=RES, scene=SCENE, r0=10e3, graze_deg=graze)
        if k != 1:
            pos, a1, _ = sim.clutter_pair(SCENE, RES, rng, per_cell=density, n_bright=0)
        S = sim.simulate(col, pos @ frame(heading), a1)
        if k == 1:
            # noise per sample against the clutter of the unambiguous area: its density times that area
            area = (sim.C / (2 * col.df)) ** 2 / np.cos(np.radians(graze))
            S = sim.add_noise(S, np.sqrt(density / RES ** 2 * area / SNR), rng)
        outs.append(fastsar.form_cphd(write(d / f'clutter{k}.cphd', col, S, heading), grid=grid, backend='cpu'))
    return outs


STEP, GRAZE = 0.3, (35.0, 35.6)             # of the pair with different grazing angles: m of height, degrees


@pytest.fixture(scope='module')
def pairs(tmp_path_factory):
    """Three coherent pairs of one track heading over clutter that does not change, as files: 'az', the second
    aperture displaced along the track by 30% of its length, with noise; 'gr', the second at a grazing angle 0.6
    degrees steeper, with noise, over ground whose east half stands STEP higher; 'sum', the same track twice over
    a band of clutter between bare ground, each with its own noise 15 dB under the clutter."""
    d = tmp_path_factory.mktemp('pairs')
    rng = np.random.default_rng(3)
    density, heading = 3.0, 30.0

    def sigma(col, graze, snr):                                        # as the clutter fixture's
        return np.sqrt(density / RES ** 2 * (sim.C / (2 * col.df)) ** 2 / np.cos(np.radians(graze)) / snr)
    col = sim.make_collect(res=RES, scene=SCENE, r0=10e3, graze_deg=35.0)
    out = SimpleNamespace(grid=stack.ground_grid((LAT, LON, H0), 96.0, 0.4, azimuth=120.0), dir=d)
    pos, a1, _ = sim.clutter_pair(SCENE, RES, rng, per_cell=density, n_bright=0)
    S = sim.simulate(col, pos @ frame(heading), a1)
    colb = dataclasses.replace(col, ant=col.ant + np.array([0.0, 0.3 * np.ptp(col.ant[:, 1]), 0.0]))
    Sb = sim.add_noise(sim.simulate(colb, pos @ frame(heading), a1), sigma(col, 35.0, SNR), rng)
    out.az = [write(d / 'az_a.cphd', col, S, heading), write(d / 'az_b.cphd', colb, Sb, heading, day=4)]
    cols = [sim.make_collect(res=RES, scene=SCENE, r0=10e3, graze_deg=g) for g in GRAZE]
    pos, a1, _ = sim.clutter_pair(SCENE, RES, rng, per_cell=density, n_bright=0)
    pos[:, 2] = np.where(pos[:, 0] > 0, STEP, 0.0)
    Sb = sim.add_noise(sim.simulate(cols[1], pos @ frame(heading), a1), sigma(cols[1], GRAZE[1], SNR), rng)
    out.gr = [write(d / 'gr_a.cphd', cols[0], sim.simulate(cols[0], pos @ frame(heading), a1), heading),
              write(d / 'gr_b.cphd', cols[1], Sb, heading, day=4)]
    pos, a1, _ = sim.clutter_pair(SCENE, RES, rng, per_cell=density, n_bright=0)
    keep = np.abs(pos[:, 0]) < 22
    S = sim.simulate(col, pos[keep] @ frame(heading), a1[keep])
    out.sum = [write(d / f'sum_{k}.cphd', col, sim.add_noise(S, sigma(col, 35.0, 30.0), rng), heading, day=1 + 3 * k)
               for k in range(2)]
    E, N, U = sim.enu_axes(LAT, LON)
    g = out.grid
    nx, ny = g['shape']
    ij = np.stack(np.meshgrid(np.arange(nx) - nx / 2, np.arange(ny) - ny / 2, indexing='ij'), -1) * g['spx']
    out.east = ij[..., 0] * (g['e1'] @ E) + ij[..., 1] * (g['e2'] @ E)   # of every pixel, m from the center
    out.true = 1 / np.sqrt(1 + 1 / SNR)
    return out


def on_support(pair, grid, **kw):
    cs = stack.common_support(pair[0], pair[1], grid['center'])
    return [fastsar.form_cphd(p, grid=grid, backend='cpu', aperture=cs['pulses'][k], band=cs['bands'][k], **kw)
            for k, p in enumerate(pair)], cs


@pytest.fixture(scope='module')
def formed(scene):
    return [fastsar.form_cphd(p, grid=scene.grid, backend='cpu') for p in scene.paths]


@pytest.fixture(scope='module')
def registered(scene, formed):
    return stack.register(formed)


def pixels(scene, en):
    nx, ny = scene.grid['shape']
    return np.atleast_2d(en) @ scene.A.T + np.array([nx / 2, ny / 2])


def test_grid_forms():
    g = stack.ground_grid((LAT, LON, H0), (96.0, 60.0), (0.4, 0.3), azimuth=120.0)
    E, N, U = sim.enu_axes(LAT, LON)
    assert g['shape'] == (241, 201) and abs(g['e1'] @ g['e2']) < 1e-12 and np.cross(g['e1'], g['e2']) @ U > 1 - 1e-12
    assert abs(np.degrees(np.arctan2(g['e2'] @ E, g['e2'] @ N)) - 120.0) < 1e-9
    assert np.allclose(g['center'], io.geodetic_to_ecf(LAT, LON, H0))
    with pytest.warns(fastsar.FastSARWarning, match=r'no height given.*\(0 m\).*center=\(latitude, longitude, height\)'):
        assert stack.ground_grid((LAT, LON), 10, 1)['height'] == 0
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert stack.ground_grid((LAT, LON, 0.0), 10, 1)['height'] == 0               # a height of 0 m given is no mistake
    with pytest.warns(fastsar.FastSARWarning, match='no height given.*Give height, in meters'):
        stack.as_grid(dict(lat=LAT, lon=LON, azimuth=0.0, extent=10, spacing=1))
    same = [dict(lat=LAT, lon=LON, height=H0, azimuth=120.0, spx=0.4, spy=0.3, extent=(96.0, 60.0)),
            dict(center=g['center'], e1=g['e1'], e2=g['e2'], spacing=(0.4, 0.3), shape=(241, 201)),
            dict(origin=g['origin'], e1=g['e1'], e2=g['e2'], spx=0.4, spy=0.3, shape=(241, 201)), g]
    for q in same:
        h = stack.as_grid(q)
        assert stack._same_grid(g, h) and abs(h['azimuth'] - 120.0) < 1e-6 and abs(h['height'] - H0) < 1e-6
    for bad, msg in ((dict(g, e2=g['e1']), 'orthonormal'), (dict(g, e1=g['e2'], e2=g['e1']), 'upward'),
                     (dict(origin=g['origin'], e1=g['e1'], e2=g['e2'], shape=(4, 4)), 'spacing'),
                     (dict(lat=LAT, lon=LON, spacing=1.0, shape=(4, 4)), 'azimuth'),
                     (dict(azimuth=0.0, spacing=1.0, shape=(4, 4)), 'origin'),
                     (dict(lat=LAT, lon=LON, azimuth=0.0, spacing=1.0), 'shape'), (dict(g, shape=(1, 5)), 'shape')):
        with pytest.raises(ValueError, match=msg):
            stack.as_grid(bad)
    with pytest.raises(TypeError):
        stack.as_grid('grid.json')
    with pytest.raises(ValueError, match='center'):
        stack.ground_grid((LAT,), 10, 1)


def test_common_grid_formation(scene, formed):
    """Every collection lands on the grid's own pixels, each target where the grid says, displaced by the error
    written into its file."""
    E, N, U = sim.enu_axes(LAT, LON)
    for k, o in enumerate(formed):
        assert o['image'].shape == scene.grid['shape'] and o['axes'] == 'grid' and o['plane'] == 'ground'
        assert stack._same_grid(o['grid'], scene.grid) and stack._same_grid(stack.as_grid(o), scene.grid)
        assert o['shift'] == (0.0, 0.0) and o['source'] == scene.paths[k]
        want = pixels(scene, scene.points + scene.errs[k])
        off = []
        for i, j in want:
            m = quality.point_target(o['image'], (int(round(i)), int(round(j))), o['spx'], o['spy'], half=12)
            off.append((m['i'] - i, m['j'] - j))
        print(f'pass {k}: targets from the grid position plus the injected error, pixels: max {np.abs(off).max():.3f}')
        assert np.abs(off).max() < 0.05
        # the plane is the grid's: horizontal at its center, not at this collection's reference point
        assert abs(np.cross(o['e1'], o['e2']) @ o['meta']['R'] @ U - 1) < 1e-9
    again = fastsar.form_cphd(scene.paths[2], grid=formed[0], backend='cpu')      # a product as the grid: its pixels
    assert np.array_equal(again['image'], formed[2]['image'])
    assert all(np.array_equal(stack.as_grid(formed[0])[k], scene.grid[k]) for k in ('origin', 'e1', 'e2'))
    # a product that does not record a grid names its pixels through its own frame: the same grid to rounding of
    # the frame's rotation (which library does the product is the machine's), the same image to float32 rounding
    bare = {k: v for k, v in formed[0].items() if k != 'grid'}
    assert stack._same_grid(stack.as_grid(bare), scene.grid, tol=1e-6)
    again = fastsar.form_cphd(scene.paths[2], grid=bare, backend='cpu')
    assert np.abs(again['image'] - formed[2]['image']).max() < 1e-4 * np.abs(formed[2]['image']).max()


def test_moving_beam_on_a_grid(tmp_path):
    """A moving-beam collection (stripmap: the scene reference point follows the antenna), formed as a mosaic on an
    Earth-fixed grid turned 45 degrees from its track: the targets where the grid says."""
    col = sim.make_collect(res=0.5, scene=60.0, r0=6e3, graze_deg=35.0)
    srp = np.zeros_like(col.ant)
    srp[:, 1] = col.ant[:, 1]
    tg = np.array([[0.0, 0.0, 0.0], [12.0, -15.0, 0.0], [-15.0, 18.0, 0.0], [10.0, 10.0, 0.0]])
    dr = np.linalg.norm(tg[None] - col.ant[:, None], axis=-1) - np.linalg.norm(srp - col.ant, axis=1)[:, None]
    S = np.exp(-4j * np.pi / sim.C * col.freqs[None, :, None] * dr[:, None, :]).sum(-1).astype(np.complex64)
    sim.write_cphd(str(tmp_path / 'strip.cphd'), col, S, LAT, LON, H0, heading=30.0, srp=srp)
    grid = stack.ground_grid((LAT, LON, H0), 70.0, 0.4, azimuth=75.0)
    o = fastsar.form_cphd(str(tmp_path / 'strip.cphd'), grid=grid, backend='cpu')
    assert o['mode'] == 'moving' and o['axes'] == 'grid' and o['image'].shape == grid['shape']
    assert stack._same_grid(stack.as_grid(o), grid)
    E, N, U = sim.enu_axes(LAT, LON)
    A = np.linalg.inv(np.array([[grid['e1'] @ E, grid['e2'] @ E], [grid['e1'] @ N, grid['e2'] @ N]])) / grid['spx']
    want = (tg @ frame(30.0).T)[:, :2] @ A.T + np.array(grid['shape']) / 2
    for i, j in want:
        m = quality.point_target(o['image'], (int(round(i)), int(round(j))), 0.4, 0.4, half=10)
        assert abs(m['i'] - i) < 0.1 and abs(m['j'] - j) < 0.1, (i, j, m['i'], m['j'])
    # process_cphd on that grid, whose first axis is 45 degrees off the track: the image as formed there with the
    # product's weighting (the default SICD unweighted; the default SIDD Taylor weighted, with a note, since its
    # apodization cannot be applied on a grid), not at baseband; the default autofocus is left out with a note,
    # and one asked for by name is refused
    path = str(tmp_path / 'strip.cphd')
    with pytest.raises(ValueError, match='first axis'):
        fastsar.process_cphd(path, grid=grid, autofocus='quadratic', backend='cpu')
    p = fastsar.process_cphd(path, grid=grid, backend='cpu')
    u = fastsar.form_cphd(path, grid=grid, backend='cpu', window=False, azimuth_window='uniform')
    assert (p['plane'], p['weighting'], p['autofocus']) == ('ground', 'uniform', None) and not p.get('baseband')
    assert np.array_equal(p['image'], u['image']) and p['window'] == ('uniform', 'uniform') and p['radiometric'] is None
    assert sum('degrees from the track' in n for n in p['notes']) == 1
    t = fastsar.process_cphd(path, grid=grid, weighting='taylor', autofocus=False, backend='cpu')
    assert np.array_equal(t['image'], fastsar.form_cphd(path, grid=grid, backend='cpu', azimuth_window='taylor')['image'])
    d = fastsar.process_cphd(path, grid=grid, product='sidd', backend='cpu')
    assert d['weighting'] == 'taylor' and sum(n.startswith('weighting:') and "'sva'" in n for n in d['notes']) == 1
    assert np.array_equal(d['image'], t['image'])
    with pytest.raises(ValueError, match='slant plane'):
        fastsar.process_cphd(path, grid=grid, product='sidd', weighting='sva', backend='cpu')
    # a grid along the track: the moving beam's own stages, at baseband, on the grid's pixels
    along = stack.ground_grid((LAT, LON, H0), 70.0, 0.4, azimuth=120.0)
    a = fastsar.process_cphd(path, grid=along, backend='cpu')
    assert a['mode'] == 'moving' and a['baseband'] and a['weighting'] == 'uniform' and a['image'].shape == along['shape']
    assert stack._same_grid(stack.as_grid(a), along) and not any('degrees from the track' in n for n in a['notes'])
    assert a['autofocus_info'] is not None or any('autofocus skipped' in n for n in a['notes'])
    A2 = np.linalg.inv(np.array([[along['e1'] @ E, along['e2'] @ E], [along['e1'] @ N, along['e2'] @ N]])) / along['spx']
    for i, j in (tg @ frame(30.0).T)[:, :2] @ A2.T + np.array(along['shape']) / 2:
        m = quality.point_target(a['image'], (int(round(i)), int(round(j))), 0.4, 0.4, half=10)
        assert abs(m['i'] - i) < 0.15 and abs(m['j'] - j) < 0.15, (i, j, m['i'], m['j'])


def test_grid_refusals(scene, formed):
    p = scene.paths[0]
    for kw, msg in ((dict(spacing=0.5), 'spacing'), (dict(extent=(50, 50)), 'extent'), (dict(height=0.0), 'height')):
        with pytest.raises(ValueError, match='grid= gives'):
            fastsar.form_cphd(p, grid=scene.grid, backend='cpu', **kw)
    with pytest.raises(ValueError, match='give grid='):
        fastsar.form_cphd(p, shift=(1.0, 0.0), backend='cpu')
    with pytest.raises(ValueError, match='shift must be'):
        fastsar.form_cphd(p, grid=scene.grid, shift=(1.0, np.nan), backend='cpu')
    with pytest.raises(ValueError, match='line of sight'):             # the phase history's autofocus, likewise
        fastsar.form_cphd(scene.paths[2], grid=scene.grid, autofocus=True, backend='cpu')
    with pytest.raises(ValueError, match='aperture'):
        fastsar.form_cphd(p, grid=scene.grid, aperture=(10, 5), backend='cpu')
    part = fastsar.form_cphd(p, grid=scene.grid, aperture=(40, 350), backend='cpu')
    assert part['pulses'] == (40, 350) and any('pulses 40 to 349' in n for n in part['notes'])
    for kw, msg in ((dict(plane='slant'), 'ground plane'), (dict(area='black'), 'processed area'),
                    (dict(area=4.0), 'processed area'), (dict(weighting='sva'), 'slant plane'),
                    (dict(dem=H0 + 20.0), 'line of sight'),
                    (dict(spacing=0.5), 'grid gives'), (dict(extent=(40, 40)), 'grid gives'), (dict(height=1.0), 'plane')):
        with pytest.raises(ValueError, match=msg):
            fastsar.process_cphd(p, grid=scene.grid, backend='cpu', **kw)
    with pytest.raises(ValueError, match='first axis'):                # the autofocus needs azimuth along e1
        fastsar.process_cphd(scene.paths[2], grid=scene.grid, autofocus='quadratic', backend='cpu')
    slant = fastsar.process_cphd(p, backend='cpu', plane='slant', autofocus=False)
    with pytest.raises(ValueError, match='slant-plane'):
        stack.as_grid(slant)


def test_process_cphd_on_a_grid(scene, formed, tmp_path):
    """process_cphd(grid=): the image on the grid as the product, weighted, at baseband, written as a SICD whose
    own projection puts the targets where they are; autofocus where the grid follows the line of sight."""
    sarpy = pytest.importorskip('sarpy')
    from sarpy.io.complex.converter import open_complex
    from sarpy.geometry import point_projection
    # the default SICD on a grid is unweighted, as on the collection's own grid, and carries no Radiometric block
    d = fastsar.process_cphd(scene.paths[2], grid=scene.grid, backend='cpu')
    u = fastsar.form_cphd(scene.paths[2], grid=scene.grid, backend='cpu', window=False)
    assert (d['plane'], d['weighting'], d['autofocus']) == ('ground', 'uniform', None) and d['baseband']
    assert np.allclose(np.abs(d['image']), np.abs(u['image']), atol=2e-3 * np.abs(u['image']).max())
    assert d['radiometric'] is None and sum('No Radiometric block' in n and 'grid' in n for n in d['notes']) == 1
    o = fastsar.process_cphd(scene.paths[2], str(tmp_path / 'g.nitf'), grid=scene.grid, weighting='taylor', backend='cpu')
    assert o['plane'] == 'ground' and o['weighting'] == 'taylor' and o['baseband'] and o['autofocus'] is None
    assert any('no autofocus' in n for n in o['notes']) and o['image'].shape == scene.grid['shape']
    assert np.allclose(np.abs(o['image']), np.abs(formed[2]['image']), atol=2e-3 * np.abs(o['image']).max())
    assert o['metadata'].Radiometric is None and o['metadata'].Grid.Row.WgtType.WindowName == 'TAYLOR'
    E, N, U = sim.enu_axes(LAT, LON)
    en = scene.points + scene.errs[2]
    ecf = io.geodetic_to_ecf(LAT, LON, H0) + en[:, :1] * E + en[:, 1:] * N
    rd = open_complex(str(tmp_path / 'g.nitf'))
    rc, _, _ = point_projection.ground_to_image(ecf, rd.sicd_meta)
    pix = rd[:, :]
    for r, c in rc:
        m = quality.point_target(pix, (int(round(r)), int(round(c))), 0.4, 0.4, half=10)
        assert abs(m['i'] - r) < 0.1 and abs(m['j'] - c) < 0.1
    # a grid along this collection's own line of sight (an earlier product of it): the autofocus runs
    own = fastsar.process_cphd(scene.paths[2], plane='ground', autofocus=False, backend='cpu')
    af = fastsar.process_cphd(scene.paths[2], grid=own, autofocus='quadratic', backend='cpu')
    assert af['image'].shape == own['image'].shape and af['autofocus_info'] is not None
    sd = fastsar.process_cphd(scene.paths[2], grid=own, product='sidd', autofocus=False, backend='cpu')
    assert sd['image'].dtype == np.float32 and sd['image'].shape == own['image'].shape and sd['image'].min() >= 0
    # a SIDD's default weighting is apodization, which a grid rules out: Taylor, and a note that says so
    assert sd['weighting'] == 'taylor' and sum(n.startswith('weighting:') and "'sva'" in n for n in sd['notes']) == 1
    same = fastsar.process_cphd(scene.paths[2], grid=own, product='sidd', weighting='taylor', autofocus=False, backend='cpu')
    assert np.array_equal(same['image'], sd['image']) and not any(n.startswith('weighting:') for n in same['notes'])


def test_register_recovers_the_errors(scene, formed, registered):
    """One translation per image, to a few hundredths of a pixel; the phase ramp and the formation on the displaced
    grid give the same image and the same geolocation."""
    sp = scene.grid['spx']
    worst = 0.0
    for k, r in enumerate(registered):
        g = r['registration']
        if k == 0:
            assert g['reference'] and r['shift'] == (0.0, 0.0) and r['image'] is formed[0]['image']
            continue
        want = (scene.errs[k] - scene.errs[0]) @ scene.A.T * sp           # m along e1, e2
        err = (np.array(g['shift']) - want) / sp
        print(f"pass {k}: shift {np.round(g['shift'], 3)} m, error {np.round(err, 3)} pixels, significance "
              f"{g['significance']:.0f}, tiles {g['tiles_used']}/{g['tiles']}, residual rms {g['residual_rms'] / sp:.3f} pixels")
        worst = max(worst, np.abs(err).max())
        # the same track: the same speckle; another direction: other speckle on a 240 pixel image
        assert g['found'] and g['significance'] > 15 and np.abs(err).max() < (0.03 if k == 1 else 0.08)
        assert g['tiles'] == 16 and g['tiles_used'] >= 4 and g['residual_rms'] / sp < 0.6
        assert np.allclose(r['shift'], g['shift']) and stack._same_grid(stack.as_grid(r), scene.grid)
        # the target positions, now the reference's
        for i, j in pixels(scene, scene.points[:3] + scene.errs[0]):
            m = quality.point_target(r['image'], (int(round(i)), int(round(j))), sp, sp, half=12)
            assert abs(m['i'] - i) < 0.08 and abs(m['j'] - j) < 0.08
    print(f'largest error of a recovered shift: {worst:.3f} pixels')
    k = 2
    again = stack.register([formed[0], formed[k]], apply='reform')[1]
    a, b = registered[k]['image'], again['image']
    c = slice(24, -24)
    db = 20 * np.log10(np.linalg.norm(a[c, c] - b[c, c]) / np.linalg.norm(b[c, c]))
    print(f'phase ramp against formation on the displaced grid, away from the edges: {db:.1f} dB')
    assert db < -35 and np.allclose(again['shift'], registered[k]['shift'], atol=1e-9)
    assert np.allclose(io.local_to_ecf(again['origin'], again['meta']),
                       io.local_to_ecf(registered[k]['origin'], registered[k]['meta']), atol=1e-6)
    assert not again.get('baseband') and not registered[k].get('baseband')
    # a baseband product is translated as one, to the same pixels
    from fastsar import planes
    bb = planes.deramp(dict(formed[k], image=formed[k]['image'].copy()))
    sh = planes.deramp(stack.shift_image(bb, registered[k]['shift']), sign=+1)
    assert np.linalg.norm(sh['image'][c, c] - a[c, c]) < 1e-3 * np.linalg.norm(a[c, c])
    # estimate only; a product off the grid
    est = stack.register([formed[0], formed[k]], apply=None)[1]
    assert est['image'] is formed[k]['image'] and np.allclose(est['registration']['shift'], registered[k]['shift'])
    with pytest.raises(ValueError, match='not on the grid'):
        stack.register([formed[0], dict(formed[1], spx=0.41)])


def test_mean_looks(clutter):
    """Four images with independent speckle: the average's looks are four times one image's."""
    ind = [clutter[k] for k in (0, 2, 3, 4)]
    avg = stack.mean(ind)
    assert avg['product'] == 'mean' and avg['count'] == 4 and avg['image'].dtype == np.float32
    one = np.mean(avg['looks_single'])
    print(f"looks: one image {np.round(avg['looks_single'], 2)}, the average of the first n {np.round(avg['looks_by_n'], 2)}, "
          f"on {avg['tiles_selected']} of {avg['tiles']} tiles; independent speckle would give {avg['looks_independent']:.2f}")
    assert avg['tiles_selected'] >= 5 and 0.75 < one < 1.2
    for n in (2, 3, 4):
        assert abs(avg['looks_by_n'][n - 1] / (n * one) - 1) < 0.15
    assert abs(avg['looks'] / avg['looks_ideal'] - 1) < 0.15 and abs(avg['looks'] / avg['looks_independent'] - 1) < 0.1
    fine = stack.mean(ind, tile=16)                                    # more, smaller tiles: the same within their scatter
    assert fine['tiles_selected'] > 3 * avg['tiles_selected'] and abs(fine['looks'] / avg['looks'] - 1) < 0.15
    p = np.mean([np.abs(o['image']) ** 2 for o in ind], axis=0)
    assert avg['gains'] == [1.0] * 4 and np.allclose(avg['image'] ** 2, p, rtol=2e-4, atol=1e-6 * p.max())
    w = stack.mean(iter(ind[:2]), weights=[3.0, 1.0])                  # any iterable
    p = 0.75 * np.abs(ind[0]['image']) ** 2 + 0.25 * np.abs(ind[1]['image']) ** 2
    assert np.allclose(w['image'] ** 2, p, rtol=2e-4, atol=1e-6 * p.max())
    # an image 3 dB brighter: scaled back by equalize (the average is then in the first image's units), kept without
    twice = dict(ind[1], image=ind[1]['image'] * np.float32(np.sqrt(2.0)))
    for how in ('mean', 'median'):
        g0 = stack.mean([ind[0], ind[1]], equalize=how)['gains'][1]
        eq = stack.mean([ind[0], twice], equalize=how)
        assert abs(g0 - 1) < 0.1 and abs(eq['gains'][1] * 2 / g0 - 1) < 1e-3 and eq['gains'][0] == 1.0
    two = stack.mean([ind[0], ind[1]])['looks']
    assert abs(stack.mean([ind[0], twice])['looks'] / two - 0.9) < 0.05      # (1 + 2)^2 / (1 + 4) of two looks
    assert np.array_equal(avg['origin'], ind[0]['origin']) and avg['meta'] is ind[0]['meta']
    with pytest.raises(ValueError, match='equalize'):
        stack.mean(ind, equalize='max')
    with pytest.raises(ValueError, match='not on the grid'):
        stack.mean([ind[0], dict(ind[1], spy=0.5)])
    # a pixel that is 0 in one image is averaged over the others
    holed = ind[1]['image'].copy()
    holed[100:110, 50:60] = 0
    h = stack.mean([ind[0], dict(ind[1], image=holed)])
    assert np.allclose(h['image'][100:110, 50:60], np.abs(ind[0]['image'][100:110, 50:60]), rtol=1e-5)


def test_mean_without_looks_has_its_keys(clutter, scene):
    """A mean whose looks cannot be measured (a grid under two tiles, an image almost empty) has the documented keys of one that has
    them, None, and a note that says why. (The keys were missing.)"""
    keys = ('looks', 'looks_single', 'looks_by_n', 'looks_ideal', 'looks_independent', 'brightness_spread_db')
    full = stack.mean([clutter[k] for k in (0, 2, 3, 4)])
    small = stack.ground_grid((LAT, LON, H0), 20.0, 0.5, azimuth=120.0)
    empty = [dict(p, image=np.where(np.arange(p['image'].shape[0])[:, None] < 40, p['image'], 0)) for p in clutter[:2]]
    for avg, why in ((stack.mean([fastsar.form_cphd(p, grid=small, backend='cpu') for p in scene.paths[:2]]), 'under 64 pixels'),
                     (stack.mean(empty), 'tiles of 32 x 32 pixels'),
                     (fastsar.process_stack(scene.paths[:2], grid=small, backend='cpu', register=False), 'under 64 pixels')):
        assert {k: avg[k] for k in keys} == dict.fromkeys(keys) and avg['tiles_selected'] == 0
        assert sum('looks is not measured' in n and why in n for n in avg['notes']) == 1, avg['notes']
        assert avg['count'] == 2 and 'why' not in avg
    assert all(full[k] is not None for k in keys) and not any('looks is not' in n for n in full['notes'])


def test_coherence(clutter):
    """The same track with noise: the coherence its signal-to-noise ratio gives. Another direction over other
    clutter: the floor of the estimator, which is above that of independent pixels."""
    a, b, other = clutter[0], clutter[1], clutter[2]
    nx, ny = a['image'].shape
    core = (slice(24, -24),) * 2
    coh = stack.coherence(a, b, window=7)
    true = 1 / np.sqrt(1 + 1 / SNR)
    got = float(np.median(coh['image'][core]))
    print(f"coherent pair: median {got:.3f} (true {true:.3f}); floor {coh['floor']['median']:.3f} "
          f"({coh['samples']:.1f} independent samples in 49 pixels); overlap {np.round(coh['overlap'], 2)}")
    assert coh['product'] == 'coherence' and coh['image'].shape == (nx, ny) and coh['image'].max() <= 1 + 1e-5
    assert abs(got - true) < 0.015 and abs(coh['median'] - true) < 0.02 and min(coh['overlap']) > 0.99
    assert coh['baseline']['inside'] and abs(coh['baseline']['d_azimuth']) < 0.01 and coh['window'] == 7
    # the floor: above the 0.13 of 49 independent pixels, since the image is sampled finer than its resolution
    assert 0.17 < coh['floor']['median'] < 0.35 and 6 < coh['samples'] < 30
    inc = stack.coherence(a, other, window=7)
    print(f"incoherent pair: median {inc['median']:.3f}, its floor {inc['floor']['median']:.3f}; "
          f"{inc['baseline']['d_azimuth']:.1f} degrees apart in azimuth against a critical {inc['baseline']['critical_azimuth']:.2f}")
    assert abs(inc['median'] - inc['floor']['median']) < 0.02 and not inc['baseline']['inside']
    assert any('critical baseline' in n for n in inc['notes']) and inc['above_0p7'] < 0.01
    for kw in (dict(common_band=False), dict(fringe=None), dict(fringe='global'), dict(window=11)):
        c = stack.coherence(a, b, **kw)
        assert abs(float(np.median(c['image'][core])) - true) < 0.015, kw
    wide, narrow = stack.coherence(a, other, window=11), stack.coherence(a, other, window=5, floor=False)
    assert wide['floor']['median'] < inc['floor']['median'] < narrow['median'] and narrow['floor'] is None
    # a fringe across the image: removed in tiles and globally, and lost on the window without
    i = np.arange(nx)[:, None].astype(np.float32)
    tilted = dict(b, image=(b['image'] * np.exp(2j * np.pi * 0.11 * i)).astype(np.complex64))
    assert abs(stack.coherence(a, tilted)['median'] - coh['median']) < 0.02
    assert abs(stack.coherence(a, tilted, fringe='global')['median'] - coh['median']) < 0.02
    assert stack.coherence(a, tilted, fringe=None, common_band=False)['median'] < 0.6
    ch = stack.change(a, b, window=7)
    assert ch['product'] == 'change' and np.array_equal(ch['coherence'], coh['image']) and ch['image'].dtype == np.float32
    assert abs(float(np.median(ch['image'][core]))) < 0.2 and 1.0 < ch['ratio_sigma'] < 3.0
    half = dict(b, image=b['image'].copy())
    half['image'][:, :ny // 2] *= np.float32(2.0)                      # 6 dB brighter over half of the image
    r = stack.change(a, half)['image']
    assert abs(np.median(r[core][:, :60]) - np.median(r[core][:, -60:]) - 6.02) < 0.3
    with pytest.raises(ValueError, match='complex'):
        stack.coherence(a, dict(b, image=np.abs(b['image'])))
    with pytest.raises(ValueError, match='fringe'):
        stack.coherence(a, b, fringe='every')


def band_fraction(out):
    """The part of the sampled band along e2 (range, on these grids) that an image's spectrum fills."""
    p = (np.abs(np.fft.fft(out['image'][24:-24, 24:-24], axis=1)) ** 2).mean(0)
    return float((p > 0.25 * np.percentile(p, 90)).mean())


def test_common_support(pairs, scene, formed):
    """What two collections share, from their geometry, and the selection of a phase history that form_cphd takes."""
    b = stack.baseline(*pairs.az)
    cs = stack.common_support(*pairs.az, pairs.grid['center'])
    print(f"displaced apertures: {cs['azimuth_deg']:.2f} of {cs['azimuth_needed_deg']:.2f} degrees common, the "
          f"apertures of each alone share {b['overlap_azimuth']:.2f}; pulses {cs['pulses']}")
    # 30% of the aperture's length apart: 70% in common, less than a square cell takes (the whole is 1.22 of that)
    assert b['inside'] and abs(b['overlap_range'] - 1) < 1e-3 and abs(b['azimuth_available'] - 0.7 * 1.22) < 0.02
    assert 0.55 < b['overlap_azimuth'] < 0.7 and abs(cs['azimuth_available_deg'] - cs['azimuth_deg']) < 1e-9
    na, nb = (hi - lo for lo, hi in cs['pulses'])
    assert na == nb and cs['pulses'][0][0] > 0 and cs['pulses'][1][0] == 0 and cs['bands'][0].shape == (na, 2)
    g = stack.geometry(pairs.az[0])
    assert np.allclose(cs['bands'][0], g['band'], rtol=1e-9) and abs(b['d_graze']) < 1e-3
    assert b['height_of_ambiguity'] is None or abs(b['height_of_ambiguity']) > 1e4
    b = stack.baseline(*pairs.gr)
    cs = stack.common_support(*pairs.gr, pairs.grid['center'])
    ga, gb = np.radians(GRAZE)
    fc = 0.5 * sum(stack.geometry(pairs.gr[0])['band'])
    hamb = 1 / (2 * fc * np.cos(0.5 * (ga + gb)) / sim.C * (np.tan(ga) - np.tan(gb)))
    crit = np.degrees(np.diff(stack.geometry(pairs.gr[0])['band'])[0] / fc / np.tan(0.5 * (ga + gb)))
    print(f"grazing angles {GRAZE}: {b['overlap_range']:.3f} of the band common (critical {b['critical_graze']:.2f} "
          f"degrees), height of ambiguity {b['height_of_ambiguity']:.3f} m (analytic {hamb:.3f})")
    assert abs(b['d_graze'] - 0.6) < 0.01 and abs(b['critical_graze'] - crit) < 0.02 and b['overlap_azimuth'] > 0.99
    assert abs(b['overlap_range'] - (1 - 0.6 / crit)) < 0.01 and abs(b['height_of_ambiguity'] / hamb - 1) < 0.01
    assert b['azimuth_available'] > 1.5 and abs(cs['azimuth_deg'] - cs['azimuth_needed_deg']) < 1e-6
    # the steeper look holds the lower ground wavenumbers: its upper frequencies meet the other's lower ones
    fa, fb = cs['bands']
    f0, f1 = stack.geometry(pairs.gr[0])['band']
    assert np.allclose(fa[:, 0], f0) and np.all(fa[:, 1] < f1 - 0.2 * (f1 - f0))
    assert np.allclose(fb[:, 1], f1) and np.all(fb[:, 0] > f0 + 0.2 * (f1 - f0))
    assert abs(cs['resolution'][0] / cs['resolution'][1] - 1) < 0.01 and cs['resolution'][0] > RES / np.cos(ga)
    apart = stack.common_support(scene.paths[0], scene.paths[2])                    # 12 degrees apart
    assert not apart['inside'] and set(apart) == set(cs) and apart['resolution'] is None is apart['azimuth_needed_deg']
    # form_cphd(band=): the frequencies used, under a window of their own
    p, grid = scene.paths[0], scene.grid
    whole = fastsar.form_cphd(p, grid=grid, backend='cpu', band=(f0, f1))
    half = fastsar.form_cphd(p, grid=grid, backend='cpu', band=(f0, 0.5 * (f0 + f1)))
    c = (slice(24, -24),) * 2
    d = np.linalg.norm(whole['image'][c] - formed[0]['image'][c]) / np.linalg.norm(formed[0]['image'][c])
    print(f"the whole band given as a selection against none: {20 * np.log10(d):.1f} dB; a half fills "
          f"{band_fraction(half) / band_fraction(whole):.2f} of the spectrum")
    assert d < 0.02 and abs(band_fraction(half) / band_fraction(whole) - 0.5) < 0.06
    assert np.allclose(half['band'], (f0, 0.5 * (f0 + f1)), rtol=1e-6) and any('band:' in n for n in half['notes'])
    assert abs(half['bandwidth'][1] / whole['bandwidth'][1] - 0.5) < 0.01 and whole['pulses'] == formed[0]['pulses']
    for bad in ((f1, f0), (f0, f1, f1), np.tile([f0, f1], (7, 1)), (2 * f1, 3 * f1)):
        with pytest.raises(ValueError, match='band'):
            fastsar.form_cphd(p, grid=grid, backend='cpu', band=bad)


@pytest.mark.parametrize('which', ['az', 'gr'])
def test_trimming_restores_coherence(pairs, which):
    """Apertures that overlap in part, and grazing angles that differ: formed on the common support, stable
    clutter has the coherence its noise allows; formed each alone it has not, and cutting the images to their
    common band afterwards restores it only without a weighting."""
    pair, core = getattr(pairs, which), (slice(24, -24),) * 2
    med = lambda r: float(np.median(r['image'][core]))
    got = {}
    for w in (True, False):
        own = [fastsar.form_cphd(p, grid=pairs.grid, backend='cpu', window=w) for p in pair]
        trim, cs = on_support(pair, pairs.grid, window=w)
        t = stack.coherence(trim[0], trim[1])
        got[w] = (med(stack.coherence(own[0], own[1], common_band=False)), med(stack.coherence(own[0], own[1])), med(t))
        assert any('coincide' in n for n in t['notes']) and min(t['overlap']) > 0.98
    print(f"{which}: alone {got[True][0]:.3f}, images cut {got[True][1]:.3f}, common support {got[True][2]:.3f} (true "
          f"{pairs.true:.3f}); unweighted {got[False][0]:.3f}, {got[False][1]:.3f}, {got[False][2]:.3f}")
    for w in (True, False):
        assert abs(got[w][2] - pairs.true) < 0.02 and got[w][0] < pairs.true - 0.15
    assert got[True][0] < got[True][1] < pairs.true - 0.1                # the cut, under Taylor weighting, falls short
    assert abs(got[False][1] - pairs.true) < 0.03                       # and without a weighting it does not
    # process_stack forms the pair that way by default
    r = fastsar.process_stack(pair, product='coherence', grid=pairs.grid, backend='cpu')
    own = fastsar.process_stack(pair, product='coherence', grid=pairs.grid, backend='cpu', aperture='square')
    assert abs(med(r) - pairs.true) < 0.02 and med(own) < pairs.true - 0.1 and r['support']['trimmed']
    assert tuple(r['inputs'][1]['pulses']) == tuple(r['support']['pulses'][1]) and not own['support']['trimmed']
    width = lambda q: q['inputs'][0]['band'][1] - q['inputs'][0]['band'][0]
    assert width(r) <= width(own)


def rewritten(path, out, drop=(), zero=()):
    """The CPHD of a single channel without the vectors `drop`, the samples of the vectors `zero` 0."""
    from fastsar import _cphdxml
    r = io._open_cphd(path)
    v, S = np.array(r.read_pvp_array(0)), r.read_chip()
    S[np.asarray(zero, int)] = 0
    keep, b = np.setdiff1d(np.arange(len(v)), drop), open(path, 'rb').read()
    x = b[b.index(b'<CPHD'):b.index(b'</CPHD>') + 7].decode()
    for tag in ('NumVectors', 'RefVectorIndex'):
        x = x.replace(f'<{tag}>{len(v) // (1 if tag == "NumVectors" else 2)}</{tag}>', f'<{tag}>{len(keep) // (1 if tag == "NumVectors" else 2)}</{tag}>')
    _cphdxml.write_cphd(str(out), x, [v[keep]], [S[keep]])
    return str(out)


def test_common_support_counts_the_pulses_read(pairs, tmp_path):
    """common_support's pulses are those form_cphd(aperture=) counts, where a file leaves vectors out of its pulse train (the
    reader fills the slots) and where its first vectors hold no samples (the reader trims them): the two apertures cover one
    interval of look directions, and the pair has the coherence of files that hold every vector, those with samples of 0."""
    P = len(stack.geometry(pairs.az[0])['ant'])
    early = np.arange(P // 4, 3 * P // 4, 4)                          # an eighth of the train, in the part that is common
    a = rewritten(pairs.az[0], tmp_path / 'a.cphd', drop=early, zero=np.arange(17))
    b = rewritten(pairs.az[1], tmp_path / 'b.cphd', zero=np.arange(9))
    whole = rewritten(pairs.az[0], tmp_path / 'whole.cphd', zero=early)
    for f, n, k in ((a, P - 17, 17), (b, P - 9, 9)):
        g, m = stack.geometry(f), io.read_cphd(f, meta=True)[1]
        assert len(g['ant']) == n and np.allclose(io.ecf_to_local(g['ant'], m), m['tx'], atol=1e-6)
        assert np.allclose(g['times'], m['tx_time'], atol=1e-9) and np.allclose(g['srp'], m['srp'], atol=1e-6)
        assert np.allclose(g['ant'], stack.geometry(pairs.az[0 if f == a else 1])['ant'][k:], atol=1e-6)
        part, mp = stack.geometry(f, pulses=(5, 200)), io.read_cphd(f, meta=True, pulses=(5, 200))[1]
        assert len(part['ant']) == len(mp['tx']) and np.allclose(io.ecf_to_local(part['ant'], mp), mp['tx'], atol=1e-6)
    (oa, ob), cs = on_support((a, b), pairs.grid)
    look = []
    for o in (oa, ob):
        u = pairs.grid['center'] - io.local_to_ecf(o['meta']['tx'], o['meta'])[list(np.subtract(o['pulses'], (0, 1)))]
        look.append(np.degrees(np.arctan2(u @ pairs.grid['e1'], u @ pairs.grid['e2'])))
    step = abs(look[0][1] - look[0][0]) / (cs['pulses'][0][1] - cs['pulses'][0][0])
    med = [np.median(fastsar.process_stack(p, product='coherence', grid=pairs.grid, backend='cpu')['image'][24:-24, 24:-24])
           for p in ((whole, pairs.az[1]), (a, b))]
    print(f'{len(early)} of {P} vectors left out: apertures {np.round(look, 3).tolist()} degrees (a pulse is {step:.4f}), coherence '
          f'{med[1]:.4f} against {med[0]:.4f} with every vector in the files')
    assert np.abs(np.sort(look[0]) - np.sort(look[1])).max() < 1.5 * step
    assert abs(med[1] - med[0]) < 0.004


def test_common_support_of_the_samples_read(pairs):
    """reader_options=dict(samples=) reads a part of the band: the support of a pair is that part's, on the ground. It was planned on
    the whole band, and the two images then held one interval of frequencies, not of ground wavenumbers: at grazing angles 0.6
    degrees apart the coherence of the middle half of the band fell from 0.94 to 0.6."""
    K = io.read_cphd(pairs.gr[0])['S'].shape[1]
    part = (K // 4, 3 * K // 4)
    kw = dict(product='coherence', grid=pairs.grid, backend='cpu', window=15)     # (half a band leaves fewer looks in a window)
    r = fastsar.process_stack(pairs.gr, reader_options=dict(samples=part), **kw)
    got = float(np.median(r['image'][24:-24, 24:-24]))
    g = [stack._geometry(p, samples=part) for p in pairs.gr]
    for p, q in zip(pairs.gr, g):
        col = io.read_cphd(p, samples=part)
        assert np.allclose(q['band'], (col['fmin'], col['fmin'] + (part[1] - part[0] - 1) * col['df']), rtol=1e-9)
    print(f"the middle half of the band: coherence {got:.3f} (true {pairs.true:.3f}), overlap {np.round(r['support']['overlap_range'], 3)}")
    assert abs(got - pairs.true) < 0.03 and r['support']['trimmed']
    assert r['support']['overlap_range'] == stack.common_support(*g, pairs.grid['center'])['overlap_range']
    whole = fastsar.process_stack(pairs.gr, reader_options=dict(samples=(0, K)), **kw)                # every sample named: as without
    np.testing.assert_allclose(whole['image'], fastsar.process_stack(pairs.gr, **kw)['image'], atol=1e-5)
    named = fastsar.process_stack(pairs.gr, reader_options=dict(channel='VV'), **kw)
    assert np.array_equal(named['image'], fastsar.process_stack(pairs.gr, channel='VV', **kw)['image'])


def test_a_pair_never_loses_its_support_in_silence(pairs, tmp_path, monkeypatch):
    """The channel of a pair by its name is the channel by its index, common support included: 0.5 took the name's failure in the
    planning for a file that is not a CPHD, and with a grid given formed each collection alone. A file whose parameters
    cannot be read is an error, and raw files, which have no plan, say so."""
    kw = dict(product='coherence', grid=pairs.grid, backend='cpu')
    r, named = (fastsar.process_stack(pairs.az, channel=c, **kw) for c in (0, 'VV'))
    assert named['support']['trimmed'] and np.array_equal(named['image'], r['image']) and named['baseline'] == r['baseline']
    assert fastsar.process_stack(pairs.az, product='coherence', channel='VV', extent=(40.0, 40.0), backend='cpu')['support']['trimmed']
    assert np.array_equal(stack.geometry(pairs.az[0], 'vv')['ant'], stack.geometry(pairs.az[0])['ant'])
    with pytest.raises(ValueError, match="channel 'HH' not among"):
        fastsar.process_stack(pairs.az, channel='HH', **kw)

    def broken(*a, **k):
        raise RuntimeError('unreadable parameters')
    with monkeypatch.context() as m:
        m.setattr(stack, '_geometry', broken)
        with pytest.raises(RuntimeError, match='unreadable'):
            fastsar.process_stack(pairs.az, **kw)
    raw = []
    col = sim.make_collect(res=2.0, scene=60.0, r0=20e3)
    for k in range(2):
        d = tmp_path / f'palsar{k}'
        d.mkdir()
        sim.write_palsar(str(d), col, np.zeros((1, 3)), np.ones(1), LAT, LON, H0, heading=30.0)
        raw.append(str(d))
    small = stack.ground_grid((LAT, LON, H0), 60.0, 2.0, azimuth=120.0)
    with pytest.warns(fastsar.FastSARWarning, match='no common support was planned.*PALSAR'):
        r = fastsar.process_stack(raw, product='coherence', grid=small, backend='cpu')
    assert 'support' not in r and any('no common support was planned' in n for n in r['notes'])
    with pytest.raises(ValueError, match='the default grid is planned.*PALSAR.*give grid='):
        fastsar.process_stack(raw, product='mean', backend='cpu')


def test_a_pair_of_moving_beams(tmp_path):
    """Two stripmap collections (the scene reference point follows the antenna) of stable clutter at grazing angles 0.6 degrees
    apart, the second with an orbit error: process_stack's defaults, which took no moving beam before 1.0, form them from
    the band both have on the ground, and the pair is coherent; each formed alone it is not. A selection of pulses
    is refused in words that name the way."""
    rng = np.random.default_rng(4)
    n = 9000
    pos, amp = np.c_[rng.uniform(-34, 34, (n, 2)), np.zeros(n)], rng.standard_normal(n) + 1j * rng.standard_normal(n)
    files = []
    for k, (graze, err) in enumerate(((35.0, (0.0, 0.0)), (35.6, (0.9, -0.7)))):
        col = sim.make_collect(res=0.5, scene=70.0, r0=6e3, graze_deg=graze)
        srp = np.zeros_like(col.ant)
        srp[:, 1] = col.ant[:, 1]
        back = np.linalg.norm(srp - col.ant, axis=1) - np.linalg.norm(col.ant, axis=1)
        S = sim.simulate(col, pos, amp, eps=1e-6) * np.exp(4j * np.pi / sim.C * np.outer(back, col.freqs))
        E, N, U = sim.enu_axes(LAT, LON)
        lat, lon, h = (float(v) for v in io.ecf_to_geodetic(io.geodetic_to_ecf(LAT, LON, H0) + err[0] * E + err[1] * N))
        files.append(str(tmp_path / f'strip{k}.cphd'))
        sim.write_cphd(files[-1], col, S.astype(np.complex64), lat, lon, h, heading=30.0, srp=srp, start=f'2026-01-0{k + 1}T00:00:00.000000Z')
    grid = stack.ground_grid((LAT, LON, H0), 44.0, 0.4, azimuth=120.0)
    assert stack.geometry(files[0])['moving'] and stack.geometry(files[0])['srp_pulses'].shape == (col.Np, 3)
    kw = dict(product='coherence', grid=grid, backend='cpu')
    r, own = fastsar.process_stack(files, **kw), fastsar.process_stack(files, aperture='full', **kw)
    med = [float(np.median(q['image'][20:-20, 20:-20])) for q in (r, own)]
    share = 1 - 0.6 / stack.baseline(*files)['critical_graze']
    print(f"moving pair: coherence {med[0]:.3f} from the common band ({r['support']['overlap_range']}, by the angles {share:.3f}), {med[1]:.3f} from "
          'the images cut to it')
    assert med[0] > 0.97 and med[1] < med[0] - 0.1
    assert r['support']['trimmed'] and r['support']['pulses'] is None and np.allclose(r['support']['overlap_range'], share, atol=0.02)
    assert not own['support']['trimmed'] and min(r['overlap']) > 0.98 and any('whose beam sees each pixel' in q for q in r['notes'])
    ph = fastsar.process_stack(files, product='interferogram', grid=grid, backend='cpu')
    assert ph['phase_std'] < 0.2 and ph['height_of_ambiguity'] < 0
    with pytest.raises(ValueError, match="a selection of pulses is for a spotlight.*aperture='full'"):
        fastsar.form_cphd(files[0], grid=grid, aperture=(10, 200), backend='cpu')


@pytest.mark.parametrize('what, amount', [('toward', 0.003), ('toward', -0.003), ('height', 0.15), ('height', -0.15)])
def test_the_signs_of_motion_and_height(tmp_path, what, amount):
    """The phase of an interferogram times its factors: the middle of a scene that lies 3 mm nearer the radar (or
    farther) in the second collection comes back as motion toward it (or away), and the middle raised (or lowered) by
    15 cm between two grazing angles as height, each with its sign. With the collections given the other way round the
    motion is the opposite one, and the days between them too."""
    rng, n = np.random.default_rng(0), 1500
    pos = np.c_[rng.uniform(-45, 45, (n, 2)), np.zeros(n)]
    amp = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    cols = [sim.make_collect(res=0.8, scene=80.0, r0=8e3, graze_deg=g) for g in (35.0, 35.0 if what == 'toward' else 35.6)]
    mid = np.exp(-(pos[:, 0] ** 2 + pos[:, 1] ** 2) / 15.0 ** 2)[:, None]
    u = cols[0].ant[cols[0].Np // 2]
    u = u / np.linalg.norm(u) if what == 'toward' else np.array([0.0, 0.0, 1.0])
    moved = [pos, pos + amount * u * mid] if what == 'toward' else [pos + amount * u * mid] * 2
    files = []
    for k, (c, p) in enumerate(zip(cols, moved)):
        files.append(str(tmp_path / f'{k}.cphd'))
        sim.write_cphd(files[-1], c, sim.simulate_brute(c, p, amp).astype(np.complex64), LAT, LON, H0, start=f'2026-01-0{k + 1}T00:00:00.000000Z')

    def read(order, key):
        r = fastsar.process_stack(order, product='interferogram', backend='cpu', register=False)
        z, (i, j) = np.exp(1j * r['image']), np.array(r['image'].shape) // 2
        edge = z[12:26, 12:26].mean()
        return float(np.angle(z[i - 6:i + 7, j - 6:j + 7].mean() * np.conj(edge))) * r[key], r['baseline']['days']
    key = 'displacement_per_radian' if what == 'toward' else 'height_per_radian'
    (got, days), (back, days2) = read(files, key), read(files[::-1], key)
    print(f'{what} {1e3 * amount:+.0f} mm: read {1e3 * got:+.2f} mm, the collections the other way round {1e3 * back:+.2f} mm')
    assert days == 1 and days2 == -1
    assert 0.8 * abs(amount) < got * np.sign(amount) < 1.1 * abs(amount)
    assert abs(back + got if what == 'toward' else back - got) < 0.1 * abs(amount)


@pytest.mark.parametrize('slope', [0.6, -0.3])
def test_topographic_phase_of_a_slope(tmp_path, slope):
    """Ground that falls (or climbs) away from the radar, between two grazing angles: the interferogram's phase has the sign and
    the size of the height each pixel shows, 2 pi h / (height of ambiguity), and a surface given leaves none of it. The
    three substitutions of 0.5.0 left a quarter of the height on the steeper one."""
    rng, n = np.random.default_rng(2), 6000
    cols = [sim.make_collect(res=0.8, scene=80.0, r0=8e3, graze_deg=g) for g in (50.0, 50.08)]
    away = -cols[0].ant[cols[0].Np // 2] * [1, 1, 0]
    away = away / np.linalg.norm(away)
    pos = np.c_[rng.uniform(-60, 60, (n, 2)), np.zeros(n)]
    pos[:, 2] = -slope * (pos @ away)
    amp = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    files = []
    for k, c in enumerate(cols):
        files.append(str(tmp_path / f'{k}.cphd'))
        sim.write_cphd(files[-1], c, sim.simulate_brute(c, pos, amp).astype(np.complex64), LAT, LON, H0)
    E, N, U = sim.enu_axes(LAT, LON)
    c0, ax = io.geodetic_to_ecf(LAT, LON, H0), away[0] * E + away[1] * N

    def dem(lat, lon):
        d = (io.geodetic_to_ecf(lat, lon, np.full(np.shape(lat), H0)) - c0) @ ax
        return H0 - slope * d
    a = fastsar.form_cphd(files[0], backend='cpu', aperture='full')
    b = fastsar.form_cphd(files[1], backend='cpu', aperture='full', grid=stack.as_grid(a))
    raw = stack.interferogram(a, b, window=3, fringe=False)
    flat = stack.interferogram(a, b, window=3, fringe=False, dem=dem)
    nx, ny = a['image'].shape
    core = (slice(nx // 4, -(nx // 4)), slice(ny // 4, -(ny // 4)))
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
    p = a['origin'] + (i * a['spx'])[..., None] * a['e1'] + (j * a['spy'])[..., None] * a['e2']
    y = (io.local_to_ecf(p, a['meta']) - c0) @ ax                         # m away from the radar, on the plane
    h = -slope * y / (1 + slope * np.tan(a['graze']))                       # z = -slope (y + z tan(graze))
    want = np.exp(2j * np.pi * h / raw['height_of_ambiguity'])
    w = raw['coherence'][core]
    fit = lambda ph, model: np.angle((w * np.exp(1j * ph[core]) * np.conj(model[core]))[w > 0.6])
    turn = lambda d: np.angle(np.exp(1j * d) * np.exp(-1j * np.angle(np.exp(1j * d).mean())))
    print(f'slope {slope}: height {np.ptp(h[core]):.1f} m, height of ambiguity {raw["height_of_ambiguity"]:.2f} m; phase against '
          f'the model {turn(fit(raw["image"], want)).std():.3f} rad, with the surface removed {turn(fit(flat["image"], np.ones_like(want))).std():.3f}')
    assert np.ptp(h[core]) > 1.5 * abs(raw['height_of_ambiguity'])
    assert turn(fit(raw['image'], want)).std() < 0.5                       # (the slope's fringes run through the 3 x 3 window)
    assert turn(fit(flat['image'], np.ones_like(want))).std() < 0.3
    assert turn(fit(raw['image'], np.conj(want))).std() > 1.0              # the other sign does not fit


@pytest.mark.parametrize('squint', [25.0, 0.0])
def test_topographic_phase_against_a_simulation(tmp_path, squint):
    """A hill of 10 m on a slope, seen `squint` degrees off broadside at 60 degrees of grazing from two tracks: a raised point then
    shows to the side of the line of sight as well as before it, and the surface given leaves none of the simulated echoes'
    phase. (Looked up along the line of sight alone the heights were meters off.)"""
    rng, n = np.random.default_rng(5), 9000
    files, cols = [], []
    hill = lambda x, y: 0.12 * y + 10.0 * np.exp(-((x - 5.0) ** 2 + (y + 4.0) ** 2) / (2 * 20.0 ** 2))         # local x, y (m)
    pos = np.c_[rng.uniform(-75, 75, (n, 2)), np.zeros(n)]
    pos[:, 2] = hill(pos[:, 0], pos[:, 1])
    amp = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    for k, graze in enumerate((60.0, 60.06)):
        c = sim.make_collect(res=0.8, scene=90.0, r0=8e3, graze_deg=graze)
        mid = c.ant[c.Np // 2]
        along = c.ant[-1] - c.ant[0]
        along /= np.linalg.norm(along)
        c = dataclasses.replace(c, ant=c.ant + np.linalg.norm(mid[:2]) * np.tan(np.radians(squint)) * along)
        files.append(str(tmp_path / f'{k}.cphd'))
        sim.write_cphd(files[-1], c, sim.simulate_brute(c, pos, amp).astype(np.complex64), LAT, LON, H0)
        cols.append(c)
    E, N, U = sim.enu_axes(LAT, LON)
    c0 = io.geodetic_to_ecf(LAT, LON, H0)

    def dem(lat, lon):
        x = io.geodetic_to_ecf(lat, lon, np.full(np.shape(lat), H0)) - c0
        return H0 + hill(x @ E, x @ N)
    a = fastsar.form_cphd(files[0], backend='cpu', aperture='full')
    b = fastsar.form_cphd(files[1], backend='cpu', aperture='full', grid=stack.as_grid(a))
    nx, ny = a['image'].shape
    flat = stack.interferogram(a, b, window=5, fringe=False, dem=dem)
    raw = stack.interferogram(a, b, window=5, fringe=False)
    core = (slice(nx // 6, -(nx // 6)), slice(ny // 6, -(ny // 6)))
    good = flat['coherence'][core] > 0.7
    rms = lambda r: float(np.std(np.angle(np.exp(1j * (r['image'][core][good] - np.angle(np.exp(1j * r['image'][core][good]).mean()))))))
    print(f'height of ambiguity {raw["height_of_ambiguity"]:.1f} m; phase {rms(raw):.2f} rad rms, with the surface removed {rms(flat):.2f}')
    assert good.mean() > 0.6 and rms(raw) > 1.0 and rms(flat) < 0.25
    # the heights the pixels show: at the surface point of each, the range and Doppler are the pixel's
    step = 8
    ground, grid = stack._ground(a, dem, step)
    g = stack.as_grid(a)
    h = (ground - g['origin']) @ np.cross(g['e1'], g['e2'])
    i, j = np.arange(0, nx + step, step), np.arange(0, ny + step, step)
    P = a['origin'] + (i * a['spx'])[:, None, None] * a['e1'] + (j * a['spy'])[None, :, None] * a['e2']
    q = 0.5 * (a['meta']['tx'] + a['meta']['rcv'])[a['pulses'][0]:a['pulses'][1]]
    A, v = q[len(q) // 2], q[len(q) // 2 + 1] - q[len(q) // 2 - 1]
    v = v / np.linalg.norm(v)
    llh = products.geolocate(a, *np.meshgrid(i, j, indexing='ij'), height=dem)
    X = io.ecf_to_local(io.geodetic_to_ecf(*llh), a['meta'])
    assert np.abs(np.linalg.norm(X - A, axis=-1) - np.linalg.norm(P - A, axis=-1)).max() < 0.01 and np.abs((X - P) @ v).max() < 0.01
    assert np.abs(X[..., 2] - P[..., 2] - h).max() < 0.02 and np.ptp(h) > 8
    # sign and size: the simulated echoes' phase is 1.00 times the phase of the surface, by the factor that lines it up best
    model = 2 * np.pi * stack._topography(a, b, ground, grid)[:-1, :-1]
    at = (slice(0, step * model.shape[0], step), slice(0, step * model.shape[1], step))
    k = np.zeros(raw['image'].shape, bool)
    k[core] = good
    r = raw['image'][:step * model.shape[0], :step * model.shape[1]][at]
    use = k[:step * model.shape[0], :step * model.shape[1]][at]
    size = np.arange(-1.5, 1.505, 0.01)
    fits = [abs(np.exp(1j * (r[use] - s * model[use])).mean()) for s in size]
    best = size[int(np.argmax(fits))]
    print(f'the echoes hold {best:.2f} times the phase of the surface (coherence {max(fits):.3f}; {fits[50]:.3f} at the other sign)')
    assert abs(best - 1.0) < 0.05 and max(fits) > 0.95 and fits[50] < 0.8


def test_interferogram_of_a_height_step(pairs, tmp_path, need):
    """The phase of ground that stands higher, against the height of ambiguity; a surface given removes it."""
    (a, b), cs = on_support(pairs.gr, pairs.grid)
    ifg = stack.interferogram(a, b, fringe=False)
    inner = np.zeros(pairs.grid['shape'], bool)
    inner[24:-24, 24:-24] = True
    hi, lo = inner & (pairs.east > 6), inner & (pairs.east < -6)
    step = lambda r: float(np.angle(np.exp(1j * r['image'][hi]).mean() * np.conj(np.exp(1j * r['image'][lo]).mean())))
    want = 2 * np.pi * STEP / ifg['height_of_ambiguity']
    print(f"height step of {STEP} m: {step(ifg):.3f} rad, 2 pi h / (height of ambiguity "
          f"{ifg['height_of_ambiguity']:.3f} m) = {want:.3f}; coherence {ifg['median']:.3f}")
    assert ifg['product'] == 'interferogram' and ifg['image'].dtype == np.float32
    assert np.abs(ifg['image']).max() <= np.pi + 1e-5
    assert abs(ifg['height_of_ambiguity'] / cs['height_of_ambiguity'] - 1) < 0.01 and abs(step(ifg) - want) < 0.05
    assert abs(ifg['height_per_radian'] * 2 * np.pi - ifg['height_of_ambiguity']) < 1e-9 and not ifg['topography']
    assert abs(ifg['displacement_per_radian'] + ifg['wavelength'] / (4 * np.pi)) < 1e-12
    assert 0.03 < ifg['wavelength'] < 0.032
    assert abs(float(np.median(ifg['coherence'][24:-24, 24:-24])) - pairs.true) < 0.02 and ifg['floor']['median'] < 0.45
    E, N, U = sim.enu_axes(LAT, LON)
    c0 = io.geodetic_to_ecf(LAT, LON, H0)

    def dem(lat, lon):
        return H0 + np.where((io.geodetic_to_ecf(lat, lon, np.full(np.shape(lat), H0)) - c0) @ E > 0, STEP, 0.0)
    flat = stack.interferogram(a, b, fringe=False, dem=dem)
    print(f"with the surface removed: step {step(flat):.3f} rad, phase scatter {flat['phase_std']:.3f} rad "
          f"({ifg['phase_std']:.3f})")
    assert abs(step(flat)) < 0.05 and flat['phase_std'] < 0.2 < ifg['phase_std'] and flat['topography']
    # one linear fringe: found and removed
    i = np.arange(a['image'].shape[0])[:, None]
    tilted = dict(b, image=(b['image'] * np.exp(2j * np.pi * 0.013 * i)).astype(np.complex64))
    t = stack.interferogram(a, tilted, dem=dem)
    assert t['fringe_found'] and abs(t['fringe'][0] + 0.013) < 2e-4 and abs(t['fringe'][1]) < 2e-4
    assert abs(t['fringe_per_km'][0] - t['fringe'][0] / 0.4 * 1e3) < 1e-6 and t['phase_std'] < 0.25
    need('rasterio')
    import rasterio
    r = fastsar.process_stack(pairs.gr, str(tmp_path / 'ifg.tif'), product='interferogram', grid=pairs.grid,
                              backend='cpu', dem=dem)
    assert r['product'] == 'interferogram' and abs(r['height_of_ambiguity'] / ifg['height_of_ambiguity'] - 1) < 0.01
    assert r['topography'] and r['phase_std'] < 0.25 and r['support']['trimmed']
    with rasterio.open(tmp_path / 'ifg.tif') as src:
        assert src.count == 2 and np.array_equal(src.read(1), r['image'])
        assert np.array_equal(src.read(2), r['coherence'])
    with pytest.raises(ValueError, match='not on one grid'):
        stack.interferogram(a, dict(b, spx=0.5))


def test_coherent_sum(pairs, clutter, tmp_path, need):
    """Two images of one scene with independent noise: the sum gains 3 dB of signal-to-noise ratio, an incoherent
    pair's nothing."""
    outs = [fastsar.form_cphd(p, grid=pairs.grid, backend='cpu') for p in pairs.sum]
    s = stack.coherent_sum(outs[0], outs[1], dark=0.2)
    g = s['gain']
    print(f"coherent sum: signal {g['signal']:+.2f} dB, noise {g['noise']:+.2f} dB, signal to noise {g['snr']:+.2f} dB "
          f"({g['expected']:.2f} for the coherence {g['coherence']:.3f})")
    assert s['product'] == 'coherent_sum' and s['image'].dtype == np.complex64 and not s['baseband']
    assert abs(g['signal'] - 6.0) < 0.1 and abs(g['noise'] - 3.01) < 0.2 and abs(g['snr'] - 3.0) < 0.2
    assert abs(g['snr'] - g['expected']) < 0.2 and abs(g['incoherent'] - 3.01) < 0.05 and g['coherence'] > 0.97
    assert abs(g['second'] - g['snr']) < 0.15                          # equal noise: the same against either image
    assert abs(s['amplitude_factor'] - 1) < 0.03 and s['window'] == outs[0]['window']
    assert g['noise_reference'] == 'incoherent'
    # dark ground the two images share (a smooth playa, calm water): darker than the noise and coherent. It is not
    # noise, and the noise is still read where the pair is incoherent (on the darkest ground it read 6 dB)
    rng = np.random.default_rng(5)
    a2, b2 = (dict(o, image=o['image'].copy()) for o in outs)
    n0 = a2['image'].shape[0] // 4
    level = 0.05 * float(np.median(np.abs(outs[0]['image'][outs[0]['image'] != 0])))
    shared = (level * (rng.standard_normal((n0, a2['image'].shape[1])) + 1j * rng.standard_normal((n0, a2['image'].shape[1])))).astype(np.complex64)
    a2['image'][:n0], b2['image'][:n0] = shared, shared
    d = stack.coherent_sum(a2, b2, dark=0.2)['gain']
    print(f"with shared dark ground: noise {d['noise']:+.2f} dB ({d['noise_reference']}), signal to noise {d['snr']:+.2f} dB")
    assert d['noise_reference'] == 'incoherent' and abs(d['noise'] - 3.01) < 0.3 and abs(d['snr'] - g['snr']) < 0.3
    # a second image with more noise: the sum gains less against the first, as 2 (1 + g) / (1 + r) says, r the
    # second's noise over the first's
    ref = stack.coherent_sum(outs[0], outs[1], dark=0.2)['gain']
    nz = 10 ** (ref['noise'] / 10) - 1                                     # the noise of b as added, over a's: about 1
    pa0 = float(np.mean(np.abs(outs[0]['image'][outs[0]['image'] != 0]) ** 2))
    b3 = dict(outs[1], image=outs[1]['image'].copy())
    m = b3['image'] != 0
    level = np.sqrt(pa0 * 10 ** (g['signal'] / 10 - g['snr'] / 10 - 6.0 / 10))   # about ten times the noise b has
    b3['image'][m] += (level * (rng.standard_normal(int(m.sum())) + 1j * rng.standard_normal(int(m.sum())))).astype(np.complex64)
    u = stack.coherent_sum(outs[0], b3, dark=0.2)['gain']
    print(f"a noisier second image: noise ratio {u['noise_ratio']:+.2f} dB, signal to noise {u['snr']:+.2f} dB, expected "
          f"{u['expected']:.2f} (equal noise {u['expected_equal_noise']:.2f})")
    assert u['noise_ratio'] > 1.0 and abs(u['snr'] - u['expected']) < 0.3 and u['expected'] < u['expected_equal_noise'] - 0.3
    twice = stack.coherent_sum(outs[0], outs[0])
    assert np.allclose(twice['image'], 2 * outs[0]['image'], rtol=1e-4, atol=1e-4 * np.abs(outs[0]['image']).max())
    inc = stack.coherent_sum(clutter[0], clutter[2])['gain']
    print(f"an incoherent pair: signal to noise {inc['snr']:+.2f} dB")
    assert inc['snr'] < 1.2 and inc['coherence'] < 0.6                 # what choosing the tenth by its coherence leaves
    need('sarpy')
    f = tmp_path / 'sum.nitf'
    r = fastsar.process_stack(pairs.sum, str(f), product='coherent_sum', grid=pairs.grid, backend='cpu')
    m = r['metadata']
    # the darkest hundredth of an image this small is a few windows: a loose bound on the gain measured there
    assert r['image'].dtype == np.complex64 and 1.5 < r['gain']['snr'] < 4.5 and abs(r['gain']['signal'] - 6.0) < 0.1
    assert m.ProductCreation.ProductType == 'Multi-image coherent sum'
    ext = {e.attrib['name']: e.text for e in m.element.iter() if e.tag.endswith('ProductCreationExtension')}
    assert ext['NumberOfCollections'] == '2' and 'dB' in ext['SignalToNoiseGain'] and 'phase' in ext['Combination']
    sd, pix = read_sidd(f)
    assert len(sd.ExploitationFeatures.Collections) == 2 and pix.dtype == np.uint8
    assert np.array_equal(pix, fastsar.sidd.to_display(r, 'nrl'))


def test_an_output_named_for_another_kind_warns(scene, tmp_path):
    """process_stack writes a GeoTIFF under .nitf and a SIDD, a NITF file, under .tif: as before, and now with a FastSARWarning that names
    both. The right names give none."""
    pytest.importorskip('rasterio')
    small = stack.ground_grid((LAT, LON, H0), 40.0, 0.5, azimuth=120.0)
    kw = dict(grid=small, backend='cpu', register=None)
    for product, wrong, right, magic in (('mean', 'm.tif', 'm.nitf', b'NITF'), ('coherence', 'c.nitf', 'c.tif', b'II*'), ('mean', 'm.PNG', 'm.ntf', b'NITF')):
        with pytest.warns(fastsar.FastSARWarning, match=f"{wrong}.*is written as a (SIDD, a NITF file|GeoTIFF)"):
            r = fastsar.process_stack(scene.paths[:2], str(tmp_path / wrong), product=product, **kw)
        assert open(tmp_path / wrong, 'rb').read(4).startswith(magic) and sum('is written as' in n for n in r['notes']) == 1
        with warnings.catch_warnings():
            warnings.simplefilter('error', fastsar.FastSARWarning)
            r = fastsar.process_stack(scene.paths[:2], str(tmp_path / right), product=product, **kw)
        assert open(tmp_path / right, 'rb').read(4).startswith(magic) and not any('is written as' in n for n in r['notes'])


@pytest.mark.parametrize('b', ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_an_open_file_as_the_output(scene, tmp_path, b):
    """process_stack writes a GeoTIFF into an open file or a buffer, which has no name to check, as into a path (str, bytes or Path)."""
    pytest.importorskip('rasterio')
    import io as _io
    kw = dict(grid=stack.ground_grid((LAT, LON, H0), 40.0, 0.5, azimuth=120.0), backend=b, register=None, product='coherence')
    path = tmp_path / 'c.tif'
    fastsar.process_stack(scene.paths[:2], path, **kw)
    ref, buf = path.read_bytes(), _io.BytesIO()
    fastsar.process_stack(scene.paths[:2], buf, **kw)
    with open(tmp_path / 'open', 'w+b') as f:
        fastsar.process_stack(scene.paths[:2], f, **kw)
    assert ref[:3] == b'II*' and len(ref) == len(buf.getvalue()) == (tmp_path / 'open').stat().st_size


def test_register_coherent(clutter):
    """A displacement of a tenth of a pixel, found on the complex images."""
    a, b = clutter[0], clutter[1]
    moved = stack.shift_image(b, (0.12 * 0.4, -0.08 * 0.4))
    det = stack.register([a, moved], apply=None)[1]['registration']
    reg = stack.register([a, moved], coherent=True)
    r = reg[1]['registration']
    co = r['coherent']
    err = np.hypot(r['shift_px'][0] + 0.12, r['shift_px'][1] - 0.08)
    print(f"displaced by (0.12, -0.08) pixels: detected images {np.round(det['shift_px'], 3)}, complex "
          f"{np.round(r['shift_px'], 3)} on {co['tiles_used']} tiles of correlation {co['quality']:.2f}, gain {co['gain']:.4f}")
    assert co['found'] and co['tiles_used'] >= 4 and err < 0.02 and co['gain'] >= 1 - 1e-6 and co['quality'] > 0.8
    assert np.allclose(r['detected_px'], det['shift_px'], atol=1e-6) and co['residual_px'] < 0.05
    assert np.allclose(np.add(r['detected_px'], co['delta_px']), r['shift_px'], atol=1e-9)
    c = (slice(24, -24),) * 2
    back = stack.coherence(reg[0], reg[1])
    assert abs(float(np.median(back['image'][c])) - 1 / np.sqrt(1 + 1 / SNR)) < 0.015
    # an incoherent pair has no coherent tiles: the detected translation stays (here there is none to find either)
    inc = stack.register([a, clutter[2]], coherent=True)[1]['registration']
    assert not inc['found'] or not inc['coherent']['found']


def test_fringe_is_not_fitted_to_noise(clutter):
    """A tile takes its own fringe only where it has one."""
    a, b, other = clutter[0], clutter[1], clutter[2]
    inc = stack.coherence(a, other, tile=64, common_band=False)
    assert not inc['fringes_found'].any() and not np.any(inc['fringes']) and inc['fringe'] == (0.0, 0.0)
    i = np.arange(a['image'].shape[0])[:, None]
    tilted = dict(b, image=(b['image'] * np.exp(2j * np.pi * 0.04 * i)).astype(np.complex64))
    coh = stack.coherence(a, tilted, tile=64)
    assert coh['fringes_found'].all() and np.abs(coh['fringes'][:, 0] + 0.04).max() < 2e-3
    assert abs(coh['fringe'][0] + 0.04) < 2e-4
    # a steep fringe in a large interferogram (found on parts first, so that averaging does not alias it), and none
    rng = np.random.default_rng(2)
    n = 700
    noise = lambda: (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(np.complex64)
    ii, jj = np.arange(n)[:, None], np.arange(n)[None, :]
    f, z, thr = stack._fringe(np.exp(2j * np.pi * (0.1103 * ii - 0.0711 * jj)).astype(np.complex64) + 3 * noise())
    assert z > thr and abs(f[0] - 0.1103) < 2e-5 and abs(f[1] + 0.0711) < 2e-5
    f, z, thr = stack._fringe(noise())
    assert z < thr


def test_baseline_from_the_files(scene):
    b = stack.baseline(scene.paths[0], scene.paths[1])
    assert b['inside'] and b['overlap'] > 0.9 and abs(b['d_graze']) < 0.03 and abs(b['days'] - 3.0) < 1e-6
    b = stack.baseline(scene.paths[0], scene.paths[2])
    assert not b['inside'] and b['overlap_azimuth'] == 0 and abs(b['d_azimuth'] - 12.0) < 0.2
    assert abs(b['d_graze'] - 1.0) < 0.05 and 0.5 < b['critical_azimuth'] < 5 and b['critical_graze'] > 1.0
    g = stack.geometry(scene.paths[3])
    assert g['ant'].shape[1] == 3 and g['band'][1] > g['band'][0] and g['start'].startswith('2026-01-10')


def read_sidd(path):
    from sarpy.io.product.converter import open_product
    rd = open_product(str(path))
    return (rd.sidd_meta[0] if isinstance(rd.sidd_meta, (list, tuple)) else rd.sidd_meta), rd[:, :]


def test_process_stack_mean(scene, registered, tmp_path, need):
    """From four files to the SIDD of the average: the registrations, the pixels, and metadata that say what the
    product is."""
    need('sarpy')
    f = tmp_path / 'mean.nitf'
    o = fastsar.process_stack(scene.paths, str(f), grid=scene.grid, backend='cpu', range_gate='auto')
    assert o['product'] == 'mean' and o['count'] == 4 and o['path'] == str(f) and o['image'].shape == scene.grid['shape']
    assert {'read', 'form', 'register', 'combine', 'write', 'total', 'megapixels_per_second'} <= set(o['timing'])
    for k in range(4):
        assert np.allclose(o['registrations'][k]['shift'], registered[k]['registration']['shift'], atol=1e-6)
        assert o['inputs'][k]['path'] == scene.paths[k] and np.allclose(o['inputs'][k]['shift'], registered[k]['shift'])
    ref = stack.mean(registered, equalize='mean')
    assert np.allclose(o['image'], ref['image'], rtol=1e-4, atol=1e-5 * ref['image'].max())
    assert o['looks'] is None or abs(o['looks'] - ref['looks']) < 1e-3
    sd, pix = read_sidd(f)
    assert pix.dtype == np.uint8 and sorted(pix.shape) == sorted(o['image'].shape)
    assert np.array_equal(pix, fastsar.sidd.to_display(o, 'nrl'))
    m = o['metadata']
    assert m.ProductCreation.ProductClass == 'Detected Image'
    assert m.ProductCreation.ProductType == 'Multi-image incoherent average'
    ext = {e.attrib['name']: e.text for e in m.element.iter() if e.tag.endswith('ProductCreationExtension')}
    assert ext['NumberOfCollections'] == '4' and ext['ReferenceCollection'] == '1' and 'reference' in ext['Geolocation']
    assert 'translation' in ext['Registration'] and 'brightness' in ext['Combination']
    cols = m.ExploitationFeatures.Collections
    assert len(cols) == 4 and len({c.attrib['identifier'] for c in cols}) == 4
    days = [str(c.Information.CollectionDateTime)[:10] for c in cols]
    assert days == ['2026-01-01', '2026-01-04', '2026-01-07', '2026-01-10']
    az = [float(c.Geometry.Azimuth) for c in cols]
    assert abs((az[2] - az[0]) % 360 - 12.0) < 0.5 and abs(float(cols[3].Geometry.Graze) - 34.0) < 0.2
    assert len(sd.ExploitationFeatures.Collections) == 4               # as sarpy reads it
    # the SIDD's projection is the reference's: the targets where the reference has them
    from sarpy.geometry import point_projection
    E, N, U = sim.enu_axes(LAT, LON)
    en = scene.points + scene.errs[0]
    rc, _, _ = point_projection.ground_to_image(io.geodetic_to_ecf(LAT, LON, H0) + en[:, :1] * E + en[:, 1:] * N, sd)
    for r, c in rc:
        w = pix[int(round(r)) - 5:int(round(r)) + 6, int(round(c)) - 5:int(round(c)) + 6]
        a, b = np.unravel_index(np.argmax(w), w.shape)
        assert abs(a - 5) <= 1 and abs(b - 5) <= 1
    import sys
    if sys.version_info >= (3, 11):                                    # the schema and sarkit's checks of the product
        skv = need('sarkit.verification')
        with open(f, 'rb') as fh:
            con = skv.SiddConsistency.from_file(fh)
        con.check()
        fail = con.failures(omit_passed_sub=True)
        err = sorted(k for k, v in fail.items() if any(q['severity'] == 'Error' for q in v['details']))
        print(f'sarkit consistency of the SIDD of a mean: {len(con.all())} checks, {len(err)} errors')
        assert not err, err
    # the reference chosen, the registration left out, the second way of applying it
    o2 = fastsar.process_stack(scene.paths[:3], grid=scene.grid, reference=2, backend='cpu')
    want = (scene.errs[0] - scene.errs[2]) @ scene.A.T
    assert o2['registrations'][2]['reference'] and np.abs(np.array(o2['registrations'][0]['shift_px']) - want).max() < 0.08
    o3 = fastsar.process_stack(scene.paths[:2], grid=scene.grid, register=None, backend='cpu')
    assert o3['registrations'][1]['shift'] == (0.0, 0.0) and o3['inputs'][1]['shift'] == (0.0, 0.0)
    o4 = fastsar.process_stack(scene.paths[:2], grid=scene.grid, register='reform', backend='cpu')
    o5 = fastsar.process_stack(scene.paths[:2], grid=scene.grid, backend='cpu')
    c = (slice(24, -24),) * 2
    assert np.linalg.norm(o4['image'][c] - o5['image'][c]) < 1e-2 * np.linalg.norm(o5['image'][c])


def test_process_stack_default_grid_and_pairs(scene, registered, tmp_path, need):
    """The default grid follows the reference's line of sight; coherence and change of a pair as GeoTIFF."""
    o = fastsar.process_stack(scene.paths[:2], backend='cpu', extent=(70.0, 70.0), equalize=None)
    g = o['grid']
    lk = stack._look(stack.geometry(scene.paths[0]), g['center'])
    assert abs((g['azimuth'] - lk['azimuth'] - 180.0 + 180.0) % 360.0 - 180.0) < 0.5      # e2 away from the radar
    assert abs(g['spx'] - g['spy']) < 1e-12 and 0.25 < g['spx'] < 0.6 and 'path' not in o and o['gains'] == [1.0, 1.0]
    assert abs(fastsar.sidd.shadows_down(o)['angle']) < 0.6            # the reference's shadows fall down the rows
    E, N, U = sim.enu_axes(LAT, LON)
    A = np.linalg.inv(np.array([[g['e1'] @ E, g['e2'] @ E], [g['e1'] @ N, g['e2'] @ N]])) / g['spx']
    assert np.abs(np.array(o['registrations'][1]['shift_px']) - (scene.errs[1] - scene.errs[0]) @ A.T).max() < 0.08
    need('rasterio')
    import rasterio
    from rasterio.warp import transform as warp
    c = fastsar.process_stack(scene.paths[:2], str(tmp_path / 'coh.tif'), product='coherence', grid=scene.grid,
                              backend='cpu')
    # the pair is formed from the pulses on one interval of azimuth; with each collection's own aperture it is
    # the coherence of the two images registered above
    own = fastsar.process_stack(scene.paths[:2], product='coherence', grid=scene.grid, aperture='square', backend='cpu')
    both = stack.register([fastsar.form_cphd(p, grid=scene.grid, backend='cpu') for p in scene.paths[:2]],
                          coherent=True)
    ref = stack.coherence(both[0], both[1], 7)
    assert c['product'] == 'coherence' and np.allclose(own['image'], ref['image'], atol=2e-3) and c['median'] > 0.9
    assert any('common support' in n for n in c['notes']) and min(c['overlap']) > 0.99
    assert c['support']['trimmed'] and not own['support']['trimmed'] and c['baseline']['inside']
    assert c['median'] >= own['median'] - 0.005 and tuple(c['inputs'][0]['pulses']) == tuple(c['support']['pulses'][0])
    reg = c['registrations'][1]
    assert reg['coherent']['found'] and np.hypot(*np.subtract(reg['shift_px'], reg['detected_px'])) < 0.1
    with rasterio.open(tmp_path / 'coh.tif') as src:
        assert src.count == 1 and src.crs.to_epsg() == 32618 and not c['metadata']['resampled']
        assert np.array_equal(src.read(1), c['image'])
        i, j = 37, 181                                                 # a pixel's map position is the grid's
        t = src.transform
        x, y = t.a * (j + 0.5) + t.b * (i + 0.5) + t.c, t.d * (j + 0.5) + t.e * (i + 0.5) + t.f
        lon, lat = (v[0] for v in warp(src.crs, 'EPSG:4326', [x], [y]))
        la, lo, _ = io.ecf_to_geodetic(scene.grid['origin'] + i * 0.4 * scene.grid['e1'] + j * 0.4 * scene.grid['e2'])
        assert abs(lat - la) * 111e3 < 0.02 and abs(lon - lo) * 111e3 * np.cos(np.radians(LAT)) < 0.02
    ch = fastsar.process_stack(scene.paths[:2], str(tmp_path / 'ch.tif'), product='change', grid=scene.grid, backend='cpu')
    with rasterio.open(tmp_path / 'ch.tif') as src:
        assert src.count == 2 and np.array_equal(src.read(1), ch['coherence']) and np.array_equal(src.read(2), ch['image'])
    for kw, msg in ((dict(product='coherence'), 'two collections'), (dict(product='ratio'), 'product must be'),
                    (dict(product='mean', dem=lambda la, lo: la), 'dem='),
                    (dict(reference=7), 'reference'), (dict(grid=scene.grid, spacing=0.5), 'grid= gives'),
                    (dict(register='affine'), 'register must be'), (dict(weights=[1.0]), 'weights')):
        with pytest.raises(ValueError, match=msg):
            fastsar.process_stack(scene.paths[:3], backend='cpu', **kw)
    with pytest.raises(ValueError, match='two collections or more'):
        fastsar.process_stack(scene.paths[:1], backend='cpu')


@pytest.mark.parametrize('backend', [pytest.param('cuda', marks=pytest.mark.cuda), 'jax'])
def test_process_stack_devices(scene, backend, request):
    """The same products where the images live on a device."""
    from fastsar import _xp
    if backend == 'jax':
        request.getfixturevalue('jax_cpu')
    g = stack.ground_grid((LAT, LON, H0), 64.0, 0.4, azimuth=120.0)
    use = [scene.paths[0], scene.paths[2]]
    ref = fastsar.process_stack(use, grid=g, backend='cpu')
    o = fastsar.process_stack(use, grid=g, backend=backend)
    assert isinstance(o['image'], np.ndarray) and o['image'].shape == ref['image'].shape
    assert np.allclose(o['registrations'][1]['shift'], ref['registrations'][1]['shift'], atol=0.02 * 0.4)
    c = (slice(16, -16),) * 2
    d = np.linalg.norm(o['image'][c] ** 2 - ref['image'][c] ** 2) / np.linalg.norm(ref['image'][c] ** 2)
    print(f"{backend}: mean intensity against the cpu's {20 * np.log10(d):.1f} dB")
    assert d < 0.02
    pair = scene.paths[:2]
    rc = fastsar.process_stack(pair, product='change', grid=g, backend='cpu')
    oc = fastsar.process_stack(pair, product='change', grid=g, backend=backend)
    assert np.abs(oc['coherence'][c] - rc['coherence'][c]).max() < 0.05 and abs(oc['median'] - rc['median']) < 0.01
    assert np.median(np.abs(oc['image'][c] - rc['image'][c])) < 0.05
    # the stack functions on device arrays: results of the same kind
    kind = {'cuda': 'cupy', 'jax': 'jax'}[backend]
    host = [fastsar.form_cphd(p, grid=g, backend='cpu') for p in pair]
    dev = stack.register([dict(q, image=_xp.device(q['image'], backend)) for q in host])
    cpu = stack.register(host)
    assert _xp.kind(dev[1]['image']) == kind and np.allclose(dev[1]['shift'], cpu[1]['shift'], atol=0.01 * 0.4)
    assert np.linalg.norm(_xp.host(dev[1]['image'])[c] - cpu[1]['image'][c]) < 2e-3 * np.linalg.norm(cpu[1]['image'][c])
    m = stack.mean(dev)
    assert _xp.kind(m['image']) == kind
    assert np.allclose(_xp.host(m['image']), stack.mean(cpu)['image'], rtol=5e-3, atol=1e-3 * float(m['image'].max()))
    assert _xp.kind(stack.coherence(dev[0], dev[1])['image']) == kind
    # a coherent pair where the images live: the same numbers as on the host
    both = stack.register([dict(q, image=_xp.device(q['image'], backend)) for q in host], coherent=True)
    cref = stack.register(host, coherent=True)
    assert np.allclose(both[1]['registration']['shift_px'], cref[1]['registration']['shift_px'], atol=0.01)
    for fn, key in ((stack.interferogram, 'coherence'), (stack.coherent_sum, 'image'), (stack.change, 'allowed')):
        d, h = fn(both[0], both[1]), fn(cref[0], cref[1])
        assert _xp.kind(d['image']) == kind and _xp.kind(d[key]) == kind
        e = np.abs(_xp.host(d[key])[c] - h[key][c])
        assert np.median(e) < 2e-3 * np.abs(h[key][c]).max(), fn.__name__
    oi = fastsar.process_stack(pair, product='interferogram', grid=g, backend=backend)
    ri = fastsar.process_stack(pair, product='interferogram', grid=g, backend='cpu')
    assert isinstance(oi['image'], np.ndarray) and abs(oi['median'] - ri['median']) < 0.01
    assert abs(fastsar.process_stack(pair, product='coherent_sum', grid=g, backend=backend)['gain']['signal']
               - fastsar.process_stack(pair, product='coherent_sum', grid=g, backend='cpu')['gain']['signal']) < 0.05
