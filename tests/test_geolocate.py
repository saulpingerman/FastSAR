"""products.geolocate and geocode_image far from the image plane, on an orbit's geometry (metadata alone, no image formed): any height the
pixel's circle of range and Doppler reaches, sloping and steep surfaces, steps; against closed forms and against sarpy's projection of the SICD."""
import warnings

import numpy as np
import pytest

import fastsar
from fastsar import io, products

LAT, LON, H0 = 19.4, -155.3, 1100.0


def scene(graze=50.0, squint=5.0, n=401, nx=800, ny=600, sp=5.0, r0=700e3, pulses=None):
    """An image's dict as form_cphd returns it: a ground plane at H0, a track of 8 km with an orbit's curvature."""
    o = io.geodetic_to_ecf(LAT, LON, H0)
    la, lo = np.radians(LAT), np.radians(LON)
    R = np.array([[-np.sin(lo), np.cos(lo), 0.0], [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                  [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])
    g, q = np.radians(graze), np.radians(squint)
    u = np.linspace(-4e3, 4e3, n)
    a = np.array([-r0 * np.cos(g) * np.cos(q), -r0 * np.cos(g) * np.sin(q), r0 * np.sin(g)])
    ant = a + np.stack([0.02 * u, u, -u ** 2 / (2 * 6.9e6)], 1)
    e2 = -a * [1, 1, 0] / np.linalg.norm(a[:2])
    e1 = np.cross(e2, [0.0, 0.0, 1.0])
    t = np.linspace(0.0, 8e3 / 7.5e3, n)
    meta = dict(tx=ant, rcv=ant, tx_time=t, R=R, origin=o, srp=o, polarization='VV', collector='T', core_name='T', mode='SPOTLIGHT',
                start='2026-01-01T00:00:00.000000')
    return dict(image=np.ones((nx, ny), np.complex64), origin=-nx / 2 * sp * e1 - ny / 2 * sp * e2, e1=e1, e2=e2, spx=sp, spy=sp, meta=meta,
                band=(9.4e9, 9.9e9), bandwidth=(0.15, 0.15), window=None, mode='spotlight', plane='ground', pulses=pulses or (0, n),
                graze=g, height=0.0)


def lattice(out, k=7):
    nx, ny = out['image'].shape
    return np.meshgrid(np.linspace(0, nx - 1, k), np.linspace(0, ny - 1, k), indexing='ij')


def on_circle(out, i, j, llh):
    """How far points are from the range and the Doppler cone of their pixels (m), by the definition itself."""
    m = out['meta']
    k = len(m['tx']) // 2
    a, v = m['tx'][k], m['tx'][k + 1] - m['tx'][k - 1]
    v = v / np.linalg.norm(v)
    p = out['origin'] + np.asarray(i)[..., None] * out['spx'] * out['e1'] + np.asarray(j)[..., None] * out['spy'] * out['e2']
    x = io.ecf_to_local(io.geodetic_to_ecf(*llh), m)
    return max(np.abs(np.linalg.norm(x - a, axis=-1) - np.linalg.norm(p - a, axis=-1)).max(), np.abs((x - p) @ v).max())


@pytest.mark.parametrize('graze', [20.0, 50.0, 80.0])
def test_any_height(graze):
    """A constant height from 500 m under the plane to 5,000 m over it: the point has the height, its pixel's range and its
    Doppler, all to a millimeter, without a warning. (Ten steps of 100 m ended up to kilometers short.)"""
    out = scene(graze)
    i, j = lattice(out)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        for dh in (-1100.0, -500.0, 300.0, 1500.0, 5000.0):
            g = products.geolocate(out, i, j, height=H0 + dh)
            assert np.abs(g[2] - (H0 + dh)).max() < 2.1e-3, dh
            assert on_circle(out, i, j, g) < 1e-3, dh
            assert np.abs(products.locate(out, *g) - np.stack([i, j], -1)).max() < 1e-3


def plane_dem(out, slope, off):
    """A tilted plane as a height function in closed form, and the plane (point, normal) in the local frame."""
    m = out['meta']
    P, N = np.array([0.0, 0.0, off]), np.array([-slope[0], -slope[1], 1.0]) / np.sqrt(1 + slope[0] ** 2 + slope[1] ** 2)

    def dem(lat, lon):
        x0, x1 = (io.ecf_to_local(io.geodetic_to_ecf(lat, lon, np.full(np.shape(lat), h)), m) for h in (0.0, 1.0))
        up = x1 - x0
        return ((P - x0) @ N) / (up @ N)
    return dem, P, N


@pytest.mark.parametrize('slope, off', [((0.17, 0.0), 300.0), ((-0.5, 0.2), 900.0), ((0.3, 0.9), -700.0), ((-1.0, 0.0), 2500.0)])
def test_a_sloping_surface_in_closed_form(slope, off):
    """A tilted plane under the pixels' circles: the circle meets it where a cos t + b sin t = c, in closed form."""
    out = scene(50.0)
    i, j = lattice(out)
    dem, P, N = plane_dem(out, slope, off)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        g = products.geolocate(out, i, j, height=dem)
    m = out['meta']
    k = len(m['tx']) // 2
    a, v = m['tx'][k], m['tx'][k + 1] - m['tx'][k - 1]
    v = v / np.linalg.norm(v)
    p = out['origin'] + i[..., None] * out['spx'] * out['e1'] + j[..., None] * out['spy'] * out['e2']
    q = a + ((p - a) @ v)[..., None] * v
    r = p - q
    w = np.cross(v, r)
    A, B, D = r @ N, w @ N, (P - q) @ N                       # |r| = |w| = the radius
    t = np.arctan2(B, A)[..., None] + np.arccos(D / np.hypot(A, B))[..., None] * np.array([1.0, -1.0])
    t = np.arctan2(np.sin(t), np.cos(t))
    t = np.take_along_axis(t, np.abs(t).argmin(-1)[..., None], -1)[..., 0]                    # the crossing nearest the pixel
    true = q + np.cos(t)[..., None] * r + np.sin(t)[..., None] * w
    assert np.linalg.norm(io.ecf_to_local(io.geodetic_to_ecf(*g), m) - true, axis=-1).max() < 0.02


def test_what_settled_before_is_the_same():
    """Points within ten steps keep their values: the Newton steps come first, unchanged."""
    out = scene(50.0)
    i, j = lattice(out)
    for h in (H0 + 40.0, lambda la, lo: H0 + 30.0 + 2e3 * (np.asarray(lo) - LON)):
        a, b = products.geolocate(out, i, j, height=h), products.geolocate(out, i, j, height=h, iterations=60)
        assert max(np.abs(np.asarray(u) - v).max() for u, v in zip(a, b)) < 1e-8


def test_a_height_out_of_reach_is_nan_and_says_so():
    out = scene(50.0)
    i, j = lattice(out, 3)
    with pytest.warns(fastsar.FastSARWarning, match='9 of 9 points have no position .*9 where the height given is out of reach') as w:
        g = products.geolocate(out, i, j, height=2e6)
    assert len(w) == 1 and np.all(np.isnan(np.stack(g)))


def test_steps_of_the_surface():
    """A block with vertical walls (a building in a DEM of posts, unbounded slope): each pixel gets a point of the ground or
    of the roof that is on the surface to 2 mm and on its circle, or NaN with a warning that counts them. (Ten steps
    returned points up to the walls' height off.)"""
    out = scene(35.0, nx=160, ny=160, sp=1.0)
    i, j = lattice(out, 41)

    def block(lat, lon):
        x = io.ecf_to_local(io.geodetic_to_ecf(lat, lon, np.full(np.shape(lat), H0)), out['meta'])
        return H0 + np.where((np.abs(x[..., 0]) < 20) & (np.abs(x[..., 1]) < 20), 20.0, 0.0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        g = products.geolocate(out, i, j, height=block)
    ok = np.isfinite(g[0])
    said = [str(v.message) for v in w if issubclass(v.category, fastsar.FastSARWarning)]
    assert len(said) == (0 if ok.all() else 1) and (ok.all() or said[0].startswith(f'geolocate: {(~ok).sum()} of {ok.size} points'))
    assert ok.mean() > 0.97
    assert np.abs(g[2] - block(g[0], g[1]))[ok].max() < 2.1e-3
    assert np.nanmax(np.abs(products.locate(out, *g) - np.stack([i, j], -1))) < 1e-3


def _said(f):
    """f's result and its FastSARWarnings."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        g = f()
    return g, [str(v.message) for v in w if issubclass(v.category, fastsar.FastSARWarning)]


def test_off_the_dem_is_nan_and_counted():
    out = scene(50.0)
    i, j = lattice(out)
    half = lambda la, lo: np.where(np.asarray(lo) < LON, H0 + 700.0, np.nan)
    g, said = _said(lambda: products.geolocate(out, i, j, height=half))
    ok = np.isfinite(g[0])
    assert 0.2 < ok.mean() < 0.8 and np.abs(g[2][ok] - H0 - 700.0).max() < 2.1e-3 and g[1][ok].max() < LON
    assert len(said) == 1 and said[0].startswith(f'geolocate: {(~ok).sum()} of {ok.size} points') and 'the surface has no height' in said[0]


def test_every_nan_point_is_counted_at_a_step_near_the_dems_end():
    """A step whose face some pixels show, on a DEM that ends 2 km on: those pixels are in the warning too."""
    out = scene(35.0, nx=200, ny=200, sp=1.0)
    i, j = lattice(out, 41)

    def dem(lat, lon):
        x = io.ecf_to_local(io.geodetic_to_ecf(lat, lon, np.full(np.shape(lat), H0)), out['meta'])
        h = H0 + np.where(np.abs(x[..., :2]).max(-1) < 30, 30.0, 0.0)
        return np.where(np.abs(x[..., :2]).max(-1) < 2e3, h, np.nan)
    g, said = _said(lambda: products.geolocate(out, i, j, height=dem))
    none = np.isnan(g[0])
    assert 0 < none.sum() < 0.1 * none.size
    assert len(said) == 1 and said[0].startswith(f'geolocate: {none.sum()} of {none.size} points') and 'vertical step' in said[0]


def full_search(out, i, j, dem):
    """Every pixel's circle of range and Doppler looked at in steps of 1.5 m of height, each crossing refined: whether a point of
    the surface shows at the pixel. By the definition, without the library's search."""
    p = out['origin'] + i[..., None] * out['spx'] * out['e1'] + j[..., None] * out['spy'] * out['e2']
    q = out['meta']['tx']
    a, v = q[len(q) // 2], q[len(q) // 2 + 1] - q[len(q) // 2 - 1]
    v = v / np.linalg.norm(v)
    c = a + ((p - a) @ v)[..., None] * v
    u = p - c
    w = np.cross(v, u)
    at = lambda t: c + np.cos(t)[..., None] * u + np.sin(t)[..., None] * w

    def f(t):
        la, lo, h = io.ecf_to_geodetic(io.local_to_ecf(at(t), out['meta']))
        return h - dem(la, lo)
    rho = np.linalg.norm(u, axis=-1)
    found = np.zeros(i.shape, bool)
    for s in np.arange(-450.0, 450.0, 1.5):
        lo, hi = s / rho, (s + 1.5) / rho
        a_, b_ = f(lo), f(hi)
        m = np.sign(a_) * np.sign(b_) <= 0
        if m.any():
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                z = f(mid)
                left = np.sign(z) == np.sign(a_)
                lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
            found |= m & (np.abs(f(0.5 * (lo + hi))) < 2e-3)
    return found


@pytest.mark.parametrize('mask', ['cells of 3 m', 'cells of 25 m', 'cells of 120 m', 'a strip of 12 m', 'a strip of 60 m', 'one post of 12 m in ten'])
def test_no_good_point_is_lost_beside_gaps(mask):
    """A hilly surface known in random cells or in a narrow strip only: every pixel that a full search of its circle finds a ground
    point for has one, on the surface, and the others are NaN. (Isolated patches of 4 m, one in ten, lose 3% of theirs: the
    search looks every 12 m along a circle.)"""
    out = scene(45.0, squint=12.0, nx=90, ny=90, sp=7.0)
    i, j = np.meshgrid(np.arange(90.0), np.arange(90.0), indexing='ij')
    keys = np.random.default_rng(11).random((997, 991))

    def dem(lat, lon):
        x = io.ecf_to_local(io.geodetic_to_ecf(lat, lon, np.full(np.shape(lat), H0)), out['meta'])
        h = H0 + 40.0 * np.sin(x[..., 0] / 90.0) * np.cos(x[..., 1] / 70.0) + 60.0
        if mask.startswith('a strip'):
            known = np.abs(x[..., 0] * 0.8 + x[..., 1] * 0.6 - 40.0) < 0.5 * float(mask.split()[3])
        else:
            c = 12.0 if mask.startswith('one') else float(mask.split()[2])
            k = np.floor(np.nan_to_num(x[..., :2]) / c).astype(int)
            known = keys[k[..., 0] % 997, k[..., 1] % 991] < (0.1 if mask.startswith('one') else 0.5)
        return np.where(known, h, np.nan)
    (la, lo, h), said = _said(lambda: products.geolocate(out, i, j, height=dem))
    ok, want = np.isfinite(la), full_search(out, i, j, dem)
    assert np.abs(h - dem(la, lo))[ok].max() < 2.1e-3
    print(f'{mask}: {want.sum()} of {want.size} pixels have a ground point; lost {(want & ~ok).sum()}, found beyond the full search {(ok & ~want).sum()}')
    assert (want & ~ok).sum() == 0                          # (those found beyond the search, in cells it stepped over, are on the surface too)
    assert len(said) == 1


@pytest.mark.parametrize('graze, squint', [(40.0, 0.0), (45.0, 20.0), (80.0, 10.0), (88.0, 0.0)])
@pytest.mark.parametrize('cover', ['whole', 'the west part', 'voids'])
def test_a_points_answer_is_its_own(graze, squint, cover):
    """A pixel's point on the ground does not depend on the other pixels of the call: all at once, one by one and in another order give the
    same. The ground is up to 1.5 km from the plane, falls 600 m where the DEM ends, and is asked for at places alone, never at NaN.
    (The search looked between the heights that other points of the call had met: up to 46% of the good points were lost.)"""
    out = scene(graze, squint=squint, nx=24, ny=24, sp=60.0)
    i, j = (v.ravel() for v in np.meshgrid(np.arange(24.0), np.arange(24.0), indexing='ij'))

    def dem(lat, lon, cover=cover):
        asked.append(bool(np.isfinite(lat).all() and np.isfinite(lon).all()))
        x = io.ecf_to_local(io.geodetic_to_ecf(lat, lon, np.full(np.shape(lat), H0)), out['meta'])
        h = H0 + 900.0 + 120.0 * np.sin(x[..., 0] / 400.0) * np.cos(x[..., 1] / 300.0) - 600.0 / (1.0 + np.exp(-(x[..., 0] + 150.0) / 60.0))
        known = {'whole': np.ones(h.shape, bool), 'the west part': x[..., 0] < cut,
                 'voids': (np.floor(x[..., 0] / 250.0) + np.floor(x[..., 1] / 250.0)) % 2 == 0}[cover]
        return np.where(known, h, np.nan)
    cut, asked = 0.0, []                                 # the middle of the ground that the image shows: far from it at 80 degrees
    whole = np.stack(products.geolocate(out, i, j, height=lambda la, lo: dem(la, lo, 'whole')))
    cut = float(np.median(io.ecf_to_local(io.geodetic_to_ecf(*whole), out['meta'])[:, 0]))
    get = lambda k: np.stack(_said(lambda: products.geolocate(out, i[k], j[k], height=dem))[0])
    every = np.arange(len(i))
    a = get(every)
    turn = np.random.default_rng(2).permutation(every)
    b = np.empty_like(a)
    b[:, turn] = get(turn)
    few = every[::23]
    c = np.concatenate([get(np.array([k])) for k in few], 1)
    ok = np.isfinite(a[0])
    ecf = lambda q: io.geodetic_to_ecf(*q)
    assert np.array_equal(ok, np.isfinite(b[0])) and np.array_equal(ok[few], np.isfinite(c[0]))
    assert np.linalg.norm(ecf(a[:, ok]) - ecf(b[:, ok]), axis=-1).max() < 0.05
    assert np.linalg.norm(ecf(a[:, few][:, ok[few]]) - ecf(c[:, ok[few]]), axis=-1).max() < 0.05
    print(f'graze {graze:.0f}, squint {squint:.0f}, {cover}: {ok.mean():.2f} of the pixels have a point')
    assert np.abs(a[2, ok] - dem(a[0, ok], a[1, ok])).max() < 2.1e-3 and (ok.all() if cover == 'whole' else 0.2 < ok.mean() < 0.95)
    assert all(asked)                                    # (a function that indexes an array would raise at a NaN place)


@pytest.mark.parametrize('slope', [0.8, 1.0, 1.2])
def test_a_steep_summit_in_a_large_scene(slope):
    """A summit of 600 m over hills in a call over 180 km, all of it known: every point about it is found. (Over so large an area the heights
    are looked up on a coarse lattice, whose highest sample lies far below such a summit: a few points in a thousand were NaN.)"""
    out = scene(45.0, nx=900, ny=900, sp=200.0)
    rng = np.random.default_rng(4)
    lost = 0
    for _ in range(8):
        top = rng.uniform(-3e3, 3e3, 2)

        def dem(lat, lon):
            x = io.ecf_to_local(io.geodetic_to_ecf(lat, lon, np.full(np.shape(lat), H0)), out['meta'])
            hills = 100.0 * np.sin(x[..., 0] / 110.0) * np.cos(x[..., 1] / 90.0)
            return H0 + 300.0 + hills + np.maximum(600.0 - slope * np.hypot(x[..., 0] - top[0], x[..., 1] - top[1]), 0.0)
        la, lo, _ = io.ecf_to_geodetic(io.local_to_ecf(np.array([top[0], top[1], 1000.0]), out['meta']))
        c = products.locate(out, la, lo, H0 + 900.0)
        q = np.linspace(-200.0, 200.0, 41) / 200.0
        a, b = (v.ravel() for v in np.meshgrid(c[0] + q, c[1] + q, indexing='ij'))
        i, j = (v.ravel() for v in np.meshgrid(np.linspace(0, 899, 20), np.linspace(0, 899, 20), indexing='ij'))
        (la, lo, h), _ = _said(lambda: products.geolocate(out, np.r_[i, a], np.r_[j, b], height=dem))
        lost += int(np.isnan(h).sum())
        ok = np.isfinite(h)
        assert np.abs(h - dem(la, lo))[ok].max() < 2.1e-3
    print(f'slope {slope}: {lost} of {8 * len(h)} points lost')
    assert lost == 0


@pytest.mark.needs('rasterio')
@pytest.mark.parametrize('surface', ['1000 m over the plane', 'slope', 'ridge'])
def test_the_map_holds_the_image(surface):
    """geocode_image's map reaches every ground point that the image shows, however far the surface lies from the plane and
    where a ridge inside the image is displaced past its edges. (The map was cut to 68% of the image at 1,000 m.)"""
    from rasterio.warp import transform
    out = scene(35.0, nx=300, ny=300)
    ridge = lambda la, lo: H0 + 900.0 * np.exp(-((np.asarray(lo) - LON) * 1.05e5 / 250.0) ** 2)
    h = {'1000 m over the plane': H0 + 1000.0, 'slope': plane_dem(out, (0.17, 0.1), 400.0)[0], 'ridge': ridge}[surface]
    i, j = lattice(out, 33)
    la, lo, _ = products.geolocate(out, i, j, height=h)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        m = products.geocode_image(out, height=h)
    E, N = (np.array(v) for v in transform('EPSG:4326', m['crs'], lo.ravel().tolist(), la.ravel().tolist()))
    T, (rows, cols) = m['transform'], m['data'].shape
    c, r = (E - T.c) / T.a, (N - T.f) / T.e
    assert min(c.min(), r.min()) > -1.0 and c.max() < cols + 1.0 and r.max() < rows + 1.0
    assert np.isfinite(m['data']).mean() > 0.25


@pytest.mark.needs('sarpy')
def test_against_sarpy(tmp_path):
    """sarpy's projection of the SICD, 500 m under the plane to 5,000 m over it, gives geolocate's points."""
    from sarpy.io.complex.sicd_elements.SICD import SICDType
    from sarpy.geometry import point_projection
    out = scene(50.0)
    sm = products.sicd_meta(out)[0]
    s = SICDType.from_xml_string(sm.to_xml_bytes())
    s.define_coa_projection(override=True)
    nx, ny = out['image'].shape
    i, j = lattice(out, 5)
    rc = np.stack([j.ravel() - ny // 2 + s.ImageData.SCPPixel.Row, -(i.ravel() - nx // 2) + s.ImageData.SCPPixel.Col], -1)
    for flip in (1, -1):                                                    # the SICD's columns run along +-e1
        q = np.stack([rc[:, 0], flip * (i.ravel() - nx // 2) + s.ImageData.SCPPixel.Col], -1)
        x = point_projection.image_to_ground_hae(q, s, hae0=H0)
        g = io.geodetic_to_ecf(*(v.ravel() for v in products.geolocate(out, i, j, height=H0)))
        if np.linalg.norm(x - g, axis=1).max() < 1.0:
            break
    else:
        raise AssertionError('the pixels of the SICD were not matched')
    for h in (H0 - 500.0, H0 + 1000.0, H0 + 5000.0):
        x = point_projection.image_to_ground_hae(q, s, hae0=h, tolerance=1e-5, max_iterations=100)
        g = io.geodetic_to_ecf(*(v.ravel() for v in products.geolocate(out, i, j, height=h)))
        assert np.linalg.norm(x - g, axis=1).max() < 0.02, h


def test_the_aperture_formed_is_the_one_used():
    """An image formed from a part of the pulses (form_cphd(aperture=)): geolocate and locate take that part's center, as the
    SICD written from the same product does."""
    out = scene(pulses=(0, 60))
    i, j = lattice(out)
    sm, _ = products.sicd_meta(out)
    for dh in (0.0, 200.0, -300.0):
        llh = products.geolocate(out, i, j, height=H0 + dh)
        e = io.geodetic_to_ecf(*llh)
        g = io.local_to_ecf(out['origin'] + (i * out['spx'])[..., None] * out['e1'] + (j * out['spy'])[..., None] * out['e2'], out['meta'])
        d = g - sm.GeoData.SCP.ECF.get_array()
        rc = np.stack([d @ u.UVectECF.get_array() / u.SS + float(p) for u, p in
                       ((sm.Grid.Row, sm.ImageData.SCPPixel.Row), (sm.Grid.Col, sm.ImageData.SCPPixel.Col))], -1)
        s = sm.project_image_to_ground(rc.reshape(-1, 2), projection_type='HAE', hae0=H0 + dh).reshape(e.shape)
        assert np.linalg.norm(e - s, axis=-1).max() < 0.01, dh
        np.testing.assert_allclose(products.locate(out, *llh), np.stack([i, j], -1), atol=1e-4)


@pytest.mark.parametrize('graze', [20.0, 50.0, 80.0])
def test_locate_without_a_height_undoes_geolocate(graze):
    """locate(out, lat, lon) takes the image plane's point at that latitude and longitude, whatever the scene's height (1,100 m here) and
    on a slant plane too; a height given is the ellipsoid's, as geolocate returns it. (Through 0.5 the default was a height of 0 m.)"""
    out = scene(graze)
    i, j = lattice(out)
    tilted = dict(out, e2=np.cos(0.7) * out['e2'] + np.sin(0.7) * np.array([0.0, 0.0, 1.0]), plane='slant')    # another plane through e1
    tilted['origin'] = -400 * out['spx'] * out['e1'] - 300 * out['spy'] * tilted['e2']
    for o in (out, tilted):
        lat, lon, h = products.geolocate(o, i, j)
        assert np.abs(products.locate(o, lat, lon) - np.stack([i, j], -1)).max() < 1e-4
        assert np.abs(products.locate(o, lat, lon, height=None) - products.locate(o, lat, lon, h)).max() < 1e-4
        assert products.locate(o, float(lat[2, 3]), float(lon[2, 3])).shape == (2,)
    lat, lon, h = products.geolocate(out, 400.0, 300.0)
    off = (products.locate(out, lat, lon, 0.0) - [400.0, 300.0]) * out['spx']         # the ellipsoid under a scene at 1,100 m
    assert np.hypot(*off) == pytest.approx(H0 * np.tan(np.radians(graze)), rel=0.05)


def test_look_factors():
    """Data multilooked by many looks: the factors given are used; without them, a warning where the shapes leave them open."""
    out = scene(nx=1037, ny=1037, n=101)
    idx = np.broadcast_to(np.arange(1037.0)[:, None], (1037, 1037))
    at = products.geocode_image(out, idx, spacing=40.0)['data']                       # the pixel's own index on the map
    d = products.multilook(np.sqrt(idx), 40, 40)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        got = products.geocode_image(out, d, spacing=40.0, looks=(40, 40))['data']
        few = products.geocode_image(out, products.multilook(np.sqrt(idx), 10, 10), spacing=40.0)['data']
    for g in (got, few):
        ok = np.isfinite(g) & np.isfinite(at)
        assert ok.mean() > 0.5 and np.abs(g - at)[ok].max() < 0.01
    with pytest.warns(fastsar.FastSARWarning, match='looks='):
        off = products.geocode_image(out, d, spacing=40.0)['data']
    assert np.nanmax(np.abs(off - at)) > 10
    for bad in ((41, 40.5), (0, 40), 40, (39, 40), 'ab'):
        with pytest.raises(ValueError, match='looks'):
            products.geocode_image(out, d, spacing=40.0, looks=bad)
