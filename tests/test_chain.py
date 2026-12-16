"""The chain from a CPHD file to products, on a simulated spotlight collection written as CPHD (sim.write_cphd):
form_cphd, the amplitude convention, pixel <-> latitude/longitude both ways (on the plane, at a height, on a DEM),
map-projected GeoTIFFs (UTM and latitude/longitude, with and without the DEM), a SICD round trip whose own
projection is compared with FastSAR's, and form_cphd's autofocus. Needs sarpy; the GeoTIFF checks need rasterio
and the consistency checks sarkit (Python 3.11 or later)."""
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

import fastsar
from fastsar import sim, io, products, quality

pytestmark = pytest.mark.needs('sarpy')

lat0, lon0, h0, heading = 40.7934, -77.8600, 351.0, 30.0
M = np.array([[np.cos(np.radians(heading)), np.sin(np.radians(heading)), 0.0],
              [-np.sin(np.radians(heading)), np.cos(np.radians(heading)), 0.0], [0.0, 0.0, 1.0]])


def dem(lat, lon):
    """The terrain's height above the ellipsoid at (lat, lon)."""
    s = (io.geodetic_to_ecf(lat, lon, h0) - io.geodetic_to_ecf(lat0, lon0, h0)) @ sim.enu_axes(lat0, lon0).T @ M
    return h0 + 0.3 * s[..., 0] + 0.2 * s[..., 1]


def ground_m(lat1, lon1, lat2, lon2):
    """Horizontal distance (m) between nearby points."""
    return np.hypot((lat1 - lat2) * 111132.0, (lon1 - lon2) * 111320.0 * np.cos(np.radians(lat1)))


def peaks(img, ij, spx, spy):
    """Upsampled peak positions [n, 2] and amplitudes near the predicted pixels ij."""
    out = []
    for i0, j0 in np.round(ij).astype(int):
        w = np.abs(img[i0 - 5:i0 + 6, j0 - 5:j0 + 6])
        a, b = np.unravel_index(np.argmax(w), w.shape)
        m = quality.point_target(img, (i0 - 5 + a, j0 - 5 + b), spx, spy, half=16)
        out.append((m['i'], m['j'], m['peak']))
    return np.array(out)


@pytest.fixture(scope='module')
def chain(tmp_path_factory):
    """The collection written as CPHD and formed by form_cphd, with the targets' peaks."""
    tmp = str(tmp_path_factory.mktemp('chain'))
    col = sim.make_collect(res=0.5, scene=100.0, r0=6e3, graze_deg=35.0)
    # targets on a sloped terrain z = 0.3 x + 0.2 y (simulator frame: x across track, y along track)
    xy = np.array([[0.0, 0.0], [12.0, -15.0], [-15.0, 8.0], [10.0, 20.0], [-20.0, -18.0]])
    tg = np.concatenate([xy, (0.3 * xy[:, 0] + 0.2 * xy[:, 1])[:, None]], 1)
    truth = io.ecf_to_geodetic(sim.to_ecf(tg, lat0, lon0, h0, heading))
    S = sim.simulate_brute(col, tg, np.ones(len(tg))).astype(np.complex64)
    path = os.path.join(tmp, 'sim.cphd')
    sim.write_cphd(path, col, S, lat0, lon0, h0, heading=heading)
    t0 = time.perf_counter()
    out = fastsar.form_cphd(path, backend='cpu', spacing=0.4, height=h0)
    img = out['image']
    print(f'{col.Np} pulses, {col.K} samples; form_cphd: {out["mode"]}, image {img.shape}, '
          f'{time.perf_counter() - t0:.1f} s')
    pk = peaks(img, products.locate(out, *truth), out['spx'], out['spy'])
    ij = products.locate(out, *truth)
    g = products.geolocate(out, pk[:, 0], pk[:, 1], height=truth[2])
    lay = products.geolocate(out, pk[:, 0], pk[:, 1])               # on the image plane (at h0)
    return SimpleNamespace(tmp=tmp, col=col, tg=tg, truth=truth, S=S, path=path, out=out, img=img, pk=pk, ij=ij, g=g,
                           lay=lay)


def test_amplitude(chain):
    """A unit point on the grid plane peaks at the sum of the window (Taylor windows of mean 1: Np K)."""
    pk, col = chain.pk, chain.col
    print(f'peak of the unit target at the center / (Np K): {pk[0, 2] / (col.Np * col.K):.4f}')
    assert abs(pk[0, 2] / (col.Np * col.K) - 1) < 0.01


def test_geolocation(chain):
    """Where the targets appear (locate, terrain heights) and where their peaks map back to (geolocate at their
    heights)."""
    out, pk, ij, g, truth, lay = chain.out, chain.pk, chain.ij, chain.g, chain.truth, chain.lay
    d_img = np.hypot((pk[:, 0] - ij[:, 0]) * out['spx'], (pk[:, 1] - ij[:, 1]) * out['spy'])
    d_geo = ground_m(g[0], g[1], truth[0], truth[1])
    g_dem = products.geolocate(out, pk[:, 0], pk[:, 1], height=dem)
    d_dem = np.sqrt(ground_m(g_dem[0], g_dem[1], truth[0], truth[1]) ** 2 + (g_dem[2] - truth[2]) ** 2)
    print('target heights above the plane (m):', np.round(truth[2] - h0, 1).tolist())
    print(f'peaks vs locate: {d_img.max() * 100:.2f} cm; geolocated peaks vs truth: at the true heights '
          f'{d_geo.max() * 100:.2f} cm, on the DEM {d_dem.max() * 100:.2f} cm; on the plane (no terrain correction) '
          f'up to {ground_m(lay[0], lay[1], truth[0], truth[1]).max():.1f} m')
    assert d_img.max() < 0.03 and d_geo.max() < 0.03 and d_dem.max() < 0.03


def test_round_trips(chain):
    """Round trips over the whole image: pixel -> ground -> pixel."""
    out, img = chain.out, chain.img
    I, J = np.meshgrid(np.linspace(-0.5, img.shape[0] - 0.5, 9), np.linspace(-0.5, img.shape[1] - 0.5, 9), indexing='ij')
    worst = 0.0
    for h in (None, h0, h0 + 40.0, dem):
        gg = products.geolocate(out, I, J, height=h)
        back = products.locate(out, *gg)
        worst = max(worst, np.abs(back[..., 0] - I).max(), np.abs(back[..., 1] - J).max())
    print(f'pixel -> latitude, longitude, height -> pixel: {worst:.1e} pixels')
    assert worst < 1e-4


@pytest.mark.needs('rasterio')
def test_geotiff(chain):
    import rasterio
    from rasterio.warp import transform as warp
    tmp, out, img, truth, lay, pk = chain.tmp, chain.out, chain.img, chain.truth, chain.lay, chain.pk
    amp = np.abs(img)
    I, J = np.meshgrid(np.arange(img.shape[0]), np.arange(img.shape[1]), indexing='ij')
    for crs, h in (('utm', dem), ('EPSG:4326', dem), ('utm', None)):
        f = os.path.join(tmp, 'map.tif')
        # the pixel coordinates i + 1j j, geocoded (bilinear interpolation keeps them exact): at each target's map
        # position the map must hold the pixel the target appears at
        products.write_geotiff(f, **products.geocode_image(out, I + 1j * J, crs=None if crs == 'utm' else crs, height=h))
        with rasterio.open(f) as src:
            A, tr, c = src.read(1), src.transform, src.crs
        x, y = warp('EPSG:4326', c, truth[1], truth[0])
        cr = np.array([~tr * p for p in zip(x, y)])                    # fractional (col, row) of pixel corners
        v = products.sample(A, cr[:, ::-1] - 0.5)
        ij_h = products.locate(out, truth[0], truth[1], truth[2] if h is not None else h0)
        d_map = np.abs(np.stack([v.real, v.imag], 1) - ij_h).max()
        # each target's brightest map pixel of the amplitude, refined by a parabola in each direction, against its
        # true position (DEM) or, without the DEM, the point at the map's height that has its range and Doppler
        exp = truth if h is not None else lay
        x, y = warp('EPSG:4326', c, exp[1], exp[0])
        cr = np.array([~tr * p for p in zip(x, y)])
        products.write_geotiff(f, **products.geocode_image(out, amp, crs=None if crs == 'utm' else crs, height=h))
        with rasterio.open(f) as src:
            A = src.read(1)
        errs = []
        for (cc, r), la, lo in zip(cr.astype(int), exp[0], exp[1]):
            w = np.nan_to_num(A[r - 4:r + 5, cc - 4:cc + 5])
            a_, b_ = np.unravel_index(np.argmax(w), w.shape)
            r, cc = r - 4 + a_, cc - 4 + b_
            par = lambda y0, y1, y2: 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
            x1, y1 = tr * (cc + 0.5 + par(*A[r, cc - 1:cc + 2]), r + 0.5 + par(*A[r - 1:r + 2, cc]))
            lo1, la1 = warp(c, 'EPSG:4326', [x1], [y1])
            errs.append(ground_m(la1[0], lo1[0], la, lo))
        errs = np.array(errs)
        pix = abs(tr.a) * (111320.0 * np.cos(np.radians(lat0)) if c.is_geographic else 1.0)
        print(f'GeoTIFF {str(c):10s} {A.shape[1]} x {A.shape[0]}, {pix:.2f} m pixels, '
              f'{"DEM" if h is not None else "no DEM"}: pixel coordinates at the targets {d_map:.1e} pixels from '
              f'locate; amplitude peaks from the {"true" if h is not None else "laid-over"} positions '
              + ', '.join(f'{e:.2f}' for e in errs) + ' m')
        assert d_map < 1e-3 and errs.max() < 0.5 * max(out['spx'], out['spy']), (d_map, errs)
    # the terrain as a DEM GeoTIFF (2 m posts in latitude and longitude, heights 20 m below the ellipsoid's), read back
    d = 2.0 / 111132.0
    la_, lo_ = lat0 + 0.0012 - d * (np.arange(120) + 0.5), lon0 - 0.0016 + d * (np.arange(120) + 0.5)
    f = os.path.join(tmp, 'dem.tif')
    products.write_geotiff(f, dem(*np.meshgrid(la_, lo_, indexing='ij')) - 20.0, (d, 0.0, lon0 - 0.0016, 0.0, -d, lat0 + 0.0012))
    g_tif = products.geolocate(out, pk[:, 0], pk[:, 1], height=products.read_dem(f, offset=20.0))
    d_tif = np.sqrt(ground_m(g_tif[0], g_tif[1], truth[0], truth[1]) ** 2 + (g_tif[2] - truth[2]) ** 2)
    print(f'geolocated peaks on the DEM read from a GeoTIFF: {d_tif.max() * 100:.2f} cm from the truth')
    assert d_tif.max() < 0.03
    # complex GeoTIFF (nearest pixel: phases unchanged), and multilooked data
    geo = products.geocode_image(out, img, height=dem, order=0)
    products.write_geotiff(os.path.join(tmp, 'slc.tif'), **geo)
    with rasterio.open(os.path.join(tmp, 'slc.tif')) as src:
        B = src.read(1)
    ok = np.isfinite(geo['data'])
    assert B.dtype == np.complex64 and np.array_equal(B[ok], geo['data'][ok].astype(np.complex64))
    assert np.isin(B[ok], img).all()
    ml = products.geocode_image(out, products.multilook(img, 2, 2), height=dem)
    print(f'complex GeoTIFF: {ok.sum()} pixels, every one a pixel of the image; multilooked 2 x 2: {ml["data"].shape}')


@pytest.fixture(scope='module')
def sicd_path(chain):
    f = os.path.join(chain.tmp, 'out.nitf')
    products.write_sicd(f, chain.out)
    return f


def test_sicd(chain, sicd_path):
    """SICD: pixels kept, and its own projection model (sarpy) agrees with locate and geolocate."""
    from sarpy.io.complex.converter import open_complex
    img, pk, ij, g, truth, tg = chain.img, chain.pk, chain.ij, chain.g, chain.truth, chain.tg
    f = sicd_path
    rd = open_complex(f)
    sm, data = rd.sicd_meta, rd[:, :]
    flip = int(sm.ImageData.SCPPixel.Row) != img.shape[1] // 2
    assert np.array_equal(data, (img.T[::-1] if flip else img.T))
    rc = lambda i, j: np.stack([(img.shape[1] - 1 - j) if flip else j, i], -1)
    e_sicd = np.array([sm.project_image_to_ground(rc(i, j)[None], projection_type='HAE', hae0=h)[0]
                       for i, j, h in zip(pk[:, 0], pk[:, 1], truth[2])])
    d_sicd = np.linalg.norm(e_sicd - io.geodetic_to_ecf(*g), axis=1)
    d_true = np.linalg.norm(e_sicd - sim.to_ecf(tg, lat0, lon0, h0, heading), axis=1)
    back = np.array([sm.project_ground_to_image(io.geodetic_to_ecf(la, lo, h)[None], tolerance=1e-5)[0][0]
                     for la, lo, h in zip(*truth)])
    d_back = np.abs(back - rc(ij[:, 0], ij[:, 1])).max()
    print(f'SICD ({sm.ImageData.NumRows} x {sm.ImageData.NumCols}, rows {"along -e2" if flip else "along e2"}): pixels '
          f'identical; sarpy projection of the target peaks vs geolocate {d_sicd.max() * 1000:.3f} mm, vs truth '
          f'{d_true.max() * 100:.2f} cm; ground to image vs locate {d_back:.1e} pixels')
    assert d_sicd.max() < 0.01 and d_true.max() < 0.03 and d_back < 1e-3
    f2 = os.path.join(chain.tmp, 'again.nitf')
    products.write_sicd(f2, data, f, transpose=False)                 # the template path: that SICD's metadata
    assert np.array_equal(open_complex(f2)[:, :], data)


def test_sicd_input(chain, sicd_path):
    """read_cphd and form_cphd with the SICD: the grid is the SICD's (the spacings of the image that wrote it, its
    pixel count), the targets' peaks land where locate puts them on it, sicd_points agrees with the grid, and a
    SICD whose grid is not a plane is refused."""
    from sarpy.io.complex.converter import open_complex
    out0, truth = chain.out, chain.truth
    c, meta = io.read_cphd(chain.path, sicd=sicd_path, meta=True)
    assert sorted(set(c) & {'nx', 'ny', 'spx', 'spy', 'e1', 'e2'}) == ['e1', 'e2', 'nx', 'ny', 'spx', 'spy']
    assert c['nx'] * c['ny'] == out0['image'].size
    assert abs(c['spx'] - out0['spx']) < 1e-9 and abs(c['spy'] - out0['spy']) < 1e-9
    assert abs(abs(c['e1'] @ c['e2'])) < 1e-9 and meta['sicd_transpose'] in (True, False)
    out = fastsar.form_cphd(chain.path, sicd=sicd_path, backend='cpu')     # the SICD's footprint at form_cphd's spacing
    for k, n in ((0, 'nx'), (1, 'ny')):
        ext_out = (out['image'].shape[k] - 1) * out['spx' if k == 0 else 'spy']
        ext_sicd = (c[n] - 1) * c['spx' if k == 0 else 'spy']
        assert abs(ext_out - ext_sicd) < 0.05 * ext_sicd + 2 * out['spx'], (k, ext_out, ext_sicd)
    ij = products.locate(out, *truth)
    pk = peaks(out['image'], ij, out['spx'], out['spy'])
    d = np.hypot(pk[:, 0] - ij[:, 0], pk[:, 1] - ij[:, 1]).max()
    print(f'SICD grid: {c["nx"]} x {c["ny"]} at {c["spx"]:.3f} x {c["spy"]:.3f} m, transposed {meta["sicd_transpose"]}; '
          f'form_cphd on its footprint {out["image"].shape} at {out["spx"]:.3f} x {out["spy"]:.3f} m; peaks vs locate {d:.3f} pixels')
    assert d < 0.1
    # sicd_points: the SICD's own projection of its pixels against the grid read_cphd built from it
    sm = open_complex(sicd_path).sicd_meta
    rows, cols = np.array([0, sm.ImageData.NumRows - 1]), np.array([0, sm.ImageData.NumCols - 1])
    pts = io.sicd_points(sm, rows, cols, meta)
    assert pts.shape == (2, 3) and np.isfinite(pts).all()
    span = np.linalg.norm(pts[1] - pts[0])
    expect = np.hypot((c['nx'] - 1) * c['spx'], (c['ny'] - 1) * c['spy'])
    assert abs(span - expect) < 0.05 * expect, (span, expect)
    # a grid that is not a plane (write_sicd always writes PLANE, so the file is written with sarpy directly)
    from sarpy.io.complex.sicd import SICDWriter
    sm.Grid.Type = 'RGZERO'
    f3 = os.path.join(chain.tmp, 'rgzero.nitf')
    with SICDWriter(f3, sm, check_existence=False) as w:
        w.write_chip(open_complex(sicd_path)[:, :])
    assert open_complex(f3).sicd_meta.Grid.Type == 'RGZERO'
    with pytest.raises(ValueError, match='not a plane'):
        io.read_cphd(chain.path, sicd=f3)


def test_sarkit_consistency(chain, sicd_path, need):
    if sys.version_info < (3, 11):
        pytest.skip('sarkit needs Python 3.11 or later')
    skv = need('sarkit.verification')
    for name, kind, fn in (('simulated CPHD', skv.CphdConsistency, chain.path), ('SICD', skv.SicdConsistency, sicd_path)):
        with open(fn, 'rb') as fh:
            con = kind.from_file(fh)
        con.check()
        fail = con.failures(omit_passed_sub=True)
        err = sorted(k for k, v in fail.items() if any(d['severity'] == 'Error' for d in v['details']))
        warn = sorted(set(fail) - set(err))
        print(f'sarkit consistency of the {name}: {len(err)} errors' + (f', warnings {warn}' if warn else ''))
        assert not err, err


def test_autofocus(chain):
    """A phase error per pulse, written into the CPHD, and removed by form_cphd(autofocus=True)."""
    col, S, out, pk, ij = chain.col, chain.S, chain.out, chain.pk, chain.ij
    t = np.linspace(-1, 1, col.Np)
    err = 6 * t ** 2 + 2 * t ** 3
    path2 = os.path.join(chain.tmp, 'blur.cphd')
    sim.write_cphd(path2, col, S * np.exp(1j * err)[:, None].astype(np.complex64), lat0, lon0, h0, heading=heading)
    blur = fastsar.form_cphd(path2, backend='cpu', spacing=0.4, height=h0)['image']
    t0 = time.perf_counter()
    af = fastsar.form_cphd(path2, backend='cpu', spacing=0.4, height=h0, autofocus=True)
    ib, ia = (peaks(x, ij, out['spx'], out['spy'])[:, 2] / pk[:, 2] for x in (blur, af['image']))
    res = fastsar.autofocus._detrend(af['phase_error'] - err, np.arange(col.Np, dtype=float))
    print(f'autofocus ({time.perf_counter() - t0:.1f} s): peak / focused peak {ib.min():.2f} before, {ia.min():.3f} after; '
          f'residual phase error {res.std():.3f} rad rms')
    assert ia.min() > 0.97 and res.std() < 0.1


def test_moving_beam(chain):
    """A moving beam (stripmap: the scene reference point follows the antenna), formed as a mosaic: geolocation
    holds, since for a straight track the range-Doppler circle does not depend on the reference pulse."""
    col = chain.col
    C = 299792458.0
    srp = np.zeros_like(col.ant)
    srp[:, 1] = col.ant[:, 1]
    tg2 = np.array([[0.0, 0.0, 0.0], [12.0, -15.0, 5.0], [-15.0, 18.0, -5.0], [10.0, 10.0, 0.0]])
    dr = np.linalg.norm(tg2[None] - col.ant[:, None], axis=-1) - np.linalg.norm(srp - col.ant, axis=1)[:, None]
    S2 = np.exp(-4j * np.pi / C * col.freqs[None, :, None] * dr[:, None, :]).sum(-1).astype(np.complex64)
    path3 = os.path.join(chain.tmp, 'strip.cphd')
    sim.write_cphd(path3, col, S2, lat0, lon0, h0, heading=heading, srp=srp)
    st = fastsar.form_cphd(path3, backend='cpu', spacing=0.4, height=h0, extent=(80.0, 80.0))
    truth2 = io.ecf_to_geodetic(sim.to_ecf(tg2, lat0, lon0, h0, heading))
    pk2 = peaks(st['image'], products.locate(st, *truth2), st['spx'], st['spy'])
    g2 = products.geolocate(st, pk2[:, 0], pk2[:, 1], height=truth2[2])
    d2 = ground_m(g2[0], g2[1], truth2[0], truth2[1])
    print(f'moving beam ({st["mode"]}, {st["image"].shape}): geolocated peaks vs truth {d2.max() * 100:.2f} cm')
    assert st['mode'] == 'moving' and d2.max() < 0.03


@pytest.mark.needs('rasterio')
def test_steep_terrain(chain):
    """A DEM with a cliff steeper than the radar's line of sight (layover) and a pit: every pixel geolocates to a finite
    point that maps back to it, and the map extent of geocode_image is finite."""
    out = chain.out

    def cliff(lat, lon):
        s = (io.geodetic_to_ecf(lat, lon, h0) - io.geodetic_to_ecf(lat0, lon0, h0)) @ sim.enu_axes(lat0, lon0).T @ M
        return h0 + 30.0 * np.tanh(s[..., 0] / 2.0) - 40.0 * np.exp(-((s[..., 0] - 20) ** 2 + s[..., 1] ** 2) / 15.0 ** 2)
    n0, n1 = out['image'].shape
    I, J = np.meshgrid(np.linspace(-0.5, n0 - 0.5, 41), np.linspace(-0.5, n1 - 0.5, 41), indexing='ij')
    g = products.geolocate(out, I, J, height=cliff)
    back = products.locate(out, *g)
    err = np.hypot(back[..., 0] - I, back[..., 1] - J)
    print(f'steep terrain: {np.isfinite(g[0]).mean() * 100:.0f} % finite, round trip worst {np.nanmax(err):.2e} pixels')
    assert np.all(np.isfinite(np.stack(g))) and np.nanmax(err) < 1e-2
    geo = products.geocode_image(out, height=cliff)
    assert geo['data'].shape[0] > 0 and np.isfinite(geo['data']).any()


def test_troposphere(chain):
    """A two-way troposphere delay of 10 ns in the data and in TDTropoSRP: form_cphd removes it by default, so the
    targets stay where they are; with troposphere=False they appear c td / 2 farther in slant range."""
    col, td = chain.col, 10e-9
    f = col.fmin + col.df * np.arange(col.K)
    S = (chain.S * np.exp(-2j * np.pi * f * td)[None, :]).astype(np.complex64)
    path = os.path.join(chain.tmp, 'tropo.cphd')
    sim.write_cphd(path, col, S, lat0, lon0, h0, heading=heading, tropo=td)
    shift = []
    for tro in ('auto', False):
        out = fastsar.form_cphd(path, backend='cpu', spacing=0.4, height=h0, troposphere=tro)
        ij = products.locate(out, *chain.truth)
        pk = peaks(out['image'], ij, out['spx'], out['spy'])
        g = products.geolocate(out, pk[:, 0], pk[:, 1], height=chain.truth[2])
        shift.append(ground_m(g[0], g[1], chain.truth[0], chain.truth[1]))
        if tro == 'auto':
            assert any('troposphere' in n for n in out['notes'])
    expect = 0.5 * 299792458.0 * td / np.cos(np.radians(35.0))      # ground range at the 35 degree grazing angle
    print(f'troposphere 10 ns: removed {shift[0].max() * 100:.2f} cm from the truth; kept {shift[1].min():.3f} to '
          f'{shift[1].max():.3f} m (expected about {expect:.3f} m)')
    assert shift[0].max() < 0.03 and np.all(np.abs(shift[1] / expect - 1) < 0.1)


def test_troposphere_model(chain):
    """A file with the delay in the data but TDTropoSRP zero (ICEYE's files): troposphere='model' removes a
    standard-atmosphere delay, which leaves the targets within a few centimeters of the truth for the hydrostatic
    zenith delay of the scene's height; the default leaves them c td / 2 farther in slant range, and the note says what was applied."""
    col = chain.col
    graze = np.radians(35.0)
    zenith = 2.213                                                   # m, one way: the hydrostatic delay at 351 m (972 hPa)
    td = 2 * zenith / np.sin(graze) / 299792458.0                    # two-way, elevation = grazing angle on flat ground
    f = col.fmin + col.df * np.arange(col.K)
    S = (chain.S * np.exp(-2j * np.pi * f * td)[None, :]).astype(np.complex64)
    path = os.path.join(chain.tmp, 'tropo0.cphd')
    sim.write_cphd(path, col, S, lat0, lon0, h0, heading=heading, tropo=0.0)
    shift = {}
    for tro in ('model', 'auto'):
        out = fastsar.form_cphd(path, backend='cpu', spacing=0.4, height=h0, troposphere=tro)
        ij = products.locate(out, *chain.truth)
        pk = peaks(out['image'], ij, out['spx'], out['spy'])
        g = products.geolocate(out, pk[:, 0], pk[:, 1], height=chain.truth[2])
        shift[tro] = ground_m(g[0], g[1], chain.truth[0], chain.truth[1])
        if tro == 'model':
            assert any('modeled troposphere' in n for n in out['notes']), out['notes']
    expect = 0.5 * 299792458.0 * td / np.cos(graze)
    print(f"troposphere model: {shift['model'].max() * 100:.1f} cm from the truth with the model; {shift['auto'].min():.2f} to "
          f"{shift['auto'].max():.2f} m without (expected about {expect:.2f} m)")
    assert shift['model'].max() < 0.05 and np.all(np.abs(shift['auto'] / expect - 1) < 0.1)
    with pytest.raises(ValueError, match='troposphere'):
        io.read_cphd(path, troposphere='yes')


def test_troposphere_delay_values():
    """Sea level, zenith: one way about 2.3 m; at 30 degrees of elevation twice that; height lowers it."""
    srp = io.geodetic_to_ecf(np.array([45.0, 45.0, 45.0]), np.array([10.0, 10.0, 10.0]), np.array([0.0, 0.0, 3000.0]))
    up = srp / np.linalg.norm(srp, axis=1, keepdims=True)
    east = np.array([-np.sin(np.radians(10.0)), np.cos(np.radians(10.0)), 0.0])
    pos = np.stack([srp[0] + 600e3 * up[0], srp[1] + 600e3 * (np.sin(np.radians(30.0)) * up[1] + np.cos(np.radians(30.0)) * east),
                    srp[2] + 600e3 * up[2]])
    td = io.troposphere_delay(pos, pos, srp) * 299792458.0 / 2          # one way, m
    print('troposphere delay (one way, m): zenith at sea level %.3f, 30 degrees elevation %.3f, zenith at 3 km %.3f' % tuple(td))
    assert abs(td[0] - 2.3) < 0.05 and abs(td[1] / td[0] - 2.0) < 0.03 and 1.5 < td[2] < 1.8
