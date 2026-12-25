"""Every Python block of README.md and docs/*.md, run as a reader would type it, on small simulated files.

The blocks of a page run in order in one namespace (numpy as np and fastsar imported first), in a temporary
directory that holds a copy of every file tests/docs_data.py writes under the names the docs use (scene_CPHD.cphd,
scene_SICD.nitf, dem.tif, a_CPHD.cphd, ...). Every block runs on the CPU: `backend='cuda'` and `backend='tpu'` are
read as `backend='cpu'`. A deprecation warning of FastSAR's is an error, so the docs keep to the current API.

Where a page's prose assumes names its blocks do not define (two images img1 and img2, a pixel i, j), or a block
names data no small file stands in for (a Sentinel-1 .SAFE product with ESA's auxiliary files), the line before
the block is an HTML comment, invisible on GitHub, that names a stand-in of STANDINS below:

    <!-- snippet: two-images -->

The stand-in's code runs first in the page's namespace, and its replacements are applied to the block's text.
Nothing is skipped: test_every_block_is_accounted_for fails on a marker that names no stand-in, and on a page
whose blocks this module does not run.

    pytest tests/test_docs.py -s          # prints each block's place and time
"""
import glob
import os
import re
import shutil
import sys
import time
import warnings

import numpy as np
import pytest

import fastsar

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import docs_data  # noqa: E402

pytestmark = pytest.mark.needs('finufft', 'rasterio')

PAGES = ['README.md'] + sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, 'docs', '*.md')))
EVERY_BLOCK = [('backend=\'cuda\'', 'backend=\'cpu\''), ('backend=\'tpu\'', 'backend=\'cpu\'')]

# name: (what stands in for what, code run before the block, [(text in the block, replacement)])
STANDINS = {
    'sicd-pixels': ('a 64 by 64 block of the SICD\'s pixels', 'rows, cols = np.mgrid[100:164, 100:164]', []),
    'two-images': ('two images of one grid (img1, img2) and three polarizations (hh, hv, vv), from the image formed',
                   "img1 = out['image']\n"
                   "img2 = img1 * np.exp(0.3j) + 0.1 * np.abs(img1).mean() * np.ones_like(img1)\n"
                   "hh, hv, vv = img1, 0.2 * img2, img2", []),
    'pixel': ('a pixel of the image and the docs\' geoid height', 'i, j = 120, 90\ngeoid = 22.4', []),
    'pixel-block': ('a 64 by 64 block of pixels of the small image', '',
                    [('np.arange(4000, 4512)', 'np.arange(100, 164)'),
                     ('np.arange(6000, 6512)', 'np.arange(80, 144)')]),
    'straight-track': ("a straight track and a 256-line grid of focus_stripmap's", (
        "from fastsar import patches\nant = patches.straight_track(p)\n"
        "origin, nx, ny = (x[len(x) // 2 - 128], r[0], 0.0), 256, len(r)\n"
        "spx, spy, e1, e2 = x[1] - x[0], r[1] - r[0], (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)"), []),
    'sentinel1': ('one IW2 burst of a Level-0 look-alike for the .SAFE product, no orbit file (the packets\' own '
                  'positions), no auxiliary files (an uncalibrated image), a coarser grid', (
                      "safe = 's1z-iw-raw-s-vv-sim.dat'\n"
                      "poeorb = cal = ins = pp1 = None\n"
                      "tiles = ['dem.tif']"),
                  [("'S1A_IW_RAW__0SDV_....SAFE'", 'safe'), ("'S1A_OPER_AUX_POEORB_....EOF'", 'poeorb'),
                   ('spacing=(10.0, 5.0)', 'spacing=(20.0, 10.0)')]),
    'ground-grid': ('a 300 m grid in place of 2 km, over the 100 m scene', '',
                    [('extent=2000.0', 'extent=300.0')]),
    'umbra': ("the docs' simulated spotlight and its SICD for the Umbra files getting-started.md downloads", '',
              [("'umbra_CPHD.cphd'", "'scene_CPHD.cphd'"), ("'umbra_SICD.nitf'", "'scene_SICD.nitf'")]),
    'former': ('an ImageFormer of the scene\'s collection', "col = fastsar.io.read_cphd('scene_CPHD.cphd', "
               "sicd='scene_SICD.nitf')", []),
    'palsar': ('small look-alikes of an FBD and a WB1 level 1.0 product', (
        "from fastsar import sim\n"
        "o = np.zeros((1, 3))\n"
        "sim.write_palsar('fbd', sim.make_collect(res=0.5, scene=60.0, r0=20e3), o, np.ones(1), 35.0, -118.0, 700.0)\n"
        "sim.write_palsar_scansar('wb1', o, np.ones(1), 35.0, -118.0, 700.0, cycles=2)"),
               # (on the CPU: the FBD look-alike is a short cut of a wide band, which the cuda kernel's tables do not hold)
               [("'ALPSRP241880680-L1.0'", "'fbd', backend='cpu'"), ("'ALPSRS210882900-L1.0'", "'wb1', backend='cpu'")]),
    'uneven-orbit': ('range-compressed echoes, antenna positions and measured pulse times of a collection whose pulse '
                     'interval changes partway', "from docs_data import uneven_orbit\n"
                     "echoes, p, ant, meta, _ = uneven_orbit()", []),
    'orbit': ('range-compressed echoes of the airborne simulation and its track in 3-D, at 3 km above the scene',
              "from fastsar import stripmap as sm\np = sm.make_params(swath=300.0)\n"
              "echoes = sm.range_compress(sm.simulate(p, [[0.0, p.r0], [5.0, p.r0 + 60.0]]), p, rwin='taylor')\n"
              "ant = np.stack([p.v * p.eta, np.full(p.na, -4000.0), np.full(p.na, 3000.0)], 1)\n"
              "rows, cols = np.arange(500, 532), np.arange(100, 132)", []),
}


def blocks(page):
    """[(line, stand-in name or None, code)] of the page's ```python blocks."""
    text = open(os.path.join(ROOT, page)).read()
    out = []
    for m in re.finditer(r'^```python\n(.*?)^```', text, re.S | re.M):
        before = text[:m.start()].rstrip('\n').rsplit('\n', 1)[-1].strip()
        mark = re.fullmatch(r'<!--\s*snippet:\s*([\w-]+)\s*-->', before)
        out.append((text[:m.start()].count('\n') + 1, mark.group(1) if mark else None, m.group(1)))
    return out


ALL = {page: blocks(page) for page in PAGES}
RUN = [page for page in PAGES if ALL[page]]


@pytest.fixture(scope='module')
def files(tmp_path_factory):
    t = time.perf_counter()
    p = docs_data.write(str(tmp_path_factory.mktemp('docs_data')))
    print(f'\n  docs_data: {len(p)} files in {time.perf_counter() - t:.1f} s')
    return p


def test_every_block_is_accounted_for():
    """Each marker names a stand-in, each stand-in's replacements find their text, and every page with a block is
    run below."""
    n = 0
    for page, bl in ALL.items():
        for line, name, code in bl:
            n += 1
            if name is not None:
                assert name in STANDINS, f'{page}:{line}: no stand-in named {name!r} (tests/test_docs.py STANDINS)'
                for old, _ in STANDINS[name][2]:
                    assert old in code, f'{page}:{line}: stand-in {name!r} replaces {old!r}, which the block lacks'
    unused = set(STANDINS) - {name for bl in ALL.values() for _, name, _ in bl}
    if os.path.isdir(os.path.join(ROOT, 'docs')):          # (a source distribution holds no docs/)
        assert not unused, f'stand-ins no block names: {sorted(unused)}'
    print(f'\n  {n} Python blocks on {len(RUN)} pages: ' + ', '.join(f'{p} {len(ALL[p])}' for p in RUN))
    assert n > 0 and set(RUN) == {p for p in PAGES if ALL[p]}


@pytest.mark.parametrize('page', RUN)
def test_page(page, files, tmp_path, monkeypatch, jax_cpu):
    """The page's blocks in order, in one namespace, in a directory of the simulated files."""
    for name, path in files.items():
        shutil.copy(path, tmp_path / name)
    monkeypatch.chdir(tmp_path)
    ns = {'__name__': '__docs__', 'np': np, 'fastsar': fastsar}
    dep = getattr(fastsar, 'FastSARDeprecationWarning', None)
    for line, name, code in ALL[page]:
        where = f'{page}:{line}'
        for old, new in EVERY_BLOCK:
            code = code.replace(old, new)
        if name is not None:
            why, setup, repl = STANDINS[name]
            for old, new in repl:
                code = code.replace(old, new)
            exec(compile(setup, f'{where} (stand-in {name})', 'exec'), ns)
        t = time.perf_counter()
        with warnings.catch_warnings():
            if dep is not None:
                warnings.simplefilter('error', dep)
            try:
                exec(compile(code, where, 'exec'), ns)
            except Exception as e:
                raise AssertionError(f'{where}' + (f' (stand-in {name}: {STANDINS[name][0]})' if name else '') +
                                     f': {type(e).__name__}: {e}\n{code}') from e
        print(f'\n  {where}' + (f' [{name}]' if name else '') + f': {time.perf_counter() - t:.1f} s', end='')


def test_umbra_image_lands_on_the_vendors_pixels(tmp_path, monkeypatch):
    """getting-started.md's call and examples/form_umbra.py on a file that states a troposphere delay which its vendor's image keeps, as
    Umbra's do: the image lies on the vendor's pixels. (Both removed the delay: 3.6 m of slant range here, an image that matches nowhere.)"""
    import subprocess
    from fastsar import sim
    pytest.importorskip('finufft')
    rng, tropo = np.random.default_rng(3), 24e-9
    enu, amp = docs_data._targets(rng)
    col = sim.make_collect(res=docs_data.RES, scene=docs_data.SCENE, r0=6e3, graze_deg=35.0)
    S = sim.simulate(col, enu, amp) * np.exp(-2j * np.pi * tropo * (col.fmin + col.df * np.arange(col.K)))
    monkeypatch.chdir(tmp_path)
    sim.write_cphd('umbra_CPHD.cphd', col, S.astype(np.complex64), docs_data.LAT, docs_data.LON, height=docs_data.H0, scene=90.0, tropo=tropo)
    fastsar.process_cphd('umbra_CPHD.cphd', 'umbra_SICD.nitf', plane='slant', autofocus=False, troposphere=False, backend='cpu')
    vendor = np.abs(fastsar.io.read_sicd('umbra_SICD.nitf')[0]).astype(np.float64)
    code, = [c for _, name, c in ALL[os.path.join('docs', 'getting-started.md')] if name == 'umbra']
    ns = dict(fastsar=fastsar)
    exec(compile(code.splitlines()[-1], 'getting-started.md', 'exec'), ns)
    page = float(np.corrcoef(np.abs(ns['img']).T.ravel(), vendor.ravel())[0, 1])
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'examples', 'form_umbra.py'), 'umbra_CPHD.cphd', 'umbra_SICD.nitf', 'out', '--backend', 'cpu'],
                       env=dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT, os.environ.get('PYTHONPATH', '')])), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    script = float(re.search(r'correlation with the vendor image: (-?[\d.]+)', r.stdout).group(1))
    print(f"\n  amplitude correlation with the vendor's image: the page's call {page:.3f}, the example {script:.3f}")
    assert page > 0.8 and script > 0.8


def test_a_crop_and_a_scene_in_parts(files, tmp_path, monkeypatch):
    """processing-chain.md's two how-tos: the crop has the target of the place in its middle, and the parts join to the image of the whole
    grid within the former's accuracy, without a step of phase between them."""
    from fastsar import stack
    shutil.copy(files['scene_CPHD.cphd'], tmp_path)
    monkeypatch.chdir(tmp_path)
    chain = [c for _, _, c in ALL[os.path.join('docs', 'processing-chain.md')]]
    crop, = [c for c in chain if 'crop = ' in c]
    parts, = [c for c in chain if 'open_memmap' in c]
    ns = dict(np=np, fastsar=fastsar)
    exec(compile(crop, 'the crop', 'exec'), ns)
    a = np.abs(ns['crop']['image'])
    peak = np.unravel_index(np.argmax(a), a.shape)                                     # (docs_data's middle target, 100 m^2)
    assert abs(ns['h'] - docs_data.H0) < 0.01 and np.hypot(peak[0] - ns['i'], peak[1] - ns['j']) < 1.5, (peak, ns['i'], ns['j'])
    exec(compile(parts, 'the parts', 'exec'), ns)
    got, whole = np.load('scene.npy'), fastsar.form_cphd('scene_CPHD.cphd', grid=ns['whole'], aperture=ns['pulses'], backend='cpu')['image']
    err = 10 * np.log10(np.sum(np.abs(got - whole) ** 2) / np.sum(np.abs(whole) ** 2))
    (r, _), (c, _) = [(n[1], n[2]) for n in (ns['rows'], ns['cols'])]
    steps = [np.angle(np.vdot(whole[s], got[s])) for s in (np.s_[:r, :c], np.s_[r:, :c], np.s_[:r, c:], np.s_[r:, c:])]
    print(f'\n  four parts against the whole: {err:.1f} dB, phases {np.round(steps, 4)} rad')
    assert err < -38 and np.ptp(steps) < 0.01


@pytest.mark.parametrize('side', ['left', 'right'])
def test_the_axes_are_as_the_pages_say(side, tmp_path):
    """e1 is the direction of flight and e2 its left, away from a radar that looks left and toward one that looks right; axes='los' has e2
    away from the radar on either side; the local frame's y points away from it, and its x along the flight of the former alone."""
    from fastsar import sim
    col = sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    if side == 'left':                                                                  # the same track flown the other way
        col = sim.Collect(col.fmin, col.df, col.K, col.ant[::-1].copy(), col.res)
    S = sim.simulate_brute(col, np.zeros((1, 3)), np.ones(1)).astype(np.complex64)
    path = str(tmp_path / 'side.cphd')
    sim.write_cphd(path, col, S, 40.0, -77.0, 300.0, heading=20.0, scene=40.0)
    for axes in ('track', 'los'):
        out = fastsar.form_cphd(path, axes=axes, backend='cpu')
        tx = np.asarray(out['meta']['tx'])
        flight, away = (tx[-1] - tx[0]) * [1, 1, 0], -tx[len(tx) // 2] * [1, 1, 0]
        flight, away = flight / np.linalg.norm(flight), away / np.linalg.norm(away)
        left = np.cross([0.0, 0.0, 1.0], flight)
        assert np.cross(out['e1'], out['e2'])[2] == pytest.approx(1.0) and away[1] == pytest.approx(1.0, abs=1e-6)
        assert flight[0] == pytest.approx(1.0 if side == 'left' else -1.0, abs=1e-3) and left @ away == pytest.approx(flight[0], abs=1e-3)
        if axes == 'track':
            assert out['e1'] @ flight == pytest.approx(1.0, abs=1e-3) and out['e2'] @ left == pytest.approx(1.0, abs=1e-3)
        else:
            assert out['e2'] @ away == pytest.approx(1.0, abs=1e-3)


def test_uneven_pulses_example():
    """stripmap-burst.md's resampling example does what the page says: focus_orbit's image of its echoes and antenna
    positions is close to backprojection at the pulses' measured times, where the pulses as they are, and the example
    given p.eta for their times (even by construction), are not."""
    from fastsar import stripmap as sm
    code, = [c for _, name, c in ALL[os.path.join('docs', 'stripmap-burst.md')] if name == 'uneven-orbit']
    assert code.count("meta['tx_time']") == 1

    def error(code):
        echoes, p, ant, meta, true = docs_data.uneven_orbit()
        ns = dict(np=np, fastsar=fastsar, echoes=echoes, p=p, ant=ant, meta=meta)
        exec(compile(code, 'the example', 'exec'), ns)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', fastsar.FastSARWarning)          # (the uneven trains')
            res = sm.focus_orbit(ns['echoes'], ns['p'], ns['ant'], compressed=True, awin='hann', backend='cpu')
        i, j = np.argmin(np.abs(res['eta'])), np.argmin(np.abs(res['r'] - p.r0))
        rows, cols = np.arange(i - 16, i + 16), np.arange(j - 16, j + 16)
        x = np.asarray(res['image'][np.ix_(rows, cols)], np.complex128)
        ref = sm.backproject(echoes, true, p.v * res['eta'][rows][:, None], res['r'][cols][None, :], compressed=True, awin='hann')
        g = np.vdot(x, ref) / np.vdot(x, x)
        return float(10 * np.log10(np.sum(np.abs(g * x - ref) ** 2) / np.sum(np.abs(ref) ** 2)))
    good, asis, stand_in = error(code), error(''), error(code.replace("meta['tx_time']", 'p.eta'))
    print(f'\n  the example {good:.1f} dB, the pulses as they are {asis:.1f} dB, with p.eta for the times {stand_in:.1f} dB')
    assert good < -45 and asis > good + 20 and stand_in > good + 20
