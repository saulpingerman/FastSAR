"""quality.point_target against the analytic response of a rectangular or a Taylor-weighted band, alone and in clutter of the same band:
any place of the band on the sampling circle, sampled at 0.96 to 0.5 of the rate, on the axes or sheared by a squint."""
import numpy as np
import pytest
from scipy.signal.windows import taylor

from fastsar import quality

N = 128


def _window(name, u):
    return np.interp(u, np.linspace(-0.5, 0.5, 4097), taylor(4097, 4, 35, norm=False)) if name == 'taylor' else np.ones_like(u)


def _image(rng, window, occ, shear, scr):
    """A unit point near the center and complex Gaussian clutter scr dB under it (None: none), of one band: occ of the sampling rate on
    both axes, at a random place on the range axis' circle, moving with the azimuth frequency by shear."""
    fa, fr = np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing='ij')
    at, (di, dj) = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5, 2)
    d = (fr - at - shear * fa + 0.5) % 1 - 0.5
    W = ((abs(fa) < occ / 2) & (abs(d) < occ / 2)) * _window(window, np.clip(fa / occ, -0.5, 0.5)) * _window(window, np.clip(d / occ, -0.5, 0.5))
    p = np.fft.ifft2(W * np.exp(-2j * np.pi * (fa * (N // 2 + di) + (at + shear * fa + d) * (N // 2 + dj))))
    p /= W.sum() / N ** 2
    if scr is None:
        return p, (N // 2 + di, N // 2 + dj)
    c = np.fft.ifft2(W * np.fft.fft2(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))))
    return p + c / np.sqrt(np.mean(abs(c) ** 2)) * 10 ** (-scr / 20), (N // 2 + di, N // 2 + dj)


def _widths(window, occ, shear):
    """The analytic 3 dB widths (pixels) of the cuts through the peak along azimuth and range."""
    u = (np.arange(400) + 0.5) / 400 - 0.5
    y = np.linspace(0.0, 2.0, 2001)
    h = lambda y: abs(np.exp(2j * np.pi * np.outer(y, u * occ)) @ _window(window, u))
    out = []
    for P in (h(y) ** 2, (h(y) * h(shear * y)) ** 2):
        k = np.argmax(P < 0.5 * P[0])
        out.append(2 * np.interp(0.5 * P[0], [P[k], P[k - 1]], [y[k], y[k - 1]]))
    return np.array(out)


# clutter bounds: a few times the scatter that clutter of that level gives a width measured on the exact band
@pytest.mark.parametrize('window', ['uniform', 'taylor'])
def test_point_in_clutter(window):
    """The widths, place and peak alone and in clutter 60 to 15 dB under the peak. In an unweighted image sampled at 0.96 of its band, as
    process_cphd's, a point 15 to 45 dB over its clutter came out up to five times too narrow in range, since each row of the patch's
    spectrum took its own least energy for the gap, and a lone one up to 10% off."""
    rng = np.random.default_rng(4)
    for occ in (0.96, 0.9, 0.7, 0.5):
        for shear in (0.0, 0.3, -1.2):
            t = _widths(window, occ, shear)
            for scr, tol in ((None, 0.02), (60, 0.02), (45, 0.04), (30, 0.12), (20, 0.3), (15, 0.6)):
                for _ in range(3):
                    img, at = _image(rng, window, occ, shear, scr)
                    m = quality.point_target(img, (N // 2, N // 2))
                    r = np.array([m['res_az'], m['res_rg']]) / t
                    steep = 0.05 * (abs(shear) > 1)                    # cuts along the axes of a response that lies across them
                    assert np.abs(r - 1).max() < tol + steep, (window, occ, shear, scr, r)
                    assert np.hypot(m['i'] - at[0], m['j'] - at[1]) < tol + steep, (window, occ, shear, scr)
                    if scr is None or scr >= 45:
                        assert abs(m['peak'] - 1) < 0.03, (window, occ, shear, scr, m['peak'])


def test_lone_weighted_point_is_unchanged(monkeypatch):
    """A Taylor-weighted lone point is measured from the rows' own gaps, bit for bit as before the line of gaps (LINE = inf is that rule)."""
    rng = np.random.default_rng(7)
    imgs = [_image(rng, 'taylor', occ, shear, None)[0] for occ in (0.96, 0.9, 0.8, 0.65, 0.5) for shear in (0.0, 0.1, 0.35, -1.2, 2.5) for _ in range(2)]
    now = [quality.point_target(a, (N // 2, N // 2)) for a in imgs]
    monkeypatch.setattr(quality, 'LINE', np.inf)
    assert now == [quality.point_target(a, (N // 2, N // 2)) for a in imgs]


@pytest.mark.parametrize('half', [8, 11, 16, 24])
def test_small_patches(half):
    rng = np.random.default_rng(half)
    t = _widths('uniform', 0.8, 0.0)
    for _ in range(4):
        m = quality.point_target(_image(rng, 'uniform', 0.8, 0.0, 40)[0], (N // 2, N // 2), half=half)
        assert np.abs(np.array([m['res_az'], m['res_rg']]) / t - 1).max() < 0.08


def _in_clutter(band_az, band_rg, center, ratio_db, rng, n=256, at=(0.3, -0.2)):
    """A point at a subpixel place in circular Gaussian clutter, the two in one band (fractions of the sampling rate) about `center`."""
    wr = lambda x: (x + 0.5) % 1 - 0.5
    fa, fr = wr(np.fft.fftfreq(n)[:, None] - center[0]), wr(np.fft.fftfreq(n)[None] - center[1])
    H = (np.abs(fa) <= band_az / 2) * (np.abs(fr) <= band_rg / 2) * 1.0
    p = np.fft.ifft2(H * np.exp(-2j * np.pi * ((fa + center[0]) * (n // 2 + at[0]) + (fr + center[1]) * (n // 2 + at[1]))))
    p /= np.abs(p).max()
    w = np.fft.ifft2(H * np.fft.fft2(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))))
    return p + w * 10 ** (-ratio_db / 20) / np.sqrt((np.abs(w) ** 2).mean())


@pytest.mark.parametrize('band', [0.98, 0.99, 1.0])
def test_a_band_that_leaves_no_gap(band):
    """A band as wide as the sampling rate, or almost: there is no gap to follow through the azimuth frequencies, and the widths are
    those of the band (0.886 over it) all the same. (A line of gaps with a slope found by chance made up to 40% of the range widths too narrow.)"""
    rng = np.random.default_rng(3)
    for ratio in (30, 15):
        w = np.array([[q['res_az'], q['res_rg']] for q in (quality.point_target(_in_clutter(band, band, (0.0, 0.0), ratio, rng), (128, 128), 1.0, 1.0)
                                                           for _ in range(30))]) * band / 0.886
        assert np.abs(np.median(w, 0) - 1).max() < 0.06 and w.min() > 0.8, (ratio, np.median(w, 0), w.min(0))


def test_a_single_bright_pixel():
    """One pixel on zeros fills the whole band: 0.886 of a pixel wide in both directions."""
    z = np.zeros((64, 64), np.complex64)
    z[32, 32] = 1.0
    q = quality.point_target(z, (32, 32), 1.0, 1.0)
    assert abs(q['res_az'] - 0.886) < 0.01 and abs(q['res_rg'] - 0.886) < 0.01


def _turned(rng, window, occ, degrees, scr):
    """As _image, of a band turned by some degrees on the frequency axes, as a squinted image on axes along the track has it."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    f, at, off = np.fft.fftfreq(N), rng.uniform(-0.5, 0.5, 2), rng.uniform(-0.5, 0.5, 2)
    noise = np.fft.fft2(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))
    point, clutter = np.zeros((2, N, N), np.complex128)
    total = 0.0
    for p in range(-2, 3):                                                     # the band's aliases on the sampling circle
        for q in range(-2, 3):
            x, y = np.meshgrid(f + p - at[0], f + q - at[1], indexing='ij')
            u, v = (c * x - s * y) / occ, (s * x + c * y) / occ
            W = ((abs(u) <= 0.5) & (abs(v) <= 0.5)) * _window(window, np.clip(u, -0.5, 0.5)) * _window(window, np.clip(v, -0.5, 0.5))
            point += W * np.exp(-2j * np.pi * ((f + p)[:, None] * (N // 2 + off[0]) + (f + q)[None] * (N // 2 + off[1])))
            clutter += W * noise
            total += W.sum() / N ** 2
    clutter = np.fft.ifft2(clutter)
    noise = 0.0 if scr is None else clutter / np.sqrt(np.mean(abs(clutter) ** 2)) * 10 ** (-scr / 20)
    return np.fft.ifft2(point) / total + noise


def _turned_width(window, occ, degrees):
    u = (np.arange(400) + 0.5) / 400 - 0.5
    y = np.linspace(0.0, 2.0, 2001)
    h = lambda y: abs(np.exp(2j * np.pi * np.outer(y, u * occ)) @ _window(window, u))
    P = (h(y * np.cos(np.radians(degrees))) * h(y * np.sin(np.radians(degrees)))) ** 2
    k = np.argmax(P < 0.5 * P[0])
    return 2 * np.interp(0.5 * P[0], [P[k], P[k - 1]], [y[k], y[k - 1]])


@pytest.mark.parametrize('occ, degrees', [(0.96, 6), (0.96, 9), (0.96, 12), (0.96, -12), (0.9, 9), (0.9, 12), (0.9, 15), (0.9, 21)])
def test_a_turned_band(occ, degrees):
    """The band of a squinted image on axes along the track, where the azimuth band moves with the range frequency as the range band does with
    the azimuth frequency. One azimuth gap for all range frequencies cut its corners off: a lone unweighted point was up to 11% off its
    width at 12 degrees, sampled at 0.96 of its band. (At 15 degrees the gap there is 0.4 of a bin, and past 16 there is none.)"""
    rng = np.random.default_rng(abs(degrees))
    t = _turned_width('uniform', occ, degrees)
    for scr, tol in ((None, 0.03), (45, 0.03), (30, 0.12), (20, 0.3)):
        for _ in range(6):
            m = quality.point_target(_turned(rng, 'uniform', occ, degrees, scr), (N // 2, N // 2))
            assert np.abs(np.array([m['res_az'], m['res_rg']]) / t - 1).max() < tol, (scr, m['res_az'] / t, m['res_rg'] / t)
            assert scr == 20 or abs(m['peak'] - 1) < 2 * tol, (scr, m['peak'])


def test_lone_weighted_points_keep_the_two_steps(monkeypatch):
    """A lone Taylor-weighted point goes through the azimuth and the range step as before, bit for bit, turned by up to 45 degrees too
    (TURN = inf is that rule): its band's corners hold too little for the gap to matter."""
    rng = np.random.default_rng(8)
    imgs = [_turned(rng, 'taylor', occ, d, None) for occ in (0.96, 0.9, 0.7) for d in (0, 6, 12, 15, 21, 30, 45) for _ in range(2)]
    imgs += [_image(rng, 'taylor', occ, shear, None)[0] for occ in (0.96, 0.8, 0.5) for shear in (0.0, 0.1, 0.35, -1.2, 2.5)]
    now = [quality.point_target(a, (N // 2, N // 2)) for a in imgs]
    monkeypatch.setattr(quality, 'TURN', np.inf)
    assert now == [quality.point_target(a, (N // 2, N // 2)) for a in imgs]


def test_a_response_that_does_not_fall_is_nan():
    """A brighter return at the patch's edge, or one wider than the patch: the cut does not fall by 3 dB on a side, and the width came out
    negative, with the sidelobe ratios of whatever the patch held. A main lobe that runs off the patch leaves the width alone."""
    y = np.arange(64) - 32.0
    lobe = np.exp(-0.5 * (y / 3.0) ** 2)
    for along in (np.exp(-0.5 * ((y + 32.0) / 6.0) ** 2), np.exp(-0.5 * (y / 60.0) ** 2)):
        for flip in (False, True):
            img = (along[:, None] * lobe[None]).astype(np.complex64)
            m = quality.point_target(img.T if flip else img, (32, 32))
            bad, good = ('rg', 'az') if flip else ('az', 'rg')
            assert all(np.isnan(m[f'{k}_{bad}']) for k in ('res', 'pslr', 'islr')) and np.isnan(m['islr_2d'])
            assert m[f'res_{good}'] == pytest.approx(3.0 * 1.6651, rel=0.01)
    wide = np.exp(-0.5 * (y / 12.0) ** 2)                                          # half power at 10 pixels, no minimum inside
    m = quality.point_target((wide[:, None] * wide[None]).astype(np.complex64), (32, 32))
    assert m['res_az'] == pytest.approx(12.0 * 1.6651, rel=0.02) and np.isnan(m['islr_2d'])
