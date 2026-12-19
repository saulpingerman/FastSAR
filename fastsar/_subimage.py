"""Subimage polar format: polar format with its wavefront curvature corrected by forming the picture in tiles
(form_image(..., algorithm='pfa', pfa_subimages=...)).

Polar format takes the wavefronts as planes about one point, the scene reference point. A scatterer away from it
keeps a residual phase over the aperture and the band; its linear part is the displacement that the corrected
image removes (quick._pfa_cpu step 4), and the rest, which grows as the square of the distance from that point,
defocuses the scatterer (quick._corner_error). Subimage processing (Doerry, SAND2007-0046, sec. 3.8) forms the
scene in kx by ky tiles instead, each about its own center: the history is referenced to the tile's center (a
phase per sample that the range stage applies with the weights), the antenna positions are taken relative to it, so
the raster, the displacement and the residual are all about that center, and the residual falls as the square of
the tile's size. Each tile is quick's polar format of a window that reaches `margin` pixels beyond its part on every
side; the parts meet at seams, where the two tiles on either side are blended over 2 `blend` pixels with weights
that add to one (raised cosines), so that no step in the residual shows there. Every tile has the same size (the
windows of the outer tiles reach beyond the scene and those pixels are dropped), so the backends plan and compile
for one size, and the image keeps the whole picture's scale.

Every tile reads the whole history, so the range stage runs kx ky times over it. On the cpu and cuda backends the
tiles share range profiles made once (quick._shared_profiles, _cuda_shared_profiles: the history weighted along
frequency and transformed): a tile's reference phase moves each pulse's profile by a number of bins, and the tile
gates the profiles at that offset (its whole part, then the fraction of a bin as a phase ramp after the gate's
transform), which spares it the weighting and the transform of the history. Where they do not fit (a quarter of
the host's free memory, RESIDENT of the device's), each tile weights the history itself, the phase applied with the
weights (ql_weight_phase on the host). On the cuda backend the history and the profiles stay on the device for all
the tiles (one upload through the page-locked link), and on the jax and tpu backends the history as two planes.

'auto' takes the fewest tiles whose worst residual, quick._corner_error's estimate at the corners of the part a tile
gives the image (with the blend) about the tile's center, is CURVATURE_DB or less; quick._corner_error measures the
relative energy of the change the residual makes to a scatterer's weighted response, so this bounds the defocus at
the worst pixel, well above the image's average.
"""
import math
import time

import numpy as np

C = 299792458.0
CURVATURE_DB = -48.0      # the residual curvature 'auto' allows at a tile's worst corner (quick._corner_error)
MARGIN = 128              # pixels a tile's window reaches beyond its part on every side
BLEND = 16                # half the width of a seam's cross-fade, pixels
MAX_TILES = 16            # tiles along an axis, at most
SHARED = True             # the cpu backend's tiles gate range profiles made once (quick._shared_profiles)
MIN_PART = 64             # pixels a tile's part takes along an axis, at least
RESIDENT = 0.35           # the part of a device's memory the history may take to stay there for all the tiles


def tiles_arg(v):
    """form_image's pfa_subimages -> None, 'auto' or (kx, ky)."""
    if v is None or (isinstance(v, str) and v == 'auto'):
        return v
    if isinstance(v, (bool, np.bool_)):
        raise ValueError(f"pfa_subimages must be None, 'auto', a tile count or a pair of them, not {v!r}")
    if isinstance(v, (int, np.integer)):
        v = (int(v), int(v))
    try:
        kx, ky = (int(a) for a in v)
        if any(int(a) != a for a in v):
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError(f"pfa_subimages must be None, 'auto', a tile count or a pair of them, not {v!r}") from None
    if not (1 <= kx <= MAX_TILES and 1 <= ky <= MAX_TILES):
        raise ValueError(f'pfa_subimages: 1 to {MAX_TILES} tiles along each axis, got {v!r}')
    return kx, ky


def layout(n, k, margin=MARGIN):
    """k tiles along an axis of n pixels -> [(a, b, lo, hi)]: tile t gives the image pixels a .. b - 1 (the seams at
    round(n t / k)) and is formed on the window lo .. hi - 1, which is centered on its part, reaches margin pixels
    beyond it and has the same width for every tile (it may reach beyond the scene)."""
    e = np.round(np.linspace(0, n, k + 1)).astype(int)
    w = int(np.diff(e).max()) + (2 * margin if k > 1 else 0)
    out = []
    for a, b in zip(e[:-1], e[1:]):
        lo = int(math.floor((a + b) / 2.0 - w / 2.0))
        out.append((int(a), int(b), lo, lo + w))
    return out


def weights(n, part, blend=BLEND):
    """The blend weights of one tile along an axis: (a, b, lo, hi) of layout -> (first, last + 1) of the image's
    pixels the tile gives, and their weights (float32): 1 inside its part, raised cosines over the 2 blend pixels
    centered on a seam (rising 0 to 1 below a, falling 1 to 0 about b), which add to one with the neighbor's; with
    blend 0, 1 on the part and nothing else (seams without a cross-fade)."""
    a, b, lo, hi = part
    s = a - blend if a > 0 else 0
    e = b + blend if b < n else n
    x = np.arange(s, e) + 0.5
    w = np.ones(e - s)
    if blend <= 0:
        return s, e, w.astype(np.float32)
    if a > 0:
        u = np.clip((x - (a - blend)) / (2.0 * blend), 0.0, 1.0)
        w *= np.sin(0.5 * math.pi * u) ** 2
    if b < n:
        u = np.clip((x - (b - blend)) / (2.0 * blend), 0.0, 1.0)
        w *= np.cos(0.5 * math.pi * u) ** 2
    if s < lo or e > hi:
        raise AssertionError('subimage layout: a blend reaches beyond its window')
    return s, e, w.astype(np.float32)


def center(nx, ny, spx, spy, e1, e2, px, py):
    """The point the windows px = (lo, hi) along e1 and py along e2 are centered on, relative to the scene's
    reference point (form_image puts pixel i at (i - n / 2) sp)."""
    return ((px[2] + px[3]) / 2.0 - nx / 2.0) * spx * np.asarray(e1, np.float64) + \
        ((py[2] + py[3]) / 2.0 - ny / 2.0) * spy * np.asarray(e2, np.float64)


def ref_phase(ant, fmin, df, c):
    """(ph0, ph1) [P] in cycles: the phase exp(-4 pi j f_k dref / c) of sample k for dref = |ant| - |ant - c|, which
    moves a history referenced to |ant| (the scene reference point) to |ant - c| (io.rereference's)."""
    ant = np.asarray(ant, np.float64)
    dref = np.linalg.norm(ant, axis=1) - np.linalg.norm(ant - c, axis=1)
    return -2.0 * fmin * dref / C, -2.0 * df * dref / C


def residual(ant, fmin, df, K, nx, ny, spx, spy, e1, e2, kx, ky, window=True, margin=None, blend=None, which=None):
    """The worst residual curvature of a layout, as quick._corner_error gives it (phase in radians, dB) at the
    corners of the part each tile gives the image, its blend included, about the tile's center. which: the tiles
    (ix, iy) to take, all of them when None. margin, blend: MARGIN and BLEND when None."""
    from . import quick
    margin = MARGIN if margin is None else margin
    blend = BLEND if blend is None else blend
    e1, e2 = np.asarray(e1, np.float64), np.asarray(e2, np.float64)
    lx, ly = layout(nx, kx, margin), layout(ny, ky, margin)
    worst = (0.0, -200.0)
    for ix, iy in (which if which is not None else [(i, j) for i in range(kx) for j in range(ky)]):
        px, py = lx[ix], ly[iy]
        c = center(nx, ny, spx, spy, e1, e2, px, py)
        hx = max(px[1] - px[0] + (2 * blend if kx > 1 else 0), 2)
        hy = max(py[1] - py[0] + (2 * blend if ky > 1 else 0), 2)
        worst = max(worst, quick._corner_error(np.asarray(ant, np.float64) - c, fmin, df, K, hx, hy, spx, spy,
                                               e1, e2, window), key=lambda v: v[1])
    return worst


def choose(ant, fmin, df, K, nx, ny, spx, spy, e1, e2, window=True, bound=CURVATURE_DB):
    """pfa_subimages='auto': the layout (kx, ky) of the fewest tiles whose residual curvature is `bound` or less at
    every tile (of those, the one with the least), and its residual (phase, dB); parts of MIN_PART pixels or more.
    Where none reaches the bound, the most tiles the grid allows."""
    def probe(kx, ky):           # the corner, edge and center tiles first; all of them for a candidate that passes
        pick = sorted({(i, j) for i in (0, kx // 2, kx - 1) for j in (0, ky // 2, ky - 1)})
        return residual(ant, fmin, df, K, nx, ny, spx, spy, e1, e2, kx, ky, window, which=pick)
    cands = sorted(((kx, ky) for kx in range(1, MAX_TILES + 1) for ky in range(1, MAX_TILES + 1)
                    if (kx == 1 or nx // kx >= MIN_PART) and (ky == 1 or ny // ky >= MIN_PART)),
                   key=lambda v: (v[0] * v[1], max(v)))
    i = 0
    while i < len(cands):
        n = cands[i][0] * cands[i][1]
        group = [c for c in cands[i:] if c[0] * c[1] == n]
        i += len(group)
        ok = []
        for kx, ky in group:
            r = probe(kx, ky)
            if r[1] <= bound:
                r = residual(ant, fmin, df, K, nx, ny, spx, spy, e1, e2, kx, ky, window)
                if r[1] <= bound:
                    ok.append((r[1], (kx, ky), r))
        if ok:
            best = min(ok)
            return best[1], best[2]
    last = max(cands, key=lambda v: (v[0] * v[1], -max(v)))       # the most tiles the grid allows
    return last, residual(ant, fmin, df, K, nx, ny, spx, spy, e1, e2, *last, window)


def _accumulate_host(out, img, ys, xs, wy, wx, oy, ox):
    """out[ys, xs] += wy wx img[oy .., ox ..] (formed, range-major), in row blocks on the pool."""
    from . import quick
    y0, y1 = ys
    x0, x1 = xs

    def rows(sl):
        o = out[y0 + sl.start:y0 + sl.stop, x0:x1]
        t = img[oy + sl.start:oy + sl.stop, ox:ox + (x1 - x0)] * wy[sl, None]
        t *= wx[None, :]
        o += t
    quick._blocks(rows, y1 - y0, int(max(1, (1 << 18) // max(x1 - x0, 1))))


def form(S, ant, fmin, df, nx, ny, spx, spy, e1, e2, *, tiles, read, backend, window=True, support='union',
         scale=None, margin=None, blend=None, timing=None, info=None):
    """The complex image [nx, ny] (complex64, azimuth-major as form_image returns it; a CuPy array on 'cuda') of
    the history S [P, K] referenced to |ant|, by kx by ky tiles of polar format (tiles = (kx, ky)), each about its
    own center, blended at the seams. read: quick._read's tuple. scale: the whole picture's factor (a float),
    which every tile keeps. margin, blend: MARGIN and BLEND when None. timing: the stages' seconds summed over the
    tiles, and 'upload' and 'mosaic'."""
    from . import quick
    margin = MARGIN if margin is None else int(margin)
    blend = BLEND if blend is None else int(blend)
    timing = {} if timing is None else timing
    info = {} if info is None else info
    kx, ky = tiles
    P, K = S.shape
    e1, e2 = np.asarray(e1, np.float64), np.asarray(e2, np.float64)
    ant = np.asarray(ant, np.float64)
    if kx > 1 or ky > 1:
        if margin < blend + 8:
            raise ValueError('subimage polar format: the margin must exceed the blend by 8 pixels')
        for n, k in ((nx, kx), (ny, ky)):
            if k > 1 and n // k < max(MIN_PART, 2 * blend + 1):
                raise ValueError(f'pfa_subimages: {k} tiles along an axis of {n} pixels leave parts under '
                                 f'{max(MIN_PART, 2 * blend + 1)} pixels; take fewer tiles')
    lx, ly = layout(nx, kx, margin), layout(ny, ky, margin)
    Wx, Wy = lx[0][3] - lx[0][2], ly[0][3] - ly[0][2]
    t0 = time.perf_counter()
    xp = np
    # the history stays on the device for all the tiles where it takes at most RESIDENT of the device's memory;
    # beyond, every tile streams it up as a single image does
    if backend == 'cuda':
        import cupy as cp
        from . import _xp
        xp = cp
        out = cp.zeros((ny, nx), np.complex64)
        Sd = _cuda_resident(S) if 8 * P * K <= RESIDENT * _xp.cuda_budget() else np.ascontiguousarray(S, np.complex64)
    elif backend in ('jax', 'tpu'):
        import jax
        from . import _xp
        budget = _xp.jax_budget()
        Sc = np.ascontiguousarray(S, np.complex64)
        Sd = jax.device_put(Sc.view(np.float32).reshape(P, K, 2)) if budget is None or 8 * P * K <= RESIDENT * budget else Sc
        out = np.zeros((ny, nx), np.complex64)
    else:
        Sd = np.ascontiguousarray(S, np.complex64)
        out = np.zeros((ny, nx), np.complex64)
    shared = None
    resident = backend == 'cuda' and not isinstance(Sd, np.ndarray)
    if SHARED and (kx > 1 or ky > 1) and (backend not in ('cuda', 'jax', 'tpu') or resident):
        # range profiles shared by the tiles (quick._shared_profiles, _cuda_shared_profiles), made on the first
        # tile's transform length, which the tiles of one size share: on the host where they take at most a quarter
        # of the memory it has free, on the device where the history stays there
        from . import memory
        c0 = center(nx, ny, spx, spy, e1, e2, lx[0], ly[0])
        g0 = quick._geometry(ant - c0, float(fmin), float(df), K, Wx, Wy, float(spx), float(spy), e1, e2, True,
                             ov=int(read[2]), window=bool(window), support=support, read=(read[0], int(read[1]), read[3]),
                             poly=3, edge=quick.EDGE, **(quick._cuda_lengths(True) if backend == 'cuda' else {}))
        if resident:
            from . import _xp
            if 8 * P * g0['Kf'] <= RESIDENT * _xp.cuda_budget():
                shared = quick._cuda_shared_profiles(Sd, g0, window)
        elif 8 * P * g0['Kf'] <= 0.25 * memory.host_available():
            shared = quick._shared_profiles(Sd, g0, window)
    timing['upload'] = timing.get('upload', 0.0) + time.perf_counter() - t0
    recs = []
    first = True
    for ix, px in enumerate(lx):
        sx, ex, wx = weights(nx, px, blend) if kx > 1 else (0, nx, np.ones(nx, np.float32))
        for iy, py in enumerate(ly):
            sy, ey, wy = weights(ny, py, blend) if ky > 1 else (0, ny, np.ones(ny, np.float32))
            c = center(nx, ny, spx, spy, e1, e2, px, py)
            # every tile of a layout takes a phase (zero about the scene's center): one program on a JAX device
            ph = ref_phase(ant, fmin, df, c) if (kx > 1 or ky > 1) else None
            tt, ti = {}, {}
            img = quick._pfa(Sd, ant - c, fmin, df, Wx, Wy, spx, spy, e1, e2, correct=True, window=window,
                             backend=backend, complex_image=True, timing=tt, info=ti, warn=first, support=support,
                             scale=scale, layout='formed', phase=ph, read=read, borrowed=True, shared=shared)
            first = False
            t1 = time.perf_counter()
            oy, ox = sy - py[2], sx - px[2]
            if xp is not np:
                if isinstance(img, np.ndarray):
                    img = xp.asarray(img)
                w2 = xp.asarray(wy)[:, None] * xp.asarray(wx)[None, :]
                out[sy:ey, sx:ex] += img[oy:oy + (ey - sy), ox:ox + (ex - sx)] * w2
                del w2
            else:
                _accumulate_host(out, img, (sy, ey), (sx, ex), wy, wx, oy, ox)
            del img
            tt['mosaic'] = time.perf_counter() - t1
            for k, v in tt.items():
                if isinstance(v, float):
                    timing[k] = timing.get(k, 0.0) + v
            recs.append(dict(tile=(ix, iy), part=((px[0], px[1]), (py[0], py[1])), window=((px[2], px[3]), (py[2], py[3])),
                             shift_px=ti.get('shift_px'), fft=ti.get('fft')))
    t1 = time.perf_counter()
    if xp is not np:
        img = xp.ascontiguousarray(out.T)
        del out
    else:
        import ctypes
        img = np.empty((nx, ny), np.complex64)
        quick._lib().ql_transpose(out.ctypes.data_as(ctypes.c_void_p), nx, ny, nx, img.ctypes.data_as(ctypes.c_void_p),
                                  ny, None, 0)
    timing['layout'] = timing.get('layout', 0.0) + time.perf_counter() - t1
    del Sd, shared
    info.update(subimages=(kx, ky), window=(Wx, Wy), margin=margin, blend=blend, tiles=recs)
    return img


def _cuda_resident(S):
    """The history S [P, K] on the device (complex64), up through the page-locked link of quick's CUDA path."""
    import cupy as cp
    from . import quick
    if type(S).__module__.startswith('cupy'):
        return cp.ascontiguousarray(S, np.complex64)
    S = np.ascontiguousarray(S, np.complex64)
    d = cp.empty(S.shape, np.complex64)
    link = quick._Link(64 << 20, False)
    ev = link.sendv([S], d)
    if ev is not None:
        cp.cuda.get_current_stream().wait_event(ev)
    return d
