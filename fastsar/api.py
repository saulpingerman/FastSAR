"""One call for spotlight image formation on any of the supported devices.

    import fastsar
    img = fastsar.form_image(S, ant, fmin, df, nx, ny, spx, spy, e1, e2)            # factorized backprojection
    img = fastsar.form_image(..., algorithm='pfa')                                  # polar format
    img = fastsar.form_image(..., algorithm='bp')                                   # exact backprojection

S is the phase history [pulses, samples] (complex, frequency domain, motion compensated to the scene reference
point), ant the antenna phase centers [pulses, 3] in a frame whose origin is the scene reference point, fmin and df
the first frequency and the sample spacing (Hz), and nx, ny, spx, spy, e1, e2 the output grid: pixel counts and
spacings (m) along the unit vectors e1 (azimuth) and e2 (range) of the image plane. The result is a complex64 image
[nx, ny] on that grid.

Backends for factorized backprojection (the same plan, filters and float64 geometry on every device):

    'tpu'   Pallas kernels (JAX on a Cloud TPU)
    'cuda'  CUDA kernels through CuPy (Nvidia GPU)
    'cpu'   C++ kernels with OpenMP (x86-64; compiled with g++ on first use)
    'jax'   the plain JAX program, on whatever device JAX has
    'auto' tpu if JAX reports a TPU, else cuda if CuPy reports a GPU, else cpu

Polar format (algorithm='pfa') runs the stages of fastsar.quick on every backend, and its 'auto' is chosen by the
size of the history, from measured times (_pfa_auto): a GPU where the quick look's model of each path's time puts it
first (in a process whose CUDA stages have not yet run, where it also repays the device's start), and on a TPU host
the host's cores, which formed every polar-format image measured faster than the TPU, below quick.AUTO_TPU_SAMPLES.

ref [P]: the range (one way) each pulse's samples are referenced to, when it is not |ant| (a bistatic collection's
half path, a vendor's reference point); both algorithms honor it (polar format re-references the samples to |ant|).

pfa_support: 'union' (default) keeps every pulse's band on the polar-format raster, the trapezoidal support of
backprojection; 'inscribed' keeps the rectangle common to all pulses, a clean window at the cost of the bandwidth
outside it (half the range bandwidth in the ground plane of a squinted orbital spotlight, little in the slant plane).
pfa_guard: no effect, deprecated. Polar format keeps wrap-around out of the image with two gates of its own, in range
and in azimuth, whose edges lie the larger of 8 pixels and 3% of the half extent beyond the picture and its
displacement. Its image has backprojection's scale, as every image of FastSAR (docs/products.md).

pfa_subimages: polar format with its wavefront curvature corrected (fastsar._subimage): None (default) forms the
picture about the scene reference point, as before; 'auto' forms it in the fewest tiles that hold the residual
curvature to _subimage.CURVATURE_DB along every tile's edges, of those whose windows lie within the pulse train's
unambiguous azimuth extent; a count k or a pair (kx, ky) of tiles along e1 and e2. Each tile is formed about its own
center on a window that reaches _subimage.MARGIN pixels beyond its part (a lone tile's too), and the tiles are
blended at their seams. Sidelobes of bright targets beyond the window are cut: for ships over open sea use
algorithm='ffbp' (docs/precision.md). pfa_read: the read of the corrected image at the scatterers' apparent positions: 'lanczos'
(6-tap Lanczos on a padding of 2, the default of a single picture), 'kaiser' (8-tap Kaiser-windowed sinc on the same
padding, the default with pfa_subimages) or a tuple (kernel, taps, padding) of quick._read's.

Precision: 'float32' (default), 'float16' (CUDA: float16 storage throughout with float32 accumulation; JAX: float16
throughout), 'single-pass' (TPU: one bfloat16 pass per product, what the matrix unit does by itself), 'three-pass'
(TPU: float32-class accuracy). On the TPU 'float32' means three-pass.

Tile size: T='auto' (default) picks the largest final tile (32 or 16 pixels) whose predicted error against exact
backprojection meets target_db (-40 dB by default). The error of the final stage's plane-wave model grows as the
square of the tile size and falls with range, so orbital collections keep T=32 and short-range (airborne) ones
drop to 16. The prediction is kept as ImageFormer.predicted_error_db.

Plan: pmax='auto' (default) takes the passband fraction of the decimation filters (70 dB) that is the default of the
device class (_device_class: the CPU's architecture, the GPU's compute capability, the TPU's generation;
ffbp2._DEFAULT_PLANS, docs/precision.md), the common default for a device not listed: 0.4, 0.5.0's plan, on every
class in 1.0. Where a class's passband is wider, 0.4 stays for a former with an aperture weight (a mosaic's patches)
or whose plan at the device's passband would decimate the pulses less in all (ImageFormer); a number between 0 and 1
is that passband on every device (0.4 gives 0.5.0's images). The plan taken is kept as ImageFormer.pmax,
ImageFormer.plan and ImageFormer.plan_note.
"""
import numbers
import os
import platform
import re
import threading

import numpy as np

from . import _warnings
from . import memory as _mem
from .sim import Collect


def _window(P, K, sll=35.0, nbar=4):
    from scipy.signal.windows import taylor
    return taylor(P, nbar=nbar, sll=sll, norm=False).astype(np.float32), taylor(K, nbar=nbar, sll=sll, norm=False).astype(np.float32)


_PROBE_ERRORS = {}          # why a device backend is absent (available_backends), for _backend's message


def _default_device_platform(jax):
    """The platform of the default device a caller set for JAX (jax.default_device, JAX_DEFAULT_DEVICE), or None."""
    try:
        d = jax.config.jax_default_device
    except AttributeError:
        return None
    if d is None:
        return None
    return str(d if isinstance(d, str) else getattr(d, 'platform', '')).lower() or None


def _auto_backends(have=None):
    """The backends 'auto' tries, in order: available_backends(), less the TPU while JAX's default device is set to a
    device that is not a TPU (jax.default_device, JAX_DEFAULT_DEVICE): the caller has put JAX on its CPU, and 'auto'
    then forms off the TPU. A request for backend='tpu' itself is not affected."""
    have = available_backends() if have is None else have
    if 'tpu' in have:
        import jax
        if _default_device_platform(jax) not in (None, 'tpu'):
            have = [b for b in have if b != 'tpu']
    return have


def available_backends():
    """The backends this machine can run, in the order 'auto' tries them (but see _auto_backends: 'auto' leaves the TPU
    where the caller has put JAX on another device). When CuPy or JAX is installed but its device probe fails, the
    error is kept and reported by a request for that backend."""
    out = []
    try:
        import jax
        if any(d.platform == 'tpu' for d in jax.devices()):
            out.append('tpu')
    except ImportError:
        pass
    except Exception as e:
        _PROBE_ERRORS['tpu'] = f'{type(e).__name__}: {e}'
    try:
        import cupy
        if cupy.cuda.runtime.getDeviceCount() > 0:
            out.append('cuda')
    except ImportError:
        pass
    except Exception as e:
        _PROBE_ERRORS['cuda'] = f'{type(e).__name__}: {e}'
    out.append('cpu')
    return out


_JAX_PROGRAMS = {}         # compiled JAX/TPU programs by plan signature (ImageFormer)
_JAX_LOCK = threading.Lock()   # mosaic workers build formers concurrently: one build per signature, no torn eviction
_WIN_CAPS = {}             # TPU level-kernel pulse-block caps by plan signature, found when a kernel ran out of vector memory
_SEG_CAPS = {}             # TPU level-kernel caps on a band's block (rows by outputs) by plan signature, found when a kernel
                           # ran out of vector memory at its smallest pulse blocks
_SEG_FIRST = 5 << 19       # the first such cap, in samples: a block of 2.6 million (4,992 rows by 512 outputs) and pulse
                           # blocks of 256 compile together on a v6e and a v5e at three passes

BACKENDS = ('auto', 'tpu', 'cuda', 'cpu', 'jax', 'metal')     # the values form_image, ImageFormer, ExactFormer and form_cphd accept


def _backend(backend):
    """backend checked against BACKENDS and this machine, 'auto' resolved. On the jax and tpu backends JAX's
    persistent compilation cache is settled (_xp.jax_cache) before the first program compiles."""
    b = _resolved(backend)
    if b in ('jax', 'tpu'):
        from . import _xp
        _xp.jax_cache()
    return b


def _resolved(backend):
    if backend not in BACKENDS:
        raise ValueError(f'unknown backend {backend!r}: one of {", ".join(map(repr, BACKENDS))}')
    if backend in ('cpu', 'jax'):            # no device probe (a mosaic builds a former per patch)
        return backend
    if backend == 'cuda':                    # CuPy's probe alone: available_backends imports JAX to look for a TPU,
        try:                                 # a third of a second of a process's first call
            import cupy
            if cupy.cuda.runtime.getDeviceCount() > 0:
                return backend
        except Exception:
            pass
    have = available_backends()
    if backend == 'auto':
        return _auto_backends(have)[0]
    if backend == 'cuda' and 'cuda' not in have:
        raise ValueError("backend 'cuda' needs CuPy and an Nvidia GPU; this machine has " + ', '.join(have + ['jax'])
                         + (f" (the CuPy probe failed: {_PROBE_ERRORS['cuda']})" if 'cuda' in _PROBE_ERRORS else ''))
    if backend == 'metal':
        from . import metal
        if not metal.available():
            raise ValueError("backend 'metal' needs macOS on Apple silicon (ExactFormer only); this machine has " + ', '.join(have + ['jax']))
        return backend
    if backend == 'tpu' and 'tpu' not in have and not os.environ.get('FFBP_FORCE_TPU_KERNELS'):
        raise ValueError("backend 'tpu' needs JAX on a Cloud TPU; this machine has " + ', '.join(have + ['jax'])
                         + (f" (the JAX probe failed: {_PROBE_ERRORS['tpu']})" if 'tpu' in _PROBE_ERRORS else ''))
    return backend


_DEVICE_CLASSES = {}       # the device class of each backend (_device_class), detected once per process


def _device_class(backend):
    """The device class the factorized former's default plan is looked up by (ffbp2._DEFAULT_PLANS):

        cpu-x86_64, cpu-arm64          the host's architecture (cpu-<machine> for another)
        cuda-<major>.<minor>           the compute capability of CuPy's current device: cuda-8.0 an A100, cuda-8.9
                                       an L4, cuda-9.0 an H100
        tpu-v5e, tpu-v6e               JAX's device kinds 'TPU v5 lite' and 'TPU v6 lite' (tpu-<kind> for another;
                                       tpu-on-<platform> for the TPU kernels where JAX has no TPU)
        jax-gpu, jax-cpu, jax-tpu      the jax backend, by the platform of JAX's default device

    backend: 'cpu', 'cuda', 'jax', 'tpu', 'metal' (whose factorized former is the cpu's) or 'auto' (resolved).
    Detected once per process: per CUDA device, and per platform of JAX's default device."""
    b = _resolved(backend) if backend == 'auto' else backend
    b = 'cpu' if b == 'metal' else b
    if b == 'cuda':
        import cupy
        key = ('cuda', int(cupy.cuda.runtime.getDevice()))
    elif b == 'jax':
        import jax
        plat = (_default_device_platform(jax) or str(jax.devices()[0].platform)).lower()
        key = ('jax', 'gpu' if plat in ('cuda', 'rocm') else plat)
    elif b in ('cpu', 'tpu'):
        key = (b,)
    else:
        raise ValueError(f'unknown backend {backend!r}: one of {", ".join(map(repr, BACKENDS))}')
    hit = _DEVICE_CLASSES.get(key)
    if hit is None:
        hit = _DEVICE_CLASSES[key] = _detect_class(key)
    return hit


def _detect_class(key):
    if key[0] == 'cpu':
        m = platform.machine().lower() or 'unknown'
        m = 'x86_64' if m in ('x86_64', 'amd64', 'x64') else 'arm64' if m in ('arm64', 'aarch64') else m
        return f'cpu-{m}'
    if key[0] == 'cuda':
        import cupy
        p = cupy.cuda.runtime.getDeviceProperties(key[1])
        return f"cuda-{int(p['major'])}.{int(p['minor'])}"
    if key[0] == 'jax':
        return f'jax-{key[1]}'
    import jax
    try:
        tpus = jax.devices('tpu')
    except RuntimeError:                     # (no TPU: the kernels forced onto another device, FFBP_FORCE_TPU_KERNELS)
        tpus = []
    if not tpus:
        return f'tpu-on-{str(jax.devices()[0].platform).lower()}'
    kind = str(getattr(tpus[0], 'device_kind', '')).lower().strip()
    kind = kind[3:].strip() if kind.startswith('tpu') else kind
    kind = re.sub(r'\s+lite$', 'e', kind)                     # 'TPU v5 lite' -> v5e, 'TPU v6 lite' -> v6e
    return 'tpu-' + (re.sub(r'\s+', '-', kind) or 'unknown')


def _pmax_arg(pmax):
    """pmax as the formers take it: 'auto', or a passband fraction between 0 and 1 (-> float)."""
    if isinstance(pmax, str) and pmax == 'auto':
        return pmax
    if isinstance(pmax, numbers.Real) and not isinstance(pmax, (bool, np.bool_)) and 0.0 < float(pmax) < 1.0:
        return float(pmax)
    raise ValueError(f"pmax must be 'auto' or a passband fraction between 0 and 1 (0.4 is 0.5.0's plan), got {pmax!r}")


def _resolve_plan(backend, pmax='auto', weighted=False):
    """The factorized former's plan on a backend: dict(pmax: the passband fraction of its decimation filters, atten:
    their attenuation (dB), device_class (_device_class), source: 'table' (the class's entry of
    ffbp2._DEFAULT_PLANS), 'common' (ffbp2._COMMON_PLAN, a class the table does not list), 'weighted'
    (ffbp2._BASE_PLAN, 0.5.0's plan, which 'auto' keeps for a former with an aperture weight: weighted=True) or
    'explicit' (pmax given as a number, which every former takes as it is)). ImageFormer may then take 0.5.0's plan
    where the device's passband would decimate the pulses less in all (source 'guard', _guarded_plan)."""
    from . import ffbp2
    pmax = _pmax_arg(pmax)
    cls = _device_class(backend)
    if pmax != 'auto':
        value, source = pmax, 'explicit'
    elif weighted:
        value, source = float(ffbp2._BASE_PLAN), 'weighted'
    elif cls in ffbp2._DEFAULT_PLANS:
        value, source = float(ffbp2._DEFAULT_PLANS[cls]), 'table'
    else:
        value, source = float(ffbp2._COMMON_PLAN), 'common'
    return dict(pmax=value, atten=float(ffbp2._PLAN_ATTEN), device_class=cls, source=source)


def _guarded_plan(plan, wide, base):
    """The guard on the pulse decimation: (plan record, products) for a plan record of the table or the common plan
    whose plan `wide` decimates the pulses less in all than the plan `base` at 0.5.0's passband, the product of its
    levels' pulse decimations (the input pulses one final subaperture spans) being below base's. That happens where
    a level's pulse filter, longer at a wider passband, exceeds its axis and make_plan leaves that level undecimated
    (D = 1): on a short aperture, and on long ones at some grids, where the last level's pulse axis is short (a
    78,269-pulse Capella spotlight at 2,048 and 4,096 pixels: 524 against 696, 520 against 688). 0.5.0's plan then,
    with source 'guard' and the two products (wide's, base's); (plan, None) otherwise. On a 2,048-pulse cut of the
    Panama collection (50 at 0.7 against 0.4's 224) the wide plan was slower than 0.5.0's on every device timed;
    where a level falls back to 1 but the wide plan still decimates more in all (6,000 pulses gated by the cuda
    former: 200, 1, 3 against 133, 2, 1) it formed in the same time, and is kept."""
    from . import ffbp2
    pw, pb = ffbp2.pulse_plan(wide)[1], ffbp2.pulse_plan(base)[1]
    if pw >= pb:
        return plan, None
    return dict(plan, pmax=float(ffbp2._BASE_PLAN), source='guard'), (int(pw), int(pb))


_PLAN_WHY = dict(table='the default of this device class',
                 common='the common default, for a device class without an entry of its own',
                 weighted="0.5.0's plan, the default with an aperture weight",
                 guard="0.5.0's plan, the default where the device's passband would decimate the pulses less in all "
                       "(a level's pulse filter longer than its axis)",
                 explicit='pmax given')


def _plan_where(cls):
    kind, _, rest = cls.partition('-')
    if kind == 'cpu':
        return 'cpu, ' + ('x86-64' if rest == 'x86_64' else rest)
    if kind == 'cuda':
        return f'cuda, compute capability {rest}'
    if kind == 'tpu':
        return f'tpu kernels on {rest[3:]}' if rest.startswith('on-') else f'tpu, TPU {rest}'
    if kind == 'jax':
        return f'jax on {rest}'
    return cls


def _plan_note(plan, what='plan', declined=None, prods=None):
    """A plan of _resolve_plan in words, e.g. 'plan: passband 0.6, 70 dB filters (cuda, compute capability 8.9; the
    default of this device class)'; `what` names it ('plan of every patch': a mosaic's). declined, prods: the
    guard's (the device's passband it did not take; the products of the pulse decimations at that passband and at
    0.4, _guarded_plan)."""
    why = _PLAN_WHY[plan['source']]
    if plan['source'] == 'guard' and declined is not None and prods is not None:
        why = (f"0.5.0's plan: at this device's passband, {declined:g}, the levels' pulse decimations would "
               f"multiply to {prods[0]} against 0.4's {prods[1]}, a level's pulse filter being longer than its axis")
    return f"{what}: passband {plan['pmax']:g}, {plan['atten']:g} dB filters ({_plan_where(plan['device_class'])}; {why})"


def _plans_note(plans):
    """The plans of a mosaic's patches (ImageFormer.plan of each; None for none formed) in one note: the plan of
    every patch, or how many patches took each passband."""
    plans = [p for p in plans if p is not None]
    if not plans:
        return None
    groups = {}
    for p in plans:
        groups.setdefault((p['pmax'], p['source']), []).append(p)
    if len(groups) == 1:
        return _plan_note(plans[0], 'plan of every patch')
    parts = [f"{len(v)} at passband {pm:g} ({_PLAN_WHY[src]})" for (pm, src), v in sorted(groups.items())]
    return (f"plans of the patches, {plans[0]['atten']:g} dB filters ({_plan_where(plans[0]['device_class'])}): "
            + '; '.join(parts))


def _cpu_patches_note(info, first, backend, precision):
    """The note of a mosaic on 'cuda' some of whose patches (form_mosaic's info) the cpu backend formed, or None: which ones, by
    first(q), the first pixel (i, j) of patch q."""
    moved = [q for q in info if q.get('plan') is not None and q['plan']['device_class'].startswith('cpu')]
    if backend != 'cuda' or not moved:
        return None
    where = ', '.join('({}, {})'.format(*first(q)) for q in moved[:12]) + (', ...' if len(moved) > 12 else '')
    what = 'the image' if len(info) == 1 else f"{'all' if len(moved) == len(info) else len(moved)} of its {len(info)} patches"
    return (f"backend 'auto': the GPU's shared memory cannot hold the cuda kernels' tables for {what} (a small scene of a wide band), "
            f"which the cpu backend formed{' at float32' if precision != 'float32' else ''}"
            + ('' if len(moved) == len(info) else f': those that begin at pixels {where}'))


def _check_history(S, P=None, name='phase history', finite=True):
    """S [P, K] complex (numpy or cupy) with at least 2 pulses and 2 samples, all finite (finite=False: the scan
    for NaN and inf is left to the caller); -> S unchanged (a CuPy
    array of another GPU than the current one: its copy here). Real or integer samples are refused (an I/Q pair
    interleaved along the last axis is S[..., 0] + 1j * S[..., 1])."""
    if not hasattr(S, 'ndim'):
        S = np.asarray(S)
    if S.ndim != 2:
        raise ValueError(f'{name} must be 2-D [pulses, samples], got shape {tuple(S.shape)}')
    if S.dtype.kind != 'c':
        raise TypeError(f'{name} must be complex (complex64 or complex128), got {S.dtype}')
    if P is not None and S.shape[0] != P:
        raise ValueError(f'{name} has {S.shape[0]} pulses but there are {P} antenna positions')
    if S.shape[0] < 2 or S.shape[1] < 2:
        raise ValueError(f'{name} needs at least 2 pulses and 2 samples, got shape {tuple(S.shape)}')
    if not isinstance(S, np.ndarray):
        from ._xp import here
        S = here(S)                                 # a CuPy history of another GPU
    # a sum per block of rows: one pass, no full-size temporary
    for i in range(0, S.shape[0] if finite else 0, 4096):
        if not np.isfinite(complex(S[i:i + 4096].sum())):
            _non_finite(S, i, name)
    return S


def _non_finite(S, i, name='phase history'):
    first = i + int(np.argmax((~np.isfinite(S[i:i + 4096])).any(1)))
    raise ValueError(f'{name} has non-finite samples (NaN or inf), the first in pulse {first}; '
                     'zero them (S[~np.isfinite(S)] = 0) or drop the pulses')


def _check_finite_rows(S, name='phase history'):
    """_check_history's scan of a host history for NaN and inf, its blocks of 4096 rows summed on all cores: the
    same sums and the same error, naming the first non-finite pulse."""
    from .patches import _rows
    ok = np.ones(-(-S.shape[0] // 4096), bool)

    def blk(sl):
        ok[sl.start // 4096] = np.isfinite(complex(S[sl].sum()))
    _rows(blk, S.shape[0], chunk=4096)
    if not ok.all():
        _non_finite(S, 4096 * int(np.argmin(ok)), name)


def _check_positions(a, name='antenna positions', P=None):
    """a [P, 3] finite float64, at least 2 rows (P of them when given)."""
    a = np.asarray(a, np.float64)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f'{name} must be [pulses, 3], got shape {a.shape}')
    if P is not None and len(a) != P:
        raise ValueError(f'{name}: {len(a)} rows for {P} pulses')
    if len(a) < 2:
        raise ValueError(f'{name}: at least 2 pulses are needed, got {len(a)}')
    if not np.isfinite(a).all():
        raise ValueError(f'{name}: non-finite values (NaN or inf)')
    return a


def _check_flag(name, v, on='a Taylor window, nbar 4, 35 dB', off='no window'):
    """An option that is True or False (NumPy's, 1 and 0 too) and nothing else: a name such as 'uniform' or 'none' would
    count as True. -> bool."""
    if np.ndim(v) == 0 and v in (True, False):
        return bool(v)
    raise TypeError(f'{name} must be True ({on}) or False ({off}), got {v!r}')


def _check_grid(nx, ny, spx, spy, e1, e2):
    """Pixel counts (positive integers), spacings (positive) and the axes (orthonormal 3-vectors) -> nx, ny (int),
    e1, e2 (float64)."""
    for n, v in (('nx', nx), ('ny', ny)):
        if np.ndim(v) != 0 or not np.isfinite(v) or v < 1 or int(v) != v:
            raise ValueError(f'{n} must be a positive integer, got {v!r}')
    for n, v in (('spx', spx), ('spy', spy)):
        if not np.isfinite(v) or v <= 0:
            raise ValueError(f'{n} must be a positive spacing in meters, got {v!r}')
    e1, e2 = np.asarray(e1, np.float64), np.asarray(e2, np.float64)
    if e1.shape != (3,) or e2.shape != (3,):
        raise ValueError(f'e1 and e2 must be 3-vectors, got shapes {e1.shape} and {e2.shape}')
    if abs(e1 @ e1 - 1) > 1e-6 or abs(e2 @ e2 - 1) > 1e-6 or abs(e1 @ e2) > 1e-6:
        raise ValueError(f'e1 and e2 must be orthonormal (unit length, perpendicular), got {e1.tolist()} and {e2.tolist()}')
    _mem.check_image(nx, ny)
    return int(nx), int(ny), e1, e2


def _warn_if_low(fmin, df, K):
    """A FastSARWarning for a band under 1 MHz: no radar's, but frequencies given in GHz or MHz for Hz."""
    if float(fmin) + float(df) * K < 1e6:
        _warnings.warn(f'the band runs from {float(fmin):g} to {float(fmin) + float(df) * (K - 1):g} Hz: fmin and df are in Hz '
                       '(9.6 GHz is 9.6e9); the image of a band given in GHz or MHz is meaningless')


def _tpu_caps(plan):
    """The level-kernel caps that ImageFormer's retries found for this plan in this process (_WIN_CAPS, _SEG_CAPS)."""
    from . import ffbp2
    sig = ffbp2.plan_signature(plan)
    return dict(win_cap=_WIN_CAPS.get(sig), seg_cap=_SEG_CAPS.get(sig))


def _jax_group(plan, K):
    """First-level children per group on a TPU: memory.TPU_GROUP (groups of 4 are as fast as 8; docs/performance.md),
    halved until the program's need (memory.tpu_need: the history's planes as the device holds them, the first level's
    temporaries for the group, the image) fits in the device's memory limit. The limit, not the memory free at this
    moment, so that patches of a mosaic with equal plans get equal groups (and share a program) however many histories
    the workers have staged. FASTSAR_TPU_GROUP overrides it; ImageFormer halves it again if the device still runs out
    of memory."""
    forced = _mem._env_number('FASTSAR_TPU_GROUP', 1)
    if forced:
        return forced
    hbm, caps = _mem.tpu_capacity(), _tpu_caps(plan)
    ng = _mem.TPU_GROUP
    while ng > 1 and _mem.tpu_need(plan, K, ng, **caps)['total'] > hbm:
        ng //= 2
    return ng


def _tpu_refuse(P, K, plan):
    """The tpu backend's memory limit (docs/platforms.md), checked from the plan before the device is used: the
    program's need with one first-level child per group (memory.tpu_need: the history's planes as the device holds
    them, the plan's arrays, the first level's temporaries, the image), the smallest group, which _jax_group falls
    back to, against the device's limit (memory.tpu_capacity). Where it does not fit it raises the MemoryError that the
    formation would, before a program is compiled or an array uploaded. A history this model passes and the device
    still refuses raises the same error when it is uploaded or formed (ImageFormer._upload, _form_image)."""
    need = _mem.tpu_need(plan, K, 1, **_tpu_caps(plan))['total']
    cap = _mem.tpu_capacity()
    if need > cap:
        raise MemoryError(f'tpu: the phase history ({_mem._gb(8.0 * P * K)} as float32 planes) and one first-level '
                          f'child do not fit in device memory; this needs about {_mem._gb(need)}, the device\'s limit '
                          f'is {_mem._gb(cap)}. The tpu backend holds the whole history on the device (it does not '
                          'stream). Use the cuda or cpu backend (both stream or read the history in place), a device '
                          'with more memory, or fewer pulses.')


def final_weights(plan, weight, P, grad=False, points=None, nodes=3, first=0):
    """Weight of each final subaperture at each final tile [ntiles, Pf] (float32), for ImageFormer's aperture_weight:
    weight(points [m, 3], pulses [n] int) -> [n, m], the per-pulse weights at the tile centers, averaged over the
    pulses that each final subaperture spans (its center on the input pulse axis composed through the levels'
    decimations, width the product of the decimation factors) by 3-point Gauss-Legendre quadrature (nodes=1: the
    center pulse alone). grad=True also returns the gradient along e1 and e2 (per metre) at the tile centers:
    [3, ntiles, Pf], by central differences of the center-pulse weights at four points half a tile away, the four
    point sets in one call of weight. The quadrature sum is written out rather than a BLAS product: a mosaic calls
    this on several prefetch threads at once, and each BLAS call there started a thread pool the size of the host.
    first: the collection is the P pulses from pulse `first` of the plan's (zero pulses around them: ImageFormer's
    padded=)."""
    if nodes not in (1, 3):
        raise ValueError(f'final_weights: nodes must be 1 or 3, got {nodes!r}')
    cen = np.asarray(plan['final']['cen'], np.float64)
    if grad:
        h1, h2 = 0.5 * plan['T'] * plan['spx'], 0.5 * plan['T'] * plan['spy']
        e1, e2 = np.asarray(plan['e1'], np.float64), np.asarray(plan['e2'], np.float64)
        w0 = final_weights(plan, weight, P, points=cen, first=first)
        m = len(cen)
        wq = final_weights(plan, weight, P, points=np.concatenate([cen + h1 * e1, cen - h1 * e1, cen + h2 * e2, cen - h2 * e2]), nodes=1,
                           first=first)
        return np.stack([w0, (wq[:m] - wq[m:2 * m]) / (2 * h1), (wq[2 * m:3 * m] - wq[3 * m:]) / (2 * h2)]).astype(np.float32)
    q = cen if points is None else points
    idx, D = np.arange(plan['final']['P'], dtype=np.float64), 1.0
    for lv in reversed(plan['levels']):
        idx = lv['Dp'] * idx + float(lv['pidx'][0])
        D *= lv['Dp']
    # pulse p covers [p - 1/2, p + 1/2); a subaperture spans [idx - D/2, idx + D/2] within the collection
    a = np.clip(idx - D / 2, first - 0.5, first + P - 0.5); b = np.clip(idx + D / 2, first - 0.5, first + P - 0.5)
    if nodes == 1:
        t, gw = np.array([0.0]), np.array([1.0])
    else:
        t, gw = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)]), np.array([5.0, 8.0, 5.0]) / 18.0
    nodes_ = np.clip(np.rint(0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * t[None, :]), first, first + P - 1).astype(np.int64)
    U, inv = np.unique(nodes_.ravel(), return_inverse=True)
    W = np.asarray(weight(q, U), np.float64)[inv].reshape(len(idx), len(t), -1)    # [Pf, nodes, npoints]
    # a subaperture centered beyond the collection holds the filter tails of the edge pulses (the decimators run m
    # outputs past each end): it takes the weight of the nearest pulse (its nodes clip to it), not zero
    m = gw[0] * W[:, 0]
    for k in range(1, len(t)):
        m = m + gw[k] * W[:, k]                                                     # [Pf, npoints]
    return np.ascontiguousarray(m.T, np.float32)


def _jax_runtime_error():
    """The exception type JAX raises for a failed computation (JaxRuntimeError; XlaRuntimeError in older releases)."""
    import jax
    err = getattr(jax.errors, 'JaxRuntimeError', None)
    if err is None:
        from jaxlib.xla_extension import XlaRuntimeError as err
    return err


def _to_host(dev):
    """A complex64 host copy of a device image through pinned memory, several times faster than a copy into pageable
    memory (0.03 s against 0.2 s for an 860 MB image). The block comes from CuPy's pinned pool, which keeps it for
    the next image once this one is released (the returned image is itself page-locked memory while it is held),
    and serves an image of another size within a factor of two (memory._pinned_reused: locking 860 MB anew takes
    most of a second); FASTSAR_PINNED=0 restores the plain copy."""
    import cupy as cp
    if _mem._env_choice('FASTSAR_PINNED', '1', {'0', '1'}) == '0':
        return cp.asnumpy(dev).astype(np.complex64, copy=False)
    dev = cp.ascontiguousarray(dev.astype(cp.complex64, copy=False))
    mem = _mem._pinned_reused(dev.nbytes, 'image')
    host = np.frombuffer(mem, np.complex64, dev.size).reshape(dev.shape)
    dev.get(out=host)
    return host


_FINITE_PEAK = []


def _jax_image(re, im, scale, check):
    """The host image of a JAX program's real and imaginary parts [nx, ny] (device arrays) and the history's scale:
    (image complex64, finite). finite (check True): whether every pixel of that image is finite, tested on the
    device before the parts come to the host, with the verdict a test of the host image gives (in 0.5.0
    np.isfinite over the image, 0.1 to 0.15 s per 100 Mpixels on one core): the parts are all finite, and the
    largest of them times the scale, by the image's own arithmetic, does not overflow (the rounding of a product is
    monotonic, so no smaller part's does). None where check is False."""
    finite = None
    if check:
        if not _FINITE_PEAK:
            import jax
            import jax.numpy as jnp
            # one number comes to the host: the largest part, or inf where a part is not finite
            _FINITE_PEAK.append(jax.jit(lambda a, b: jnp.where(
                jnp.isfinite(a).all() & jnp.isfinite(b).all(), jnp.maximum(jnp.abs(a).max(), jnp.abs(b).max()),
                jnp.inf)))
        m = np.asarray(_FINITE_PEAK[0](re, im)).astype(np.dtype(re.dtype)).reshape(1)
        with np.errstate(over='ignore', invalid='ignore'):       # (the image's own product warns where it overflows)
            finite = bool(np.isfinite(m).all() and np.isfinite(((m + 1j * m) * scale).astype(np.complex64)).all())
    return ((np.asarray(re) + 1j * np.asarray(im)) * scale).astype(np.complex64), finite


def _gate_plan(ant, ref, fmin, df, K, nx, ny, spx, spy, e1, e2):
    """The range gate of an nx x ny image centered on the origin, as the mosaic's patches are gated
    (patches.patch_history): the spectrum is padded by a guard of an eighth of the band on either side, each
    pulse's inverse transform (range bins of c / (2 Kp df), about the pulse's reference range) is cut to the N bins
    the image's points span over the aperture with a margin, and the transform back is kept over the band and the
    guards, tapered to 0 across them. -> dict(npl: samples padded below, Kp: padded length, N: bins kept, k0, k1:
    the samples of the gated spectrum kept, taper [k1 - k0] float32 (with the scale Kp / N), fmin, df: of the
    gated history)."""
    from scipy.fft import next_fast_len
    from .patches import _taper
    C = 299792458.0
    band = (fmin, fmin + (K - 1) * df)
    guard = 0.125 * (band[1] - band[0])
    npl = int(np.ceil(guard / df))
    Kp = next_fast_len(K + 2 * npl)
    idx = np.unique(np.linspace(0, len(ant) - 1, min(len(ant), 257)).astype(np.int64))
    a = ant[idx]
    r0 = np.linalg.norm(a, axis=1) if ref is None else np.asarray(ref, np.float64)[idx]
    t = np.linspace(-0.5, 0.5, 5)
    pts = ((t * nx * spx)[:, None, None] * e1 + (t * ny * spy)[None, :, None] * e2).reshape(-1, 3)
    half = np.abs(np.linalg.norm(pts[None] - a[:, None], axis=2) - r0[:, None]).max() + 6 * C / (2 * guard)
    N = next_fast_len(2 * int(np.ceil(half * 2 * Kp * df / C)))
    N += N % 2
    df2, f0 = Kp * df / N, fmin - npl * df
    T = _taper(f0 + df2 * np.arange(N), band, guard)
    keep = np.nonzero(T > 0)[0]
    k0, k1 = int(keep[0]), int(keep[-1]) + 1
    return dict(npl=npl, Kp=int(Kp), N=int(N), k0=k0, k1=k1, taper=(T[k0:k1] * (Kp / N)).astype(np.float32),
                fmin=float(f0 + k0 * df2), df=float(df2))


_CUT = threading.local()     # .on: the caller zeroes what lies beyond the samples' range period (form_cphd)


class _beyond_is_cut:
    """with _beyond_is_cut(on): this thread's formers do not warn of a grid deeper than the range period."""

    def __init__(self, on=True):
        self.on = on

    def __enter__(self):
        self.was, _CUT.on = getattr(_CUT, 'on', False), self.on

    def __exit__(self, *exc):
        _CUT.on = self.was


def _warn_if_deep(ant, df, nx, ny, spx, spy, e1, e2, polar=False):
    """A warning where the grid spans more range from one pulse than the samples resolve without ambiguity, c / (2 df):
    exact backprojection refuses such a grid, the factorized former repeats the scene on it, and polar format's range gate
    may keep the repetition and drop the scatterer (polar=True)."""
    period = 299792458.0 / (2.0 * df)
    if getattr(_CUT, 'on', False) or np.hypot((nx - 1) * spx, (ny - 1) * spy) <= period:
        return
    from .exact import _distance_to_rectangle
    e1, e2 = np.asarray(e1, np.float64), np.asarray(e2, np.float64)
    x0 = -(nx / 2.0) * spx * e1 - (ny / 2.0) * spy * e2
    a, b = (nx - 1) * spx, (ny - 1) * spy
    near = _distance_to_rectangle(ant, x0, e1, e2, 0.0, a, 0.0, b)
    far = np.linalg.norm(np.array([x0 + u * e1 + v * e2 for u in (0.0, a) for v in (0.0, b)])[None] - ant[:, None], axis=2).max(1)
    span = float((far - near).max())
    if span > period:
        seen = ('a scatterer can appear about that far from its place in range, and not at its place' if polar else
                'every scatterer appears again about that far from its place in range, as a ghost that can be nearly as strong')
        _warnings.warn(f'{"polar format: " if polar else ""}the grid spans up to {span:.1f} m of range from one pulse, more than the '
                       f'{period:.1f} m, c / (2 df), that the samples resolve without ambiguity: {seen}. Form a smaller grid (or several), or use samples spaced more finely in frequency')


class _Turn:
    """What makes the calls of one former take turns: they share its work buffers, its programs and its device blocks. A
    lock that the same thread may take again; a copy of the former shares the buffers, so it shares the turn."""

    def __init__(self):
        self._lock = threading.RLock()

    def __enter__(self):
        self._lock.acquire()

    def __exit__(self, *exc):
        self._lock.release()

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):                     # a former sent to another process takes turns of its own there
        return _Turn, ()


class _Staged:
    """A phase history staged for a JAX or TPU former (ImageFormer.stage): the host array, its device planes and
    scale, and the program they were padded for. Without planes (hre None) the history stays on the host: as the
    former takes it (gated in range: windowed and checked), or, raw=True, as given, for the jax backend to stream."""
    __slots__ = ('S', 'hre', 'him', 'scale', 'fn', 'raw')

    def __init__(self, S, hre, him, scale, fn, raw=False):
        self.S, self.hre, self.him, self.scale, self.fn, self.raw = S, hre, him, scale, fn, raw


class ImageFormer:
    """Factorized backprojection set up once for a collection geometry and output grid, then called on phase
    histories:  former = ImageFormer(ant, fmin, df, K, nx, ny, spx, spy, e1, e2); img = former(S).

    Building plans the tiles and filters, computes the float64 geometry and compiles the kernels; each call then
    performs only the image formation. Reuse one former for repeated images of the same geometry (or for timing);
    a different antenna path needs a new former. Arguments as for form_image (those after e2 by keyword only), and
    aperture_weight(points [m, 3], pulses [n]) -> W [n, m]: a per-pixel weight of pulses (int indices) (a stripmap aperture window), applied
    in the final stage as the mean weight of each final subaperture's pulses at each final tile's center, with its
    first-order variation across the tile (final_weights), and
    ref [P]: the range (one way) each pulse is referenced to, when it is not |ant| (the distance to the origin):
    a bistatic collection's half path |tx| / 2 + |rcv| / 2, or a reference point other than the origin.
    range_gate: the phase history gated in range to the image's swath before formation (each pulse's inverse
    transform, the range bins about the reference range that the image and a margin span, transformed back: fewer
    samples over the same band, and a first level that decimates less). 'auto': where the cuda backend's first
    level could not otherwise hold its filter window in the GPU's shared memory (an image narrow in range from a
    wide-band collection); True: wherever the gate keeps less than half of the samples; False: never. The image
    equals the ungated one to the former's accuracy (docs/precision.md: a cuda image gated by 'auto' lies -56 to
    -62 dB from the ungated cpu image, and at rounding from a cpu image gated too). On the cuda backend the gate runs on the device in blocks
    sized to the memory that is free, and on the host on all cores when other work has filled the device (the
    note then says so). former.range_gate: None, or dict(K, kept, note).
    backend='auto' on a machine with an Nvidia GPU takes the cuda backend, except where its final stage cannot hold
    the plan's tables in the GPU's shared memory (more than about 200 frequency samples per final tile: a short cut
    of a wide-band collection, whose plan decimates the samples little), or its first level the filter window that
    range_gate would have cut (with an aperture_weight, or range_gate=False); the former is then built on the cpu
    backend at float32, and former.fallback says so (None otherwise). backend='cuda' refuses such a plan with a
    ValueError that names the other backends.
    pmax: the passband fraction of the decimation filters (70 dB). 'auto' (default): the default of the device class
    (_device_class; the cpu backend's where backend='auto' takes the cpu as above), or the common default for a
    device class without an entry of its own (ffbp2._DEFAULT_PLANS, ffbp2._COMMON_PLAN), 0.4 on every class in 1.0;
    where a class's passband is wider, 0.5.0's plan, 0.4, with an aperture_weight (applied per final subaperture,
    whose span in pulses a wider passband lengthens: on a 2025 Capella stripmap 0.6 lost 1.5 dB against 0.4, 0.7 4.7
    dB), and where the device's passband would decimate the pulses less in all than 0.4 (the product of the levels'
    pulse decimations below 0.4's, where a level's pulse filter is longer than its axis and leaves that level
    undecimated: a short aperture, or a long one at some grids; such a plan forms more slowly). A number between 0
    and 1: that passband on every device (0.4 gives 0.5.0's images). former.pmax: the passband taken; former.plan:
    dict(pmax, atten, device_class, source: 'table', 'common', 'weighted', 'guard' or 'explicit'); former.plan_note:
    the plan in words."""

    _padded = None              # _MosaicFormer's padded= (patches.form_mosaic)
    _auto = False               # _MosaicFormer's auto=: 'cuda' was chosen by 'auto', and may give way to the cpu
    _deep = True                # warn of a grid deeper than the range period (a mosaic's patches are cut to their own ranges)

    def __init__(self, ant, fmin, df, K, nx, ny, spx, spy, e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0), *, backend='auto',
                 precision='float32', window=True, T='auto', levels=None, pmax='auto', target_db=-40.0, aperture_weight=None,
                 ref=None, range_gate='auto'):
        from . import ffbp2
        window = _check_flag('window', window)
        pmax = _pmax_arg(pmax)
        padded = self._padded
        self.ant = _check_positions(ant)
        self.P, self.K = self.ant.shape[0], int(K)
        # what a float32 former of the same grid is built from, where a float16 image overflows (_float32): the
        # passband this former takes (set with the plan below), so that the float32 former's plan is its own
        self._rebuild = ((ant, fmin, df, K, nx, ny, spx, spy, e1, e2),
                         dict(window=window, pmax=pmax, target_db=target_db, aperture_weight=aperture_weight, ref=ref,
                              range_gate=range_gate, **({} if padded is None else dict(padded=padded))))
        self._f32 = None
        self._turn = _Turn()                 # calls of this former take turns (__call__)
        self._device = None                  # (cuda: the device it was made on, where its calls run)
        if self.K < 2:
            raise ValueError(f'K must be at least 2 frequency samples, got {K}')
        if not (np.isfinite(fmin) and np.isfinite(df) and fmin > 0 and df > 0):
            raise ValueError(f'fmin and df must be positive frequencies in Hz, got {fmin!r} and {df!r}')
        _warn_if_low(fmin, df, self.K)
        self.window = window
        col = Collect(fmin=float(fmin), df=float(df), K=self.K, ant=self.ant, res=0.5)
        nx, ny, e1, e2 = _check_grid(nx, ny, spx, spy, e1, e2)
        if self._deep:
            _warn_if_deep(self.ant, float(df), nx, ny, spx, spy, e1, e2)
        b = _backend(backend)
        self.backend = 'cpu' if b == 'metal' else b          # no Metal kernels for the factorized former
        self._weighted = aperture_weight is not None
        self._take_plan(pmax)
        self.precision = precision
        self.predicted_error_db = None
        tile_auto = T == 'auto'
        if T == 'auto':
            fmax = float(fmin) + self.K * float(df)
            if self.backend == 'cuda' and precision == 'float16':
                T, err = 32, ffbp2.final_phase_error(self.ant, fmax, nx, ny, spx, spy, e1, e2, 32)
                if err > target_db:
                    _warnings.warn(f'cuda float16 needs T=32, predicted error {err:.1f} dB misses target {target_db:.1f} dB; '
                                   "use precision='float32' for this geometry")
            else:
                T, err = ffbp2.choose_T(self.ant, fmax, nx, ny, spx, spy, e1, e2, target_db)
                if err > target_db:
                    _warnings.warn(f'predicted error {err:.1f} dB at T={T} misses target {target_db:.1f} dB '
                                   '(short range for this pixel size)')
                if self.backend == 'cpu' and T == 32 and platform.machine() in ('arm64', 'aarch64'):
                    # NEON's four lanes make the 32-pixel tile's final stage the slower one; 16 is also more accurate
                    T, err = 16, ffbp2.final_phase_error(self.ant, fmax, nx, ny, spx, spy, e1, e2, 16)
            self.predicted_error_db = float(err)
        self.T = T
        # levels=None: three, or more where three cannot split a long side into final tiles (factors up to 8)
        nlev = 3 if levels is None else levels
        if ref is not None and np.shape(ref) != (self.P,):
            raise ValueError(f'ref must hold one range per pulse ({self.P}), got shape {np.shape(ref)}')
        if ref is not None and not np.all(np.isfinite(ref)):
            raise ValueError('ref has non-finite values')
        if range_gate not in ('auto', True, False):
            raise ValueError(f"range_gate must be 'auto', True or False, got {range_gate!r}")

        if padded is not None and (aperture_weight is None or levels is None or len(padded[2]) != levels
                                   or not 0 <= padded[0] <= self.P - padded[1]):
            raise ValueError('padded=(first, count, pulse) goes with an aperture_weight, the levels of the plan that '
                             f'pulse is from and an aperture within the {self.P} pulses, got {padded!r}')

        def planned(col, nlev, pm=None):
            while True:
                try:
                    return ffbp2.make_plan(col, nx, ny, spx, spy, T=T, nlev=nlev, pmax=self.pmax if pm is None else pm,
                                           e1=e1, e2=e2, pulse=padded and padded[2]), nlev
                except ValueError as e:
                    if levels is not None or 'cannot split' not in str(e) or nlev >= 8:
                        raise
                    nlev += 1

        def guarded(col, nlev):
            # the plan taken, or 0.5.0's where a passband of the table (or the common plan) wider than 0.5.0's would
            # decimate the pulses less in all than 0.5.0's plan (_guarded_plan): decided on this plan
            plan, nlev = planned(col, nlev)
            if self.plan['source'] in ('table', 'common') and self.pmax > ffbp2._BASE_PLAN:
                base, nb = planned(col, nlev, ffbp2._BASE_PLAN)
                rec, prods = _guarded_plan(self.plan, plan, base)
                if prods is not None:
                    self._set_plan(rec, declined=self.pmax, prods=prods)
                    return base, nb
            return plan, nlev
        plan, nlev = guarded(col, nlev)
        ungated = col                                        # (a cuda-only gate is undone where 'auto' takes the cpu)
        self.range_gate = None
        why = None
        if range_gate == 'auto' and self.backend == 'cuda' and aperture_weight is None:
            from . import ffbp_cuda
            if not ffbp_cuda.first_level_fits(plan):
                why = ("the cuda backend's first level could not hold the range filter of a decimation by "
                       f"{plan['levels'][0]['Dk']} in the GPU's shared memory")
        if why or range_gate is True:
            g = _gate_plan(self.ant, ref, float(fmin), float(df), self.K, nx, ny, spx, spy, e1, e2)
            kept = g['k1'] - g['k0']
            if g['N'] < g['Kp'] and kept < (self.K if why else self.K // 2):
                col = Collect(fmin=g['fmin'], df=g['df'], K=kept, ant=self.ant, res=0.5)
                plan, nlev = guarded(col, 3 if levels is None else levels)
                self.range_gate = dict(g, K=self.K, kept=kept, note=(
                    f'range gate: each pulse cut to the {g["N"]} range bins about the image before formation, '
                    f'{kept} samples for {self.K}' + (f' ({why})' if why else '')))
        self.fallback = None
        if (backend == 'auto' or self._auto) and self.backend == 'cuda':
            # the cuda final stage's tables must fit in the GPU's shared memory, which a short cut of a wide-band
            # collection exceeds (more than about 200 frequency samples per final tile), and so must the first level's
            # filter window, which no gate has cut under an aperture weight or range_gate=False: another backend forms it
            from . import ffbp_cuda
            full = ("final stage's tables for {} frequency samples per final tile exceed the GPU's shared memory (a short "
                    'cut of a wide-band collection)' if not ffbp_cuda.final_fits(plan) else
                    f"first level's window for a range decimation by {plan['levels'][0]['Dk']} exceeds the GPU's shared "
                    'memory (a small image of a wide-band collection)' if not ffbp_cuda.first_level_fits(plan) else None)
            if full:
                self.backend = 'cpu'
                self._take_plan(pmax)                        # 'auto': the cpu's default plan
                if self.range_gate is not None and range_gate == 'auto':
                    # the gate was for the cuda first level's shared memory: the cpu former takes the history whole
                    col = ungated
                    self.range_gate = None
                if tile_auto and precision == 'float16':
                    # T = 32 was for cuda float16's tensor-core final stage: the cpu former's own tile, as it chooses
                    T, err = ffbp2.choose_T(self.ant, float(fmin) + self.K * float(df), nx, ny, spx, spy, e1, e2,
                                            target_db)
                    self.T, self.predicted_error_db = T, float(err)
                # planned again at the cpu's plan (with its guard); at an unchanged passband and tile, the same plan
                plan, nlev = guarded(col, 3 if levels is None else levels)
                f32 = precision != 'float32'
                precision = self.precision = 'float32'
                self.fallback = (f"backend 'auto': the cuda {full.format(plan['final']['K'])}, so the image is formed on the "
                                 'cpu backend' + (' at float32' if f32 else ''))
        self._Kf = plan['levels'][0]['K']                     # samples per pulse as the former takes them
        self.levels = nlev
        self._plan = plan
        coll = ffbp2.collection_arrays(plan, self.ant, ref)
        wspan = dict(P=self.P) if padded is None else dict(P=int(padded[1]), first=int(padded[0]))
        wf = None if aperture_weight is None else final_weights(plan, aperture_weight, grad=os.environ.get('FASTSAR_WEIGHT_GRAD', '1') == '1', **wspan)
        if window:
            self.wp, self.wk = _window(self.P, self.K)
        if self.backend == 'cuda':
            from . import ffbp_cuda
            if precision not in ('float32', 'float16'):
                raise ValueError("cuda precision: 'float32' or 'float16'")
            if precision == 'float16' and T != 32:
                raise ValueError('cuda float16 uses the tensor-core final stage, which is built for T=32')
            self._device = int(ffbp_cuda.cp.cuda.Device().id)
            self._form = ffbp_cuda.make_ffbp_cuda(plan, coll, final_mode='f16tc' if precision == 'float16' else 'fp32',
                                                  store='f16' if precision == 'float16' else 'fp32', wf=wf)
        elif self.backend == 'cpu':
            from . import ffbp_cpu
            if T not in (16, 32):
                raise ValueError(f'the cpu backend supports T=16 or T=32, not {T}')
            if precision != 'float32':
                raise ValueError("cpu precision: 'float32'")
            self._form = ffbp_cpu.make_ffbp_cpu(plan, coll, wf=wf)
        elif self.backend in ('tpu', 'jax'):
            pol = {'float32': 'fp32_high' if self.backend == 'tpu' else 'fp32', 'three-pass': 'fp32_high',
                   'single-pass': 'fp32_fast', 'float16': 'f16'}.get(precision)
            if pol is None:
                raise ValueError(f'unknown precision {precision!r}')
            filt = 'pallas2' if self.backend == 'tpu' else 'conv'
            if filt == 'pallas2':
                # the TPU holds the whole history: one beyond the device's limit is refused here, before a program is
                # compiled or anything uploaded (the jax backend streams it instead)
                _tpu_refuse(self.P, self._Kf, plan)
            self._pol = pol
            # one compiled program per plan signature: patches of a mosaic with equal shapes and filters share it
            # (with the device arrays that depend on the plan alone: filters, tile geometry)
            self._filt = filt
            ng = _jax_group(plan, self._Kf) if filt == 'pallas2' else 1
            if filt == 'pallas2' and ng < min(_mem.TPU_GROUP, plan['levels'][0]['C']) and not os.environ.get('FASTSAR_TPU_GROUP'):
                _mem._warn(f'tpu: first-level groups of {_mem._nchildren(ng)} instead of {_mem.TPU_GROUP} for lack of device '
                           f'memory, which is slower; full speed needs about {_mem._gb(_mem.full_speed(plan, self._Kf, "tpu")[0])} '
                           f'of TPU memory, the device has {_mem._gb(_mem.tpu_capacity())}')
            self._fn, static = self._program(ng)
            self._arrs = ffbp2.device_arrays(pol, plan, coll, static)
            if wf is not None and padded is not None and wf.ndim == 3:
                # the cpu final stage's factors (ffbp_cpu.make_ffbp_cpu): the gradient along e2 over the weight,
                # left out where the weight is under 1e-6 of the largest of its first-level tile
                import jax.numpy as jnp
                G = plan['levels'][0]['C']
                w0 = wf[0].reshape(G, -1)
                big = np.abs(w0) > 1e-6 * np.maximum(np.abs(w0).max(1, keepdims=True), 1e-30)
                gyr = np.where(big, wf[2].reshape(G, -1) / np.where(w0 == 0, 1, w0), 0.0).astype(np.float32)
                self._arrs['final']['wp'] = jnp.asarray(np.stack([wf[0], wf[1], gyr.reshape(wf[0].shape)]))
            elif wf is not None:
                import jax.numpy as jnp
                self._arrs['final']['w'] = jnp.asarray(wf if wf.ndim == 3 else np.stack([wf, 0 * wf, 0 * wf]))
        else:
            raise ValueError(f'unknown backend {backend!r}')

    def _take_plan(self, pmax):
        """The plan of pmax ('auto' or a number) on this former's backend, 0.5.0's for 'auto' with an aperture
        weight (_resolve_plan)."""
        self._set_plan(_resolve_plan(self.backend, pmax, weighted=self._weighted))

    def _set_plan(self, plan, declined=None, prods=None):
        """former.plan, .pmax, .plan_note (declined, prods: the guard's, _plan_note), and the passband of the float32
        former a float16 overflow builds (_float32), which so takes this plan."""
        self.plan = plan
        self.pmax = plan['pmax']
        self.plan_note = _plan_note(plan, declined=declined, prods=prods)
        self._rebuild[1]['pmax'] = self.pmax

    def stage(self, S):
        """The work of a call that precedes formation, done ahead of it: on the JAX and TPU backends the checks of S,
        its scaling to float32 planes and their upload to the device; former(former.stage(S)) equals former(S).
        A mosaic stages the next patches on its worker threads while one forms. Other backends return S."""
        if self.backend not in ('jax', 'tpu'):
            return S
        from . import ffbp2
        if self.range_gate is None and self._streams():
            # a history the jax backend streams stays on the host as given: windowed block by block as it is sent
            return _Staged(self._raw(S), None, None, None, None, raw=True)
        S = self._host(S) if self.range_gate is None else self._gate(S)
        if self._streams():
            return _Staged(S, None, None, None, None)
        fn = self._fn                        # read once: a call on another thread may put a smaller program in its place
        hre, him, scale = self._upload(S, fn)
        return _Staged(S, hre, him, scale, fn)

    def _upload(self, S, fn=None):
        """The host history scaled, uploaded and padded for the program fn (this former's when None): (hre, him, scale). A
        history whose planes do not fit in device memory raises MemoryError."""
        from . import ffbp2
        fn = self._fn if fn is None else fn
        try:
            hre, him, scale = ffbp2.prepare(self._pol, S, getattr(fn, 'layout', None))
            hre, him = fn.pad(hre, him)
        except Exception as e:
            # a device out of memory, whatever class the runtime raised it as (JaxRuntimeError for a failed
            # computation; a buffer allocation that fails on a TPU has surfaced as a ValueError)
            if 'RESOURCE_EXHAUSTED' not in str(e):
                raise
            raise MemoryError(f'{self.backend}: the phase history ({_mem._gb(8.0 * self.P * self._Kf)} as float32 planes, '
                              f'more once padded for the first-level kernel) does not fit in device memory '
                              f'({_mem._gb(_mem.tpu_capacity())}). Use the cuda or cpu backend (both stream or read the '
                              'history in place), a device with more memory, or fewer pulses.') from e
        return hre, him, scale

    def _host(self, S):
        if not (self.backend == 'cuda' and type(S).__module__.startswith('cupy')):
            S = np.asarray(S)
        if S.shape != (self.P, self.K):
            raise ValueError(f'phase history must be {(self.P, self.K)}, got {S.shape}')
        host = isinstance(S, np.ndarray)
        _check_history(S, finite=not host)
        if host:
            _check_finite_rows(S)                     # (on all cores: one core took seconds per 10 GB)
        if self.window:
            wp, wk = self.wp, self.wk
            if not host:
                import cupy as cp
                S = (S * cp.asarray(wp)[:, None] * cp.asarray(wk)[None, :]).astype(np.complex64)
            else:
                # one complex64 copy, windowed in row blocks on all cores: whole-array products would hold two more
                # copies of a history that is tens of GB for a long spotlight (320,360 pulses by 20,996 samples: 54 GB)
                from .patches import _rows
                out = np.empty(S.shape, np.complex64)

                def blk(sl):
                    np.multiply(S[sl], (wp[sl, None] * wk[None, :]).astype(np.float32), out=out[sl])
                _rows(blk, self.P, chunk=self._chunk_rows(S.shape[1]))
                S = out
        elif host and S.dtype != np.complex64:
            from .patches import _rows
            out = np.empty(S.shape, np.complex64)

            def blk(sl):
                np.copyto(out[sl], S[sl], casting='same_kind')
            _rows(blk, self.P, chunk=self._chunk_rows(S.shape[1]))
            S = out
        else:
            S = S.astype(np.complex64, copy=False)
        if not S.flags.c_contiguous:              # a transposed or strided view (the kernels read rows in place)
            S = S.copy()
        return S

    def _gate(self, S):
        """S [P, K] windowed, checked for non-finite samples and gated in range (_gate_plan) -> [P, K'] complex64
        on the gated frequencies: on the device in pulse blocks for the cuda backend (a CuPy array), in row blocks
        on all cores otherwise (NumPy). On a CUDA device without room for the gate (ffbp_cuda.range_gate: its
        result and one pulse's block within fastsar._xp.cuda_budget) the gate runs on the host as well, the result
        is a NumPy array, and the gate's note says so."""
        K, g = self.K, self.range_gate
        if not type(S).__module__.startswith('cupy'):
            S = np.asarray(S)
        if S.shape != (self.P, K):
            raise ValueError(f'phase history must be {(self.P, K)}, got {S.shape}')
        win = (self.wp, self.wk) if self.window else None
        if self.backend == 'cuda':
            from . import ffbp_cuda
            _check_history(S, finite=False)
            out = ffbp_cuda.range_gate(S, g, win)
            if out is not None:
                return out
            # a device that other work has filled: the gate on the host, on all cores; the former then takes the
            # gated history from the host as it takes any (in blocks, or streamed)
            if 'on the host' not in g['note']:
                g['note'] += (f'; gated on the host: the GPU had {_mem._gb(_mem.cuda_free())} free, less than the '
                              'gate takes there')
            if type(S).__module__.startswith('cupy'):
                S = S.get()
        import scipy.fft as sf
        from .patches import _rows
        _check_history(S)
        out = np.empty((self.P, g['kept']), np.complex64)
        npl, Kp, N, k0, k1, T = g['npl'], g['Kp'], g['N'], g['k0'], g['k1'], g['taper']
        h = N // 2

        def blk(sl):
            z = np.zeros((sl.stop - sl.start, Kp), np.complex64)
            z[:, npl:npl + K] = S[sl] if win is None else S[sl] * (win[0][sl, None] * win[1][None, :])
            q = sf.ifft(z, axis=1, workers=1)
            u = sf.fft(np.concatenate([q[:, :N - h], q[:, Kp - h:]], axis=1), axis=1, workers=1)
            np.multiply(u[:, k0:k1], T, out=out[sl])
        _rows(blk, self.P, chunk=int(max(1, min(64, (1 << 22) // Kp))))
        return out

    def __call__(self, S):
        """S [P, K] complex phase history (numpy, or cupy on the cuda backend), or former.stage(S) -> complex64
        image [nx, ny]. At precision='float16' an image that overflows the half range (non-finite pixels with the
        history scaled to its peak: sums of many pulses and samples on a bright scene) is formed again at float32 on
        the same backend, and former.fallback says so. The pixels are tested on the device, not on the host: the
        cuda former tests its image itself (and raises), and the jax and tpu programs' parts are tested before they
        come to the host (_jax_image).

        Calls of one former from several threads take turns, and each gets the image it would get alone; stage() does
        not wait for a turn, so that the next history can be prepared while one forms."""
        from ._xp import here, on_device
        with self._turn, on_device(self._device):
            return self._call(here(S))

    def _call(self, S):
        if self.precision != 'float16':
            return self._form_image(S)[0]
        try:
            img, finite = self._form_image(S)
        except ValueError as e:                     # (the cuda former's own check, after a second scaling)
            if 'overflowed the half range' not in str(e):
                raise
            img, finite = None, False
        if finite is None:                          # (a path not tested on its device: the host's test)
            finite = bool(np.isfinite(img).all())
        if finite:
            return img
        if isinstance(S, _Staged):
            raise ValueError(f"{self.backend}: the float16 image overflowed the half range (non-finite pixels with the "
                             "history scaled to its peak); use precision='float32'")
        del img
        if self.backend == 'cuda':
            _mem.cuda_release()
        out = self._float32()(S)
        self.fallback = (f"precision 'float16': the image overflowed the half range (non-finite pixels with the "
                         f"history scaled to its peak), so it was formed again at float32 on the {self.backend} backend")
        return out

    def _float32(self):
        """A float32 former of the same backend, grid, tiles and levels (built once)."""
        if self._f32 is None:
            a, kw = self._rebuild
            with _beyond_is_cut():                       # (this former has warned of its grid)
                self._f32 = type(self)(*a, backend=self.backend, precision='float32', T=self.T, levels=self.levels, **kw)
        return self._f32

    def _form_image(self, S):
        """-> (image, finite): finite True or False where the device tested the image's pixels (at float16: the
        cuda former raises for a non-finite image, so its images are finite; the jax and tpu parts, _jax_image),
        None where it did not."""
        # the cuda former at float16 tests its image on the device and raises where a pixel is not finite
        cuda_finite = True if self.precision == 'float16' else None
        staged = S if isinstance(S, _Staged) else None
        if staged is None and self.range_gate is not None:
            S = self._gate(S)                                      # windowed and checked there; on the device for cuda
            if self.backend == 'cuda':
                if type(S).__module__.startswith('cupy'):
                    # the gate's transform plans keep work areas in cupy's plan cache; and the former copies a device
                    # history into its planes beside it, where a host one is uploaded or streamed: a gated history
                    # whose planes would stream from the host is given to the former from the host
                    _mem.cuda_release()
                    isz = 4 if self.precision == 'float16' else 8
                    if _mem.cuda_streams(isz * S.shape[0] * S.shape[1], _mem.cuda_free()):
                        S = S.get()
                        _mem.cuda_release()
                        self.range_gate['note'] += ('; the gated history left the GPU for the former, which streams it '
                                                    'from the host (device memory)')
                return _to_host(self._form(S)), cuda_finite
            staged = _Staged(S, None, None, None, None)            # the host history as the former takes it
        if self.backend == 'cuda' and staged is None and not type(S).__module__.startswith('cupy'):
            # a host history is windowed and checked on the device as its row blocks are uploaded (two passes over
            # 1.75 GB on the host cost a 4-vCPU instance more than the whole formation); one that streams is prepared
            # on the host
            S = np.asarray(S)
            if S.shape != (self.P, self.K):
                raise ValueError(f'phase history must be {(self.P, self.K)}, got {S.shape}')
            _check_history(S, finite=False)
            return _to_host(self._form(S, window=(self.wp, self.wk) if self.window else None, check=True)), cuda_finite
        if self.backend == 'jax' and (staged is None or staged.hre is None):
            # a history whose planes do not fit on the device is streamed from host memory, decided before the host
            # copy that windows it (the stream windows it block by block)
            if staged is not None and staged.raw:
                return self._stream(staged.S, raw=True)
            if self._streams():
                return self._stream(staged.S, raw=False) if staged is not None else self._stream(S, raw=True)
        S = staged.S if staged is not None else self._host(S)
        if self.backend == 'cuda':
            return _to_host(self._form(S)), cuda_finite                           # a host S may stream (ffbp_cuda)
        if self.backend == 'cpu':
            return self._form(S).astype(np.complex64, copy=False), None
        import jax
        from . import ffbp2
        runtime_error = _jax_runtime_error()
        why = None              # the jax backend's reason to stream after all (outside the handlers: an exception's
        while True:             # frames hold the device arrays of the failed attempt)
            if staged is not None and staged.fn is self._fn:
                hre, him, scale = staged.hre, staged.him, staged.scale
                staged = None
            else:
                staged = None
                try:
                    hre, him, scale = self._upload(S)
                except MemoryError:
                    if not self._can_stream():
                        raise
                    why = 'the upload of its planes ran out of device memory'
                    break
            try:
                # dispatch is asynchronous: a device that runs out of memory may say so only when the result is read
                re, im = jax.block_until_ready(self._fn(hre, him, self._arrs))
                break
            except Exception as e:          # device memory: fewer first-level children per group, down to one
                if 'RESOURCE_EXHAUSTED' not in str(e) or not isinstance(e, (runtime_error, ValueError, RuntimeError)):
                    raise
                if 'vmem' in str(e).lower():
                    # a kernel's on-chip scratch (VMEM) is sized at compile time and does not depend on the group
                    # size: smaller pulse blocks in the level kernels (long range lines), until the smallest; then the
                    # range lines of a single-block band cut into segments (the band's block of the decimation matrix
                    # alone can exceed the vector memory), and the pulse blocks from the largest again
                    sig = ffbp2.plan_signature(self._plan)
                    cap = self._next_win_cap()
                    if cap is None:
                        seg = self._next_seg_cap()
                        if seg is None:
                            raise
                        del hre, him
                        _SEG_CAPS[sig] = seg
                        _WIN_CAPS.pop(sig, None)
                        self._fn = self._program(self._fn.stages['ng'])[0]
                        _mem._warn(f'{self.backend}: a level kernel ran out of vector memory at its smallest pulse blocks; '
                                   f'retrying with its range lines cut into segments of at most {seg} samples of the '
                                   'decimation matrix')
                        continue
                    del hre, him
                    _WIN_CAPS[sig] = cap
                    self._fn = self._program(self._fn.stages['ng'])[0]
                    _mem._warn(f'{self.backend}: a level kernel ran out of vector memory; retrying with pulse blocks of '
                               f'at most {cap} samples')
                    continue
                ng = self._fn.stages['ng']          # the group the program runs (a divisor of the children)
                if ng <= 1 and self._can_stream():
                    # the jax backend: the history from host memory instead, block by block through the first level
                    why = 'the formation ran out of device memory'
                    break
                if ng <= 1:
                    need = _mem.tpu_need(self._plan, self._Kf, 1, win_cap=self._fn.stages.get('win_cap'),
                                         seg_cap=self._fn.stages.get('seg_cap'))['total']
                    raise MemoryError(f'{self.backend}: the phase history ({_mem._gb(8.0 * self.P * self._Kf)} as float32 '
                                      f'planes) and one first-level child do not fit in device memory; this needs about '
                                      f'{_mem._gb(need)}. Use the cuda or cpu backend (both stream or read the history in '
                                      'place), a device with more memory, or fewer pulses.') from e
                del hre, him
                self._fn = self._program(ng // 2)[0]
                _mem._warn(f'{self.backend}: out of device memory; retrying with first-level groups of '
                           f'{_mem._nchildren(self._fn.stages["ng"])} (slower); full speed needs about '
                           f'{_mem._gb(_mem.full_speed(self._plan, self._Kf, "tpu")[0])}')
        if why is not None:
            hre = him = None
            return self._stream(S, raw=False, why=why)
        return _jax_image(re, im, scale, self.precision == 'float16')

    def memory(self):
        """What full speed needs on this former's device and what is free: dict(backend, needed, available,
        full_speed, parts) in bytes (fastsar.memory)."""
        isz = 4 if self.backend in ('cuda', 'jax') and self.precision == 'float16' else 8
        need, parts = _mem.full_speed(self._plan, self._Kf, self.backend, isz)
        avail = _mem.device_available(self.backend)
        return dict(backend=self.backend, needed=need, available=avail, full_speed=need <= avail, parts=parts)

    # ------------------------------------------------------------------ the jax backend's streamed first level

    def _can_stream(self):
        """Whether this former's program can take the history from host memory (the jax backend's XLA program;
        not the TPU kernels)."""
        return self.backend == 'jax' and getattr(self._fn, 'stream', None) is not None

    def _streams(self):
        """Whether a call streams the phase history from host memory: on the jax backend, where its planes and one
        first-level child need more device memory than is free (memory.full_speed), or FASTSAR_JAX_STREAM=1."""
        if not self._can_stream():
            return False
        if os.environ.get('FASTSAR_JAX_STREAM') == '1':
            return True
        return self._full_speed() > _mem.device_available('jax')

    def _full_speed(self):
        return _mem.full_speed(self._plan, self._Kf, 'jax', 4 if self.precision == 'float16' else 8)[0]

    def _raw(self, S):
        """A host history as given, checked for its shape and type (its samples are checked as they are read)."""
        S = np.asarray(S)
        if S.shape != (self.P, self.K):
            raise ValueError(f'phase history must be {(self.P, self.K)}, got {S.shape}')
        return _check_history(S, finite=False)

    @staticmethod
    def _taken(S, sl, win, re, im):
        """Rows sl of S as the former takes them (_host: complex64, times the window), written as their real and
        imaginary parts into the float32 arrays re, im [rows, K], with the values _host's complex product gives
        (the window w = wp wk rounded to float32 once, a sample's parts times w rounded once)."""
        x = S[sl]
        if win is None:
            np.copyto(re, x.real, casting='same_kind')
            np.copyto(im, x.imag, casting='same_kind')
            return
        w = np.multiply(win[0][sl, None], win[1][None, :])           # float32: the float64 product rounded once
        np.multiply(x.real, w, out=re)
        np.multiply(x.imag, w, out=im)

    @staticmethod
    def _chunk_rows(K):
        """Rows per block of the host passes over a streamed history: about 2 MB of float32 per part (L2-sized)."""
        return int(max(1, min(256, (1 << 19) // int(K))))

    def _stream_peak(self, S, win):
        """The largest magnitude of the history as the former takes it (prepare's scale: the largest np.abs of the
        windowed complex64 samples), from row blocks on all cores: the squared magnitudes locate each block's
        candidates and np.abs is taken of those alone. A ValueError names the first pulse with non-finite samples,
        as _check_history does."""
        from .patches import _rows
        from . import ffbp2
        P, K = S.shape
        chunk = self._chunk_rows(K)
        peaks = np.zeros(-(-P // chunk))

        def blk(sl):
            re, im = np.empty((2, sl.stop - sl.start, K), np.float32)
            self._taken(S, sl, win, re, im)
            peaks[sl.start // chunk] = ffbp2._peak_of(re, im, lambda: np.abs(re + 1j * im.astype(np.complex64)).max())
        _rows(blk, P, chunk=chunk)
        peak = float(peaks.max())
        if not np.isfinite(peak):
            i = chunk * int(np.argmax(~np.isfinite(peaks)))
            first = i + int(np.argmax((~np.isfinite(S[i:i + chunk])).any(1)))
            raise ValueError(f'phase history has non-finite samples (NaN or inf), the first in pulse {first}; '
                             'zero them (S[~np.isfinite(S)] = 0) or drop the pulses')
        return peak or 1.0

    @staticmethod
    def _stream_fill(S, win, scale, p0, out):
        """out [2, R, K] float32: the planes prepare makes of rows p0 .. p0 + R - 1 of S (zero outside its pulses),
        on all cores."""
        from .patches import _rows
        P, R = S.shape[0], out.shape[1]
        a, e = max(p0, 0), min(p0 + R, P)
        out[:, :max(a - p0, 0)] = 0
        out[:, max(e - p0, 0):] = 0
        if e <= a:
            return

        def blk(sl):
            o = slice(a - p0 + sl.start, a - p0 + sl.stop)
            re, im = out[0, o], out[1, o]
            ImageFormer._taken(S, slice(a + sl.start, a + sl.stop), win, re, im)
            np.divide(re, scale, out=re)
            np.divide(im, scale, out=im)
        _rows(blk, e - a, chunk=ImageFormer._chunk_rows(S.shape[1]))

    def _stream_need(self, lay, n, cb):
        st = self._fn.stream
        return _mem.jax_stream_bytes(self._plan, self._Kf, lay, n, cb, st['element_dtype'].itemsize,
                                     st['window_dtype'].itemsize)

    def _stream_sizes(self, avail, m=None, n=None):
        """The streamed first level's blocks and groups for `avail` bytes of device memory: (stream_layout, children
        per pass, children per range-filter chunk), the blocks as long as the in-memory program's pulse blocks
        (memory.JAX_STREAM_SAMPLES samples) and as many children per pass as fit, evened over the passes; halved
        blocks where one child does not fit; None where one child does not fit in blocks of Dp pulses. m, n: at
        most that many output pulses per block and children per pass."""
        from . import ffbp2
        lv = self._plan['levels'][0]
        G, K = lv['C'], self._Kf
        m = min(m or max(1, _mem.JAX_STREAM_SAMPLES // (K * lv['Dp'])), lv['Po'] + ffbp2.stream_layout(self._plan, 1)['h'])
        while True:
            lay = ffbp2.stream_layout(self._plan, m)
            cb1 = int(max(1, _mem.JAX_STREAM_SAMPLES // (lay['R'] * K)))
            if self._stream_need(lay, 1, 1) <= avail:
                lo, hi = 1, min(G, n or G)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if self._stream_need(lay, mid, min(cb1, mid)) <= avail:
                        lo = mid
                    else:
                        hi = mid - 1
                nn = -(-G // -(-G // lo))                      # the passes' children evened out
                cb = max(d for d in range(1, min(cb1, nn) + 1) if nn % d == 0)
                return lay, nn, cb
            if m == 1:
                return None
            m = max(1, m // 2)

    def _stream_error(self, avail):
        from . import ffbp2
        lay = ffbp2.stream_layout(self._plan, 1)
        return MemoryError(f'jax: the phase history ({_mem._gb(8.0 * self.P * self._Kf)} as float32 planes) does not '
                           f'fit in device memory, and streamed from host memory one block of {lay["R"]} pulses and '
                           f'one first-level child do not fit either: they need about {_mem._gb(self._stream_need(lay, 1, 1))}, '
                           f'{_mem._gb(max(avail, 0))} is free. Use the cuda or cpu backend, a device with more memory, '
                           'or fewer samples per pulse.')

    def _stream(self, S, raw, why=None):
        """Formation on the jax backend from a phase history in host memory (S as given where raw, else as the former
        takes it: windowed and checked): the first level reads it in blocks of pulses, each uploaded once per pass
        for a group of first-level children (ffbp2.stream_layout), the planes as prepare makes them; the groups'
        outputs go through the later levels on the device. Device memory that runs short halves the groups, then
        the blocks; where one block and one child do not fit, MemoryError. -> (image, finite) as _jax_image."""
        if raw:
            S = self._raw(S)
        elif S.shape != (self.P, self._Kf):
            raise ValueError(f'phase history must be {(self.P, self._Kf)}, got {S.shape}')
        win = (self.wp, self.wk) if raw and self.window else None
        scale = self._stream_peak(S, win)
        avail = _mem.device_available('jax')
        sizes = self._stream_sizes(avail)
        if sizes is None:
            raise self._stream_error(avail)
        forced = os.environ.get('FASTSAR_JAX_STREAM') == '1' and why is None
        runtime_error = _jax_runtime_error()
        while True:
            lay, n, cb = sizes
            if not forced:
                G = self._plan['levels'][0]['C']
                passes = -(-G // n)
                _mem._warn(f'jax: for lack of device memory FastSAR streams the {_mem._gb(8.0 * S.shape[0] * S.shape[1])} '
                           f'phase history from host memory through the first level (blocks of {lay["R"]} pulses, '
                           f'{passes} pass{"es" if passes > 1 else ""} over the history)' + (f': {why}' if why else '')
                           + f'; full speed needs about {_mem._gb(self._full_speed())} of '
                           f'device memory, {_mem._gb(max(avail, 0))} is free')
            self._streamed = dict(R=lay['R'], m=lay['m'], blocks=lay['blocks'], children=n, chunk=cb,
                                  passes=-(-self._plan['levels'][0]['C'] // n))
            try:
                return self._stream_form(S, win, scale, lay, n, cb)
            except Exception as e:
                if 'RESOURCE_EXHAUSTED' not in str(e) or not isinstance(e, (runtime_error, ValueError, RuntimeError)):
                    raise
                sizes = self._stream_smaller(lay, n, cb)
                if sizes is None:
                    raise self._stream_error(_mem.device_available('jax')) from e
                forced, why = False, 'smaller blocks or groups after the device ran out of memory'

    def _stream_smaller(self, lay, n, cb):
        """After the device ran out of memory: half the children per pass where they hold more than the blocks, else
        half the blocks; None at one child in blocks of Dp pulses."""
        from . import ffbp2
        groups = self._stream_need(lay, n, cb) - self._stream_need(lay, 1, 1)
        if n > 1 and (groups >= self._stream_need(lay, 1, 1) or lay['m'] == 1):
            G = self._plan['levels'][0]['C']
            nn = -(-G // -(-G // max(1, n // 2)))
            return lay, nn, max(d for d in range(1, min(cb, nn) + 1) if nn % d == 0)
        if lay['m'] > 1:
            lay2 = ffbp2.stream_layout(self._plan, lay['m'] // 2)
            return lay2, n, max(d for d in range(1, min(cb, n) + 1) if n % d == 0)
        return None

    def _stream_form(self, S, win, scale, lay, n, cb):
        """_stream's passes: the host fills the next block (on all cores, on a worker thread) while the device forms
        the one before; on a GPU three host buffers take turns, each refilled once the device holds its last block.
        -> (image, finite) as _jax_image."""
        import jax
        import jax.numpy as jnp
        from concurrent.futures import ThreadPoolExecutor
        st = self._fn.stream
        P, K = S.shape
        G = self._plan['levels'][0]['C']
        R, pl, m = lay['R'], lay['pl'], lay['m']
        fresh = jax.devices()[0].platform == 'cpu'        # JAX's CPU device may keep the host buffer itself: no reuse
        ring, users, zero = [None] * 3, [None] * 3, []

        def prep(b):
            p0 = b * R - pl
            if p0 + R <= 0 or p0 >= P:
                return None                               # a block of padding alone
            k = b % 3
            if users[k] is not None:
                users[k].block_until_ready()              # (the upload from this buffer is complete)
                users[k] = None
            if ring[k] is None or fresh:
                ring[k] = np.empty((2, R, K), np.float32)
            self._stream_fill(S, win, scale, p0, ring[k])
            return k

        parts = []
        with ThreadPoolExecutor(1, thread_name_prefix='fastsar-stream') as ex:
            for g0 in range(0, G, n):
                nn = min(n, G - g0)
                c0p, slp = st['phases'](self._arrs, np.int32(g0), n=nn, pl=pl, total=lay['total'])
                carry, z = st['start'](nn, lay)
                fut = ex.submit(prep, 0)
                for b in range(lay['blocks']):
                    k = fut.result()
                    if b + 1 < lay['blocks']:
                        fut = ex.submit(prep, b + 1)
                    if k is None:
                        if not zero:
                            zero.append(jnp.zeros((2, R, K), jnp.float32))
                        x = zero[0]
                    else:
                        x = users[k] = jax.device_put(ring[k])
                    carry, z = st['block'](x, c0p, slp, np.int32(b), carry, z, self._arrs, m=m, cb=cb)
                    del x
                parts.append(st['rest'](z, self._arrs, jnp.arange(g0, g0 + nn, dtype=jnp.int32), h=lay['h']))
                del carry, z, c0p, slp
            re, im = jax.block_until_ready(st['assemble'](tuple(q[0] for q in parts), tuple(q[1] for q in parts)))
        del parts
        return _jax_image(re, im, scale, self.precision == 'float16')

    def _next_win_cap(self):
        """The next, halved cap on the samples in a level kernel's pulse block (pulses by band window), starting from
        256 pulses of the widest window; None when blocks of 8 pulses are already reached."""
        bands = self._fn.stages.get('bands') or {}
        if self._filt != 'pallas2' or not bands:
            return None
        wmax = max(b.get('seg', b['win']) for b in bands.values())
        cap = (self._fn.stages.get('win_cap') or 256 * wmax) // 2
        return cap if cap >= 8 * wmax else None

    def _next_seg_cap(self):
        """The next cap on the samples of a single-block band's block of the decimation matrix that a level kernel
        multiplies in one grid step (make_ffbp's pallas_seg_cap): _SEG_FIRST or less than the largest such block, then
        halved; None below one chunk of rows of the largest block (or where there is no such band)."""
        bands = [b for b in (self._fn.stages.get('bands') or {}).values() if b['nb'] == 1]
        if self._filt != 'pallas2' or not bands:
            return None
        big = max(bands, key=lambda b: b['seg'] * b['kob'])
        cur = self._fn.stages.get('seg_cap')
        cap = min(_SEG_FIRST, big['seg'] * big['kob'] // 2) if cur is None else cur // 2
        return cap if cap >= big['chunk'] * big['kob'] else None

    def _program(self, ng):
        """The compiled JAX/TPU program for ng first-level children per group, with the plan's device arrays: one per
        plan signature, so that patches of a mosaic with equal shapes and filters share it."""
        from . import ffbp2
        sig = ffbp2.plan_signature(self._plan)
        cap, seg = _WIN_CAPS.get(sig), _SEG_CAPS.get(sig)
        key = (self._pol, self._filt, ng, sig, cap, seg)
        with _JAX_LOCK:
            hit = _JAX_PROGRAMS.get(key)
            if hit is None:
                hit = (ffbp2.make_ffbp(self._pol, self._plan, self._filt, 1 << 26, 'direct', pallas_pb=256, pallas_nc=8,
                                       pallas_ng=ng, pallas_final=2, pallas_gen=3, pallas_win_cap=cap,
                                       pallas_seg_cap=seg),
                       ffbp2.static_arrays(self._pol, self._plan, self._filt))
                if len(_JAX_PROGRAMS) >= 32:
                    _JAX_PROGRAMS.pop(next(iter(_JAX_PROGRAMS)))
                _JAX_PROGRAMS[key] = hit
        return hit


class _MosaicFormer(ImageFormer):
    """ImageFormer for the patches of patches.form_mosaic, which pass padded=, its plans' own keyword.
    padded: (first, count, pulse) when ant is an aperture of `count` pulses from pulse `first` with zero pulses
    added around it (a mosaic pads a JAX or TPU patch to a pulse count that patches share a compiled program at) and
    aperture_weight is to cut that aperture where the former of the aperture alone cuts it: a weight with a step (a
    rectangle over a pixel's band) is applied per final subaperture, so two formers agree on it only if their
    subapertures are the same pulses. pulse: the pulse decimations and passbands of the aperture's own plan
    (ffbp2.pulse_plan; make_plan's pulse=), with `first` a multiple of the product of the decimations; the weight is
    then averaged over the aperture's pulses alone, and the jax and tpu backends apply it in the form of the cpu and
    cuda final stages, (w0 + gx dx)(1 + gy / w0 dy), in one final stage (without padded: w0 + gx dx + gy dy, three).
    auto: backend 'cuda' is what 'auto' chose for the mosaic (whose patches do not ask for the devices again): a patch
    that its kernels cannot hold is formed on the cpu, as ImageFormer(backend='auto') does it (fallback)."""

    _deep = False

    def __init__(self, *args, padded=None, auto=False, **kw):
        self._padded, self._auto = padded, auto
        super().__init__(*args, **kw)


def form_image(S, ant, fmin, df, nx, ny, spx, spy, e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0), *, algorithm='ffbp',
               backend='auto', precision='float32', window=True, T='auto', levels=None, pmax='auto', pfa_guard=None, pfa_support='union', target_db=-40.0,
               ref=None, interp=None, upsample=None, center=None, range_gate='auto', pfa_subimages=None, pfa_read=None):
    """Form the complex image [nx, ny] (complex64). See the module docstring for the arguments. precision, T, levels,
    pmax, target_db and range_gate (ImageFormer's) apply to factorized backprojection, pfa_guard, pfa_support,
    pfa_subimages and pfa_read to polar format, and interp ('cubic' or
    'linear'), upsample and center to exact backprojection (algorithm='bp'; see ExactFormer). For more than one
    image of the same geometry, build an ImageFormer (or ExactFormer) once and call it; this function sets one up
    on every call."""
    if algorithm not in ('ffbp', 'pfa', 'bp'):
        raise ValueError("algorithm must be 'ffbp', 'pfa' or 'bp'")
    window = _check_flag('window', window)
    if pfa_guard is not None:
        _warnings.deprecated('form_image: pfa_guard has no effect. Polar format keeps wrap-around out of the image with gates of its '
                      "own, and its image has backprojection's scale", '1.0', '2.0')
    if algorithm != 'bp':
        for n, v in (('interp', interp), ('upsample', upsample), ('center', center)):
            if v is not None:
                raise ValueError(f"{n} applies to exact backprojection (algorithm='bp'), not to algorithm={algorithm!r}")
    if algorithm != 'pfa':
        for n, v in (('pfa_subimages', pfa_subimages), ('pfa_read', pfa_read)):
            if v is not None:
                raise ValueError(f"{n} applies to polar format (algorithm='pfa'), not to algorithm={algorithm!r}")
    else:
        from . import _subimage, quick
        pfa_subimages = _subimage.tiles_arg(pfa_subimages)
        if pfa_read is not None:
            quick._read(pfa_read)                     # checked before any work
    # the formers and polar format's stages scan S for NaN and inf themselves (the stages on their own threads)
    S = np.asarray(S)
    how = _pfa_stages(backend, pfa_support, S.size) if algorithm == 'pfa' else None
    S = _check_history(S, len(_check_positions(ant)), finite=False)
    if algorithm == 'bp':
        from .exact import ExactFormer
        return ExactFormer(ant, fmin, df, S.shape[1], nx, ny, spx, spy, e1, e2, backend=backend, window=window,
                           interp='cubic' if interp is None else interp, upsample=upsample, ref=ref, center=center)(S)
    if algorithm == 'pfa':
        nx, ny, e1, e2 = _check_grid(nx, ny, spx, spy, e1, e2)
        P, K = S.shape
        _warn_if_low(fmin, df, K)
        col = Collect(fmin=float(fmin), df=float(df), K=K, ant=np.asarray(ant, np.float64), res=0.5)
        if ref is not None:               # polar format needs the samples referenced to |ant|: move them there
            from .io import rereference
            if np.shape(ref) != (P,):
                raise ValueError(f'ref must hold one range per pulse ({P}), got shape {np.shape(ref)}')
            S = rereference(S, float(fmin), float(df), np.asarray(ref, np.float64) - np.linalg.norm(col.ant, axis=1))
        e1, e2 = np.asarray(e1, np.float64), np.asarray(e2, np.float64)
        return _pfa_staged(S, col, nx, ny, spx, spy, e1, e2, window, pfa_support, how, pfa_subimages,
                           pfa_read)
    return ImageFormer(ant, fmin, df, S.shape[1], nx, ny, spx, spy, e1, e2, backend=backend, precision=precision,
                       window=window, T=T, levels=levels, pmax=pmax, target_db=target_db, ref=ref,
                       range_gate=range_gate)(S)


def _pfa_stages(backend, support, samples=None):
    """Where polar format forms on `backend`: 'cpu', 'cuda', 'jax' or 'tpu', the stages of fastsar.quick (C++ on the
    host's cores, CuPy on a GPU, fastsar.quick_jax on a JAX device or a TPU). 'auto' is resolved by the history's
    size, `samples` (pulses times frequency samples; _pfa_auto)."""
    if support not in ('union', 'inscribed'):
        raise ValueError(f"support must be 'union' or 'inscribed', not {support!r}")
    if backend == 'auto':
        if samples is None:
            raise ValueError("backend='auto' for polar format needs the history's size")
        b = _pfa_auto(samples)
        return _backend(b) if b in ('jax', 'tpu') else b         # (the jax and tpu backends settle JAX's cache)
    b = _backend(backend)
    return b if b in ('cuda', 'jax', 'tpu') else 'cpu'


def _pfa_auto(samples):
    """backend='auto' for polar format: the backend that forms an image from a history of `samples` samples soonest,
    by the model of quick._auto, which was fitted to these stages (form_image's polar format and the quick look run
    the same ones; quick.py states the measurements by its AUTO_ constants and AUTO_BY_GPU). The history is in
    memory here, not in a file: the model, fitted to quick looks of files, stands in for this case unmeasured.

    A GPU (where CuPy has one) where the model's host time exceeds the started GPU's (every size measured), and in a
    process whose CUDA stages have not run where it also repays the device's start (CuPy's import, the context and
    the kernels' load: from about 4.4e7 samples, 3.2e7 with CuPy imported, on the workstation the model was fitted
    on; a process's earlier host calls count toward it). The Panama image (2.2e8 samples) takes 0.62 s on an L4
    (g2-standard-32) and 2.9 s on its host's cores.

    On a TPU host the host's cores below quick.AUTO_TPU_SAMPLES (4e9), the TPU from there. The release records and
    the TPU measurements of 0.3.1 (docs/performance.md, 'On a TPU'), later calls, history in memory to the complex
    image on the host, device / host's cores:

        Panama, 2.2e8 samples, 12,207 by 8,808 pixels         v6e 1.39 to 1.49 s / 1.28 s (44 vCPUs)
                                                              v5e 2.18 s / 1.8 s (24 vCPUs)
        Capella spotlight, 19,092 by 13,216 pixels            v6e 6.1 s / 4.3 s;  v5e 9.3 s / 6.7 s
        Capella quick look, 1.1e9 samples, 13,216 by 13,216   v6e 6.0 s / 4.8 s
        Umbra quick look, 1.1e9 samples, 5,822 by 5,822      v6e 1.8 s / 2.4 s

    and a process's first call on the device compiles its programs: 19 to 38 s in all, 2.7 to 11 s with them in
    JAX's persistent cache (the device's later time plus 1.3 to 1.8 s). The host's cores formed every full image
    faster; the device was the faster only on a quick look that read 31 history samples per pixel, and only once
    compiled, by 0.6 s, where a first call costs 18 to 29 s of compilation. The host's cores therefore take every
    history below quick.AUTO_TPU_SAMPLES (4e9 samples, 32 GB as complex64), the size from which the quick look
    takes the device too and which no measured image reached; backend='tpu' forms on the device."""
    from . import quick
    return quick._auto(int(samples))


def _pfa_staged(S, col, nx, ny, spx, spy, e1, e2, window, support, backend, subimages=None, read=None,
                info=None):
    """Polar format by the stages of fastsar.quick (each pulse gated to the scene's range bins and read at the
    raster's range wavenumbers, each range wavenumber gated to the scene's azimuth extent and read at the raster's
    azimuth wavenumbers at the pulses' own spacing, the padded transforms, the read at the apparent positions), at
    backprojection's scale: a scatterer of sample amplitude a peaks at a times the window sum (quick._geometry's
    gain, the raster's cell over the samples'). Echoes from beyond the image are kept from wrapping into it by the two
    gates, at any distance: their edges (quick._geometry's gx, gy: the larger
    of 8 pixels and 3% of the half extent, a raised cosine) lie beyond the picture and its displacement, and the
    raster's periods hold the picture, the displacement and a gate's far edge, so what an edge passes wraps to
    beyond the picture's opposite edge. A scatterer inside a gate's edge leaves its near sidelobes in the far
    half of the picture, 50 dB below its peak with the Taylor window (tests/test_pfa_paths.py).

    subimages: None, 'auto' or (kx, ky): subimage polar format (fastsar._subimage), with the read `read` ('kaiser' when None). info: a dict
    that receives the layout, the predicted residual curvature and the read."""
    from . import quick
    P, K = S.shape
    bad = []

    def scan(sl):                                   # NaN and inf: a sum per block of pulses, on the stages' threads
        if not np.isfinite(complex(S[sl].sum())):
            bad.append(sl.start)
    quick._blocks(scan, P, int(max(1, (1 << 18) // K)))
    if bad:
        _check_history(S, P)                        # raises, naming the first pulse
    info = {} if info is None else info
    _warn_if_deep(col.ant, col.df, nx, ny, spx, spy, e1, e2, polar=True)
    rough = quick._uneven(col.ant, col.fmin, col.df, K, nx, spx, e1, e2, window)
    if rough:
        _warnings.warn(f"{rough}. Use algorithm='bp', which sums the pulses where they are, or put empty (zero) pulses into the "
                       'missing slots, with their positions, as io.read_cphd does')
    if subimages is None and read is None:
        _pfa_ambiguity(col, K, nx, ny, spx, spy, e1, e2, (1, 1))
        img = quick._pfa(S, col.ant, col.fmin, col.df, nx, ny, spx, spy, e1, e2, correct=True, window=window,
                         backend=backend, complex_image=True, info=info, warn=True, support=support,
                         layout='azimuth', poly='auto', edge=quick.EDGE)
    else:
        from . import _subimage
        rd = quick._read('kaiser' if (read is None and subimages is not None) else read)
        margin = _subimage.MARGIN
        if subimages == 'auto':
            subimages, res = _subimage.choose(col.ant, col.fmin, col.df, K, nx, ny, spx, spy, e1, e2, window,
                                              extent=_pfa_unambiguous(col.ant, col.fmin + (K - 1) * col.df, e1, e2))
        elif subimages is not None:
            res = _subimage.residual(col.ant, col.fmin, col.df, K, nx, ny, spx, spy, e1, e2, *subimages, window)
        else:                                       # pfa_read alone: the single picture, on the grid itself
            subimages, res, margin = (1, 1), None, 0
        info.update(read=rd[:3], residual_db=None if res is None else res[1])
        _pfa_ambiguity(col, K, nx, ny, spx, spy, e1, e2, subimages, margin)
        img = _subimage.form(S, col.ant, col.fmin, col.df, nx, ny, spx, spy, e1, e2, tiles=subimages, read=rd,
                             backend=backend, window=window, support=support, margin=margin, info=info)
    return _to_host(img) if type(img).__module__.startswith('cupy') else img


def _pfa_unambiguous(ant, f_top, e1, e2):
    """The pulse train's unambiguous azimuth extent along e1 (m) at the frequency f_top: one period of polar
    format's azimuth transform along the pulses, 2 pi / (kr |dts|), with kr the range wavenumber of f_top and dts the
    step of the look angle's tangent from one pulse's place to the next (quick._geometry's Xa): about the wavelength
    times the range over twice the pulse spacing across the line of sight. inf for a geometry polar format refuses
    (quick._geometry raises then)."""
    from . import quick
    u = ant / np.linalg.norm(ant, axis=1)[:, None]
    ur = -(u @ e2)
    if ur.min() <= 0:
        return np.inf                                # a grid polar format refuses (quick._geometry says why)
    t = (u @ e1) / ur
    if not (np.all(np.diff(t) > 0) or np.all(np.diff(t) < 0)):
        return np.inf
    dts = abs(t[-1] - t[0]) / max(int(quick._places(t)[-1]), 1)
    kr = 4 * np.pi * f_top / 299792458.0 * float(ur.max())
    return 2 * np.pi / (kr * dts)


def _pfa_ambiguity(col, K, nx, ny, spx, spy, e1, e2, subimages, margin=0):
    """A DataWarning where the azimuth extent polar format forms at once (the whole grid, or a tile's window of the
    layout subimages = (kx, ky) with `margin` pixels beyond its part) exceeds the pulse train's unambiguous azimuth
    extent at the band's top: the pulses sample the scene too sparsely for that extent, and one polar-format picture
    wraps its azimuth edges onto each other (the squinted Umbra North Dakota spotlight: 5.0 km tasked against 4.4 km,
    its outer ring -6 dB against exact backprojection), while backprojection, and tiles whose windows lie within the
    extent, form what the samples give there."""
    from . import _subimage
    ext = _pfa_unambiguous(col.ant, col.fmin + (K - 1) * col.df, e1, e2)
    if subimages[0] == 1 and margin == 0:
        width, what = nx * spx, f'the grid ({nx} pixels of {spx:.3g} m along e1)'
    else:
        w = _subimage.layout(nx, subimages[0], margin)[0]
        width, what = (w[3] - w[2]) * spx, f"a tile's window ({w[3] - w[2]} pixels of {spx:.3g} m along e1)"
    if width <= ext:
        return
    _warnings.warn(f'polar format: {what} spans {width / 1e3:.2f} km in azimuth, more than the pulse train\'s '
                   f'unambiguous azimuth extent of {ext / 1e3:.2f} km (the wavelength times the range over twice the '
                   'pulse spacing, at the top of the band); one polar-format picture wraps its azimuth edges onto each '
                   "other there. Use pfa_subimages ('auto', or tiles whose windows are narrower than that extent), a "
                   "smaller grid, or algorithm='ffbp'", _warnings.DataWarning)
