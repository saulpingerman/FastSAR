"""Memory planning: what the full-speed configuration of a former needs, what is free, and the warning raised when
FastSAR falls back to a slower path for lack of memory.

    former = fastsar.ImageFormer(...)
    former.memory()          # dict(backend, needed, available, full_speed, parts)

Full speed keeps the phase history on the device (two planes of float32, or float16 on CUDA; the CPU reads complex64
in place) and forms the first level in groups of 8 children (4 on a TPU), each holding all pulses at the decimated
range length. With less memory the CPU uses smaller groups or pulse blocks, the GPU and TPU use smaller groups, CUDA
streams the history from host memory through the first level, and a CUDA mosaic keeps a window of its shared range
profiles on the device. Each fallback that FastSAR chooses raises a MemoryWarning naming it; filter it with
warnings.simplefilter('ignore', fastsar.MemoryWarning)."""
import os
import threading

from ._warnings import FastSARWarning


class MemoryWarning(FastSARWarning):
    """FastSAR fell back to a slower path because the device or host lacked memory, or an image needs more than is free."""


def _gb(n):
    """A byte count for messages: GB, or MB below one GB."""
    return f'{n / 1e9:.1f} GB' if n >= 1e9 else f'{n / 1e6:.0f} MB'


def _nchildren(n):
    return f'{n} child' if n == 1 else f'{n} children'


def _warn(msg):
    from ._warnings import warn
    warn(msg, MemoryWarning)                 # at the caller's line, outside the package


def _env_number(name, least, kind=int):
    """The environment variable `name` as a number of `kind` at least `least`, or None when it is unset or empty."""
    v = os.environ.get(name)
    if not v:
        return None
    try:
        x = kind(v)
    except ValueError:
        raise ValueError(f'{name}={v!r}: expected {"an integer" if kind is int else "a number"}') from None
    if not x >= least:
        raise ValueError(f'{name}={v!r}: must be at least {least}')
    return x


def _env_choice(name, default, allowed):
    """The environment variable `name` (default when unset or empty), which must be one of `allowed` (strings)."""
    v = os.environ.get(name) or default
    if v not in allowed:
        raise ValueError(f'{name}={v!r}: expected one of {", ".join(sorted(allowed))}')
    return v


def _pinned_size(n):
    """n bytes rounded up to a size class of CuPy's pinned pool: at most 1/8 more, with 8 to 16 classes per factor of
    two. The pool reuses a block only at the same size, and patches of a mosaic ask for sizes a few percent apart,
    which without classes left tens of blocks in it."""
    n = max(int(n), 1)
    g = 1 << max(0, n.bit_length() - 4)
    return -(-n // g) * g


def _pinned(n):
    """A block of at least n bytes from CuPy's pinned pool, its size rounded to a class (_pinned_size)."""
    import cupy as cp
    return cp.cuda.alloc_pinned_memory(_pinned_size(n))


_REUSED = {}
_REUSED_LOCK = threading.Lock()


def _pinned_reused(n, kind='image'):
    """A block of at least n bytes from CuPy's pinned pool for the crossings of one kind (an image coming back from
    the device, the CUDA quick look's staging buffers), of the largest size this process asked for that kind when n
    is at least half of it, else of n's own class. The pool hands a block back only at the size it was made, and
    locking memory takes about a second per gigabyte (an L4's host): so a new size of picture within a factor of two
    of the largest takes the block an earlier one left, instead of locking one of its own; a much smaller one does
    not hold a block twice its size. Staging buffers (kind 'staging'), which go back to the pool when their call
    ends, always take the largest."""
    size = _pinned_size(n)
    with _REUSED_LOCK:
        top = _REUSED.get(kind, 0)
        if size <= top and (2 * size >= top or kind == 'staging'):
            size = top
        _REUSED[kind] = max(top, size)
    return _pinned(size)


def _cgroup_file_cache(stat):
    """Bytes of page cache in a control group's usage, from its memory.stat (the file lists; of a v1 hierarchy the
    totals), or 0 where it cannot be read."""
    try:
        with open(stat) as fh:
            kv = dict(line.split()[:2] for line in fh if len(line.split()) >= 2)
    except (OSError, ValueError):
        return 0
    try:
        if 'total_inactive_file' in kv or 'total_active_file' in kv:
            return int(kv.get('total_inactive_file', 0)) + int(kv.get('total_active_file', 0))
        return int(kv.get('inactive_file', 0)) + int(kv.get('active_file', 0))
    except ValueError:
        return 0


def _cgroup_available(limit=False):
    """The least memory limit of this process's control groups in bytes (limit=True), or None where there is none; else the
    bytes this process may still use under its control group's memory limit (a container, a systemd scope, a
    batch job), or None where there is no limit: the least of limit minus usage over the group and its ancestors
    (cgroup v2, else v1). The usage is taken without the group's page cache: the kernel charges a group for the
    cache of the files it reads (a phase history just read counts twice, once in the process and once as cache)
    and gives that cache back before it enforces the limit, as MemAvailable counts it for the host."""
    try:
        with open('/proc/self/cgroup') as fh:
            lines = fh.read().split()
    except OSError:
        return None
    best = None
    for line in lines:
        parts = line.split(':', 2)
        if len(parts) != 3:
            continue
        if parts[0] == '0' and parts[1] == '':                      # v2: one hierarchy
            base, lim, use = '/sys/fs/cgroup', 'memory.max', 'memory.current'
        elif 'memory' in parts[1].split(','):                       # v1: the memory controller's hierarchy
            base, lim, use = '/sys/fs/cgroup/memory', 'memory.limit_in_bytes', 'memory.usage_in_bytes'
        else:
            continue
        d = parts[2].rstrip('/')
        while True:
            try:
                with open(f'{base}{d}/{lim}') as fh:
                    v = fh.read().strip()
                if v != 'max' and int(v) < 1 << 60:                 # (v1 writes a huge number for no limit)
                    with open(f'{base}{d}/{use}') as fh:
                        used = int(fh.read().strip())
                    left = int(v) - (0 if limit else max(used - _cgroup_file_cache(f'{base}{d}/memory.stat'), 0))
                    best = left if best is None else min(best, left)
            except (OSError, ValueError):
                pass
            if not d:
                break
            d = d.rsplit('/', 1)[0]
    return best


def host_available():
    """Bytes of host memory available: MemAvailable on Linux, less where the process runs under a control group's
    memory limit; else total physical memory."""
    try:
        with open('/proc/meminfo') as fh:
            for line in fh:
                if line.startswith('MemAvailable:'):
                    free = int(line.split()[1]) * 1024
                    cg = _cgroup_available()
                    return free if cg is None else max(min(free, cg), 0)
    except OSError:
        pass
    try:
        return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    except (ValueError, OSError, AttributeError):
        return 64e9


def host_total():
    """Bytes of host memory this process can ever have: the machine's, or the control group's limit where that is less."""
    try:
        total = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    except (ValueError, OSError, AttributeError):
        return float('inf')
    cg = _cgroup_available(limit=True)
    return total if cg is None else min(total, cg)


def check_image(nx, ny):
    """A complex64 image [nx, ny] against the host's memory, before any work on it: MemoryError where it needs more than the
    process can ever have, a MemoryWarning where it needs more than is free now. Images under 256 MB are not looked at."""
    need = 8 * int(nx) * int(ny)
    if need < 1 << 28:
        return
    total = host_total()
    if need > total:
        raise MemoryError(f'the {nx} x {ny} pixel image takes {_gb(need)}, and this machine (or the limit this process runs '
                          f'under) has {_gb(total)} of memory: take a coarser spacing or a smaller grid, or form the scene '
                          'in parts (form_cphd(grid=), one part at a time)')
    free = host_available()
    if need > free:
        _warn(f'the {nx} x {ny} pixel image takes {_gb(need)} and {_gb(free)} of host memory is free: the process may be '
              'killed when it runs out. Form the scene in parts, or on a coarser spacing')


def cuda_release():
    """Return CuPy's cached blocks to the device, and with them the work areas of cupy.fft's plan cache, which keeps a
    plan and its work area for the process (7 GB after a wide-band ExactFormer call): called where an allocation on
    the device has failed, before the retry."""
    import cupy as cp
    try:
        cp.fft.config.get_plan_cache().clear()
    except Exception:          # no cache on this CuPy
        pass
    cp.get_default_memory_pool().free_all_blocks()


def cuda_free():
    """Free bytes on the current CUDA device, counting the blocks CuPy's memory pool holds cached but unused (an
    earlier call's arrays, freed to the pool and not to the driver); under a limit of the pool, no more than the
    limit leaves."""
    import cupy as cp
    pool = cp.get_default_memory_pool()
    free = cp.cuda.Device().mem_info[0] + pool.free_bytes()
    limit = pool.get_limit()
    return min(free, limit - pool.used_bytes()) if limit else free


def _jax_stats():
    import jax
    try:
        return jax.devices()[0].memory_stats()
    except Exception:
        return None


def device_available(backend):
    """Free bytes on the backend's device (host memory for 'cpu'; 16 GB on a TPU that reports no statistics)."""
    if backend == 'cuda':
        return float(cuda_free())
    if backend in ('tpu', 'jax'):
        st = _jax_stats()
        if st and 'bytes_limit' in st:
            return float(st['bytes_limit'] - st.get('bytes_in_use', 0))
        return float(host_available()) if backend == 'jax' else 16e9
    return float(host_available())


def tpu_capacity():
    """Bytes a TPU program may use (the device's limit, whatever other arrays hold now; 16 GB without statistics)."""
    st = _jax_stats()
    return float(st['bytes_limit']) if st and 'bytes_limit' in st else 16e9


# device bytes of a CUDA first-level child over its planes (all pulses at the decimated range length), measured on
# the L4 (docs/performance.md)
CUDA_CHILD = 1.8
CUDA_GROUP = 8             # first-level children per group at full speed on CUDA (and on the CPU)
STREAM_PULSES = 4096       # pulses per uploaded block when the CUDA first level streams a host phase history
STREAM_FRACTION = 0.5      # CUDA streams when the history's device planes exceed this fraction of the free memory

# first-level children per group at full speed on a TPU (api._jax_group), and the bytes a TPU program's need keeps
# free beside its own arrays (the runtime's, the allocator's rounding)
TPU_GROUP = 4
TPU_RESERVE = 0.5e9
TPU_SLICES = 2.6          # XLA's copies of the first level's banded pulse filter input, in slices of one plane: 2.5 in the
                          # compiled programs of a Capella spotlight at 8,192 pixels (groups of 1 and 4 on a v6e)


def _tpu_call(Np, nc, rows, out, band, lv, fuse_p, post):
    """Device bytes of one call of the TPU level kernel for Np parents and nc children each (XLA's temporaries around
    it): its coarse and fine tables beside its output, or its output beside what the pulse decimation makes of it
    (post: bytes per child and parent; the fused kernel's output is decimated already)."""
    nbs = band['nb'] if band['ns'] == 1 else band['ns']
    nchl = 128 * -(-(band['seg'] // band['chunk']) // 128)
    tables = 4.0 * Np * nc * rows * (2 * nbs * nchl + 2 * band['chunk'])
    kout = 8.0 * Np * nc * band['Ko_pad'] * (8 * -(-lv['Po'] // 8) if fuse_p else out)
    return max(tables + kout, kout + Np * nc * post)


def tpu_need(plan, K, ng=1, win_cap=None, seg_cap=None):
    """Device bytes of the tpu backend's program for groups of ng first-level children (and the level kernel's caps
    of ImageFormer's retries, make_ffbp's pallas_win_cap and pallas_seg_cap), from the layout its levels take on the
    device (ffbp2.tpu_first_level, tpu_level). The parts:

    history: the two float32 planes as the device holds them: the rows up to the last pulse's block (with the banded
      pulse filter's leading zeros) by the range band's padded columns.
    arrays: the plan's arrays (the first two levels' phases per child and pulse, the pulse filters).
    first_level: XLA's temporaries of one group's first level: the level kernel's coarse and fine tables beside its
      output, or its output beside the slices that the banded pulse filter copies from it (TPU_SLICES).
    later_levels: one first-level child through the later levels, at the largest of them: the level's input, padded
      input, phases and output beside its kernel's temporaries for all its parents at once (children_batch), and the
      final stage's tables.
    image: the tiles of the image formed so far (8 bytes a pixel of the padded grid), beside the last group's
      temporaries or the image the tiles are joined into (8 bytes a pixel), whichever is larger.
    upload: the blocks of the history the device holds while it is uploaded (ffbp2.UPLOAD_INFLIGHT + 2 of each plane),
      before the program runs.

    The history, arrays and temporaries are XLA's own count of the compiled program (its memory analysis) within -1 and
    +6 percent for a Capella spotlight's cuts of 38,575 to 94,300 pulses at 1,024 to 16,384 pixels, groups of 1 to 4,
    on a v6e and a v5e.

    -> dict(total, history, arrays, first_level, later_levels, image, upload, reserve) in bytes: total is the history
    and the arrays, the larger of the upload and the program's own (the larger of first_level and later_levels, which
    do not live at once, and the image), and TPU_RESERVE."""
    from . import ffbp2
    levels = plan['levels']
    lv = levels[0]
    P = lv['P']
    first = ffbp2.tpu_first_level(plan, ng, win_cap=win_cap, seg_cap=seg_cap)
    if first is None:                     # no range decimation at the first level: the history as given, XLA's path
        hist = temps = 8.0 * P * K
        g = min(ng, lv['C'])
    else:
        b, nc, g = first['band'], first['nc'], first['ng']
        hist = 8.0 * first['rows'] * b['Kpad']
        post = 0.0
        if first['banded']:               # the pulse filter's blocks sliced from the kernel's output (ffbp2.dec_p_rows)
            bf = ffbp2.banded_fir(lv['fir_p'], lv['Dp'], P)
            post = TPU_SLICES * 4.0 * bf['nbo'] * bf['block'] * b['Ko_pad']
        elif not first['fuse_p'] and lv['Dp'] > 1:
            post = 8.0 * (P + lv['Po']) * lv['Ko']
        temps = _tpu_call(1, nc, first['rows'], first['out'], b, lv, first['fuse_p'], post)
    temps += 8.0 * g * lv['Po'] * lv['Ko']                   # the group's first-level outputs
    arrays = 0.0
    for i, l in enumerate(levels[:ffbp2.HOST_LEVELS]):
        arrays += 8.0 * (1 if i == 0 else lv['C']) * l['C'] * l['P']
    for l in levels:
        if l['Dp'] > 1 and ffbp2.dense_pulse_filter(l):
            arrays += 4.0 * l['P'] * l['Po']
        elif l['Dp'] > 1:
            bf = ffbp2.banded_fir(l['fir_p'], l['Dp'], l['P'])
            arrays += 4.0 * bf['w'] * bf['block'] * bf['G']
    later, n_par = 0.0, 1
    for i, l in enumerate(levels[1:], 1):
        Cn = l['C']
        nc = (min(8, Cn) if i < ffbp2.HOST_LEVELS else (Cn if Cn <= 64 else 8))
        Np = 1 if i < ffbp2.HOST_LEVELS else n_par           # children (one parent at a time) or children_batch (all)
        held = 8.0 * n_par * (l['P'] * l['K'] + Cn * l['Po'] * l['Ko'] + Cn * l['P'])   # input, output, phases
        t = ffbp2.tpu_level(l, nc, win_cap=win_cap, seg_cap=seg_cap)
        if t is None:                     # XLA's path: the rotated children of a block (make_ffbp's budget)
            call = 3.0 * 8.0 * min(1 << 26, n_par * Cn * l['P'] * l['K'])
        else:
            post = 0.0 if t['fuse_p'] or l['Dp'] == 1 else 8.0 * (l['P'] + l['Po']) * l['Ko']
            held += 8.0 * Np * t['Pp'] * t['band']['Kpad']                                 # the padded input
            call = _tpu_call(Np, nc, t['Pp'], t['Pp'], t['band'], l, t['fuse_p'], post)
        later = max(later, held + call)
        n_par *= Cn
    fin = plan['final']
    T = plan['T']
    later = max(later, 8.0 * n_par * (8 * -(-fin['K'] // 8) + 2 * T) * 128 * -(-fin['P'] // 128) * 2)
    tiles, joined = 8.0 * plan['Nx'] * plan['Ny'], 8.0 * plan['nx'] * plan['ny']
    image = tiles + max(0.0, joined - max(temps, later))
    # the upload's blocks on their way to the device (ffbp2.prepare), before the program runs
    upload = 0.0 if first is None else 8.0 * (ffbp2.UPLOAD_INFLIGHT + 2) * ffbp2.UPLOAD_ROWS * first['band']['Kpad']
    total = hist + arrays + max(max(temps, later) + image, upload) + TPU_RESERVE
    return dict(total=total, history=hist, arrays=arrays, first_level=temps, later_levels=later, image=image,
                upload=upload, reserve=TPU_RESERVE)


def child_bytes(plan, backend='cpu'):
    """Host bytes of one first-level child on the cpu backend: all pulses and its output pulses at the decimated range
    length (8 bytes a sample)."""
    lv = plan['levels'][0]
    return 8.0 * lv['Ko'] * (lv['P'] + lv['Po'])


def cuda_child(lv0, isz, stream):
    """Device bytes of one CUDA first-level child (level lv0, isz bytes per complex sample in storage): CUDA_CHILD
    times its planes of all pulses, or when streaming its output planes and CUDA_CHILD times a block's planes."""
    if stream:
        return isz * lv0['Ko'] * (lv0['Po'] + CUDA_CHILD * STREAM_PULSES)
    return CUDA_CHILD * isz * lv0['Ko'] * lv0['P']


def cuda_rest(plan, isz):
    """Device bytes of one first-level child carried through the later levels at the largest of them: per child its
    input planes, the range-decimated intermediate of all its input pulses and the output planes; the deeper levels
    multiply the children by the earlier levels' C. isz: bytes per complex sample in storage."""
    n, worst = 1, 1
    for lv in plan['levels'][1:]:
        worst = max(worst, n * isz * (lv['P'] * lv['K'] + lv['C'] * (lv['P'] + lv['Po']) * lv['Ko']))
        n *= lv['C']
    return worst


def cuda_streams(planes, free):
    """Whether a host history of `planes` device bytes streams through the CUDA first level, given `free` bytes."""
    return planes > STREAM_FRACTION * free


def cuda_group(lv0, K, isz, free, stream):
    """First-level children per CUDA group: CUDA_GROUP, halved until the group fits in `free` bytes (the memory
    left after the image and the uploaded history; when streaming, less the block in flight), at most lv0's C."""
    per = cuda_child(lv0, isz, stream)
    if stream:
        free -= (8 + isz) * STREAM_PULSES * K          # the uploaded complex64 block and its planes
    ng = CUDA_GROUP
    while ng > 1 and min(ng, lv0['C']) * per > free:
        ng //= 2
    return min(ng, lv0['C'])


JAX_STREAM_SAMPLES = 1 << 26     # samples (pulses by range samples) a streamed block's children are rotated over at a
                                 # time: the in-memory program's own pulse blocks (ffbp2.make_ffbp's budget)


JAX_HEADROOM = 0.75       # the share of the jax device's free memory the in-memory program's buffers may take: XLA's
                          # allocator grows its pool in regions, and on a GPU a program whose buffers took 0.73 and 0.77
                          # of JAX's limit ran out of memory where one with 0.56 did not (Capella spotlights of 17 and
                          # 25 GB of planes, docs/performance.md)


def jax_child_bytes(plan, K, isz=8):
    """Device bytes of the jax backend's in-memory program (one_tile) beside the history's planes, isz bytes per
    complex sample of its element-wise type: XLA schedules the rotations of a first-level child's pulse blocks
    together, so the program holds about the rotated history: 1.1 times the planes, and about 20 bytes a sample of
    one pulse block (JAX_STREAM_SAMPLES samples, 1.3 GB), from XLA's own count of the compiled program's temporaries on
    a GPU (16.6 GB for the 16.9 GB of float32 planes of an 88,133-pulse spotlight, 20.7 GB for the 24.9 GB of a
    242,865-pulse one, 10.1 and 11.0 GB at float16; 4.5 and 3.2 GB for the first 20,000 pulses); and one child through
    the later levels."""
    lv = plan['levels'][0]
    return 1.1 * isz * lv['P'] * K + 20.0 * min(JAX_STREAM_SAMPLES, lv['P'] * K) + 3.0 * cuda_rest(plan, 8)


def jax_stream_bytes(plan, K, lay, n, cb, isz=4, wsz=4):
    """Device bytes of the jax backend's streamed first level (ffbp2.stream_layout's lay, n children per pass, cb per
    range-filter chunk; isz and wsz bytes per sample of the element-wise type and of the rows the pulse filter
    takes): two blocks of float32 planes (one arriving, one in use) and their planes in the element-wise type, a
    chunk's rotation and range filter (about 24 bytes per sample), the group's range-filtered block, joined rows and
    outputs, their phases, the later levels of one child at a time, and the image."""
    lv = plan['levels'][0]
    Ko, R, H = lv['Ko'], lay['R'], lay['H']
    block = 16.0 * R * K + (2.0 * isz * R * K if isz != 4 else 0.0)
    rot = 24.0 * cb * R * K
    rows = n * 2.0 * Ko * (R * (4 + wsz) + (2 * H + R) * wsz + 4 * lay['m'] + lay['rows'] * isz)
    phases = 8.0 * n * lay['total']
    later = 3.0 * cuda_rest(plan, 8) if len(plan['levels']) > 1 else 0.0
    image = 16.0 * plan['Nx'] * plan['Ny']
    return block + rot + rows + phases + later + image


def full_speed(plan, K, backend, isz=8):
    """Device memory the full-speed configuration requires, with the headroom FastSAR's sizing keeps: (total, parts
    dict of what full speed holds). isz: bytes per complex sample of the CUDA storage (4 for float16).
    CPU: groups of 8 children within a quarter of the available memory. CUDA: the image, the history uploaded (its
    planes within STREAM_FRACTION of the memory left after the image), groups of 8 children and one child carried
    through the later levels in what remains, as ffbp_cuda sizes them. TPU: the program with groups of TPU_GROUP
    children (tpu_need)."""
    lv = plan['levels'][0]
    image = 8.0 * plan['Nx'] * plan['Ny']
    if backend == 'tpu':
        n = tpu_need(plan, K, min(TPU_GROUP, lv['C']))
        return n['total'], dict(history=n['history'] + n['arrays'], first_level=n['first_level'],
                                later_levels=n['later_levels'], image=n['image'])
    if backend == 'jax':
        # the history's planes (uploaded as float32, a float16 pair converted on the device) and one first-level child
        # at a time, within JAX_HEADROOM of the free memory; with less, the jax former streams the history from host
        hist, child = float(isz) * lv['P'] * K, jax_child_bytes(plan, K, isz)
        total = max(8.0 * lv['P'] * K, hist + child) + 2 * image
        return total / JAX_HEADROOM, dict(history=hist, first_level=child, image=2 * image)
    if backend == 'cuda':
        hist, groups = float(isz) * lv['P'] * K, min(CUDA_GROUP, lv['C']) * cuda_child(lv, isz, False)
        rest = float(cuda_rest(plan, isz)) if len(plan['levels']) > 1 else 0.0
        return (image + max(hist / STREAM_FRACTION, hist + groups + rest),
                dict(history=hist, first_level=groups, later_levels=rest, image=image))
    groups = 8 * child_bytes(plan)
    return 4 * groups + image, dict(history=0.0, first_level=groups, image=image)


def cuda_plan(sizes, budget, *, autofocus=False, sva=False, joined=False):
    """Where the images of a process_cphd product live while the stages after formation run on a CUDA device.

    sizes: bytes of the arrays the product goes through, by name, those it has among 'ground' (the image as
    formed), 'mid' and 'slant' (to_slant's intermediate and its result), 'detected', 'ground_mid' and 'product'
    (the detected slant image, to_ground's intermediate and its result), and 'valid' (a mask of the ground image),
    'display' (the uint8 image of a SIDD, remapped from the last array). budget: device bytes the arrays and the
    stages' temporaries may take (_xp.cuda_budget()). autofocus, sva: whether those stages run.

    A stage needs the arrays it reads and writes that are on the device, and an eighth of the budget for its own
    blocks; autofocus, which writes a new image through blocks of up to 1 GiB, runs on the device only when the
    ground image is there. Of the placements whose every stage fits, the one that moves the fewest bytes between
    host and device is taken (an array on the host crosses once for every stage that reads or writes it).

    joined: the JAX path's accounting (a TPU). An array written on the device is made of blocks that are joined at
    the end, so it is there twice for a moment, and the join of a complex one takes 0.4 of it more (measured on a
    TPU v6e, which keeps complex numbers as two real arrays); autofocus and the display run in blocks whether the
    image is on the device or on the host, the correction writing a new image. Of two placements that move the
    same bytes the one that takes less of the device is taken: the last image of a complex product then goes to
    the host block by block instead of being joined on the device and copied.

    -> dict(place: {name: 'device' or 'host'}, fits: everything is on the device, need: the bytes that takes,
    budget)."""
    import itertools
    names = [k for k in ('ground', 'mid', 'slant', 'detected', 'ground_mid', 'product') if k in sizes]
    size = {k: float(sizes[k]) for k in names}
    valid, display = float(sizes.get('valid', 0)), float(sizes.get('display', 0))
    reserve = budget / 8
    # (arrays read, arrays written, device bytes beside them, runs only where its input is)
    stages = [(('ground',), ('ground',), 0.0, False)]                                      # baseband
    if autofocus and joined:                                         # the image is kept for the guard, with its planes
        stages.append((('ground',), ('ground',), size['ground'], False))
    elif autofocus:
        stages.append((('ground',), (), size['ground'] + 4 * min(size['ground'], float(1 << 30)), True))
    if 'mid' in size:
        stages += [(('ground',), ('mid',), 0.0, False), (('mid',), ('slant',), valid, False)]
        if sva:
            stages.append((('slant',), ('slant',), 0.0, False))
    elif valid:
        stages.append((('ground',), (), valid, True))
    if 'detected' in size:
        stages += [(('slant',), ('detected',), 0.0, False), (('detected',), ('ground_mid',), 0.0, False),
                   (('ground_mid',), ('product',), 0.0, False)]
    if display and not joined:
        stages.append(((names[-1],), (), 3 * display, True))

    def need(dev):
        worst = 0.0
        for read, written, extra, local in stages:
            if local and read[0] not in dev:
                continue
            if joined:                                              # the array read, the blocks written and their join
                made = sum((2.4 if k in ('ground', 'mid', 'slant') else 2.0) * size[k] for k in written if k in dev)
                worst = max(worst, sum(size[k] for k in read if k in dev) + made + extra)
            else:
                worst = max(worst, sum(size[k] for k in set(read + written) if k in dev) + extra)
        if joined and display and names[-1] in dev:
            worst = max(worst, size[names[-1]] + 2 * display)
        return worst + reserve

    def moved(dev):
        n = size['ground'] if 'ground' in dev else 0.0
        if not display and names[-1] in dev:
            n += size[names[-1]]                                    # a complex product comes to the host at the end
        for read, written, _, local in stages:
            if not local:
                n += sum(size[k] for k in read + written if k not in dev)
        return n
    best = None
    # megabytes moved (two sums of the same sizes in another order differ in their last digit), then the need
    cost = (lambda dev: (round((moved(dev) + (size[names[-1]] if display and names[-1] not in dev else 0.0)) / 2 ** 20),
                         need(dev))) if joined else moved
    for r in range(len(names), -1, -1):
        for dev in itertools.combinations(names, r):
            if need(dev) <= budget and (best is None or cost(dev) < cost(best)):
                best = dev
    best = () if best is None else best
    return dict(place={k: 'device' if k in best else 'host' for k in names},
                fits=need(tuple(names)) <= budget if joined else len(best) == len(names),
                need=need(tuple(names)), budget=float(budget))
