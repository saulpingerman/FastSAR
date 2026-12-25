# Platforms

What FastSAR runs on, how each platform is tested, and what is left out. A platform is supported when its tests
run at every release, experimental when it works but is not tested that way, and out when nothing tests it.

## Supported

| Platform | Backends | Tested |
|---|---|---|
| Linux on x86-64 | `cpu` (wheels with kernels for x86-64-v2, v3 with AVX2 and v4 with AVX-512) | CI on every push, Python 3.11 to 3.14 and the lowest dependency versions; a c4d-highmem-16 at every release |
| Linux on x86-64 with an Nvidia GPU | `cuda` (CuPy with the CUDA 12 runtime, installed by default), `jax` (`jax[cuda12]`) | an L4, an A100 and an H100 at every release |
| Cloud TPU v5e and v6e | `tpu`, `jax` (the `tpu` extra) | a v5e-1 and a v6e-1 at every release |
| Linux on 64-bit ARM | `cpu` (NEON kernels; the compiler needs GCC 12 or later) | CI on every push (GitHub's ARM runner, 4 cores) |
| macOS on Apple silicon | `cpu` | CI on every push from 0.5.0 (GitHub's macos-15 runner), split as described below |
| Python 3.11 to 3.14 | all | CI on Linux for each version (3.10, whose end of life was October 2026, was dropped at 1.0.0) |

**Long processes with JAX on a Blackwell GPU.** On a workstation with an RTX PRO 6000 Blackwell (driver 595.71.05, JAX
0.11.2), a process that ran FastSAR's tests of the `jax` and `cuda` backends one after another met a GPU memory fault
inside a JAX program after 26 to 34 minutes. Every later GPU call of that process then failed with an error
(`CUDA_ERROR_ILLEGAL_ADDRESS`); a new process works. No image was wrong without an error in the runs that compared
them. The same tests on an L4, an A100 and an H100 have not met it. The cause is not known, and `jax.clear_caches()`
between the tests did not prevent it. With `backend='cuda'` or `'auto'` on such a machine, `form_image`, `form_cphd`,
`process_cphd`, `process_stack`, `quicklook`, `backproject` and the stripmap focusers compile no JAX program. Of the 19
calls checked, two run JAX on its default device without being asked to: `burst.focus_burst` on a TOPS burst and
`stripmap.range_compress`.

The GPU backend needs an Nvidia driver for CUDA 12 or later; a CUDA 13 driver runs the CUDA 12 runtime that
FastSAR installs. The wheels carry prebuilt CPU kernels, so no compiler is needed; where one is present the
kernels are compiled for the exact processor on first use (`python -m fastsar.doctor` says which are in use).

What each function runs on:

| | `cpu` | `cuda` | `jax` | `tpu` |
|---|---|---|---|---|
| `form_cphd`, `process_cphd`, `quicklook`, `process_stack`, `ImageFormer`, `form_image` | yes | yes | yes | yes |
| `ExactFormer`, `backproject` | yes | yes | yes | runs the `jax` program |
| `stripmap.omegak`, `stripmap.rda`, `stripmap.focus_stripmap`, `stripmap.focus_orbit`, `burst.focus_burst` | yes | yes | yes | yes |
| `form_scansar` | yes | yes | yes, on a GPU | no |
| `form_sentinel1`, `tops.BurstFormer` | yes | yes | no | no |

Polar format with subimage curvature correction (`form_image(..., algorithm='pfa', pfa_subimages=...)`) forms on
every backend, as one polar-format picture does. The single picture of `cuda` and that of `cpu` differ by about -46 dB, the error
of the 6-tap read both make at the apparent positions, each on its own transform lengths; `pfa_subimages` or
`pfa_read='kaiser'` bring that error under -53 dB ([algorithms.md](algorithms.md#subimages-curvature-correction)). Omega-k and the range-Doppler algorithm run on every backend too:
C++ kernels on `cpu`, CUDA kernels on `cuda`, and one compiled program on `jax` and `tpu`, whose phase remainders are
float32 on a GPU or a TPU and float64 on a CPU or for `dtype='float64'`
([precision.md](precision.md#omega-k-and-the-range-doppler-algorithm)). `backend='auto'` takes the TPU, else the
GPU, else the CPU, as `form_image` does.

Sentinel-1 bursts are formed on `cpu` and `cuda` only; `jax` and `tpu` are out for 1.0, and a burst former for them
is planned for 1.1.

ScanSAR (`form_scansar`) forms on `cpu`, `cuda`, and `jax` on a GPU. The TPU is out for 1.0. On the PALSAR WB1
scene of record (ALPSRS104252900, 50 m spacing, GLO-90 heights) at the 0.5.0 candidate, JAX's program took 918 s on
a TPU v6e-1, 873 s of it in the burst kernel. The same call took 88 s on the 16 threads of a c4d-highmem-16 and
46 s on an L4. `backend='tpu'`, and `backend='jax'` where JAX's device is a TPU, raise `ValueError` before anything
is read, and `backend='auto'` on a TPU VM forms on its CPU. A ScanSAR kernel for the TPU is planned for 1.1.

Phase histories larger than the device: the `cpu` backend reads the history in place, and the `cuda` and `jax`
backends stream it from host memory through the first level. The `tpu` backend holds the whole history on the TPU,
up to about 23 to 29 GB of planes on a v6e and 7.5 to 12.5 GB on a v5e, by grid (most at 2,048 to 4,096 pixels,
least at 16,384 pixels, where the later levels and the image take the most), and a `MemoryError` beyond. The check
counts what the TPU program holds: the history's two float32 planes (8 bytes a sample) as the first level lays them
out, the plan's arrays, the first level's and the largest later level's kernel tables and outputs, the image, and
up to three upload blocks of each plane in flight (`memory.tpu_need`, within -1 and +6 percent of XLA's own count
on the programs measured).
`ImageFormer(backend='tpu')` raises the `MemoryError` when it is built, from the plan,
before it compiles a program or uploads anything. Streaming on the `tpu` backend is planned for 1.1
([performance.md](performance.md#memory)).

## Threads and processes

**Worker processes.** Start them with `spawn` (or `forkserver`), not `fork`: once a call of FastSAR has started threads in
the parent, a forked child inherits the kernels' thread pools without their threads, and its first call hangs without an
error. Reading a file (`io.read_cphd`) or remapping an image (`remap.nrl`) starts them, not only forming one. `fork` is
`multiprocessing`'s default on Linux up to Python 3.13.

```
import multiprocessing as mp
with mp.get_context('spawn').Pool(4) as pool:      # under if __name__ == '__main__':
    pool.map(form_one, paths)
```

A `PyTorch` `DataLoader` takes `multiprocessing_context='spawn'`. A pool forked before the process has called FastSAR
at all also works. Each process starts the backend for itself, and a GPU's memory is shared among them.

**Threads.** What several threads may share:

| Object | Shared by threads |
|---|---|
| The functions (`form_image`, `process_cphd`, `quicklook`, the readers, ...) | yes, each call with its own output file |
| `ImageFormer`, `ExactFormer` | yes: calls take turns, and each gives the image it gives alone. `ImageFormer.stage` runs beside a call. For images at the same time, give each thread a former |
| `tops.BurstFormer` | `plane` yes; `release` only after every `plane` has returned |
| Histories, results and `meta` | to read. `stack.shift_image(inplace=True)` and `moving.baseband` write into the image given |

The calls share the host's cores and the device's memory, so threads that form at the same time gain little on one device.

**Several GPUs.** A `cuda` call runs on CuPy's current device (`with cupy.cuda.Device(1): ...`), and a former on the device it was
made on. For two GPUs at once give each a thread with a former of its own.

**CuPy streams.** A `cuda` call works on CuPy's current stream. For one of your own take `cupy.cuda.Stream()`; on
`Stream(non_blocking=True)` CuPy's own Fourier transforms met memory faults here, without FastSAR too. With
`CUPY_CUDA_PER_THREAD_DEFAULT_STREAM=1` the threads that prepare a mosaic's patches would each work on a stream of
their own, and images can be wrong: make such calls inside `with cupy.cuda.Stream():`.

**An image from `cuda` handed back to CuPy.** The image a `cuda` call returns lies in page-locked memory, and `cupy.asarray(img)`
copies from it after it returns. Work on `img` in place only once that copy is complete
(`cupy.asarray(img, blocking=True)`, or a synchronization of the stream); dropping `img` is safe.

## Experimental

- **The Metal backend of `ExactFormer`** (`backend='metal'`, Apple GPUs). It was measured on an M2 MacBook Air at
  0.1.2 and has not run on real Apple hardware since. GitHub's macOS runners expose only a paravirtual GPU, so CI
  runs `tests/test_metal.py` there for information and does not gate on it. `backend='auto'` does not choose Metal;
  ask for it by name. Its first use in a process warns with `fastsar.ExperimentalWarning`.

## Out

| Platform | Why |
|---|---|
| Windows | No wheel, never tested. WSL2 runs the Linux build, also untested. |
| Intel Macs | No wheel. GitHub stops offering x86-64 macOS runners after macOS 15 retires (autumn 2027). |
| Linux with musl (Alpine) | No wheel. pip builds the source distribution, which needs a C++ compiler for the CPU kernels; untested. |
| Linux on ARM with an Nvidia GPU (GH200, DGX Spark) | CuPy is not part of the default installation there, and no such machine tests the GPU paths. `pip install "fastsar[cuda]"` may work. |
| AMD and Intel GPUs | No kernels. JAX on those devices is untested. |
| The CUDA 13 runtime (`cupy-cuda13x`) | The CUDA 12 runtime runs under CUDA 13 drivers. Ask in an issue if you need it. |
| TPU v4, v5p, v7 | Untested. The `tpu` and `jax` backends may well run there. |
| Python 3.15 | Added once JAX, CuPy and sarpy publish wheels for it. |

## The macOS CI job

GitHub's standard macOS runner has 3 cores of an M1 and 7 GB of memory. Run in one process, the CPU suite's
memory grows as it goes, because what each module leaves resident adds up: to 5.7 GB at `test_sentinel1_tops.py`
on the 16 GB ARM runner, and to 8.7 GB on a 16-vCPU c4d. No module needs more than 2.6 GB on its own. The job
therefore runs `nox -s macos`, which runs the modules in groups of six, one process per group, with a limit of
5 GB per test.

Left out of that job (`MACOS_SKIP` in `noxfile.py`):

| Module | Why | Where it runs instead |
|---|---|---|
| `tests/test_metal.py` | The Metal backend is experimental and the runner's GPU is paravirtual | An informational step of the same job, which does not fail it |

Every other module runs.

## Measured speed by platform

Times for each device are in [performance.md](performance.md). They are measured at the release they describe;
the ARM and Apple silicon figures there date from 0.1.2 and will be measured again at 1.0.0.
