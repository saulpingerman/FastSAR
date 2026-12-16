# Contributing to FastSAR

Bug reports, questions and pull requests are welcome. Please open an issue first for a change that touches a
kernel or the public API, so the approach can be agreed before the code is written.

The public API is what [docs/versioning.md](docs/versioning.md) says it is. `tests/test_api_surface.py` compares it
with a committed snapshot and checks the signatures written in `docs/api.md`, so a change to it fails the tests
until it is deliberate: then `python tests/test_api_surface.py --update` rewrites the snapshot, `docs/api.md` gets
the new signature, and the changelog says what changed. A change that could break a caller is deprecated first,
with a shim that keeps the old call working and warns (`fastsar._warnings`).

## Development setup

```bash
git clone https://github.com/saulpingerman/FastSAR
cd FastSAR
uv sync --group test            # the versions pinned in uv.lock, with the test packages; --group dev adds nox
```

or, with pip, `pip install -e ".[io,test]"` (add `cuda` on a machine with an Nvidia GPU: `".[cuda,io,test]"`).
A checkout has no prebuilt kernels, so its CPU backend needs a C++ compiler: `g++` with OpenMP on Linux (GCC 12 or later on ARM), Apple's clang on macOS. The `test` dependency group (and the `test` extra) holds pytest and the
packages some tests need that are not dependencies of the library: `sarpy` (the independent reader of the files
FastSAR writes: `tests/test_chain.py`, `test_process.py`, `test_sidd.py`, `test_nitf.py`, `test_native_sicd.py`, `test_native_cphd.py`), `finufft`
(`tests/test_insar.py`), `rasterio` (`products.write_geotiff`, `read_dem` and map projections other than
latitude/longitude) and `sarkit` (consistency checks in `tests/test_chain.py`).

## Running the tests

The tests are pytest modules on small simulated scenes; the CPU suite takes about four minutes on eight cores.
From the repository root:

```bash
uv run pytest                          # every test this machine can run
uv run pytest tests/test_exact.py -s   # one module, with the measurements each test prints
uv run pytest -k "bp and cpu"          # tests by name
```

Tests that need hardware are marked `cuda` (CuPy and an Nvidia GPU) or `tpu` (a Cloud TPU) and are skipped on a
machine without it; `--require cuda`, `--require tpu` or `--require cuda,tpu` makes a missing device a failure, for
runs on those machines. Tests that compare backends run once per backend (`cpu`, `jax`, and `cuda` or `tpu` where
present). Tests that need a package of the `test` group are skipped without it; `--require io` makes that a
failure.

Each test's peak resident memory is checked against `--max-rss-gb` (default 12, or `FASTSAR_TEST_MAX_GB`): a test
above it fails, and a process that reaches 1.5 times the limit is stopped so that a runaway test cannot exhaust the
machine. The summary lists the peak of each module. Each test has 600 s (`pytest-timeout`, set in `pyproject.toml`;
`--timeout` overrides it). For the CPU kernels, set `OMP_NUM_THREADS` to the number of physical cores. A few tests
read real collections where the machine has them (`FASTSAR_TEST_DATA`, the data directory of the measurement
records; `FASTSAR_CPHD03_FILE`, a CPHD 0.3 file) and are skipped elsewhere.

[nox](https://nox.thea.codes) runs the suite in fresh environments made by uv (`uv tool install nox`, or
`uv sync --group dev`):

```bash
nox                  # tests on Python 3.10 to 3.14, and lowest: numpy, scipy and jax at their lower bounds
nox -s tests-3.12    # one Python
nox -s macos         # the suite in groups of modules, one process each, as the macOS CI job runs it
nox -s cuda          # on a machine with an Nvidia GPU: installs the cuda extra, runs with --require cuda
nox -s tpu           # on a Cloud TPU VM: installs the tpu extra, runs with --require tpu
nox -s tests-3.12 -- -k exact -s     # arguments after -- go to pytest
```

The nox sessions pass `--require io`. GitHub Actions runs `tests` on each Python, the Python 3.12 tests on 64-bit ARM
Linux, `macos` on Apple silicon (the modules left out of it, and why, are `MACOS_SKIP` in `noxfile.py` and
[docs/platforms.md](docs/platforms.md#the-macos-ci-job)), `lowest`, and a packaging job (sdist and wheel built and
checked, the wheel installed with the `io`, `geo` and `raw` extras, its CPU kernel compiled from site-packages and
every script of `examples/` run with `--simulate`) on every push and pull request, and weekly (CPU only). The
`real data` workflow runs the examples on real open collections once a week, when switched on
(`.github/workflows/real-data.yml` says how). `python tests/run_all.py` remains for scripts written for
the former runner: it runs pytest with the same options (`-t` seconds per test, `--max-rss-gb`, `--require`,
module names to select, `-v` for every test's output) and, as before, fails when a test package is missing;
`run_all.py -t` overrides the 600 s limit per test as `pytest --timeout` does.

| Module | Checks |
|---|---|
| `test_api.py` | every backend this machine has against the JAX program, and polar format |
| `test_ffbp_cpu.py` | C++ kernels against the dense JAX image, two and three levels |
| `test_ffbp_cuda.py` | CUDA kernels against the dense JAX image (needs a GPU) |
| `test_pallas_fused.py` | TPU level kernel in interpret mode (runs on a CPU) |
| `test_pallas_final.py` | TPU final-stage kernel in interpret mode (runs on a CPU) |
| `test_pallas_e2e.py` | TPU kernels end to end in interpret mode (runs on a CPU) |
| `test_autofocus.py` | phase gradient autofocus on the JAX and CPU backends, and CUDA and TPU where present |
| `test_stripmap.py` | stripmap omega-k and RDA against float64 backprojection |
| `test_patches.py` | patch mosaics for stripmap and non-linear tracks |
| `test_burst.py` | ScanSAR and TOPS burst focusing |
| `test_products.py` | layover projection, geocoding, multilooking, Pauli |
| `test_bp.py` | exact backprojection: backends, bistatic, orbital range, moving reference |
| `test_io.py` | CPHD helpers: frequency resampling, re-referencing, geodetic conversions |
| `test_wide_angle.py` | 10 to 360 degree apertures against exact backprojection |
| `test_insar.py` | change detection and interferometric height (needs finufft) |
| `test_chain.py` | simulated CPHD to geolocation, map GeoTIFFs, SICD and autofocus (needs sarpy, rasterio, sarkit) |
| `test_exact.py` | ExactFormer: 1 to 600 km and a wide near-range grid against backprojection, validation |
| `test_units.py` | filters, program cache, aperture weights, mosaic pieces, input checks |
| `test_cphd.py` | read_cphd and form_cphd on simulated collections (stand-in CPHD reader) |
| `test_planning.py` | bucket planning, memory models, TPU out-of-memory retry, program cache |
| `test_accuracy.py` | tile-size and oversampling errors against exact backprojection |
| `test_raw.py` | raw-data range compression; NISAR, ALOS PALSAR (stripmap and ScanSAR), Sentinel-1 stripmap, ERS and RADARSAT-1 look-alikes read by their readers and formed |
| `test_sentinel1.py` | Sentinel-1 Level-0 packet decoder against the specification's worked examples, header parser, orbit record |
| `test_sentinel1_tops.py` | Sentinel-1 IW and EW bursts: steering, the beam window of exact backprojection on every backend, the burst former, radiometry, SLC and ground products |
| `test_toa.py` | time-of-arrival CPHD: the transform between the domains, the reader on every signal format, images of one collection as an FX and as a TOA file |
| `test_range_window.py` | the slant range a file's samples hold: the reader's window, mosaics and spotlights formed beyond it |
| `test_combined.py` | features that meet in one call: a TOA file under the range window, slant-plane products beyond it, `backend='auto'` on a TOA file, a ScanSAR burst under the beam window |
| `test_metal.py` | Metal `ExactFormer` against the CPU kernel (Apple GPUs; skipped elsewhere) |
| `test_docs.py` | every Python block of README.md and docs/*.md, a page's blocks in order, on small simulated files (`tests/docs_data.py`); a block whose prose assumes names it does not define names a stand-in in an HTML comment before it |
| `test_examples.py` | every script of `examples/` in its `--simulate` mode, in a subprocess |

`test_ffbp_cpu.py`, `test_ffbp_cuda.py` and the three `test_pallas_*.py` modules compare each error with a limit
set about 5 dB above the value measured when the limit was set. A test that checks several cases reports every
case that failed.

## Code conventions

The package has no type annotations and no `py.typed` marker; keep it that way rather than adding partial hints.
Lines run to 120 characters. Public functions carry a docstring that gives units (meters, seconds, Hz, dB) and
array shapes; optional packages are imported inside the functions that need them, after `_deps.require(...)`, so
that a missing one raises an `ImportError` naming the extra to install.

## Pull requests

- Keep a pull request to one change, and state in the description which tests ran and on which devices.
- A change to a kernel should report the error against the JAX program or exact backprojection before and after,
  as the tests print it.
- A change that adds a result to the documentation should say what data it comes from. Results from simulated
  data are labeled as test results.
- Do not commit data files (CPHD, SICD, NITF, `.npy`) or build artifacts.

## Releasing

1. Run the full suite on a CPU machine, on a machine with an Nvidia GPU (`nox -s cuda`) and on a Cloud TPU VM
   (`nox -s tpu`), and form a few collections that were not used in development.
2. Set `__version__` in `fastsar/__init__.py` and the version in `CITATION.cff`, date the version in `CHANGELOG.md`
   and `CITATION.cff`, and point the changelog's compare link at the new tag instead of `HEAD`. The README links
   point at `main` so that they resolve on GitHub between releases and on PyPI, whose copy of the README cannot be changed
   after upload.
3. `rm -rf build dist *.egg-info && uv build && uvx twine check dist/*`, then install the wheel in a fresh
   environment with a C++ compiler and run `python examples/chain.py --simulate out` (the `package` job does the same).
   Run the `wheels` workflow at the release commit. A release carries its platform wheels and the source
   distribution, and no pure wheel: remove `dist/*-none-any.whl` and put the workflow's wheels in `dist/` before
   the upload. Platforms without a wheel then install the source distribution.
4. Commit, tag annotated (`git tag -a vX.Y.Z -m "FastSAR X.Y.Z"`), push the tag, upload with `uvx twine upload
   dist/*`, and publish the GitHub release with the changelog section as its notes.

## Platform wheels

`uv build` gives the source distribution and a pure wheel with the kernel sources. The wheels published for
Linux x86-64, Linux 64-bit ARM and macOS on Apple silicon also carry the kernels prebuilt: with `FASTSAR_PREBUILT=1`
in the environment, `setup.py` compiles every kernel of `fastsar/_build.py`'s `KERNELS` table at every level of
its `LEVELS` table into `fastsar/_prebuilt` of the wheel, with a manifest of the source hash of each, and tags the
wheel `py3-none-<platform>`. The `wheels` workflow (run by hand or on a version tag) does this with cibuildwheel in
the manylinux_2_28 images and on a macOS runner, and tests each wheel without a compiler and with one
(`tests/wheel_check.py`). Locally, for Linux:

```bash
uvx cibuildwheel --platform linux        # needs docker; the wheel is written to wheelhouse/
```

A kernel added to the package needs a row in `KERNELS` with the flags its module passes to `shared_object`;
`tests/test_kernels.py` compares the table with the modules, builds the objects and forms images with each level
the test machine's processor runs. To try the prebuilt objects in a checkout, build them in place with
`python -c "from fastsar import _build; _build.build_prebuilt(_build.PREBUILT_DIR)"` and set
`FASTSAR_KERNELS=prebuilt`.

## Reporting a bug

Use the bug report template. Include the FastSAR version (`fastsar.__version__`, and the commit for a source
checkout), the backend, the device, the Python, JAX and CuPy
versions, and if possible a script that reproduces the problem on a simulated scene (`fastsar.sim`), since radar
data files are often large or not shareable.
