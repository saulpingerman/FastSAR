# Versioning, deprecation and experimental features

This policy takes force with FastSAR 1.0.0. FastSAR 0.5.0 is the candidate for 1.0's public API and already
follows the deprecation rule below: every change it makes to a public name keeps the earlier call working, with a
warning, through the rest of 0.x, and 1.0.0 removes those shims. [Migrating to 0.5](#migrating-to-05) lists them.

## Versions

From 1.0.0 FastSAR follows [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).

- A patch release (1.0.x) fixes defects.
- A minor release (1.x.0) adds functions, keywords, backends or data types, deprecates, and may raise the minimum
  versions of Python and of the dependencies.
- A major release (x.0.0) removes what was deprecated and makes any other incompatible change.

## What is public

The promise covers:

- the names in `fastsar.__all__` and in the `__all__` of each module that [api.md](api.md) lists, and
  `python -m fastsar.doctor` (also `fastsar-doctor`), its options and its exit codes;
- their parameters: the names, the order of the positional ones, which ones are keyword-only, the documented
  defaults and the accepted values;
- the documented keys of the dicts they return, and of the readers' `meta`;
- the warning and exception classes ([below](#warnings));
- the files they write, as the SICD, SIDD, GeoTIFF and PNG standards define them, and the JSON sidecar of the
  Sentinel-1 writers;
- the environment variables of the stable table in
  [performance.md](performance.md#environment-variables).

It does not cover:

- names that start with an underscore, names a module leaves out of its `__all__`, and modules that api.md does not
  list (`fastsar.metal`, `fastsar.pfa2`, `fastsar.ffbp2` and the other implementation modules);
- the text of notes, warnings and error messages, and the keys of `timing`;
- the internal environment variables;
- which kernel, plan or tile size a call chooses, which backend `'auto'` takes, and speed;
- [experimental features](#experimental-features).

## Images

The backends agree to their rounding, not bit for bit ([precision.md](precision.md)). A patch release changes an
image only to fix a defect, and its changelog says by how much, in dB against the previous release on the record
collections. A minor release changes a default that alters images only with a stated reason, and keeps the former
behaviour available through an argument.

## Deprecation

Anything public that is to be removed or changed incompatibly is first deprecated in a minor release. It keeps
working and warns with `fastsar.FastSARDeprecationWarning`, which names its replacement and the release that removes
it, and it is listed under Deprecated in the changelog and in [api.md](api.md#deprecated). It warns through at least
one minor release and is removed only in a major release.

`FastSARDeprecationWarning` is a `DeprecationWarning` raised at the line of the caller's code. Python's default
filters therefore show it in a script, at a notebook's prompt and under pytest, and hide it when the call comes from
another library. To see every one, or to make them errors in a test suite:

```python
import warnings, fastsar
warnings.simplefilter('always', fastsar.FastSARDeprecationWarning)    # or 'error'
```

## Experimental features

An experimental feature is one that has not been checked on real files against the vendor's own product: there is
no such file in the open, or the check has not yet been made. The README's table and [api.md](api.md#experimental)
mark each, with what limits it. Its first use in a process warns with `fastsar.ExperimentalWarning`, once. It may
change or go in any minor release. A feature stops being experimental when it passes a release's checks on real
files that its development did not use, including the comparison with the vendor's product; the changelog says so.

In 0.5.0 the experimental features are reading ERS-1/2 raw data (`io.read_ers`), RADARSAT-1 raw data
(`io.read_radarsat1`), time-of-arrival CPHD files and CPHD 0.3 files (`io.read_cphd` and everything that reads
through it), Sentinel-1 EW bursts (`form_sentinel1`, `io.read_sentinel1`), and the `metal` backend of
`ExactFormer`. `backend='auto'` never chooses Metal. RADARSAT-1 leaves the public API at 1.0.0 unless a real frame
has been formed by then.

Out of scope for 1.0, and refused with a `ValueError` that says so: Sentinel-1 bursts on the `jax` and `tpu`
backends (`form_sentinel1`, `tops.BurstFormer`, `tops.slc_burst`; `'auto'` forms on the CPU of a TPU host). A burst
former for them is planned for 1.1.

## Warnings

Every warning FastSAR raises at run time is a `fastsar.FastSARWarning`, a `UserWarning`:

| Class | Raised when |
|---|---|
| `fastsar.MemoryWarning` | a former falls back to a slower path for lack of memory |
| `fastsar.TerrainWarning` | a DEM disagrees with the collection's scene height |
| `fastsar.DataWarning` | the input file departs from its format or from its producer's other files, and the reader works around it (a band off its sample grid, a grid wider than the band its samples hold, a delay window wider than the frequency spacing allows, a Capella moving beam of processor 3.10 to 3.15, an ERS-2 Doppler centroid that may lie beyond half a PRF, an orbit far from the pulses) |
| `fastsar.ExperimentalWarning` | the first use in a process of an experimental feature |
| `fastsar.FastSARWarning` itself | other conditions worth a look: a tile size that misses its predicted error, a polar-format grid whose range axis is far from the line of sight |

`fastsar.FastSARDeprecationWarning` is not a `FastSARWarning`, so that silencing the run-time warnings leaves the
deprecations visible:

```python
import warnings, fastsar
warnings.simplefilter('ignore', fastsar.FastSARWarning)               # all but the deprecations
warnings.simplefilter('ignore', fastsar.ExperimentalWarning)          # one class
```

Filter by class: the text of a message may change in any release. The same text is kept in the result's `notes`.

## Supported versions

Each minor release supports the Python versions released in the three years before it, and NumPy, SciPy and JAX
releases of the two years before it ([Scientific Python SPEC 0](https://scientific-python.org/specs/spec-0000/)).
Fixes go to the latest minor release.

## Migrating to 0.5

Each of these still works in 0.5.x with a `FastSARDeprecationWarning`, and stops working in 1.0.0.

| Before 0.5.0 | From 0.5.0 |
|---|---|
| options given by position, as `io.read_cphd(path, None, 0, True)` or `sim.make_collect(0.5, 60.0)` | by keyword: `io.read_cphd(path, channel=0, meta=True)`; the functions concerned are listed in [api.md](api.md#deprecated) |
| `troposphere=None` in `form_cphd`, `process_cphd`, `process_stack`, `io.read_cphd`, `quicklook`'s `reader_options` and `form_sentinel1` | `troposphere='auto'` (the default) |
| `troposphere=None` in `io.read_nisar`, `read_palsar`, `read_ers`, `read_radarsat1`, `read_sentinel1` (no correction) | `troposphere=False` |
| `troposphere=True` in `io.read_cphd` | `troposphere='file'` |
| `tops.write_ground(out, path)`, `tops.write_slc(result, path)` | `tops.write_ground(path, out)`, `tops.write_slc(path, result)`, path first as in the other writers |
| `form_scansar(...)['seconds']` | `form_scansar(...)['timing']['total']` |
| `products.project(points, ant, **grid)` with keys beyond the grid's six | only `nx, ny, spx, spy, e1, e2` |
| `ImageFormer(padded=...)` | none: it is internal to `patches.form_mosaic` |
| `FFBP_CPU_FLAGS` | `FASTSAR_CPU_FLAGS` |
| `FASTSAR_PFA_PROGRAM=jax` (the polar-format program of 0.3.0) | unset: every backend forms polar format by its own stages |

Without a warning, since they were never public: `form_cphd(_plan=)` and the `_cuda` and `_jax` keywords of
`planes.deramp`, `to_slant`, `to_ground`, `regrid`, `weighting.sva` and `moving.baseband` moved to private helpers.
`backend='auto'` no longer chooses Metal on a Mac (pass `backend='metal'`), and `form_sentinel1` refuses the `jax`
and `tpu` backends.
