# Versioning, deprecation and experimental features

This policy takes force with FastSAR 1.0.0. FastSAR 0.5.0 was the candidate for 1.0's public API and already
deprecated as the rule below does: every change it made to a public name kept the earlier call working, with a
warning, through the rest of 0.x, and 1.0.0, the first major release, removed those shims. [Migrating](migrating.md)
lists them, with the line to write instead of each.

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
- which kernel, plan or tile size a call chooses, which backend `'auto'` takes, and speed, except the factorized
  former's default plans ([below](#the-default-plan));
- [experimental features](#experimental-features).

## Images

The backends agree to their rounding, not bit for bit, except on small grids, where `cuda` gates the history in range
by default and the images differ by about the former's own error
([precision.md](precision.md#the-backends-against-each-other)). A patch release changes an image only to fix a defect,
and its changelog says by how much, in dB against the previous release on the record collections. A minor release
changes a default that alters images only with a stated reason, and keeps the former behavior available through an
argument.

## The default plan

Defaults freeze at 1.0, with one exception: the factorized former's default plan per device class
([precision.md](precision.md#the-default-plan)), 0.4 on every class in 1.0. A 1.x minor release may change a device
class's default plan for speed, or give a device that took the common plan a plan of its own, where the accuracy
floor holds: no record image more than 0.5 dB less accurate than the previous release's. The change is announced in
the changelog with the measured times and errors. `pmax=<number>` pins the plan on every device and version.

## Deprecation

Anything public that is to be removed or changed incompatibly is first deprecated in a minor release. It keeps
working and warns with `fastsar.FastSARDeprecationWarning`, which names its replacement and the release that removes
it, and it is listed under Deprecated in the changelog and in api.md. It warns through at least
two minor releases (the one that deprecates it and the next) and is removed only in a major release after them.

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

In 1.0 the experimental features are reading ERS-1/2 raw data (`io.read_ers`), time-of-arrival CPHD files and CPHD
0.3 files (`io.read_cphd` and everything that reads through it), Sentinel-1 wave-mode Level-0 data
(`io.read_sentinel1`: ESA distributes no wave Level-0 product), and the `metal` backend of `ExactFormer`.
`backend='auto'` never chooses Metal. Sentinel-1 EW bursts left "experimental" at 1.0.0 on their agreement with
ESA's SLCs. RADARSAT-1 raw data left the public API at 1.0.0, since no real frame had been formed:
`io.read_collection` refuses it.

Out of scope for 1.0, and refused with a `ValueError` that says so: Sentinel-1 bursts on the `jax` and `tpu`
backends (`form_sentinel1`, `tops.BurstFormer`, `tops.slc_burst`; `'auto'` forms on the CPU of a TPU host). A burst
former for them is planned for 1.1. Also out for 1.0 and planned for 1.1: streaming a phase history larger than the
TPU's memory on the `tpu` backend, which raises `MemoryError` there ([platforms.md](platforms.md)).

## Warnings

Every warning FastSAR raises at run time is a `fastsar.FastSARWarning`, a `UserWarning`:

| Class | Raised when |
|---|---|
| `fastsar.MemoryWarning` | a former falls back to a slower path for lack of memory, or an image needs more host memory than is free |
| `fastsar.TerrainWarning` | a DEM disagrees with the collection's scene height |
| `fastsar.DataWarning` | the input file departs from its format or from its producer's other files, and the reader works around it (a band off its sample grid, a grid wider than the band its samples hold, a delay window wider than the frequency spacing allows, a Capella moving beam of processor 3.10 to 3.19, an ERS-2 Doppler centroid that may lie beyond half a PRF, an orbit far from the pulses, interference at PALSAR's carrier, a PALSAR quad-pol product that states the chirp rate of another pulse) |
| `fastsar.ExperimentalWarning` | the first use in a process of an experimental feature |
| `fastsar.FastSARWarning` itself | other conditions worth a look: a tile size that misses its predicted error, a polar-format grid whose range axis is far from the line of sight, a pulse train too uneven for polar format, a factorized image's grid deeper than the range period c / (2 df), a range window given with range-compressed data, a track that `stripmap.focus_orbit` finds uneven, a grid that misses the scene, a `stack.ground_grid` center without a height, pixels for which a DEM has no height, a SICD template's calibration left out, an output of `process_stack` named for another format, frequencies under 1 MHz |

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
