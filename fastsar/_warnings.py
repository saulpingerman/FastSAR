"""FastSAR's warning classes, and the helpers that raise them (docs/versioning.md).

    FastSARWarning              base of FastSAR's run-time warnings (a UserWarning)
        MemoryWarning           a slower path taken for lack of memory (fastsar.memory)
        TerrainWarning          a DEM that disagrees with the collection (fastsar.terrain)
        DataWarning             an anomaly of the input file that the reader works around
        ExperimentalWarning     the first use in a process of a feature outside the API promise
    FastSARDeprecationWarning   a DeprecationWarning: a call that still works but will not in a later major release

Warnings are raised at the first frame outside the package, the caller's line, so that Python's default filters
show a deprecation in a script or a notebook and the location points at the user's code.
"""
import os
import sys
import warnings

__all__ = ['FastSARWarning', 'DataWarning', 'ExperimentalWarning', 'FastSARDeprecationWarning']


class FastSARWarning(UserWarning):
    """Base class of FastSAR's run-time warnings. A UserWarning, so that filters on UserWarning still apply;
    warnings.simplefilter('ignore', fastsar.FastSARWarning) silences them all but the deprecations."""


class DataWarning(FastSARWarning):
    """The input file departs from its format or from what its producer's other files state, and the reader worked
    around it (the message says how; the result's notes keep it): a band off its sample grid, a grid wider than the
    band its samples hold, a delay window wider than the frequency spacing allows, a Capella moving beam of processor
    3.10 to 3.19, an ERS-2 Doppler centroid that may lie beyond half a PRF, an orbit far from the pulses."""


class ExperimentalWarning(FastSARWarning):
    """The first use in a process of an experimental feature: one that has not been checked against the vendor's
    own product on real files, and that may change or go in any minor release (docs/versioning.md). Raised once per
    process and feature; warnings.simplefilter('ignore', fastsar.ExperimentalWarning) silences it."""


class FastSARDeprecationWarning(DeprecationWarning):
    """A call that FastSAR still accepts but that stops working in a later major release; the message names the
    replacement and the release. Raised at the caller's line, so that Python's default filters show it in scripts and
    notebooks."""


for _c in (FastSARWarning, DataWarning, ExperimentalWarning, FastSARDeprecationWarning):
    _c.__module__ = 'fastsar'

_PKG = os.path.dirname(os.path.abspath(__file__)) + os.sep


def _outside():
    """The stacklevel, for a warnings.warn called by this module's caller, of the first frame outside the package."""
    f, level = sys._getframe(2), 2
    while f is not None and os.path.abspath(f.f_code.co_filename).startswith(_PKG):
        f, level = f.f_back, level + 1
    return level if f is not None else 2


def warn(message, category=FastSARWarning):
    """warnings.warn at the caller's line: the first frame outside the package."""
    warnings.warn(message, category, stacklevel=_outside())


def deprecated(message, since, removal):
    """A FastSARDeprecationWarning at the caller's line, with the releases that deprecated and remove what it names.
    (No call is deprecated in 1.0: 0.5.0's deprecations were removed in 1.0.0.)"""
    warnings.warn(f'{message} (deprecated in FastSAR {since}; removed in {removal})', FastSARDeprecationWarning,
                  stacklevel=_outside())


# experimental features: the key each warns under, and what it is
EXPERIMENTAL = {
    'ers': 'reading ERS-1/2 raw data (io.read_ers) is experimental: its images have not been compared with an ESA '
           'or ASF processed product',
    'radarsat1': 'reading RADARSAT-1 raw data is experimental and outside the public API (io.read_collection reads it '
                 'with an internal reader): it has not been run on a real file, only on look-alikes written from the '
                 'format documents',
    'toa': 'reading a time-of-arrival (TOA) CPHD file is experimental: the transform to frequency samples is checked '
           "only against FastSAR's own writer, since no public TOA file exists",
    'cphd03': 'reading a CPHD 0.3 file is experimental: the reader is checked only on simulated files',
    'sentinel1_ew': "Sentinel-1 EW bursts are experimental: they agree with ESA's SLCs, but their geolocation has "
                    'not been checked against surveyed reflectors',
    'sentinel1_wave': 'reading Sentinel-1 wave-mode Level-0 data is experimental: ESA distributes no wave Level-0 '
                      "product, so none has been compared with ESA's WV SLC; the imagettes of the swath read are read as "
                      'one collection (pulses= picks one)',
    'metal': "ExactFormer's metal backend (Apple GPUs) is experimental: it is not tested on every release, and "
             "backend='auto' does not choose it",
}
_SEEN = set()


def experimental(feature):
    """An ExperimentalWarning for `feature` (a key of EXPERIMENTAL), once per process."""
    if feature in _SEEN:
        return
    warnings.warn(EXPERIMENTAL[feature] + '; it may change in any minor release (docs/versioning.md)',
                  ExperimentalWarning, stacklevel=_outside())
    _SEEN.add(feature)
