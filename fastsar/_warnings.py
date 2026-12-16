"""FastSAR's warning classes, and the helpers that raise them and keep earlier calls working (docs/versioning.md).

    FastSARWarning              base of FastSAR's run-time warnings (a UserWarning)
        MemoryWarning           a slower path taken for lack of memory (fastsar.memory)
        TerrainWarning          a DEM that disagrees with the collection (fastsar.terrain)
        DataWarning             an anomaly of the input file that the reader works around
        ExperimentalWarning     the first use in a process of a feature outside the API promise
    FastSARDeprecationWarning   a DeprecationWarning: a call that still works but will not in 1.0.0

Warnings are raised at the first frame outside the package, the caller's line, so that Python's default filters
show a deprecation in a script or a notebook and the location points at the user's code.
"""
import functools
import inspect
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
    3.10 to 3.15, an ERS-2 Doppler centroid that may lie beyond half a PRF, an orbit far from the pulses."""


class ExperimentalWarning(FastSARWarning):
    """The first use in a process of an experimental feature: one that has not been checked against the vendor's
    own product on real files, and that may change or go in any minor release (docs/versioning.md). Raised once per
    process and feature; warnings.simplefilter('ignore', fastsar.ExperimentalWarning) silences it."""


class FastSARDeprecationWarning(DeprecationWarning):
    """A call that FastSAR still accepts but that stops working in 1.0.0; the message names the replacement. Raised
    at the caller's line, so that Python's default filters show it in scripts and notebooks."""


for _c in (FastSARWarning, DataWarning, ExperimentalWarning, FastSARDeprecationWarning):
    _c.__module__ = 'fastsar'

_PKG = os.path.dirname(os.path.abspath(__file__)) + os.sep
REMOVAL = '1.0.0'


def _outside():
    """The stacklevel, for a warnings.warn called by this module's caller, of the first frame outside the package."""
    f, level = sys._getframe(2), 2
    while f is not None and os.path.abspath(f.f_code.co_filename).startswith(_PKG):
        f, level = f.f_back, level + 1
    return level if f is not None else 2


def warn(message, category=FastSARWarning):
    """warnings.warn at the caller's line: the first frame outside the package."""
    warnings.warn(message, category, stacklevel=_outside())


def deprecated(message):
    """A FastSARDeprecationWarning at the caller's line, with the release that removes what it names."""
    warnings.warn(f'{message} (deprecated in FastSAR 0.5.0; removed in {REMOVAL})', FastSARDeprecationWarning,
                  stacklevel=_outside())


# experimental features: the key each warns under, and what it is
EXPERIMENTAL = {
    'ers': 'reading ERS-1/2 raw data (io.read_ers) is experimental: its images have not been compared with an ESA '
           'or ASF processed product',
    'radarsat1': 'reading RADARSAT-1 raw data (io.read_radarsat1) is experimental: it has not been run on a real '
                 'file, only on look-alikes written from the format documents',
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


def positional_options(*names):
    """Decorator for a function whose options `names` (now keyword-only, in their former order) were positional
    before 0.5.0: positional values for them are taken with a FastSARDeprecationWarning until 1.0.0. The function's
    signature (inspect.signature follows __wrapped__) is the keyword-only one."""
    def deco(f):
        params = inspect.signature(f).parameters
        npos = sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params.values())
        bad = [n for n in names if n not in params or params[n].kind is not inspect.Parameter.KEYWORD_ONLY]
        if bad:
            raise TypeError(f'{f.__qualname__}: {bad} are not keyword-only parameters')
        where = f'{f.__module__}.{f.__qualname__}'.replace('fastsar.', '', 1)

        @functools.wraps(f)
        def wrapper(*args, **kw):
            if len(args) > npos:
                extra = args[npos:]
                if len(extra) > len(names):
                    raise TypeError(f'{f.__name__}() takes {npos + len(names)} positional arguments but {len(args)} '
                                    'were given')
                given = names[:len(extra)]
                for n in given:
                    if n in kw:
                        raise TypeError(f"{f.__name__}() got multiple values for argument '{n}'")
                deprecated(f'{where}: {", ".join(given)} given by position; pass '
                           + ('it' if len(given) == 1 else 'them') + ' by keyword (' + ', '.join(f'{n}=...' for n in given)
                           + ')')
                kw.update(zip(given, extra))
                args = args[:npos]
            return f(*args, **kw)
        wrapper._positional_options = names
        return wrapper
    return deco


def ignore_extra_keywords(f):
    """Decorator for a function that took and ignored any further keywords (**_) before 0.5.0: they are dropped with
    a FastSARDeprecationWarning until 1.0.0."""
    params = inspect.signature(f).parameters
    where = f'{f.__module__}.{f.__qualname__}'.replace('fastsar.', '', 1)

    @functools.wraps(f)
    def wrapper(*args, **kw):
        extra = sorted(k for k in kw if k not in params)
        if extra:
            deprecated(f'{where}: the keywords {", ".join(extra)} are not its parameters and were ignored; leave them '
                       'out')
            kw = {k: v for k, v in kw.items() if k in params}
        return f(*args, **kw)
    return wrapper


def _pathlike(v):
    return isinstance(v, (str, bytes)) or hasattr(v, '__fspath__')


def path_first(f):
    """Decorator for a writer that took (data, path) before 0.5.0 and takes (path, data) now: a call with the data
    first and a path second is swapped, with a FastSARDeprecationWarning, until 1.0.0."""
    where = f'{f.__module__}.{f.__qualname__}'.replace('fastsar.', '', 1)

    @functools.wraps(f)
    def wrapper(*args, **kw):
        if len(args) >= 2 and _pathlike(args[1]) and not _pathlike(args[0]):
            deprecated(f'{where}(data, path): the path now comes first, {f.__name__}(path, data)')
            args = (args[1], args[0]) + tuple(args[2:])
        return f(*args, **kw)
    return wrapper


class DeprecatedKeys(dict):
    """A result dict some of whose keys are kept only for earlier code: reading one ([], get) warns with the key that
    replaces it. Iteration, `in`, copies and pickling see an ordinary dict."""
    __slots__ = ('_old',)

    def __init__(self, data, old):
        super().__init__(data)
        self._old = dict(old)               # deprecated key -> what to read instead, as text

    def _check(self, key):
        if key in self._old:
            deprecated(f"the result's key {key!r}: use {self._old[key]}")

    def __getitem__(self, key):
        self._check(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._check(key)
        return super().get(key, default)

    def __reduce__(self):
        return dict, (dict(self),)


def troposphere(value, none_means, where, true_means=None):
    """A troposphere= argument with the deprecated values mapped: None, which meant `none_means` in `where`, and
    True where it meant `true_means` (read_cphd: 'file'). The other values pass unchanged, for the caller to check."""
    if value is None:
        deprecated(f'troposphere=None in {where}: pass troposphere={none_means!r}, which None meant there')
        return none_means
    if value is True and true_means is not None:
        deprecated(f'troposphere=True in {where}: pass troposphere={true_means!r}, which True meant there')
        return true_means
    return value


def env(name, old=None):
    """The environment variable `name`, or its deprecated former name `old` with a warning when only that is set;
    None when neither is."""
    v = os.environ.get(name)
    if v is None and old is not None and os.environ.get(old) is not None:
        deprecated(f'the environment variable {old}: set {name}')
        v = os.environ.get(old)
    return v
