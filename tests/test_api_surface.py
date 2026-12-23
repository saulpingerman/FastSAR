"""The public API (docs/versioning.md).

Snapshot. tests/data/api_snapshot.json records every public name (fastsar.__all__ and the __all__ of each public
module), the signature of each function, class and public method, and the keys of the dicts the top-level functions
return on small simulated collections. Any difference fails the test, so that no change to the public API goes
unannounced: after an intended change, `python tests/test_api_surface.py --update` rewrites the snapshot, and the
change needs a line in CHANGELOG.md (a deprecation, with its shim, for anything that could break a caller).

Documentation. Every public name is named in docs/api.md, every public function and class has a docstring, and every
signature api.md writes, `name(arguments)`, matches the code: the parameters it shows in their order and kind (before
or after `*`), with their defaults, all of them where it shows no `...`.

Removals. The calls of 0.4 that 0.5.0 kept working with a FastSARDeprecationWarning (options given by position,
troposphere=None and True, the Sentinel-1 writers' former argument order, form_scansar's 'seconds', products.project's
ignored keywords, FFBP_CPU_FLAGS, FASTSAR_PFA_PROGRAM=jax and ImageFormer(padded=)) are gone in 1.0.0. Experimental
features warn once per process with an ExperimentalWarning; Sentinel-1 refuses the jax and tpu backends with a
ValueError that says why.
"""
import ast
import inspect
import json
import math
import os
import re
import sys
import types
import warnings

import numpy as np
import pytest

if __name__ == '__main__':                  # --update from a checkout: this tree's package, not an installed one
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import fastsar  # noqa: E402
from fastsar import _warnings, io, sim  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SNAPSHOT = os.path.join(HERE, 'data', 'api_snapshot.json')
API_MD = os.path.join(HERE, '..', 'docs', 'api.md')
LAT, LON, H0, HEADING = 40.79, -77.86, 351.0, 30.0
# public modules: those of fastsar.__all__, and the doctor (python -m fastsar.doctor)
MODULES = [m for m in fastsar.__all__ if isinstance(getattr(fastsar, m), types.ModuleType)] + ['doctor']
# classes whose fields stay positional: records built by their make_ functions
POSITIONAL_RECORDS = {'burst.BurstParams'}


def _module(name):
    import importlib
    return importlib.import_module(f'fastsar.{name}')


# ------------------------------------------------------------------------------------------------ the surface

def _sig(obj):
    s = str(inspect.signature(obj))
    assert ' at 0x' not in s, f'a default without a stable repr in {obj}: {s}'
    return s


def describe(obj):
    """A JSON-able description of a public object: its kind and signature, a class's public members."""
    if isinstance(obj, types.ModuleType):
        return 'module'
    if inspect.isclass(obj):
        if issubclass(obj, BaseException):
            return 'class(' + ', '.join(b.__name__ for b in obj.__bases__) + ')'
        out = {'': 'class' + _sig(obj)}
        for k in sorted(dir(obj)):
            if k.startswith('_') and k != '__call__':
                continue
            raw = inspect.getattr_static(obj, k)
            if k == '__call__' and '__call__' not in vars(obj):
                continue
            if isinstance(raw, property):
                out[k] = 'property'
            elif isinstance(raw, (classmethod, staticmethod)):
                out[k] = type(raw).__name__ + _sig(getattr(obj, k))
            elif inspect.isfunction(raw):
                out[k] = 'method' + _sig(raw)
            elif not k.startswith('_'):
                out[k] = 'attribute ' + type(raw).__name__
        return out
    if callable(obj):
        return ('function' if inspect.isfunction(inspect.unwrap(obj)) else type(obj).__name__) + _sig(obj)
    return 'constant ' + type(obj).__name__


def public():
    """{qualified name: object} of every public name."""
    out = {f'fastsar.{n}': getattr(fastsar, n) for n in fastsar.__all__}
    for m in MODULES:
        mod = _module(m)
        for n in mod.__all__:
            out[f'fastsar.{m}.{n}'] = getattr(mod, n)
    return out


def surface():
    return {k: describe(v) for k, v in sorted(public().items())}


# --------------------------------------------------------------------------------- the results' keys

def _collections(d):
    """Small simulated inputs for the top-level functions, written into directory d."""
    paths = {}
    rng = np.random.default_rng(7)
    col = sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    pos = np.stack([rng.uniform(-20, 20, 12), rng.uniform(-20, 20, 12), np.zeros(12)], 1)
    S = sim.simulate_brute(col, pos, np.ones(12)).astype(np.complex64)
    for k in (1, 2):
        paths[f'spot{k}'] = os.path.join(d, f'spot{k}.cphd')
        sim.write_cphd(paths[f'spot{k}'], col, S, LAT, LON, H0, heading=HEADING, scene=50.0,
                       start=f'2026-01-0{k}T00:00:00.000000Z')
    paths['scansar'] = os.path.join(d, 'scansar')
    os.makedirs(paths['scansar'])
    tg = np.array([[0.0, 0.0, 0.0], [-4000.0, -900.0, 0.0], [4500.0, -500.0, 0.0]])
    sim.write_palsar_scansar(paths['scansar'], tg, np.ones(len(tg)), LAT, LON, H0, heading=HEADING, cycles=3)
    paths['s1'] = os.path.join(d, 's1z-iw-raw-s-vv-api.dat')
    sim.write_sentinel1_tops(paths['s1'], np.zeros((1, 3)), np.ones(1, complex), 34.8, -118.07, 660.0, 193.0,
                             bursts=((11, 400),), range_decimation=0)
    return paths


def results(d):
    """{call: sorted keys of its result} on _collections(d), and the results themselves."""
    p = _collections(d)
    got = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', fastsar.FastSARWarning)
        col, meta = io.read_cphd(p['spot1'], meta=True)
        got['io.read_cphd'] = col
        got['io.read_cphd meta'] = meta
        got['form_cphd'] = fastsar.form_cphd(p['spot1'], backend='cpu')
        got['process_cphd sicd'] = fastsar.process_cphd(p['spot1'], os.path.join(d, 'p.nitf'), backend='cpu')
        got['process_cphd sidd'] = fastsar.process_cphd(p['spot1'], os.path.join(d, 'p_sidd.nitf'), product='sidd',
                                                        backend='cpu')
        got['quicklook'] = fastsar.quicklook(p['spot1'], backend='cpu', size=256)
        got['process_stack mean'] = fastsar.process_stack([p['spot1'], p['spot2']], backend='cpu')
        got['form_scansar'] = fastsar.form_scansar(p['scansar'], spacing=200.0, backend='cpu')
        got['form_sentinel1 ground'] = fastsar.form_sentinel1(p['s1'], spacing=(30.0, 8.0), height=660.0, backend='cpu')
        got['form_sentinel1 slc'] = fastsar.form_sentinel1(p['s1'], grid='slc', backend='cpu')[0]
    return {k: sorted(v) for k, v in got.items()}, got, p


def load():
    with open(SNAPSHOT) as fh:
        return json.load(fh)


def _diff(old, new, path=''):
    """Lines that say what differs between two snapshots."""
    out = []
    for k in sorted(set(old) | set(new)):
        name = f'{path}{k}' if not path else f'{path} {k}' if k else path
        if k not in new:
            out.append(f'removed: {name}: {old[k]}')
        elif k not in old:
            out.append(f'added: {name}: {new[k]}')
        elif isinstance(old[k], dict) and isinstance(new[k], dict):
            out += _diff(old[k], new[k], name)
        elif old[k] != new[k]:
            out.append(f'changed: {name}:\n    was {old[k]}\n    now {new[k]}')
    return out


HOW = ('the public API differs from tests/data/api_snapshot.json. If the change is intended, run '
       '`python tests/test_api_surface.py --update` and say what changed in CHANGELOG.md (docs/versioning.md: '
       'anything that could break a caller is deprecated first, with a shim):\n')


def test_snapshot_names_and_signatures():
    d = _diff(load()['surface'], surface())
    assert not d, HOW + '\n'.join(d)


@pytest.fixture(scope='module')
def ran(tmp_path_factory):
    return results(str(tmp_path_factory.mktemp('api')))


def test_snapshot_result_keys(ran):
    d = _diff(load()['results'], ran[0])
    assert not d, HOW + '\n'.join(d)


# ------------------------------------------------------------------------------------------------ the rules

def test_every_public_name_resolves():
    for m in MODULES:
        mod = _module(m)
        assert len(set(mod.__all__)) == len(mod.__all__), f'fastsar.{m}.__all__ repeats a name'
        for n in mod.__all__:
            assert hasattr(mod, n), f'fastsar.{m}.__all__ names {n}, which the module lacks'
    for n in fastsar.__all__:
        assert hasattr(fastsar, n)


def _callables():
    for name, obj in public().items():
        if isinstance(obj, types.ModuleType) or not callable(obj):
            continue
        if inspect.isclass(obj) and issubclass(obj, BaseException):
            continue
        yield name, obj


def test_no_private_parameters():
    """Parameters that start with an underscore, or **_, are internal: they belong to the private helpers."""
    bad = []
    for name, obj in _callables():
        for p in inspect.signature(obj).parameters.values():
            if p.name.startswith('_'):
                bad.append(f'{name}: {p.name}')
    assert not bad, bad


def test_options_are_keyword_only():
    """No public function takes four or more options (parameters with defaults) by position."""
    bad = []
    for name, obj in _callables():
        if name.replace('fastsar.', '') in POSITIONAL_RECORDS:
            continue
        ps = inspect.signature(obj).parameters.values()
        n = sum(p.kind is p.POSITIONAL_OR_KEYWORD and p.default is not p.empty for p in ps)
        if n >= 4:
            bad.append(f'{name}: {n}')
    assert not bad, bad


def test_docstrings():
    bad = [name for name, obj in _callables() if not (inspect.getdoc(obj) or '').strip()]
    assert not bad, f'public names without a docstring: {bad}'


# ------------------------------------------------------------------------------------------ docs/api.md

def _spans(text):
    """The code spans of a markdown text, whitespace collapsed (a span may run over lines)."""
    for s in re.findall(r'`([^`]+)`', text):
        s = re.sub(r'\s+', ' ', s).strip()
        yield re.sub(r'\(\s+', '(', re.sub(r'\s+\)', ')', s))


def _sections():
    """[(module names of the heading, '' for fastsar itself; body)] of api.md."""
    with open(API_MD) as fh:
        text = fh.read()
    out = []
    for sec in re.split(r'^## ', text, flags=re.M)[1:]:
        head, _, body = sec.partition('\n')
        mods = [m or '' for m in re.findall(r'`fastsar(?:\.(\w+))?`', head)]
        out.append((mods, body))
    return out


def _owner(mod):
    return fastsar if mod == '' else _module(mod)


def _is_public(mod, name):
    try:
        return name in (fastsar.__all__ if mod == '' else _owner(mod).__all__)
    except ImportError:
        return False


def test_every_public_name_in_api_md():
    named = set()
    for mods, body in _sections():
        for s in _spans(body):
            head = re.match(r'[\w.]+', s)
            if not head:
                continue
            parts = head.group(0).split('.')
            if parts[0] == 'fastsar':
                parts = parts[1:]
            if len(parts) >= 2 and parts[0] in MODULES:
                named.add((parts[0], parts[1]))
            if parts:
                for m in mods:
                    named.add((m, parts[0]))
            # lists such as `density`, `brighter`: each span on its own; and words inside a span
            for w in re.findall(r'\b(\w+)\.(\w+)\b', s):
                if w[0] in MODULES:
                    named.add(w)
    missing = [n for n in fastsar.__all__ if not isinstance(getattr(fastsar, n), types.ModuleType)
               and ('', n) not in named]
    for m in MODULES:
        missing += [f'{m}.{n}' for n in _module(m).__all__ if (m, n) not in named]
    headed = {m for mods, _ in _sections() for m in mods}
    missing += [f'section fastsar.{m}' for m in MODULES if m not in headed]
    assert not missing, f'public names docs/api.md does not name: {missing}'


def _split(params):
    """Top-level comma-separated items of a parameter list."""
    out, depth, cur, quote = [], 0, '', None
    for ch in params:
        if quote:
            cur += ch
            if ch == quote:
                quote = None
            continue
        if ch in '\'"':
            quote = ch
        elif ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
        elif ch == ',' and depth == 0:
            out.append(cur.strip())
            cur = ''
            continue
        cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


_NAMES = {'nan': math.nan, 'inf': math.inf, 'None': None, 'True': True, 'False': False}


def _value(text):
    """A documented default as a value (literals, nan and inf, arithmetic), or the text itself."""
    try:
        node = ast.parse(text, mode='eval').body
    except SyntaxError:
        return text

    def ev(n):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name) and n.id in _NAMES:
            return _NAMES[n.id]
        if isinstance(n, ast.Tuple):
            return tuple(ev(e) for e in n.elts)
        if isinstance(n, ast.List):
            return [ev(e) for e in n.elts]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            ops = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.Div: lambda: a / b,
                   ast.LShift: lambda: a << b, ast.Pow: lambda: a ** b}
            return ops[type(n.op)]()
        raise ValueError
    try:
        return ev(node)
    except (ValueError, KeyError, TypeError):
        return text


def _same(doc, real):
    v = _value(doc)
    if isinstance(v, float) and isinstance(real, float) and math.isnan(v) and math.isnan(real):
        return True
    try:
        return bool(v == real) or doc == repr(real)
    except Exception:
        return doc == repr(real)


def check_signature(doc, sig):
    """Problems of a documented parameter list against a signature (empty if it agrees)."""
    P = inspect.Parameter
    items = _split(doc)
    real = list(sig.parameters.values())
    index = {p.name: i for i, p in enumerate(real)}
    # `form_cphd(axes='los')`, `read_nisar(orbit=, range_delay=)`: a call with these options, not the signature
    given = [re.fullmatch(r'(\w+)=(.*)', it) for it in items if it not in ('...', '*')]
    first = next((p.name for p in real if p.default is P.empty and p.kind in (P.POSITIONAL_ONLY,
                                                                              P.POSITIONAL_OR_KEYWORD)), None)
    if given and all(given) and first is not None and first not in [g.group(1) for g in given]:
        return [f'{g.group(1)} is not a parameter' for g in given if g.group(1) not in index]
    errs, last, star, elided, shown = [], -1, False, False, []
    for it in items:
        if it == '...':
            elided = True
            continue
        if it == '*':
            star = True
            continue
        m = re.fullmatch(r'(\*{0,2})(\w+)(?:=(.+))?', it)
        if not m:
            errs.append(f'cannot read {it!r}')
            continue
        stars, name, default = m.groups()
        if name not in index:
            errs.append(f'{name} is not a parameter')
            continue
        p = real[index[name]]
        shown.append(name)
        if index[name] < last:
            errs.append(f'{name} out of order')
        last = index[name]
        want = {'*': P.VAR_POSITIONAL, '**': P.VAR_KEYWORD}.get(stars)
        if want is not None or p.kind in (P.VAR_POSITIONAL, P.VAR_KEYWORD):
            if p.kind is not want:
                errs.append(f'{it}: the parameter is {p.kind.description}')
            continue
        if p.kind is P.KEYWORD_ONLY and not star and not elided:
            errs.append(f'{name} is keyword-only: a * goes before it')
        if p.kind is not P.KEYWORD_ONLY and star:
            errs.append(f'{name} is not keyword-only (after the *)')
        if default is None and p.default is not P.empty:
            errs.append(f'{name}: the default {p.default!r} is not shown')
        elif default is not None and p.default is P.empty:
            errs.append(f'{name} has no default')
        elif default is not None and not _same(default, p.default):
            errs.append(f'{name}={default}: the default is {p.default!r}')
    if not elided:
        miss = [p.name for p in real if p.name not in shown]
        if miss:
            errs.append(f'not shown (and no ...): {miss}')
        if star != any(p.kind is P.KEYWORD_ONLY for p in real) and not any(p.kind is P.VAR_POSITIONAL for p in real):
            errs.append('the * is missing' if not star else 'there is no keyword-only parameter after the *')
    return errs


def documented_signatures():
    """[(where, object, the documented parameter list)] for every `name(...)` span of api.md that names a public
    function or class (spans that name other things, such as `former(S)` or `dem(lat, lon)`, are left alone); and
    [spans `module.name(...)` of a public module whose name is not public]."""
    found, private = [], []
    for mods, body in _sections():
        for s in _spans(body):
            m = re.fullmatch(r'((?:\w+\.)*)(\w+)\((.*)\)', s)
            if not m:
                continue
            prefix, name, params = m.groups()
            parts = [x for x in prefix.split('.') if x]
            if parts[:1] == ['fastsar']:
                parts = parts[1:]
                cands = ['.'.join(parts)] if parts else ['']
            elif parts:
                if parts[0] not in MODULES:
                    continue
                cands = ['.'.join(parts)]
            else:
                cands = mods
            hit = [c for c in cands if _is_public(c, name)]
            if not hit:
                if parts and parts[0] in MODULES and hasattr(_owner(parts[0]), name):
                    private.append(s)
                continue
            found.append((f"{hit[0] + '.' if hit[0] else ''}{name}", getattr(_owner(hit[0]), name), params))
    return found, private


def test_api_md_signatures():
    found, private = documented_signatures()
    assert len(found) > 100, len(found)
    bad = []
    for where, obj, params in found:
        errs = check_signature(params, inspect.signature(obj))
        if errs:
            bad.append(f'{where}({params}): ' + '; '.join(errs))
    assert not bad, 'docs/api.md signatures that differ from the code:\n' + '\n'.join(bad)
    assert not private, f'docs/api.md names functions outside the public API: {private}'


def test_check_signature_itself():
    def f(a, b=1, *, c=(1.0, 0.0), d=float('nan'), e=64 << 20, **kw):
        pass
    sig = inspect.signature(f)
    assert check_signature('a, b=1, *, c=(1.0, 0.0), d=nan, e=64 << 20, **kw', sig) == []
    assert check_signature('a, ..., e=67108864', sig) == []
    assert check_signature('a, b, *, c=(1.0, 0.0), d=nan, e=1, **kw', sig)            # b's default, e's value
    assert check_signature('a, b=1, c=(1.0, 0.0), d=nan, e=64 << 20, **kw', sig)      # the * is missing
    assert check_signature('a, b=1, *, c=(1.0, 0.0)', sig)                            # not all, no ...
    assert check_signature('a, ..., x=1', sig)                                       # not a parameter
    assert check_signature("b=2, e=", sig) == []                                     # a call with options
    assert check_signature("x=2", sig)


def test_environment_variables_documented():
    """Every FASTSAR_ (and FFBP_) variable the package reads is in performance.md's Environment variables
    section: the stable table (the user-facing ones), or the internal tuning table and list; the stable table names
    no variable the code does not read, and no tuning switch."""
    import glob
    root = os.path.join(HERE, '..')
    code = ''
    for f in glob.glob(os.path.join(root, 'fastsar', '*.py')) + glob.glob(os.path.join(root, 'fastsar', '*.cpp')) + \
            [os.path.join(root, 'setup.py')]:
        with open(f) as fh:
            code += fh.read()
    read = set(re.findall(r'\b((?:FASTSAR|FFBP)_[A-Z0-9_]+)', code))
    with open(os.path.join(root, 'docs', 'performance.md')) as fh:
        perf = fh.read()
    sec = perf[perf.index('## Environment variables'):]
    sec = sec[:sec.index('\n## ', 5)]
    named = set(re.findall(r'`((?:FASTSAR|FFBP)_[A-Z0-9_]+)', sec))
    stable = sec[:sec.index('The tuning switches')]                  # the first table: the stable variables
    table = set(re.findall(r'^\| `((?:FASTSAR|FFBP)_[A-Z0-9_]+)`', stable, flags=re.M))
    assert not read - named, f'read by the package, not in performance.md: {sorted(read - named)}'
    assert not table - read, f'in the stable table, not read by the package: {sorted(table - read)}'
    assert 'FFBP_CPU_FLAGS' not in table and 'FASTSAR_CPU_FLAGS' in table
    tuning = {'FASTSAR_FINAL', 'FASTSAR_WEIGHT_TERMS', 'FASTSAR_WEIGHT_GRAD', 'FASTSAR_RESAMPLE_JAX', 'FASTSAR_REMAP_JAX',
              'FASTSAR_SHARED_PROFILES', 'FASTSAR_COMPILE_PATCHES', 'FASTSAR_PULSE_SLACK', 'FASTSAR_PINNED'}
    assert not table & tuning, f'tuning switches in the stable table: {sorted(table & tuning)}'


# ------------------------------------------------------------------------------------------------ shims

Dep = fastsar.FastSARDeprecationWarning


def _one(record, category=Dep):
    got = [w for w in record if issubclass(w.category, category)]
    assert len(got) == 1, [str(w.message) for w in record]
    assert got[0].filename == __file__, (got[0].filename, 'the warning should point at the caller')
    return str(got[0].message)


def test_warning_classes():
    for c in (fastsar.MemoryWarning, fastsar.TerrainWarning, fastsar.DataWarning, fastsar.ExperimentalWarning):
        assert issubclass(c, fastsar.FastSARWarning) and issubclass(c, UserWarning)
    assert issubclass(Dep, DeprecationWarning) and not issubclass(Dep, fastsar.FastSARWarning)
    assert fastsar.terrain.TerrainWarning is fastsar.TerrainWarning


def test_options_by_position_are_gone():
    """0.5.0's shim that took keyword-only options by position, with a warning, is gone in 1.0.0: such a call raises
    TypeError."""
    assert not [n for n, o in _callables() if hasattr(o, '_positional_options')]
    x = np.abs(np.random.default_rng(1).standard_normal((64, 64))).astype(np.float32)
    from fastsar import remap
    with pytest.raises(TypeError):
        remap.amplitude_to_density(x, 25.0, 30.0)
    with warnings.catch_warnings():
        warnings.simplefilter('error', Dep)
        remap.amplitude_to_density(x, dmin=25.0, mmult=30.0)
    with pytest.raises(TypeError):
        sim.make_collect(0.5, 60.0, 5e3)


def test_project_takes_only_its_parameters():
    from fastsar import products
    col = sim.make_collect(res=0.5, scene=60.0, r0=5e3)
    grid = dict(nx=64, ny=64, spx=0.5, spy=0.5, e1=(0.0, 1.0, 0.0), e2=(1.0, 0.0, 0.0))
    pt = np.array([[3.0, -4.0, 0.0]])
    with pytest.raises(TypeError, match='height'):
        products.project(pt, col.ant, height=0.0, **grid)
    img = np.ones((64, 64))
    products.geocode(img, dict(grid, height=0.0), col.ant, pt)          # geocode passes only the grid's keys


def test_troposphere_values(ran):
    """troposphere=None and read_cphd's troposphere=True, which 0.5.0 mapped with a warning, raise ValueError."""
    _, got, p = ran
    for bad in (None, True, 'yes'):
        with pytest.raises(ValueError, match="'auto', 'file', 'model' or False"):
            io.read_cphd(p['spot1'], troposphere=bad)
    _, m2 = io.read_cphd(p['spot1'], troposphere='file', meta=True)
    with pytest.raises(ValueError, match='states no delay'):
        io.read_palsar(p['scansar'], burst=0, meta=True, troposphere=None)
    _, m = io.read_palsar(p['scansar'], burst=0, meta=True, troposphere='auto')
    assert any('modeled troposphere' in n for n in m['notes'])
    with pytest.raises(ValueError, match='states no delay'):
        io.read_palsar(p['scansar'], burst=0, troposphere='file')
    for f in (lambda: fastsar.form_cphd(p['spot1'], backend='cpu', troposphere=None),
              lambda: fastsar.process_cphd(p['spot1'], 'unused.nitf', backend='cpu', troposphere=None),
              lambda: fastsar.form_sentinel1(p['s1'], grid='slc', backend='cpu', troposphere=None),
              lambda: fastsar.form_sentinel1(p['s1'], troposphere='file')):
        with pytest.raises(ValueError, match='troposphere'):
            f()


def test_sentinel1_writers_path_first(ran, tmp_path):
    """The writers take the path first; 0.5.0's swap of a call with the data first is gone."""
    from fastsar import tops
    ground = ran[1]['form_sentinel1 ground']
    a = tops.write_ground(str(tmp_path / 'g1'), ground)
    assert a and os.path.getsize(a[0]) > 0
    with pytest.raises((TypeError, AttributeError)):
        tops.write_ground(ground, tmp_path / 'g2')
    with pytest.raises(KeyError, match='image'):
        tops.write_slc(str(tmp_path / 's'), {})


def test_scansar_result_keys(ran):
    out = ran[1]['form_scansar']
    assert 'seconds' not in out and out['timing']['total'] > 0 and type(out) is dict


def test_cpu_flags_variable(monkeypatch):
    """FASTSAR_CPU_FLAGS sets the kernels' flags; its former name FFBP_CPU_FLAGS is no longer read."""
    from fastsar import _build
    monkeypatch.delenv('FASTSAR_CPU_FLAGS', raising=False)
    monkeypatch.setenv('FFBP_CPU_FLAGS', '-O2 -march=native')
    assert _build.cpu_flags_env() is None
    monkeypatch.setenv('FASTSAR_CPU_FLAGS', '-O2 -march=native')
    assert _build.cpu_flags_env() == '-O2 -march=native' and _build.default_flags() == ['-O2', '-march=native']


def test_pfa_program_variable(monkeypatch):
    """FASTSAR_PFA_PROGRAM, whose 'jax' chose 0.3.0's polar-format program, is no longer read: the stages form."""
    from fastsar import api
    monkeypatch.setenv('FASTSAR_PFA_PROGRAM', 'jax')
    with warnings.catch_warnings():
        warnings.simplefilter('error', Dep)
        assert api._pfa_stages('cpu', 'union') == 'cpu'
    assert not hasattr(api, '_pfa') and not hasattr(fastsar.pfa2, 'make_pfa')


def test_image_former_padded():
    """padded= is the mosaic former's own keyword; ImageFormer no longer takes it."""
    col = sim.make_collect(res=1.0, scene=40.0, r0=5e3)
    args = (col.ant, col.fmin, col.df, col.K, 32, 32, 1.0, 1.0)
    with pytest.raises(TypeError, match='padded'):
        fastsar.ImageFormer(*args, backend='cpu', padded=(0, 10, (2, 2)))
    with pytest.raises(ValueError, match='padded'):
        fastsar.api._MosaicFormer(*args, backend='cpu', padded=(0, 10, (2, 2)))


# ------------------------------------------------------------------------- experimental, Sentinel-1 backends

@pytest.fixture
def fresh(monkeypatch):
    """The experimental features not yet warned about in this process."""
    monkeypatch.setattr(_warnings, '_SEEN', set())


def _experimental(fn, feature):
    with pytest.warns(fastsar.ExperimentalWarning) as rec:
        fn()
    msg = _one(rec, fastsar.ExperimentalWarning)
    assert msg.startswith(_warnings.EXPERIMENTAL[feature]) and 'minor release' in msg
    with warnings.catch_warnings():
        warnings.simplefilter('error', fastsar.ExperimentalWarning)
        fn()                                                             # once per process


def test_experimental_raw(fresh, tmp_path):
    pos = np.array([[-100.0, 50.0, 0.0], [300.0, -200.0, 0.0]])
    for name, graze, write, read in (('ers', 67.0, sim.write_ers, io.read_ers),
                                     ('radarsat1', 49.5, sim._write_radarsat1, io._read_radarsat1)):
        col = sim.make_collect(res=10.0, scene=2400.0, r0=850e3, graze_deg=graze, fc=5.3e9)
        d = str(tmp_path / name)
        os.makedirs(d)
        write(d, col, pos, np.ones(2), LAT, LON, H0, HEADING)
        _experimental(lambda: read(d, pulses=(0, 64)), name)


def test_experimental_toa(fresh, tmp_path):
    col = sim.make_collect(res=1.0, scene=40.0, r0=5e3)
    S = sim.simulate_brute(col, np.zeros((1, 3)), np.ones(1)).astype(np.complex64)
    sim.write_cphd(str(tmp_path / 'toa.cphd'), col, S, LAT, LON, H0, HEADING, scene=30.0, domain='TOA')
    sim.write_cphd(str(tmp_path / 'fx.cphd'), col, S, LAT, LON, H0, HEADING, scene=30.0)
    with warnings.catch_warnings():
        warnings.simplefilter('error', fastsar.ExperimentalWarning)
        io.read_cphd(str(tmp_path / 'fx.cphd'))                          # a frequency-domain file: none
    _experimental(lambda: io.read_cphd(str(tmp_path / 'toa.cphd')), 'toa')


def test_sentinel1_ew_supported(fresh, tmp_path):
    """Sentinel-1 EW left "experimental" at 1.0: an EW burst reads without an ExperimentalWarning, in a process that
    has warned about nothing yet (wave mode stays experimental: test_raw.py)."""
    p = str(tmp_path / 's1z-ew-raw-s-hh-api.dat')
    sim.write_sentinel1_tops(p, np.zeros((1, 3)), np.ones(1, complex), 34.8, -118.07, 660.0, 193.0,
                             bursts=((20, 300),), range_decimation=0)
    with warnings.catch_warnings():
        warnings.simplefilter('error', fastsar.ExperimentalWarning)
        col = io.read_sentinel1(p, swath='EW1', burst=0)
    assert col['S'].shape[0] > 0
    assert 'sentinel1_ew' not in _warnings.EXPERIMENTAL and not _warnings._SEEN


def test_metal_experimental_and_not_auto(fresh, monkeypatch):
    from fastsar import metal
    monkeypatch.setattr(metal, 'available', lambda: True)
    col = sim.make_collect(res=1.0, scene=60.0, r0=20e3)
    args = (np.asarray(col.ant), float(col.fmin), float(col.df), int(col.K), 64, 64, 0.8, 0.8)
    with warnings.catch_warnings():
        warnings.simplefilter('error', fastsar.ExperimentalWarning)
        assert fastsar.ExactFormer(*args).backend != 'metal'             # 'auto' never takes it
    _experimental(lambda: fastsar.ExactFormer(*args, backend='metal'), 'metal')


def test_sentinel1_refuses_jax_and_tpu(monkeypatch):
    from fastsar import api, tops
    for b in ('jax', 'tpu'):
        with pytest.raises(ValueError, match=f"the {b} backend has no burst former"):
            fastsar.form_sentinel1('no-such-product.SAFE', backend=b)
        with pytest.raises(ValueError, match='no burst former'):
            tops.BurstFormer({}, {}, backend=b)
        with pytest.raises(ValueError, match='no burst former'):
            tops.slc_burst({}, {}, np.zeros((1, 3)), backend=b)
    with pytest.raises(ValueError, match='backend must be one of'):
        fastsar.form_sentinel1('no-such-product.SAFE', backend='gpu')
    monkeypatch.setattr(api, 'available_backends', lambda: ['tpu', 'cpu'])
    assert tops._burst_backend('auto', 'x') == 'cpu'                       # a TPU host forms on its CPU


def test_scansar_refuses_tpu(monkeypatch):
    """form_scansar refuses the tpu backend, and jax on a TPU, before reading anything (no ScanSAR kernel for the TPU
    in 1.0); 'auto' on a TPU host forms on its CPU; jax on a GPU or the CPU stays."""
    from fastsar import api, scansar
    with pytest.raises(ValueError, match='tpu backend on a TPU has no ScanSAR kernel'):
        fastsar.form_scansar('no-such-product', backend='tpu')
    with pytest.raises(ValueError, match='backend must be one of'):
        fastsar.form_scansar('no-such-product', backend='metal')
    monkeypatch.setattr(api, 'available_backends', lambda: ['tpu', 'cpu'])
    assert scansar._scansar_backend('auto') == 'cpu'
    monkeypatch.setattr(api, 'available_backends', lambda: ['tpu', 'cuda', 'cpu'])
    assert scansar._scansar_backend('auto') == 'cpu'
    monkeypatch.setattr(scansar, '_jax_on_tpu', lambda: True)
    with pytest.raises(ValueError, match='jax backend on a TPU has no ScanSAR kernel'):
        fastsar.form_scansar('no-such-product', backend='jax')
    monkeypatch.setattr(scansar, '_jax_on_tpu', lambda: False)
    assert scansar._scansar_backend('jax') == 'jax'


# ------------------------------------------------------------------------------------------------ update

def main(argv):
    if argv != ['--update']:
        print(__doc__)
        return 2
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        keys = results(d)[0]
    os.makedirs(os.path.dirname(SNAPSHOT), exist_ok=True)
    with open(SNAPSHOT, 'w') as fh:
        json.dump(dict(surface=surface(), results=keys), fh, indent=1, sort_keys=True)
        fh.write('\n')
    print(f'wrote {SNAPSHOT}: {len(surface())} public names, {len(keys)} results')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))


# entries that carry no unit: names, switches, texts, and dicts whose own entries are listed
NO_UNIT = set("""S algorithm area autofocus axes backend baseband bursts channel collector core_name correct cphd_version crs
    domain display equalize fixed_ref form_options mode meta metadata notes overlap path plane polarization product radiometry
    remap remap_args shadows_down sicd_transpose source weighting window""".split())


def _units_section():
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs', 'api.md')) as f:
        text = f.read()
    return text.split('\n## Units and frames of the results\n', 1)[1].split('\n## ', 1)[0]


def test_the_docs_name_what_is_deprecated():
    """api.md names the call that warns as deprecated, and no page says that there is none."""
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs', 'api.md')) as f:
        text = f.read()
    assert '1.0 deprecates none' not in text and "in 1.0: `form_image`'s `pfa_guard`" in text


def test_every_numeric_entry_has_its_unit():
    """api.md states the unit and the frame of every entry of the results and of read_cphd's meta."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'api_snapshot.json')) as f:
        results = json.load(f)['results']
    section = _units_section()
    missing = {name: sorted(k for k in keys if k not in NO_UNIT and f'`{k}`' not in section) for name, keys in results.items()}
    assert not any(missing.values()), missing


def test_graze_and_height_are_what_the_docs_say(tmp_path):
    """The two entries that api.md warns of: graze is in radians in a result and in degrees in a stack's inputs and
    baseline; height= is above the ellipsoid and out['height'] the plane's local z."""
    paths = []
    for k in range(2):
        col = sim.make_collect(res=1.0, scene=60.0, r0=10e3, graze_deg=35.0)
        S = sim.simulate(col, np.zeros((1, 3)), np.ones(1))
        paths.append(str(tmp_path / f'{k}.cphd'))
        sim.write_cphd(paths[-1], col, S, 40.0, -77.0, 100.0, 0.0)
    out = fastsar.form_cphd(paths[0], height=130.0, backend='cpu')
    assert np.degrees(out['graze']) == pytest.approx(35.0, abs=0.3) and out['height'] == pytest.approx(30.0, abs=0.01)
    assert float(np.ravel(fastsar.products.geolocate(out, *(n // 2 for n in out['image'].shape))[2])[0]) == pytest.approx(130.0, abs=0.01)
    pair = fastsar.process_stack(paths, product='coherence', backend='cpu')
    assert np.degrees(pair['graze']) == pytest.approx(35.0, abs=0.1) and pair['grid']['height'] == pytest.approx(100.0, abs=0.01)
    assert pair['inputs'][0]['graze'] == pytest.approx(35.0, abs=0.1) and pair['baseline']['graze'][0] == pytest.approx(35.0, abs=0.1)
