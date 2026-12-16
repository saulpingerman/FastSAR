"""Test sessions (https://nox.thea.codes), run with uv: `uv tool install nox`, then

    nox                     # tests on Python 3.10 to 3.14 and on the lowest versions pyproject.toml allows (CPU)
    nox -s tests-3.12       # one Python
    nox -s lowest           # numpy, scipy and jax at their lower bounds, on the oldest Python
    nox -s macos            # the CPU suite in groups of modules, one process each (the macOS CI job)
    nox -s cuda             # on a machine with an Nvidia GPU: the CUDA tests must run (--require cuda)
    nox -s tpu              # on a Cloud TPU VM: the TPU tests must run (--require tpu)

Arguments after `--` go to pytest, e.g. `nox -s tests-3.12 -- -k exact -s`. Every session installs the `test`
dependency group and passes `--require io`, so a missing test package fails instead of skipping; the 600 s limit per
test is pyproject.toml's.
"""
import glob
import os
import sys

import nox

nox.needs_version = '>=2025.2.9'
nox.options.default_venv_backend = 'uv'
nox.options.sessions = ['tests', 'lowest']

PYTHONS = ['3.10', '3.11', '3.12', '3.13', '3.14']
PYPROJECT = nox.project.load_toml('pyproject.toml')
TEST = nox.project.dependency_groups(PYPROJECT, 'test')
PYTEST = ['pytest']


def _pytest(session, require):
    session.run(*PYTEST, '--require', require, *session.posargs)


# The macOS CI job (GitHub's macos-15 runner: 3 cores of an M1, 7 GB): the modules in groups, one process each. In
# one process the memory each module leaves resident adds up over the suite (to 5.7 GB at test_sentinel1_tops.py on
# the 16 GB ARM runner, 8.7 GB on a 16-vCPU c4d), while no module alone needs more than 2.6 GB. MACOS_SKIP: modules
# that do not run in that job, and why (docs/platforms.md).
MACOS_GROUP = 6                 # in groups of 8 on 3 cores of this machine, a group's process peaked at 4.1 GB
MACOS_MAX_GB = '5'
MACOS_SKIP = {
    'test_metal.py': 'the experimental Metal backend: the runner has only a paravirtual GPU (an informational step '
                     'of the job runs it)',
}


def _darwin(session):
    if sys.platform == 'darwin':
        # two copies of LLVM's OpenMP runtime (Homebrew's libomp behind the kernels, the one in finufft's wheel) abort on
        # the second initialization; the test environment allows the duplicate, a plain install has one copy
        session.env['KMP_DUPLICATE_LIB_OK'] = 'TRUE'


@nox.session(python=PYTHONS)
def tests(session):
    """The CPU suite: hardware tests are skipped."""
    _darwin(session)
    session.install('-e', '.', *TEST)
    _pytest(session, 'io')


@nox.session(python='3.12')
def macos(session):
    """The CPU suite as the macOS CI job runs it: groups of MACOS_GROUP modules, each in its own process, at most
    MACOS_MAX_GB of memory per test, the modules of MACOS_SKIP left out. Every group runs; the session fails if
    any failed."""
    _darwin(session)
    session.install('-e', '.', *TEST)
    mods = [m for m in sorted(glob.glob('tests/test_*.py')) if os.path.basename(m) not in MACOS_SKIP]
    session.log('left out: ' + '; '.join(f'{k}: {v}' for k, v in MACOS_SKIP.items()))
    failed = []
    for k in range(0, len(mods), MACOS_GROUP):
        group = mods[k:k + MACOS_GROUP]
        try:          # exit code 5: posargs such as -k selected nothing in this group
            session.run(*PYTEST, '--require', 'io', '--max-rss-gb', MACOS_MAX_GB, *group, *session.posargs,
                        success_codes=[0, 5])
        except nox.command.CommandFailed:
            failed += group
    if failed:
        session.error('failures in the groups of ' + ', '.join(os.path.basename(m) for m in failed))


@nox.session(python=PYTHONS[0])
def lowest(session):
    """The library's dependencies at the lowest versions pyproject.toml allows (uv --resolution lowest-direct),
    then the test packages at versions compatible with them."""
    session.install('--resolution', 'lowest-direct', '-e', '.')
    pins = session.run('python', '-c', 'import importlib.metadata as m; '
                       'print("\\n".join(f"{p}=={m.version(p)}" for p in ("numpy", "scipy", "jax", "jaxlib")))',
                       silent=True)
    constraints = os.path.join(session.create_tmp(), 'lowest.txt')
    with open(constraints, 'w') as fh:
        fh.write(pins)
    session.log('lowest versions:\n' + pins.strip())
    session.install('-c', constraints, *TEST)
    _pytest(session, 'io')


@nox.session
def cuda(session):
    """On a machine with an Nvidia GPU and CUDA 12: CuPy installed and the CUDA tests required."""
    session.install('-e', '.[cuda]', *TEST)
    _pytest(session, 'cuda,io')


@nox.session
def tpu(session):
    """On a Cloud TPU VM: jax[tpu] installed and the TPU tests required."""
    session.install('-e', '.[tpu]', *TEST)
    _pytest(session, 'tpu,io')
