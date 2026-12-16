"""Every script in examples/, run as a user runs it, in its --simulate mode: a small simulated input written first
(examples/_simulate.py, or the script's own), then the script's whole path to its files, in a subprocess on the
CPU. A deprecation warning raised in a script is an error, so the examples keep to the current API. A new script
without a --simulate mode fails here; the weekly real-data workflow (.github/workflows/real-data.yml) runs the
same scripts on real files."""
import glob
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, 'examples', '*.py'))
                  if not os.path.basename(p).startswith('_'))
# what each script writes from --simulate OUT, besides its simulated input
WRITES = {
    'chain.py': ['out.nitf', 'out_db.tif'],
    'form_capella_stripmap.py': ['out.npy'],
    'form_umbra.py': ['out.npy'],
    'nisar_l0b.py': ['out.nitf', 'out_db.tif'],
    'palsar_scansar.py': ['out.tif'],
    'quicklook.py': ['out.png'],
    'sentinel1_iw.py': ['out.nitf', 'out.tif', 'out.json'],
    'sicd_sidd.py': ['out_SICD.nitf', 'out_SIDD.nitf'],
    'stack_pair.py': ['out_coherence.tif', 'out_phase.tif', 'out_mean_SIDD.nitf'],
}
# the script as `python script.py ...` runs it (its directory first on sys.path, run as __main__), with FastSAR's
# deprecation warnings and any DeprecationWarning raised in the script itself turned into errors
RUN = '''import runpy, sys, warnings
import fastsar
dep = getattr(fastsar, 'FastSARDeprecationWarning', None)
warnings.filterwarnings('error', category=DeprecationWarning, module='__main__')
if dep is not None:
    warnings.simplefilter('error', dep)
sys.argv = sys.argv[1:]
sys.path.insert(0, __import__('os').path.dirname(sys.argv[0]))
runpy.run_path(sys.argv[0], run_name='__main__')
'''
NEEDS = {'nisar_l0b.py': ['h5py', 'rasterio'], 'chain.py': ['rasterio'], 'palsar_scansar.py': ['rasterio'],
         'sentinel1_iw.py': ['rasterio'], 'stack_pair.py': ['rasterio']}


def test_every_example_is_listed():
    assert set(EXAMPLES) == set(WRITES), f'examples without an entry in WRITES: {sorted(set(EXAMPLES) - set(WRITES))}'


@pytest.mark.parametrize('script', EXAMPLES)
def test_example(script, tmp_path, need):
    for module in NEEDS.get(script, []):
        need(module)
    env = dict(os.environ, JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='', MPLBACKEND='Agg')
    r = subprocess.run([sys.executable, '-c', RUN, os.path.join(ROOT, 'examples', script), '--simulate',
                        str(tmp_path / 'out')], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=540)
    print(f'\n$ python examples/{script} --simulate out\n' + r.stdout[-3000:])
    assert r.returncode == 0, f'examples/{script} --simulate failed:\n{r.stdout[-3000:]}\n{r.stderr[-5000:]}'
    missing = [f for f in WRITES.get(script, []) if not (tmp_path / f).is_file()]
    assert not missing, f'examples/{script} --simulate did not write {missing}'
