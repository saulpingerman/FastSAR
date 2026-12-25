"""From a CPHD file to finished products in one call each: a complex SICD and a detected SIDD, with the options of
docs/product-options.md.

    python examples/sicd_sidd.py scene_CPHD.cphd out [--plane ground|slant]
                                 [--area tasked|tasked_quality|black|<RNIIRS>] [--weighting uniform|taylor|sva]
                                 [--remap nrl|density|...] [--no-autofocus]
                                 [--dem dem.tif --geoid 22.4] [--fill] [--backend auto|cpu|cuda|jax|tpu]
    python examples/sicd_sidd.py --simulate out      # a small simulated collection (examples/_simulate.py)

Writes out_SICD.nitf and out_SIDD.nitf and prints, for each, the grid, the stages' times and the notes, which say
what was chosen from the file and why. --area black needs a file that states its antenna pattern; --fill a
slant-plane product of a spotlight.
"""
import argparse
import time

import fastsar


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cphd', nargs='?'); ap.add_argument('out')
    ap.add_argument('--simulate', action='store_true')
    ap.add_argument('--plane', choices=['ground', 'slant']); ap.add_argument('--area', default='tasked')
    ap.add_argument('--weighting'); ap.add_argument('--remap', default='nrl')
    ap.add_argument('--no-autofocus', action='store_true'); ap.add_argument('--fill', action='store_true')
    ap.add_argument('--dem'); ap.add_argument('--geoid', type=float)
    ap.add_argument('--backend', default='auto')
    a = ap.parse_args()
    if a.simulate:
        import _simulate
        a.cphd = _simulate.spotlight(a.out + '_sim_CPHD.cphd', noise=0.05, beam=(3.0e4, 0.0, 0.0))
    elif not a.cphd:
        ap.error('give a CPHD file, or --simulate')
    area = a.area if a.area in ('tasked', 'tasked_quality', 'black') else float(a.area)
    common = dict(plane=a.plane, area=area, weighting=a.weighting, autofocus=False if a.no_autofocus else 'auto',
                  dem=a.dem, geoid=a.geoid, backend=a.backend)
    for product in ('sicd', 'sidd'):
        path = f'{a.out}_{product.upper()}.nitf'
        extra = dict(remap=a.remap) if product == 'sidd' else {}
        t = time.perf_counter()
        out = fastsar.process_cphd(a.cphd, path, product=product, fill=a.fill, **common, **extra)
        img = out['image']
        print(f"{path}: {out['plane']}-plane {product.upper()}, {img.shape[0]} x {img.shape[1]} pixels of "
              f"{out['spx']:.3f} x {out['spy']:.3f} m, {img.dtype}, {time.perf_counter() - t:.1f} s")
        print('  stages (s): ' + ', '.join(f'{k} {v:.2f}' for k, v in out['timing'].items()))
        for n in out['notes']:
            print('  - ' + n)


if __name__ == '__main__':
    main()
