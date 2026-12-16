"""Two or more collections of one scene: whether a pair can be coherent, then its coherence and interferogram, and
the incoherent average of all of them, on one Earth-fixed ground grid (docs/stack.md).

    python examples/stack_pair.py a_CPHD.cphd b_CPHD.cphd [c_CPHD.cphd ...] out [--extent 500] [--spacing 0.5]
                                  [--backend auto|cpu|cuda|jax|tpu]
    python examples/stack_pair.py --simulate out      # a repeat pass and a pass from another direction
                                                      # (examples/_simulate.py)

The first two files are the pair. Writes out_coherence.tif and out_phase.tif (GeoTIFFs: needs rasterio) and, with
three or more files, out_mean_SIDD.nitf, the average as a display product.
"""
import argparse
import time

import numpy as np

import fastsar
from fastsar import stack


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('files', nargs='*'); ap.add_argument('--simulate', action='store_true')
    ap.add_argument('--extent', type=float); ap.add_argument('--spacing', type=float)
    ap.add_argument('--backend', default='auto')
    a = ap.parse_args()
    if a.simulate:
        if len(a.files) != 1:
            ap.error('--simulate takes the output prefix alone')
        import _simulate
        out = a.files[0]
        cphds = [_simulate.spotlight(f'{out}_sim_a_CPHD.cphd', day=1, noise=20.0),          # the pair: one track,
                 _simulate.spotlight(f'{out}_sim_b_CPHD.cphd', day=10, noise=20.0),         # nine days apart
                 _simulate.spotlight(f'{out}_sim_c_CPHD.cphd', heading=42.0, graze=36.0, day=19, noise=20.0)]
    elif len(a.files) < 3:
        ap.error('give two or more CPHD files and the output prefix, or --simulate')
    else:
        cphds, out = a.files[:-1], a.files[-1]

    b = stack.baseline(cphds[0], cphds[1])            # from the geometry alone: can this pair be coherent at all?
    print('pair: ' + ', '.join(f'{k} {b[k]:.3g}' if isinstance(b[k], float) else f'{k} {b[k]}'
                               for k in ('inside', 'overlap', 'd_graze', 'd_azimuth', 'height_of_ambiguity', 'days')))
    kw = dict(extent=a.extent, spacing=a.spacing, backend=a.backend)
    for product, suffix in (('coherence', 'coherence.tif'), ('interferogram', 'phase.tif')):
        t = time.perf_counter()
        r = fastsar.process_stack(cphds[:2], f'{out}_{suffix}', product=product, **kw)
        data = np.asarray(r['image'])
        print(f'{out}_{suffix}: {product}, {data.shape[0]} x {data.shape[1]} pixels, {time.perf_counter() - t:.1f} s')
        if product == 'coherence':
            print(f'  median coherence {np.nanmedian(data):.3f}')
        for n in r['notes']:
            print('  - ' + n)
    if len(cphds) > 2:
        t = time.perf_counter()
        r = fastsar.process_stack(cphds, f'{out}_mean_SIDD.nitf', **kw)
        print(f'{out}_mean_SIDD.nitf: the average of {len(cphds)} collections, {time.perf_counter() - t:.1f} s')
        for n in r['notes']:
            print('  - ' + n)


if __name__ == '__main__':
    main()
