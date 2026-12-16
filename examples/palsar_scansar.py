"""An ALOS PALSAR ScanSAR (WB1) level 1.0 product to an amplitude GeoTIFF on a north-up map, burst by burst
(docs/real-data.md, ALOS PALSAR ScanSAR).

    python examples/palsar_scansar.py ALPSRS104252900-L1.0 out [--spacing 50] [--dem dem.tif --geoid 31.5]
                                      [--backend auto|cpu|cuda|jax]
    python examples/palsar_scansar.py --simulate out     # a two-beam look-alike (examples/_simulate.py)

The product is the directory, the zip or the IMG- file beside its leader, as ASF and JAXA distribute it. Writes
out.tif (amplitude in dB, the scene's UTM zone, NaN where no burst looks) and prints each beam's flattening. The
mosaic is flattened beam by beam, not radiometrically calibrated. With --simulate it also prints how far each
scatterer's peak lies from where it was put.
"""
import argparse
import time

import numpy as np

import fastsar
from fastsar import products


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('product', nargs='?'); ap.add_argument('out')
    ap.add_argument('--simulate', action='store_true')
    ap.add_argument('--spacing', type=float, default=50.0, help='map pixel (m)')
    ap.add_argument('--dem'); ap.add_argument('--geoid', type=float, default=0.0)
    ap.add_argument('--backend', default='auto')
    a = ap.parse_args()
    truth = None
    if a.simulate:
        import _simulate
        a.product, truth = _simulate.palsar_scansar(a.out + '_sim_palsar')
    elif not a.product:
        ap.error('give a level 1.0 product, or --simulate')
    height = products.read_dem(a.dem, offset=a.geoid) if a.dem else (truth[2].mean() if truth is not None else 0.0)
    t = time.perf_counter()
    out = fastsar.form_scansar(a.product, spacing=a.spacing, height=height, backend=a.backend)
    data = out['data']
    print(f'{data.shape[0]} x {data.shape[1]} map pixels of {a.spacing:g} m ({out["crs"]}) from {len(out["bursts"])} '
          f'bursts in {time.perf_counter() - t:.1f} s')
    for beam, p in sorted(out['profiles'].items()):
        print(f'  beam {beam}: leveled by {p["offset"]:+.2f} dB')
    for n in out['notes']:
        print('  - ' + n)
    db = products.to_db(data.astype(np.float32) ** 2)
    products.write_geotiff(a.out + '.tif', data=db, transform=out['transform'], crs=out['crs'])
    print(f'wrote {a.out}.tif')
    if truth is not None:                     # the peak near each scatterer, in map pixels from where it lies
        from rasterio.transform import rowcol
        from rasterio.warp import transform
        x, y = transform('EPSG:4326', out['crs'], truth[1], truth[0])
        for r, c in zip(*rowcol(out['transform'], x, y, op=float)):
            r0, c0 = int(r), int(c)
            win = np.nan_to_num(data[r0 - 3:r0 + 4, c0 - 3:c0 + 4])
            dr, dc = np.unravel_index(np.argmax(win), win.shape)
            print(f'  scatterer at map pixel ({r:.1f}, {c:.1f}): peak at ({r0 - 3 + dr}, {c0 - 3 + dc})')


if __name__ == '__main__':
    main()
