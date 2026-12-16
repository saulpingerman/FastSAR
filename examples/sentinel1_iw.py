"""A Sentinel-1 IW (or EW) Level-0 product to a beta-nought GeoTIFF on a north-up map, and a SICD of the ground
plane (docs/sentinel1.md).

    python examples/sentinel1_iw.py S1A_IW_RAW__0SDV_....SAFE out --orbit S1A_OPER_AUX_POEORB_....EOF
                                    --aux-cal S1A_AUX_CAL_....SAFE --aux-ins S1A_AUX_INS_....SAFE
                                    --aux-pp1 S1A_AUX_PP1_....SAFE [--dem tile1.tif tile2.tif --geoid 22.4] [--height 0]
                                    [--swaths IW1 IW2] [--bursts 0 1 2] [--spacing 10 5] [--backend cpu|cuda]
    python examples/sentinel1_iw.py --simulate out    # a Level-0 look-alike beside out (examples/_simulate.py)

The product is the .SAFE directory, its zip or one measurement .dat file. The orbit and ESA's auxiliary files are
not fetched: give those valid at the datatake's date (ESA's SLC of the same datatake names them in its
manifest.safe). Without --aux-cal and --aux-ins the image is not calibrated, without --orbit the packets' own
positions place it. Writes out.nitf (SICD), out.tif (amplitude, the scene's UTM zone), out.json (the bursts, the
corrections and the notes) and out.npy, the complex image as a memory map, so that a whole datatake need not fit in
memory. The jax and tpu backends have no burst former.
"""
import argparse
import os
import time

import fastsar
from fastsar import products, tops


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('product', nargs='?'); ap.add_argument('out')
    ap.add_argument('--simulate', action='store_true')
    ap.add_argument('--orbit'); ap.add_argument('--aux-cal'); ap.add_argument('--aux-ins'); ap.add_argument('--aux-pp1')
    ap.add_argument('--dem', nargs='+'); ap.add_argument('--geoid', type=float, default=0.0)
    ap.add_argument('--height', type=float, help='the ground plane\'s height (m above the ellipsoid, default 0)')
    ap.add_argument('--swaths', nargs='+'); ap.add_argument('--bursts', type=int, nargs='+')
    ap.add_argument('--spacing', type=float, nargs=2, default=(10.0, 5.0), help='along and across the track (m)')
    ap.add_argument('--backend', default='auto')
    a = ap.parse_args()
    if a.simulate:
        import _simulate
        a.product = _simulate.sentinel1_iw(os.path.dirname(os.path.abspath(a.out)))
        a.height, a.spacing = _simulate.H0, (20.0, 10.0)
    elif not a.product:
        ap.error('give a Level-0 product, or --simulate')
    dem = products.read_dem(a.dem, offset=a.geoid) if a.dem else None     # the terrain under the elevation pattern
    t = time.perf_counter()
    out = fastsar.form_sentinel1(a.product, orbit=a.orbit, aux_cal=a.aux_cal, aux_ins=a.aux_ins, aux_pp1=a.aux_pp1,
                                 swaths=a.swaths, bursts=a.bursts, grid='ground', spacing=tuple(a.spacing),
                                 height=a.height, dem=dem,
                                 backend=a.backend, image=a.out + '.npy')
    img = out['image']
    print(f'{img.shape[0]} x {img.shape[1]} ground pixels of {a.spacing[0]:g} x {a.spacing[1]:g} m formed in '
          f'{time.perf_counter() - t:.1f} s')
    for n in out['notes']:
        print('  - ' + n)
    files = tops.write_ground(path=a.out, out=out, formats=('sicd', 'geotiff'))
    print('wrote ' + ', '.join(files))


if __name__ == '__main__':
    main()
