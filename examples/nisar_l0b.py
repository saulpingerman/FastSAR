"""A NISAR L0B (RRSD) granule to a complex SICD and an amplitude GeoTIFF, and where known points land in it
(docs/real-data.md, NISAR Level 0B).

    python examples/nisar_l0b.py NISAR_L0_PR_RRSD_....h5 out [--rslc NISAR_L1_PR_RSLC_....h5] [--extent 3000]
                                 [--spacing 5] [--height 700] [--points reflectors.csv] [--backend auto|cpu|cuda]
    python examples/nisar_l0b.py --simulate out     # a look-alike with eight scatterers (examples/_simulate.py;
                                                    # needs h5py)

--rslc takes the orbit and JPL's range delay from an RSLC (or GCOV) product of the same pass in place of the
L0B's forecast orbit and FastSAR's default delay. --points names a CSV file of latitude, longitude and height
(degrees, m above the ellipsoid; one point a line, # comments), surveyed corner reflectors for example: for each,
the image's peak within 8 pixels is found and its distance from the point printed, along the image's axes.
Writes out.nitf (SICD) and out_db.tif (amplitude in dB, the scene's UTM zone; needs rasterio).
"""
import argparse
import time

import numpy as np

import fastsar
from fastsar import products


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('l0b', nargs='?'); ap.add_argument('out')
    ap.add_argument('--simulate', action='store_true'); ap.add_argument('--rslc')
    ap.add_argument('--extent', type=float, help='side of the square formed about the swath center (m)')
    ap.add_argument('--spacing', type=float); ap.add_argument('--height', type=float)
    ap.add_argument('--points'); ap.add_argument('--backend', default='auto')
    a = ap.parse_args()
    points = None
    if a.simulate:
        import _simulate
        a.l0b, points = _simulate.nisar_l0b(a.out + '_sim_l0b.h5')
        points = np.stack(points, 1)
        a.extent, a.spacing, a.height = 60.0, 0.4, _simulate.H0
    elif not a.l0b:
        ap.error('give an L0B granule, or --simulate')
    if a.points:
        points = np.atleast_2d(np.loadtxt(a.points, delimiter=',', comments='#'))
    reader = dict(orbit=a.rslc, range_delay=a.rslc) if a.rslc else None
    if a.simulate:              # the look-alike has no antenna beam, so no beam center to find in its echoes
        reader = dict(doppler=None)
    t = time.perf_counter()
    out = fastsar.form_cphd(a.l0b, extent=None if a.extent is None else (a.extent, a.extent), spacing=a.spacing,
                            height=a.height, reader_options=reader, backend=a.backend)
    img = out['image']
    print(f"{out['mode']} image, {img.shape[0]} x {img.shape[1]} pixels of {out['spx']:.2f} x {out['spy']:.2f} m, "
          f'{time.perf_counter() - t:.1f} s')
    for n in out['notes']:
        print('  - ' + n)
    products.write_sicd(a.out + '.nitf', out)
    geo = products.geocode_image(out, products.multilook(img, 2, 2))
    geo['data'] = products.to_db(geo['data'])
    products.write_geotiff(a.out + '_db.tif', **geo)
    print(f'wrote {a.out}.nitf and {a.out}_db.tif')
    if points is not None:
        amp = np.abs(img)
        for (lat, lon, h), (i, j) in zip(points, products.locate(out, points[:, 0], points[:, 1], points[:, 2])):
            i0, j0 = int(round(i)), int(round(j))
            if not (8 <= i0 < amp.shape[0] - 8 and 8 <= j0 < amp.shape[1] - 8):
                print(f'  {lat:.6f} {lon:.6f}: outside the image')
                continue
            w = amp[i0 - 8:i0 + 9, j0 - 8:j0 + 9]
            pi, pj = np.unravel_index(np.argmax(w), w.shape)
            di, dj = (i0 - 8 + pi - i) * out['spx'], (j0 - 8 + pj - j) * out['spy']
            print(f'  {lat:.6f} {lon:.6f} {h:.1f}: peak {di:+.2f} m along the rows, {dj:+.2f} m along the columns')


if __name__ == '__main__':
    main()
