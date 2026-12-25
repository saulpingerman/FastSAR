"""Form an Umbra spotlight image on the vendor's grid, compare its amplitude with the vendor's image, and save it as
a complex64 .npy in the SICD's layout (rows, columns) and an amplitude PNG.

    python examples/form_umbra.py scene_CPHD.cphd scene_SICD.nitf out [--backend cpu] [--precision float32]
    python examples/form_umbra.py --simulate out     # a small simulated collection and its SICD (examples/_simulate.py)
"""
import argparse, time

import numpy as np

import fastsar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cphd', nargs='?'); ap.add_argument('sicd', nargs='?'); ap.add_argument('out')
    ap.add_argument('--backend', default='auto'); ap.add_argument('--precision', default='float32')
    ap.add_argument('--algorithm', default='ffbp'); ap.add_argument('--simulate', action='store_true')
    a = ap.parse_args()
    if a.simulate:
        import _simulate
        a.cphd = _simulate.spotlight(a.out + '_sim_CPHD.cphd')
        a.sicd = _simulate.vendor_sicd(a.cphd, a.out + '_sim_SICD.nitf')
    elif not (a.cphd and a.sicd):
        ap.error('give the CPHD and SICD files, or --simulate')
    # Umbra's images keep the troposphere's delay, which read_cphd removes by default (3 to 4 m of slant range)
    col, meta = fastsar.io.read_cphd(a.cphd, sicd=a.sicd, meta=True, troposphere=False)
    print('pulses, samples', col['S'].shape, 'grid', col['nx'], col['ny'], 'backends', fastsar.available_backends())
    t = time.perf_counter()
    img = fastsar.form_image(**col, algorithm=a.algorithm, backend=a.backend, precision=a.precision)
    print(f'formed in {time.perf_counter() - t:.1f} s (includes compilation on the first call)')
    sicd = img.T if meta['sicd_transpose'] else img     # in the SICD's layout (its rows along range: transposed)
    vendor = fastsar.io.read_sicd(a.sicd)[0]                       # complex, or 16-bit I and Q bands
    v = np.hypot(*np.moveaxis(vendor.astype(np.float32), -1, 0)) if vendor.ndim == 3 else np.abs(vendor)
    print(f'amplitude correlation with the vendor image: {np.corrcoef(np.abs(sicd).ravel(), v.ravel())[0, 1]:.3f}')
    np.save(a.out + '.npy', sicd)
    print(f'wrote {a.out}.npy ({sicd.shape[0]} rows x {sicd.shape[1]} columns, complex64)')
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        db = 20 * np.log10(np.abs(img) + 1e-12); top = np.percentile(db, 99.9)
        plt.imsave(a.out + '.png', np.clip(db.T, top - 45, top), cmap='gray', vmin=top - 45, vmax=top, origin='lower')
    except ImportError:
        pass


if __name__ == '__main__':
    main()
