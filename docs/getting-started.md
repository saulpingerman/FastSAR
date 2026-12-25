# Getting started

From installing FastSAR to a finished product from real data, in five steps. Each takes a minute or two on a
laptop; step 4 downloads 2.7 GB.

## 1. Install and check

```bash
pip install "fastsar[geo]"           # geo: rasterio, for GeoTIFFs and DEMs
python -m fastsar.doctor             # which backends are ready, and how to install what is missing
```

FastSAR runs on Linux (x86-64 and 64-bit ARM) and on macOS with Apple silicon, Python 3.11 to 3.14
([platforms.md](platforms.md)). On Linux x86-64 the installation includes CuPy and the CUDA runtime, so a machine
with an Nvidia driver uses its GPU without a system CUDA toolkit. Every call takes `backend=`: `'auto'` (the
default) picks the device, and `fastsar.available_backends()` lists those that work here.

## 2. A collection to work on

Simulate one, so that nothing has to be downloaded yet: nine point targets 30 m apart, seen in spotlight mode
from 6 km at 0.5 m resolution, written as a CPHD file placed in central Pennsylvania.

```python
import numpy as np
import fastsar
from fastsar import sim

col = sim.make_collect(res=0.5, scene=100.0, r0=6e3, graze_deg=35.0)
g = np.linspace(-30.0, 30.0, 3)
targets = np.stack([*np.meshgrid(g, g), np.zeros((3, 3))], -1).reshape(-1, 3)      # meters, on the ground
S = sim.simulate_brute(col, targets, np.ones(9))                                    # the phase history
sim.write_cphd('demo_CPHD.cphd', col, S.astype(np.complex64), lat=40.7934, lon=-77.86, height=351.0)
```

## 3. Form an image and make products

```python
from fastsar import products

fastsar.quicklook('demo_CPHD.cphd', 'demo_look.png')        # a picture first: polar format, the part it needs

out = fastsar.form_cphd('demo_CPHD.cphd')                    # the image, on a ground plane at the scene height
print(out['mode'], out['image'].shape, out['spx'], out['spy'])
for note in out['notes']:                                   # what was read from the file and chosen from it
    print(note)

lat, lon, h = products.geolocate(out, 80, 80)               # where pixel (80, 80) lies
products.write_sicd('demo_SICD.nitf', out)                  # the complex image with its geometry
products.write_geotiff('demo_amp.tif', **products.geocode_image(out))   # amplitude, north up, UTM

fastsar.process_cphd('demo_CPHD.cphd', 'demo_SIDD.nitf', product='sidd')    # a finished display product
```

`form_cphd` returns a dict: the image, its grid (`origin`, `e1`, `e2`, `spx`, `spy`), the collection's geometry
(`meta`, `graze`) and the `notes` ([api.md](api.md)). The first axis of the image, `e1`, is the direction of flight, and
the second, `e2`, points to its left: away from a radar that looks left, toward one that looks right
([processing-chain.md](processing-chain.md#2-form), which also crops at a latitude and longitude). `process_cphd` goes from the file to a SICD or a SIDD in one
call, with autofocus, sidelobe weighting, the image plane and the processed area as options
([product-options.md](product-options.md)).

## 4. Real data

Umbra and Capella publish CPHD files with their own SICDs on AWS, free to download without an account. This one is
a 2.0 GB Umbra spotlight of Suvarnabhumi airport, Bangkok:

```bash
base="https://umbra-open-data-catalog.s3.amazonaws.com/sar-data/tasks/Suvarnabhumi%20International%20Airport,%20Thailand/8b28fb10-886d-4154-aba2-6b28722efa67/2023-09-09-14-23-41_UMBRA-05/2023-09-09-14-23-41_UMBRA-05"
curl -o umbra_CPHD.cphd "${base}_CPHD.cphd"
curl -o umbra_SICD.nitf "${base}_SICD.nitf"
```

The same calls then make the same products, and with the vendor's SICD the image lands on the vendor's pixels. Umbra's
images keep the troposphere's delay, which FastSAR removes by default, so `troposphere=False` keeps it here too; without it
the image lies nearer the radar, by 10 to 12 pixels on [three such collections](real-data.md#umbra-spotlight):

<!-- snippet: umbra -->
```python
fastsar.quicklook('umbra_CPHD.cphd', 'umbra_look.png')
fastsar.process_cphd('umbra_CPHD.cphd', 'umbra_SIDD.nitf', product='sidd')
img = fastsar.form_image(**fastsar.io.read_cphd('umbra_CPHD.cphd', sicd='umbra_SICD.nitf', troposphere=False))
```

[real-data.md](real-data.md) covers each data type (Capella, ICEYE, NISAR, Sentinel-1, ALOS PALSAR, ERS) and how
well each was checked against the vendor's own products.

## 5. The examples

The scripts in [`examples/`](../examples) run whole workflows from the command line. Each has a `--simulate`
mode that writes a small look-alike input first, so it runs without data; CI runs every one of them that way.

| Script | What it does |
|---|---|
| `chain.py` | CPHD to a SICD, a map GeoTIFF in dB and a PNG |
| `sicd_sidd.py` | `process_cphd` to a SICD and a SIDD, with the options of product-options.md |
| `quicklook.py` | a quick look, with the time of each stage |
| `form_umbra.py` | an Umbra spotlight on the vendor's grid, compared with the vendor's image |
| `form_capella_stripmap.py` | a crop of a Capella stripmap on the vendor's grid, compared with the vendor's image |
| `stack_pair.py` | a pair's coherence and interferogram, and the average of a stack |
| `sentinel1_iw.py` | a Sentinel-1 IW Level-0 product to a beta-nought GeoTIFF |
| `palsar_scansar.py` | an ALOS PALSAR ScanSAR product to a map GeoTIFF |
| `nisar_l0b.py` | a NISAR L0B granule to a SICD and a GeoTIFF, and where known points land |

```bash
git clone https://github.com/saulpingerman/FastSAR && cd FastSAR
python examples/chain.py --simulate out
python examples/form_umbra.py ../umbra_CPHD.cphd ../umbra_SICD.nitf umbra     # the files of step 4
```

## When something goes wrong

- **A backend is missing.** `python -m fastsar.doctor` says what each backend needs and prints the command that
  installs it; `--install` runs those commands.
- **No compiler.** The wheels carry prebuilt CPU kernels. A compiler (`g++` on Linux, Apple's command line tools
  on macOS) only makes kernels for the exact processor, which can be a little faster.
- **Two CuPy builds.** An environment that already holds another CuPy wheel should install FastSAR with
  `--no-deps` and its dependencies by hand: two CuPy wheels cannot share an environment.
- **Memory.** A former that does not fit the device's memory falls back to smaller groups or blocks and warns with
  `fastsar.MemoryWarning`; `ImageFormer(...).memory()` gives the bytes needed and available
  ([performance.md](performance.md)).
- **Warnings.** FastSAR's warnings are classes under `fastsar.FastSARWarning`: `MemoryWarning`, `TerrainWarning`,
  `DataWarning` (something odd in a vendor's file), `ExperimentalWarning` (a feature outside the stability promise)
  and `FastSARDeprecationWarning`. Filter them by class, not by their text:
  `warnings.simplefilter('ignore', fastsar.DataWarning)`.
- **The notes.** Most results carry `notes`, which say what was taken from the file, what was assumed and what was
  left out. Read them before reading the image.
