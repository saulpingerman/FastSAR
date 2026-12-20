# FastSAR documentation

Using FastSAR:

- [Getting started](getting-started.md): install, a simulated collection, an image and its products, real data,
  the examples, and what to do when something goes wrong
- [Processing chain](processing-chain.md): from a CPHD file to products
- [Product options](product-options.md): area, plane, autofocus, weighting, SICD and SIDD output
- [Several collections of one scene](stack.md): a common grid, registration, the average, coherence and change
- [API reference](api.md)
- [Versioning, deprecation and experimental features](versioning.md)
- [Real data](real-data.md): the CPHD reader (frequency and time-of-arrival domains), Umbra, Capella and ICEYE
  collections, NISAR, Sentinel-1, ALOS PALSAR (stripmap and ScanSAR) and ERS raw data (and the internal RADARSAT-1
  reader)
- [Sentinel-1 IW and EW](sentinel1.md): whole datatakes from Level-0 on a ground plane or ESA's SLC grid, beta
  nought from ESA's auxiliary files, the noise floor
- [Platforms](platforms.md): what is supported, experimental and out, and how each is tested
- [Migrating from 0.4 to 0.5 and from 0.5 to 1.0](migrating.md)

Methods and results:

- [Spotlight image formation](algorithms.md): backprojection, polar format, autofocus
- [Stripmap, long apertures and burst modes](stripmap-burst.md)
- [Products](products.md): interferometry, geolocation, terrain correction, SICD
- [Precision and image quality](precision.md)
- [Performance](performance.md): time, cost, memory, environment variables
- [Comparison with open-source implementations](comparison.md)

Test results come from the tests in `tests/` on small simulated scenes ([CONTRIBUTING.md](../CONTRIBUTING.md)).
Every Python block of these pages and of the README runs in CI on small simulated files (`tests/test_docs.py`), and
so does every script in `examples/` (`tests/test_examples.py`).
