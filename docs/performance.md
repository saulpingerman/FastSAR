# Performance

## Timing protocol and devices

Times run from the phase history in host memory to the image in host memory, transfers included, with a warm
`ImageFormer` (planned and compiled beforehand). The other pages call this "host to host, warm former".
`form_image` adds a few seconds of planning and compilation. The devices are a TPU v6e and a TPU v5e (one chip
each), an Nvidia L4 (g2-standard-4), an A100 80GB (a2-ultragpu-1g), an H100 80GB (a3-highgpu-1g) and a
c4d-highmem-16 CPU instance (AMD EPYC 9B45, 16 vCPUs on 8 cores).

The factorized former's plan. The former takes the default plan of its device class (`pmax='auto'`,
[precision.md](precision.md#the-default-plan)): the passband of its decimation filters, which sets how far each
level decimates and so how many samples the later levels and the final stage work on. A wider passband decimates
more but needs longer filters, and where the balance lies depends on the scene, the grid and the device, so 1.0
keeps 0.5.0's plan, 0.4, on every device class, and the records on this page hold for the default.

## Time and cost per image

The Umbra Panama image ([real-data.md](real-data.md#umbra-spotlight)) at float32-class accuracy (-58.9 to -60.0 dB,
[precision.md](precision.md)), on-demand us-central1 prices of October 2026:

| Device | Dollars per hour | Seconds per image | Dollars per 1000 images |
|---|---|---|---|
| TPU v6e (three-pass) | 2.70 | 2.4 | 1.55 |
| TPU v5e (three-pass) | 1.20 | 4.4 | 1.30 |
| L4 (float32) | 0.707 | 2.9 | 0.58 |
| L4 (float16 throughout, float32 accumulation) | 0.707 | 2.5 | 0.50 |
| A100 (float32) | 5.02 | 1.2 | 1.63 |
| H100 (float32) | 10.97 | 0.6 | 1.84 |
| c4d-highmem-16 | 0.964 | 11.0 | 2.95 |

Cost is the hourly price divided by the throughput of back-to-back images (on the TPUs the next history is staged
while one forms). The H100 forms the image fastest; the L4, whose hourly price is about a quarter of the v6e's and
a fifteenth of the H100's, has the lowest cost per image. The L4 has the lowest cost and the H100 the shortest time
on the Melbourne and Iowa collections as well.

![Cost per 1000 Panama images against error for every FastSAR configuration and the open-source implementations](images/teaser.png)

![Seconds per Panama image against cost per 1000 images, with the Pareto front of each accuracy regime](images/speed_cost.png)

The second figure plots time against cost for the configurations of the first, with the polar format on the A100 and
H100 as well, and draws the Pareto front of each accuracy regime and of exact backprojection alone. The regimes are set
by each image's 0.1-percentile 5 by 5 coherence with the reference: 0.999 or more for regime 1 (no visible change),
0.99 to 0.999 for regime 2 (coherence loss beside bright returns) and below 0.99 for regime 3 (striped coherence loss).
Since 0.3.1 no configuration falls in regime 3, where 0.3.0's polar format was (0.9857). The front of regime 1 is
factorized backprojection in float16 on the H100 (0.56 s, $1.70 per 1000), the A100 (1.10 s, $1.54) and the L4 (2.5 s,
$0.50). With 0.5.0's slower float16 the front held, beside the L4's float16, float32 on the H100 and the A100 and the
TPU v6e's three-pass image (2.4 s, $1.55), which the A100's float16 image now matches in cost in less than half the
time. The front of regime 2 is the polar format on the H100, the A100 and the L4. Exact backprojection (cubic
interpolation at 8 times, -67.4 dB) lies on neither regime front; its own front is the H100 (4.5 s, $13.81 per 1000),
the A100 (8.3 s, $11.55) and the L4 (16.9 s, $3.31). No CPU or TPU configuration lies on any front. Seconds are the
warm single-image time and costs the back-to-back throughput, as in the table above. The figures leave out polar format
in subimages ([below](#polar-format-with-subimages)): its coherence, 0.9999, puts it into regime 1, where it costs 5 to
7% less than float16 on each of the three GPUs, at an error of -54.7 dB.

Single-pass on the TPUs takes 2.0 s (v6e) and 3.0 s (v5e) at -46.3 dB, $1.18 and $0.82 per 1000 images. Float16 is
faster than float32 on every GPU: 2.55 against 2.87 s on the L4, 1.10 against 1.17 s on the A100 and 0.56 against 0.60
s on the H100, at -58.9 dB. (In 0.5.0 it was the slower of the two on the A100 and the H100, since each float16 image
was checked for non-finite pixels on the host; 1.0 checks on the device.) Float16 on the GPUs and single-pass on the
TPUs lower each device's cost by 6 to 37%.

Polar format takes 0.79 s on the L4 ($0.16 per 1000, the lowest cost of any configuration), 0.36 s on the A100, 0.18 s
on the H100, 1.9 s on the c4d-highmem-16, 1.5 s on the v6e and 2.2 s on the v5e, at -33.7 dB (0.3.0: 1.4, 0.93, 0.56,
9.0, 110 and 103 s at -32.1 dB). That is slower than 0.5.0's by 0.06 to 0.08 s on the L4 (from 0.72 to 0.79 s on
Panama, from 0.72 to 0.80 s on Melbourne and from 0.49 to 0.55 s on Iowa; by 0.05 to 0.07 s on a second instance), by
up to 0.02 s on the A100, 0.01 s on the H100 and 0.05 s on the c4d-highmem-16. The time goes to the corrected default
([algorithms.md](algorithms.md#polar-format)): a raster that reaches 8 samples past the band's edges, and a
displacement polynomial of the degree its fit needs. They take the carrier-phase error of the displacement on Panama
from up to 0.7 degrees to 0.002 degrees, and a single scatterer on a small collection from -45 to -71 dB of exact
backprojection. On whole orbital scenes the residual curvature hides the gain (0.04 dB at most on these three); on a
scene seen from 2.5 km the error falls from -26.3 to -40.0 dB
([precision.md](precision.md#polar-format-with-subimages)).

On a TPU VM the host's own cores can form polar format faster than the TPU. Since 0.4.0
`form_image(..., algorithm='pfa')` takes the host's cores on a TPU host (`backend='auto'`, below
`quick.AUTO_TPU_SAMPLES`), and `backend='tpu'` forms on the device. In the records `backend='auto'` takes 1.3 s on the
v6e's 44 vCPUs and 1.8 s on the v5e's 24 ($1.07 and $0.63 per 1000 images at the TPU VMs' prices), against 1.5 and 2.2
s on their TPUs. Another v5e VM, in the 0.4.0 release checks (warm, median of three), took 2.66 s on its host against
2.22 s on its TPU after a first call of 26 s; on such a VM `backend='tpu'` is the faster for repeated images. The L4
draws 0.05 kWh per 1000 float32 images (mean `nvidia-smi` power, host excluded).

These are the release records of the study (FastSAR 1.0.0; public API only, the CPU kernels compiled on each
instance), `results/release_1_0_0` of [sar-accel-study](https://github.com/saulpingerman/sar-accel-study). 1.0.0
re-recorded the three Umbra collections and the five Capella collections on the six devices. Every factorized and
exact image is bitwise that of the 0.5.0 records: 63 Umbra images and the 75 Capella region images. The 24
polar-format images differ by the corrected default, whose errors are 0.5.0's within 0.04 dB. Three rows are new:
polar format in subimages on every device ([below](#polar-format-with-subimages)), and omega-k and RDA at 16,384 by
4,096 samples ([below](#omega-k-and-rda)). The second L4 instance's images are the first's. Five times are medians
of three runs, because the record was more than 5% off an earlier run of the same code (either way): the A100's
Panama image in subimages, the v6e's polar format on Iowa and, on its host's cores, on Melbourne and Iowa, and the
H100's 2022 Capella sliding collection. The records keep every run.

The median change in time against the 0.5.0 records is +0.2% on the L4, +0.1% on the A100, -0.1% on the H100, +0.6% on
the c4d-highmem-16, -0.3% on the v5e and +1.0% on the v6e on the Umbra collections, and +1.4, +1.0, +0.2, +0.3 and
+1.3% on the L4, A100, H100, c4d-highmem-16 and v6e on the Capella collections. Two changes of 1.0.0 show. Float16 on
the `cuda` backend is faster by 6 to 7% on the L4, 15 to 16% on the A100 and 19 to 21% on the H100, back at the times
of 0.4.1. Polar format is slower, for the reason given above: by 8 to 13% on the L4, 3 to 8% on the A100, 2 to 7% on
the H100, 1 to 3% on the CPU and up to 4% on the v6e. On the host's cores of the two TPU VMs it changed by -7 to +5%,
which is their scatter. One Capella record of unchanged code is more than 5% slower too, the A100's 2021 stripmap
(10.36 against 9.76 s, +6.2%); an earlier run of the same code on another instance took 10.03 s (+2.8%), with the same
region errors, and the record stays as measured. The v6e's took 8.70 against 9.56 s (-8.9%), also on unchanged code.
The L4 record is the first of two fresh instances, which agree within 2.4% on every configuration.

The 0.5.0 records against 0.4.1: 0.5.0 re-recorded the three Umbra collections and the five Capella collections on the
six devices at its tag. Every Umbra image is bitwise that of the 0.4.1 records (87 images, every error unchanged), and
so are the 60 region images of four Capella collections; the second L4 instance's images are the first's. The 2025
Capella stripmap changed, by the fix for missing pulse slots: its file leaves out 858 slots of its pulse train in 198
steps, which the reader now fills with empty pulses (238,578 rows for 237,720 vectors). The reader sets its local frame
at the middle row, so the grid, the regions and their float64 references move a little, and the region errors are
within 0.015 dB of 0.4.1's on all five devices.

The median change in time against the 0.4.1 records was -1.6% on the L4, +0.1% on the A100, +0.1% on the H100, 0.0% on
the c4d-highmem-16, -0.2% on the v5e and -1.6% on the v6e on the Umbra collections, and -2.3, +2.4, -0.1, -0.3 and
-0.3% on the L4, A100, H100, c4d-highmem-16 and v6e on the Capella collections. Two changes of 0.5.0 showed. Float16 on
the `cuda` backend was slower on every GPU, by 0.09 to 0.21 s per image: 5% on the L4, 18 to 19% on the A100 and 23 to
27% on the H100, for the host's check of each float16 image for non-finite pixels (the known issue of 0.5.0, with the
images unchanged). The host's work before an in-memory formation has run on all cores since then, so single calls that
stage the history from host memory became faster: the TPUs' factorized images by 10 to 25% (their loops, which stage
the next history on a worker thread, within 1.4%), the v6e's Capella spotlights by 16 and 21%, and the c4d-highmem-16's
factorized images by 0.5 to 2.4%. Every other record more than 5% slower was measured again. On the v5e a single call
of polar format on Melbourne on the VM's host cores (`backend='auto'`, +5.2%) took 2.4% longer than the 0.4.1 record on
a second VM. On the v6e the same single calls on Panama and Melbourne (+9.4% and +8.3%) took 8.7% and 11.0% longer on a
second VM; on one VM, alternating the two versions twice, 0.4.1 took 1.41 and 1.36 s on Panama, 1.32 and 1.28 s on
Melbourne and 0.91 and 0.92 s on Iowa, and 0.5.0 1.27 and 1.32 s, 1.35 and 1.30 s and 0.99 and 0.97 s, with the loops
within 1%. These single calls scatter by about 7% between calls and VMs (0.4.1's own second VM took 1.35 and 1.31 s).
The v6e's 2021 Capella stripmap (+8.0%) took 0.3% less than 0.4.1's on a fresh VM. Its 2025 stripmap took 163.9 s
against 152.1 s (+7.8%) and 163.3 s on a fresh VM, within the 149.2 to 166.1 s of the earlier records' VMs; at 0.3.0,
alternating two versions on one VM showed that spread to be the VMs', and no such run was made at 0.5.0. The H100's
2025 Capella stripmap took 76.9 s against 71.8 s (+7.2%) and 80.3 s on a fresh instance; on one H100, alternating the
two versions twice, 0.4.1 took 75.3 and 75.2 s and 0.5.0 74.7 and 76.7 s, so the record instances were the slower ones
(the four earlier records: 68.6 to 74.5 s). The records stay as measured. The L4 record was the first of two fresh
instances, which agreed within 4.8% on every configuration but the second's single call of the Panama polar format
(0.84 against 0.72 s; its loop within 1%).

The 0.4.1 records against 0.4.0: 0.4.1 re-recorded the three Umbra collections and the five Capella collections on the
six devices at its tag. Every image is bitwise that of the 0.4.0 records, the 87 Umbra images and the 75 Capella
region images, and the second L4 instance's images are the first's. 0.4.1 changes no former, kernel or stage of polar
format, and none of the five Capella collections is one of the older Capella files that 0.4.1 reads on another grid.

The median change in time against the 0.4.0 records is +1.0% on the L4, -0.1% on the A100, -0.1% on the H100, -0.4% on
the c4d-highmem-16, -0.2% on the v5e and +0.6% on the v6e on the Umbra collections, and +3.3, -0.6, +0.6, +0.3 and
+0.6% on the L4, A100, H100, c4d-highmem-16 and v6e on the Capella collections. Three records were more than 5%
slower: on the v6e, polar format back to back on Melbourne (1.56 against 1.48 s per image, +5.1%) and a single call on
Iowa on the VM's host cores (`backend='auto'`, 0.91 against 0.85 s, +6.6%), and on the L4 the 2021 Capella stripmap
(9.79 against 9.31 s, +5.1%). On a second fresh v6e VM the two took 0.6% and 3.0% longer than the 0.4.0 records, and
on a fresh L4 instance the stripmap took 3.4% longer (9.62 s). The second v6e VM's host cores took 9.1% and 7.8%
longer than 0.4.0's on Panama and Melbourne in a single call (4.3% and 1.5% in the loop), against 3.5% and 0.0% on the
record VM: polar format on the host of a v6e VM varies by that much from one VM to the next. The records stay as
measured. Five records are more than 5% faster, each one of the 0.4.0 records that were more than 5% slower than the
earlier ones and cleared on a second instance then (below): the L4's single call of the Panama polar format (0.72
against 0.77 s), the H100's float16 Iowa image (0.37 against 0.40 s) and its polar format on Iowa and Melbourne back
to back (-7.9 and -6.0%), and the A100's 2021 Capella stripmap (9.53 against 10.38 s). The L4 record is the first of
two fresh instances, which agree within 3.5% on every configuration.

The 0.4.0 records against 0.3.1 and 0.3.0: 0.4.0 re-recorded the three Umbra collections and the five Capella
collections on the six devices. Against the 0.3.1 records every Umbra image is bitwise the same except the factorized
images of the c4d-highmem-16 and the two TPUs, which two of the release's fixes change: the CPU's pulse filter (-119
dB in energy on Panama; the errors against the reference are unchanged to 0.001 dB) and the third-level phases of the
`jax` and `tpu` formers, which lower the TPUs' three-pass errors by 1.2 to 2.1 dB, their single-pass errors by 0.06 to
0.12 dB and that of the CPU's JAX program by 1.7 dB. Polar format on the TPUs is bitwise 0.3.1's; on the TPU VMs'
hosts (`backend='auto'`) it is new. Against the 0.3.0 records, which 0.3.1 did not re-make, the Capella region images
are bitwise the same on the L4, the A100 and the H100, and changed on the c4d-highmem-16 and the v6e by the same two
fixes: the v6e's region errors are 0.4 to 1.5 dB lower, the CPU's within 0.01 dB.

The median change in time against those records is +0.5% on the L4, 0.0% on the A100, 0.0% on the H100, -1.4% on the
c4d-highmem-16, -0.5% on the v5e and -0.3% on the v6e on the Umbra collections, and 0.0, -0.5, +0.1, +0.2 and -1.7%
on the L4, A100, H100, c4d-highmem-16 and v6e on the Capella collections. Every record more than 5% slower was
measured again on a second instance, and none was more than 5% slower there: the L4's single call of the Panama
polar format (0.77 against 0.72 s, +7.5%) took 0.72 s on the second fresh L4 instance, which agrees with the first
within 0.6% everywhere else, with bitwise identical images; on the H100 the float16 Iowa image (0.40 against 0.37 s,
+9.3%) and the polar format on Iowa and Melbourne back to back (+8.8 and +5.3%) took the same times at 0.3.1 and
0.4.0 on a second H100 instance, alternating the two versions (float16 Iowa 0.367 s for both); the A100's 2021
Capella stripmap (10.38 against 9.45 s, +9.8%) took 2.3% longer on a fresh instance, and on the v6e the 2021
stripmap (+5.9%) and the 2022 dynamic stripmap (+8.8%) took 3.2% longer and 1.3% less on fresh VMs. The records stay
as measured. Three Capella records are more than 5% faster: the H100's 2025 stripmap (-7.9%; the same code and
images) and the v6e's 2024 spotlight (-5.3%; at 0.3.0 the record VM took 6.2% longer than 0.2.0's record and a
second VM 0.4%, below) and 2025 stripmap (151.2 against 164.9 s, -8.3%; 149.2 s in the 0.2.0 records, 164.1 to 166.1
s on three VMs at 0.3.0).

The 0.3.1 records against 0.3.0: 0.3.1 re-recorded the three Umbra collections on the six devices; every image is
bitwise that of the 0.3.0 records except the polar format's, which forms by new stages. The median change in time
of the unchanged configurations against 0.3.0 is +0.6% on the L4, -0.1% on the A100, +0.1% on the H100, +0.6% on the
c4d-highmem-16, +2.0% on the v5e and -0.5% on the v6e; the largest increases are 6.8, 0.2, 0.7, 2.2, 3.5 and 0.2%.
The 6.8% is the L4's float32 Panama image (3.01 against 2.81 s); on a second L4 instance, alternating the two
versions, 0.3.0 took 2.84 and 2.92 s and 0.3.1 2.92 and 2.91 s, so the record instance is the slower machine. 0.3.1
did not re-record the Capella collections.

The 0.3.0 records against 0.2.0: every image is bitwise that of the 0.2.0 records, 81 images of the three Umbra
collections on the six devices and 75 region images of the five Capella collections on the five devices that form them. On the Umbra
collections the median change in time against 0.2.0 is -0.5% on the L4, 0.0% on the A100, +0.1% on the H100,
+0.6% on the c4d-highmem-16, -0.1% on the v5e and +0.3% on the v6e; the largest increases are 2.6, 6.2, 3.2, 1.2,
0.1 and 2.3%. On the Capella collections the median is -0.1, -0.4, +0.1, -1.3 and 0.0% on the L4, A100, H100,
c4d-highmem-16 and v6e, and the largest increases are 1.7, 1.6, 2.2, 0.1 and 10.6%. The A100's 6.2% is polar
format on Melbourne (single call, 1.01 against 0.95 s). On a second A100 instance, run alternately, 0.2.0 took 0.98
and 0.97 s and 0.3.0 0.98 and 0.96 s, so the record instance is the outlier, as for polar format on the A100 at
0.2.0. On the v6e the 2024 Capella spotlight took 6.2% longer on the record VM and 0.4% longer on a second one.
The 2025 Capella stripmap took 164.9 s on the record VM and 164.1 s on a second one, against 149.2 s in the 0.2.0
records; on a third VM, alternating the two versions, 0.2.0 took 163.8 and 166.1 s and 0.3.0
166.1 and 164.4 s, so the VM of the 0.2.0 record was the faster machine. The L4 record is the first of two fresh
instances, which agreed within 2.9% on every configuration with bitwise identical images (Panama float32 single
call 2.81 and 2.86 s; the two instances of the 0.2.0 records had 2.91 and 2.84 s).

## Large collections

Phase histories of tens of gigabytes (28 GB for an ICEYE dwell, 10 GB for a Capella spotlight) are handled as
follows. The CPU and CUDA backends do not copy them; the TPU backend copies the history once per image to pad it.

- CPU: the first level reads a C-contiguous complex64 history in place. A group holds up to 8 first-level children
  within a quarter of the available host memory. When fewer than 4 fit, the first level runs in blocks of 2,048
  pulses instead, which was 19% slower on Panama in development. On a Capella spotlight, groups of 2 and 1 took
  58% and 140% longer than groups of 8.
- CUDA: a host history is windowed and checked on the GPU as its blocks are uploaded, without a full complex copy
  on the device; one whose device planes exceed half the free device memory streams through the first level in
  blocks of 4,096 pulses instead.
- TPU: the history is padded once per image for the first-level kernel. A level's pulse decimation is a dense
  matrix product up to 2^24 matrix entries; above that, the TPU applies the filter in banded blocks. A dense matrix
  for the 74,203-pulse spotlight would take 2.8 GB, and its cost grows as the square of the pulse count.

## Compiled programs

The JAX and TPU backends cache up to 32 compiled programs and their plan arrays by plan signature. Before forming,
a mosaic finds each patch's pulse span and picks a few shared pulse counts, so patches are padded up to a count
that already has a compiled program. `FASTSAR_COMPILE_PATCHES` sets how many patch formations one compilation is
worth: 11 on a TPU, where a program compiles in about 8 s and a dynamic stripmap patch forms in 0.7 s, and 3 on
JAX. Range gates are planned the same way, and gates and pulse counts outside the plan are widened by up to
`FASTSAR_PULSE_SLACK` (0.04). The 78-patch 2022 Capella dynamic stripmap mosaic compiles one program instead of 38.
Each patch's history is checked, scaled and uploaded on a worker thread (`ImageFormer.stage`). Without the program
cache, the 2021 Capella stripmap mosaic on a v6e spent 19 s of 52 s rebuilding plan arrays.

FastSAR's JAX programs are kept in JAX's persistent compilation cache, so a second process loads them from disk
instead of compiling them. The cache is a directory `jax` beside the compiled CPU kernels (`FASTSAR_CACHE_DIR`,
else `$XDG_CACHE_HOME/fastsar`, else `~/.cache/fastsar`). `FASTSAR_JAX_CACHE` moves it, and `FASTSAR_JAX_CACHE=off`
leaves JAX's settings alone. A cache the user configured (`JAX_COMPILATION_CACHE_DIR` or
`jax.config.update('jax_compilation_cache_dir', ...)` before FastSAR's first JAX program) is used as it is. It is
settled at FastSAR's first JAX program in a process and then holds every program the process compiles in more
than a second (`jax_persistent_cache_min_compile_time_secs`), and the polar format stages' programs whatever their
compile time. On a TPU v6e the 30 programs of the Panama image take 11 MB there, and a second process loads them in
0.7 s: its first image takes 2.7 s, against 19.3 s with an empty cache. The directory may be deleted at any time.

In a mosaic the range profiles are computed once and stay in GPU memory on `cuda` when they fit, with the range gate
on the GPU. While one patch forms, worker threads prepare the next ones. The CPU uses one thread, since its
formation already uses every core; a GPU or TPU uses up to four, which would otherwise wait about 0.5 s per patch
for host preparation. On a 2 by 4 patch Capella sub-mosaic on the c4d-highmem-16, one prefetch thread cuts the
time per patch from 1.08 s to 0.91 s.

## Tensor-core final stage on the GPUs

Since 0.1.3 the final stage runs on the tensor cores: float32 as three bfloat16 products (compute capability 8.0 and
later), float16 as one, both in a double-buffered kernel that builds the next pulses' tables while the current
products run. With the transfers below and the mosaic changes in the changelog, the Panama image on the development
instances at 0.1.3 (single warm image, host memory to host memory):

| GPU | float32 | float16 | before (0.1.2, float32) |
|---|---|---|---|
| H100 80GB | 0.575 s | 0.524 s | 1.04 s |
| L4 | 2.94 s | 2.52 s | 3.8 s |

Errors are unchanged (-59.9 and -58.9 dB). In the 1.0.0 release records the 84-patch 2021 Capella stripmap takes
5.6 s on the H100 and 9.4 s on an L4 with a 32-vCPU host (g2-standard-32); with 4 vCPUs the mosaic is bound by the
host (22.2 s in development).

## Transfers on the cuda backend

The phase history goes to the GPU in row blocks of 4,096 pulses through two pinned staging buffers: several threads
copy the next block into its buffer while the current one transfers, and the blocks are windowed, checked and
converted on the device. The image comes back in pinned host memory from CuPy's pinned pool, which keeps the block
for the next image (`FASTSAR_PINNED=0` returns a plain copy). On the Umbra Panama image the transfers fell
from 0.39 to 0.1 s on an H100 and from 0.67 to 0.2 s on an L4, and with this change alone the whole image from 1.04
to 0.69 s and from 3.86 to 3.41 s. The float16 build takes its reference scale from the first block's peak on the device. In a mosaic
whose range profiles exceed the GPU window, a patch's profiles are gathered on the host into page-locked staging
buffers that the mosaic keeps for all its patches. The range profiles, or their window, go up through two 64 MiB
page-locked blocks; before 0.1.4 they were uploaded with `cupy.asarray`, which first copied them into a pinned block
of their own size (2.3 GB on the 2021 Capella stripmap), page-locked anew by every mosaic. After a mosaic CuPy's
pinned pool is emptied.

## Memory

When device or host memory is short, a former takes a slower path and issues a `fastsar.MemoryWarning`. An image that
needs more than the whole of the host's memory raises a `MemoryError` before any work, and one that needs more than is
free warns: form such a scene in parts ([processing-chain.md](processing-chain.md#a-large-scene-in-parts)).
`former.memory()` reports the requirement in advance, in about 15 µs.

At full speed the phase history stays on the device and the first level runs in groups of 8 children (4 on a TPU). On a
v6e, groups of 4 and 8 formed the 2025 Capella spotlight equally fast, and groups of 2 took 1% longer. On the L4 the
same spotlight took 17.9 s in groups of 8 in development. It took 2% longer in groups of 4 and 44% longer with the
history streamed from host memory. Full speed for it needs 25.4 GB, above the 22.9 GB free on the L4, so the release
forms it in groups of 4 (16.3 s in the 1.0.0 records); the 74,203-pulse 2024 spotlight needs 35.8 GB and runs in groups
of 2. The number of first-level children carried together through the later levels (up to half the free memory) does not
affect speed. Batches of 1, 2 and 4 formed that spotlight within 1% of each other, and a smaller batch is not reported
as a fallback.

The fallbacks are smaller groups or pulse blocks on the CPU, smaller groups on GPU and TPU, and streaming of the
history through the first level on CUDA and on the jax backend (below). On CUDA a later level whose intermediate does not fit is formed over parts
of its children (the same values, quietly), and a later level that runs out of memory for one first-level child
halves the group, with a `MemoryWarning`. A CUDA mosaic keeps a GPU window of the range profiles and cuts the gates in
host memory when a patch's profiles exceed it. Each fallback issues a `MemoryWarning` naming it; warnings issued before formation also give the bytes full speed needs and the bytes free. A size set by
`FASTSAR_CPU_GROUP_GB`, `FASTSAR_CUDA_GROUP`, `FASTSAR_TPU_GROUP` or an explicit `ng` issues none. A TPU that cannot
hold what its program needs raises `MemoryError` with that need: the history's two float32 planes as the first
level lays them out, the plan's arrays, the first and the largest later level's kernel tables and outputs, the image
and up to three upload blocks of each plane in flight (`memory.tpu_need`), so a v6e (32 GB) forms histories of up
to about 23 to 29 GB of planes and a v5e (16 GB) 7.5 to 12.5 GB, by grid (the least at 16,384 pixels). The former
checks
this when it is built, against the device's limit, and raises before it compiles a program or uploads the history;
a history that passes the check but still runs the device out of memory raises the same error during the upload or
the formation. The tpu backend does
not stream; streaming there is planned for 1.1, and until then the cuda or cpu backend forms larger histories. On CUDA, a
first-level child that does not fit through the levels even alone raises `MemoryError` naming the remedies; the jax
backend raises it where one streamed block of pulses and one first-level child do not fit.

<!-- snippet: former -->
```python
import warnings
former = fastsar.ImageFormer(col['ant'], col['fmin'], col['df'], col['S'].shape[1], col['nx'], col['ny'],
                             col['spx'], col['spy'], col['e1'], col['e2'], backend='cuda')
former.memory()     # bytes: {'backend': 'cuda', 'needed': ..., 'available': ..., 'full_speed': True, 'parts': {...}}
warnings.simplefilter('ignore', fastsar.MemoryWarning)   # silence the fallback warnings
```

### The jax backend on a small GPU

The jax former's in-memory program holds the history's planes and, as XLA schedules the pulse blocks of a
first-level child together, about as much again: XLA counts 16.6 GB of temporaries beside the 16.9 GB of float32
planes of an 88,133-pulse Capella spotlight, and 20.7 GB beside the 24.9 GB of a 242,865-pulse one (10.1 and 11.0 GB
at float16). Such a program ran out of memory on a GPU once its buffers took more than about 0.7 of the memory JAX
may use, which is 75% of the GPU unless `XLA_PYTHON_CLIENT_MEM_FRACTION` says otherwise (17.7 GB on an L4).
`former.memory()` gives the model (the planes, 1.1 times them for the child's rotations and one pulse block, within
three quarters of the free memory). Where it does not fit, the jax former streams the history from host memory,
with a `MemoryWarning`, and an in-memory call that runs out of device memory all the same is streamed instead.

The streamed first level takes the history in blocks of pulses about as long as the in-memory program's own pulse
blocks (2^26 samples), scaled as the in-memory path scales them, prepared on all of the host's cores while the
device works on the block before. Every first-level child of a pass rotates and range filters each block, and the
pulse filter runs over the block joined to the last rows of the one before, so no pulse is filtered twice; the
children's outputs then go through the later levels as in memory. As many children go in one pass over the history
as fit: all 64 on the two spotlights below, in about 3.5 GB of device memory. Device memory that runs short halves
the children per pass, then the blocks; `MemoryError` comes only where one child and a block of as many pulses as
the first level decimates by do not fit.

K21's grid (1,024 by 1,024 pixels) on those two Capella spotlights, with JAX held to 24 GB and to 17.7 GB of an RTX
PRO 6000 (the times at the two limits within 8% of each other), second calls, history in memory to the complex
image on the host:

| Spotlight | jax float32 | jax float16 | cuda float32 | cpu (8 threads) |
|---|---|---|---|---|
| C13 2026-01-05, 88,133 pulses, 16.9 GB of planes | 14.0 to 14.2 s | 13.8 s | 1.5 s | 39 s |
| C14 2024-09-24, 242,865 pulses, 24.9 GB of planes | 20.4 to 21.9 s | 19.7 to 21.2 s | 2.7 s | 61 s |

The streamed images lie -63.5 and -63.3 dB (float32) and -61.0 and -60.6 dB (float16) from exact backprojection,
as the in-memory former's did on an 80 GB A100, and -92.7 and -94.2 dB from the cpu former's at float32. The jax
former is the slowest of the GPU backends on this geometry, where every one of 64 first-level children rotates
every sample; cuda's kernels are the ones to use on a GPU. On 20,000 pulses of the first spotlight, which fit, the
in-memory former takes 4.0 s at float32 and 3.2 s at float16, and the streamed one (`FASTSAR_JAX_STREAM=1`) 4.0 s,
for the same image bit for bit (until 0.5.0 the in-memory path checked, windowed and scaled the history on one host
core: 12.7 and 11.9 s). On this GPU the
in-memory program failed from 40,000 pulses of that file on (an illegal address in XLA's program, before 0.5.0's
release as well), and the streamed one formed the whole file.

### The stages after formation on a small GPU

The images that follow formation can be larger than the image formed: the slant image of a spotlight at twice
Nyquist (apodization, and the default SIDD) has 751 million pixels for a March 2025 Capella spotlight (Capella-10,
78,269 pulses, the tasked area at the default aperture), 6 GB as complex64, and resampling to it holds a 3.8 GB
intermediate image beside it. On the cuda backend these stages size their temporary arrays from the device memory
free when they run: resampling and the baseband step work in blocks of lines, apodization in slabs of rows where a
second array of the image's size does not fit, and the remaps that hold temporary arrays in blocks of rows.
`planes.to_slant` and `planes.to_ground` keep their intermediate image on the host when it does not fit beside
the result.

`process_cphd` plans before the first of these stages. From the sizes of the product's images (the image as formed,
the intermediate and the result of each resampling, the detected image) and nine tenths of the free device memory
it decides which of them live on the device; an eighth of that memory is left to the stages' blocks. When they all
fit, the image stays on the device from formation to the file, as on a large GPU. When they do not, the plan
keeps on the host the images whose absence from the device costs the fewest bytes moved, in page-locked memory,
and the stages pass them through the GPU in blocks. The pixels are the same either way (autofocus, which then
runs on the host when the image as formed is one of those kept there, to float32 rounding), and `out['notes']`
names the images kept on the host. A plan that takes more than half of the free memory also returns CuPy's cached
blocks and FFT plans to the device between stages. A line of an image that does not fit on the device alone
raises `MemoryError` with the bytes it takes and the bytes free.

Measured with CuPy's memory pool limited to the memory of a smaller GPU, on the RTX PRO 6000 of the development
machine (second run in a process; the limit also slows formation, which is in the totals; peaks are the pool's
bytes in use after formation, and the driver counted 0.56 GiB more for the process than the pool held):

| Collection, product | Device memory | Total | After formation | Peak in use | Kept on the host |
|---|---|---|---|---|---|
| March 2025 Capella spotlight, default SIDD (429 Mpx) | unlimited | 6.4 s | 1.7 s | 11.0 GiB | nothing |
| | 22 GB | 6.7 s | 1.9 s | 9.8 GiB | nothing |
| | 14 GB | 8.3 s | 1.9 s | 9.6 GiB | nothing |
| | 8 GB | 16.5 s | 6.0 s | 5.9 GiB | the image as formed, the slant resampling's intermediate, the detected slant image |
| the same, apodized SICD (751 Mpx) | unlimited | 9.3 s | 4.6 s | 11.5 GiB | nothing |
| | 22 GB | 9.2 s | 4.5 s | 9.9 GiB | nothing |
| | 14 GB | 11.1 s | 4.6 s | 9.2 GiB | nothing |
| | 8 GB | 19.2 s | 8.5 s | 6.0 GiB | the image as formed, the slant resampling's intermediate |
| January 2025 Capella spotlight (Capella-15), default SIDD (733 Mpx) | 14 GB | 29 s | 10.4 s | 8.6 GiB | the slant resampling's intermediate, the detected slant image |
| | 8 GB | 90 s | 12.0 s | 4.9 GiB | the image as formed, the slant image, the ground projection's intermediate |
| the same, apodized SICD (1,022 Mpx) | 14 GB | 34 s | 13.0 s | 8.5 GiB | the slant resampling's intermediate |
| | 8 GB | 76 s | 10.5 s | 4.8 GiB | the image as formed, the slant image |

Every product under a limit equals the unlimited one pixel for pixel. Passing the whole slant resampling of the
March spotlight through the device took 0.9 s, against 0.2 s on the device and 11 s on 48 CPU threads, so no stage
but autofocus is moved to the CPU for lack of device memory. The January rows were timed while the machine ran
other work.

### The stages after formation on a TPU

On the jax and tpu backends `process_cphd` plans in the same way from the device memory not in use (a TPU v5e has
about 16 GB, a v6e about 31 GB; `FASTSAR_JAX_BLOCK_MB` overrides it). A stage writes an image on the device as
blocks that are joined at the end, so the image is there twice for a moment (2.4 times for a complex one), and an
image that does not fit stays on the host: its blocks are uploaded, and the finished blocks come back as real
arrays. The baseband step, the autofocus estimate and correction, both resamplings, apodization, detection and the
remap all take a host image this way, and a note in `out['notes']` names the images kept on the host. The pixels
are those of a device with room to float32 rounding (the transforms run on other blocks of lines).

A Capella spotlight collection whose slant image at twice Nyquist has 1,155 Mpx (9.2 GB), on a TPU v6e, second
run, with the slant image on the host: the default SIDD (676 Mpx) in 45.5 s (formation 17.7 s, to the slant plane
9.2 s, apodization 3.7 s, detection 1.5 s, to the ground 2.9 s, remap and file 8.4 s), and the apodized SICD in
40.6 s, with 26 GB of the device in use at the peak. The resampling to the slant plane costs about 0.010 s per
megapixel from 35 to 1,155 Mpx.

## Environment variables

The variables of the first table are stable: from 1.0.0 they keep their names and documented values, as the rest
of the public API does ([versioning.md](versioning.md)). They choose the compiler and the kernels, the caches, the
threads and the memory FastSAR may use.

| Variable | Default | Effect |
|---|---|---|
| `CXX` | `g++` on Linux, `clang++` on macOS | CPU kernel compiler |
| `FASTSAR_KERNELS` | unset: the native build where there is a compiler, else the prebuilt kernels | `native`: only the kernels compiled on this machine (a missing compiler or a failed build is an error: no fallback to the prebuilt kernels); `prebuilt`: only the kernels a platform wheel carries. See [CPU kernels](#cpu-kernels-native-and-prebuilt) |
| `FASTSAR_CACHE_DIR` | `$XDG_CACHE_HOME/fastsar`, else `~/.cache/fastsar` | where natively compiled CPU kernels are cached (one shared object per source, compiler, flags and CPU) |
| `XLA_PYTHON_CLIENT_PREALLOCATE` | set to `false` by `import fastsar` unless already set | JAX otherwise reserves 75% of a GPU's memory on first use, which the CUDA kernels and JAX programs then could not share; set it before the import to keep JAX's default |
| `FASTSAR_CPU_FLAGS` (formerly `FFBP_CPU_FLAGS`, no longer read since 1.0.0) | `-O3 -march=native`, with `-mprefer-vector-width=512` on x86-64 (`-O3 -mcpu=native` on macOS); the factorized kernel adds `-funroll-loops`; `backproject`: `-O3 -march=native` | compiler flags; `ExactFormer` always adds `-ffast-math`, at compile time only: the shared objects are linked without it, so loading them leaves the process's floating-point mode alone. Builds are cached per source, compiler, flags and CPU. The prebuilt kernels have fixed flags; with options here other than `-O` and `-m` ones they are not used |
| `FASTSAR_CPU_GROUP_GB` | a quarter of available memory | CPU first-level group budget (GB) |
| `FASTSAR_CUDA_GROUP` | from free memory: 8 at full speed | CUDA first-level children per group |
| `FASTSAR_TPU_GROUP` | from the device's memory: 4 at full speed | TPU first-level children per group |
| `FASTSAR_CUDA_STREAM` | above 50% of free GPU memory | `1` always streams |
| `FASTSAR_MOSAIC_PREFETCH` | `1` (CPU), `4` (GPU, TPU; at most a quarter of the CPU's threads) | worker threads preparing the next patches; `0` prepares them one at a time |
| `FASTSAR_TIMING` | off | `1` times mosaic steps; `patches.report_timing()` returns them |
| `FASTSAR_CUDA_BLOCK_MB` | nine tenths of the free device memory, counting the unused blocks of CuPy's pool | megabytes of device memory the stages after formation count on, on the cuda backend: their blocks take a quarter of it at a time (at most 2048 MB), and `process_cphd` keeps on the host the images of a product that do not fit in it (see [Memory](#the-stages-after-formation-on-a-small-gpu)) |
| `FASTSAR_JAX_CACHE` | `jax` in the kernel cache directory (`FASTSAR_CACHE_DIR`) | the directory of JAX's persistent compilation cache for FastSAR's programs, or `off`; a cache the user configured for JAX is kept (see [Compiled programs](#compiled-programs)) |
| `FASTSAR_JAX_BLOCK_MB` | nine tenths of the device memory not in use, where the device reports it (a TPU; JAX on a CPU does not, and holds every image) | megabytes of JAX's device the stages after formation count on, on the jax and tpu backends: `process_cphd` keeps on the host the images of a product that do not fit (an image written on the device is there twice while its blocks are joined) and passes them through the device in blocks, with a note; a stage's own blocks take a quarter of it, at most 2048 (by default a sixteenth of the device's memory) |

Numeric settings out of range raise `ValueError`.

The tuning switches of the second table are internal: they choose between ways of computing the same image, for
the benchmarks and the tests, and may change or go in any release.

| Variable | Default | Effect |
|---|---|---|
| `FASTSAR_SHARED_PROFILES` | `1` | `0` re-transforms the history per mosaic patch |
| `FASTSAR_WEIGHT_TERMS` | `0` | `1` applies the mosaic window as SVD terms |
| `FASTSAR_WEIGHT_GRAD` | `1` | `0` drops the weight's variation across a final tile |
| `FASTSAR_COMPILE_PATCHES` | `11` (TPU), `3` (JAX) | patch formations one compilation is worth, for the pulse counts a mosaic compiles |
| `FASTSAR_PULSE_SLACK` | `0.04` | relative widening of mosaic range gates and pulse counts so patches share compiled programs |
| `FASTSAR_PINNED` | `1` | `0` returns the cuda image by a plain copy instead of through pinned memory |
| `FASTSAR_RESAMPLE_JAX` | `blocks` on a TPU, `gather` on JAX's other devices | how `resample` interpolates a JAX image on a knot map (`planes.to_slant`, `planes.to_ground`): `gather` reads every tap with an indexed load, as the CPU and CUDA kernels do; `blocks` reads one window per block of output samples as a row of a table and moves the taps by selects, which a TPU does some fifty times faster |
| `FASTSAR_REMAP_JAX` | `count` on a TPU, `histogram` on JAX's other devices | how the order statistics of a JAX image are found (`remap.nrl`, `remap.percentile`): from two histograms, or from counts of the pixels below thresholds; the same statistics either way |
| `FASTSAR_FINAL` | `tc3` | `fp32` keeps the cuda float32 final stage on the CUDA cores instead of three bfloat16 tensor-core passes |

The others the package reads are internal too: switches for the tests, the benchmarks, the wheel builds and
the kernels' launch parameters. `FASTSAR_CPU_BLOCKED` (`1` forces the CPU's pulse
blocks, `0` forbids them), `FASTSAR_JAX_STREAM` (`1` streams the jax former's phase history from host memory
whatever the device's memory), `FASTSAR_PROFILE_WINDOW_ROWS`, `FASTSAR_FIRP` (`smem` or `global`; `FASTSAR_FIRP_GLOBAL`
as before), the cuda launch parameters `FASTSAR_CUDA_PB`, `FASTSAR_CUDA_JT`, `FASTSAR_CUDA_SMEM_KB`,
`FASTSAR_FIRP_SMEM`, `FASTSAR_FINAL_PPS`, `FASTSAR_FINAL_COLB`, `FASTSAR_TC_KERNEL`, `FASTSAR_TC_PPS`,
`FASTSAR_TC_MW`, `FASTSAR_TC_SPEC`, `FASTSAR_TC_NH`, `FASTSAR_UNROLL`, `FASTSAR_POLY_SINCOS`,
`FASTSAR_CUDA_RAWREG`, `FASTSAR_CUDA_DEBUG`, `FASTSAR_BEAM_GATE`, the kernel choices `FASTSAR_IO_KERNEL`,
`FASTSAR_RESAMPLE_KERNEL`, `FASTSAR_REMAP_KERNEL`, `FASTSAR_NITF_MMAP`,
`FASTSAR_PAR_POOL`, `FASTSAR_JAX_PROGRAMS`, `FASTSAR_JAX_PFA_BLOCK_MB`, `FASTSAR_QUICKLOOK_JAX` (`ffbp` forms the
quick look by the factorized former on the jax and tpu backends), `FASTSAR_QUICKLOOK_DISPLAY`,
`FFBP_FORCE_TPU_KERNELS`, `FASTSAR_KERNEL_LEVEL` (one level of the prebuilt kernels: `v2`, `v3` or `v4` on x86-64,
`neon` on Linux ARM, `apple` on macOS; an error if the processor lacks the level), the wheel builds'
`FASTSAR_PREBUILT` and `FASTSAR_PREBUILT_OPENMP`, and `FASTSAR_TEST_MAX_GB` (the default of the tests'
`--max-rss-gb` option).

## CPU kernels: native and prebuilt

The CPU kernels are C++ sources in the package. Each is used as a shared object from one of two places.

**Native build.** Where a C++ compiler is present, a kernel is compiled on first use with `-O3 -march=native` for
the exact processor and cached in `FASTSAR_CACHE_DIR`. Its loops run on the compiler's OpenMP runtime (on macOS,
which has none by default, on `std::thread`).

**Prebuilt.** The wheels for Linux x86-64, Linux 64-bit ARM and macOS on Apple silicon carry every kernel
compiled ahead of time, on x86-64 at three levels: `x86-64-v2` (SSE4.2), `x86-64-v3` (AVX2 and FMA: Intel Haswell
and AMD Excavator onward) and `x86-64-v4` (AVX-512 F, BW, CD, DQ and VL with 512-bit vectors: Intel Skylake-X and
later servers, Ice Lake to Rocket Lake, AMD Zen 4 onward). On ARM there is one level each (`armv8-a` with NEON;
Apple silicon). The best level the processor runs is chosen from the flags in `/proc/cpuinfo` (`sysctl` on macOS),
and an object is used only if the hash recorded for it equals that of the source and flags the library asks
for. The prebuilt objects have no OpenMP runtime and need only the C library (the Linux x86-64 wheel is tagged
manylinux_2_24): their loops run on threads that the object keeps between calls. `OMP_NUM_THREADS` sets their number (default: the
CPUs the process may run on); the other OpenMP variables do not apply to them.

With `FASTSAR_KERNELS` unset, a native build is used where there is a compiler (or a cached native object), and
the prebuilt object otherwise, or when the native build fails; a failed build leaves a note next to the cache
entry so that it is not attempted by every later process. If there is neither a compiler nor a prebuilt object
(an installation from the source distribution on a machine without a compiler, or `FASTSAR_CPU_FLAGS` with options
other than `-O` and `-m` ones), the first CPU image raises an error that says so.

`FASTSAR_KERNELS=native` asks for the native build alone: without a compiler, or when the build fails, the first
CPU image raises the build's error instead of loading a prebuilt object, so that a timing or a test of the native
build cannot run on other kernels unnoticed. `FASTSAR_KERNELS=prebuilt` likewise never compiles.

`python -m fastsar.doctor` reports which kernels are in use ("native build" or "prebuilt (x86-64-v3)"), and
`python -m fastsar.doctor --json` gives the same for each family of kernels.

On a 24-core AMD Ryzen Threadripper PRO 7965WX (Zen 4, AVX-512), best of three, native build against the prebuilt
levels (seconds; the factorized former at 4096 by 4096 pixels from 6482 pulses of 6482 samples, polar format at
1024 by 1024 from the same history, the resampler at 8000 by 8000, exact backprojection at 1024 by 1024):

| | native build | `x86-64-v4` | `x86-64-v3` | `x86-64-v2` |
|---|---|---|---|---|
| factorized former | 1.23 | 1.27 | 4.81 | 7.11 |
| polar format | 0.82 | 0.80 | 0.80 | 0.81 |
| exact backprojection | 1.41 | 1.39 | 1.39 | 1.73 |
| resampler | 1.20 | 1.21 | 1.23 | 1.24 |

The factorized kernel is written for 16-float vectors, which is why it alone depends strongly on AVX-512; the
other kernels spend their time in loops that every level vectorizes or in the FFTs of SciPy. On this processor the
prebuilt `x86-64-v4` kernels are within 4% of the native build (the run-to-run spread is of that size). A native
build for an AVX2 processor is no faster than the prebuilt `x86-64-v3` kernel: compiled with `-march=znver3` and
with `-march=haswell` and run on the same machine, the factorized former takes 4.90 and 5.66 s.

## Kernel times and stage profile

On the c4d-highmem-16 the float32 Panama image takes 219 s as a single JAX program (`backend='jax'`) and 11.0 s
with the C++ kernels. On the accelerators, in development and on the device, the JAX program took 4.6, 9.3 and
13.7 s (v6e, v5e, L4) and the kernels 2.4, 4.6 and 3.5 s. In the profiled builds every kernel stage ran within 1.0
to 2.5 times a lower bound set by its limiting hardware unit, measured by microbenchmarks on the same device.

![Time per first-level tile of each stage by implementation form on the TPU v6e and the L4](images/profile.png)

*Time per first-level tile of each stage (phase ramps, rotation, decimation in range and in pulses) by form, on the
v6e (single-pass) and the L4 (float32 data, TF32 tensor-core matrix products), in the JAX program.*

Run scripts and records: [sar-accel-study](https://github.com/saulpingerman/sar-accel-study).

## ARM and Apple silicon

The factorized kernel's vectors are four lanes on ARM (NEON) and sixteen on x86, and the final tile stage is
templated on the vectors per table row; the exact kernel evaluates its sines by vectorizable polynomials on every
target (faster than glibc's vector library on x86, and the only vector option on macOS and ARM). On the synthetic collection of `oss/bench_cpu_synth.py` in sar-accel-study (5,794 pulses by
5,794 samples at 0.5 m, a 4096 by 4096 image at 0.4 m; best of two warm calls). These times were measured at
0.1.2 and have not been measured since; the Metal backend is experimental ([platforms.md](platforms.md)):

| machine | threads | factorized float32 | exact 1024 by 1024 |
|---|---|---|---|
| Threadripper PRO 7965WX (Zen 4, AVX-512) | 8 | 2.7 s (T=32) | 2.7 s |
| MacBook Air M2 (4 performance and 4 efficiency cores) | 8 | 3.7 s (T=16), 4.4 s (T=32) | 3.5 s |
| MacBook Air M2, GPU through Metal (`ExactFormer` only) | | | 1.4 s |

The automatic tile choice takes 16 pixels on ARM. macOS builds the kernels with Apple's clang, `-fopenmp-simd` and
`-mcpu=native`, with the parallel loops on `std::thread` (no OpenMP runtime, see `fastsar/par.hpp`).

On the Umbra Panama collection (15,186 pulses by 14,399 samples, 12,207 by 8,808 pixels) a c4a-highmem-16
(Google Axion, Neoverse V2, 16 cores) forms the factorized float32 image in 20.3 s with these kernels, from 43.7 s
with the 16-lane vectors of 0.1.1 (the c4d-highmem-16 of record: 11.0 s). Record: `results/fastsar/logs/arm2` in
sar-accel-study.

## Exact backprojection

`ExactFormer` on the Umbra Panama collection (12,207 by 8,808 pixels, 15,186 pulses), host memory to host memory,
warm former, against the float64 reference (release 1.0.0 records; 0.1.4's GPU times in brackets):

| Device | Cubic, `upsample=8` (default) | Linear, `upsample=8` |
|---|---|---|
| L4 (g2-standard-4) | 16.9 s (23.9 s), -67.4 dB | 10.8 s (19.4 s), -56.8 dB |
| A100 80GB (a2-ultragpu-1g) | 8.28 s (9.3 s), -67.4 dB | 5.17 s (6.9 s), -56.8 dB |
| H100 80GB (a3-highgpu-1g) | 4.53 s (5.3 s), -67.4 dB | 2.91 s (4.2 s), -56.8 dB |
| c4d-highmem-16 | 367 s, -67.4 dB | 226 s, -56.9 dB |

At 0.1.7 the cuda former keeps its cropped range profiles in float16 for linear interpolation on grids of 2^25 pixels
or more (`profiles='auto'`; float32 below, and for cubic), which took the L4's linear time from 12.1 to 10.9 s at -56.8
against -56.9 dB; the cubic path is unchanged. The exact images of the 1.0.0 records are bitwise those of every release
since 0.3.0, at 0.98 to 1.01 times 0.5.0's times. The exact kernels did not change between 0.1.5 and 0.1.6; the two L4
instances of the 0.1.6 records ran them 3 to 6% slower than the 0.1.5 record instance (16.3 s cubic, 11.7 s linear).
The 0.1.5 images are bitwise those of 0.1.4 on all three GPUs and the three Umbra scenes. Two changes made the
difference: the CUDA kernel's thread blocks take their tiles along the grid axis closer to constant range, so that the
blocks resident together read the same range bins from the L2 cache instead of the image's whole range window, and the
image comes back through pinned memory (0.25 s or more for the 860 MB image through pageable memory). Records:
`results/release_1_0_0` of sar-accel-study (made by `cloud/r100/queue_gpu_v100.sh`).

The cubic error is the reference's own: against a float64 backprojection oversampled 64 times, the reference is
-67.3 to -68.8 dB on the lock, port and ship regions and the cubic image -77.5 to -81.7 dB (the float32 factorized
images -57 to -63 dB). Cubic at 4 times, the default before 0.1.1, reaches -59.8 to -69.6 dB against that truth. The CUDA kernel runs at about 100
billion pixel-pulse pairs per second on the L4 (cubic, 17.1 s); in development (0.1.1) it ran at 86% of the L1 cache's throughput for its
data-dependent reads (Nsight Compute), and staging the profiles in shared memory or reading sample
pairs as 16-byte words did not make it faster (the latter again in 0.1.5). The C++ kernel runs at about 4.5 billion per second on the
c4d-highmem-16, limited by its vector gathers.

Exact backprojection costs pulses times pixels, factorized backprojection about pixels times the logarithm of the
pulse count plus a fixed cost of reading the history. On square grids at the center of the Panama scene (all 15,186
pulses, warm formers; measured with a release candidate of 0.1.1) on an L4 (g2-standard-4), exact backprojection with cubic interpolation at 8 times took 0.78, 1.29, 3.85
and 14.9 s at 1024, 2048, 4096 and 8192 pixels on a side, against 1.00, 0.96, 1.42 and 2.63 s for `ImageFormer`:
the two meet between 1024 and 2048 pixels on a side. On the c4d-highmem-16 factorized backprojection was faster at every size (7.5 against
2.6 s at 1024 pixels, 269 against 7.2 s at 8192; the CPU's exact kernel has since become faster, 433 s to 363 s on
the full Panama image). On the three Panama regions exact backprojection is 19 to 21 dB more
accurate against the 64 times truth. Records: `results/fastsar/crossover` in sar-accel-study.

## Omega-k and RDA

`stripmap.omegak` and `stripmap.rda` on the T-RS timing problem (a straight-track Capella-like stripmap: 9.65 GHz,
200 MHz sampled at 256 MHz, PRF 10,124 Hz, 644 km, Hann over the processed band, random range-compressed echoes, the
full grid of P by N pixels), host memory to host memory, the minimum of three calls after one that compiles and
warms up (FastSAR 0.5.0: one call after it), on a workstation: 8 cores of an AMD EPYC (`taskset`, a machine shared
with other jobs at a load of 35 to 42) and an RTX PRO 6000 Blackwell Max-Q at a fifth of its memory (the JAX and
CuPy limits, beside other jobs). 0.5.0 computed the phases and interpolation positions in NumPy on the host and ran
the transforms in JAX on its default device; since 1.0 everything but one-axis factors runs where the transforms do.

CPU:

| P x N | 0.5.0, JAX on the CPU | `cpu` | `jax` on the CPU |
|---|---|---|---|
| omega-k 16384 x 512 | 23.1 | 0.37 | 1.32 |
| omega-k 16384 x 2048 | 85.6 | 1.60 | 4.82 |
| omega-k 16384 x 4096 | 145.3 | 3.53 | 9.00 |
| RDA 16384 x 512 | 12.0 | 0.35 | 0.75 |
| RDA 16384 x 2048 | 35.6 | 1.13 | 4.62 |
| RDA 16384 x 4096 | 69.0 | 2.45 | 6.55 |

GPU:

| P x N | 0.5.0, JAX on the GPU | `cuda` | `jax` on the GPU |
|---|---|---|---|
| omega-k 16384 x 512 | 7.82 | 0.087 | 0.079 |
| omega-k 16384 x 2048 | 34.3 | 0.193 | 0.292 |
| omega-k 16384 x 4096 | 60.6 | 0.382 | 0.720 |
| RDA 16384 x 512 | 3.92 | 0.047 | 0.078 |
| RDA 16384 x 2048 | 18.3 | 0.211 | 0.370 |
| RDA 16384 x 4096 | 32.2 | 0.380 | 0.681 |

On the six devices of the release records, 16384 by 4096 samples of the same problem, the minimum of three calls after
the first:

| | c4d-highmem-16 (`cpu`) | L4 (`cuda`) | A100 (`cuda`) | H100 (`cuda`) | TPU v5e (`tpu`) | TPU v6e (`tpu`) |
|---|---|---|---|---|---|---|
| omega-k | 1.26 | 0.64 | 0.37 | 0.21 | 1.16 | 0.58 |
| RDA | 1.00 | 0.58 | 0.36 | 0.21 | 0.81 | 0.40 |

Seconds. A first call takes up to 1.9 s longer on the CPU and the GPUs and 35 to 85 s longer on the TPUs, which compile
the program. The `cpu` backend runs scipy.fft on the process's cores and C++ kernels with OpenMP for the filters, the
Stolt and RCMC interpolations (16-tap Kaiser-windowed sinc) and the azimuth compression; rows outside the processed
band are skipped. `cuda` runs the same element math as CUDA kernels through CuPy, with cuFFT. The JAX program on a GPU
evaluates the two-axis phase remainders in float32 with exact phase ramps, as on a TPU (precision.md). At 16384 by 4096
the `cpu` and `cuda` backends peak at 2.5 GB of host memory (0.5.0: 18.6 and 15.2 GB for omega-k, 10.4 and 8.1 GB for
RDA, on the CPU and the GPU). `tests/test_stripmap.py` guards the speed: on 4096 by 1024 samples omega-k takes 3.5 to
4.6 times and RDA 3.0 to 3.2 times a 2-D FFT of the array padded to twice its columns, with the same threads (0.5.0:
about 250 times).

`focus_orbit` with one velocity per block costs more than one pass, since each block reads its guard, its range
migration and tapers beyond its own columns: on the 2021-12-29 Capella stripmap (13,000 pulses by 6,860 samples,
119 blocks of 58 columns) omega-k took 14.7 s and RDA 6.5 s on 8 cores, one pass 4.5 and 3.0 s.

## Quick look

`fastsar.quicklook` ([processing-chain.md](processing-chain.md#quick-look)) from the file to the PNG, with polar
format's displacement corrected, as the second call of a process with the file in the page cache: on an AMD Ryzen
Threadripper PRO 7965WX held to 16 threads (a 16-CPU quota and `OMP_NUM_THREADS=16`), and with `backend='cuda'` on
an RTX PRO 6000 that another job kept at full load. Seconds on the CPU and on the GPU, and the megabytes of samples
read:

| Collection | `resolution='full'` | `size=4096` | `size=2048` | `size=1024` |
|---|---|---|---|---|
| Capella spotlight, 9.13 GB (78,269 pulses of 29,162 samples) | 13,216 by 13,216 pixels of 0.38 m: 7.4 / 1.66 s, 4,676 MB | 0.48 / 0.18 s, 449 MB | 0.15 / 0.07 s, 112 MB | 0.05 / 0.05 s, 28 MB |
| Umbra spotlight, 8.73 GB (9,038 pulses of 120,736 samples) | 5,822 by 5,822 pixels of 0.86 m: 2.2 / 0.99 s, 8,518 MB | 1.09 / 0.49 s, 4,221 MB | 0.29 / 0.15 s, 1,055 MB | 0.09 / 0.07 s, 264 MB |
| Capella spotlight at 84 degrees of grazing, 10.90 GB (212,858 pulses of 12,802 samples) | 1,710 by 1,710 pixels of 2.93 m: 0.13 / 0.08 s, 197 MB | as full | as full | 0.06 / 0.06 s, 71 MB |

The full picture is the whole tasked scene, 5 km square, at the finest resolution the collection holds on both
ground axes. `form_cphd` takes 30.9 s, 365 s and 43.5 s on the three files. The first call of a process takes 0.1
to 0.2 s longer on the CPU (the kernels are loaded and the thread pools started) and 0.7 s longer on the GPU (CuPy,
the context, the kernels and the transforms' plans). The read is not a cold one: the machine is shared and its page
cache was not dropped; the megabytes are what the process asks the file for, with `pread`, a block of pulses per
thread. The time of the largest CPU pictures followed the machine's free memory over the runs (5.8 to 10.5 s for
the first row's).

Stages of the full pictures, seconds (CPU, then GPU):

| Stage | Capella, 175 megapixels | Umbra, 34 megapixels |
|---|---|---|
| plan and read | 0.92 / 0.44 | 0.45 / 0.45 |
| reference phase | 0.16 / on the device | 0.14 / on the device |
| range (weights, gate, resampling; the upload on the GPU) | 5.6 / 0.43 | 0.99 / 0.36 |
| azimuth (gate, resampling) | 0.92 / 0.16 | 0.25 / 0.03 |
| transforms | 0.78 / 0.05 | 0.34 / 0.01 |
| read at the apparent positions | 0.83 / 0.13 | 0.15 / 0.03 |
| remap and layout | 0.75 / 0.06 | 0.14 / 0.02 |
| PNG | 0.41 / 0.39 | 0.08 / 0.08 |

On the GPU the device's own time goes to the upload of the history (30 to 40% of the steps when each is brought
to completion alone), the range transforms (20 to 24%), the range resampling and the range gate (about 10% each)
and the azimuth and image transforms (7 to 11% each); `tests/bench_quicklook.py` prints these shares on another
machine. A device with less memory to give forms the same pictures in smaller blocks, and keeps on the host the
arrays that do not fit: held to 21.6 GB (a 24 GB device) both collections form wholly on the device at the times
above; held to 6 GB the 175 megapixel picture keeps the range stage's output and the raster's range transform on
the host and takes about ten times as long.

On an NVIDIA L4 (g2-standard-32, 32 vCPUs of a Cascade Lake host) a quick look at a size the process has not formed
before costs little more than a later one at that size: 0.075 against 0.037 s at 1024 pixels of the first Capella
collection, 0.080 against 0.075 s at 2048, 0.22 against 0.21 s at 4096, where the first call at each new size used to
take 0.3 to 0.4 s more. That time went to cuFFT, which compiles a transform when the first plan of its length is
made unless the library ships it compiled; the GPU path now takes only lengths that cuFFT either ships or compiles
once for good, which the driver keeps in `~/.nv/ComputeCache`
([algorithms.md](algorithms.md#polar-format)). Those are about 26 lengths; a machine whose cache holds none of them
pays 25 to 160 ms for each when it first needs it, about 1.5 s in all, and later processes find them there.

`backend='auto'` takes the path that ends the quick look soonest, by a model of each path's seconds from the
work of the cut (the `quick.AUTO_HOST_*` and `quick.AUTO_CUDA_*` constants, or on an A100, H100 or L4 the constants
measured on that GPU's cloud machine, `quick.AUTO_BY_GPU`, below). The model counts the cut's pulses by its
samples, and for a time-of-arrival file also the samples of the cut's whole vectors, which its read converts and
transforms however little of the band the cut keeps. A process that has not started the GPU also pays the
device's start. On the workstation below that is 0.37 s beyond a first look on the host where CuPy is not yet
imported (its import 0.10 s, the driver 0.06 s, the context 0.11 s, the kernels and the cuFFT library 0.02 s, the
first pinned buffers and reads), and 0.27 s where it is. Once the quick look's CUDA stages have run, the start is
paid.

The model was fitted on a workstation (an RTX PRO 6000 Blackwell beside 8 threads of a Threadripper PRO 7965WX,
files in the page cache). The data were fresh processes of three calls each, on cuts of 1.1e5 to 4.5e8 samples of
a Capella spotlight, as an FX file and with 10,000 of its pulses rewritten as TOA. Seconds from the file to the
picture, host / GPU:

| Cut | First look of a process | Later look |
|---|---|---|
| FX, 7.0e6 samples (1,024 pixels) | 0.20 / 0.48 | 0.11 / 0.03 |
| FX, 2.8e7 samples (2,048 pixels) | 0.40 / 0.51 | 0.31 / 0.04 |
| FX, 7.3e7 samples (3,304 pixels) | 0.81 / 0.54 | 0.67 / 0.07 |
| TOA, 5.7e7 samples of whole vectors (512 pixels) | 0.26 / 0.54 | 0.14 / 0.04 |
| TOA, 1.1e8 samples of whole vectors (1,024 pixels) | 0.37 / 0.55 | 0.27 / 0.06 |
| TOA, 2.3e8 samples of whole vectors (2,048 pixels) | 0.70 / 0.62 | 0.59 / 0.11 |

Over the 14 cuts, each as a first look with CuPy imported or not and as a later one, the model took the faster path
all 42 times. The rule of 0.5.0 took the slower one 6 times, up to 0.36 s slower. That rule was the GPU from 5e5
samples, and from 1e8 before the process had started it. Its worst case was the FX cut of 7.3e7 samples as a first
look with CuPy already imported: 0.81 s on the host against 0.45 s on the GPU. On the workstation a first look
goes to the GPU from about 4.4e7 samples of an FX cut (3.2e7 with CuPy imported). A TOA cut goes earlier: its whole
vectors cost 1.5 ns a sample on the host and 0.3 ns on the GPU. A started GPU takes every cut; it was as fast as the
host or faster from the smallest.

Each quick look goes where the model has it end sooner, by itself. A look that the host forms faster than the GPU with
its start stays on the host, and so does every later look of the same cut while the GPU has not started: a process
that makes many such looks pays up to the difference on each, where starting the GPU would have paid once. A cut that
the host forms slower than the GPU by more than the start goes to the GPU at once, and a process that has started the
GPU takes it for every cut it forms faster. 0.5.0 kept a
process's looks on the host below 1e8 samples until the GPU had started. This was the known issue of 0.5.0: on the
host of an L4 instance, 1,024-pixel quick looks of 10,000-pulse cuts of two Capella spotlights rewritten as TOA took
0.24 to 0.26 s against 0.09 s on the GPU, at the second call as at the first.

The same cuts were measured in the same way on the cloud machines of the release records, and there the
workstation's constants took the slower path in 5 of 162 cases. A cloud machine's host is not the workstation's. The
H100 machine (a3-highgpu-1g) has 26 vCPUs, which the workstation's model counts as 8, so it sent the first look of
a 2,048-pixel TOA cut to the GPU: 0.73 s against 0.59 s on the host. The L4 machine (g2-standard-4) has a host
about 4 times slower a thread than the model's, and 4 of its 41 cases stayed on the host where the GPU was faster
by 0.07 to 0.71 s. Each of these GPUs now has the constants fitted on its own machine, as the workstation's were.
The class comes from the GPU model the NVIDIA driver names in `/proc/driver/nvidia/gpus/*/information`, read once
a process without importing CuPy. A machine without that file, with another GPU, or with GPUs of two classes keeps
the workstation's. Per class, the host's and the GPU's base, then nanoseconds per sample of the cut and per sample of
the whole TOA vectors, and the start without and with CuPy imported:

| Class (machine of the fit) | Threads of the fit (most) | Host | GPU | Start |
|---|---|---|---|---|
| any other (the workstation) | 8 (8) | 0.046 s, 8.4, 1.46 | 0.030 s, 0.35, 0.31 | 0.37, 0.27 s |
| A100 (a2-ultragpu-1g) | 12 (12) | 0.048 s, 19.1, 2.64 | 0.047 s, 0.55, 0.59 | 0.67, 0.48 s |
| H100 (a3-highgpu-1g) | 26 (26) | 0.050 s, 6.5, 0.99 | 0.029 s, 0.29, 0.27 | 0.46, 0.34 s |
| L4 (g2-standard-4 and g2-standard-32) | 4 (32) | 0.054 s, 53.1, 5.86 | 0.051 s, 1.31, 0.72 | 0.52, 0.31 s |

With its own constants each machine took the faster path in every case: the workstation 42 of 42, the A100's 41 of
41, the H100's 40 of 40, and the L4's 41 of 41 at 4 vCPUs and 40 of 40 at 32. The A100 machine and the L4's of 32
vCPUs were right with the workstation's constants too. The H100 class covers the PCIe and NVL cards, which were
not measured; the H100 machine's choices stay the same with its GPU's terms up to 2.5 times those fitted, since the
host's terms are far larger.

The model can still take the slower path. It counts a cut's samples and not the picture's pixels, and the resampling
and the display take longer for a larger picture of the same samples. On the L4's machine of 32 vCPUs a cut of 7.3e7
samples took the host 0.71 s in a later look as a picture of 3,304 pixels a side, and 0.95 s as one of 4,096. With a
start of 0.65 s, the 4-vCPU machine's own, the model kept the first look at that second cut on the host, 1.16 s
against 0.91 s on the GPU, and the first look at a cut of 7.5e7 samples of another collection, 1.11 s against 0.89 s.
The L4's start is now the median over the cuts of both machines, 0.52 s, which gives the GPU both looks.

The host's terms scale from the threads of the fit to the quick look's workers w: the cut's samples as
(threads / w)^p, the whole TOA vectors as (threads / w)^q, with w taken as the most threads measured on the class
above that. The model is not extrapolated to more threads, so on a larger host it takes the GPU a little early. On
the workstation p = q = 0.6, measured between 4 and 8 threads. The L4's host terms were fitted on its machines of 4
and 32 vCPUs at once: p = 0.86 for the stages and q = 0.53 for the read of the whole vectors, which gains less from
more cores. Scaled as at 4 vCPUs, the host of 32 would have looked about 6 times too slow, and the model would have
sent 6 of its 40 cases to the GPU where the host was faster. The A100 and H100 machines were measured at one count
of threads each; below it their hosts take the L4 machines' powers. The start depends on the machine's host, disk
and driver: 0.37 to 0.67 s on these machines.

`looks` costs its count: n by n looks read n by n times the samples and form as many images.

### Polar format by stages

`form_image(algorithm='pfa')` on the `cpu` and `cuda` backends runs the same stages
([algorithms.md](algorithms.md#polar-format)). On full-resolution slant grids along the line of sight, with the
history in memory, seconds to the complex image on the host for the stages on the CPU, on the GPU, and for 0.3.0's JAX
program on the CPU (`FASTSAR_PFA_PROGRAM=jax` through 0.5; removed in 1.0.0), all second calls on the machine above:

| History and grid | Stages, CPU | Stages, GPU | JAX program |
|---|---|---|---|
| Panama, 15,186 by 14,399 to 12,207 by 8,808 pixels | 1.16 | 0.28 | 9.6 |
| Umbra, 9,035 by 117,843 to 5,118 by 5,820 | 1.09 | 0.58 | 22.5 |
| Capella, 40,087 by 29,162 to 19,092 by 13,216 | 4.2 to 4.9 | 1.85 | 44 to 49 |
| Capella at 84 degrees, 3,843 by 12,802 to 1,728 by 1,708 | 0.08 | 0.06 | 1.03 |

The program resamples the pulses to an even spacing (16 indexed loads of the whole history), gates and resamples
each axis on transforms of the history's own length (14,399 samples and 15,186 pulses on Panama, neither a fast
length, the second along the columns), and runs them single-threaded through XLA. The stages gate each axis to the
scene before they resample it, so the arrays shrink as they go; every transform has a fast length and runs along
rows on all cores; no pulse is resampled twice; the weights come from tables.

The two images agree, at one scale, and the stages are the closer to exact backprojection over the whole image
(one complex gain fitted to each image; the exact image on a lattice of every pixel, or every second, fourth or
sixth pixel of the larger grids):

| Grid | Stages against the program, rms and peak | Stages against exact | Program against exact |
|---|---|---|---|
| Panama | -32.6 dB, -43.0 dB | -33.7 dB | -32.1 dB |
| Umbra | -33.7 dB, -34.9 dB | -39.6 dB | -33.2 dB |
| Capella | -19.0 dB, -24.9 dB (amplitudes -45.7 dB) | -19.5 dB | -18.6 dB |
| Capella at 84 degrees | -35.8 dB, -45.8 dB | -44.0 dB | -35.3 dB |

By fifths of the image the stages are level with the program at the corners, where both show polar format's own
defocus (Panama -26 dB, the 252 megapixel Capella grid -13 dB), and 3 to 9 dB closer at the center. The complex
difference on the Capella grid is a smooth phase: the stages take the apparent position as the weighted
least-squares line of the range history, which leaves no mean phase, and the program takes its expansion at
mid-aperture.

### Polar format with subimages

`pfa_subimages` runs the stages once per tile ([algorithms.md](algorithms.md#subimages-curvature-correction)), so
its time grows with the tiles. Each tile's range stage reads the whole history, its azimuth stage its own range
wavenumbers, and its transforms and read its own window, the part and 128 pixels on each side. The `cpu` and `cuda`
backends make the range profiles of the history once, and each tile gates them at its own offset: that takes the
weighting and the transform of the history out of the tiles, and on the CPU halves the range stage of 5 by 3 tiles
on Panama (6.6 to 3.5 s). The `jax` and `tpu` backends keep the history on the device and form each tile's range
stage from it.

Panama, 15,186 pulses of 14,399 samples to 12,207 by 8,808 pixels, and the squinted Umbra spotlight over North
Dakota of [precision.md](precision.md#polar-format-with-subimages), 9,041 pulses of 117,843 samples to 10,362 by
5,822 pixels, from the history in memory to the complex image on the host, on a workstation whose CPU (an AMD
Threadripper PRO 7965WX, 8 of its threads) and GPU (an NVIDIA RTX PRO 6000 Blackwell Max-Q) other jobs shared. Panama's
`cpu` and `cuda` times come from one process per device that called each configuration in turn, three or four
rounds, the shortest of the rounds after the first; the others are the shortest of two or three later calls:

| Configuration | Panama, CPU (s) | Panama, `cuda` (s) | Panama, `jax` (s) | North Dakota, CPU / `cuda` / `jax` (s) |
|---|---|---|---|---|
| One picture, 0.5.0's default | 3.24 | 0.17 | | 3.67 / 0.39 / |
| One picture, the default | 3.30 | 0.20 | 1.45 | 4.00 / 0.53 / 1.62 |
| One picture, `pfa_read='kaiser'` | | 0.29 | | |
| 3 by 3 tiles | | 0.51 | | |
| 4 by 3 tiles | | 0.47 | | |
| `'auto'` (Panama 5 by 3, North Dakota 5 by 2) | 8.69 | 0.51 | 2.89 | 22.8 / 1.00 / 3.25 |
| Factorized backprojection, float32 | 21.1 | 0.68 | | / 2.25 / |

(The rows of the Kaiser read, 3 by 3 and 4 by 3 come from an earlier run of the same kind, in which the default
took 0.21 s, `'auto'` 0.58 s and factorized backprojection 0.73 s.) On the GPU the tiles of `'auto'` take 0.75 of
the time of factorized backprojection on Panama (0.51 against 0.68 s, at -54.7 against -60.0 dB) and 0.44 of it on
North Dakota (1.0 against 2.25 s), and on 8 CPU threads 0.41 of it on Panama. The default's widened raster and
fitted polynomial cost 0.03 to 0.14 s on the GPU and 0.06 to 0.33 s on the CPU. Of Panama's 5 by 3 call on the GPU,
0.14 s go to the range stage (the call takes 0.63 s where each tile weights and transforms the history itself), 0.12
to 0.16 s to the tiles' geometry on the host, 0.09 to 0.14 s to putting the history and the shared profiles on the
device, 0.04 s to the azimuth stage, 0.03 s to the range transform and 0.05 s to the read. Each tile fits its
displacement polynomial to apparent positions formed by a matrix product (8 ms a tile; 22 ms by distances, which took
0.43 s of a call of 0.98 s in an earlier run). On the `jax` backend, the program a TPU runs, the tiles take twice as
long as the single picture on both collections; in an earlier run of Panama's 5 by 3 tiles (5.8 s), 2.7 s went to
the range stage, which runs once per tile over the whole history, 1.4 s to the read and 0.56 s to bringing the tiles
to the host and blending them. The first call compiles for 13 s, once for all the tiles, which have one size. On
North Dakota the `cpu` backend's tiles weight and transform the history themselves: its range profiles (8.6 GB)
would take more than a quarter of the memory the process had.

On the release checks' smaller grids `'auto'` forms one tile, whose window is 256 pixels wider than the grid along
each axis ([precision.md](precision.md#polar-format-with-subimages) gives why and what it gains). Against the same
tile formed on the grid alone, the median of three warm calls interleaved with it, on 12 CPU threads of the same
workstation and on its GPU: North Dakota's 1,024 pixels from 9,044 pulses of 120,736 samples, 1.13 against 1.09 s
and 0.59 against 0.54 s; the Myra Umbra spotlight's 1,024 pixels from 9,127 by 9,375, 0.175 against 0.152 s and
0.072 against 0.063 s; a Capella spotlight's 2,048 pixels from 43,485 by 29,162, 1.14 against 1.08 s and 0.63
against 0.61 s; another's from 39,143 by 12,802, 0.64 against 0.57 s and 0.31 against 0.28 s. The choice of the
layout takes the residual at 32 points along each part's edges: 0.10 s on Panama, 0.04 s on North Dakota's tasked
grid and 0.01 s on these.

On the six devices of the release records, `'auto'` (5 by 3 tiles on Panama) against the single picture and factorized
backprojection in float32 (three-pass on the TPUs), warm, seconds per image, with the cost of the tiled images back to
back:

| Device | Panama: one picture | Panama: `'auto'` | Panama: factorized | Melbourne: `'auto'` | Iowa: `'auto'` | Dollars per 1000 (Panama, Melbourne, Iowa) |
|---|---|---|---|---|---|---|
| L4 | 0.79 | 2.40 | 2.87 | 2.23 | 1.21 | 0.47, 0.43, 0.24 |
| A100 | 0.36 | 1.07 | 1.17 | 0.97 | 0.57 | 1.44, 1.26, 0.81 |
| H100 | 0.18 | 0.54 | 0.60 | 0.50 | 0.28 | 1.61, 1.43, 0.87 |
| c4d-highmem-16 | 1.92 | 5.15 | 10.99 | 4.57 | 2.70 | 1.38, 1.22, 0.72 |
| TPU v5e | 2.25 | 6.64 | 4.41 | 4.80 | 3.28 | 2.22, 1.61, 1.10 |
| TPU v6e | 1.48 | 4.56 | 2.44 | 3.52 | 2.13 | 3.44, 2.67, 1.62 |

The errors, after one gain fitted to each image, are -54.8 to -54.7 dB on Panama, -54.5 to -54.3 dB on Melbourne and
-54.4 to -54.3 dB on Iowa, and the 0.1-percentile coherence with the reference is above 0.9997. The tiles take 1.8 to
3.1 times as long as one picture, and against factorized backprojection 0.64 to 0.91 of its time on the GPUs and 0.39
to 0.47 on the CPU. On the TPUs they take 1.03 to 1.9 times factorized backprojection's time, so that the default
former is both the faster and the more accurate there: the tiles run as on the `jax` backend, with the TPU's transform
lengths, and each tile repeats the range stage over the whole history (0.28 s of the single picture's 1.5 s on a v6e,
[On a TPU](#on-a-tpu)). A TPU's first tiled image takes 20 to 36 s, mostly compilation.

### On a TPU

Polar format's stages for a JAX device are built from blocks measured on a TPU
v6e (one chip, 44 host vCPUs) by `tests/bench_tpu_blocks.py`, at 12,288 by 9,216 (113 million values):

| Block | Seconds |
|---|---|
| 2-D transform, complex64 / as two float32 planes | 0.040 / 0.031 |
| One resampling pass (16 taps): an indexed load per tap | 119 |
| The same by window rows and selects (the JAX resampler's blocks) | 0.61 |
| The same by window rows and a product of each block of 32 outputs with its weights | 0.19 |
| The same by a chirp-z transform / by one dense matrix for all rows | 0.38 / 0.047 |
| The final read as two passes: indexed loads / window rows and products | 167 / 0.68 |
| History to the device (906 MB), complex64 / two planes | 0.066 / 0.049 |
| Picture to the host: uint8 / float32 / complex as two planes / complex64 | 0.016 / 0.036 / 0.071 / 4.8 |

A transform is fast only at lengths whose odd part is small: 128 rows of 21,600, 24,576, 31,104 or 32,768
samples take 1 ms, of 29,160, 29,400 or 30,000 samples 67 ms; the stages take a power of two times an odd part
up to 243 there. A matrix product needs `Precision.HIGHEST` (the default leaves an error of 2e-3). A complex array
crosses to the host 68 times slower than its two planes.

The stages therefore read by window rows and products, transform as two float32 planes, and make the read at
the apparent positions two passes, along the padded image's rows and then along its columns, with the positions
formed on the device as the pixel's index plus the displacement polynomial in float32. The arrays that fit stay on
the device from the upload of the history (its own bytes, as pairs of float32) to the download of the image (two
planes); the others stay on the host and cross in blocks, with a note.

| Image, from the history in memory to the complex image on the host | v6e, s | v5e, s | Host's cores, s |
|---|---|---|---|
| Panama, 12,207 by 8,808 pixels: later calls | 1.39 to 1.49 | 2.18 | 1.28 (44), 1.8 (24) |
| Panama: first call of a process, empty cache / warm cache | 19.3 / 2.7 | 25.7 / 3.7 | |
| Capella slant grid, 19,092 by 13,216 pixels: later calls | 6.1 | 9.3 | 4.3 (44), 6.7 (24) |
| Capella slant grid: first call, empty cache / warm cache | 31.6 / 7.6 | 38.0 / 11.1 | |
| Capella quick look on the ground, 13,216 by 13,216 pixels: later calls / first call | 6.0 / 29.3 | | 4.8 (44) |

The v6e and the v5e are one chip each, on hosts of 44 and 24 vCPUs; the host's cores run the C++ stages. The
device's images are the C++ stages' to -68.9 dB (Panama) and -69.1 dB (Capella). On the v6e the Panama image's
later calls spend 0.28 s in the range stage, 0.21 s in the azimuth stage, 0.03 s in the range transform and
0.8 s in the padded azimuth transform and the two reads; the image comes to the host as it is made. The full
quick look of a 9,035 by 117,843 sample Umbra collection (5,822 by 5,822 pixels) takes 1.8 s on the v6e and 2.4 s on
its host's cores, but its first call 26 s. A process's first image is the host's, so on a TPU host `backend='auto'`
takes the host's cores below `quick.AUTO_TPU_SAMPLES`, for the quick look and (since 0.4.0) for
`form_image(..., algorithm='pfa')`; `backend='tpu'` forms on the device.

Compilation. A first call is mostly compilation, and a TPU's compiler takes long over two forms that the stages
avoid. The positions of a read fused with its weights: the read along the columns compiled for 53 s (Panama) and
67 s (Capella), the azimuth stage for 15 s; with the positions formed apart (an optimization barrier) they compile
in 2 to 4 s and run as fast. Transforms of many rows: 2,688 rows of 18,432 samples compile in 7.3 s, 16 rows in
0.8 s, and a loop over chunks of 16 rows runs within 4% of the whole; at 40,960 samples the loop runs 1.5 times as
long as the whole and compiles in 2.6 s instead of 11.1 s. The stages transform in chunks of 16 rows and read in
chunks of at most 128 rows (which also runs the read along the columns faster: 1.6 ms against 2.6 ms for 1,088
rows). Seconds of the first calls by program on the
v6e, Panama, before and after: the read along the columns 54.6 and 2.4, along the rows 15.2 and 2.3, the azimuth
stage 16.4 and 2.7, the range stage 9.7 and 2.2, the azimuth transform 8.5 and 1.2, the range transform 8.3 and
1.0, the joins of the large arrays' blocks 1.1 and (written in place) 0.8; all programs 107 and 17. The Capella
image's take 25 s on the v6e (the azimuth stage, at 40,960 samples, 5.3 s) and 28 s on the v5e. JAX's persistent compilation cache keeps them for the next process (see
[Compiled programs](#compiled-programs)).

Memory. The stages plan from the device's budget (nine tenths of what is not in use, `FASTSAR_JAX_BLOCK_MB`) and
count four blocks of a stage's temporaries beside its arrays. On the v5e (16 GB, a budget of 15.2 GB and blocks of
1.06 GB) the Panama image peaks at 4.6 GB and the Capella image at 10.1 GB, every array on the device; on the v6e
at 4.9 and 13.2 GB (blocks of 2.1 GB). A 28,672 by 20,480 image (a history of 33,032 by 33,032 samples) keeps the
range stage's output and the raster's range transform on the host on the v5e, says so, and peaks at 6.6 GB; its
later calls take 31 s.
