# Multi-Mac COCO training with LR-ASPP

The three-Mac run completed a full epoch in **176.79 s**, saving **8.7%** versus the pair. Validation mIoU fell from **39.27%** to **34.80%**.

Measured on 8 December 2026 with an RC4-derived test build that added multi-worker planning and per-node physical-memory sampling to the fixed-pool COCO runner. The published RC5 COCO example accepts one or two shares. See the [RC5 example](https://github.com/bluesbeyond/lulouchi-rc4-preview/blob/v0.7.0rc5/docs/manual/04-coco.md) and the [benchmark records](coco-fixed-pool-results.json).

## Workload and memory qualification

Each configuration completed one epoch of 92,518 registered training images and validated on the same 256 images. The runs used TorchVision LR-ASPP at 224 × 224 pixels, Python 3.11.9, PyTorch 2.7.1 on MPS, the same pretrained weights, and the same sample order with seed 42. Effective batch 8,192 gives eleven full updates and one 2,406-image tail. Each participating Mac read the registered samples from its own disk. The original model, optimizer and learning-rate schedule were used. The CPU audit matched every recorded loss denominator to the registered integer counts, per rank and update. [COCO data](https://cocodataset.org/#download) · [TorchVision model reference](https://github.com/pytorch/vision/tree/v0.22.1/references/segmentation)

The pool used an M3 Ultra with 512 GiB, an M2 Ultra with 192 GiB and an M2 Max with 96 GiB. The two workers used direct links to the coordinator. After reclaiming file cache on the M2 Max, observed startup physical use was 29.04, 15.44 and 33.24 GiB, respectively. Physical memory figures include inactive pages. The runner qualified candidates with a 60% allocator target. Its emergency check also stopped uncommitted updates on critical pressure, new swap-outs or physical use above 65%.

The selected three-Mac probe used shards **3,296 / 2,880 / 2,016** and physical microbatches **1,792 / 960 / 144** in coordinator-first order. The median per-update physical peaks were **56.81% / 57.98% / 58.74%** over four timed updates after two warmups. That probe reached **598.69 images/s**. The coordinator averaged **0.055 ms** of post-compute wait, while the two workers averaged **5.95 s** and **4.55 s** of early-delivery idle time. The larger batch raised the observed load on the Ultra systems. Several larger M3 microbatches failed the native loss-sum check. Two other layouts hit the allocator limit, including one as the M2 Max file cache warmed.

## Complete epochs

![Horizontal comparisons for all four COCO runs. Three Macs reduce elapsed time from 193.54 to 176.79 seconds versus two Macs. Validation mIoU decreases from 39.27% to 34.80%.](images/coco-lraspp-epoch.png)

Memory values are the maximum physical-use samples for each rank, in coordinator-first order. Throughput divides all training images by the measured training window. End-to-end time includes startup, training, checkpoint publication, validation and shutdown. Data staging and probes were timed separately.

| Topology | Shards | Physical microbatches | Training images/s | End-to-end (s) | Peak physical use (GiB) | Final training loss | Validation mIoU |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| M3 Ultra single | 8,192 | 1,664 | 238.81 | 389.71 | 310.09 | 0.459631 | 39.44% |
| M2 Ultra single | 8,192 | 896 | 359.06 | 259.20 | 120.22 | 0.460149 | 38.80% |
| M3 Ultra coordinator, pair with M2 Ultra | 3,392 / 4,800 | 1,792 / 960 | 487.98 | 193.54 | 308.46 / 117.35 | 0.459906 | 39.27% |
| M3 Ultra coordinator, three Macs | 3,296 / 2,880 / 2,016 | 1,792 / 960 / 144 | 536.97 | 176.79 | 309.45 / 111.90 / 57.58 | 0.461422 | 34.80% |

The M3 Ultra ran with routine system and background activity. Its solo run used a physical microbatch of 1,664, versus 896 on M2. The larger microbatch may have pushed the M3 past its throughput optimum through increased unified-memory traffic or less efficient MPS execution. The timings compare these selected settings. A matched microbatch sweep would test that explanation. [Measurement conditions](appendix.md#measurement-conditions)

The three-Mac run improved training throughput by **10.0%** and saved **16.75 s (8.7%)** of end-to-end time versus the pair. Its end-to-end speedup over the fastest single-Mac run was **1.47×**. Mean coordinator wait fell from **665.10 ms** to **4.33 ms**. The three-Mac coordinator still spent **12.93 s per update** on forward and backward work, including its loss computation. The workers had already delivered their gradients for an average of **6.46 s** and **4.51 s** before the last rank finished. Both timings matter when evaluating a split.

Three-Mac validation mIoU was **4.46 percentage points lower** than the pair. The checkpoint audit counted 216 native BatchNorm updates per layer for three Macs and 80 for the pair. Per-rank microbatch sizes changed the BatchNorm sample groups. The contribution of those statistics to the score difference remains unmeasured. These measurements establish the speed and memory behavior of this fixed-pool configuration. The quality gap remains open.

## Run the workload

1. Follow the [COCO segmentation guide](04-coco.md) to register the official images and masks, then prepare node-local data for the Macs you will use.
2. Verify exact loss denominators and qualify the physical microbatches with a probe before timing a full epoch. Keep the dataset manifest, seed, initial weights and effective batch fixed across topologies.
3. Compare the run's step records, total time and validation score. The [machine-readable benchmark record](coco-fixed-pool-results.json) includes each layout, measured rank timings and the sample audit.

[iNaturalist ResNet-50 benchmark](inaturalist-resnet50-results.md) · [Benchmark appendix](appendix.md)
