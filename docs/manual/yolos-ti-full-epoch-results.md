# YOLOS-Ti on COCO · Matched full epochs

Each run used the same sample order and initialization, effective batch 128, 925 optimizer updates and 5,000 validation images. Images were read from node-local storage.

| Node configuration | Elapsed | Training images | Shards | Microbatch caps | Train images/s | Peak GiB | Last loss | BBox AP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2 Ultra (192 GiB) | 02:51:53 | 118,287 | 128 | 12 | 12.11 | 124.17 | 3.8850 | 0.249% |
| M3 Ultra (512 GiB) | 02:46:03 | 118,287 | 128 | 16 | 12.12 | 161.03 | 3.8616 | 0.301% |
| M3 Ultra (512 GiB) + M2 Ultra (192 GiB) | 01:38:36 | 118,287 | 64 / 64 | 16 / 8 | 20.71 | 160.59 / 101.31 | 3.8410 | 0.244% |
| M3 Ultra (512 GiB) + M2 Ultra (192 GiB) + M2 Max (96 GiB) | 01:24:50 | 118,287 | 48 / 54 / 26 | 16 / 8 / 7 → 16 / 8 / 2 | 24.53 | 152.20 / 90.62 / 58.75 | 3.8649 | 0.274% |

Elapsed times include launch, training, recovery and validation. Training throughput uses committed steps. Microbatch caps show initial settings and any lower settings reached by recovery. Actual batches also follow the per-canvas limit of 70% of the signed 32-bit attention index range and the device token-row limit. The on-node memory policy targeted a 60% ceiling for the three new layouts. Recorded training peaks include any transient crossing before recovery.

Relative to the M3 Ultra (512 GiB) solo run, time saved was 40.6% with two Macs and 48.9% with three Macs. A negative value indicates a longer elapsed time. The M3 Ultra retained routine system and background activity. [Measurement conditions](appendix.md#measurement-conditions)
