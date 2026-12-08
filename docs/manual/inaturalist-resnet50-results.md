# Multi-Mac iNaturalist training with ResNet-50

The RC5 three-Mac run completed a 500,000-image epoch in **33 min 48 s**. It saved **11.45%** of fit time versus the pair with the same coordinator and **33.26%** versus the faster single Mac. [RC5 release](https://github.com/bluesbeyond/lulouchi-rc4-preview/releases/tag/v0.7.0rc5)

## Full-epoch results

![Horizontal comparisons for all five iNaturalist runs. Fit time falls from 50 min 39 s on the faster single Mac to 38 min 11 s on the matching pair and 33 min 48 s on three Macs. Training throughput rises from 165.31 to 219.82 and 248.51 images per second.](images/inaturalist-resnet50-epoch.png)

| Topology | Training images/s | Fit wall time (s) | Wall time saved vs fastest single | Last-update loss |
| --- | ---: | ---: | ---: | ---: |
| Single Mac 192-2 | 165.31 | 3,039.07 | Reference | 8.954190 |
| Single Mac 192-1 | 164.62 | 3,051.59 | −0.41% | 8.954190 |
| Two Macs, 192-2 coordinator | 219.82 | 2,290.50 | 24.63% | 8.965106 |
| Two Macs, 192-1 coordinator | 198.35 | 2,536.73 | 16.53% | 8.922947 |
| Three Macs, 192-2 coordinator | 248.51 | 2,028.31 | 33.26% | 8.901502 |

Each run trained ResNet-50 in FP32 on all 500,000 iNaturalist 2021 `train_mini` JPEGs. Each completed 391 updates at effective batch 1,280 and verified its sample ledger and checkpoint. The `192-1` and `192-2` labels identify the two 192 GiB M2 Ultra Macs. The three-Mac run added a 96 GiB M2 Max over direct USB4. Fit wall time includes startup and checkpoint publication. Data preparation and probes were timed separately. The results record training loss. [Dataset](https://github.com/visipedia/inat_comp/tree/master/2021) · [Hardware and software](machine-groups.md#group-b--three-mac-elasticity-group)

## Probe results and workload placement

| Topology | Chosen shards | Physical microbatches | Mean physical peaks | Coordinator wait (s/update) | Probe images/s |
| --- | --- | --- | --- | ---: | ---: |
| Two Macs, 192-2 coordinator | 768 / 512 | 400 / 336 | 62.62% / 60.52% | 0.179 | 209.50 |
| Two Macs, 192-1 coordinator | 768 / 512 | 368 / 320 | 60.75% / 58.63% | 0.073 | 210.08 |
| Three Macs, 192-2 coordinator | 512 / 432 / 336 | 256 / 216 / 168 | 61.9% / 59.4% / 56.9% | 1.210 | 257.48 |

Rank order starts with the coordinator. The two selected pair layouts had gradient arrival spreads of 0.179 s and 0.318 s, respectively. The run with 192-2 kept a later 800 / 480 split after the measured wait fell in its trial windows. The fixed three-Mac run rolled back two later layouts that increased update time. [Pair trial and recovery records](08-recovery.md#rc5-physical-run-evidence) · [Three-Mac trial and thermal records](07-three-macs.md#rc5-fixed-three-mac-result)

The [recorded 192-2 probe screen](images/rc5-probe-192-2.png) shows the alternative allocations, physical use on each Mac and measured arrival spread.

## Run the workload

1. Use the [iNaturalist setup walkthrough](02-inaturalist.md) to prepare the dataset, Python environment and direct worker routes.
2. Run the [full-epoch qualification](acceptance.md#qualify-the-full-epoch-layout) with the complete dataset and your hardware. For three Macs, use the [fixed-pool example](07-three-macs.md#run-a-fixed-three-mac-full-epoch).
3. Compare the completed runs and inspect their [sample ledger and checkpoints](acceptance.md#compare-full-epochs). Replay the run with `lulouchi train monitor --run-dir <run-directory> --mode replay`.

[COCO segmentation benchmark](coco-fixed-pool-results.md) · [Benchmark appendix](appendix.md)
