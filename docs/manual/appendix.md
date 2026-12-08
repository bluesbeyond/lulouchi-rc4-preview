# Appendix. Read the speed, effort and safety evidence

## RC5 iNaturalist full epochs

Two 192 GiB M2 Ultra Macs trained the original ResNet-50 on all 500,000 iNaturalist 2021 train_mini JPEGs with effective batch 1,280. All four runs committed 391 updates and verified the full sample ledger and final checkpoint. The two independent single-Mac runs used local copies of the same manifest. Rank 0 is the coordinator and appears first in each probe layout.

| Coordinator | Shards | Physical microbatches | Mean physical peaks | Arrival gap / coordinator wait | Probe images/s |
| --- | --- | --- | --- | --- | ---: |
| 192-2 | 768 + 512 | 400 + 336 | 62.62% / 60.52% | 0.179 s / 0.179 s | 209.50 |
| 192-1 | 768 + 512 | 368 + 320 | 60.75% / 58.63% | 0.318 s / 0.073 s | 210.08 |

Both selected layouts were inside the target band on each Mac. For coordinator 192-2, a trial with the same shard sizes and smaller microbatches reached 240.01 images/s over the probe, with physical peaks of 54.8% and 58.7% and an arrival gap of 0.616 s. The published plan met the memory goal on both Macs and had the smallest arrival gap among its eligible trials. Follow the [full-epoch qualification procedure](acceptance.md#qualify-the-full-epoch-layout) on your devices.

| Run | Training images/s | Fit command wall time | Throughput gain | Wall time saved | Last-update loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 192-2 single | 165.31 | 3,039.07 s | reference | reference | 8.954190 |
| 192-1 single | 164.62 | 3,051.59 s | | | 8.954190 |
| 192-2 coordinator, pair | 219.82 | 2,290.50 s | 32.97% | 24.63% | 8.965106 |
| 192-1 coordinator, pair | 198.35 | 2,536.73 s | 19.99% | 16.53% | 8.922947 |

Pair gains use the faster single-Mac epoch as the reference. The two pair directions saved 12 min 29 s and 8 min 22 s, respectively. Fit command wall time includes startup and final checkpoint publication. Preparation and the short probe were timed separately. See [Chapter 8](08-recovery.md#rc5-physical-run-evidence) for the measured live adjustments and the separate link recovery drill.

The fixed three-Mac run reused the 192-2 pair as its reference and completed the same 500,000 samples in 2,028.31 s. See the [three-Mac result](07-three-macs.md#rc5-fixed-three-mac-result) for the measured gains, rollbacks and temperature conditions.

![RC5 two-Mac probe export with measured alternative shards, physical memory peaks and gradient arrival spread](images/rc5-probe-192-2.png)

## COCO segmentation full epochs

The three-Mac fixed-pool test improved training throughput by 10.0% and saved 8.7% of end-to-end time compared with the matched pair. Validation mIoU fell by 4.46 percentage points. The record includes all four topologies, measured memory, gradient arrival timings, and the BatchNorm checkpoint audit. [COCO LR-ASPP fixed-pool measurements](coco-fixed-pool-results.md)

## Did the second machine save time?

Compare the fastest measured single machine with the pair on the same samples, seed, effective batch and number of updates. A throughput speedup measures timed training steps after warm-up. A wall-time gain measures the time the short job actually saved, including launch. These are recorded short comparisons.

| Workload | Same short workload | Fastest single | Pair | Job time single to pair |
| --- | --- | ---: | ---: | ---: |
| DETR-R50 | 512 images, 4 updates, first excluded from throughput | 6.22 img/s | 8.43 img/s, 1.36× | 88.65 s to 69.12 s, 22% saved |
| YOLOS-Ti | 256 images, 4 updates, first excluded from throughput | 13.02 img/s | 20.85 img/s, 1.60× | 25.40 s to 18.89 s, 26% saved |

Both pairs also completed 118,287 training images and evaluated 5,000 COCO validation images. The DETR pair completed 925 updates in 4 h 08 min including evaluation and planned recovery, with 8.74 img/s during committed updates. The YOLOS pair completed 1,849 updates in 1 h 33 min 13 s including evaluation, with 21.84 img/s during committed updates. The short paired gains above are the speed evidence. Complete single-machine epochs were not run for those two measurements.

## Did it still train?

The DETR short-run maximum matched loss difference from the fastest single Mac was 0.01765. Its first and last 50 full-run losses averaged 50.07 and 24.13. YOLOS-Ti's short-run maximum matched loss difference was 0.00000859 after qualifying the corrected physical microbatch. The checkpoint and validation reports close the sample ledger. COCO AP is recorded separately from the speed test. One training epoch is a framework acceptance budget.

## Could someone else reproduce and inspect it?

A fresh user clones the release tag, checks the interpreter and GPU, opens one project directory, prepares and probes, then runs training. The same directory records the data receipt, chosen configuration, sample count and checkpoint. To read what happened later, open `train monitor --mode replay`. The illustrated examples use sanitized records, so a reader can see the timeline without sharing account names or data paths.

The fresh GitHub installation and the Group A iNaturalist single and pair runs passed using the native Python and MPS workflow. The 128-image exercise reused a hash-verified official prefix. It is an installation and replay acceptance. The prepared pair took longer than the single Mac on this small workload. [Detailed receipt](02-inaturalist.md#group-a-setup-acceptance-on-two-physical-macs)

The [interactive case replay](replay.html) shows selected native records. Its host memory charts use measured per-update physical peaks. A missing system GPU or thermal sample is marked unavailable. The resource example in Chapter 7 shows a distinct archived system sampler.

## What happens when the pool runs into trouble?

The detector records show the true physical microbatches, the two wait times and measured gradient traffic. In the classic DETR epoch, 37 planned process recycles took 12.78 s on average, 472.74 s in total, with a worst event of 13.10 s. YOLOS evidence excludes the first measurement with numerically wrong MPS gradients. In another real dual-Mac drill an injected soft pressure warning led to a checkpointed restart at the same microbatch limit. The ledger kept each sample exactly once.

A slower MacBook can be rejected by its timed trial. A prepared candidate can be removed at a committed boundary. The new removal and readmission events have a deterministic regression; the earlier physical three-Mac record shows actual admission. See Chapter 7 for the independent Group B hardware drill.

## Which hardware and what fits?

The Group A comparison used an M3 Ultra with 512 GiB and an M2 Ultra with 192 GiB, linked directly over Thunderbolt, with PyTorch 2.7.1 and MPS. Both machine groups and the recorded software versions are listed in the [hardware and software profiles](machine-groups.md). In the selected short DETR window the median per-update physical peaks were 283.9 GiB for M3 and 109.2 GiB for M2. In the verified YOLOS-Ti window they were 90.3 GiB and 70.8 GiB. The fastest qualified YOLOS microbatch used substantially less than 60% of each Mac's capacity. Treat a memory target as a ceiling and an observation to report, while measuring the actual speed of the plan.

The YOLOS-Ti full-run first and last 50 update losses averaged 7.48 and 3.67. Peak physical memory reached 125.7 GiB on the M3 worker and 96.0 GiB on the M2 coordinator. These are measured physical-use peaks in the training process's record, not estimates from installed memory alone.
