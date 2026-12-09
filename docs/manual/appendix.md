# Appendix. Read the speed, effort and safety evidence

## Measurement conditions

The M3 Ultra was measured in normal workstation use with routine background activity left in place. The documented rates describe each workload and configuration in its recorded environment. The short probes qualified settings for each run. A larger physical microbatch may run up against unified-memory bandwidth or enter a less efficient MPS execution regime, lowering images per second even when it fits comfortably. This is a possible explanation for an M3 single-Mac result below the M2 rate. An isolated physical-microbatch sweep with the same image shapes and stage timings would be needed to compare the throughput optima and test that explanation.

## RC5 iNaturalist full epochs

The RC5 three-Mac run completed 500,000 ResNet-50 training images in 2,028.31 s, saving 11.45% versus the pair with the same coordinator. The dedicated page includes both single-Mac baselines, both coordinator directions, measured probe layouts, and links to the walkthrough and recovery evidence. [iNaturalist ResNet-50 full epochs](inaturalist-resnet50-results.md)

## COCO segmentation full epochs

The three-Mac fixed-pool test improved training throughput by 10.0% and saved 8.7% of end-to-end time compared with the matched pair. Validation mIoU fell by 4.46 percentage points. The record includes all four topologies, measured memory, gradient arrival timings, and the BatchNorm checkpoint audit. [COCO LR-ASPP fixed-pool measurements](coco-fixed-pool-results.md)

## Did the second machine save time?

Compare the fastest measured single machine with the pair on the same samples, seed, effective batch and number of updates. A throughput speedup measures timed training steps after warm-up. A wall-time gain measures the time the short job actually saved, including launch. These are recorded short comparisons.

| Workload | Same short workload | Fastest single | Pair | Job time single to pair |
| --- | --- | ---: | ---: | ---: |
| DETR-R50 | 512 images, 4 updates, first excluded from throughput | 6.22 img/s | 8.43 img/s, 1.36× | 88.65 s to 69.12 s, 22% saved |
| YOLOS-Ti | 256 images, 4 updates, first excluded from throughput | 13.02 img/s | 20.85 img/s, 1.60× | 25.40 s to 18.89 s, 26% saved |

The separate DETR full-epoch comparison matches two single-Mac runs and the pair across 118,287 training images, 925 updates and 5,000 validation images. Training throughput was 5.79 img/s on M2 Ultra, 5.25 img/s on M3 Ultra and 8.74 img/s on the pair. The paired elapsed time from first launch through recovery and validation was 4 h 14 min. [DETR full-epoch timing and memory](05-detr.md#matched-full-epoch-comparison)

The matched three-Mac DETR run processed the same 118,287 images in 13,428.29 s, at 10.07 training images/s. [Three-Mac DETR configuration](05-detr.md#three-mac-run-configuration)

In its own full-epoch run, the YOLOS pair processed 118,287 training images, completed 1,849 updates and evaluated 5,000 validation images in 1 h 33 min 13 s. Training throughput during committed updates was 21.84 img/s. [YOLOS-Ti training records](06-vit.md)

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
