# Lulouchi

**Run one PyTorch training job across the Apple Silicon Macs you already own.**

Pool newer and older Macs, give each one a share it can finish on time, and keep your model and training logic in your project.

**[Install v0.7.0rc5](docs/manual/01-commands.md)** · [Release assets](https://github.com/bluesbeyond/lulouchi-rc4-preview/releases/tag/v0.7.0rc5) · [Run an example](examples/README.md) · [Operator’s handbook](docs/manual/README.md)

## Use the Macs you already have

The tested setups combine M2 Ultra, M2 Max and M3 Ultra machines over Thunderbolt 4 or USB4. Lulouchi probes your workload on each Mac and assigns work using measured throughput, memory headroom and gradient arrival. [Tested hardware](docs/manual/machine-groups.md)

Apple’s MLX offers its own distributed backends, including JACCL for Thunderbolt 5 RDMA. Lulouchi serves existing **PyTorch MPS** projects. Its core workflow uses Python, PyTorch and OpenSSH over ordinary IP, so Thunderbolt 4 and USB4 Macs can contribute to the same job. [MLX distributed training](https://ml-explore.github.io/mlx/build/html/usage/distributed.html) · [Apple’s Thunderbolt RDMA requirements](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)

## Keep your training code in control

Use `parallelize` in an existing PyTorch loop, or prepare a job that calls your model, data loader, loss and optimizer. The workload owns forward, backward and optimizer semantics. A single pool configuration tells Lulouchi where workers and data live and how to distribute samples and combine gradients. [Integration guide](docs/manual/01-code.md)

Check each worker and measure a starting split before a full run. The resource and training monitors record actual microbatches, memory in GiB, per-node waits and loss for live inspection and replay. Prepared fits can roll back a slower split and retry a transient worker-link failure from a verified checkpoint. [Setup and commands](docs/manual/01-commands.md) · [Measured replay](docs/manual/replay.html) · [Recovery](docs/manual/08-recovery.md)

## See what has been verified

### Full-epoch benchmarks

| Workload | Measured single Mac | Two Macs | Three Macs |
| --- | --- | --- | --- |
| [iNaturalist 2021 · ResNet-50](docs/manual/inaturalist-resnet50-results.md)<br>500,000 images | M2 Ultra (192 GiB)<br>**50 min 39 s** | 2 × M2 Ultra (192 GiB each)<br>**38 min 11 s** · **24.63%** time saved | Same pair + M2 Max (96 GiB)<br>**33 min 48 s** · **33.26%** time saved · **11.45%** vs pair |
| [COCO · LR-ASPP segmentation](docs/manual/coco-fixed-pool-results.md)<br>92,518 images | M2 Ultra (192 GiB)<br>**259.20 s** | M3 Ultra (512 GiB) + M2 Ultra (192 GiB)<br>**193.54 s** · **25.33%** time saved | Same pair + M2 Max (96 GiB)<br>**176.79 s** · **31.79%** time saved · **8.65%** vs pair |
| [COCO · DETR-R50 object detection](docs/manual/05-detr.md#matched-full-epoch-comparison)<br>118,287 images | M2 Ultra (192 GiB) **6 h 02 min**<br>M3 Ultra (512 GiB) **6 h 39 min** | M3 Ultra (512 GiB) + M2 Ultra (192 GiB)<br>**4 h 14 min** · **29.9%** saved vs M2 · **36.5%** vs M3 | — |

Time saved is relative to the single Mac shown unless another baseline is named. Each linked report gives its timing window, actual memory and validation results. The LR-ASPP three-Mac run used an RC4-derived test build and its validation mIoU fell by 4.46 percentage points versus the pair. The DETR M2 time adds a successful standalone validation pass to the original training window. The chapter also gives the observed elapsed time from the original launch through recovery.

The M3 Ultra runs used a normally active system with routine background activity. The results describe the recorded training configurations. A larger physical microbatch can reduce throughput if memory traffic or MPS execution becomes the bottleneck. This is one possible explanation for a slower M3 result. [Measurement conditions](docs/manual/appendix.md#measurement-conditions)

### What the examples exercise

| Example | Training path | Measured outcome |
| --- | --- | --- |
| [FashionMNIST](docs/manual/03-fashion.md) | Learn the standard PyTorch workflow with the Quickstart MLP, cross-entropy loss and SGD. | The small batch-64 workload completed a full epoch on one and two Macs. It took about **3 s** on the faster single Mac and more than **27 s** on the pair. Use it to learn setup, execution and replay. |
| [iNaturalist · ResNet-50](docs/manual/inaturalist-resnet50-results.md) | Train a residual CNN with native BatchNorm for large-scale image classification. | Complete 500,000-image epochs on one, two and three Macs, with verified sample coverage and checkpoint publication. |
| [COCO · LR-ASPP](docs/manual/coco-fixed-pool-results.md) | Train a convolutional semantic segmenter and verify the exact valid-pixel denominator of its masked loss. | Complete 92,518-image epochs on all three topologies. Three Macs saved time and had lower validation mIoU than the matched pair. |
| [DETR-R50 on COCO](docs/manual/05-detr.md) | Exercise a Transformer encoder and decoder on ResNet-50 features, with object queries and native Hungarian matching. | **Full epoch.** The pair reached **8.74 images/s**. The M2 and M3 single Macs reached **5.79** and **5.25 images/s**, both near **60%** median physical use. The pair reached **60.0% / 56.0%**. |
| [YOLOS-Ti on COCO](docs/manual/06-vit.md) | Train a Vision Transformer for object detection using DeiT-Tiny image patch tokens and learned detection tokens. | **Full epoch.** An M2 Ultra processed 118,287 images at **12.11 images/s**, with median physical use of **113.02 GiB**. A separate matched **short test** measured **1.60×** training throughput with two Macs. |

Separate [setup](docs/manual/02-inaturalist.md#group-a-setup-acceptance-on-two-physical-macs), [live membership](docs/manual/07-three-macs.md) and [checkpoint recovery](docs/manual/08-recovery.md#rc5-physical-run-evidence) exercises verify the operating workflow on actual Macs.

[Benchmark methods and records](docs/manual/appendix.md) · [Independent acceptance procedure](docs/manual/acceptance.md)

## License and contributions

Validate your workload and checkpoint recovery before running high-load or fault-injection tests. [Operating risk and disclaimer](NOTICE.md#disclaimer)

[BSD-3-Clause license](LICENSE) · [Third-party notices and data terms](NOTICE.md) · [Contribution and issue reporting](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)
