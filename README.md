# Lulouchi

**Train existing PyTorch workloads across the Apple Silicon Macs you already own.**

**[Install v0.7.0rc5](docs/manual/01-commands.md)** · [Release assets](https://github.com/bluesbeyond/lulouchi-rc4-preview/releases/tag/v0.7.0rc5) · [Run an example](examples/README.md) · [Operator’s handbook](docs/manual/README.md)

## Use the Macs you already have

Combine Macs with different chips and memory sizes in one training pool. The tested setups include M2 Ultra, M2 Max and M3 Ultra machines connected over Thunderbolt 4 or USB4. Lulouchi measures each Mac on your workload and uses throughput, memory and gradient arrival to assign its share. [Tested hardware](docs/manual/machine-groups.md)

Apple’s MLX offers its own distributed backends, including JACCL for Thunderbolt 5 RDMA. Lulouchi serves existing **PyTorch MPS** projects. Its core workflow uses Python, PyTorch and OpenSSH over ordinary IP, so Thunderbolt 4 and USB4 Macs can contribute to the same job. [MLX distributed training](https://ml-explore.github.io/mlx/build/html/usage/distributed.html) · [Apple’s Thunderbolt RDMA requirements](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)

## Keep your training code in control

Wrap the model with `parallelize` to keep your PyTorch loop, or prepare a job that calls your existing model, data loader, loss and optimizer. The integration keeps the forward pass, loss and update logic in the workload. One pool configuration handles worker setup, data placement, sample splits and gradient aggregation. [Integration guide](docs/manual/01-code.md)

Use the setup tools to verify each worker and measure the initial split. Inspect the actual microbatches, memory, wait and loss in the live monitor or replay. Prepared fits can roll back a slower split and retry a transient worker-link failure from a verified checkpoint. [Setup and commands](docs/manual/01-commands.md) · [Measured replay](docs/manual/replay.html) · [Recovery](docs/manual/08-recovery.md)

## See what has been verified

### Full-epoch benchmarks

| Workload | Fastest single Mac | Two Macs | Three Macs |
| --- | --- | --- | --- |
| [iNaturalist 2021 · ResNet-50](docs/manual/inaturalist-resnet50-results.md)<br>500,000 images | M2 Ultra (192 GiB)<br>**50 min 39 s** | 2 × M2 Ultra (192 GiB each)<br>**38 min 11 s** · **24.63%** time saved | Same pair + M2 Max (96 GiB)<br>**33 min 48 s** · **33.26%** time saved · **11.45%** vs pair |
| [COCO · LR-ASPP segmentation](docs/manual/coco-fixed-pool-results.md)<br>92,518 images | M2 Ultra (192 GiB)<br>**259.20 s** | M3 Ultra (512 GiB) + M2 Ultra (192 GiB)<br>**193.54 s** · **25.33%** time saved | Same pair + M2 Max (96 GiB)<br>**176.79 s** · **31.79%** time saved · **8.65%** vs pair |

Time saved is relative to the fastest measured single Mac unless marked **vs pair**. Each three-Mac run kept the pair’s coordinator. COCO used an RC4-derived test build. Three-Mac validation mIoU was 34.80%, down 4.46 percentage points from the pair.

### What the examples exercise

| Example | Training path | Measured outcome |
| --- | --- | --- |
| [FashionMNIST](docs/manual/03-fashion.md) | Learn the standard PyTorch workflow with the Quickstart MLP, cross-entropy loss and SGD. | The small batch-64 workload completed a full epoch on one and two Macs. It took about **3 s** on the faster single Mac and more than **27 s** on the pair. Use it to learn setup, execution and replay. |
| [iNaturalist · ResNet-50](docs/manual/inaturalist-resnet50-results.md) | Train a residual CNN with native BatchNorm for large-scale image classification. | Complete 500,000-image epochs on one, two and three Macs, with verified sample coverage and checkpoint publication. |
| [COCO · LR-ASPP](docs/manual/coco-fixed-pool-results.md) | Train a convolutional semantic segmenter and verify the exact valid-pixel denominator of its masked loss. | Complete 92,518-image epochs on all three topologies. Three Macs saved time and had lower validation mIoU than the matched pair. |
| [DETR-R50 on COCO](docs/manual/05-detr.md) | Exercise a Transformer encoder and decoder on ResNet-50 features, with object queries and native Hungarian matching. | A matched 512-image test went from **88.65 s** on one Mac to **69.12 s** on two, with **1.36×** training throughput. The pair separately completed a 118,287-image epoch and evaluated 5,000 validation images. |
| [YOLOS-Ti on COCO](docs/manual/06-vit.md) | Train a Vision Transformer for object detection. The DeiT-Tiny model uses image patch tokens and learned detection tokens. [Original YOLOS paper](https://arxiv.org/abs/2106.00666) | A matched 256-image test went from **25.40 s** on one Mac to **18.89 s** on two, with **1.60×** training throughput. The pair separately completed a 118,287-image epoch and evaluated 5,000 validation images. |

Separate [setup](docs/manual/02-inaturalist.md#group-a-setup-acceptance-on-two-physical-macs), [live membership](docs/manual/07-three-macs.md) and [checkpoint recovery](docs/manual/08-recovery.md#rc5-physical-run-evidence) exercises verify the operating workflow on actual Macs.

[Benchmark methods and records](docs/manual/appendix.md) · [Independent acceptance procedure](docs/manual/acceptance.md)

## License and contributions

Validate your workload and checkpoint recovery before running high-load or fault-injection tests. [Operating risk and disclaimer](NOTICE.md#disclaimer)

[BSD-3-Clause license](LICENSE) · [Third-party notices and data terms](NOTICE.md) · [Contribution and issue reporting](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)
