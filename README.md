# Lulouchi

**Keep your PyTorch training code. Run it across the Apple Silicon Macs you already have.**

Lulouchi puts machine configuration and coordination in one place. Wrap your existing model with `parallelize` to keep your Python training loop, or define a prepared job that calls your model, data loader, loss and optimizer. Your code still defines the forward pass, loss and optimization. Lulouchi handles worker setup, sample placement and gradient aggregation. [How the wrapper integrates with existing training](docs/manual/01-code.md)

**[Install the RC5 preview](docs/manual/01-commands.md)** · [Release assets](https://github.com/bluesbeyond/lulouchi-rc4-preview/releases/tag/v0.7.0rc5) · [Run an example](examples/README.md) · [Operator’s handbook](docs/manual/README.md)

## How it works

- **Use different Macs together.** A 512 GiB M3 Ultra, a 192 GiB M2 Ultra and a 96 GiB M2 Max can contribute to the same job. A workload probe measures throughput, memory and gradient arrival on each Mac. It uses those measurements to choose how much work each rank receives. Prepared workloads can read from each Mac’s local dataset copy. [Tested hardware](docs/manual/machine-groups.md)
- **See what changes during training.** Review the proposed shards and physical microbatches, then inspect actual image counts, loss, memory and wait in the live monitor or replay. The same records show when a smaller workload runs more efficiently on one Mac. [Measured case replay](docs/manual/replay.html)
- **Recover a prepared fit.** The coordinator can try a new split and roll it back if it worsens the run. A prepared fit can retry a transient worker-link failure from a verified checkpoint. A previously qualified worker can also join or leave through the experimental membership workflow. [Recovery](docs/manual/08-recovery.md) · [Membership](docs/manual/07-three-macs.md)

## Full-epoch benchmarks

| Workload | Fastest single Mac | Two Macs | Three Macs |
| --- | --- | --- | --- |
| [iNaturalist 2021 · ResNet-50](docs/manual/inaturalist-resnet50-results.md)<br>500,000 images | M2 Ultra (192 GiB)<br>**50 min 39 s** | 2 × M2 Ultra (192 GiB each)<br>**38 min 11 s** · **24.63%** time saved | Same pair + M2 Max (96 GiB)<br>**33 min 48 s** · **33.26%** time saved · **11.45%** vs pair |
| [COCO · LR-ASPP segmentation](docs/manual/coco-fixed-pool-results.md)<br>92,518 images | M2 Ultra (192 GiB)<br>**259.20 s** | M3 Ultra (512 GiB) + M2 Ultra (192 GiB)<br>**193.54 s** · **25.33%** time saved | Same pair + M2 Max (96 GiB)<br>**176.79 s** · **31.79%** time saved · **8.65%** vs pair |

The percentages compare elapsed time with the fastest measured single Mac unless marked **vs pair**. Each three-Mac run uses the same coordinator as its pair. COCO used an RC4-derived test build. Its three-Mac mIoU was 34.80%, down 4.46 percentage points from the pair. Each workload page lists the run settings, timing boundaries and quality results.

## What the examples exercise

| Example | Training path | Measured outcome |
| --- | --- | --- |
| [FashionMNIST](docs/manual/03-fashion.md) | Learn the standard PyTorch workflow with the Quickstart MLP, cross-entropy loss and SGD. | The small batch-64 workload completed a full epoch on one and two Macs. It took about **3 s** on the faster single Mac and more than **27 s** on the pair. Use it to learn setup, execution and replay. |
| [iNaturalist · ResNet-50](docs/manual/inaturalist-resnet50-results.md) | Train a residual CNN with native BatchNorm for large-scale image classification. | Complete 500,000-image epochs on one, two and three Macs, with verified sample coverage and checkpoint publication. |
| [COCO · LR-ASPP](docs/manual/coco-fixed-pool-results.md) | Train a convolutional semantic segmenter and verify the exact valid-pixel denominator of its masked loss. | Complete 92,518-image epochs on all three topologies. Three Macs saved time and had lower validation mIoU than the matched pair. |
| [DETR-R50 on COCO](docs/manual/05-detr.md) | Exercise a Transformer encoder and decoder on ResNet-50 features, with object queries and native Hungarian matching. | A matched 512-image test went from **88.65 s** on one Mac to **69.12 s** on two, with **1.36×** training throughput. The pair separately completed a 118,287-image epoch and evaluated 5,000 validation images. |
| [YOLOS-Ti on COCO](docs/manual/06-vit.md) | Train a Vision Transformer for object detection. The DeiT-Tiny model uses image patch tokens and learned detection tokens. [Original YOLOS paper](https://arxiv.org/abs/2106.00666) | A matched 256-image test went from **25.40 s** on one Mac to **18.89 s** on two, with **1.60×** training throughput. The pair separately completed a 118,287-image epoch and evaluated 5,000 validation images. |

The 128-image [iNaturalist setup check](docs/manual/02-inaturalist.md#group-a-setup-acceptance-on-two-physical-macs) completed all 16 updates in 2.47 s of training on one Mac and 26.84 s on two. In a separate [checkpoint recovery drill](docs/manual/08-recovery.md#rc5-physical-run-evidence), a two-Mac fit reopened after a worker-link interruption and committed all 128 samples with a contiguous sample ledger.

[Benchmark methods and records](docs/manual/appendix.md) · [Independent acceptance procedure](docs/manual/acceptance.md)

## License and contributions

Validate your workload and checkpoint recovery before running high-load or fault-injection tests. [Operating risk and disclaimer](NOTICE.md#disclaimer)

[BSD-3-Clause license](LICENSE) · [Third-party notices and data terms](NOTICE.md) · [Contribution and issue reporting](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)
