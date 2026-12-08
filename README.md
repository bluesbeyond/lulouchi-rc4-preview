# Lulouchi

**v0.7.0rc5 is a public pre-release.** Start with the [GitHub release assets](https://github.com/bluesbeyond/lulouchi-rc4-preview/releases/tag/v0.7.0rc5) and the [installation guide](docs/manual/01-commands.md).

**Before training.** This candidate has been verified on the documented configurations. Validate your own workload and checkpoint recovery before running high-load or fault-injection tests. [Operating risk and disclaimer](NOTICE.md#disclaimer)

Run PyTorch training on Apple Silicon Macs with measured workload placement, node-local data and checkpoint recovery. Install in a normal Python virtual environment and connect workers with OpenSSH.

**[Start from GitHub](docs/manual/01-commands.md)** · [Independent acceptance](docs/manual/acceptance.md) · [Tested machine groups](docs/manual/machine-groups.md) · [Operator’s handbook](docs/manual/README.md) · [Measured case replay](docs/manual/replay.html) · [Add or remove a MacBook](docs/manual/07-three-macs.md)

- Run the required shard probe before starting a prepared multi-Mac fit. The coordinator records measured microbatches, physical memory, gradient arrival and wait.
- Run on one Mac or a verified pool. Prepared cases validate their code, dataset and worker fingerprint. Keep model logic and native loss in the workload.
- Record training and resources while the browser is closed. Open the same run in live or replay mode.
- Prepared fits track sustained memory pressure and coordinator wait, trial small per-node changes, and resume from verified checkpoints after a transient training-link failure.
- Try experimental live membership with a previously qualified MacBook. Measured improvement determines whether it stays.

## Full-epoch benchmarks

| Workload | Measured result |
| --- | --- |
| [iNaturalist 2021 · ResNet-50](docs/manual/inaturalist-resnet50-results.md) | 500,000 images. Three Macs finished in **33 min 48 s**, saving **11.45%** versus the pair with the same coordinator. |
| [COCO · LR-ASPP semantic segmentation](docs/manual/coco-fixed-pool-results.md) | 92,518 images. Three Macs finished in **176.79 s**, saving **8.7%** versus the pair. Validation mIoU fell **4.46 percentage points**. |

[All benchmark and recovery evidence](docs/manual/appendix.md)

## License and contributions

[BSD-3-Clause license](LICENSE) · [Third-party notices, data terms and disclaimer](NOTICE.md) · [Contribution and issue reporting](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)
