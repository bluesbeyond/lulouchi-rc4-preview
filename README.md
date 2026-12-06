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

In the measured RC5 iNaturalist setup, fixed pairs saved 16.53% and 24.63% of the fit command time compared with the faster single-Mac epoch. The fixed three-Mac run saved another 11.45% compared with the pair using the same coordinator. Each fit committed all 500,000 samples and verified its final checkpoint. Earlier DETR and YOLOS-Ti measurements and their individual test boundaries are recorded separately. [Compare the measured runs](docs/manual/appendix.md)

## License and contributions

[BSD-3-Clause license](LICENSE) · [Third-party notices, data terms and disclaimer](NOTICE.md) · [Contribution and issue reporting](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

![Measured YOLOS-Ti training, memory and short-test comparison](docs/manual/images/06-vit.png)
