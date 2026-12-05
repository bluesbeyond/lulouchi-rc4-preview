# Lulouchi

This public repository is a snapshot for independent RC4 acceptance. [Download the tagged release](https://github.com/bluesbeyond/lulouchi-rc4-preview/releases/tag/v0.7.0rc4).

**Before training.** This candidate has been verified on the documented configurations. Validate your own workload and checkpoint recovery before running high-load or fault-injection tests. [Operating risk and disclaimer](NOTICE.md#disclaimer)

Run PyTorch training on Apple Silicon Macs with measured workload placement, node-local data and checkpoint recovery. Install in a normal Python virtual environment and connect workers with OpenSSH.

**[Start from GitHub](docs/manual/01-commands.md)** · [Independent acceptance](docs/manual/acceptance.md) · [Tested machine groups](docs/manual/machine-groups.md) · [Operator’s handbook](docs/manual/README.md) · [Measured case replay](docs/manual/replay.html) · [Add or remove a MacBook](docs/manual/07-three-macs.md)

- Probe the real workload to choose microbatches and sample assignments. The coordinator sees per-rank computation, memory and wait times.
- Run on one Mac or a verified pool. Prepared cases validate their code, dataset and worker fingerprint. Keep model logic and native loss in the workload.
- Record training and resources while the browser is closed. Open the same run in live or replay mode.
- Opt in to MPS memory recovery during initialization. Release cache at a safe update boundary, resume from a verified checkpoint, and reduce the physical batch only when needed.
- Offer a previously qualified MacBook to a live pool. Measured improvement determines whether it stays.

The matched short tests cut job time by 22% on classic DETR and 26% on YOLOS-Ti. Both detection cases completed a full COCO epoch with two Macs. Short-test speed and complete-epoch coverage are reported separately. [See the comparison and limits](docs/manual/appendix.md)

## License and contributions

[BSD-3-Clause license](LICENSE) · [Third-party notices, data terms and disclaimer](NOTICE.md) · [Contribution and issue reporting](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

![Measured YOLOS-Ti training, memory and short-test comparison](docs/manual/images/06-vit.png)
