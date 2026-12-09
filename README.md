# Lulouchi

**Train PyTorch models across the Apple silicon Macs you already own.**

Lulouchi connects Macs with different chips and memory capacities into one PyTorch MPS training pool. It measures how each Mac handles your workload, then helps you choose how much of each training batch to assign to it.

**[Install v0.7.0rc5](docs/manual/01-commands.md)** · [Release assets](https://github.com/bluesbeyond/lulouchi-rc4-preview/releases/tag/v0.7.0rc5) · [Run an example](examples/README.md) · [Operator’s handbook](docs/manual/README.md)

## Built for PyTorch on Mac

The runtime uses Python, PyTorch MPS and OpenSSH over IP. The recorded setups combine M2 Ultra, M2 Max and M3 Ultra machines over Thunderbolt 4 or USB4. Apple's MLX has its own distributed stack, including RDMA on compatible Thunderbolt 5 hardware. [Tested hardware](docs/manual/machine-groups.md) · [MLX distributed training](https://ml-explore.github.io/mlx/build/html/usage/distributed.html) · [Apple’s Thunderbolt RDMA requirements](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)

Your project keeps its model, loss and optimizer. Use `parallelize` in an existing PyTorch loop, or prepare a workload that calls your own model, data loader, loss and optimizer. The pool configuration defines the workers, data locations and sample allocation. In the detector examples, each Mac reads data locally and keeps a full model replica for gradient synchronization. The integration guide explains how batch-dependent operations such as BatchNorm are handled. [Integration guide](docs/manual/01-code.md)

## Set up, measure and train

1. **Set up the pool.** Verify PyTorch and MPS on each Mac, configure the SSH connections and prepare the workload and its data. [Setup and commands](docs/manual/01-commands.md)
2. **Choose a starting split.** Run a short probe on the actual workload. Compare throughput, memory headroom and how long each Mac waits for gradients before choosing a split and physical microbatches. [Allocation and measurement procedure](docs/manual/acceptance.md#qualify-the-full-epoch-layout)
3. **Run and inspect.** View the loss, per-node memory, microbatches and waiting times live or in replay. Prepared runs can retry after a transient worker-link failure from a verified checkpoint. [Training replay](docs/manual/replay.html) · [Recovery](docs/manual/08-recovery.md)

## Training workloads and results

| Workload | Task and model architecture | One Mac | Two Macs | Three Macs |
| :--- | :--- | ---: | ---: | ---: |
| [FashionMNIST](docs/manual/03-fashion.md)<br><sub>60,000 training images</sub> | Apparel classification with the **PyTorch Quickstart MLP**. Exercises setup, loss parity and replay. | **≈3 s** | **>27 s** | — |
| [iNaturalist 2021](docs/manual/inaturalist-resnet50-results.md)<br><sub>500,000 training images</sub> | Species classification with **ResNet-50**, a residual CNN with native BatchNorm. | **50 min 39 s**<br><sub>M2 Ultra · 192 GiB</sub> | **38 min 11 s**<br>**24.6% less time**<br><sub>2 × M2 Ultra · 192 GiB each</sub> | **33 min 48 s**<br>**33.3% less time**<br><sub>11.45% less than two Macs</sub><br><sub>Same pair + M2 Max · 96 GiB</sub> |
| [COCO · LR-ASPP](docs/manual/coco-fixed-pool-results.md)<br><sub>92,518 training images</sub> | Semantic segmentation with **LR-ASPP and MobileNetV3-Large**. Checks valid-pixel counts in the loss. | **259.20 s**<br><sub>M2 Ultra · 192 GiB</sub> | **193.54 s**<br>**25.3% less time**<br><sub>M3 Ultra · 512 GiB + M2 Ultra · 192 GiB</sub> | **176.79 s**<br>**31.8% less time**<br><sub>8.7% less than two Macs</sub><br><sub>Same pair + M2 Max · 96 GiB</sub> |
| [COCO · DETR-R50](docs/manual/05-detr.md#matched-full-epoch-comparison)<br><sub>118,287 training images</sub> | Object detection with a **ResNet-50 backbone and a Transformer encoder–decoder**, using learned object queries and Hungarian matching. | **6 h 02 min** <sub>M2 Ultra · 192 GiB</sub><br>**6 h 39 min** <sub>M3 Ultra · 512 GiB</sub> | **4 h 14 min**<br>**29.9% less time vs M2**, **36.5% vs M3**<br><sub>M3 Ultra + M2 Ultra</sub> | **3 h 44 min**<br>**1.13×** vs two Macs<br><sub>Same pair + M2 Max · 96 GiB</sub> |
| [COCO · YOLOS-Ti](docs/manual/yolos-ti-full-epoch-results.md)<br><sub>118,287 training images</sub> | Object detection with a **DeiT-Tiny Vision Transformer**. Learned detection tokens attend to image patch tokens. | **2 h 52 min** <sub>M2 Ultra · 192 GiB</sub><br>**2 h 46 min** <sub>M3 Ultra · 512 GiB</sub> | **1 h 39 min**<br>**1.68×** vs faster solo<br><sub>M3 Ultra + M2 Ultra</sub> | **1 h 25 min**<br>**1.96×** vs faster solo<br><sub>Same pair + M2 Max · 96 GiB</sub> |

Times are for full epochs and use the timing window in each linked report. Time saved is relative to the single-Mac result shown unless a different baseline is named. Full-epoch speed comparisons use the same effective batch. Short-test throughput gains compare matched probe windows. [Timing and measurement methods](docs/manual/appendix.md)

- **Quality and recovery.** The LR-ASPP three-Mac run used an RC4-derived test build. Validation mIoU was **4.46 percentage points lower** than on the pair. The DETR M2 time combines the training window and successful validation after recovery. [LR-ASPP results](docs/manual/coco-fixed-pool-results.md) · [DETR timing and validation](docs/manual/05-detr.md#matched-full-epoch-comparison)
- **Operating conditions.** M3 Ultra was measured with routine background activity. The observed results also depend on the chosen microbatch. A larger microbatch may reduce throughput when unified-memory bandwidth or MPS execution becomes limiting. [Measurement conditions](docs/manual/appendix.md#measurement-conditions)

Run the [independent acceptance procedure](docs/manual/acceptance.md) to verify installation and operation, or follow the [live membership walkthrough](docs/manual/07-three-macs.md) to add and remove a prepared worker.

## License and contributions

Validate your workload and checkpoint recovery before running high-load or fault-injection tests. [Operating risk and disclaimer](NOTICE.md#disclaimer)

[BSD-3-Clause license](LICENSE) · [Third-party notices and data terms](NOTICE.md) · [Contribution and issue reporting](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)
