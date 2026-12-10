# Lulouchi

**Train PyTorch models across the Apple silicon Macs you already own.**

Lulouchi combines Macs with different chips and memory capacities in one PyTorch MPS training pool. It measures the workload on each Mac and helps choose a batch split using throughput, memory headroom and gradient arrival time.

**[Install v0.7.0rc5](docs/manual/01-commands.md)** · [Release assets](https://github.com/bluesbeyond/lulouchi-rc4-preview/releases/tag/v0.7.0rc5) · [Run an example](examples/README.md) · [Operator’s handbook](docs/manual/README.md)

## Bring your own training code

Keep your PyTorch model, loss and optimizer. Use `parallelize` in your training loop or define a prepared workload around those components. The detector examples keep a full model replica on each Mac, read data locally and synchronize gradients. The integration guide explains how to handle batch-dependent operations such as BatchNorm. [Integration guide](docs/manual/01-code.md)

The runtime uses Python, PyTorch MPS and OpenSSH over IP. The tested pools combine M2 Ultra, M2 Max and M3 Ultra Macs over Thunderbolt 4 or USB4. Both links can carry training traffic on systems that predate Thunderbolt 5 RDMA. [Tested hardware](docs/manual/machine-groups.md) · [Apple’s Thunderbolt RDMA requirements](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)

1. **Prepare the pool.** Verify MPS on each Mac, configure SSH and stage the workload. [Setup and commands](docs/manual/01-commands.md)
2. **Probe the workload.** Measure candidate splits and physical microbatches before starting the full run. [Allocation procedure](docs/manual/acceptance.md#qualify-the-full-epoch-layout)
3. **Train and inspect.** View per-node memory, gradient waits and loss live or in replay. The prepared workflow supports checkpoint recovery and qualified worker admission. [Replay](docs/manual/replay.html) · [Recovery](docs/manual/08-recovery.md) · [Add or remove a worker](docs/manual/07-three-macs.md)

## Training workloads and results

Elapsed times cover a full training epoch and the timing window described in each linked report. Speedups use the fastest listed single Mac for the same workload as the baseline.

| Case | Task and architecture | One Mac | Two Macs | Three Macs |
| :--- | :--- | ---: | ---: | ---: |
| [iNaturalist 2021](docs/manual/inaturalist-resnet50-results.md)<br><sub>500,000 training images</sub> | Species classification · **ResNet-50** | **50 min 39 s**<br><sub>M2 Ultra · 192 GiB</sub> | **38 min 11 s**<br>**1.33×** · <sub>2 × M2 Ultra</sub> | **33 min 48 s**<br>**1.50×** · <sub>Pair + M2 Max</sub> |
| [COCO · LR-ASPP](docs/manual/coco-fixed-pool-results.md)<br><sub>92,518 training images</sub> | Semantic segmentation · **MobileNetV3-Large + LR-ASPP** | **259.20 s**<br><sub>M2 Ultra · 192 GiB</sub> | **193.54 s**<br>**1.34×** · <sub>M3 Ultra + M2 Ultra</sub> | **176.79 s**<br>**1.47×** · <sub>Pair + M2 Max</sub> |
| [COCO · DETR-R50](docs/manual/05-detr.md#matched-full-epoch-comparison)<br><sub>118,287 training images</sub> | Object detection · **ResNet-50 + Transformer encoder–decoder** | **6 h 02 min** <sub>M2 Ultra</sub><br>**6 h 39 min** <sub>M3 Ultra</sub> | **4 h 14 min**<br>**1.43×** · <sub>M3 Ultra + M2 Ultra</sub> | **3 h 44 min**<br>**1.62×** · <sub>Pair + M2 Max</sub> |
| [COCO · YOLOS-Ti](docs/manual/yolos-ti-full-epoch-results.md)<br><sub>118,287 training images</sub> | Object detection · **DeiT-Tiny Vision Transformer** | **2 h 46 min** <sub>M3 Ultra</sub><br>**2 h 52 min** <sub>M2 Ultra</sub> | **1 h 39 min**<br>**1.68×** · <sub>M3 Ultra + M2 Ultra</sub> | **1 h 25 min**<br>**1.96×** · <sub>Pair + M2 Max</sub> |
| [FashionMNIST](docs/manual/03-fashion.md)<br><sub>60,000 training images</sub> | Apparel classification · **PyTorch Quickstart MLP** | **2.91 s**<br><sub>M2 Ultra</sub> | **28.89 s**<br><sub>M2 Ultra + M3 Ultra</sub> | — |

**Small workloads can run faster on one Mac.** FashionMNIST at effective batch 64 spent more time on communication and synchronization than it gained from distributing the MLP computation. [FashionMNIST walkthrough](docs/manual/03-fashion.md)

**Validation and timing.** LR-ASPP’s three-Mac run used an RC4-derived test build and its validation mIoU was 4.46 percentage points below the pair. DETR’s M2 time combines the original training window and the successful validation after recovery. M3 measurements retained routine background activity. [Measurement conditions](docs/manual/appendix.md#measurement-conditions)

### Model compute and shard allocation

[![Estimated forward compute shares for ResNet-50, LR-ASPP, DETR-R50 and YOLOS-Ti](docs/assets/multi-mac-compute-overview.png)](docs/assets/multi-mac-training-report.png)

The overview estimates forward work at a representative image size. GMAC counts billions of multiply-accumulate operations. Each multiply and add counts separately, so 1 GMAC corresponds to 2 GFLOP in these estimates. GFLOP per image describes work per image, while GFLOP/s describes a rate. The full figure includes a glossary, the five numbered Macs and the measured training results. [Full-size training figure](docs/assets/multi-mac-training-report.png) · [Floating-point counting convention](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/docs-7.1.1/conceptual/pipeline-metrics.html#flop-counting-conventions)

## License and contributions

Validate your workload and checkpoint recovery before running high-load or fault-injection tests. [Operating risk and disclaimer](NOTICE.md#disclaimer)

[BSD-3-Clause license](LICENSE) · [Third-party notices and data terms](NOTICE.md) · [Contribution and issue reporting](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)
