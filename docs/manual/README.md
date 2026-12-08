# Lulouchi operator's handbook

Train PyTorch models on one or more Apple Silicon Macs using the same model and native loss. The coordinator runs the optimizer and publishes training progress. A prepared worker can keep its own verified copy of the dataset. Lulouchi measures the workload before it proposes a split, observes the pool during training and lets you inspect the recording after the job.

[1. Install, configure and operate](01-commands.md) · [2. iNaturalist first run](02-inaturalist.md) · [3. FashionMNIST](03-fashion.md) · [4. COCO segmentation](04-coco.md) · [5. DETR](05-detr.md) · [6. ViT detection](06-vit.md) · [7. Add and remove a MacBook](07-three-macs.md) · [8. Recovery drill](08-recovery.md) · [Appendix. What the measurements show](appendix.md)

**Full-epoch benchmarks** · [iNaturalist ResNet-50](inaturalist-resnet50-results.md) · [COCO LR-ASPP](coco-fixed-pool-results.md)

Start Chapter 1 on the coordinator in an ordinary macOS Terminal. Follow Chapter 2 before adding another workload. Use the two [machine group profiles](machine-groups.md) to distinguish the benchmark and elasticity evidence. Use the [independent acceptance checklist](acceptance.md) to record a clean installation and run from the tagged source. Keep the release commit and generated lock with experiment records. Each case has its own data and run directories, and its own definition of success.

See the [project license](../../LICENSE) and [third-party notices, dataset terms and disclaimer](../../NOTICE.md) before downloading or reusing case assets.

After cloning, run `open "$SOURCE/docs/manual/replay.html"` to open the included case archive in your browser. It works with local files. To replay a fresh training job, use the `train monitor --run-dir … --mode replay` command in Chapter 1.
