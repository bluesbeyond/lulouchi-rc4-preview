# Independent acceptance from the release

Start with the [tagged GitHub release](https://github.com/bluesbeyond/lulouchi-rc4-preview/releases/tag/v0.7.0rc4) and an empty directory on the coordinator. Follow the release instructions with a normal Python installation and Terminal. All steps use documented Git, SSH, Python and Lulouchi commands. The tagged source and release assets are available without a GitHub account. Download data using the linked publisher, or use a local official copy validated by checksum.

| Stage | How to accept it | Record locally |
| --- | --- | --- |
| Checkout and installation | Follow [Chapter 1](01-commands.md). The tag and `HEAD` resolve to the same commit. `pip check` passes and `train doctor` completes the MPS calculation. | Commit, wheel checksum, Python and package versions |
| Starter and replay | The starter records three committed updates and shows update 3 in replay. | Starter CLI receipt and a redacted replay capture |
| Same dataset on one and two Macs | Follow [Chapter 2](02-inaturalist.md). Match all source hashes. Complete the real short probe and then 128 images in 16 updates per topology. | Dataset checksum, chosen shards and microbatches, counts, loss, elapsed time and checkpoint digest |
| Fixed three Macs (when available) | Follow [Group B setup](../three-mac-acceptance/README.md). Two verified direct worker routes are active. The fixed three-node job completes the same 128 images and 16 updates. | Two route checks, probe evidence, ledger and resource capture |
| Membership and recovery (when available) | With a qualified candidate, follow [Chapter 7](07-three-macs.md) for trial, removal and possible readmission. If the candidate is admitted, test the candidate-link interruption in a separate run. Follow [Chapter 8](08-recovery.md) for checkpointed recovery. | Trial verdict and reason, pre/post event cursor, continuous committed ranges, checkpoint digest, and any stage the configuration could not exercise |

Exercise the cases sequentially. The prepared iNaturalist path is the documented fixed three-Mac and elastic acceptance. FashionMNIST and LR-ASPP can use a fixed pool with two worker entries and a three-share plan. Qualify the new plan before comparing it. The resident DETR and YOLOS runners accept one remote peer. Run both single-Mac baselines and the documented pair for those cases, and record three-Mac resident support as outside this tag.

A slower candidate may be rejected by design. Mark any admission-dependent drill as unexercised in that case. A checkpoint or ledger mismatch fails the corresponding drill. Performance acceptance is separate from setup acceptance. For a speed claim, compare the same workload with the fastest measured single machine and label short-window timings separately from whole-job timings. [Interpreting results](appendix.md)

For reproducibility, retain the settings and any command deviations. If you use material beyond the linked release and upstream sources, record where it came from. Remove host names, addresses, user paths and credentials from shared logs. See the [machine profiles](machine-groups.md) and [issue reporting guidance](../../CONTRIBUTING.md).
