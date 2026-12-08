# Independent acceptance from the release

Start with the v0.7.0rc5 tagged source or the checksum-verified RC5 candidate archive and an empty directory on the coordinator. Follow the release instructions with a normal Python installation and Terminal. All steps use documented Git, SSH, Python and Lulouchi commands. Use an official dataset copy validated by checksum.

| Stage | How to accept it | Record locally |
| --- | --- | --- |
| Checkout and installation | Follow [Chapter 1](01-commands.md). The Git route verifies the tag against `HEAD`. The archive route verifies SHA-256 and records the archive's release commit. For either route, `pip check` passes and `train doctor` completes the MPS calculation. | Source commit, wheel checksum, Python and package versions |
| Starter and replay | The starter records three committed updates and shows update 3 in replay. | Starter CLI receipt and a redacted replay capture |
| Same dataset on one and two Macs | Follow [Chapter 2](02-inaturalist.md). Match all source hashes. Complete the real short probe and then 128 images in 16 updates per topology. | Dataset checksum, chosen shards and microbatches, counts, loss, elapsed time and checkpoint digest |
| Fixed three Macs (when available) | Follow [Group B setup](../three-mac-acceptance/README.md). Two verified direct worker routes are active. The fixed three-node job completes the same 128 images and 16 updates. | Two route checks, probe evidence, ledger and resource capture |
| Membership and recovery (when available) | With a qualified candidate, follow [Chapter 7](07-three-macs.md) for trial, removal and possible readmission. If the candidate is admitted, test the candidate-link interruption in a separate run. Follow [Chapter 8](08-recovery.md) for checkpointed recovery. | Trial verdict and reason, pre/post event cursor, continuous committed ranges, checkpoint digest, and any stage the configuration could not exercise |

Exercise the cases sequentially. The prepared iNaturalist path is the documented fixed three-Mac and elastic acceptance. The tagged FashionMNIST and LR-ASPP examples accept one or two shares. The [three-Mac COCO comparison](coco-fixed-pool-results.md) used a test build with a generalized fixed-pool planner. The resident DETR and YOLOS runners accept one remote peer. Run both single-Mac baselines and the documented pair for those cases, and record three-Mac resident support as outside this tag.

A slower candidate may be rejected by design. Mark any admission-dependent drill as unexercised in that case. A checkpoint or ledger mismatch fails the corresponding drill. Performance acceptance is separate from setup acceptance. For a speed claim, compare the same workload with the fastest measured single machine and label short-window timings separately from whole-job timings. [Interpreting results](appendix.md)

For reproducibility, retain the settings and any command deviations. If you use material beyond the linked release and upstream sources, record where it came from. Remove host names, addresses, user paths and credentials from shared logs. See the [machine profiles](machine-groups.md) and [issue reporting guidance](../../CONTRIBUTING.md).

## Qualify the full epoch layout

Start with Chapter 2's generated pair project and point the full job at your existing complete iNaturalist 2021 `train_mini` directory. Keep the generated model, loss, optimizer, seed and loader settings. Set `INAT_TRAIN` to the data directory. The two profiles below reproduce the candidates that completed on the respective 192 GiB RC5 benchmark coordinators. See the [hardware profiles](machine-groups.md#group-b--three-mac-elasticity-group) for the coordinator labels. Choose a profile for your coordinator and keep its candidates together. Use a lower starting microbatch if the device has less free memory.

~~~sh
export INAT_TRAIN=/absolute/path/to/train_mini
export RC5_PAIR_PROFILE=192-1   # Set to 192-2 for the other recorded coordinator.
python - <<'PY'
import json
import os
from pathlib import Path

job = json.loads(Path("job-pair.json").read_text())
job["prepare"]["dataset"] = str(Path(os.environ["INAT_TRAIN"]).resolve(strict=True))
training = job["training"]
del training["mps_limit_bytes"]   # The 4 GiB cap belongs to the 128-image setup exercise.
training.pop("preflight", None)   # Use the normal full-run preflight.
profile = os.environ["RC5_PAIR_PROFILE"]
profiles = {
    "192-1": ([368, 320], [368, 320], [
        ([752, 528], [352, 320]),
    ]),
    "192-2": ([384, 320], [432, 352], [
        ([768, 512], [432, 352]),
        ([768, 512], [400, 336]),
        ([776, 504], [416, 352]),
    ]),
}
initial_micro, limits, candidates = profiles[profile]
training.update(shards=[768, 512], microbatches=initial_micro,
                micro_limits=limits, physical_memory_target=0.60)
job["probe"] = {
    "seconds": 600,
    "windows": 2,
    "sample_offsets": [0, 250000],
    "refinements": 0,
    "candidates": [
        {"shards": shards, "microbatches": micro} for shards, micro in candidates
    ],
}
Path("job-epoch-pair.json").write_text(json.dumps(job, indent=2) + "\n")
PY

lulouchi prepare sync job-epoch-pair.json
lulouchi prepare env job-epoch-pair.json --wheel "$WHEEL" --requirements "$LOCK"
~~~

Run each command after the previous one succeeds. Check the sync receipt for 500,000 files and the same content hash on every rank. Open the [resource monitor](http://127.0.0.1:8791/) in a second terminal with `python -m lulouchi monitor job-epoch-pair.json --port 8791`. Check each worker's prepared Python, real MPS self-test, available memory and thermal pressure before loading the candidates. Plan for heat during repeated high-load probes, especially on a laptop. [Heat and ventilation guidance](01-commands.md#heat-and-ventilation-under-sustained-mps-load)

~~~sh
lulouchi prepare probe job-epoch-pair.json --run-dir runs/epoch-pair-probe
python "$INAT_TOOLS/inspect_run.py" probe runs/epoch-pair-probe \
  --html receipts/epoch-pair-probe.html > receipts/epoch-pair-probe.json
~~~

Measure at least two distinct input splits at the same effective batch. Each window starts from the same initial model, with one warmup and three timed updates. Use separate offsets so the result reflects more than one part of the dataset. Compare the average physical peak from those timed updates against a 55%–65% band on **every** Mac. On a 192 GiB machine the 60% target is about 115 GiB. The physical-use percentage includes OS and other process allocations. The MPS driver allocation is a separate reading.

With `probe.min_gain` omitted or zero, RC5 ranks in-band layouts by gradient arrival spread, then coordinator wait, then measured throughput. Check repeatability across windows. A selection reason of `throughput_outside_target` means all measured plans missed the band on at least one node. For this performance procedure, retune and probe in a fresh run directory before starting the epoch. If an MPS allocation fails, lower the affected microbatch and keep the effective batch and allocator safeguards. A gap caused by link or gradient transfer can persist when coordinator idle wait is low, so retain both figures.

If a worker exits with `Existing system memory use is above the training target`, read its log and compare the monitor's physical occupancy with its estimated available memory. Hashing an existing dataset can leave many file-backed pages in memory. Verify that the node has working headroom before restarting the probe with the same target. Keep this setup delay in the operator log and outside the measured fit time.

Once the qualified layout is visible in the probe panel, use the same job configuration for the fit.

~~~sh
/usr/bin/time -p lulouchi train fit job-epoch-pair.json --run-dir runs/epoch-pair-fit
python "$INAT_TOOLS/inspect_run.py" fixed runs/epoch-pair-fit --expect-samples 500000
lulouchi train monitor --run-dir runs/epoch-pair-fit --mode replay
~~~

## Compare full epochs

Use the same complete training manifest, initial seed, workload, effective batch, loader configuration and environment throughout the comparison. Repeat the short probe with each Mac as coordinator. Keep each direction's selected plan, then start its own fresh epoch. For new single-Mac baselines, prepare a matching full job with zero workers, a one-element shard of `[1280]` and microbatches sized for the device. If the only topology under test is a third node added to an already measured pair, compare to the existing pair on the same workload and coordinator. The tutorial prefix remains a separate installation check.

After bringing the four run directories together, run the comparator from the source tree. Retain each run's SQLite files, session, timing and checkpoint generations.

~~~sh
python examples/three_mac_inaturalist/compare_epochs.py \
  --solo-a "$SOLO_A" --solo-b "$SOLO_B" --pair-a "$PAIR_A" --pair-b "$PAIR_B" \
  --expect-samples 500000
~~~

Report training throughput and whole-run elapsed time against the fastest applicable single-Mac figure for the two pair directions. Record the `real` time from `time -p` as command wall time and the replay's training duration separately. Keep the physical-memory GiB by rank, final loss, exact committed coverage and verified checkpoint digest. SQLite copies should include the committed WAL, so take a SQLite backup while a recorder still has the file open. For ResNet training, consider rank-local BatchNorm statistics when comparing final loss across partitions. [RC5 full-epoch evidence](appendix.md#rc5-inaturalist-full-epochs)
