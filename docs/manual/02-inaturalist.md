# 2. First real dataset with iNaturalist 2021

Use the official training-prefix exercise to verify code, data, recorder, and worker paths with 128 real JPEGs. Use it as a setup check. The small window is sensitive to fixed costs. [Official iNaturalist 2021 data](https://github.com/visipedia/inat_comp/tree/master/2021)

## Step 1. Download and verify the prefix

Keep the variables from Chapter 1 and use a fresh directory. If the full archive already exists, add `--archive "$INAT_ARCHIVE"`. If you have the extracted `train_mini`, add `--images "$INAT_TRAIN"`. The prefix and hashes depend on which source you select. Use the same prefix for every topology.

~~~sh
cd "$LAB"
mkdir inat && cd inat
export INAT_JOB="$PWD"
export INAT_TOOLS="$SOURCE/examples/three_mac_inaturalist"
python "$INAT_TOOLS/prepare_case.py" download
shasum -a 256 -c prefix-sha256.txt
~~~

## Step 2. Generate a local job

~~~sh
export SHARED=/Users/Shared/lulouchi-inat
mkdir -p "$SHARED"
python "$INAT_TOOLS/prepare_case.py" configure --workspace "$SHARED" --base-python "$BASE_PY"
~~~

`job-single.json` uses the generated `workload/model.py` and the JPEGs under `prefix/`. After the single run, Step 5 shows how to reuse the verified prefix for two Macs. Chapter 7 uses two worker arguments and generates the three-Mac and elastic jobs.

## Step 3. Qualify the shard plan before fitting

The short probe is required for a prepared multi-Mac fit. Run it on the exact workload and devices that will train together, then read the measured selection before starting the fit. A shard is a rank's share of one optimizer update. Its physical microbatch is the number of samples it processes in one forward and backward pass. Change these independently while keeping the total samples per update fixed. The selected layout and its measured alternatives travel into the run. A failed new probe blocks a fresh fit until a matching probe completes.

~~~sh
cfg=job-single.json
mode=single
lulouchi prepare sync "$cfg"
lulouchi prepare env "$cfg" --wheel "$WHEEL" --requirements "$LOCK"
lulouchi prepare probe "$cfg" --run-dir "runs/$mode-probe"
python "$INAT_TOOLS/inspect_run.py" probe "runs/$mode-probe" --html "receipts/$mode-probe.html"
lulouchi train fit "$cfg" --run-dir "runs/$mode-fit"
python "$INAT_TOOLS/inspect_run.py" fixed "runs/$mode-fit"
~~~

On a prepared pair, repeat the block with `cfg=job-pair.json` and `mode=pair`. A run that changes the dataset, interpreter, or worker fingerprint needs its own qualification. BatchNorm follows the original ResNet training graph with rank-local microbatch statistics. Compare performance across topology and treat any quality differences in that light.

## Step 4. Replay the run

~~~sh
lulouchi train monitor --run-dir runs/single-fit --mode replay
~~~

On the training and resources pages, check for 128 committed images and 16 optimizer updates at batch 8. Match the time cursor to both views. Keep the setup receipt, probe result, data hashes and checkpoint. In the archived two-Mac example the recommendation was 6+2. Use your machine's measured recommendation for your job.

![Recorded iNaturalist dataset probe with three measured allocations](../assets/dataset-probe-monitor.png)

## Step 5. Run the same setup on two Macs

Use the SSH verification in Chapter 1. On the worker, create the same absolute shared directory and confirm that your training account can write to it. On the coordinator, replace the three example values below with the verified worker login, the source address on the coordinator's Thunderbolt Bridge, and the worker's absolute Python path. For IPv6, include a single `%bridge0` scope on each link-local address when that is your bridge interface.

~~~sh
export WORKER=worker-account@169.254.30.2
export BRIDGE_SOURCE=169.254.30.1
export WORKER_BASE_PY=/absolute/path/to/python3.11
ssh -b "$BRIDGE_SOURCE" -o BatchMode=yes -o StrictHostKeyChecking=yes \
  "$WORKER" "$WORKER_BASE_PY --version"

mkdir "$LAB/inat-pair"
cp -R "$INAT_JOB/prefix" "$INAT_JOB/prefix-sha256.txt" "$LAB/inat-pair/"
cd "$LAB/inat-pair"
shasum -a 256 -c prefix-sha256.txt
python "$INAT_TOOLS/prepare_case.py" configure --workspace "$SHARED" --base-python "$BASE_PY" \
  --worker "$WORKER" "$BRIDGE_SOURCE" "$WORKER_BASE_PY"

lulouchi prepare sync job-pair.json
lulouchi prepare env job-pair.json --wheel "$WHEEL" --requirements "$LOCK"
# Open the resource monitor in a second terminal before this required probe.
lulouchi prepare probe job-pair.json --run-dir runs/pair-probe
lulouchi train fit job-pair.json --run-dir runs/pair-fit
python "$INAT_TOOLS/inspect_run.py" fixed runs/pair-fit
lulouchi train monitor --run-dir runs/pair-fit --mode replay
~~~

`prepare sync` verifies the literal bridge route, then stages the workload code and the same data on each Mac. `prepare env` checks that the base Python versions match. The monitor uses the interpreters recorded by preparation. Check the connection, Python environment and real MPS self-test for each rank before running the probe.

~~~sh
python -m lulouchi monitor job-pair.json --port 8791
~~~

Open the [resource pool](http://127.0.0.1:8791/) and watch **Choose shards with a short probe**. The panel shows the planned layouts, followed by measured memory use, gradient arrival gap, coordinator wait and throughput. Check the selected split and physical microbatches before starting the fit. The [training view](http://127.0.0.1:8794/training) carries the measured layout into the job. For the tutorial, confirm 128 committed images and 16 updates.

For a performance run, open the resource monitor before probing and follow the [full-epoch qualification procedure](acceptance.md#qualify-the-full-epoch-layout). It targets about 60% of each Mac's unified memory and measures two windows with the same effective batch. Retune until each rank's mean physical peak is in the target band, then check arrival spread and coordinator wait. Repeat qualification after swapping coordinators. Use a matched single-Mac epoch when reporting a speedup. [RC5 measured layouts and full-epoch results](inaturalist-resnet50-results.md)

For a 500,000-image fit, record each node's starting thermal pressure and the peak internal GPU sensor reading when available. Check the temperature trend during long runs, particularly if a laptop joins the pool. [Heat and ventilation guidance](01-commands.md#heat-and-ventilation-under-sustained-mps-load)

Multi-Mac `train fit` requires a matching, completed `prepare probe`. Compare distinct shard layouts with the same effective batch. If the batch contains just one sample per active rank, there is only one legal layout and the probe measures it. A change to the worker, data, software or run configuration requires requalification. The tutorial can continue directly after the probe. For a performance claim, complete the four full runs in the [acceptance procedure](acceptance.md#compare-full-epochs).

## Group A setup acceptance on two physical Macs

An empty-directory acceptance run of the preceding RC4 candidate used Python 3.11.9, PyTorch 2.7.1, MPS and the existing official 128-JPEG prefix verified against its original checksums. Both topologies completed all 16 updates and saved checkpoints. The measured pair probe selected shards 5+3 and physical microbatches 3+2.

| Topology | Committed images / updates | Training window | Images/s |
| --- | ---: | ---: | ---: |
| M3 Ultra alone | 128 / 16 | 2.47 s | 51.85 |
| M3 Ultra coordinator and M2 Ultra worker | 128 / 16 | 26.84 s | 4.77 |

The prepared path stages images locally but still distributes changing parameters and gathers gradients. At effective batch 8, that design is slower for this workload. Keep this exercise for setup and replay, and use the separately measured resident-replica cases to evaluate acceleration. The timings exclude preparation and the short probe. The M3 Ultra ran with routine system and background activity. [Measurement conditions](appendix.md#measurement-conditions)

![Current two-Mac resource replay and the final committed update](images/02-inat-pair.png)
