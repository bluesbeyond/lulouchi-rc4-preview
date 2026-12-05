# Group B three-Mac acceptance walkthrough

Use a new project directory on Studio2. This walkthrough starts at a normal macOS terminal, proceeds through a tagged GitHub checkout, and ends with the logs and checksums needed to reproduce the results. The commands use Git, Python, SSH, a browser, and Lulouchi. The first exercise trains on 128 real iNaturalist images. Elastic admission repeats the same images to extend the observation window. The checkpoint drill uses its own small synthetic regression task. [Official iNaturalist 2021 release](https://github.com/visipedia/inat_comp/tree/master/2021)

The historical three-Mac run and the local fault simulations below are separate records. The portable setup was also verified in a clean single-Mac environment with an archived copy of the official prefix. It produced 128 images and 16 updates. Record the new Studio2 run in a fresh directory and file the screenshots listed at the end.

## 1. Turn on and pair the three Macs

| Machine | Role | Link from Studio2 |
| --- | --- | --- |
| Studio2 | Coordinator and checkpoint owner | Local |
| Studio1 | Initial worker | Thunderbolt 4 |
| MacBook | Second worker for the fixed run, candidate for the elastic run | USB4. Studio1 and MacBook are each directly connected to Studio2. Retain measured bandwidth and latency for both links. |

On each Mac, open Terminal and run `uname -m`. Expect `arm64`. Install native Python 3.11, using the same patch version on all three machines. A Python.org installer works. Homebrew users can install `python@3.11`. Git may prompt for the Apple Command Line Tools installer. [Python macOS downloads](https://www.python.org/downloads/macos/)

~~~sh
uname -m
git --version
python3.11 -c 'import platform,sys; print(platform.python_version(), platform.machine(), sys.executable)'
~~~

If you operate remotely, use an existing trusted SSH connection to Studio2 and check `scutil --get ComputerName` before running setup. Confirm both worker links from that session. Keep a separate management connection to Studio2 while disconnecting a training cable for a fault drill.

In System Settings → General → Sharing, enable **Remote Login** for the training account on Studio1 and MacBook. Keep the MacBook on power with its lid open for the baseline. Note each worker's literal Thunderbolt Bridge address and base Python location. Use the destination address with the Studio2 interface scope for link-local IPv6. On Studio2, verify the SSH host key fingerprint against the worker's `/etc/ssh/ssh_host_ed25519_key.pub`. Add Studio2's existing public key to the worker account if needed. All commands in the remaining sections run in a terminal on Studio2 itself.

~~~sh
IFACE='bridge0'
STUDIO1='worker-account@studio1-address'
BOOK='worker-account@macbook-address'
STUDIO1_SOURCE='studio2-address-for-studio1'
BOOK_SOURCE='studio2-address-for-macbook'
STUDIO1_PY='/absolute/path/to/studio1/python3.11'
BOOK_PY='/absolute/path/to/macbook/python3.11'
BASE_PY="$(python3.11 -c 'import sys; print(sys.executable)')"
SHARED='/Users/Shared/lulouchi-studio2-acceptance'

# Use -F /path/to/ssh_config in the tests if you use a separate SSH config.
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -b "$STUDIO1_SOURCE" "$STUDIO1" "$STUDIO1_PY" --version
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -b "$BOOK_SOURCE" "$BOOK" "$BOOK_PY" --version
/sbin/ifconfig "$IFACE"
/sbin/route -n get "${STUDIO1##*@}"
/sbin/route -n get "${BOOK##*@}"
mkdir -p "$SHARED" && test -w "$SHARED"
ssh "$STUDIO1" 'mkdir -p /Users/Shared/lulouchi-studio2-acceptance && test -w /Users/Shared/lulouchi-studio2-acceptance'
ssh "$BOOK" 'mkdir -p /Users/Shared/lulouchi-studio2-acceptance && test -w /Users/Shared/lulouchi-studio2-acceptance'
~~~

Use `/sbin/route -n get -inet6` for IPv6. Require the selected interface for both routes. RC4 prepared jobs verify both destination routes against the same configured coordinator interface. If either route resolves over Wi-Fi or to a different interface, resolve the bridge routing before the three-node job. Keep both pairs of local and remote addresses in your private setup record. Screenshot the two successful checks using node labels and omit the address lookups.

## 2. Clone, install, and check MPS

Use GitHub release tag `v0.7.0rc4`. Compare its full commit ID with the one in the delivery receipt. Obtain the code on Studio2 and let `prepare sync` distribute the small workload and dataset. The worker environments receive the release wheel from Studio2.

~~~sh
mkdir -p studio2-acceptance && cd studio2-acceptance
ROOT="$PWD"
REF='v0.7.0rc4'
SOURCE_ROOT="$ROOT/source"
REPO='https://github.com/bluesbeyond/lulouchi-rc4-preview.git'
~~~

Confirm the tag and clone it over public HTTPS.

~~~sh
git ls-remote --exit-code --tags "$REPO" "refs/tags/$REF"
git clone --single-branch --branch "$REF" "$REPO" "$SOURCE_ROOT"
~~~

Verify the chosen checkout before building the wheel. Run the remaining setup from `studio2-acceptance` so each generated job and receipt goes into this exercise directory.

~~~sh
git -C "$SOURCE_ROOT" fsck --full
git -C "$SOURCE_ROOT" rev-parse HEAD
git -C "$SOURCE_ROOT" status --short
"$BASE_PY" -m venv .venv
source .venv/bin/activate
python -m pip wheel --no-deps --wheel-dir dist "$SOURCE_ROOT"
WHEEL="$ROOT/dist/lulouchi-0.7.0rc4-py3-none-any.whl"
shasum -a 256 "$WHEEL"
python -m pip install "$WHEEL" 'torch==2.7.1' 'torchvision==0.22.1' 'cloudpickle==3.1.2'
python -m pip check
python -m pip freeze --exclude lulouchi > requirements.lock
python -m lulouchi --version
python -m lulouchi train doctor
CASE="$SOURCE_ROOT/examples/three_mac_inaturalist"
~~~

Expect RC4, no broken requirements, and a successful MPS tensor check. On workers, `prepare env` will check Python and create the matching training environments. Use the pinned package versions and wheel checksum for any retry. If internet access is intermittent, download the locked dependencies using `python -m pip download -r requirements.lock -d wheelhouse`, copy the wheelhouse to the same absolute location, verify its file checksums on each Mac, and use `prepare env --wheelhouse`.

## 3. Download data and generate the jobs

If the coordinator already has the extracted dataset, set `INAT_TRAIN` to its local `train_mini` directory and run the following once. If the existing copy is on Studio1, run this prefix extraction there and copy the 128-file directory and SHA receipt to Studio2 over the verified direct link. Verify the receipt before preparing the job. Reuse existing verified full-dataset copies for the later complete-epoch test. The command copies 128 JPEGs in class and filename order, then records a per-file SHA-256 receipt. All topology runs must use this same copy. Its class count and bytes depend on the chosen input.

~~~sh
python "$CASE/prepare_case.py" download --images "$INAT_TRAIN"
shasum -a 256 -c prefix-sha256.txt
~~~

If starting from the public archive instead, run `python "$CASE/prepare_case.py" download` or add `--archive "$INAT_ARCHIVE"` for a verified local tar.gz. The streaming case stops after 128 JPEGs and reports three classes and 11,478,560 bytes for the archived prefix. A failed extraction leaves `prefix.partial`; keep it for inspection and retry in a fresh project.

~~~sh
python "$CASE/prepare_case.py" configure \
  --workspace "$SHARED" --interface "$IFACE" --base-python "$BASE_PY" \
  --worker "$STUDIO1" "$STUDIO1_SOURCE" "$STUDIO1_PY" \
  --worker "$BOOK" "$BOOK_SOURCE" "$BOOK_PY"
~~~

Add `--ssh-config /absolute/path/to/ssh_config` to `configure` when needed. Before a full epoch, inventory existing worker copies and compare their manifests. Use `prepare sync` to publish the required copy from Studio2 where the managed workspace lacks a verified version.

~~~text
studio2-acceptance/
├── source/                       tagged Git checkout
├── .venv/                        coordinator Python environment
├── dist/                         versioned release wheel
├── requirements.lock
├── prefix/<official-class>/*.jpg
├── prefix-sha256.txt
├── workload/model.py
├── job-single.json
├── job-pair.json
├── job-three.json
├── job-elastic-source.json       eight repetitions of the same prefix
├── pool-elastic.json             created after the environments are ready
├── job-elastic.json              created after the pair probe
├── pool-recovery-{three,pair}.json
├── job-recovery-{three,pair}.json
├── receipts/
└── runs/
~~~

The generated files under your exercise directory contain private network and interpreter information. Archive them locally. Capture this relative tree for sharing.

## 4. Measure the sample distribution and choose a topology

Start a second Studio2 terminal in the same directory and activate `.venv`. Run resource monitoring before starting training. Open `http://127.0.0.1:8791/` on Studio2. A third terminal can use `train monitor` and port 8794 to show the current training directory. Use the archived resource database and training ledger for matching timestamps.

~~~sh
# Resource terminal
python -m lulouchi monitor job-three.json --port 8791 --database receipts/resources.sqlite3
~~~

~~~sh
# Training terminal. Set pipefail before tee to preserve command failures.
set -o pipefail
for mode in single pair three; do
  cfg="job-$mode.json"
  python -m lulouchi prepare sync "$cfg" 2>&1 | tee "receipts/$mode-sync.log" || break
  python -m lulouchi prepare env "$cfg" --wheel "$WHEEL" --requirements requirements.lock \
    2>&1 | tee "receipts/$mode-env.log" || break
  python -m lulouchi prepare probe "$cfg" --run-dir "runs/$mode-probe" \
    2>&1 | tee "receipts/$mode-probe.log" || break
  python "$CASE/inspect_run.py" probe "runs/$mode-probe" --html "receipts/$mode-probe.html" \
    > "receipts/$mode-probe.json" || break
done
python "$CASE/inspect_run.py" compare runs/single-probe runs/pair-probe runs/three-probe \
  --min-gain 0.05 --html receipts/topology-comparison.html > receipts/topology-comparison.json
open receipts/pair-probe.html receipts/topology-comparison.html
~~~

Read the pair report first. It shows each candidate split, share, microbatch, data-loader wait, device compute, gradient arrival, and coordinator wait. The two-machine winner determines the baseline for the live-admission exercise. The three-machine probe repeats the same process with three ranks. Both multi-Mac probes add up to two timing-driven refinements around the best measured split and label each candidate’s origin. The comparison checks the dataset hash, code hash, environment key, seed, initial model and effective batch. Accept a larger pool on this short probe only if its slowest observed update beats the incumbent's fastest observation by the chosen margin. This is a conservative three-observation rule. Repeat close comparisons and confirm the whole-job elapsed time before using a larger pool for routine work.

Studio2, Studio1 and MacBook start at 4 / 3 / 1 samples, with physical microbatches 2 / 2 / 1. Treat this as the conservative starting allocation. Measure 5 / 2 / 1, 3 / 4 / 1, 4 / 2 / 2, and the timing-driven refinements. Each window uses the same initialization. The MacBook's samples and microbatch should rise only when its loaded link and gradient arrival leave usable headroom and total completed-update throughput improves. Keep role, route, sample share, wait, and thermal coverage in the receipt. Compare the reversed two-Mac roles separately before the three-Mac trial.

![Measured sample allocation and per-node timing for all three candidates in the historical Group A dual-Mac iNaturalist probe](../epoch-guide/images/pair-probe-distribution.png)

In the archived dual-Mac probe, `5+3` at microbatches `3+2` delivered 5.010 images/s with 1.319 s of coordinator wait. `4+4` at `2+2` delivered 4.855 images/s with 1.390 s of wait. `6+2` at `3+2` delivered 5.011 images/s with 1.330 s of wait. The saved winner was `6+2`, a 75/25 allocation, and its observed per-update throughput overlapped the `5+3` result. Report both candidates when the observations are this close. This archived pair establishes the diagnosis and the UI example. The Studio2 topology recommendation requires its own three matching probe runs.

For the acceptance comparison, run all three fits once and then repeat on representative data for a performance claim. For a subsequent ordinary job, start with the topology recommended by the short probe and retain single-Mac training as an option.

~~~sh
for mode in single pair three; do
  cfg="job-$mode.json"
  python -m lulouchi train fit "$cfg" --run-dir "runs/$mode-fit" \
    2>&1 | tee "receipts/$mode-fit.log" || break
  python "$CASE/inspect_run.py" fixed "runs/$mode-fit" --expect-samples 128 \
    | tee "receipts/$mode-summary.json" || break
done
~~~

For each topology, verify 128 images and 16 updates at effective batch 8. The fixed fit ledger provides committed counts. The elastic and adaptive ledgers add verifiable sample positions. The training `fit` backend fixes membership at launch. Use a new run directory when rerunning a probe or fit. The exercise measures system behavior and training loss on the prefix.

~~~sh
# Training monitor terminal. Change the run directory for each capture.
python -m lulouchi train monitor --run-dir runs/three-fit --port 8794 --resource-port 8791
cat runs/three-probe/selection.json
~~~

Open `http://127.0.0.1:8794/`. Capture the three-node probe and its measured shard plan, then capture the completed fit. Save the two monitor views during the same interval. When the resource view uses base Python on a worker, it may report hardware independently of MPS readiness. For the next phases use `pool-elastic.json`, which points at each prepared interpreter.

![Archived native resource dashboard showing all three Macs online, with memory and GPU observations during an earlier training run](images/archive-resources.png)

### Measure the overhead before claiming speedup

The Group A FashionMNIST run took 3.69 s on one M3 and 11.20 s on the fixed pair. The COCO run took 14.31 s and 24.22 s respectively. The Group A iNaturalist pair had a 1.63 s median update and spent about 1.35 s waiting after the local backward pass. Its worker exchanged about 176 MB of weights and 176 MB of gradients per update at effective batch 8. These measurements identify communication and synchronization as the first bottlenecks to investigate in that small run.

Keep the total work, sample order, initialization, effective batch, checkpoint durability and quality checks constant. Report steady-state update time and whole-job elapsed time separately. Retain network bytes, serialization time, data loading, per-node compute, gradient return, and coordinator wait. These intervals may overlap. Find the region where multi-Mac execution helps by repeating the sweep across representative workload sizes. Use the same single-Mac comparison for each size.

## 5. Admit the MacBook and exercise trial rollback

Prepare and qualify the full pool before any disconnect. The longer workload repeats 128 JPEGs eight times, with at most 96 updates and 768 committed exposures at effective batch 8. Run one qualification probe while all devices are present. Its saved plan associates the dataset, code, environment, batch and initial weights with the participating device fingerprints. The live job verifies the candidate against that record, then applies the measured trial and rollback decision. A healthy but slower candidate can be rejected normally. Every new device needs preparation and qualification before it is offered to a live job.

~~~sh
python -m lulouchi prepare sync job-elastic-source.json
python -m lulouchi prepare env job-elastic-source.json --wheel "$WHEEL" --requirements requirements.lock
python -m lulouchi prepare probe job-elastic-source.json --run-dir runs/elastic-full-qualification
python "$CASE/prepare_case.py" elastic
python "$CASE/prepare_case.py" recovery
~~~

Restart the resource monitor in its own terminal using `pool-elastic.json` and the same receipt database. For each scenario start a new elastic run directory and point the training monitor at it. In a second terminal, enable the MacBook after the pair reaches the waiting phase. Keep the Studio1 link and the terminal on Studio2 connected.

~~~sh
python -m lulouchi pool set pool-elastic.json MacBook off
python -m lulouchi train elastic job-elastic.json --run-dir runs/elastic-join \
  2>&1 | tee receipts/elastic-join.log
~~~

~~~sh
# Second terminal once training shows that the pair baseline is ready
python -m lulouchi pool set pool-elastic.json MacBook auto
~~~

| Run | Physical action | Expected evidence in RC4 |
| --- | --- | --- |
| `elastic-join` | Enable the pre-paired MacBook. Leave both links connected. | `waiting → probing → probe_ready → trial`. Save `admitted` and the measured gain, or `reverted` and the reason. A successful trial update remains committed. |
| `elastic-trial-drop` | Start a fresh run, set MacBook `off`, enable when waiting, then unplug **only** its training cable after `trial` appears. Reconnect after the fallback is visible. | A candidate link error in an uncommitted trial backward triggers `reverted`. The original pair retries from `next_sample` and keeps going. If failure occurs during candidate preparation, it can report `skipped`; repeat to reach the trial fault. If the admission decision happened before the plug was pulled, record the run as a post-admission outage. |
| `elastic-admitted-drop` | Start a fresh run and wait for `admitted`. Pull only the MacBook cable. | A recognized candidate transport loss before the optimizer update emits `reverted` with `from_phase: admitted`, the retry sample range, and the original two active nodes. The pair finishes from the last committed position. If the candidate never reaches `admitted`, record the drill as unexercised. A health, model or protocol error can still stop the job. The live membership option allows operator removal after admission at the next optimizer boundary. |
| `elastic-studio1-drop` | Start a dedicated trial, leave the candidate excluded, and disconnect Studio1 during baseline training. | Failure stops the job. The initial worker cannot be removed live by this entry point. Recover the link and relaunch into a fresh directory, or start the independent Studio2 baseline. |

Use the resource page to capture the worker's offline and online state. Keep the training page or ledger beside it to establish whether the loss happened at `probing`, `trial`, or `admitted`. Take the screenshot after both pages update. Verify that the timestamps and sample boundary agree with the retained evidence.

~~~sh
python "$CASE/inspect_run.py" fixed runs/elastic-join | tee receipts/elastic-join-summary.json
python "$CASE/inspect_run.py" fixed runs/elastic-trial-drop | tee receipts/elastic-trial-drop-summary.json
python "$CASE/inspect_run.py" fixed runs/elastic-admitted-drop | tee receipts/elastic-admitted-drop-summary.json
~~~

For a completed transport-loss drill, check for 768 committed samples in 96 updates. The first update after `reverted` should begin at the event's `next_sample`. The ledger should include the earlier three-node updates exactly once. This exercise supports one optional device. If enough full updates remain, an enabled candidate can go through another probe and trial when it returns.

### Archived three-Mac view

The earlier three-Mac iNaturalist run used Studio1 as coordinator. It accepted the MacBook and committed 60,000 images in 25 updates. Its two measured windows were 360.37 and 432.94 images/s. The run used a fixed effective batch of 2,400 and a different workload budget. This measured growth was from two Macs to three. Keep its timings separate from the new acceptance run.

![Historical training monitor waiting for the prepared MacBook while the original pair continues](images/archive-waiting.png)

![Historical three-Mac trial in the training monitor, with recorded shard allocations and the next sample boundary](images/archive-trial.png)

![Actual historical training ledger showing the MacBook admitted, 60,000 images covered, and the two measured windows](images/archive-admission.png)

## 6. Checkpoint recovery on a fixed topology

The three-rank recovery fixture keeps the effective batch at 12 and offers physical microbatches 3, 6, and 12. It checkpoints every four updates and carries 960 deterministic observations across 80 updates. Its throughput describes this separate fixture. `train adaptive` keeps worker membership fixed and can retry selected link failures and restore a verified checkpoint. The generated two-rank fixture supports a fresh run when the MacBook must stay offline.

~~~sh
cfg=job-recovery-three.json
run=runs/recovery-link
python -m lulouchi train adaptive "$cfg" --run-dir "$run" \
  2>&1 | tee receipts/recovery-link.log
~~~

Open the adaptive training page with `train monitor --run-dir runs/recovery-link`. Wait until a nonzero cursor appears. Briefly disconnect the MacBook training cable and reconnect after a retry is recorded. On completion, inspect the latest and previous checkpoint hashes and the committed ranges. A long outage can exhaust three reconnect attempts. Use a separate directory, `runs/recovery-exhausted`, to deliberately hold the worker offline until `recovery_exhausted`, then reconnect it and rerun the exact original command and directory. If a driver, route, or health error is treated as fatal, keep that error in the private receipt and restore the required conditions before resuming. Restarting with changed membership uses `job-recovery-pair.json` and a fresh directory because topology participates in run identity.

~~~sh
python -m lulouchi train adaptive "$cfg" --run-dir "$run" --status
python "$CASE/inspect_run.py" adaptive "$run" --expect-samples 960 | tee receipts/recovery-link-summary.json
~~~

For a controller interruption drill, stop the **dedicated adaptive job** from its own Studio2 terminal with Control-C after a checkpoint. Keep Studio2 powered and accessible. Check that the writer is gone, then reissue the same command with the original configuration and run directory. Verify the checkpoint hash and continuous sample ledger after completion. If Studio2 itself powers off or its optimizer process exits, no worker takes over. When Studio2 and its storage come back, an adaptive job can be manually resumed from a verified local checkpoint. The elastic job needs a fresh run. Controller failover is outside this acceptance scope.

![Local MPS fault drill result showing bounded retries, interruption, and a verified 960-sample restart](images/fault-simulation.png)

The local fault drill injected a worker-link error into the training entry point. Retries exhausted at 48 committed samples. After restoring the original job, terminating its dedicated supervisor left 96 samples committed. Reissuing the unchanged job completed 960 samples in 80 updates and both retained checkpoint hashes verified. Separate local elastic tests exercised candidate trial loss and post-admission loss. Complete the cable disconnect drills above to capture the new three-Mac hardware evidence.

## 7. Record and capture the whole run

Use a separate, clean Terminal window for captures. Keep the mount path, account name, actual hostname, private repository credentials, IP addresses, SSH keys, and raw arguments outside the selected region. In zsh use `PROMPT='studio2 $ '; RPROMPT=''` in the capture terminal. Use Control-Command-Shift-4 to copy a selected region to the clipboard, or Command-Shift-4 to save it to a file. The read-only `inspect_run.py` report omits paths and real host identifiers.

| Screenshot | Capture from your Studio2 session |
| --- | --- |
| `01-git-and-install` | Verified commit, `pip check`, version, and MPS canary. Crop process paths. |
| `02-links` | Studio1 and MacBook SSH/Python checks and the intended topology. Use role labels and crop the literal address output. |
| `03-data-and-tree` | The 128-image and class-count receipt, local relative project tree, and matching data hashes. |
| `04-single` | Single-node fit and its 128-image receipt. |
| `05-pair` | Pair probe and fit, including the measured shard allocation. |
| `06-three-resources` and `06-three-training` | Both pages during the same fixed three-node interval, then completion. Collect node online status, available memory, GPU/CPU, sample counts and throughput. |
| `07-join` | Waiting, probe-ready, trial, and admission or measured rejection. Save gain, noise threshold, and sync wait. |
| `08-trial-drop` | MacBook offline, `reverted`, and the pair continuing at the same uncommitted sample. |
| `09-admitted-drop` | Three ranks admitted, then disconnected; capture the last committed step, the revert event and the original pair continuing. |
| `10-checkpoint-recovery` | Retry, exhaustion or reconnect, resumed cursor, final count, and checkpoint verification. Include the controller interruption drill as a separate capture. |
| `11-archive` | Final sanitized receipt matching the run IDs, checkpoint digest and screenshot names. |

Run `python "$CASE/inspect_run.py" resources receipts/resources.sqlite3` for a path-free excerpt of the resource database. The native dashboard is sampled about every five seconds. Use resource timestamps and the run's UTC window to align readings. The GPU and CPU percentages describe the whole system. Report missing readings and treat the initial burst separately. Keep the raw logs, both databases, the job files, Git commit, wheel SHA, checksums, and screenshots on Studio2. Share only screenshots and sanitized receipts. Keep the fixed and elastic iNaturalist comparisons and the adaptive recovery fixture in distinct run directories.

For the next workloads, [prepare data from the coordinator](NEXT-DATA.md). The preparation checklist covers reuse of existing copies, archive integrity, per-worker manifests, and the evidence required before a case is presented as an epoch benchmark.

## What this walkthrough tests about the framework

This exercise uses a normal terminal and browser to verify the versioned setup, local data copies, measured shard selection, optimizer ownership, checkpoints, and sample ledger. Compare those outcomes against a plain Git/SSH/PyTorch script using the same seed, data, and effective batch. Record time to the first successful update, intervention count, lost work, duplicate committed samples, and runtime overhead.

On the Group B hardware, collect a new receipt for candidate transport loss after admission and for operator removal followed by re-admission. The candidate changes take effect at update boundaries. Resume across a changed initial topology needs a separate run. Use the [full-epoch pressure and performance guide](../manual/appendix.md) for the comparison design. Publish the demonstrated elasticity in the general handbook after the new three-Mac run confirms it.
