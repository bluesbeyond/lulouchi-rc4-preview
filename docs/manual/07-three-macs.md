# 7. Group B. Add and remove a MacBook

Use the Mac with direct cables to both workers as coordinator. In this setup, Studio2 opens both links. Studio1 is the initial worker. The MacBook is the candidate. Give the laptop a ventilated work surface and watch its internal GPU temperature and thermal pressure during the short probe and full fit. [Heat and ventilation guidance](01-commands.md#heat-and-ventilation-under-sustained-mps-load) · [Full three-Mac setup and cable drills](../three-mac-acceptance/README.md)

~~~text
Studio1          Studio2 coordinator          MacBook
   └── Thunderbolt 4 ──┘       └── USB4 ────────┘
~~~

## Step 1. Verify both worker routes and prepare all three nodes

On each worker, enable Remote Login and verify Python as in Chapter 1. Verify SSH host keys on the coordinator. The `configure` command accepts worker SSH destinations with literal IPs, the corresponding bridge source IP on Studio2, and each worker's absolute base Python. Create the shared workspace on all three Macs. Reuse the verified prefix from Chapter 2. The [full pairing walkthrough](../three-mac-acceptance/README.md#1-turn-on-and-pair-the-three-macs) shows how to look up and verify each value before running the commands below.

~~~sh
export STUDIO1_DEST=worker-account@169.254.30.2
export STUDIO1_SOURCE=169.254.30.1
export STUDIO1_PY=/absolute/path/to/studio1/python3.11
export MACBOOK_DEST=worker-account@169.254.30.3
export MACBOOK_SOURCE=169.254.30.1
export MACBOOK_PY=/absolute/path/to/macbook/python3.11

mkdir "$LAB/inat-three"
cp -R "$INAT_JOB/prefix" "$INAT_JOB/prefix-sha256.txt" "$LAB/inat-three/"
cd "$LAB/inat-three"
shasum -a 256 -c prefix-sha256.txt
python "$INAT_TOOLS/prepare_case.py" configure --workspace "$SHARED" --interface bridge0 \
  --base-python "$BASE_PY" \
  --worker "$STUDIO1_DEST" "$STUDIO1_SOURCE" "$STUDIO1_PY" \
  --worker "$MACBOOK_DEST" "$MACBOOK_SOURCE" "$MACBOOK_PY"

for mode in single pair three elastic-source; do
  cfg="job-$mode.json"
  lulouchi prepare sync "$cfg" || break
  lulouchi prepare env "$cfg" --wheel "$WHEEL" --requirements "$LOCK" || break
  lulouchi prepare probe "$cfg" --run-dir "runs/$mode-probe" || break
done
lulouchi train fit job-three.json --run-dir runs/three-fit
python "$INAT_TOOLS/inspect_run.py" fixed runs/three-fit
~~~

Replace the six example worker variables before using the block. In the preparation loop, stop at the first error and fix it before starting `train fit`. The probe binds data, environment, initial state and device fingerprints. The MacBook cannot join with a registration for a different machine or dataset. Prepare a new device and qualify it first. A real link-rate check is useful because port shape alone does not identify USB4 or Thunderbolt performance.

For a fixed three-Mac performance test, use the full dataset with the original workload and the same coordinator and effective batch as the recorded pair. Qualify fresh three-way layouts with the [full-epoch procedure](acceptance.md#qualify-the-full-epoch-layout). Set the memory target on each rank and inspect the measured percentages using that Mac's capacity. A 60% target is about 115 GiB on a 192 GiB Mac and 58 GiB on a 96 GiB Mac. Compare the completed epoch against the matching pair. The 128-image fixed exercise is the setup check for training and replay.

### Run a fixed three-Mac full epoch

Copy `job-three.json` to `job-epoch-three.json`. Set `prepare.dataset` to the existing complete `train_mini` directory. Keep the same seed, model, optimizer, loss and loader settings as the paired job. Remove the tutorial's 4 GiB `training.mps_limit_bytes` and its `training.preflight` override. Set `training.physical_memory_target` to `0.60`. Put the coordinator first and the 96 GiB worker third in the shard and microbatch arrays. Set `probe.windows` to `2`, `probe.sample_offsets` to `[0, 250000]`, `probe.seconds` to `600`, and `probe.min_gain` and `probe.refinements` to `0`.

Use the table to seed the short probe on this machine group. Enter the first row in `training.shards` and `training.microbatches`. Enter the rest in `probe.candidates` objects with `shards` and `microbatches` keys. The test used `[288, 240, 176]` as `training.micro_limits`. Each layout processes 1,280 samples per update.

| Candidate shards | Physical microbatches |
| --- | --- |
| 560 + 480 + 240 | 280 + 240 + 120 |
| 560 + 464 + 256 | 280 + 232 + 128 |
| 576 + 448 + 256 | 288 + 224 + 128 |
| 528 + 480 + 272 | 264 + 240 + 136 |
| 512 + 448 + 320 | 256 + 224 + 160 |
| 512 + 432 + 336 | 256 + 216 + 168 |

~~~sh
lulouchi prepare sync job-epoch-three.json
lulouchi prepare env job-epoch-three.json --wheel "$WHEEL" --requirements "$LOCK"
# Start the resource monitor in a second terminal before the required probe.
lulouchi prepare probe job-epoch-three.json --run-dir runs/epoch-three-probe
python "$INAT_TOOLS/inspect_run.py" probe runs/epoch-three-probe --html receipts/epoch-three-probe.html
~~~

Verify that the selected candidate has measured values for all three ranks and meets the 55%–65% band before starting the epoch. If any node misses the target band or hits its MPS allocator limit, retune and use a fresh probe directory.

~~~sh
/usr/bin/time -p lulouchi train fit job-epoch-three.json --run-dir runs/epoch-three-fit
python "$INAT_TOOLS/inspect_run.py" fixed runs/epoch-three-fit --expect-samples 500000
lulouchi train monitor --run-dir runs/epoch-three-fit --mode replay
~~~

### RC5 fixed three-Mac result

Studio2 coordinated both the recorded pair and the fixed three-Mac epoch. The three-Mac probe measured six layouts and selected shards 512+432+336 with physical microbatches 256+216+168. The average physical peaks were 61.9%, 59.4% and 56.9% on the three ranks. The selected short probe measured 257.48 images/s with 1.210 s of coordinator wait.

| Topology | Training images/s | Fit command wall time | Last-update loss |
| --- | ---: | ---: | ---: |
| Two Macs | 219.82 | 2,290.50 s | 8.965106 |
| Three Macs | 248.51 | 2,028.31 s | 8.901502 |

Adding the MacBook raised whole-epoch throughput by 13.05% and saved 262.19 s (11.45%). The three-Mac run committed all 500,000 images over 391 updates. It rolled back two workload changes, at cursors 12,800 and 241,920, when the trial increased update time. The final sample ledger and checkpoint matched.

The Mac Studio setup used temporary supplemental cooling. The MacBook used its built-in cooling. The laptop's peak recorded internal CPU and GPU sensor readings were 98.4 °C and 102.9 °C, respectively. Its available macOS thermal-pressure samples were nominal. These are measurements from this setup. Use the ambient range and thermal-state actions in [Chapter 1](01-commands.md#heat-and-ventilation-under-sustained-mps-load) when deciding how to operate your Macs.

## Step 2. Start on two Macs and offer the MacBook

~~~sh
python "$INAT_TOOLS/prepare_case.py" elastic
lulouchi pool set pool-elastic.json MacBook off
lulouchi train elastic job-elastic.json --run-dir runs/elastic-join
~~~

In another terminal from the same directory, wait for **Waiting for candidate** in the training view (phase `waiting`). Then offer the already qualified MacBook.

~~~sh
lulouchi train monitor --run-dir runs/elastic-join --mode auto
# In a separate shell after the baseline is recorded
lulouchi pool set pool-elastic.json MacBook auto
~~~

The pair keeps training while the candidate gets its own short probe. The framework tries the candidate on the live job only after the probe. A trial with stable speed improvement can be admitted. A slow trial returns to the pair. The effective batch is fixed. This example repeats a 128-image prefix for up to 96 updates so the trial can be observed. Those repetitions are exposures.

## Step 3. Exercise removal and return

Once the training view says **Admitted**, run `lulouchi pool set pool-elastic.json MacBook off`. With live membership enabled in this case, the coordinator finishes the current update and emits `removed`. Open **Recorded membership events** to inspect previously committed changes. Check that the next update begins at that event's `next_sample` and that the original pair continues. When it does, use `MacBook auto` again; the candidate needs enough remaining steps to repeat its measured trial. For a link fault drill, unplug only the candidate's training cable after admission and keep Studio2 reachable. On a recognized candidate transport loss before the update, the original pair retries the uncommitted sample range. A returning candidate must pass the short trial again.

`train elastic` controls one prepared optional member. Initial workers and the coordinator stay part of the job's topology. Use the separate adaptive recovery drill for a coordinator interruption or fixed membership resume. The new operator removal and re-admission behavior is verified by the deterministic regression. The screenshots below are real archived admission evidence from an earlier release; execute the new cable and operator drills on the Group B hardware to obtain matching receipts.

![Archived three-Mac admission with the original pair's measured baseline and the admitted MacBook](../three-mac-acceptance/images/archive-admission.png)

![Archived resource pool during the three-Mac run](../three-mac-acceptance/images/archive-resources.png)
