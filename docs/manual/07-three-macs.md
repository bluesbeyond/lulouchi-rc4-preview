# 7. Group B. Add and remove a MacBook

Use the Mac with direct cables to both workers as coordinator. In this setup, Studio2 opens both links. Studio1 is the initial worker. The MacBook is the candidate. The Group A two-Mac benchmarks are recorded separately. [Full three-Mac setup and cable drills](../three-mac-acceptance/README.md)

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
