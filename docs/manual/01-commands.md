# 1. Install, configure and operate Lulouchi

## What the framework does

For an existing project, the [code integration guide](01-code.md) traces the Python wrapper, prepared workload adapter, gradient exchange and update boundary. The [examples index](../../examples/README.md) links each runnable case to the original model source.

Lulouchi runs on Apple Silicon with native Python, PyTorch and MPS. The prepared coordinator starts workers in their Python virtual environments over OpenSSH and exchanges gradients over dedicated SSH streams. The browser pages read data served by local Python. Installation downloads source from GitHub and dependencies from the Python package index. This public preview can be cloned over HTTPS without signing in. Once installed and the data are staged, training and replay use the local files and the links between the Macs. There are no AI service accounts, model API credentials, agent tools, cluster launchers, or distributed process groups in this fixed workflow.

| Task | Command | What is written or changed |
|---|---|---|
| Verify the interpreter and the GPU | `lulouchi train doctor` | Python, PyTorch and a real MPS calculation |
| Create a small training project | `lulouchi train init first-run` | A model, a pool config and a normal Python training script |
| Check the selected pool | `lulouchi train status pool.toml` | A receipt listing the actual participants |
| Run an existing script | `lulouchi train run --run-dir runs/first pool.toml train.py` | Session and metrics if the script calls `record_step` |
| Stage a prepared case | `lulouchi prepare sync job.json` | Verified code and dataset copies in the local workspaces |
| Install matched prepared environments | `lulouchi prepare env job.json --wheel "$WHEEL" --requirements "$LOCK"` | Environment identity and interpreter per worker |
| Measure starting allocations | `lulouchi prepare probe job.json --run-dir runs/probe` | Candidate split, physical batch, memory, throughput and wait records |
| Train from the selected allocation | `lulouchi train fit job.json --run-dir runs/fit` | Committed updates, resources and the final checkpoint |
| Use checkpointed physical-batch adjustment | `lulouchi train adaptive adaptive.json --run-dir runs/adaptive` | Verified checkpoints, sample ledger and recovery events |
| Start with two prepared ranks and offer the MacBook | `lulouchi train elastic job-elastic.json --run-dir runs/elastic` | Probe, trial, acceptance, removal and fallback records |
| View a recorded run | `lulouchi train monitor --run-dir runs/fit --mode replay` | Local browser views for the archived data |

An effective batch is the sample set used by one optimizer update. Each node's shard is its share of that set. A physical microbatch is the number of samples actually presented to that node in one forward and backward pass. Several microbatches can contribute to the same update. Keep the same effective batch and sample sequence across a performance comparison. Use the probe to choose physical sizes for the specific workload and devices.

## Heat and ventilation under sustained MPS load

High-load MPS probes and long GPU training runs can generate considerable heat, especially on a MacBook. Use a firm, stable surface with good airflow. Keep vents clear and keep the laptop off bedding, cushions and other soft surfaces. Keep liquids, moisture and anything that can create condensation away from the enclosure and vents. Apple specifies an ambient operating range of **10–35 °C (50–95 °F)** for Mac laptops. The specifications for the M2 Max MacBook Pro and the M2 Ultra Mac Studio give the same range. This is the temperature of the air around the computer. Check the operating requirements for your exact model. [Apple laptop temperature and ventilation guidance](https://support.apple.com/en-us/102336) · [MacBook Pro specifications](https://support.apple.com/en-gb/111838) · [Mac Studio specifications](https://support.apple.com/en-ie/111835) · [Mac Studio safety guide](https://support.apple.com/en-nz/guide/mac-studio/apd9b8f7aa11/mac)

Check each node before a high-load probe and watch its internal GPU and CPU sensor trends during the fit. Apple advises reducing CPU and GPU work at macOS thermal state `serious` and minimizing activity at `critical` so the device can cool. Stop the fit from its terminal if thermal pressure reaches these levels or macOS issues a temperature warning. Check airflow and room temperature before resuming from a verified checkpoint. [Apple thermal states](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.enum) · [Checkpoint and thermal recovery](08-recovery.md)

## Create a lab and obtain the release source

On the coordinator, install the same native Python 3.11 release you intend to use on the workers. The example environment was checked on Python 3.11.9. Use Terminal and confirm that `uname -m` prints `arm64`. [Python for macOS](https://www.python.org/downloads/macos/)

~~~sh
uname -m
python3.11 --version
mkdir -p lulouchi-lab
cd lulouchi-lab
export LAB="$PWD"
export REF=v0.7.0rc5
mkdir -p "$LAB/receipts"
~~~

Choose one of the following source routes. Both start from the [RC5 GitHub release](https://github.com/bluesbeyond/lulouchi-rc4-preview/releases/tag/v0.7.0rc5).

### Git clone

If Git is missing, install the Apple Command Line Tools. Set `LULOUCHI_REPO` before this block if you use a mirror that carries the release tag. [GitHub cloning guide](https://docs.github.com/en/repositories/creating-and-managing-repositories/cloning-a-repository)

~~~sh
git --version
export SOURCE="$LAB/source"
export REPO="${LULOUCHI_REPO:-https://github.com/bluesbeyond/lulouchi-rc4-preview.git}"
git ls-remote --exit-code --tags "$REPO" "refs/tags/$REF"
git clone --single-branch --branch "$REF" "$REPO" "$SOURCE"
test "$(git -C "$SOURCE" rev-parse "$REF^{commit}")" = "$(git -C "$SOURCE" rev-parse HEAD)"
git -C "$SOURCE" rev-parse HEAD > "$LAB/receipts/source-commit.txt"
git -C "$SOURCE" status --short
~~~

The last command prints nothing on a clean checkout.

### Source archive

Download `lulouchi-0.7.0rc5-source.tar.gz` and `SHA256SUMS` from the release assets. Set `RC5_DOWNLOADS` to their directory. Stop if the checksum check fails.

~~~sh
export RC5_DOWNLOADS="${RC5_DOWNLOADS:-$HOME/Downloads}"
archive="lulouchi-${REF#v}-source.tar.gz"
(
  cd "$RC5_DOWNLOADS" &&
  awk -v asset="$archive" '$2 == asset {print; found=1} END {exit !found}' SHA256SUMS |
    shasum -a 256 -c -
) &&
tar -xzf "$RC5_DOWNLOADS/$archive" -C "$LAB" &&
export SOURCE="$LAB/lulouchi-${REF#v}" &&
grep -Eq '^[a-f0-9]{40}$' "$SOURCE/RELEASE_COMMIT" &&
cp "$SOURCE/RELEASE_COMMIT" "$LAB/receipts/source-commit.txt"
~~~

The checksum-verified archive carries the Git commit in `RELEASE_COMMIT`. Keep the recorded commit with your run.

## Install and verify

~~~sh
export BASE_PY="$(python3.11 -c 'import sys; print(sys.executable)')"
"$BASE_PY" -m venv "$LAB/.venv"
source "$LAB/.venv/bin/activate"
python -m pip wheel --no-deps "$SOURCE" -w "$LAB/dist"
export WHEEL="$LAB/dist/lulouchi-0.7.0rc5-py3-none-any.whl"
python -m pip install "$WHEEL" -r "$SOURCE/docs/manual/requirements.txt"
python -m pip check
export LOCK="$LAB/requirements.lock"
python -m pip freeze --exclude lulouchi > "$LOCK"
shasum -a 256 "$WHEEL" > "$LAB/receipts/wheel.sha256"
lulouchi --version
lulouchi train doctor
~~~

Expected results are `0.7.0rc5`, no broken requirements, and a working MPS tensor calculation. A successful CPU import alone does not establish MPS readiness. To set up an offline worker, put a wheelhouse with the exact locked dependencies at the same absolute location on each Mac and pass `--wheelhouse /your/path` to `prepare env`.

![Clean installation and MPS receipts in a terminal](images/01-install.png)

## Run on one Mac

~~~sh
cd "$LAB"
lulouchi train init first-run
cd first-run
lulouchi train status pool.toml
mkdir -p receipts
set -o pipefail
lulouchi train run --run-dir runs/single pool.toml train.py 2>&1 | tee receipts/single.log
lulouchi train monitor --run-dir runs/single --mode replay
~~~

The starter prints three updates with one active MPS node. In the browser use [the training page](http://127.0.0.1:8794/training) and [the resource replay](http://127.0.0.1:8794/resources). Stop the viewer with Control-C. Closing the browser has no effect on training. Use `--mode live` for an active recorded run and `--mode auto` for the live-to-replay transition. The archive stays in the run directory.

To run a real workload from your own project, use its model as the factory for a prepared job. Declare the sample and loss contract. Preserve the original forward, targets, loss denominators and optimizer. If your Python script owns the full loop, use `train run` and record updates with `record_step`; select the managed `train adaptive` entry when you want the framework to own checkpoint/retry and physical-batch decisions.

## Pair a worker and check the route

In System Settings → General → Sharing on the worker, enable Remote Login for the training account. Verify the worker's SSH fingerprint in its own terminal using `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`. From the coordinator, use the verified account and add your public key through your usual SSH pairing process. Give each worker a stable alias in your SSH config. Use `BatchMode` to detect a route or authentication problem before training. [SSH on macOS](https://support.apple.com/guide/mac-help/allow-a-remote-computer-to-access-your-mac-mchlp1066/mac) · [Thunderbolt networking](https://support.apple.com/guide/mac-help/connect-two-mac-computers-ip-thunderbolt-mchld53dd2f5/mac)

~~~sh
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes training-worker   'uname -m; command -v python3.11'
/sbin/route -n get WORKER_IP
~~~

Substitute the literal bridge address for `WORKER_IP`. For link-local IPv6, use `/sbin/route -n get -inet6 'fe80::2%bridge0'` with the worker's actual address and the coordinator's interface. In shell arguments and prepared-job JSON, write the scope with one percent sign. OpenSSH configuration can use an escaped `%%` inside `HostName`. In prepare jobs, use the absolute worker Python path printed above. For plain `train run`, install the locked PyTorch and Lulouchi wheel on the worker and substitute the absolute worker environment interpreter in `pool.toml`. Start with this config pattern and preserve your single-node copy.

~~~toml
[model]
file = "model.py"
factory = "build_model"

[cluster]
workers = [{name = "Worker", host = "training-worker", python = "/absolute/venv/bin/python"}]
shard_weights = [1, 1]
timeout_seconds = 120
~~~

Run `lulouchi train status pool.toml` again. The script starter can be replayed in a fresh `runs/pair` directory. The real-data probe and local data synchronization are demonstrated in Chapter 2.

## Inspect or pause a run

~~~sh
lulouchi train adaptive adaptive.json --run-dir runs/adaptive --status
lulouchi train adaptive adaptive.json --run-dir runs/adaptive --pause
lulouchi train adaptive adaptive.json --run-dir runs/adaptive
lulouchi train monitor --run-dir runs/adaptive --mode replay
~~~

The pause waits for a completed update and checkpoint. Run the original command with the same configuration and directory to resume. For a new experiment, start in a new run directory. A typical layout is shown below.

~~~text
lulouchi-lab/
  source/              Git checkout
  .venv/               local interpreter and tools
  dist/                release wheel
  requirements.lock    matched dependency versions
  receipts/            Git commit and wheel digest
  first-run/           model, pool and Python script
    runs/single/       training.sqlite3 and resources.sqlite3
~~~

Save raw logs, dataset/weight checksums and checkpoints locally. When sharing a screenshot, hide account names, absolute account-directory paths, addresses and credentials. A terminal with a neutral prompt such as `PROMPT='lab $ '; RPROMPT=''` is convenient. Live collection samples the system. A replay can also show per-step measurements from a case such as wall time and MPS memory. Missing measurements remain empty.

## Qualify backend numerics with `misc`

Enable only the compatibility checks relevant to your workload, then run `lulouchi prepare env` on the coordinator and every configured worker through the prepared job. For TOML the configuration is:

~~~toml
[misc]
checks = ["mps_mask_count"]
~~~

For JSON, use `"misc": {"checks": ["mps_mask_count"]}`. Replace the list entry with `mps_linear_rows` for long matrix-reduction workloads, or list both when a workload uses both. The results are recorded under each node's `misc` field in the prepared environment receipt. Review them again when changing the device, OS or runtime. Use the stored compatibility decision to qualify the real physical microbatch before timing.

| Check | What it finds | Workload response |
| --- | --- | --- |
| `mps_mask_count` | Some MPS integer counts disagree with the expected valid pixel count. Both tested Macs reported 16,909,312 for a mask with 16,909,311 valid pixels. | The segmentation adapter counts the CPU mask exactly, compares it to the registered denominator before the optimizer step, and stops that update on mismatch. |
| `mps_linear_rows` | Some MPS versions return incorrect linear gradients at large reduction lengths despite an accurate forward loss. | The YOLOS example applies the qualified row bound to its actual token count. Adjust the physical microbatch, keep the configured effective batch, and compare full-model gradients against CPU again. |

These setup checks record backend behavior. The case adapter owns the concrete counting or microbatch mitigation. A passing synthetic fixture complements the matching, loss and gradient checks on actual model inputs. Keep the original model graph and loss coefficients. Withdraw timings recorded with a failed numerical check. [Detailed compatibility notes](../../lulouchi/misc/README.md)

The introductory iNaturalist case records background processes while still checking headroom, memory pressure, swap and MPS readiness. For controlled performance measurements use the default strict process check or the separate `lulouchi train preflight pool.toml --verify-idle` check. Its receipt helps explain whether a machine was ready to serve as an isolated benchmark.
