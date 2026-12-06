# First setup with iNaturalist 2021

Start with 128 real images from the public iNaturalist 2021 training archive. Run once on the coordinator, add one worker, then repeat with a second worker if available. Each Mac reads a verified local copy of the images. The test uses an untrained ResNet-50 and 16 updates per run at effective batch 8. It checks installation, the network, MPS, and the run artifacts. It produces training loss and throughput for the prefix. [Official iNaturalist 2021 release](https://github.com/visipedia/inat_comp/tree/master/2021)

For three Macs, open the [Studio2 walkthrough](../three-mac-acceptance/README.md). Studio2 is the coordinator and opens both SSH connections, one to Studio1 and one to the MacBook. Verify the account and address on each worker, reusing an existing verified host key when it matches. A shell opened from Studio1 into a worker runs commands on that worker.

| Link | Acceptance assumption |
| --- | --- |
| Studio2 to Studio1 | Thunderbolt 4 |
| Studio2 to MacBook | USB4 with throughput reported near the Thunderbolt 4 link. Use it in the same probe plan and retain its actual measured speed and latency. |

Commands use Apple Silicon macOS, a native arm64 Python 3.11, Git, SSH, and a browser. Set up each Mac in an ordinary Terminal window. Managed Python environments are standard virtual environments. The first run uses pip's package index. Keep enough free disk space for the PyTorch wheels and two small model checkpoints per machine used as coordinator.

## 1. Install Python and pair the Macs

On each Mac, run `uname -m` and confirm `arm64`. If Git prompts to install Command Line Tools, run `xcode-select --install` and finish the installer. Install the same patch release of native Python 3.11 on every Mac. Either use the macOS installer from Python.org, or run `brew install python@3.11` if you already use Homebrew. Check the version and note the absolute `base_python` printed below on each Mac. The verified Group A machines used 3.11.9. [Python macOS downloads](https://www.python.org/downloads/macos/)

~~~sh
python3.11 -c 'import platform,sys; print(platform.machine(),platform.python_version(),sys.executable)'
~~~

On each worker, enable **System Settings → General → Sharing → Remote Login** for your training account. Use a reachable address on the same network. On a Thunderbolt Bridge the interface is often `bridge0`. On a wired LAN it may be `en0`. For scoped link-local IPv6, append the controller's interface scope to the remote address. The steps below check the selected interface and source address explicitly.

On the coordinator, create an SSH key with `ssh-keygen -t ed25519` if you do not have one. Pair each worker, verifying its SSH host fingerprint against `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub` run at that worker. The following variables are examples. Replace each example value inside quotes with the actual value, and repeat for each worker. The source address belongs to the coordinator.

~~~sh
WORKER='worker-account@worker-address'
PEER='worker-address'
SOURCE='coordinator-address'
IFACE='bridge0'
WORKER_PY='/absolute/path/reported/by/worker/python3.11'
ssh "$WORKER" 'uname -m'
# Run once if your public key has not been added already.
ssh "$WORKER" 'umask 077; mkdir -p ~/.ssh; cat >> ~/.ssh/authorized_keys' < ~/.ssh/id_ed25519.pub
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -b "$SOURCE" "$WORKER" \
  "$WORKER_PY" -c "'import platform; print(platform.python_version(),platform.machine())'"
/sbin/ifconfig "$IFACE"
# For IPv6 use: /sbin/route -n get -inet6 "$PEER"
/sbin/route -n get "$PEER"
~~~

Check that `route` reports the intended interface, `ifconfig` lists the source address on it, and the SSH command returns without prompts. Use IP literals in `host` and `bind_address` below. Append the scope to both addresses for link-local IPv6. Configure one shared absolute path with write permission for the corresponding local or SSH account on every Mac. This example uses `/Users/Shared/lulouchi-inat`; check it locally and over SSH. Add a distinct shared name if another account already owns the path.

~~~sh
mkdir -p /Users/Shared/lulouchi-inat
test -w /Users/Shared/lulouchi-inat
ssh "$WORKER" 'mkdir -p /Users/Shared/lulouchi-inat && test -w /Users/Shared/lulouchi-inat'
~~~

## 2. Install the same release on the coordinator

Create an empty exercise directory and clone the tagged release. The preview is available through public HTTPS. Run `git fsck --full` and compare the full `git rev-parse HEAD` output with the release commit. Only the coordinator needs the checkout. The preparation commands send workload code and the release wheel to each worker and check published content hashes.

~~~sh
mkdir -p inat-setup && cd inat-setup
ROOT="$PWD"
BASE_PY="$(python3.11 -c 'import sys; print(sys.executable)')"
REPO="https://github.com/bluesbeyond/lulouchi-rc4-preview.git"
git clone --single-branch --branch v0.7.0rc5 "$REPO" source
git -C source fsck --full
git -C source rev-parse HEAD
"$BASE_PY" -m venv "$ROOT/.venv"
source "$ROOT/.venv/bin/activate"
python -m pip wheel --no-deps --wheel-dir "$ROOT/dist" "$ROOT/source"
WHEEL="$ROOT/dist/lulouchi-0.7.0rc5-py3-none-any.whl"
shasum -a 256 "$WHEEL"
python -m pip install "$WHEEL" 'torch==2.7.1' 'torchvision==0.22.1' 'cloudpickle==3.1.2'
python -m pip check
python -m pip freeze --exclude lulouchi > "$ROOT/requirements.lock"
lulouchi --version
lulouchi train doctor
~~~

Expect `lulouchi 0.7.0rc5`, no broken requirements, and a successful MPS calculation. Record the commit and preserve the wheel and lock so the workers can install the same versions. `prepare env` installs the wheel from the coordinator and resolves the lock on each Mac. Each Mac needs access to its configured package index. For an offline run, use `python -m pip download -r requirements.lock -d wheelhouse`, copy that directory to the same absolute path on each Mac, and pass it to `prepare env --wheelhouse`.

![Clean-clone Terminal output showing the RC2 environment and a successful MPS check](../assets/terminal-install.png)

## 3. Download the 128-image prefix

Use the public `train_mini` archive. Read the gzip tar stream until 128 regular JPEG members have been copied into separate ImageFolder class directories. The producer closes the connection after the prefix. The script checks the archive member paths as it copies the JPEGs. Use a new output directory. A failed attempt remains in `prefix.partial` for inspection. If your network does not support streaming, obtain and verify the full archive with the official release checksum, then set `INAT_ARCHIVE` to its local path before running the script. [iNaturalist training archive](https://ml-inat-competition-datasets.s3.amazonaws.com/2021/train_mini.tar.gz)

~~~sh
cd "$ROOT"
python - <<'PY'
import os
import shutil
import tarfile
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

url = "https://ml-inat-competition-datasets.s3.amazonaws.com/2021/train_mini.tar.gz"
pending = Path("prefix.partial")
destination = Path("prefix")
if destination.exists():
    raise SystemExit("prefix already exists; use a new project directory")
pending.mkdir()
count = 0
local_archive = os.environ.get("INAT_ARCHIVE")
request = Request(url, headers={"Range": "bytes=0-16777215"})
stream = open(local_archive, "rb") if local_archive else urlopen(request, timeout=60)
with stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
    for member in archive:
        path = PurePosixPath(member.name)
        if not member.isfile() or path.suffix.lower() not in (".jpg", ".jpeg"):
            continue
        if path.is_absolute() or len(path.parts) != 3 or path.parts[0] != "train_mini" or ".." in path.parts:
            raise ValueError(f"Unexpected JPEG path: {member.name}")
        class_id = path.parent.name.split("_", 1)[0]
        if not class_id.isdecimal() or not 0 <= int(class_id) < 10000:
            raise ValueError(f"Unexpected class ID: {class_id}")
        target = pending / path.parent.name / path.name
        target.parent.mkdir(exist_ok=True)
        with archive.extractfile(member) as data, target.open("xb") as output:
            shutil.copyfileobj(data, output)
        count += 1
        if count == 128:
            break
if count != 128:
    raise SystemExit(f"Expected 128 images, received {count}")
pending.rename(destination)
print(f"Copied {count} JPEGs in {sum(item.is_dir() for item in destination.iterdir())} classes")
PY
mkdir workload
~~~

The Group A prefix check decoded 128 JPEGs from three classes. Save the following as `workload/model.py`. It preserves official class IDs, so the 10,000-output head uses the same labels for the prefix and the full archive.

~~~python
import torch
from torch.nn import functional as F
from torchvision import datasets, models, transforms


def network(classes=10_000):
    return models.resnet50(weights=None, num_classes=classes)


class OfficialLabels(datasets.ImageFolder):
    def __getitem__(self, index):
        image, category = super().__getitem__(index)
        return image, int(self.classes[category].split("_", 1)[0])


def dataset(root):
    transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return OfficialLabels(root, transform=transform)


def loss(prediction, target):
    return F.cross_entropy(prediction, target)


def optimizer(parameters):
    return torch.optim.SGD(parameters, lr=0.05, momentum=0.9, weight_decay=0.0001)
~~~

## 4. Create the job and prepare the data and environments

Create `job-single.toml` on the coordinator. Replace the two `base_python` and `reference_python` example strings with the exact values from `printf '%s\n' "$BASE_PY" "$ROOT/.venv/bin/python"`. `dataset` and `code` are relative to the job file. The `workspace` path must match on all selected Macs. Set the interface used by the coordinator.

~~~toml
[cluster]
workers = []
timeout_seconds = 30

[prepare]
code = "workload"
dataset = "prefix"
workspace = "/Users/Shared/lulouchi-inat"
interface = "bridge0"
base_python = "/absolute/path/to/native/python3.11"
reference_python = "/absolute/path/to/inat-setup/.venv/bin/python"

[model]
file = "model.py"
factory = "network"
kwargs = { classes = 10000 }

[workload]
# This example deliberately uses rank-local BatchNorm in its ResNet-50.
shard_contract = "rank_local_sample_mean"
dataset = "dataset"
loss = "loss"
optimizer = "optimizer"

[training]
seed = 197
loader_workers = 0
shards = [8]
microbatches = [4]
micro_limits = [4]
mps_limit_bytes = 4294967296

[probe]
seconds = 120
candidates = []
~~~

For two Macs, copy the file to `job-pair.toml` and replace `workers`, the three training arrays and `candidates` with the values below. Replace the addresses and Python path in the worker entry. `python` lets the resource monitor poll that worker using its base Python. `base_python` lets preparation build its own training environment. The coordinator comes first in every array. The worker order follows `workers`.

~~~toml
# [cluster]
workers = [
  { name = "worker-1", host = "worker-account@worker-address", bind_address = "coordinator-address", base_python = "/absolute/worker/python3.11", python = "/absolute/worker/python3.11" }
]
# [training]
shards = [5, 3]
microbatches = [3, 2]
micro_limits = [4, 3]
# [probe]
candidates = [
  { shards = [4, 4], microbatches = [2, 2] },
  { shards = [6, 2], microbatches = [3, 2] }
]
~~~

For the three-Mac case, use the [Studio2 configuration generator and measured admission procedure](../three-mac-acceptance/README.md). It creates a separate job and starts with shards of 4, 3 and 1 for Studio2, Studio1 and MacBook.

## 5. Run and monitor

Run the following in the coordinator's activated environment. Start with `mode=single`. After it finishes, repeat with `mode=pair`, then follow the separate three-Mac walkthrough. Each run gets its own output directory. For a rerun, change `label` to a fresh value. Save the output text as part of the experiment record.

~~~sh
cd "$ROOT"
mode=single
label="$mode-01"
cfg="job-$mode.toml"
mkdir -p receipts runs
set -o pipefail
lulouchi pool list "$cfg"
lulouchi prepare sync "$cfg" 2>&1 | tee "receipts/$label-sync.log"
lulouchi prepare env "$cfg" --wheel "$WHEEL" --requirements requirements.lock \
  2>&1 | tee "receipts/$label-env.log"
lulouchi prepare probe "$cfg" --run-dir "runs/$label-probe" \
  2>&1 | tee "receipts/$label-probe.log"
cat "runs/$label-probe/selection.json"
lulouchi train fit "$cfg" --run-dir "runs/$label-fit" \
  2>&1 | tee "receipts/$label-fit.log"
~~~

Continue after each command succeeds. `sync` reports file counts and a cross-machine content hash. `env` prints each provisioned interpreter. To check MPS readiness on the resource dashboard, copy the job into a separate monitor file and set each worker's `python` to the path returned by `env`. Keep the training TOML as prepared. The dataset probe uses one warmup and three timed updates per candidate. It reports the best measured plan under the sample, time, and memory limits, including coordinator wait. The fit uses that plan and trains on all 128 images. If the probe stops, start with `preflight.json`, `coordinator.log`, and each worker log in its run directory. Recheck the route, interpreter, and imports before starting fresh.

Before starting the probe, compare the reported image count and SHA-256. Require 128 files and matching content on every prepared Mac. If SSH drops during transfer, recheck the link and rerun `prepare sync` with the same configuration. It stages and verifies content before publishing and reuses complete copies. Keep the wheel SHA-256, pip lock, and `prepare env` receipt together. When using the offline wheelhouse, hash the individual files before copying it and verify the hashes on every worker.

Start these in two additional terminals from the same project directory and activated environment. Set `cfg` and `label` in each to the job being monitored. Open [the resource pool](http://127.0.0.1:8791/) and [the training view](http://127.0.0.1:8794/) in a local browser. To see the probe's candidate table, use `runs/$label-probe` for the training monitor. The resource view reports each online node, memory, and sampled GPU and CPU load. Missing sensors show a dash. The training view shows committed updates and loss.

~~~sh
# Terminal A
monitor_cfg="$cfg" # Use your monitor-only TOML here if you made one.
python -m lulouchi monitor "$monitor_cfg" --port 8791 --database "receipts/$label-resources.sqlite3"
# Terminal B
lulouchi train monitor --run-dir "runs/$label-fit" --port 8794 --resource-port 8791
~~~

![Resource pool view from a separate two-Mac setup snapshot, with per-node health and hardware readings](../assets/resource-pool-monitor.png)

![Training monitor replay of the iNaturalist data probe and its three measured candidates](../assets/dataset-probe-monitor.png)

Start the resource monitor before the probe and keep it open through the fit. Compare its timestamps with the training ledger's `records.at`. Resource samples arrive about every five seconds. A short run may have only a handful of observations. Record coverage for each node and distinguish whole-system GPU activity from the training run's own forward, backward, and synchronization times.

## 6. Verify and archive

~~~sh
sqlite3 -readonly "runs/$label-fit/training.sqlite3" \
  "SELECT stream,payload FROM records WHERE stream IN ('setup','state') ORDER BY id;"
shasum -a 256 "runs/$label-fit/last.pt"
~~~

Expect `complete`, 128 images, 16 updates, and a checkpoint with a recorded SHA-256. Keep the Git commit, wheel checksum, lockfile, job TOML, input hash, monitor database, probe selection, fit ledger, timing, and checkpoint. The configuration and training outputs are organized as follows.

~~~text
inat-setup/
├── source/                      RC2 checkout
├── .venv/                       coordinator environment
├── dist/                        RC2 wheel
├── requirements.lock
├── workload/model.py
├── prefix/<official-class>/*.jpg
├── job-single.toml
├── job-pair.toml
├── job-three.toml               when using a second worker
├── receipts/
└── runs/
    ├── pair-01-probe/selection.json
    └── pair-01-fit/
        ├── last.pt
        ├── session.json
        ├── timing.json
        └── training.sqlite3
~~~

In the Group A dual-Mac run, the prefix contained 11,478,560 bytes. The probe selected 6+2 samples with microbatches 3+2 at 5.011 images/s. The fit completed 128 images in 16 updates, with 26.32 seconds of training time and 4.86 images/s. Use the completed sample count and artifacts as the acceptance criteria. Throughput varies with the hardware and link.

![Recorded iNaturalist archive, preparation, and fit results from the two-Mac check](../assets/terminal-inat.png)

This `train fit` exercise chooses membership at launch. The next Studio2 exercise uses a separate elastic run to test admitting a pre-paired candidate and withdrawing a trial before the decision commits. Record the trial withdrawal and a disconnect after admission as separate cases. The latter is a recovery test. Keep the three-Mac baseline, effective batch, sample order, startup, and membership receipts before comparing throughput.
