# Prepare the next workloads from the coordinator

Run data intake on Studio2. Choose a data directory outside the Git checkout, then check disk space on each Mac. Start one transfer per artifact. A download can complete before the checksum, extraction, or worker synchronization checks have passed. Record each state separately.

~~~sh
DATA_ROOT="$HOME/lulouchi-data"
mkdir -p "$DATA_ROOT"
df -h "$DATA_ROOT"
ssh "$STUDIO1" 'df -h /Users/Shared'
ssh "$BOOK" 'df -h /Users/Shared'
~~~

| Dataset | First check on Studio2 | Before scheduling an epoch |
| --- | --- | --- |
| FashionMNIST | Use the four official IDX archives from the public dataset. Use the standard TorchVision loader to fetch and verify them in the exercise environment. | Verify 60,000 train images and 10,000 test images. Retain fixed train/test labels and the exact tutorial commit. Treat the small model as a setup baseline until a whole epoch improves. |
| COCO 2017 | Reuse readable `train2017`, `val2017`, and `annotations/instances_{train,val}2017.json` before downloading. | Verify the original image IDs and split, derive masks once, and hash the registered sample manifest. The existing 256-image exercise is a functional pilot. Choose a representative training split for the pressure sweep and full epoch. |
| BraTS / MSD | Verify the public `Task01_BrainTumour.tar` source before resuming the archive. | Check the entire tar against its MD5, preserve the official case groups and modality order, then verify a batch and a validation volume. Measure and report MPS fallback if any. |
| BigEarthNet V2 | Download and verify the small official metadata first. Estimate space for downloaded and extracted imagery. | Freeze the geographic split and sensor pairing. Acquire and verify the required imagery archives when the paired split and storage are ready. |

## Fetch or verify the public inputs

With the pinned PyTorch and TorchVision environment active, download FashionMNIST once. Keep the resulting local copy for the reference and Lulouchi runs.

~~~sh
export DATA_ROOT
python - <<'PY'
import os
from pathlib import Path
from torchvision.datasets import FashionMNIST

root = Path(os.environ["DATA_ROOT"]) / "fashion-mnist"
for train, expected in ((True, 60_000), (False, 10_000)):
    samples = FashionMNIST(root, train=train, download=True)
    if len(samples) != expected:
        raise ValueError(f"Unexpected split count: {len(samples)}")
    print("train" if train else "test", len(samples))
PY
~~~

For a fresh COCO copy, download the official images and annotations into a staging directory. Verify with `unzip -tq` before extracting with `unzip`. Preserve the source archives or their SHA-256 receipts. Check the two annotation files and JPEG directories before decoding masks. [COCO downloads](https://cocodataset.org/#download) · [COCO train images](https://images.cocodataset.org/zips/train2017.zip) · [COCO validation images](https://images.cocodataset.org/zips/val2017.zip) · [COCO annotations](https://images.cocodataset.org/annotations/annotations_trainval2017.zip)

For BraTS, keep the partial and verified names distinct. Use the official MD5 `240a19d752f0d9e9101544901065d872` and expected length `7608266240` bytes. Wait for the full archive before listing or extracting cases. [Medical Segmentation Decathlon downloads](https://medicaldecathlon.com/dataaws/) · [BraTS archive](https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar)

~~~sh
mkdir -p "$DATA_ROOT/msd"
cd "$DATA_ROOT/msd"
curl --fail --show-error --location --continue-at - \
  'https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar' \
  --output Task01_BrainTumour.tar.part
test "$(stat -f %z Task01_BrainTumour.tar.part)" = 7608266240 && \
  test "$(md5 -q Task01_BrainTumour.tar.part)" = 240a19d752f0d9e9101544901065d872 && \
  mv -n Task01_BrainTumour.tar.part Task01_BrainTumour.tar
~~~

Verify the BigEarthNet V2 metadata before acquiring the roughly 118 GB of sensor archives. The metadata checksum is `55687065e77b6d0b0f1ff604a6e7b49c`. Set aside additional extraction and cache space. [BigEarthNet V2 release and checksums](https://zenodo.org/records/10891137)

~~~sh
mkdir -p "$DATA_ROOT/bigearthnet-v2"
cd "$DATA_ROOT/bigearthnet-v2"
curl --fail --show-error --location --continue-at - \
  'https://zenodo.org/records/10891137/files/metadata.parquet?download=1' \
  --output metadata.parquet.part
test "$(md5 -q metadata.parquet.part)" = 55687065e77b6d0b0f1ff604a6e7b49c && \
  mv -n metadata.parquet.part metadata.parquet
~~~

Complete the iNaturalist acceptance before registering additional training workloads.

## Prepare worker copies for node-local training

For a workload that uses node-local data, configure `prepare.dataset` to point at the verified input tree and use `prepare sync` from Studio2. Preserve the returned count and content digest. If a copy is interrupted, rerun the same preparation command and let it verify staged files before publishing. When the training script reads data only on the coordinator, keep a single copy and record that data placement in the benchmark.

Before running a complete epoch, verify one batch and its labels locally, repeat on every participating rank, and run the short-pressure comparison. Keep the same frozen training split and effective batch for the single- and multi-Mac results. [Full-epoch benchmark procedure](../manual/appendix.md)
