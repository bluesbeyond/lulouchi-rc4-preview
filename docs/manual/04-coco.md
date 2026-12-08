# 4. Semantic segmentation with TorchVision LR-ASPP

This case makes the denominator of the loss auditable. It uses the original LR-ASPP graph and cross entropy with ignored pixels. The 224-pixel dataset registration is preprocessing. This exercise uses its own COCO ID registry and is separate from the object detection chapters. [TorchVision segmentation reference](https://github.com/pytorch/vision/tree/v0.22.1/references/segmentation) · [Official COCO downloads](https://cocodataset.org/#download)

## Step 1. Register the official images and labels

Download or reuse `train2017/`, `val2017/`, and `annotations/instances_{train,val}2017.json`. Store data outside Git. Run from the Git checkout inside the Chapter 1 environment.

~~~sh
cd "$SOURCE"
python -m pip install pycocotools==2.0.10
export COCO_ROOT=/absolute/path/to/coco2017
export COCO_REGISTERED="$LAB/coco-registered"
python -m examples.native_training.register_coco --origin "$COCO_ROOT" --out "$COCO_REGISTERED" --workers 3
export COCO_MANIFEST="$(shasum -a 256 "$COCO_REGISTERED/data-checksums.json" | cut -d' ' -f1)"
~~~

The registration writes train/validation image IDs, hashes for the packed inputs and exact per-image valid-pixel counts. Stage the same registered data at the same paths on both workers before selecting node-local reads. Use the same wheel and pycocotools pin on each participating Mac.

## Step 2. Run the compatibility check

For a prepared project, add this option before `prepare env` to record a node-specific MPS qualification.

~~~toml
[misc]
checks = ["mps_mask_count"]
~~~

The case computes exact integer counts on the CPU. The adapter checks the resulting training denominator against its separately registered per-image counts before applying a parameter update. This addresses a numerical backend issue observed in COCO mask reductions. Review the case qualification report and retain `expected_units` and `units` per update. [Backend compatibility notes](../../lulouchi/misc/README.md)

## Step 3. Compare and run

Watch the GPU sensor and macOS thermal pressure on each rank while comparing larger segmentation microbatches and during the epoch. Give a laptop worker clear airflow before loading it. [Heat and ventilation guidance](01-commands.md#heat-and-ventilation-under-sustained-mps-load)

~~~sh
mkdir -p "$LAB/coco-seg"
python - <<'PY'
import os
from pathlib import Path
import torch
from examples.native_training.workloads import native_model
torch.manual_seed(42)
torch.save(native_model("coco", None).state_dict(), Path(os.environ["LAB"]) / "coco-seg/initial.pt")
PY
printf '%s\n' '[{"batch":16,"micro":4,"shares":[16],"align_micro":false},{"batch":16,"micro":8,"shares":[16],"align_micro":false}]' > "$LAB/coco-seg/solo-probes.json"
python -m examples.native_training.read_comparison coco probe --data "$COCO_REGISTERED" \
  --plans "$LAB/coco-seg/solo-probes.json" --manifest "$COCO_MANIFEST" \
  --weights "$LAB/coco-seg/initial.pt" --out "$LAB/coco-seg/solo-probe"
python -m json.tool "$LAB/coco-seg/solo-probe/result.json"
~~~

Those small allocation probes serve as an installation check. For a pair, stage the initialization and registration at the same absolute paths on the worker, edit the plan to two shares that sum to the same effective batch, and pass `--pool` with the tested SSH setup. Save the selected safe plan in a one-element JSON array. Replace `probe` with `epoch` and choose a new output folder. The runtime keeps the native optimizer, learning-rate schedule, final loss, validation mIoU and checkpoint. Large-batch measurements from before the exact denominator check are historical. See the [fixed-pool measurements](coco-fixed-pool-results.md) for fresh single-, two- and three-Mac epochs using the exact denominator check. The three-Mac row was measured with an RC4-derived test build that extended the fixed-pool planner.

![Earlier COCO integration and completion receipt](../assets/terminal-coco.png)
