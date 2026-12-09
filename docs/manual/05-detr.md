# 5. Classic DETR on COCO with resident replicas

This case uses the pinned original DETR-R50, native augmentations, Hungarian matching, class and box losses, and AdamW. Each Mac reads its own COCO images. Both keep a full replica. The training update exchanges the FP32 model gradients and small control messages. [Original DETR repository](https://github.com/facebookresearch/detr/tree/29901c51d7fe8712168b8d0d64351170bc0f83e0) · [COCO 2017](https://cocodataset.org/#download)

## Step 1. Stage the original data and code

On each Mac, provide the official `train2017/`, `val2017/`, and `annotations/` directories. Compare the train and validation annotation digests. Choose a detector run directory on the coordinator. On the worker create its own Git checkout of the handbook revision and install its wheel and packages as in Chapter 1. Run the next code and dependency commands on both Macs.

~~~sh
export COCO_ROOT=/absolute/path/to/coco2017
python -m pip install scipy==1.16.3 pycocotools==2.0.10
git clone https://github.com/facebookresearch/detr.git "$LAB/detr-upstream"
git -C "$LAB/detr-upstream" checkout 29901c51d7fe8712168b8d0d64351170bc0f83e0
shasum -a 256 "$COCO_ROOT/annotations/instances_train2017.json" \
  "$COCO_ROOT/annotations/instances_val2017.json"
~~~

On first use TorchVision may fetch the original ResNet-50 ImageNet checkpoint into the local Torch cache. Keep the same initialization on both nodes. Use one fixed seed and the same dataset paths and sample counts per topology. The annotation digest and initial model hash are checked at launch.

## Step 2. Verify numerics and probe

Start with small physical microbatches. Test both hosts individually if available. For a full 60%-capacity experiment choose measured safe candidates from your own Macs.

~~~sh
cd "$SOURCE"
mkdir -p "$LAB/detr-runs"
python -m examples.native_training.detr_resident \
  --upstream "$LAB/detr-upstream" --data "$COCO_ROOT" \
  --out "$LAB/detr-runs/solo-probe" --seed 42 --shards 8 --micro 2 --steps 4
~~~

For the pair, put the worker's values in `peer.json` on the coordinator. Patch the example paths below to the ones verified on that worker. The `ssh_config` entry is optional and belongs to the coordinator. The other paths refer to the worker. The run directory and local state directory are passed separately to the coordinator.

~~~json
{
  "node": {"host": "training-worker", "python": "/worker/venv/bin/python"},
  "python": "/worker/venv/bin/python",
  "entry": "/worker/source/examples/native_training/detr_resident.py",
  "env": ["env", "OMP_NUM_THREADS=2"],
  "data": "/worker/datasets/coco2017",
  "upstream": "/worker/detr-upstream",
  "state_dir": "/worker/runs/detr-state"
}
~~~

~~~sh
python -m examples.native_training.detr_resident \
  --upstream "$LAB/detr-upstream" --data "$COCO_ROOT" \
  --peer "$LAB/peer.json" --out "$LAB/detr-runs/pair-probe" \
  --seed 42 --shards 4 4 --micro 2 2 --steps 4
~~~

The example compares 32 images over four matched updates. Check `steps.jsonl` for actual physical microbatches, accounted images, loss, per-node memory, waiting and bytes. Larger matched windows can use more representative settings. The archived performance evidence used 512 images and effective batch 128. Three of the four updates contributed to timed throughput. Both single machines, both coordinator roles, and alternative splits were measured.

The case qualification separately replayed the native criterion on captured real boxes and outputs. Across 128 images and 920 boxes, both Macs matched the CPU Hungarian assignments across all decoder heads, with maximum absolute native loss-term difference below 0.000001. Detector counts come from target lengths. The older segmentation mask-count issue is addressed in Chapter 4. [DETR reduction audit](../../lulouchi/misc/README.md#classic-detr-on-coco-instances)

## Step 3. Complete a verified epoch

The verified epoch can run for several hours. Check each Mac's thermal pressure and GPU temperature at the start and during training. Keep ventilation clear throughout the epoch and validation. [Heat and ventilation guidance](01-commands.md#heat-and-ventilation-under-sustained-mps-load)

Use the tested shards and microbatches. The Group A example below used area-aware sizing because DETR's original augmentation produces different padded image shapes. Run with a fresh `--out` directory. The reference effective batch here is 128.

~~~sh
python -m examples.native_training.detr_resident \
  --upstream "$LAB/detr-upstream" --data "$COCO_ROOT" \
  --peer "$LAB/peer.json" --out "$LAB/detr-runs/epoch-01" \
  --seed 42 --shards 64 64 --micro 64 18 --area-reference 1450000 \
  --epoch --state-dir "$LAB/detr-state"
~~~

A planned recycle writes `recycle.json` in the segment. Both machines save the same checkpoint slot locally. Read the coordinator's `latest.json`, then repeat with a fresh `--out` and add `--resume "$LAB/detr-state/SLOT"`, replacing `SLOT` with the published slot filename. Keep the same state directory, seed and effective batch. A genuine allocation failure can justify lower microbatch values. After the final segment, check the sample cursor, final checkpoint and the 5,000-image COCO evaluation in `result.json`.

## Step 4. Read the replay

The [recorded detection cases](replay.html) provide read-only benchmark and epoch measurements. The 1.36× rate in the appendix comes from a 512-image short test. The full-epoch table below uses all 118,287 training images. Per-step host memory is recorded as a physical peak in GiB.

![Replay of the completed DETR epoch with measured memory and training loss](images/05-detr.png)

## Matched full-epoch comparison

All four runs trained on the same **118,287** COCO training images in the same order with the same initial weights. Effective batch **128** gave **925** optimizer updates. Each run evaluated the **5,000** validation images. Training throughput counts committed steps. Physical memory shows the median of per-step peaks and the highest recorded training peak, including system and training use.

| Layout | Training images/s | Elapsed time | Physical memory, median / peak GiB | Last training loss | Validation bbox AP |
| --- | ---: | ---: | --- | ---: | ---: |
| M2 Ultra solo, 192 GiB | 5.79 | 21,715.17 s | 115.78 / 123.79 | 23.972964 | 0.019% |
| M3 Ultra solo, 512 GiB | 5.25 | 23,968.37 s | 307.50 / 343.27 | 24.836295 | 0.042% |
| M3 Ultra coordinator, 512 GiB, with M2 Ultra, 192 GiB | 8.74 | 15,229.99 s | M3 307.25 / 331.04, M2 107.52 / 129.48 | 24.655996 | 0.039% |
| M3 Ultra coordinator, 512 GiB, with M2 Ultra, 192 GiB, and M2 Max, 96 GiB | 10.07 | 13,428.29 s | M3 228.01 / 311.64, M2 95.51 / 116.93, M2 Max 54.43 / 59.53 | 24.486679 | 0.036% |

The pair trained at **1.51×** the M2 rate and **1.67×** the M3 rate. Using the elapsed times in the table, the pair saved **29.9%** versus M2 and **36.5%** versus M3. Median physical use was **60.3%** on M2 solo, **60.1%** on M3 solo, and **60.0% / 56.0%** on the pair.

The M3 solo and paired elapsed times include the first launch, recovery and validation. In the M2 run, validation hit the memory guard after training completed. The M2 table entry sums the original training window and the successful validation from the final checkpoint. The observed time from first launch to successful validation was **25,541.93 s**, including failed attempts and the interval before validation restarted. Each AP value describes one early epoch.

The M3 Ultra ran with routine system and background activity. Both solo runs were near 60% physical memory use, which measures occupancy. If a larger physical microbatch increases unified-memory traffic or MPS processing time per image, it can reduce throughput. That may explain part of the M3 solo result. A matched sweep over physical microbatch sizes and padded image shapes would test whether each Mac was near its throughput optimum. [Measurement conditions](appendix.md#measurement-conditions)

## Three-Mac run configuration

The tested three-Mac runner used local COCO data and full model replicas with FP32 gradient reduction. It used shards **52 / 56 / 20 → 68 / 56 / 4** and reference microbatches **48 / 14 / 3 → 32 / 8 / 1**, in coordinator-first order. A four-update probe qualified the setup using the original loss and an area-aware microbatch capped by each node’s 60% physical-memory target and the 70% encoder-attention index budget. The training record includes **4 / 4 / 5** per-rank steps with peaks over the memory target before recovery. Later segments used a 1.5 GiB margin below the MacBook’s target to checkpoint and recycle the resident replicas before more memory accumulated. The distributed three-Mac measurement used the extended resident test runner. It recorded **1.13×** elapsed-time speed relative to the pair. The coordinator averaged **0.023 s** of post-compute gradient wait per update. Training throughput in the qualifying probe was **10.59 images/s**.
