# 6. ViT detection on COCO with YOLOS-Ti

This chapter uses the original YOLOS-Ti with an ImageNet-initialized DeiT-Tiny backbone. It retains native transforms, the 100 detection tokens, matching, class, L1 and GIoU terms, and the AdamW parameter groups. Use the COCO directories and peer-file pattern from Chapter 5. [Original YOLOS recipe](https://github.com/hustvl/YOLOS/tree/5717fc29d727dab84ad585c56457b4de1225eddc) · [ImageNet initialization](https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth)

## Step 1. Stage the reference and weight file

Run on both Macs. The example verifies the SHA-256 when it loads the weights.

~~~sh
export COCO_ROOT=/absolute/path/to/coco2017
python -m pip install scipy==1.16.3 pycocotools==2.0.10
mkdir -p "$LAB/yolos"
git clone https://github.com/hustvl/YOLOS.git "$LAB/yolos/upstream"
git -C "$LAB/yolos/upstream" checkout 5717fc29d727dab84ad585c56457b4de1225eddc
curl --fail --location --retry 2 \
  https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth \
  -o "$LAB/yolos/deit-tiny.pth"
shasum -a 256 "$LAB/yolos/deit-tiny.pth"
~~~

## Step 2. Qualify the actual gradient path

~~~sh
cd "$SOURCE"
python examples/native_training/check_followon_numerics.py vit \
  --upstream "$LAB/yolos/upstream" --data "$COCO_ROOT" --out "$LAB/yolos/numerics.json"
~~~

Run on both machines. Check `passed`, assignments and the full-model gradient comparison. The first Group A attempt on M2 had a nearly identical forward loss with a corrupted gradient at a larger physical batch. That timing was withdrawn. The verified runner caps affected physical microbatches by the count of patch and detection tokens. Read the actual microbatch array for each node. [Details of the backend qualification](../../lulouchi/misc/README.md)

## Step 3. Measure and train

Record the GPU sensor temperature and thermal pressure during the high-load probe and full fit. Check thermal pressure again after changing either node's microbatch. [Heat and ventilation guidance](01-commands.md#heat-and-ventilation-under-sustained-mps-load)

~~~sh
python -m examples.native_training.yolos_resident \
  --upstream "$LAB/yolos/upstream" --data "$COCO_ROOT" \
  --out "$LAB/yolos/solo-probe" --shards 64 --micro 8 --steps 4
~~~

For the matching pair set `entry` to the worker's `yolos_resident.py` and `upstream` to its pinned YOLOS checkout in the peer file. Use `--peer "$LAB/yolos-peer.json" --shards 32 32 --micro 8 8 --steps 4` and a new output directory. Match the seed, 256 samples and four updates. Compare both single-node probes before accepting a speedup.

For the verified pair, replace `--steps 4` with `--epoch --state-dir "$LAB/yolos/state"`, and keep the settled shard and microbatch plan. Follow Chapter 5 for a planned recycle. Check the coverage and final checkpoint, then read COCO validation stats. The full Group A epoch kept the original validation split and processed all 5,000 images.

The Group A measurements used an M3 Ultra with routine system and background activity. Throughput depends on the actual number of images and tokens processed together. Larger physical microbatches can fit in memory while taking longer per image. [Measurement conditions](appendix.md#measurement-conditions)

![YOLOS-Ti replay showing completed updates, loss and per-node memory](images/06-vit.png)

[Matched full epochs on one, two and three Macs](yolos-ti-full-epoch-results.md)

## Canvas-aware single-Mac full epoch

A follow-up test runner used effective batch **128** and capped the estimated attention element count at **70% of `INT_MAX`**. On M2 Ultra, a separate numerical safeguard further limited the physical microbatch by token rows. The run used the same pinned native model and loss, read its local COCO data, and completed **118,287 training images**, **925 updates** and **5,000 validation images**.

| Layout | Training images/s | End-to-end time | Physical use, median / peak GiB | Metal driver peak | Final training loss | Validation bbox AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M2 Ultra, 192 GiB | 12.11 | 10,312.76 s | 113.02 / 124.17 | 25.65 GiB | 3.8850 | 0.249% |

Training throughput counts committed updates. End-to-end time includes initialization, planned memory recycling and validation. Physical use is the median of per-update peaks and the highest recorded training peak. The earlier two-Mac evidence used effective batch **64**. Use the same effective batch, index cap and dataset order when comparing layouts in this follow-up protocol.
