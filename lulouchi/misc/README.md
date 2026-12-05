# Backend numerical checks

These checks address interactions between particular workloads and their numerical backend. The training model and its criterion remain owned by the project.

## Exact counts in semantic segmentation

When the COCO segmentation adapter reports a valid-pixel denominator, it counts the registered mask on CPU using integer arithmetic. A large MPS boolean sum on the tested PyTorch 2.7.1 systems rounded some counts; the original investigation also observed a much larger intermittent overcount. For a reproducible check, a mask with 16,909,311 valid labels returned 16,909,312 on both tested Macs. This quantity divides both the loss and its gradient. In a prepared project, enable the optional environment check:

```toml
[misc]
checks = ["mps_mask_count"]
```

The result is cached against the host, OS, interpreter, PyTorch and framework version. Even a matching fixture keeps the CPU exact-count policy for this adapter. A weighted workload using the checked denominator contract provides an independent per-sample reference. Lulouchi rejects a mismatch before the optimizer update. [Setup probe and CPU implementation](mask_count.py)

## Classic DETR on COCO instances

The detector counts annotated boxes from target lengths. Its native classification loss weights unmatched queries, and its box and GIoU losses use the target-box count. DETR can run the official matcher and criterion on each complete local forward. Gradient accumulation across physical microbatches then needs each native mean's contribution to the chosen global objective. Leave the criterion's loss weights, class weights, matching costs, auxiliary heads and model graph intact.

The offline reduction audit accepts real captured logits, boxes and targets. It compares the native criterion on CPU, the native criterion on MPS on exactly the same outputs, and the accumulated microbatch terms. It checks the assignments for all decoder heads and compares gradients with respect to the captured outputs. On the tested 128 COCO images with 920 ground-truth boxes, both Macs produced matching assignments for every head, with a maximum absolute single-term loss difference of 0.000000954 and a maximum absolute full-versus-micro output-gradient difference of 0.00000000187. These are observations for those specific inputs and versions. The check runs outside timed training and does not replace any model or loss operation. [DETR reduction audit](detr_reductions.py) · [Pinned upstream criterion](https://github.com/facebookresearch/detr/blob/29901c51d7fe8712168b8d0d64351170bc0f83e0/models/detr.py)

## YOLOS detection queries

YOLOS-Ti uses one detection output head. Its qualification replays the original class and box losses on the same model outputs and checks that splitting four real images into one and three preserves Hungarian assignments and output gradients. The archived project also imports the old `torch._six.container_abcs` name in its tuple helper. The example supplies the Python 3 `collections.abc` alias at import time when that module is missing. [Case-specific numerical checks](../../examples/native_training/check_followon_numerics.py) · [YOLOS tuple helper](https://github.com/hustvl/YOLOS/blob/5717fc29d727dab84ad585c56457b4de1225eddc/models/layers/helper.py)

### Full-model qualification at the measured microbatch

An output-head check can pass even if the backbone weight gradients are unusable. On one M2 Ultra with PyTorch 2.7.1, 14 real YOLOS images on a 752 × 912 canvas produced the same Hungarian assignments and nearly identical forward loss on CPU and MPS. The CPU parameter-gradient norm was 22.37 and the MPS norm was 83,837.27. The same M3 test matched CPU. Eight images on that M2 matched CPU to a relative gradient L2 error below 0.00001. This is consistent with the reported large reduction-dimension issue on older Apple GPU families. [Upstream diagnosis](https://github.com/pytorch/pytorch/pull/183535) · [Original gradient issue](https://github.com/pytorch/pytorch/issues/153957)

The optional `mps_linear_rows` setup check caches FP32 linear-gradient comparisons at three row counts. The affected Group A configurations use a conservative qualified envelope of 24,576 sequence rows per physical forward. The YOLOS adapter derives the rows per image from the actual padded patch grid, class token and detection tokens. The outer scheduler reduces the physical microbatch when needed, preserving the effective batch and the native optimizer update. Whole-model gradient checks using real inputs qualify the selected physical sizes outside timed training. [Probe and microbatch bound](mps_linear_rows.py)
