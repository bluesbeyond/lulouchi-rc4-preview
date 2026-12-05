"""COCO detection with the pinned upstream YOLOS-Ti vision transformer."""
import collections.abc
import hashlib
import sys
import types
from pathlib import Path

import torch

if __package__:
    from .detr_resident import Replica, run_cli
else:
    from detr_resident import Replica, run_cli


class YolosReplica(Replica):
    revision = "5717fc29d727dab84ad585c56457b4de1225eddc"
    weights_sha256 = "a1311bcf4f24e3c95adaa75535db67bc4412d95535b98f7c1dfd1164dda41c97"

    def __init__(self, a):
        super().__init__(a)
        from lulouchi.misc.mps_linear_rows import qualify
        self.row_limit = qualify(Path(a.upstream).absolute().parent / "misc-cache")["row_limit"]

    def constrain_micro(self, desc, micro):
        from lulouchi.misc.mps_linear_rows import physical_micro
        tokens = (desc["height"] // 16) * (desc["width"] // 16) + 1 + self.queries
        return physical_micro(micro, tokens, self.row_limit)

    def compute(self, desc, micro, pos):
        grad, row = super().compute(desc, micro, pos)
        row.update(tokens_per_image=(desc["height"]//16)*(desc["width"]//16)+1+self.queries,
                   linear_row_limit=self.row_limit)
        return grad, row

    def options(self, a):
        # The pinned tuple helper imports this Python 3 alias from old PyTorch.
        try:
            import torch._six
        except ModuleNotFoundError:
            legacy = types.ModuleType("torch._six")
            legacy.container_abcs = collections.abc
            sys.modules[legacy.__name__] = legacy

        from main import get_args_parser
        weights = Path(a.upstream).resolve().parent / "deit-tiny.pth"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != self.weights_sha256:
            raise ValueError("Unexpected DeiT-Tiny ImageNet weights")
        return get_args_parser().parse_args([
            "--device", "mps", "--coco_path", str(a.data), "--backbone_name", "tiny",
            "--pre_trained", str(weights), "--eval_size", "512", "--init_pe_size", "800", "1333",
            "--lr", "5e-5", "--epochs", "300",
        ])

    def optimizer_for(self):
        skip = self.model.backbone.no_weight_decay()
        head, backbone_decay, backbone_no_decay = [], [], []
        for name, param in zip(self.keys, self.master, strict=True):
            if "backbone" not in name:
                head.append(param)
            elif param.ndim == 1 or name.endswith(".bias") or name.split(".")[-1] in skip:
                backbone_no_decay.append(param)
            else:
                backbone_decay.append(param)
        # The upstream cosine schedule starts at args.lr with zero warmup epochs.
        return torch.optim.AdamW([
            {"params": head},
            {"params": backbone_no_decay, "weight_decay": 0., "lr": self.args.lr},
            {"params": backbone_decay, "lr": self.args.lr},
        ], lr=self.args.lr, weight_decay=self.args.weight_decay, foreach=False)


if __name__ == "__main__":
    run_cli(YolosReplica)
