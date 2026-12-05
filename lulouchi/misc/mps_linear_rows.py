"""Qualify the shape of FP32 linear weight-gradient reductions in a local MPS runtime."""
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

from lulouchi.job_files import save


def qualify(directory):
    import torch
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip() if sys.platform == "darwin" else platform.machine()
    identity = dict(schema=1,chip=chip,host=platform.node(),system=platform.version(),python=sys.executable,
                    torch=str(torch.__version__),metal=os.environ.get("PYTORCH_MPS_PREFER_METAL"))
    key = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    path = root / f"linear-{key}.json"
    if path.is_file():
        found=json.loads(path.read_text())
        if found.get("identity")==identity:
            return found
    if not torch.backends.mps.is_available():
        result = dict(identity=identity,status="mps_unavailable",row_limit=None)
    else:
        # Distinct input fills exercise allocator-sensitive failures. Keep RNG state
        # private because callers may already have seeded their native training model.
        generator=torch.Generator().manual_seed(245)
        diffs=[]
        for rows in (24576,38912,49152):
            x=torch.randn(rows,128,generator=generator)
            upstream=torch.randn(rows,64,generator=generator)
            weight=torch.randn(64,128,generator=generator)
            expected=upstream.T.mm(x)
            w=weight.to("mps").requires_grad_()
            torch.nn.functional.linear(x.to("mps"),w).backward(upstream.to("mps"))
            delta=float((w.grad.cpu()-expected).norm()/expected.norm())
            diffs.append(dict(rows=rows,relative_l2=delta if math.isfinite(delta) else None))
        bad=any(r["relative_l2"] is None or r["relative_l2"]>1e-3 for r in diffs)
        # Older Apple GPU families on the tested runtime exhibit a data-dependent
        # large-K error, even when a particular synthetic fixture happens to pass.
        old=bool(re.search(r"\bM[12]\b",chip)) and torch.__version__.split("+")[0] in ("2.7.1","2.12.0")
        if diffs[0]["relative_l2"] is None or diffs[0]["relative_l2"]>1e-3:
            raise RuntimeError("Smaller MPS linear reference gradient also failed qualification")
        limit=24576 if old or bad else None
        result=dict(identity=identity,status="mismatch" if bad else "matched_fixture",checks=diffs,row_limit=limit)
    save(path,result)
    return result


def physical_micro(requested, rows_per_sample, row_limit):
    if requested<1 or rows_per_sample<1:
        raise ValueError("Positive physical microbatch and row count required")
    if row_limit is None:
        return requested
    if rows_per_sample>row_limit:
        raise ValueError("A single sample exceeds the qualified linear reduction length")
    return min(requested,row_limit//rows_per_sample)


if __name__=="__main__":
    print(json.dumps(qualify(sys.argv[1]),allow_nan=False))
