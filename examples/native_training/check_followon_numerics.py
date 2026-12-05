"""Qualify native loss reductions once per machine before timed probes."""
import argparse
import json
from pathlib import Path
import torch

from detr_resident import terms_for_update, classify_denominators
from lulouchi.misc.detr_reductions import audit
from yolos_resident import YolosReplica


def backbone_audit(node, items, height, width):
    """Run the unmodified full model on CPU and MPS, on the same physical inputs."""
    import copy
    from util.misc import NestedTensor
    x = torch.zeros(len(items),3,height,width)
    mask = torch.ones(len(items),height,width,dtype=torch.bool)
    for i,(image,_) in enumerate(items):
        h,w = image.shape[-2:]
        x[i,:,:h,:w] = image
        mask[i,:h,:w] = False

    def evaluate(device):
        model = copy.deepcopy(node.model).to(device)
        criterion = copy.deepcopy(node.criterion).to(device)
        targets = [{k:v.to(device) for k,v in t.items()} for _,t in items]
        assignments = []
        hook = criterion.matcher.register_forward_hook(
            lambda module,args,result: assignments.extend((l.cpu().tolist(),r.cpu().tolist()) for l,r in result))
        try:
            out = model(NestedTensor(x.to(device),mask.to(device)))
            losses = criterion(out,targets)
            loss = sum(losses[k]*v for k,v in criterion.weight_dict.items())
            loss.backward()
        finally:
            hook.remove()
        grads = {k:p.grad.detach().cpu().clone() for k,p in model.named_parameters() if p.requires_grad}
        return float(loss.detach()),assignments,grads

    cpu_loss,cpu_match,ref = evaluate("cpu")
    dev_loss,dev_match,actual = evaluate("mps")
    ref_sq=0.
    err_sq=0.
    worst=[]
    for name,x_grad in ref.items():
        ref_norm=float(x_grad.norm())
        error=float((actual[name]-x_grad).norm())
        ref_sq+=ref_norm**2
        err_sq+=error**2
        worst.append((error,name))
    error=(err_sq/ref_sq)**.5
    return dict(loss_abs=abs(cpu_loss-dev_loss), matches_equal=cpu_match==dev_match, relative_gradient_l2=error,
                cpu_norm=ref_sq**.5,worst_parameters=sorted(worst,reverse=True)[:5],physical_batch=len(items),
                canvas=[height,width], image_ids=[int(t["image_id"]) for _,t in items],
                passed=cpu_match==dev_match and abs(cpu_loss-dev_loss)<5e-5 and error<1e-3)

def vision(a):
    node = YolosReplica(a)
    from util.misc import NestedTensor
    common, _ = node.read(0, 4)
    h, w = common["height"], common["width"]
    logits, boxes, targets = [], [], []
    with torch.no_grad():
        for im, target in node.items:
            x = torch.zeros(1,3,h,w)
            mask = torch.ones(1,h,w,dtype=torch.bool)
            ih, iw = im.shape[-2:]
            x[0,:,:ih,:iw]=im
            mask[0,:ih,:iw]=False
            out = node.model(NestedTensor(x.to("mps"),mask.to("mps")))
            logits.append(out["pred_logits"].cpu())
            boxes.append(out["pred_boxes"].cpu())
            targets.append({k:target[k] for k in ("image_id","labels","boxes")})
    heads = [dict(pred_logits=torch.cat(logits),pred_boxes=torch.cat(boxes))]
    result = audit(node.criterion,heads,targets,[1,3],terms_for_update,classify_denominators)
    result["passed"] = all(not result[k]["assignments_different"] and max(result[k]["loss_abs"].values())<2e-5
                           and result[k]["gradient_relative_l2"]<1e-4 for k in ("cpu_vs_device","device_full_vs_micro"))
    # The old head-only capture could not see wrong linear weight gradients.
    # Use the same global canvas as a real 64-image optimizer update.
    common,_=node.read(0,64)
    size=node.constrain_micro(common,16)
    result["backbone"]=backbone_audit(node,node.items[:size],common["height"],common["width"])
    result["passed"] = result["passed"] and result["backbone"]["passed"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["vit"])
    for name in ("upstream","data","out"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--seed",type=int,default=42)
    a=parser.parse_args()
    result = vision(a)
    Path(a.out).write_text(json.dumps(result,indent=2,allow_nan=False))
    if not result["passed"]:
        raise RuntimeError("Numerical qualification failed")
