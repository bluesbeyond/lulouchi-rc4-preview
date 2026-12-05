"""Replay native DETR reductions on real COCO outputs, outside timed training."""
import argparse
import json
from pathlib import Path
import sys
import torch
from lulouchi.misc.mask_count import qualify, exact_count
from lulouchi.misc.detr_reductions import audit
if __package__:
    from .detr_resident import Replica, classify_denominators, terms_for_update
else:
    from detr_resident import Replica, classify_denominators, terms_for_update

def main():
    p=argparse.ArgumentParser()
    for key in ("upstream","data","out"):p.add_argument("--"+key,required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--micro",required=True,type=int)
    p.add_argument("--images",default=128,type=int)
    a=p.parse_args()
    d=Path(a.out); d.mkdir(exist_ok=False,parents=True)
    mask=qualify(d.parent/"misc-cache")
    # Verify the CPU fix against an independent integer reference that exceeds 2**24.
    fixture=torch.zeros(337,224,224,dtype=torch.uint8)
    fixture[0,0,0]=255
    mask=dict(mask,verified_fix=exact_count(fixture,255)==fixture.numel()-1)
    (d/'mask-count.json').write_text(json.dumps(mask,indent=2))
    node=Replica(a)
    from util.misc import NestedTensor
    desc,_=node.read(0,a.images)
    h,w=desc["height"],desc["width"]
    size=max(1,int(a.micro*(1450000/(h*w))**1.5))
    heads=[]
    targets=[]
    sizes=[]
    with torch.no_grad():
        for pos in range(0,a.images,size):
            items=node.items[pos:pos+size]
            x=torch.zeros(len(items),3,h,w)
            m=torch.ones(len(items),h,w,dtype=torch.bool)
            for i,(image,t) in enumerate(items):
                y,z=image.shape[-2:];x[i,:,:y,:z].copy_(image);m[i,:y,:z]=False
                targets.append({k:t[k] for k in ("image_id","labels","boxes")})
            torch.mps.manual_seed(a.seed+pos)
            outputs=node.model(NestedTensor(x.to("mps"),m.to("mps")))
            batch=[*outputs["aux_outputs"],{k:v for k,v in outputs.items() if k!="aux_outputs"}]
            heads.append([{k:v.detach().cpu() for k,v in head.items()} for head in batch])
            sizes.append(len(items))
    joined=[{k:torch.cat([b[i][k] for b in heads]) for k in heads[0][i]} for i in range(len(heads[0]))]
    node.items.clear()
    torch.mps.empty_cache()
    result=audit(node.criterion,joined,targets,sizes,terms_for_update,classify_denominators)
    result.update(micro=sizes,padded=[h,w],ordered_ids_sha256=node.order_digest(0,a.images))
    (d/"detr-reductions.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({k:{'loss':max(result[k]['loss_abs'].values()),'grad':result[k]['gradient_max_abs'],
                            'assignment_differences':len(result[k]['assignments_different'])}
                      for k in ('cpu_vs_device','device_full_vs_micro')}))
    if not mask['verified_fix']:raise RuntimeError("CPU integer compatibility check failed")

if __name__=="__main__":main()
