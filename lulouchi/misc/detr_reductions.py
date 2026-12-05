"""Audit an existing DETR criterion on identical captured tensors. Diagnostic use only."""
import torch


def audit(criterion, outputs, targets, sizes, global_terms, denominators):
    """Compare the native CPU and device paths, and the external microbatch reduction."""
    import copy
    weights=criterion.weight_dict
    queries=outputs[-1]["pred_logits"].shape[1]
    counts=[len(t["labels"]) for t in targets]
    if not sizes or sum(sizes)!=len(targets):
        raise ValueError("Invalid captured microbatch layout")

    def evaluate(device, layout):
        native=copy.deepcopy(criterion).to(device)
        heads=[{k:v.detach().to(device).clone().requires_grad_() for k,v in h.items()} for h in outputs]
        labels=[{k:v.to(device) for k,v in t.items()} for t in targets]
        totals={}
        matches=[]
        pos=0
        for size in layout:
            sl=slice(pos,pos+size)
            partial=[{k:v[sl] for k,v in h.items()} for h in heads]
            def collect(module, args, result):
                matches.append([(i.cpu().tolist(),j.cpu().tolist()) for i,j in result])
            hook=native.matcher.register_forward_hook(collect)
            try:
                loss=native(dict(partial[-1],aux_outputs=partial[:-1]),labels[sl])
            finally:
                hook.remove()
            if len(layout)>1:
                loss=global_terms(loss,weights,denominators(counts[sl],queries,native.eos_coef),
                                  denominators(counts,queries,native.eos_coef))
            for k in weights:
                totals[k]=totals.get(k,0.)+loss[k]
            pos+=size
        sum(weights[k]*totals[k] for k in weights).backward()
        assignments=[[z for i in range(len(layout)) for z in matches[i*len(heads)+h]] for h in range(len(heads))]
        return ({k:v.item() for k,v in totals.items()},
                [v.grad.cpu() for head in heads for v in head.values()], assignments)

    def compare(a,b):
        left,g,m=a
        right,h,n=b
        differences=[dict(output=i,image=int(targets[j]["image_id"].item()),different_queries=len(set(zip(*x))^set(zip(*y))))
                     for i,(p,q) in enumerate(zip(m,n,strict=True)) for j,(x,y) in enumerate(zip(p,q,strict=True)) if x!=y]
        return dict(loss_abs={k:abs(left[k]-right[k]) for k in weights},
                    gradient_max_abs=max((x-y).abs().max().item() for x,y in zip(g,h,strict=True)),
                    gradient_relative_l2=(sum((x-y).double().square().sum().item() for x,y in zip(g,h))/
                                          max(1e-30,sum(x.double().square().sum().item() for x in g)))**.5,
                    assignments_different=differences)

    cpu=evaluate("cpu",[len(targets)])
    device=evaluate("mps",[len(targets)])
    micro=evaluate("mps",sizes)
    return dict(images=len(counts),queries=queries,boxes=sum(counts),matched=sum(min(n,queries) for n in counts),
                cpu_native_loss=cpu[0],device_native_loss=device[0],device_micro_loss=micro[0],
                cpu_vs_device=compare(cpu,device),device_full_vs_micro=compare(device,micro))
