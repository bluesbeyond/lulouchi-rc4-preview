"""Independent upstream oracle, evaluated before opening each full-epoch job."""
import ast
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryFile

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision.models.segmentation import lraspp_mobilenet_v3_large

from examples.native_training.train import execution
from examples.native_training.workloads import datasets, inputs, native_model, objective, optimization


def definition(path, name, expected_digest):
    # Execute only the pinned original definition, without the tutorial's import-time training.
    source=path.read_bytes()
    if hashlib.sha256(source).hexdigest() != expected_digest:
        raise ValueError(f"Unexpected upstream revision: {path}")
    obj=next(node for node in ast.parse(source).body if getattr(node,'name',None)==name)
    scope={'torch':torch,'nn':nn}
    exec(compile(ast.Module(body=[obj],type_ignores=[]),str(path),'exec'),scope)
    return scope[name], hashlib.sha256(source).hexdigest()


def compare(left,right,atol,rtol):
    a,b=left.detach().cpu(),right.detach().cpu()
    torch.testing.assert_close(a,b,atol=atol,rtol=rtol,equal_nan=False)
    return float((a-b).abs().max())


def verify(case, data, weights, config, dest, upstream):
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    real,_=datasets(case,data)
    test=native_model(case,weights if case=='coco' else None).to('mps')
    if case=='fashion':
        cls,source=definition(upstream/'quickstart_tutorial.py', 'NeuralNetwork',
                                     'e4b0008511ad33277892c5831284b6c8808199345f79716439436158701cb163')
        oracle=cls().to('mps')
        native_loss=nn.CrossEntropyLoss()
    else:
        oracle=lraspp_mobilenet_v3_large(weights=None,weights_backbone=None,num_classes=21).to('mps')
        native_loss,source=definition(upstream/'segmentation-train.py', 'criterion',
                                     '78ae18d81f7fbe7fff51d98ff58fca50177f9c8854f4f64a43430eec5eeaba0e')
    oracle.load_state_dict(test.state_dict())
    oracle.train()
    test.train()
    opt,sch=optimization(case,test,8)
    refopt,refsch=optimization(case,oracle,8)
    records=[]
    ids=[id(t) for t in test.parameters()]
    with execution(case,test,Path(config)) as (forward,pool):
        for step,(start,n) in enumerate([(0,8),(8,7),(15,5)],1):
            batch=next(iter(DataLoader(Subset(real,range(start,start+n)),batch_size=n)))
            x,y=inputs(case,batch,'mps')
            if case=='coco' and step==2:
                y=y.clone()
                y[0,:160]=255
            opt.zero_grad()
            refopt.zero_grad()
            a,b=forward(x),oracle(x)
            av=a['out'] if case=='coco' else a
            bv=b['out'] if case=='coco' else b
            out_err=compare(av,bv,1e-4,2e-4)
            la,lb=objective(case,a,y),native_loss(b,y)
            loss_err=compare(la,lb,3e-6,1e-5)
            la.backward()
            lb.backward()
            grad_err=0.
            for (name,p),(rn,rp) in zip(test.named_parameters(),oracle.named_parameters(),strict=True):
                assert name==rn and (p.grad is None)==(rp.grad is None)
                if p.grad is not None:
                    grad_err=max(grad_err,compare(p.grad,rp.grad,4e-5,1e-3))
            opt.step()
            refopt.step()
            if sch:
                sch.step()
                refsch.step()
                assert sch.state_dict()==refsch.state_dict()
            param_err=max(compare(p,rp,2e-6,1e-5) for p,rp in zip(test.parameters(),oracle.parameters()))
            buffer_err=max((compare(bv,dict(oracle.named_buffers())[name],2e-6,1e-5) for name,bv in test.named_buffers()),default=0)
            momentum_err=max((compare(opt.state[p]['momentum_buffer'],refopt.state[rp]['momentum_buffer'],8e-5,1e-3)
                              for p,rp in zip(test.parameters(),oracle.parameters()) if 'momentum_buffer' in opt.state.get(p,{})),default=0)
            records.append(dict(step=step,images=n,loss=la.item(),loss_error=loss_err,logits_max=out_err,
                                gradient_max=grad_err,parameter_max=param_err,buffer_max=buffer_err,momentum_max=momentum_err))
        if case=='coco':
            assert sum(pool.calls.values())==3 and all(len(s)==2 for _,s in pool.shards)
        else:
            assert len(pool.last_shard_sizes)==2
        members=pool.nodes
    assert ids==[id(t) for t in test.parameters()]
    with TemporaryFile() as checkpoint:
        torch.save(test.state_dict(), checkpoint)
        checkpoint.seek(0)
        new = native_model(case, None)
        new.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    Path(dest).write_text(json.dumps(dict(passed=True,source_sha256=source,case=case,members=members,steps=records),indent=2)+'\n')
    print('VERIFIED',case,records[-1],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["fashion", "coco"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    verify(args.case, args.data, args.weights, args.pool, args.out, args.upstream)
