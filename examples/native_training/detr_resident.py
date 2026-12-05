"""Node-local classic DETR replicas with an exact FP32 gradient exchange."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import threading
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from lulouchi.ssh import ssh_args
from lulouchi.train_memory import counters
from lulouchi.core.resident import GradientChannel

CLOCK = time.perf_counter
GIB = 2**30
REV = "29901c51d7fe8712168b8d0d64351170bc0f83e0"


class Memory:
    def __init__(self):
        initial = counters().read()
        self.capacity = initial["physical_bytes"]
        self.swap = initial["vm_pages"]["Swapouts"]
        self.baseline = self.peak = self.used(initial)
        self.driver = self.active = 0
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def used(self, row):
        return self.capacity - row["physical_free_bytes"]

    def observe(self):
        row = counters().read()
        used = self.used(row)
        with self.lock:
            self.peak = max(self.peak, used)
            self.driver = max(self.driver,torch.mps.driver_allocated_memory())
            self.active = max(self.active,torch.mps.current_allocated_memory())
        if used > .68*self.capacity or row["pressure"] >= 4 or row["vm_pages"]["Swapouts"] > self.swap:
            print(f"Memory guard: {used/GIB:.1f} GiB, pressure={row['pressure']}, swapouts={row['vm_pages']['Swapouts']}",file=sys.stderr,flush=True)
            os._exit(75)
        return used

    def watch(self):
        while not self.stop.wait(.15):
            self.observe()

    def reset(self):
        used = self.observe()
        with self.lock:
            self.peak = used
            self.driver = self.active = 0

    def report(self):
        self.observe()
        with self.lock:
            return self.peak/GIB


def classify_denominators(box_counts, queries, eos):
    matched = sum(min(n, queries) for n in box_counts)
    return matched + eos*(queries*len(box_counts)-matched), max(1,sum(box_counts))


def terms_for_update(losses, weights, local, full):
    """Undo each native micro-mean and reduce it over the same global images."""
    return {k:losses[k] * (local[0]/full[0] if k.split("_")[:2]==["loss","ce"] else local[1]/full[1])
            for k in weights}


def merge_stats(rows):
    return dict(images=sum(r["images"] for r in rows), boxes=sum(r["boxes"] for r in rows),
                matched=sum(r["matched"] for r in rows), height=max(r["height"] for r in rows),
                width=max(r["width"] for r in rows))


class Replica:
    revision = REV
    unit = "images"
    combine = staticmethod(merge_stats)

    def options(self, a):
        from main import get_args_parser
        return get_args_parser().parse_args(["--device","mps","--coco_path",str(a.data)])

    def optimizer_for(self):
        return torch.optim.AdamW([
            dict(params=[p for n,p in zip(self.keys,self.master) if "backbone" not in n]),
            dict(params=[p for n,p in zip(self.keys,self.master) if "backbone" in n],lr=self.args.lr_backbone)
        ],lr=self.args.lr, weight_decay=self.args.weight_decay,foreach=False)

    def describe(self, stats):
        return dict(global_pad=[stats["height"],stats["width"]],target_boxes=stats["boxes"])

    def loss_value(self, terms):
        return sum(v*self.criterion.weight_dict[k] for k,v in terms.items())

    def check_source(self, repo):
        if subprocess.check_output(["git","-C",repo,"rev-parse","HEAD"],text=True).strip()!=self.revision or subprocess.check_output(["git","-C",repo,"diff","--name-only","HEAD"]):
            raise ValueError("Expected the unmodified pinned upstream repository")

    def setup_optimizer(self):
        self.keys = [n for n,p in self.model.named_parameters() if p.requires_grad]
        self.master = [nn.Parameter(p.detach().clone()) for p in self.model.parameters() if p.requires_grad]
        self.optimizer = self.optimizer_for()
        self.model.to("mps")
        self.parameters=[p for p in self.model.parameters() if p.requires_grad]

    def finish_setup(self, a):
        self.order = torch.randperm(len(self.train),generator=torch.Generator().manual_seed(a.seed)).tolist()
        self.memory=Memory()
        self.peak_factor=1.0
        self.refresh=False
        self.start_position=self.start_step=0
        self.layout=hashlib.sha256(str([(n,list(p.shape),str(p.dtype)) for n,p in zip(self.keys,self.master)]).encode()).hexdigest()

    def __init__(self, a):
        self.a = a
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable")
        repo = Path(a.upstream).resolve()
        self.check_source(repo)
        sys.path.insert(0,str(repo))
        self.args = self.options(a)
        from models import build_model
        from datasets import build_dataset
        torch.set_num_threads(2)
        torch.manual_seed(a.seed)
        self.model,self.criterion,self.post = build_model(self.args)
        self.model.train()
        self.criterion.train()
        self.queries = getattr(self.model,"num_queries",getattr(self.args,"det_token_num",None))
        self.setup_optimizer()
        self.train = build_dataset(image_set="train",args=self.args)
        self.finish_setup(a)
        self.digest=hashlib.sha256(Path(a.data,"annotations","instances_train2017.json").read_bytes()).hexdigest()

    def evaluate(self, folder):
        from datasets import build_dataset,get_coco_api_from_dataset
        from engine import evaluate
        from util.misc import collate_fn
        val=build_dataset(image_set="val",args=self.args)
        result,_=evaluate(self.model,self.criterion,self.post,DataLoader(val,batch_size=2,collate_fn=collate_fn),
                          get_coco_api_from_dataset(val),torch.device("mps"),str(folder))
        return result

    def identity(self):
        h=hashlib.sha256()
        for t in self.model.state_dict().values():
            h.update(t.detach().cpu().contiguous().numpy().data)
        return dict(model=h.hexdigest(),schema=self.layout,annotation=self.digest,count=len(self.train),
                    gradient_bytes=sum(p.numel()*p.element_size() for p in self.parameters),torch=str(torch.__version__))

    def order_digest(self, pos, count):
        return hashlib.sha256(",".join(str(self.train.ids[self.order[i]]) for i in range(pos,pos+count)).encode()).hexdigest()

    def read(self, pos, count):
        self.memory.reset()
        start=CLOCK()
        self.items=[]
        for j in range(pos,pos+count):
            idx=self.order[j]
            seed=self.a.seed*len(self.train)+idx
            torch.default_generator.manual_seed(seed)
            random.seed(seed)
            image,t=self.train[idx]
            if t["image_id"].item()!=self.train.ids[idx]:
                raise RuntimeError("Unexpected registered image ID")
            self.items.append((image,t))
        counts=[len(t["labels"]) for _,t in self.items]
        self.input_pixels=sum(im.shape[-2]*im.shape[-1] for im,t in self.items)
        observed=hashlib.sha256(",".join(str(int(t["image_id"])) for _,t in self.items).encode()).hexdigest()
        desc=dict(images=count, ids=observed, boxes=sum(counts), matched=sum(min(n,self.queries) for n in counts),
                  height=max((im.shape[-2] for im,t in self.items),default=0),
                  width=max((im.shape[-1] for im,t in self.items),default=0))
        return desc,CLOCK()-start

    def constrain_micro(self, desc, micro):
        return micro

    def compute(self, desc, micro, pos):
        from util.misc import NestedTensor
        if self.a.area_reference:
            pixels=desc["height"]*desc["width"]
            # Calibration accounts for convolutional activations and the attention matrix.
            micro=max(1,math.floor(micro*(self.a.area_reference/pixels)**1.5))
        shape=(desc["height"],desc["width"],micro)
        if getattr(self,"previous_shape",shape)!=shape:
            # New padded dimensions need different Metal allocations.
            torch.mps.empty_cache()
        self.previous_shape=shape
        if getattr(self.a,"epoch",False):
            # Use completed-step peaks. Darwin's free-page counter can lag after
            # empty_cache, even when the next forward reuses the same storage.
            micro=max(1,math.floor(micro*self.peak_factor))
        micro=self.constrain_micro(desc,micro)
        self.model.zero_grad(set_to_none=True)
        matched=desc["matched"]
        scale=(matched+self.criterion.eos_coef*(self.queries*desc["images"]-matched), max(1,desc["boxes"]))
        total={}
        fwd=bwd=0.
        sizes=[]
        for j in range(0,len(self.items),micro):
            tick=CLOCK()
            items=self.items[j:j+micro]
            x=torch.zeros(len(items),3,desc["height"],desc["width"])
            mask=torch.ones((len(items),desc["height"],desc["width"]),dtype=torch.bool)
            targets=[]
            for i,(im,t) in enumerate(items):
                h,w=im.shape[-2:]
                x[i,:,:h,:w].copy_(im)
                mask[i,:h,:w]=False
                targets.append({k:v.to("mps") for k,v in t.items()})
            torch.mps.manual_seed(self.a.seed + pos+j)
            outputs=self.model(NestedTensor(x.to("mps"),mask.to("mps")))
            losses=self.criterion(outputs,targets)
            weights=self.criterion.weight_dict
            local=classify_denominators([len(t["labels"]) for t in targets], self.queries,self.criterion.eos_coef)
            parts=terms_for_update(losses,weights,local,scale)
            loss=sum(parts[k]*weights[k] for k in weights)
            vec=torch.stack([parts[k].detach() for k in weights]).cpu().tolist()
            for k,v in zip(weights,vec): total[k]=total.get(k,0.)+v
            torch.mps.synchronize()
            fwd+=CLOCK()-tick
            tick=CLOCK()
            loss.backward()
            torch.mps.synchronize()
            bwd+=CLOCK()-tick
            sizes.append(len(items))
            del loss,parts,losses,outputs,x,mask,targets
        self.items.clear()
        self.memory.observe()
        if not all(math.isfinite(v) for v in total.values()):raise ValueError("Nonfinite native loss")
        tick=CLOCK()
        if not sizes:
            gradients=torch.zeros(sum(p.numel() for p in self.master))
        else:
            gradients=torch.cat([p.grad.detach().reshape(-1) for p in self.parameters]).cpu()
        return gradients,dict(terms=total, micro=sizes,input_pixels=self.input_pixels,padded_pixels=sum(sizes)*desc["height"]*desc["width"],driver_gib=self.memory.driver/GIB,active_mps_gib=self.memory.active/GIB, forward_s=fwd, backward_s=bwd,pack_s=CLOCK()-tick)

    def prepare_gradient(self, gradient):
        return nn.utils.clip_grad_norm_(self.master,self.args.clip_max_norm,error_if_nonfinite=True)

    def update(self,gradient):
        self.optimizer.zero_grad(set_to_none=True)
        offset=0
        for p in self.master:
            p.grad=gradient.narrow(0,offset,p.numel()).view_as(p)
            offset+=p.numel()
        if offset!=gradient.numel():raise ValueError("Wrong global gradient length")
        norm=self.prepare_gradient(gradient)
        self.optimizer.step()
        with torch.no_grad():
            for dest,src in zip(self.parameters,self.master,strict=True):
                dest.copy_(src)
        torch.mps.synchronize()
        self.optimizer.zero_grad(set_to_none=True)
        return float(norm)

    def trim_cache(self):
        if self.memory.observe() > .55*self.memory.capacity:
            torch.mps.empty_cache()
        if getattr(self.a,"epoch",False):
            fraction=self.memory.report()*GIB/self.memory.capacity
            if fraction>.60:
                baseline=self.memory.baseline/self.memory.capacity
                scale=(.585-baseline)/max(.01,fraction-baseline)
                self.peak_factor=max(.38,self.peak_factor*min(.97,max(.72,scale)))
            elif fraction<.555:
                self.peak_factor=min(1.,self.peak_factor+.025)
            self.refresh=(fraction>.65 or (fraction>.62 and self.peak_factor<.55))

    def checkpoint(self, path, step, pos, batch):
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".partial")
        torch.save(dict(model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),updates=step,
                        position=pos,batch=batch,annotation=self.digest,revision=self.revision,seed=self.a.seed),tmp)
        tmp.replace(path)

    def restore(self, path):
        saved=torch.load(path,map_location="cpu",weights_only=True)
        if (saved["annotation"],saved["revision"],saved["seed"])!=(self.digest,self.revision,self.a.seed):
            raise ValueError("Checkpoint does not match this DETR dataset, model and seed")
        self.model.load_state_dict(saved["model"],strict=True)
        with torch.no_grad():
            for name,master in zip(self.keys,self.master,strict=True):
                master.copy_(saved["model"][name])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.start_position=saved["position"]
        self.start_step=saved["updates"]
        if not (0 < self.start_position <= len(self.train) and
                self.start_step==math.ceil(self.start_position/saved["batch"])):
            raise ValueError("Checkpoint cursor is invalid")
        return saved["batch"]


def worker(a, link, replica_type):
    node=replica_type(a)
    if a.resume: node.restore(a.resume)
    link.put(node.identity())
    while True:
        msg=link.get()
        if msg["op"]=="snapshot":
            node.checkpoint(a.state_dir/msg["slot"],msg["step"],msg["pos"],msg["batch"])
            link.put(dict(step=msg["step"],model=node.identity()["model"]))
            continue
        if msg["op"]=="finish":
            link.put(node.identity())
            return
        pos,n,micro=msg["pos"],msg["count"],msg["micro"]
        desc,read_s=node.read(pos,n)
        link.put(desc)
        tick=CLOCK()
        common=link.get()
        read_wait=CLOCK()-tick
        g,row=node.compute(common,micro,pos)
        link.put({"ready":True})
        tick=CLOCK()
        if link.get()!={"op":"exchange"}:raise RuntimeError("Expected gradient exchange")
        ready_wait=CLOCK()-tick
        tick=CLOCK()
        g=link.gradients(g)
        exchange=CLOCK()-tick
        norm=node.update(g)
        node.trim_cache()
        link.put(dict(row,read_s=read_s,peak_gib=node.memory.report(),read_wait_s=read_wait,ready_wait_s=ready_wait,exchange_s=exchange,norm=norm,refresh=node.refresh))


def main(a, replica_type=Replica):
    if a.worker:
        inp=sys.stdin.buffer
        out=os.fdopen(os.dup(1),"wb")
        os.dup2(2,1)
        worker(a,GradientChannel(inp,out),replica_type)
        return
    folder=Path(a.out)
    folder.mkdir(parents=True,exist_ok=False)
    clock=CLOCK()
    link=proc=None
    with (folder/"worker.log").open("w") as log:
        try:
            if a.peer:
                cfg=json.loads(Path(a.peer).read_text())
                remote=[*cfg["env"],cfg["python"],"-Bu",cfg["entry"],"--worker","--upstream",cfg.get("upstream",a.upstream),
                        "--data",cfg["data"],"--seed",str(a.seed),"--area-reference",str(a.area_reference)]
                if a.epoch: remote.append("--epoch")
                if a.state_dir:
                    peer_state=Path(cfg.get("state_dir",str(a.state_dir)))
                    remote.extend(["--state-dir",str(peer_state)])
                    if a.resume:
                        remote.extend(["--resume",str(peer_state/a.resume.name)])
                elif a.resume:
                    remote.extend(["--resume",str(a.resume)])
                proc=subprocess.Popen([*ssh_args(cfg["node"]),shlex.join(remote)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
                link=GradientChannel(proc.stdout,proc.stdin)
            node=replica_type(a)
            if a.resume and (not a.epoch or node.restore(a.resume)!=sum(a.shards)):
                raise ValueError("Resume requires the same effective batch in a full epoch")
            ident=node.identity()
            if link and link.get()!=ident:raise ValueError("Initial model, gradient schema or dataset differ across ranks")
            clock_train=CLOCK()
            batch=sum(a.shards)
            N=len(node.train) if a.epoch else a.steps*batch
            if N>len(node.train):raise ValueError("Window exceeds epoch")
            slot=1 if a.resume and a.resume.name=="slot0.pt" else 0
            pos=node.start_position
            rows=[]
            manifest_sha=hashlib.sha256()
            with (folder/"steps.jsonl").open("x",buffering=1) as file:
                while pos<N:
                    tick=CLOCK()
                    n=min(N-pos,batch)
                    nl=min(n,max(1,round(n*a.shards[0]/batch)))
                    nr=n-nl
                    if link:
                        sent,received=link.sent,link.received
                        link.put(dict(op="step",pos=pos+nl,count=nr,micro=a.micro[1]))
                    desc,read_s=node.read(pos,nl)
                    read_wait=CLOCK()
                    remote_desc=link.get() if link else None
                    if desc["images"]!=nl or desc["ids"]!=node.order_digest(pos,nl):
                        raise RuntimeError("Local training range disagrees with the ordered COCO IDs")
                    if link and (remote_desc["images"]!=nr or remote_desc["ids"]!=node.order_digest(pos+nl,nr)):
                        raise RuntimeError("Peer training range disagrees with the ordered COCO IDs")
                    common=node.combine([desc,remote_desc]) if link else desc
                    read_wait=CLOCK()-read_wait
                    if link:link.put(common)
                    g,row=node.compute(common,a.micro[0],pos)
                    wait=exchange=0.
                    if link:
                        before=CLOCK()
                        if not link.get()["ready"]:raise RuntimeError("Peer gradient unavailable")
                        wait=CLOCK()-before
                        link.put({"op":"exchange"})
                        t=CLOCK()
                        g=link.gradients(g)
                        exchange=CLOCK()-t
                    t=CLOCK()
                    norm=node.update(g)
                    node.trim_cache()
                    update=CLOCK()-t
                    commit=CLOCK()
                    peer=link.get() if link else None
                    commit=CLOCK()-commit
                    if peer and peer["norm"]!=norm:raise ValueError("Replicas disagree on the global gradient norm")
                    terms={k:v+(peer["terms"].get(k,0.) if peer else 0.) for k,v in row["terms"].items()}
                    loss=node.loss_value(terms)
                    row.update(read_s=read_s,peak_gib=node.memory.report())
                    step=node.start_step+len(rows)+1
                    record=dict(step=step,pos=pos,unit=node.unit,images=n,seconds=CLOCK()-tick,local=row,remote=peer,
                                **node.describe(common),
                                image_ids_sha256=node.order_digest(pos,n),
                                loss=loss,norm=norm,read_wait_s=read_wait,ready_wait_s=wait,exchange_s=exchange,
                                commit_wait_s=commit,update_s=update,tx=link.sent-sent if link else 0,rx=link.received-received if link else 0)
                    manifest_sha.update(record["image_ids_sha256"].encode())
                    print(json.dumps(record,allow_nan=False),file=file)
                    print(f"step {step}: {record['seconds']:.2f}s {row['peak_gib']:.1f} GiB",flush=True)
                    rows.append(record)
                    pos+=n
                    refresh=node.refresh or (peer and peer.get("refresh",False))
                    if a.epoch and a.state_dir and pos<N and (step==3 or step%25==0 or refresh):
                        name=f"slot{slot}.pt"
                        if link:link.put(dict(op="snapshot",slot=name,step=step,pos=pos,batch=batch))
                        node.checkpoint(a.state_dir/name,step,pos,batch)
                        snapshot=dict(step=step,model=node.identity()["model"])
                        if link and link.get()!=snapshot:raise ValueError("Snapshot model digests differ")
                        from lulouchi.job_files import save
                        save(a.state_dir/"latest.json",dict(**snapshot,pos=pos,slot=name,run=str(folder)))
                        slot=1-slot
                        if refresh:
                            if link:
                                link.put(dict(op="finish"))
                                if link.get()["model"]!=snapshot["model"]:raise ValueError("Restart hash mismatch")
                            save(folder/"recycle.json",dict(step=step,pos=pos))
                            return
            train_s=CLOCK()-clock_train
            if link:link.put(dict(op="finish"))
            final=node.identity()
            if link and link.get()!=final:raise ValueError("Final resident model hashes disagree")
            if a.epoch:
                node.checkpoint(folder/"checkpoint.pt",node.start_step+len(rows),pos,batch)
                validation=node.evaluate(folder)
            else:validation=None
            result=dict(unit=node.unit,start=ident,final=final,peer_verified=bool(link),images=pos,updates=node.start_step+len(rows),resume_position=node.start_position,session_images=pos-node.start_position,train_s=train_s,
                        wall_s=CLOCK()-clock,validation=validation,shards=a.shards,micro=a.micro,baseline=node.memory.baseline/GIB,
                        order_sha256=manifest_sha.hexdigest(),area_reference=a.area_reference)
            (folder/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        finally:
            if link: link.close()
            if proc:
                try:proc.wait(timeout=8)
                except subprocess.TimeoutExpired:proc.terminate();proc.wait()


def run_cli(replica_type=Replica):
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","upstream"):p.add_argument("--"+k,required=True)
    p.add_argument("--worker",action="store_true")
    p.add_argument("--epoch",action="store_true")
    p.add_argument("--resume",type=Path)
    p.add_argument("--state-dir",type=Path)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--out")
    p.add_argument("--peer")
    p.add_argument("--shards",type=int,nargs="+",default=[2])
    p.add_argument("--micro",type=int,nargs="+",default=[2])
    p.add_argument("--steps",type=int,default=3)
    p.add_argument("--area-reference",type=int,default=0,
                   help="Calibrated padding area; scale the microbatch for larger or smaller padded images")
    args=p.parse_args()
    if not args.worker and (len(args.micro)!=len(args.shards) or len(args.micro)!=1+bool(args.peer) or
                            min(*args.micro,*args.shards)<1 or any(m>s for m,s in zip(args.micro,args.shards))):
        p.error("One positive shard and physical microbatch per participating node required")
    main(args,replica_type)


if __name__=="__main__":
    run_cli()
