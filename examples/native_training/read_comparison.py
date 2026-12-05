"""Compare node-local and coordinator-fed input with the same complete native replicas."""
import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import statistics
import time

import torch
from torch.utils.data import DataLoader

from lulouchi.core.plan import microbatch_layout
from lulouchi.fixed_training import ActiveGroup
from lulouchi.pool_config import read_config
from . import replica_workloads
from .train import evaluate
from .workloads import datasets, optimization


def configuration(args):
    settings = dict(module=replica_workloads.__name__, deterministic_items=True)
    if args.case == "fashion":
        settings.update(factory="NeuralNetwork", dataset="fashion_data", training_step="fashion_step",
                        optimizer="fashion_optimizer", sample_order="sequential", shard_contract="independent_sample_mean")
    else:
        settings.update(factory="coco_model", kwargs={"weights": str(args.weights)}, dataset="coco_data",
                        loss_sum="coco_loss_sum", loss_units="coco_valid_pixels", optimizer="coco_optimizer",
                        sample_order="shuffled", shard_contract="rank_local_weighted_mean")
    return dict(workload=settings, code_dir=str(Path(__file__).resolve().parents[2]), data=str(args.data),
                data_source=args.source, manifest=args.manifest, audit_positions=True, seed=args.seed,
                loader_workers=0, physical_memory_target=args.memory_ceiling, timeout_seconds=120)


def run_steps(group, args, plan, updates, steps, out):
    batch = plan["batch"]
    n = group.members[0]["samples"]
    optimizer, scheduler = optimization(args.case, group.local.model, updates)
    records = []
    pos = 0
    all_links = group.links
    try:
        for i in range(steps):
            current = min(n-pos, batch)
            shards, micros = microbatch_layout(plan, current)
            if i == 0 or current != batch:
                group.links = all_links[:len(shards)-1]
                limit = ((steps-i) * batch if current == batch else current)
                if current == batch:
                    limit = min(limit, (n-pos)//batch*batch)
                group.configure(shards, micros, limit, offset=pos)
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            row = group.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            torch.mps.synchronize()
            elapsed = time.perf_counter()-start
            ranks = []
            for r in row["ranks"]:
                ranks.append(dict(host=r["memory"]["host"], reader=r["reader"], count=r["count"],
                                  first=r["sample_start"], stop=r["sample_stop"], units=r["loss_units"],
                                  forward_s=r["mps_forward_s"], backward_s=r["mps_backward_s"],
                                  loader_s=r["loader_wait_s"], arrival_s=r["gradient_delivery_s"],
                                  wait_after_delivery_s=r["wait_after_delivery_s"],
                                  weight_send_s=r.get("weight_send_s", 0.),
                                  gradient_return_s=r.get("gradient_return_s", 0.),
                                  tx=r.get("request_bytes",0), rx=r.get("response_bytes",0),
                                  system_used_gib=r["system_peak_bytes"]/2**30, driver_gib=r["memory"]["driver_bytes"]/2**30))
            rec = dict(step=i+1, seconds=elapsed, images=current, ranks=ranks, loss=row["loss"],
                       sync_wait_s=row["sync_wait_s"], coordinator_read_remote_s=row["coordinator_read_remote_s"],
                           weight_pack_s=row["weight_pack_s"], gradient_merge_s=row["gradient_merge_s"],
                       units=row["loss_units"], shards=shards, micros=micros)
            if "expected_loss_units" in row:
                rec["expected_units"] = row["expected_loss_units"]
                for rank, raw in zip(ranks, row["ranks"], strict=True):
                    rank["expected_units"] = raw["expected_loss_units"]
            records.append(rec)
            if out is not None:
                out.write(json.dumps(rec,allow_nan=False)+"\n")
            pos += current
    finally:
        group.links = all_links
    return records, optimizer, scheduler


def main(args):
    if args.case == "coco" and not args.weights:
        raise ValueError("Supply the same original state dictionary on both Macs")
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    nodes = read_config(args.pool)["cluster"]["workers"] if args.pool else []
    plans = json.loads(args.plans.read_text())
    if not isinstance(plans, list) or not plans:
        raise ValueError("Supply a nonempty JSON array of batch plans")
    if args.phase == "epoch" and len(plans) != 1:
        raise ValueError("A complete epoch takes one selected plan")
    result = dict(case=args.case, source=args.source, seed=args.seed, phase=args.phase, trials=[])
    with closing(ActiveGroup(configuration(args), nodes, args.out)) as group:
        result["members"] = group.members
        initial = {k:v.detach().cpu().clone() for k,v in group.local.model.state_dict().items()}
        n = group.members[0]["samples"]
        if n < 1:
            raise ValueError("A training epoch requires a nonempty dataset")
        for p in plans:
            if len(p["shares"]) != len(group.members):
                raise ValueError("Plan does not match participating machines")
            group.local.model.load_state_dict(initial)
            updates = math.ceil(n/p["batch"])
            with (args.out/"steps.jsonl").open("a") as out:
                tick = time.perf_counter()
                records,opt,sch = run_steps(group, args, p, updates, updates if args.phase=="epoch" else min(args.probe_steps, updates),
                                            out if args.phase=="epoch" else None)
                train_s=time.perf_counter()-tick
            warmups = 0 if args.phase == "epoch" else min(2, len(records)-1)
            rows = records[warmups:]
            trial=dict(plan=p, images_s=sum(r["images"] for r in rows)/sum(r["seconds"] for r in rows),
                       wait_s=statistics.mean(r["sync_wait_s"] for r in rows))
            if args.phase=="probe":
                trial.update(steps=records, warmup_steps=warmups, updates_per_epoch=updates)
            else:
                if sum(r["images"] for r in rows)!=n:
                    raise RuntimeError("Incomplete epoch")
                result.update(train_s=train_s, images=n, images_s=n/train_s, updates=len(rows),
                              final_loss=rows[-1]["loss"], mean_loss=sum(r["loss"]*r["units"] for r in rows)/sum(r["units"] for r in rows))
                torch.save(dict(model=group.local.model.state_dict(), optimizer=opt.state_dict(),
                                scheduler=sch.state_dict() if sch else None, updates=len(rows), plan=p),
                           args.out/"checkpoint.pt")
                _, val=datasets(args.case,args.data)
                result["validation"]=evaluate(args.case,group.local.model,DataLoader(val,batch_size=64 if args.case=="fashion" else 8),"mps")
            result["trials"].append(trial)
            print(args.phase, p, round(trial["images_s"],1), flush=True)
    if args.phase == "probe":
        result["fastest_measured_plan"] = max(result["trials"], key=lambda row: row["images_s"])["plan"]
    result["end_to_end_s"]=time.perf_counter()-started
    tmp=args.out/"result.tmp"
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    tmp.replace(args.out/"result.json")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case",choices=["fashion","coco"])
    cli.add_argument("phase",choices=["probe","epoch"])
    cli.add_argument("--source",choices=["node","coordinator"],default="node")
    for name in ("data","plans","out"):
        cli.add_argument("--"+name,required=True,type=Path)
    cli.add_argument("--manifest",required=True)
    cli.add_argument("--pool",type=Path)
    cli.add_argument("--weights",type=Path)
    cli.add_argument("--memory-ceiling",type=float,default=.60)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--probe-steps",type=int,default=7)
    args=cli.parse_args()
    if args.probe_steps<3:
        cli.error("Allow at least two warmups and one timed step")
    main(args)
