"""Run a from-scratch ResNet-50 epoch or a short real-data batch trial."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from examples.train_resnet50 import EpochOrder, evaluate, splits
from lulouchi import open_pool
from lulouchi.monitor_metrics import summarize_resources, system_samples
from lulouchi.pool_config import read_config


def write_json(path, data):
    partial = path.with_suffix(path.suffix + '.tmp')
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    partial.replace(path)


class SeededImages(Dataset):
    def __init__(self, data, seed):
        self.data, self.seed = data, seed

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        # Augmentation stays reproducible across process restarts and batch sizes.
        torch.random.default_generator.manual_seed(self.seed + index)
        return self.data[index]


def batches(size, offset, batch, seed):
    part = []
    for index in EpochOrder(size, seed, offset):
        part.append(index)
        offset += 1
        if len(part) == batch or (10*offset) % size == 0:
            yield part
            part = []
    if part:
        yield part


def stats(totals):
    count, loss_sum, top1, top5 = totals
    return dict(images=count, loss=loss_sum/count, top1=top1/count, top5=top5/count)


def run(args):
    cfg = read_config(args.config)
    shards = cfg['cluster']['shard_weights']
    batch = sum(shards)
    hosts = ['localhost', *(n['host'] for n in cfg['cluster']['workers'])]
    torch.set_num_threads(2)
    seed = 197
    torch.manual_seed(seed)
    train, val = splits(args)
    if (len(train),len(val),len(train.classes)) != (500000,100000,10000):
        raise ValueError('Expected verified iNaturalist 2021 mini 500000/100000 images and 10000 classes')
    options = dict(num_workers=args.workers, prefetch_factor=1) if args.workers else dict(num_workers=0)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    ckpt = dest/'last.pt'
    with open_pool(args.config) as model, system_samples(args.monitor_port, dest/'system.jsonl'):
        base = model.memory_stats(args.memory_target)
        lr = .05
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=.9, weight_decay=.0001)
        signature = dict(batch=batch, shards=shards, hosts=hosts, seed=seed, lr=lr,
                         classes=train.classes, train_dir=str(args.train_dir.resolve()), val_dir=str(args.val_dir.resolve()))
        offset = step = 0
        deciles = []
        if not args.trial and ckpt.is_file():
            state = torch.load(ckpt, weights_only=True, map_location='cpu')
            if state['signature'] != signature:
                raise ValueError('Checkpoint does not match experiment settings')
            model.module.load_state_dict(state['weights'])
            optimizer.load_state_dict(state['optimizer'])
            offset, step, deciles = state['offset'], state['step'], state['deciles']
            del state
            write_json(dest/'deciles.json',deciles)
        rollup = [sum(d['totals'][i] for d in deciles) for i in range(4)]
        write_json(dest/'setup.json', dict(nodes=model.nodes, batch=batch, shards=shards, initial_memory=base,
                   parameters=sum(p.numel() for p in model.parameters()),seed=seed, lr=lr,
                   train_images=len(train), val_images=len(val), classes=len(train.classes)))
        train_elapsed = sum(d['train_s'] for d in deciles)
        data = DataLoader(SeededImages(train, seed), batch_sampler=batches(len(train),offset,batch,seed), **options)
        model.train()
        segment = [0,0.,0,0]
        durations = []
        peaks = [dict(r) for r in base]
        combined_peak = sum(r['system_used_bytes'] for r in base)/sum(r['physical_bytes'] for r in base)
        def sample():
            nonlocal combined_peak
            readings = model.memory_stats()
            combined_peak = max(combined_peak, sum(r['system_used_bytes'] for r in readings)/sum(r['physical_bytes'] for r in readings))
            for peak, current in zip(peaks,readings,strict=True):
                for key in ('used_fraction','driver_bytes','process_peak_bytes','system_used_bytes'):
                    peak[key] = max(peak[key],current[key])
        def save_progress(phase):
            write_json(dest/'progress.json',dict(phase=phase,step=step,train_images=offset,batch=batch,
                       shards=shards,at=time.time(),train_loss=rollup[1]/offset if offset else None,
                       recent_images_s=segment[0]/sum(durations) if durations else None))
        save_progress('calibration' if args.trial else 'training')
        epoch_clock=dest/'epoch-clock.json'
        if not args.trial and not epoch_clock.exists():
            write_json(epoch_clock,dict(started_at=time.time()))
        last = time.monotonic()
        seg_start = time.time()
        probe_images = 0
        for x,y in data:
            y = y.to(model.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits,y)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                match = logits.topk(5).indices.eq(y[:, None])
                values = [len(y),loss.item()*len(y),match[:,0].sum().item(),match.any(1).sum().item()]
            if not math.isfinite(values[1]):
                raise FloatingPointError(f'Non-finite training loss at step {step+1}')
            torch.mps.synchronize()
            now = time.monotonic()
            durations.append(now-last)
            for i,v in enumerate(values):
                segment[i]+=v
                rollup[i]+=v
            step+=1
            offset+=len(y)
            if args.trial or step==1 or step%20==0 or offset % 50000 == 0:
                sample()
                save_progress('calibration' if args.trial else 'training')
            if args.trial:
                if step>2:
                    probe_images+=len(y)
                if step==args.trial:
                    timed=durations[2:]
                    write_json(dest/'trial.json',dict(batch=batch,shards=shards,steps=step,
                               measured_images=probe_images,images_s=probe_images/sum(timed),
                               step_median_s=statistics.median(timed),memory=peaks,
                               combined_used_fraction=combined_peak))
                    return
            elif offset % 50000 == 0:
                end=time.time()
                train_s=end-seg_start
                train_elapsed+=train_s
                entry=dict(decile=offset//50000,offset=offset,step=step,totals=segment.copy(),
                           train_s=train_s,cumulative_train_s=train_elapsed,images_s=segment[0]/train_s,
                           **stats(segment),cumulative=stats(rollup),lr=lr,
                           step_median_s=statistics.median(durations),step_p95_s=sorted(durations)[math.ceil(len(durations)*.95)-1],
                           memory=peaks,monitor=summarize_resources(dest/'system.jsonl',hosts,seg_start,end))
                deciles.append(entry)
                tmp=ckpt.with_suffix('.tmp')
                torch.save(dict(weights=model.module.state_dict(),optimizer=optimizer.state_dict(),offset=offset,
                                step=step,deciles=deciles,signature=signature),tmp)
                os.replace(tmp,ckpt)
                write_json(dest/'deciles.json',deciles)
                print(f'{offset//5000}% | {entry["images_s"]:.1f} images/s | loss {entry["loss"]:.4f}', flush=True)
                segment=[0,0.,0,0]
                durations=[]
                peaks=[dict(r) for r in model.memory_stats()]
                seg_start=time.time()
            last=time.monotonic()
        save_progress('validation')
        val_start = time.time()
        # Limit validation batches to the trained batch or 128 images per rank.
        val_batch = min(batch,128*len(shards))
        validation=evaluate(model,DataLoader(val,batch_size=val_batch,**options))
        elapsed=time.time()-val_start
        if not math.isfinite(validation['val_loss']) or validation['val_images']!=len(val):
            raise RuntimeError('Incomplete or non-finite validation')
        result=dict(status='complete',batch=batch,shards=shards,training=stats(rollup),
                    **validation,train_s=train_elapsed,val_s=elapsed,train_and_val_s=train_elapsed+elapsed,
                    epoch_wall_s=time.time()-json.loads(epoch_clock.read_text())['started_at'],
                    train_images_s=len(train)/train_elapsed,val_images_s=len(val)/elapsed,deciles=deciles,
                    validation_monitor=summarize_resources(dest/'system.jsonl',hosts,val_start,time.time()))
        write_json(dest/'result.json',result)
        save_progress('complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--train-dir',type=Path,required=True)
    parser.add_argument('--val-dir',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--trial',type=int,default=0)
    parser.add_argument('--memory-target',type=float,default=.70)
    parser.add_argument('--monitor-port',type=int,default=8791)
    args=parser.parse_args()
    if args.trial and args.trial<4:
        parser.error('At least four trial steps are needed')
    run(args)
