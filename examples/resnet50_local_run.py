"""One locally sharded iNaturalist epoch over Lulouchi's native SSH/Torch protocol."""
import os
import sys

# The lightweight parent observes the exit of this process, including Python/MPS cleanup.
if (__name__=='__main__' and '--output' in sys.argv and not os.environ.pop('LULOUCHI_TIMED_RUN', None)):
    os.execv(sys.executable,[sys.executable,'-m','examples.resnet50_timing',*sys.argv[1:]])

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import hashlib
import json
import math
from pathlib import Path
import shlex
import socket
import statistics
import subprocess
import time

import torch
from tqdm import tqdm

from examples.resnet50_epoch import stats,write_json
from examples.resnet50_local_rank import Rank,steps
from lulouchi.monitor_metrics import system_samples,summarize_resources
from lulouchi.pool_config import read_config
from lulouchi.train_preflight import check as check_memory
from lulouchi.ssh import ssh_args
from lulouchi.metal import metal_failures
from lulouchi.wire import pack_tensors,receive_sized,send,unpack_tensors


def source_bundle():
    from lulouchi.source_archive import experiment_sources
    return experiment_sources(Path(__file__).resolve().parents[1])


class Peer:
    def __init__(self,node,code,log):
        ssh=ssh_args(node)
        directory='.cache/lulouchi/local-train-source/'+hashlib.sha256(code).hexdigest()[:20]
        staging=f'mkdir -p {directory} && /usr/bin/tar -xf - -C {directory}'
        subprocess.run([*ssh,staging],check=True,input=code,timeout=60)
        cmd=shlex.join(['/usr/bin/caffeinate','-i',node['python'],'-u','-m','examples.resnet50_local_rank'])
        self.p=subprocess.Popen([*ssh,f'cd {directory} && exec {cmd}'],
                                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)

    def call(self,msg):
        start=time.monotonic()
        sent=send(self.p.stdin,msg)
        written=time.monotonic()
        result,received=receive_sized(self.p.stdout)
        if 'telemetry' in result:
            result['telemetry']['rpc'] = dict(request_bytes=sent,reply_bytes=received,
                serialize_and_send_s=written-start,wait_and_receive_s=time.monotonic()-written)
        if 'error' in result:
            raise RuntimeError(result['error'])
        return result

    def close(self):
        self.p.stdin.close()
        try: self.p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        self.p.stdout.close()


def run(args):
    root=args.output.resolve()
    cell=root/args.case_id
    cell.mkdir(parents=True,exist_ok=True)
    results=cell/'result.json'
    if results.exists():
        print('Completed run already exists',flush=True)
        return
    opts=read_config(args.config)
    nodes=opts['cluster']['workers']
    shards,micro=args.shards,args.micro
    if len(nodes)+1!=len(shards) or len(micro)!=len(shards) or min(shards+micro)<1:
        raise ValueError('Specify one positive shard and microbatch per participating node')
    hosts=[args.monitor_host,*(n['host'] for n in nodes)]
    settings=dict(hosts=hosts,shards=shards,micro=micro,data=str(args.data),seed=197,classes=10000,lr=.05)
    if args.sync_blocks: settings['sync_blocks']=True
    check=cell/'last.pt'
    statefile=root/'state.json'
    def phase(name):
        write_json(statefile,dict(case=args.case_id,name=args.case_name,phase=name,shards=shards,at=time.time()))
        write_json(root/'queue.json',dict(state=name,at=time.time()))
    write_json(root/'experiment.json',dict(cases=[dict(id=args.case_id,name=args.case_name)],**settings))
    write_json(cell/'selection.json',{'selected':{'shards':shards,'micro':micro}})
    metal_error=metal_failures([root/'run.log',*(cell/f'rank-{i}.log' for i in range(1,len(hosts)))])
    phase('preflight')
    preflight=check_memory(args.config,args.required_free_gib,root/'preflight.json')
    if args.guard_pressure:
        for node in preflight['nodes']:
            if node['canary']['tensor_after'] != 0:
                node["reasons"].append("retained the MPS canary")
            available=min(s['available_estimate'] for s in node['samples'])
            if available < args.min_free_fraction * node['physical_bytes']:
                node["reasons"].append(f"available memory below {args.min_free_fraction:.0%} of physical memory")
            first,last=node['samples'][0],node['samples'][-1]
            if last['compressed'] - first['compressed'] > 1024**3:
                node["reasons"].append("compressor grew by over 1 GiB during preflight")
            node['ready']=not node['reasons']
        preflight['ready']=all(n['ready'] for n in preflight['nodes'])
        write_json(root/'preflight.json',preflight)
        if not preflight['ready']:
            reasons=[n['host']+' '+', '.join(n['reasons']) for n in preflight['nodes'] if n['reasons']]
            raise RuntimeError('Preflight blocked: '+' | '.join(reasons))
    phase('preparing_training')
    with ExitStack() as stack:
        stack.enter_context(system_samples(args.monitor_port,cell/'system.jsonl'))
        code=source_bundle()
        peers=[]
        for i,n in enumerate(nodes,1):
            log=stack.enter_context((cell/f'rank-{i}.log').open('ab'))
            peer=Peer(n,code,log)
            stack.callback(peer.close)
            peers.append(peer)
        pool=stack.enter_context(ThreadPoolExecutor(max_workers=max(1,len(peers))))
        cfg=dict(seed=197,data=str(args.data),micro=micro,workers=args.workers,memory_target=args.memory_target,sync_blocks=args.sync_blocks)
        step_log=stack.enter_context((cell/'rank-steps.jsonl').open('a',buffering=1))
        futures=[pool.submit(p.call,dict(cfg,rank=i)) for i,p in enumerate(peers,1)]
        local=Rank(dict(cfg,rank=0))
        stack.callback(local.close)
        members=[{'host':socket.gethostname(),'rank':0,'device':'mps'},*(f.result() for f in futures)]
        write_json(cell/'setup.json',dict(nodes=members,settings=settings))
        print('MPS replicas:',members,flush=True)
        optimizer=torch.optim.SGD(local.parameters,lr=.05,momentum=.9,weight_decay=.0001)
        offset,step,deciles,train_s=0,0,[],0.
        totals=[0,0.,0,0]
        if check.exists():
            c=torch.load(check,map_location='cpu',weights_only=True)
            if c['settings']!=settings: raise ValueError('Checkpoint and settings differ')
            local.model.load_state_dict(c['weights'])
            optimizer.load_state_dict(c['optimizer'])
            offset,step,deciles,train_s,totals=(c[k] for k in ('offset','step','deciles','train_s','totals'))
            del c
            write_json(cell/'deciles.json',deciles)
        epoch_clock=cell/'epoch-clock.json'
        if not epoch_clock.exists(): write_json(epoch_clock,{'start':time.time()})
        def start_phase(name,begin,weights):
            phase(name)
            msg=dict(op='phase',phase=name,offset=begin,shards=weights)
            if name=='validation':
                msg['weights']=pack_tensors(local.parameters)
                msg['buffers']={n:v.cpu() for n,v in local.model.named_buffers()}
            fs=[pool.submit(p.call,msg) for p in peers]
            local.set_phase(name,begin,weights)
            for f in fs:f.result()

        pressured_steps=0
        segment_peak_bytes=[0 for _ in hosts]
        def update(sizes,training):
            nonlocal pressured_steps
            start=time.monotonic()
            n=sum(sizes)
            msg={'op':'step','total':n}
            if training and peers:msg['weights']=pack_tensors(local.parameters)
            packed=time.monotonic()
            fs=[pool.submit(p.call,dict(msg,count=size)) for p,size in zip(peers,sizes[1:])]
            scores=local.compute(sizes[0],n)
            rank_samples=[local.last_sample]
            wait_s=0.0
            merge_s=0.0
            for f in fs:
                before_wait=time.monotonic()
                reply=f.result()
                arrived=time.monotonic()
                wait_s += arrived-before_wait
                rank_samples.append(reply['telemetry'])
                for i,v in enumerate(reply['metrics']): scores[i]+=v
                if training:
                    grads=unpack_tensors(reply.pop('gradients'),len(local.parameters),'mps')
                    for param,g in zip(local.parameters,grads,strict=True):
                        param.grad.add_(g)
                    del grads
                merge_s += time.monotonic()-arrived
            if scores[0]!=n or not math.isfinite(scores[1]): raise RuntimeError(f'Invalid metrics: {scores}')
            optimizer_start=time.monotonic()
            if training:optimizer.step()
            torch.mps.synchronize()
            finished=time.monotonic()
            step_log.write(json.dumps(dict(at=time.time(),start_mono=start,end_mono=finished,
                                     training=training,step=step+int(training),
                                     elapsed_s=finished-start,ranks=rank_samples,
                                     weight_pack_s=packed-start, peer_wait_after_local_s=wait_s,
                                     gradient_merge_s=merge_s, optimizer_and_sync_s=time.monotonic()-optimizer_start))+'\n')
            if training:
                for rank, sample in enumerate(rank_samples):
                    for tick in sample['system_samples']:
                        if tick['at'] >= wall_start:
                            segment_peak_bytes[rank]=max(segment_peak_bytes[rank],tick['system_used_bytes'])
                    segment_peak_bytes[rank]=max(segment_peak_bytes[rank],sample['memory']['system_used_bytes'])
            if args.guard_pressure:
                failure=metal_error()
                if failure:
                    raise RuntimeError(f'Metal command buffer failure in {failure}; GPU computation may be incomplete')
            if args.guard_pressure and training:
                # Individual transitions can occur while macOS reclaims file caches.
                # Stop if a rank stays under pressure for multiple seconds on consecutive steps.
                warning = any(sum(row['pressure'] != 1 for row in r['system_samples']) >= 2
                              for r in rank_samples)
                critical = any(row['pressure'] == 4 for r in rank_samples for row in r['system_samples'])
                pressured_steps = pressured_steps + 1 if warning else 0
                if critical or pressured_steps >= 2:
                    raise RuntimeError('Capacity limit: sustained macOS memory pressure on a training rank')
            return scores

        barlog=stack.enter_context((root/'tqdm.log').open('a',buffering=1))
        def progress(name,bar,aggregate,speed,validation=0):
            write_json(cell/'progress.json',dict(phase=name,step=step,train_images=offset,val_images=validation,
                       train_loss=totals[1]/max(1,totals[0]),recent_images_s=speed,
                       current_loss=aggregate[1]/max(1,aggregate[0]),tqdm=str(bar),at=time.time()))
        if offset<500000:
            start_phase('training',offset,shards)
            with tqdm(total=500000,initial=offset,desc='Train',unit='img',file=barlog,mininterval=1,disable=False,
                      dynamic_ncols=False,ncols=112,smoothing=.15) as bar:
                seg=time.monotonic()
                wall_start=time.time()
                part=[0,0.,0,0]
                times=[]
                progress('training',bar,totals,0)
                for _,sizes in steps(500000,offset,shards,50000):
                    t=time.monotonic()
                    values=update(sizes,True)
                    dt=time.monotonic()-t
                    times.append(dt)
                    for i,v in enumerate(values):
                        totals[i]+=v
                        part[i]+=v
                    offset+=values[0]
                    step+=1
                    loss=values[1]/values[0]
                    bar.set_postfix_str(f'loss={loss:.4f} step={step}',refresh=False)
                    bar.update(values[0])
                    progress('training',bar,values,values[0]/dt)
                    if args.trial_steps and step >= args.trial_steps:
                        write_json(cell/'trial.json',dict(steps=step,shards=shards,micro=micro,images=offset))
                        phase('trial_complete')
                        return
                    if offset%50000==0:
                        elapsed=time.monotonic()-seg
                        train_s+=elapsed
                        deciles.append(dict(decile=offset//50000,offset=offset,step=step,train_s=elapsed,
                            cumulative_train_s=train_s,images_s=part[0]/elapsed,**stats(part),cumulative=stats(totals),
                            step_median_s=statistics.median(times), system_peak_bytes=dict(zip(hosts,segment_peak_bytes)),
                            monitor=summarize_resources(cell/'system.jsonl',hosts,wall_start,time.time())))
                        tmp=check.with_suffix('.tmp')
                        torch.save(dict(weights=local.model.state_dict(),optimizer=optimizer.state_dict(),
                                settings=settings,offset=offset,step=step,deciles=deciles,train_s=train_s,totals=totals),tmp)
                        tmp.replace(check)
                        write_json(cell/'deciles.json',deciles)
                        segment_peak_bytes=[0 for _ in hosts]
                        seg=time.monotonic()
                        wall_start=time.time()
                        part=[0,0.,0,0]
                        times=[]
        val_shards=[min(128,v) for v in micro]
        start_phase('validation',0,val_shards)
        validation=[0,0.,0,0]
        val_start=time.monotonic()
        with tqdm(total=100000,desc='Val',unit='img',file=barlog,mininterval=1,disable=False,ncols=112) as bar:
            for _,sizes in steps(100000,0,val_shards,100000):
                values=update(sizes,False)
                for i,v in enumerate(values): validation[i]+=v
                bar.update(values[0])
                progress('validation',bar,validation,validation[0]/(time.monotonic()-val_start),validation[0])
        val_s=time.monotonic()-val_start
        val=stats(validation)
        write_json(results,dict(status='complete',shards=shards,micro=micro,training=stats(totals),
                   train_s=train_s,train_images_s=500000/train_s,val_s=val_s,val_loss=val['loss'],val_images=val['images'],
                   top1=val['top1'],top5=val['top5'],epoch_wall_s=time.time()-json.loads(epoch_clock.read_text())['start'],deciles=deciles))
        phase('complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--shards',nargs='+',required=True,type=int)
    parser.add_argument('--micro',nargs='+',required=True,type=int)
    parser.add_argument('--workers',default=4,type=int)
    parser.add_argument('--required-free-gib',type=float,nargs='+',required=True)
    parser.add_argument('--sync-blocks',action='store_true')
    parser.add_argument('--guard-pressure',action='store_true')
    parser.add_argument('--min-free-fraction',type=float,default=.80)
    parser.add_argument('--trial-steps',type=int,default=0)
    parser.add_argument('--monitor-host',default='localhost')
    parser.add_argument('--monitor-port',default=8791,type=int)
    parser.add_argument('--case-id',default='three-macs')
    parser.add_argument('--case-name',default='Three Macs · Node-local image reads')
    parser.add_argument('--memory-target',type=float,default=.70)
    args=parser.parse_args()
    if not 0 <= args.min_free_fraction <= 1: parser.error('min-free-fraction must be in [0,1]')
    if not 0 < args.memory_target <= 1: parser.error('memory target must be in (0,1]')
    if Path(args.case_id).name!=args.case_id or args.case_id in ('','.','..'): parser.error('invalid case id')
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'job.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:run(args)
        except BaseException as exc:
            write_json(args.output/'error.json',{'error':repr(exc),'at':time.time()})
            raise
