"""Calibrate and train one iNaturalist epoch on each requested Apple Silicon pool."""
import argparse
import csv
import fcntl
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from lulouchi.pool_config import read_config

CASES=[('studio1',[]),('studios',[0]),('studio1-macbook',[1]),('three-macs',[0,1])]
LABELS=['Studio 1','Studio 1 + Studio 2','Studio 1 + MacBook','Studio 1 + Studio 2 + MacBook']


def record(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(tmp,path)


def config_at(path, master, source, indices, sizes):
    cluster=master['cluster']
    model_file=(source.parent/master['model']['file']).resolve()
    lines=['[model]','file = '+json.dumps(str(model_file)),'factory = "build_model"',
           'kwargs = { num_classes = 10000 }','','[cluster]',
           f'timeout_seconds = {cluster.get("timeout_seconds",300)}','shard_weights = '+json.dumps(sizes),'workers = [']
    for i in indices:
        n=cluster['workers'][i]
        lines.append('  { '+', '.join(f'{k} = {json.dumps(v)}' for k,v in n.items())+' },')
    path.write_text('\n'.join(lines+ [']','']))


def run_epoch(args, directory, config, trial=False):
    cmd=[sys.executable,'-m','examples.resnet50_epoch','--config',str(config),'--output',str(directory),
         '--train-dir',str(args.data/'train_mini'),'--val-dir',str(args.data/'val'),'--workers',str(args.workers),
         '--memory-target',str(args.memory_target),'--monitor-port',str(args.monitor_port)]
    if trial: cmd+=['--trial','5']
    with (directory/'run.log').open('ab') as log:
        with subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT) as proc:
            try: return proc.wait()
            except BaseException:
                proc.terminate();proc.wait();raise


def tune(args, cell, master, indices, sizes, notify):
    tried={}
    limit=args.memory_target
    def probe(weights):
        key=tuple(weights)
        if key in tried: return tried[key]
        directory=cell/'calibration'/('-'.join(map(str,weights)))
        directory.mkdir(parents=True,exist_ok=True)
        cfg=directory/'pool.toml'
        config_at(cfg,master,args.config,indices,weights)
        path=directory/'trial.json'
        if not path.exists():
            notify('calibration',shards=weights,probe=str(directory.name))
            rc=run_epoch(args,directory,cfg,trial=True)
            if rc:
                tail=(directory/'run.log').read_bytes()[-12000:].decode(errors='replace')
                if not (rc in (-6,-9) or any(t in tail.lower() for t in ('memory','buffer size','ndarray','allocation','out of resources','32-bit index','2**32','mpsgraph does not support'))):
                    raise RuntimeError(f'Calibration failed in {directory}: {tail[-1500:]}')
                record(path,dict(shards=weights,status='capacity_limit',error=tail[-700:]))
        result=json.loads(path.read_text())
        tried[key]=result
        return result
    last_good=None
    # Bounds grow by at most 2x. Fresh processes release each probe's Metal allocator.
    for _ in range(12):
        r=probe(sizes)
        if not r.get('images_s') or max(x['used_fraction'] for x in r['memory'])>limit+.035:
            if last_good:
                mid=[max(1,round((a+b)/2)) for a,b in zip(last_good,sizes)]
                if tuple(mid) not in tried: probe(mid)
            else:
                sizes=[max(1,n//2) for n in sizes]
                if tuple(sizes) not in tried: continue
            break
        last_good=sizes
        fr=r['combined_used_fraction']
        if fr>=limit-.025: break
        nxt=[]
        for n,m in zip(sizes,r['memory']):
            headroom=limit*m['physical_bytes']-m['system_used_bytes']
            scale=max(1.,min(2.,1.+.9*headroom/max(m['process_peak_bytes'],1)))
            nxt.append(max(n,round(n*scale/4)*4))
        if nxt==sizes: break
        sizes=nxt
    good=[r for r in tried.values() if r.get('images_s') and max(x['used_fraction'] for x in r['memory'])<=limit+.035]
    if not good: raise RuntimeError(f'No stable batch inside the memory budget in {cell}')
    best_usage=max(r['combined_used_fraction'] for r in good)
    floor=min(limit-.08,best_usage-.045)
    eligible=[r for r in good if r['combined_used_fraction']>=floor]
    selected=max(eligible,key=lambda r:r['images_s'])
    # For different chips test whether shifting work preserves memory and improves throughput.
    if 1 in indices:
        chosen=selected['shards']
        for sign in (-1,1):
            altered=list(chosen)
            delta=max(4,round(.15*chosen[-1]/4)*4)
            altered[0]-=sign*delta;altered[-1]+=sign*delta
            if min(altered)<=0: continue
            r=probe(altered)
            if r.get('images_s') and max(m['used_fraction'] for m in r['memory'])<=limit+.035 and r['combined_used_fraction']>=floor:
                eligible.append(r)
        selected=max(eligible,key=lambda r:r['images_s'])
    return dict(selected=selected,target=limit,attempts=list(tried.values()))


def summary(root):
    lines=['# ResNet-50 · iNaturalist 2021 mini','',
           '| Configuration | Batch by node | Images/s | Training (s) | Validation (s) | Epoch (s) | Train loss | Val loss | Top-1 | Top-5 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    records=[]
    for (key,_),name in zip(CASES,LABELS):
        d=root/key
        short='Pending'
        if (d/'result.json').exists():
            r=json.loads((d/'result.json').read_text())
            short=f"{r['shards']} | {r['train_images_s']:.2f} | {r['train_s']:.1f} | {r['val_s']:.1f} | {r['epoch_wall_s']:.1f} | {r['training']['loss']:.4f} | {r['val_loss']:.4f} | {r['top1']:.2%} | {r['top5']:.2%}"
        lines.append(f'| {name} | {short} |')
        if (d/'deciles.json').exists():
            for row in json.loads((d/'deciles.json').read_text()):
                records.append(dict(case=name,**{k:row[k] for k in ('decile','offset','step','train_s','cumulative_train_s','images_s','loss','top1','top5','step_median_s','step_p95_s')},cumulative_loss=row['cumulative']['loss']))
    (root/'summary.md').write_text('\n'.join(lines)+'\n')
    if records:
        with (root/'deciles.csv').open('w') as out:
            w=csv.DictWriter(out,list(records[0]));w.writeheader();w.writerows(records)


def run(args):
    root=args.output
    master=read_config(args.config)
    manifest=dict(cases=[dict(id=c,name=n) for (c,_),n in zip(CASES,LABELS)],data=str(args.data.resolve()),
                  train_images=500000,val_images=100000,epochs=1,seed=197,memory_target=args.memory_target,
                  config=str(args.config.resolve()),monitor_port=args.monitor_port)
    path=root/'experiment.json'
    if path.exists() and json.loads(path.read_text())!=manifest: raise ValueError('Output belongs to a different experiment')
    record(path,manifest)
    check_monitor(args.monitor_port)
    summary(root)
    for (case,indices),name in zip(CASES,LABELS):
        cell=root/case
        cell.mkdir(exist_ok=True)
        if (cell/'result.json').exists(): continue
        def notify(phase,**values):
            record(root/'state.json',dict(case=case,name=name,phase=phase,at=time.time(),**values))
        sel=cell/'selection.json'
        if not sel.exists():
            sizes=[32]+[16 if i==1 else 32 for i in indices]
            record(sel,tune(args,cell,master,indices,sizes,notify))
        selected=json.loads(sel.read_text())['selected']
        cfg=cell/'pool.toml'
        config_at(cfg,master,args.config,indices,selected['shards'])
        notify('training',shards=selected['shards'])
        if run_epoch(args,cell,cfg):
            raise RuntimeError(f'Training failed: {cell}/run.log')
        summary(root)
    record(root/'state.json',dict(phase='complete',at=time.time()))


def check_monitor(port):
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=5)
    try:
        c.request('GET','/api/resources');r=json.load(c.getresponse())
        if len(r.get('nodes',[]))<1: raise ValueError('Monitor has no node inventory')
    finally: c.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('resnet50-inat2021.toml'))
    parser.add_argument('--data',type=Path,default=Path.home()/'Datasets/inaturalist2021')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--memory-target',type=float,default=.70)
    parser.add_argument('--monitor-port',type=int,default=8791)
    args=parser.parse_args()
    if not 0<args.memory_target<1: parser.error('Choose a memory fraction between zero and one')
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'matrix.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try: run(args)
        except Exception as exc:
            record(args.output/'error.json',dict(at=time.time(),error=repr(exc)));raise
