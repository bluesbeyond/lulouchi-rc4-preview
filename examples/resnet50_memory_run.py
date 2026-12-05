"""Run a fresh, memory-targeted dual-Studio epoch after a completed baseline."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time


def read(path):
    return json.loads(path.read_text())


def store(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def metrics(cell):
    with (cell/'rank-steps.jsonl').open() as source:
        rows = [r for r in map(json.loads, source) if r['training']]
    steady = rows[3:]
    if not steady:
        raise ValueError('No post-warmup training measurements')
    totals = [sum(r['count'] for r in step['ranks']) for step in steady]
    nodes = []
    for i in range(len(rows[0]['ranks'])):
        series = [v for step in steady for v in step['ranks'][i]['system_samples']]
        if not series:
            raise ValueError('No in-flight memory measurements')
        used = sorted(s['used_fraction'] for s in series)
        last = rows[-1]['ranks'][i]['memory']
        nodes.append(dict(host=last['host'], samples=len(used), median=statistics.median(used),
                          p95=used[math.ceil(.95*len(used))-1], peak=used[-1],
                          fraction_at_80=sum(v>=.80 for v in used)/len(used),
                          pressure_warning_samples=sum(v['pressure']!=1 for v in series),
                          process_peak_gib=last['process_peak_bytes']/2**30,
                          native_sample_us=statistics.median(v['sample_ns'] for v in series)/1000,
                          swapout_gib=(series[-1]['vm_pages']['Swapouts']-series[0]['vm_pages']['Swapouts'])
                                      *last['page_bytes']/2**30))
    return dict(nodes=nodes, measured_images_s=sum(totals)/sum(r['elapsed_s'] for r in steady))


def capacity_error(msg):
    return any(k in msg.lower() for k in ('capacity limit', 'metal command buffer failure', 'out of memory', 'out of resources',
               'insufficient memory', '2**32', '32-bit index', 'allocation failed', 'invalid buffer size'))


def execute(args, directory, size, trial):
    directory.mkdir(parents=True, exist_ok=True)
    cell = directory/'studios'
    cmd = [sys.executable, '-u', '-m', 'examples.resnet50_local_run', '--config', str(args.config),
           '--output', str(directory), '--case-id', 'studios', '--case-name', 'Two Studios · High-memory experiment',
           '--data', str(args.data), '--shards', str(size), str(size), '--micro', str(size), str(size),
           '--workers', '3', '--memory-target', '.90', '--required-free-gib', '135', '135', '--guard-pressure']
    if trial:
        # Cross the first partial-batch/checkpoint boundary, then exercise the normal shape again.
        cmd += ['--trial-steps', str(math.ceil(50000/(2*size))+4)]
    for attempt in range(4):
        with (directory/'run.log').open('ab') as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
        if rc == 0:
            marker = cell/('trial.json' if trial else 'result.json')
            if not marker.exists():
                raise RuntimeError(f'Run exited without {marker}')
            (directory/'error.json').unlink(missing_ok=True)
            return dict(size=size, **metrics(cell))
        error_file=directory/'error.json'
        tail=(directory/'run.log').read_bytes()[-3500:].decode(errors='replace')
        err = read(error_file).get('error','') if error_file.exists() else ''
        if 'Preflight blocked' in err and attempt < 3:
            time.sleep(12)
            continue
        if capacity_error(err + tail):
            return dict(size=size, capacity_error=err or tail[-600:])
        raise RuntimeError(f'Run failed in {directory}: {err or tail[-1200:]}')


def run(args):
    root=args.output
    def phase(name, **extra):
        store(root/'state.json',dict(case='studios',name='Two Studios · High-memory experiment',phase=name,at=time.time(),**extra))
        store(root/'queue.json',dict(state=name,at=time.time(),**extra))

    store(root/'experiment.json',dict(cases=[dict(id='studios',name='Two Studios · High-memory experiment')]))
    if (root/'studios/result.json').exists():
        return
    phase('waiting_for_baseline')
    # The baseline locks this file until its workers and DataLoaders have exited.
    with (args.after/'job.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        baseline=read(args.after/'studios/result.json')
        if baseline.get('status')!='complete' or baseline.get('val_images')!=100000:
            raise RuntimeError('Baseline validation is incomplete')
    target=.80
    probes=root/'calibration'
    probes.mkdir(exist_ok=True)
    attempts={}
    history=root/'capacity.json'
    if history.exists():
        attempts={r['size']:r for r in read(history)['trials']}
    def probe(size):
        if size not in attempts:
            phase('calibration',local_batch=size)
            result=execute(args,probes/str(size),size,True)
            attempts[size]=result
            store(history,dict(target=target, allocator_target=.90, trials=list(attempts.values())))
        return attempts[size]

    for size in (1250,1400,1550,1650):
        result=probe(size)
        if 'nodes' not in result:
            # A command-buffer error can depend on the shape of one particular kernel.
            # Try one other shape while macOS pressure remains normal.
            if size==1400 and 'metal command buffer' in result.get('capacity_error','').lower():
                continue
            break
        if min(n['median'] for n in result['nodes'])>=target:
            break
    good=[s for s,r in attempts.items() if 'nodes' in r]
    bad=[s for s,r in attempts.items() if 'capacity_error' in r]
    if bad:
        upper=min(bad)
        for size in (1100,1000,800,625,500,250):
            if good or size >= upper:
                continue
            result=probe(size)
            if 'nodes' in result:
                good.append(size)
            else:
                upper=size
        if good and max(good)<upper and upper-max(good)>=70:
            probe((upper+max(good))//2)
    stable=[r for r in attempts.values() if 'nodes' in r]
    if not stable:
        raise RuntimeError('Every measured microbatch encountered memory pressure or an allocator limit')
    def preference(r):
        lower=min(n['median'] for n in r['nodes'])
        return (lower>=target, r['measured_images_s'] if lower>=target else lower)
    selected=max(stable,key=preference)
    candidates=[selected['size']]+sorted({r['size'] for r in stable if r['size']<selected['size']}
                   | {s for s in (1000,800,625,500,250) if s<selected['size']},reverse=True)
    for size in candidates:
        store(root/'chosen.json',dict(local_batch=size, physical_memory_target=target,
              allocator_target=.9,trial=attempts.get(size),baseline_train_images_s=baseline['train_images_s']))
        result=execute(args,root,size,False)
        if 'nodes' in result:
            store(root/'memory-summary.json',result)
            return
        # Keep failed measurements and checkpoints when retrying with different optimizer steps.
        failed=root/f'pressure-at-{size}'
        failed.mkdir(exist_ok=False)
        for name in ('studios','tqdm.log','run.log','error.json','preflight.json'):
            path=root/name
            if path.exists():
                path.rename(failed/name)
        store(failed/'reason.json',result)
    raise RuntimeError('Every epoch attempt hit a capacity limit')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('after','output','config','data'):
        parser.add_argument('--'+key,required=True,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'scheduler.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run(args)
        except Exception as exc:
            store(args.output/'error.json',dict(at=time.time(),error=str(exc)))
            raise
