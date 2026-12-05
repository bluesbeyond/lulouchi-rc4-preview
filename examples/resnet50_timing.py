"""Time the training process from spawn to exit, including worker teardown."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def save(path, value):
    tmp=path.with_suffix('.timing.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    tmp.replace(path)


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--case-id', default='three-macs')
    opt,_=parser.parse_known_args()
    opt.output.mkdir(parents=True,exist_ok=True)
    cell=opt.output/opt.case_id
    cmd=[sys.executable,'-u','-m','examples.resnet50_local_run',*sys.argv[1:]]
    env=dict(os.environ,LULOUCHI_TIMED_RUN='1')
    start=time.monotonic()
    start_unix=time.time()
    rc=subprocess.call(cmd,env=env)
    end=time.monotonic()
    record=dict(start_unix=start_unix,exit_unix=time.time(),exit_code=rc,end_to_end_s=end-start)
    steps=cell/'rank-steps.jsonl'
    if steps.exists():
        with steps.open() as f:
            for line in f:
                row=json.loads(line)
                first,last=row.get('start_mono'),row.get('end_mono')
                if first is None or not start<=first<=last<=end:
                    continue
                stage=record.setdefault('train' if row['training'] else 'validation',
                                        dict(first_batch_start_mono=first,sum_batch_s=0,steps=0))
                stage.update(last_batch_end_mono=last, wall_s=last-stage['first_batch_start_mono'])
                stage['steps']+=1
                stage['sum_batch_s']+=last-first
    if 'train' in record:
        record['startup_to_train_s']=record['train']['first_batch_start_mono']-start
        last=record.get('validation',record['train'])
        record['first_train_to_last_batch_s']=last['last_batch_end_mono']-record['train']['first_batch_start_mono']
        record['last_batch_to_exit_s']=end-last['last_batch_end_mono']
        if 'validation' in record:
            record['train_to_validation_s']=last['first_batch_start_mono']-record['train']['last_batch_end_mono']
    save(opt.output/'timing.json',record)
    result=cell/'result.json'
    if rc==0 and result.exists() and 'train' in record:
        data=json.loads(result.read_text())
        data['timing']=record
        save(result,data)
    return rc if rc>=0 else 128-rc


if __name__=='__main__':
    sys.exit(main())
