"""A local-data ResNet-50 replica. SSH stdout is reserved for framework frames."""
import os
import socket
import sys
import time
import threading
from collections import deque
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.models import resnet50

from examples.resnet50_epoch import SeededImages
from examples.train_resnet50 import splits
from lulouchi.wire import pack_tensors, receive, send, unpack_tensors
from lulouchi.train_memory import counters, sample as memory_sample


def steps(size, offset, shards, boundary):
    total = sum(shards)
    while offset < size:
        count = min(total, size-offset, boundary - offset % boundary)
        cuts = [0]
        for i in range(1, len(shards)):
            cuts.append((count * sum(shards[:i]) + total // 2) // total)
        cuts.append(count)
        yield offset, [b-a for a,b in zip(cuts,cuts[1:])]
        offset += count


class LocalBatches:
    def __init__(self, size, start, shards, rank, micro, training, seed):
        self.size, self.start, self.shards = size, start, shards
        self.rank, self.micro, self.training, self.seed = rank, micro, training, seed

    def __iter__(self):
        order = (torch.randperm(self.size, generator=torch.Generator().manual_seed(self.seed)).tolist()
                 if self.training else range(self.size))
        boundary = self.size // 10 if self.training else self.size
        for offset, sizes in steps(self.size, self.start, self.shards, boundary):
            begin = offset + sum(sizes[:self.rank])
            end = begin + sizes[self.rank]
            for pos in range(begin, end, self.micro):
                yield list(order[pos:min(end,pos+self.micro)])


def synchronize_backward(gradient):
    torch.mps.synchronize()


def synchronize_block(module, inputs, output):
    if module.training:
        torch.mps.synchronize()
        if output.requires_grad:
            output.register_hook(synchronize_backward)


class Rank:
    def __init__(self, cfg):
        self.rank = cfg['rank']
        self.seed = cfg['seed']
        torch.set_num_threads(2)
        torch.manual_seed(self.seed)
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable on "+socket.gethostname())
        folder = Path(cfg['data'])
        train, val = splits(SimpleNamespace(train_dir=folder/'train_mini', val_dir=folder/'val'))
        if (len(train),len(val),len(train.classes)) != (500000,100000,10000):
            raise ValueError("Unexpected iNaturalist splits on "+socket.gethostname())
        self.datasets = {'training':SeededImages(train,self.seed), 'validation':val}
        self.model = resnet50(weights=None,num_classes=10000).to("mps")
        if cfg.get('sync_blocks'):
            for stage in (self.model.layer1,self.model.layer2,self.model.layer3,self.model.layer4):
                for block in stage:
                    block.register_forward_hook(synchronize_block)
        self.parameters = list(self.model.parameters())
        self.micro = cfg['micro'][self.rank]
        self.workers = cfg['workers']
        self.iterator = None
        self.initial_memory = memory_sample(cfg.get('memory_target'))
        self.samples = deque(maxlen=600)
        self.sample_lock = threading.Lock()
        self.stopped = threading.Event()
        self.sampler = threading.Thread(target=self.sample_memory, daemon=True)
        self.sampler.start()

    def sample_memory(self):
        while not self.stopped.wait(1):
            row = counters().read()
            with self.sample_lock:
                self.samples.append(row)

    def close(self):
        self.stopped.set()
        self.sampler.join()

    def set_phase(self, phase, start, shards, buffers=None):
        self.training = phase == 'training'
        self.model.train(self.training)
        if buffers is not None:
            with torch.no_grad():
                for name,b in self.model.named_buffers():
                    b.copy_(buffers[name])
        dataset = self.datasets[phase]
        batches = LocalBatches(len(dataset),start,shards,self.rank,self.micro,self.training,self.seed)
        extra = {'prefetch_factor':1} if self.workers else {}
        self.iterator = iter(DataLoader(dataset,batch_sampler=batches,num_workers=self.workers,**extra))

    def load_weights(self, buckets):
        with torch.no_grad():
            for p,v in zip(self.parameters,unpack_tensors(buckets,len(self.parameters),'mps'),strict=True):
                p.copy_(v)

    def compute(self, count, global_count):
        self.model.zero_grad(set_to_none=True)
        losses, hit1, hit5 = 0.,0,0
        seen = 0
        io_s = 0.
        start = time.monotonic()
        with torch.set_grad_enabled(self.training):
            while seen < count:
                fetch = time.monotonic()
                x,y = next(self.iterator)
                io_s += time.monotonic() - fetch
                x,y = x.to('mps'),y.to('mps')
                scores = self.model(x)
                loss_sum = F.cross_entropy(scores,y,reduction='sum')
                if self.training:
                    (loss_sum / global_count).backward()
                with torch.no_grad():
                    matched = scores.topk(5).indices.eq(y[:,None])
                    losses += loss_sum.item()
                    hit1 += matched[:,0].sum().item()
                    hit5 += matched.any(dim=1).sum().item()
                seen += len(y)
        if seen != count:
            raise RuntimeError(f"Data sampler mismatch: expected {count}, got {seen}")
        compute_s = time.monotonic() - start - io_s
        sample = memory_sample()
        with self.sample_lock:
            samples = list(self.samples)
            self.samples.clear()
        self.last_sample = dict(rank=self.rank, count=count, io_s=io_s, compute_s=compute_s,
                                memory=sample, vm_pages=sample['vm_pages'], pressure=sample['pressure'],
                                system_samples=samples)
        return [seen,losses,hit1,hit5]


def worker():
    writer = os.fdopen(os.dup(sys.stdout.fileno()),'wb')
    os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    reader = sys.stdin.buffer
    try:
        node = Rank(receive(reader))
        send(writer,{'host':socket.gethostname(),'rank':node.rank,'device':'mps'})
        while True:
            msg = receive(reader)
            if msg['op']=='close':
                node.close()
                return
            if 'weights' in msg:
                node.load_weights(msg.pop('weights'))
            if msg['op']=='phase':
                node.set_phase(msg['phase'],msg['offset'],msg['shards'],msg.get('buffers'))
                send(writer,{'ready':True})
            elif msg['op']=='step':
                metrics = node.compute(msg['count'],msg['total'])
                reply = {'metrics':metrics, 'telemetry':node.last_sample}
                if node.training:
                    reply['gradients'] = pack_tensors(p.grad for p in node.parameters)
                send(writer,reply)
                del reply
            else:
                raise ValueError(msg['op'])
            del msg
    except EOFError:
        return
    except BaseException:
        send(writer,{'error':traceback.format_exc()})
        raise


if __name__=='__main__':
    worker()
