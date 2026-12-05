"""Bidirectional transport for a pair of resident training replicas."""
from concurrent.futures import ThreadPoolExecutor

import torch

from ..wire import receive_sized, send


class GradientChannel:
    """Two synchronized replicas exchange one flat FP32 gradient in each direction."""
    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer
        self.sent = self.received = 0
        self.pool = ThreadPoolExecutor(1)

    def put(self, v):
        self.sent += send(self.writer, v)

    def get(self):
        value, n = receive_sized(self.reader)
        self.received += n
        return value

    def gradients(self, local):
        if local.device.type != "cpu" or local.dtype != torch.float32 or local.ndim != 1 or not local.is_contiguous():
            raise ValueError("Exchange requires a flat contiguous CPU FP32 gradient")
        src = memoryview(local.numpy()).cast("B")
        remote = torch.empty_like(local)
        dest = memoryview(remote.numpy()).cast("B")
        def write():
            self.writer.write(src)
            self.writer.flush()
        future = self.pool.submit(write)
        while len(dest):
            n = self.reader.readinto(dest)
            if not n:
                raise EOFError("Incomplete peer gradient")
            dest = dest[n:]
        future.result()
        self.sent += len(src)
        self.received += len(src)
        return local.add_(remote)

    def close(self):
        self.writer.close()
        self.reader.close()
        self.pool.shutdown()
