"""Length-delimited messages on a trusted SSH session."""

import io
import os
import socket
import struct

import torch


def cpu_thread_info():
    """Record native thread budgets after the workload has loaded its numerical libraries."""
    names = ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
    configured = {key: os.environ[key] for key in names if key in os.environ}
    try:
        from threadpoolctl import threadpool_info
        pools = [{"api": row["internal_api"], "threads": row["num_threads"]} for row in threadpool_info()]
    except (ImportError, OSError):
        pools = None
    return {"torch": torch.get_num_threads(), "configured": configured, "loaded_pools": pools}


def node_info():
    probe = torch.ones(1, device="mps").cpu().item()
    return {"host": socket.gethostname(), "pid": os.getpid(), "torch": str(torch.__version__),
            "device": "mps", "probe": probe, "recommended_memory_bytes": torch.mps.recommended_max_memory(),
            "cpu_threads": cpu_thread_info()}


def write_frame(stream, data):
    stream.write(struct.pack("!Q", len(data)))
    stream.write(data)
    stream.flush()


def read_frame(stream):
    header = stream.read(8)
    if len(header) != 8:
        raise EOFError("Worker connection closed before the frame header arrived")
    size, = struct.unpack("!Q", header)
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("Worker connection closed during tensor transfer")
    return data


def send(stream, message):
    buffer = io.BytesIO()
    torch.save(message, buffer)
    with buffer.getbuffer() as payload:
        write_frame(stream, payload)
        return 8 + len(payload)


def receive_sized(stream):
    payload = read_frame(stream)
    with io.BytesIO(payload) as buffer:
        message = torch.load(buffer, map_location="cpu", weights_only=True)
    return message, 8 + len(payload)


def receive(stream):
    return receive_sized(stream)[0]


def signature(module):
    def describe(items):
        return [(name, tuple(tensor.shape), str(tensor.dtype)) for name, tensor in items]

    return {
        "parameters": describe(module.named_parameters()),
        "buffers": describe(module.named_buffers()),
        "modules": [name for name, _ in module.named_modules()],
    }


def pack_tensors(tensors, bucket_bytes=16 * 1024**2):
    """Stage dense tensors in dtype-matched buckets, preserving missing gradients."""
    buckets = []
    pending = {}

    def flush(entries):
        indices, shapes, parts = zip(*entries)
        flat = parts[0] if len(parts) == 1 else torch.cat(parts)
        buckets.append((indices, shapes, flat.cpu().contiguous()))

    for index, tensor in enumerate(tensors):
        if tensor is None:
            continue
        key = (tensor.device, tensor.dtype)
        entries, used = pending.get(key, ([], 0))
        size = tensor.numel() * tensor.element_size()
        if entries and used + size > bucket_bytes:
            flush(entries)
            entries, used = [], 0
        entries.append((index, tuple(tensor.shape), tensor.detach().reshape(-1)))
        pending[key] = (entries, used + size)
    for entries, _ in pending.values():
        flush(entries)
    return buckets


def unpack_tensors(buckets, count, device):
    tensors = [None] * count
    for indices, shapes, flat in buckets:
        flat = flat.to(device)
        offset = 0
        for index, shape in zip(indices, shapes, strict=True):
            size = torch.Size(shape).numel()
            tensors[index] = flat.narrow(0, offset, size).view(shape)
            offset += size
        if offset != flat.numel():
            raise ValueError("Tensor bucket size mismatch")
    return tensors
