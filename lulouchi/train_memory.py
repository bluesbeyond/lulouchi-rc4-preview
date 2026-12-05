"""In-process Darwin and MPS counters for a training replica."""
import ctypes
from functools import lru_cache
import os
import socket
import struct
import time

import torch


class VM(ctypes.Structure):
    # Stable prefix of Darwin vm_statistics64 through HOST_VM_INFO64 revision 1.
    _fields_ = [(k, ctypes.c_uint32) for k in ('free', 'active', 'inactive', 'wired')]
    _fields_ += [(k, ctypes.c_uint64) for k in (
        'zero_fills', 'reactivations', 'pageins', 'pageouts', 'faults', 'cow_faults',
        'lookups', 'hits', 'purges')]
    _fields_ += [(k, ctypes.c_uint32) for k in ('purgeable', 'speculative')]
    _fields_ += [(k, ctypes.c_uint64) for k in ('decompressions', 'compressions', 'swapins', 'swapouts')]
    _fields_ += [(k, ctypes.c_uint32) for k in ('compressor', 'throttled', 'file_backed', 'anonymous')]
    _fields_ += [('uncompressed_in_compressor', ctypes.c_uint64)]


class DarwinCounters:
    def __init__(self):
        self.lib = ctypes.CDLL('/usr/lib/libSystem.B.dylib', use_errno=True)
        self.proc = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
        self.host_port = self.lib.mach_host_self()
        self.name = socket.gethostname()
        self.total = self.sysctl(b'hw.memsize', ctypes.c_uint64)
        self.page_size = os.sysconf('SC_PAGE_SIZE')

    def sysctl(self, name, kind):
        value = kind()
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if self.lib.sysctlbyname(name, ctypes.byref(value), ctypes.byref(size), None, 0):
            raise OSError(ctypes.get_errno(), os.fsdecode(name))
        return value.value

    def read(self):
        start = time.perf_counter_ns()
        vm = VM()
        count = ctypes.c_uint(ctypes.sizeof(vm) // 4)
        rc = self.lib.host_statistics64(self.host_port, 4, ctypes.byref(vm), ctypes.byref(count))
        if rc or count.value * 4 < ctypes.sizeof(vm):
            raise RuntimeError(f'host_statistics64 failed ({rc}, {count.value} words)')
        info = ctypes.create_string_buffer(1024)
        if self.proc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)):
            raise OSError(ctypes.get_errno(), 'proc_pid_rusage')
        ru = struct.unpack_from('=35Q', info, 16)
        used = self.total - (vm.free + vm.inactive) * self.page_size
        vm_pages = {label: getattr(vm, key) for label, key in (
            ('Pages occupied by compressor', 'compressor'), ('Compressions', 'compressions'),
            ('Decompressions', 'decompressions'), ('Swapins', 'swapins'), ('Swapouts', 'swapouts'))}
        # Darwin includes speculative pages in free_count. vm_stat lists them separately.
        physical_free = (vm.free - vm.speculative) * self.page_size
        row = dict(at=time.time(), host=self.name, physical_bytes=self.total, page_bytes=self.page_size,
                   physical_free_bytes=physical_free, physical_free_fraction=physical_free/self.total,
                   system_used_bytes=used, used_fraction=used/self.total, process_bytes=ru[7],
                   process_peak_bytes=ru[28], rss_bytes=ru[6], process_wired_bytes=ru[5],
                   process_pageins=ru[4], process_read_bytes=ru[16], process_write_bytes=ru[17],
                   process_logical_writes=ru[27], instructions=ru[29], cycles=ru[30],
                   process_cpu_s=time.process_time(), interrupt_wakeups=ru[3],
                   pressure=self.sysctl(b'kern.memorystatus_vm_pressure_level', ctypes.c_int),
                   vm_pages=vm_pages)
        row['vm_other_pages'] = {k: getattr(vm, k) for k in ('free','active','inactive','wired',
            'purgeable','file_backed','anonymous','uncompressed_in_compressor','faults','cow_faults',
            'pageins','pageouts','reactivations','purges')}
        row['sample_ns'] = time.perf_counter_ns() - start
        return row


@lru_cache(maxsize=1)
def counters():
    return DarwinCounters()


def sample(target=None, *, limit_bytes=None, include_thermal=False, use_physical_free=False, release_cache=False):
    if release_cache:
        torch.mps.synchronize()
        torch.mps.empty_cache()
    row = counters().read()
    if include_thermal:
        if __package__:
            from .resource_probe import thermal_pressure
        else:
            from resource_probe import thermal_pressure
        row['thermal'] = thermal_pressure()
    row['driver_bytes'] = torch.mps.driver_allocated_memory()
    row['tensor_bytes'] = torch.mps.current_allocated_memory()
    if target is not None:
        recommended = torch.mps.recommended_max_memory()
        used = (row['physical_bytes'] - row['physical_free_bytes']
                if use_physical_free else row['system_used_bytes'])
        budget = int(row['physical_bytes'] * target) - used + row['driver_bytes']
        if limit_bytes is not None:
            budget = min(budget, limit_bytes)
        if budget <= 0:
            raise RuntimeError('Existing system memory use is above the training target')
        fraction = min(1., budget / recommended)
        configured = os.environ.get('PYTORCH_MPS_HIGH_WATERMARK_RATIO')
        if configured is not None and float(configured) > 0:
            fraction = min(fraction, float(configured))
        torch.mps.set_per_process_memory_fraction(fraction)
        row['allocator_budget_bytes'] = int(recommended * fraction)
    return row
