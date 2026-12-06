"""Read one macOS node. Also sent over SSH as a standalone stdlib script."""
import ctypes
import datetime
from functools import lru_cache
import hashlib
import json
import math
import os
import platform
import plistlib
import re
import socket
import subprocess
import stat
import sys
import time
from pathlib import Path
from xml.parsers.expat import ExpatError


def run(*argv):
    return subprocess.check_output(argv, timeout=2, stderr=subprocess.DEVNULL)


def sysctl(key):
    return run("/usr/sbin/sysctl", "-n", key).decode().strip()


def registry(name):
    return plistlib.loads(run("/usr/sbin/ioreg", "-a", "-r", "-c", name, "-d", "1"))[0]


def app_processes(name):
    """Observe a macOS app bundle and its descendants without recording command arguments."""
    rows = run("/bin/ps", "-axo", "pid=,ppid=,rss=,time=,comm=").decode(errors="replace").splitlines()
    table = {}
    roots = set()
    bundle = name.casefold() + ".app"
    for row in rows:
        parts = row.strip().split(None, 4)
        if len(parts) != 5:
            continue
        pid, parent, rss, cpu, executable = parts
        days, _, clock = cpu.rpartition("-")
        seconds = 0.
        for field in clock.split(":"):
            seconds = seconds * 60 + float(field)
        table[int(pid)] = (int(parent), int(rss) * 1024, int(days or 0)*86400 + seconds)
        if bundle in (p.casefold() for p in Path(executable).parts):
            roots.add(int(pid))
    members = roots.copy()
    while children := {pid for pid, (parent, _, _) in table.items()
                       if parent in members and pid not in members}:
        members.update(children)
    return {str(pid): dict(rss_bytes=table[pid][1], cpu_seconds=table[pid][2])
            for pid in sorted(members)}


def cpu_ticks():
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    ticks = (ctypes.c_uint32 * 4)()
    length = ctypes.c_uint32(4)
    if lib.host_statistics(lib.mach_host_self(), 3, ticks, ctypes.byref(length)) == 0:
        return list(ticks)  # user, system, idle, nice


def memory_readings():
    info = run("/usr/bin/vm_stat").decode()
    size = int(re.search(r"page size of (\d+) bytes", info)[1])
    counts = {k: int(v) for k, v in re.findall(r"^([^:\n]+):\s*(\d+)\.", info, re.M)}
    return dict(physical_free_bytes=size*counts["Pages free"],
                memory_available=size*(counts["Pages free"]+counts["Pages inactive"]),
                compressed_bytes=size*counts["Pages occupied by compressor"],
                wired_bytes=size*counts["Pages wired down"], swapouts=counts.get("Swapouts"),
                swapins=counts.get("Swapins"), page_bytes=size)


def available():
    return memory_readings()["memory_available"]


def traffic(peer):
    if not peer:
        return {}
    family = ["-inet6"] if ":" in peer else []
    route = run("/sbin/route", "-n", "get", *family, peer).decode()
    iface = re.search(r"^\s*interface:\s*(\S+)", route, re.M)[1]
    rows = run("/usr/sbin/netstat", "-ibn", "-I", iface).decode().splitlines()
    for row in rows[1:]:
        fields = row.split()
        if len(fields) >= 9 and fields[2].startswith("<Link#"):
            # Read from the right; some interfaces have an empty hardware address.
            return {"iface": iface, "rx_bytes": int(fields[-5]), "tx_bytes": int(fields[-2])}
    return {"iface": iface}


def asitop_power(directory=Path("/private/tmp")):
    """Read a recent powermetrics plist left by asitop without launching a collector."""
    now = time.time()
    files = []
    for p in directory.glob("asitop_powermetrics[0-9]*"):
        info = p.lstat()
        if stat.S_ISREG(info.st_mode) and info.st_uid in (0, os.getuid()) and now - info.st_mtime < 15:
            files.append((info.st_mtime, p))
    for _, path in sorted(files, reverse=True):
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid not in (0, os.getuid()):
                continue
            f.seek(max(0, info.st_size - 512 * 1024))
            payload = f.read(512 * 1024)
        for raw in reversed(payload.split(b"\0")):
            if not raw.strip():
                continue
            try:
                record = plistlib.loads(raw.strip())
            except (plistlib.InvalidFileException, ExpatError, ValueError):
                continue
            stamp = record.get("timestamp")
            if not isinstance(stamp, datetime.datetime):
                continue
            age = now - stamp.replace(tzinfo=datetime.timezone.utc).timestamp()
            if not -2 <= age < 15:
                continue
            processor = record.get("processor", {})
            elapsed = record.get("elapsed_ns")
            watts = {}
            for component in ("cpu", "gpu", "ane"):
                milliwatts = processor.get(component + "_power")
                energy = processor.get(component + "_energy")
                if milliwatts is None and isinstance(energy, (int, float)) and elapsed and elapsed > 0:
                    milliwatts = energy * 1e9 / elapsed  # millijoules per second
                if isinstance(milliwatts, (int, float)) and math.isfinite(milliwatts) and milliwatts >= 0:
                    watts[component + "_watts"] = milliwatts / 1000
            if watts:
                gpu = record.get('gpu', {})
                # On these Macs powermetrics emits GPU frequencies in MHz, even
                # though its GPU key and the Hz-valued CPU cluster key share a name.
                gpu_freq = gpu.get('freq_hz')
                if isinstance(gpu_freq, (int, float)):
                    watts['gpu_freq_mhz'] = gpu_freq/1e6 if gpu_freq >= 1e6 else gpu_freq
                if isinstance(gpu.get('idle_ratio'), (int, float)):
                    watts['gpu_idle_ratio'] = gpu['idle_ratio']
                if isinstance(processor.get('combined_power'), (int, float)):
                    watts['combined_watts'] = processor['combined_power'] / 1000
                watts['cpu_clusters'] = {c['name']: {k: c[k] for k in ('freq_hz','idle_ratio','online_ratio')
                                         if isinstance(c.get(k), (int,float))}
                                         for c in processor.get('clusters', []) if c.get('name')}
                watts['power_sample_at'] = now - age
                watts['power_source'] = 'powermetrics / asitop'
                watts['power_window_s'] = elapsed / 1e9 if elapsed and elapsed > 0 else None
                return watts
    return {}


def symbols(framework, definitions):
    lib = ctypes.CDLL("/System/Library/Frameworks/{0}.framework/{0}".format(framework))
    functions = {}
    for name, result, args in definitions:
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = result
        functions[name] = fn
    return functions


def thermal_pressure():
    # NSProcessInfoThermalState is available even when die temperature is hidden.
    ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    ptr = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.objc_getClass.restype = ptr
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ptr
    send = ctypes.CFUNCTYPE(ptr, ptr, ptr)(("objc_msgSend", objc))
    send_int = ctypes.CFUNCTYPE(ctypes.c_long, ptr, ptr)(("objc_msgSend", objc))
    info = send(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
    value = send_int(info, objc.sel_registerName(b"thermalState"))
    return {0: "nominal", 1: "fair", 2: "serious", 3: "critical"}.get(value)


class SMCKeyInfo(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("datatype", ctypes.c_uint32),
                ("attributes", ctypes.c_uint8)]


class SMCRequest(ctypes.Structure):
    _fields_ = [("key", ctypes.c_uint32), ("version", ctypes.c_uint8 * 6),
                ("power_limits", ctypes.c_uint32 * 4), ("info", SMCKeyInfo),
                ("result", ctypes.c_uint8), ("status", ctypes.c_uint8),
                ("operation", ctypes.c_uint8), ("index", ctypes.c_uint32),
                ("data", ctypes.c_ubyte * 32)]


# Named M2 family temperature channels. Missing keys are normal across chip variants.
M2_TEMPERATURE_KEYS = {
    "cpu": ("Tp01", "Tp05", "Tp09", "Tp0D", "Tp0X", "Tp0b", "Tp0f", "Tp0j",
            "Tp1h", "Tp1t", "Tp1p", "Tp1l"),
    "gpu": ("Tg0f", "Tg0j"),
}


def qualify_temperatures(result, chip, cpu_samples):
    # This exact repeated pattern was observed on the local M2 Max. We have
    # no independent confirmation that its sleeping CPU sensors track die heat.
    if chip == "Apple M2 Max" and len(cpu_samples) >= 4 and set(cpu_samples) == {4.63, 6.7}:
        result["cpu_temp_low_raw_c"] = result.pop("cpu_temp_c")
    return result


def die_temperatures(chip):
    if not chip.startswith("Apple M2"):
        return {}
    ptr, uint, size = ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t
    io = symbols("IOKit", [
        ("IOServiceNameMatching", ptr, [ctypes.c_char_p]),
        ("IOServiceGetMatchingService", uint, [uint, ptr]),
        ("IOServiceOpen", ctypes.c_int, [uint, uint, uint, ctypes.POINTER(uint)]),
        ("IOServiceClose", ctypes.c_int, [uint]), ("IOObjectRelease", ctypes.c_int, [uint]),
        ("IOConnectCallStructMethod", ctypes.c_int, [uint, uint, ptr, size, ptr, ctypes.POINTER(size)]),
    ])
    query = io["IOServiceNameMatching"](b"AppleSMCKeysEndpoint")
    device = io["IOServiceGetMatchingService"](0, query) if query else 0
    if not device:
        return {}
    connection = uint()
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        task = uint.in_dll(lib, "mach_task_self_").value
        if io["IOServiceOpen"](device, task, 0, ctypes.byref(connection)):
            return {}
    finally:
        io["IOObjectRelease"](device)

    def read(request):
        reply = SMCRequest()
        result_size = size(ctypes.sizeof(reply))
        status = io["IOConnectCallStructMethod"](connection, 2, ctypes.byref(request),
            ctypes.sizeof(request), ctypes.byref(reply), ctypes.byref(result_size))
        if status == 0 and result_size.value == ctypes.sizeof(reply) and reply.result == 0:
            return reply

    result = {}
    cpu_samples = []
    try:
        for component, keys in M2_TEMPERATURE_KEYS.items():
            for name in keys:
                key = int.from_bytes(name.encode("ascii"), "big")
                info = read(SMCRequest(key=key, operation=9))
                if not info or info.info.size != 4 or info.info.datatype != int.from_bytes(b"flt ", "big"):
                    continue
                value = read(SMCRequest(key=key, operation=5, info=info.info))
                if value is None:
                    continue
                temp = ctypes.c_float.from_buffer_copy(value.data).value
                if not math.isfinite(temp) or not 0 < temp <= 150:
                    continue
                if component == "cpu":
                    cpu_samples.append(round(temp, 2))
                if temp > result.get(component + "_temp_c", 0):
                    result[component + "_temp_c"] = round(temp, 2)
                    result[component + "_temp_sensor"] = "AppleSMC " + name
        return qualify_temperatures(result, chip, cpu_samples)
    finally:
        io["IOServiceClose"](connection)


def optional(fn):
    try:
        return fn()
    except (OSError, ValueError, IndexError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):
        return None


def device_id():
    identity = registry("IOPlatformExpertDevice")["IOPlatformUUID"]
    return hashlib.sha256(identity.encode()).hexdigest()[:24]


def probe_fingerprint(torch_version, framework_version):
    """Identify a physical device and its execution environment without exposing its UUID."""
    state = [device_id(), sysctl("kern.osversion"), sysctl("machdep.cpu.brand_string"),
             sysctl("hw.memsize"), platform.python_version(), torch_version, framework_version]
    return hashlib.sha256(json.dumps(state).encode()).hexdigest()


@lru_cache(maxsize=1)
def machine_info():
    return dict(id=device_id(), name=socket.gethostname().removesuffix(".local"),
                chip=sysctl("machdep.cpu.brand_string"), cpu_cores=int(sysctl("hw.physicalcpu")),
                logical_cores=int(sysctl("hw.logicalcpu")), memory_total=int(sysctl("hw.memsize")),
                os_version=platform.mac_ver()[0])


def collect(peer, capability=False):
    gpu = optional(lambda: registry("AGXAccelerator")) or {}
    stats = gpu.get("PerformanceStatistics", {})
    data = {**machine_info(), **(optional(memory_readings) or {}),
            "gpu_cores": gpu.get("gpu-core-count"), "ticks": optional(cpu_ticks),
            "pressure_level": optional(lambda: int(sysctl("kern.memorystatus_vm_pressure_level"))),
            "gpu_pct": stats.get("Device Utilization %"), "gpu_memory": stats.get("In use system memory"),
            "mono": time.monotonic(), "sample_at": time.time()}
    data.update(optional(lambda: traffic(peer or os.getenv("SSH_CONNECTION", " ").split(" ")[0])) or {})
    data.update(optional(asitop_power) or {})
    data["thermal_pressure"] = optional(thermal_pressure)
    data.update(optional(lambda: die_temperatures(data["chip"])) or {})
    if capability:
        data["caps_checked"] = True
        data.update(training_env_ready=False, mps_checked=False)
        ane = optional(lambda: plistlib.loads(run("/usr/sbin/ioreg", "-a", "-r", "-n", "ane0", "-d", "1")))
        data["ane_present"] = True if ane else None
        try:
            import torch
            data.update(torch_version=str(torch.__version__), training_env_ready=True,
                        mps_checked=True, mps_ready=False)
            if torch.backends.mps.is_available():
                torch.ones(1, device="mps").item()
                data["mps_ready"] = True
                recommended = getattr(getattr(torch, "mps", None), "recommended_max_memory", None)
                if recommended:
                    data["working_set"] = recommended()
        except Exception as error:
            field = "mps_error" if data["training_env_ready"] else "training_env_error"
            data[field] = str(error)[:250]
    return data


if __name__ == "__main__":
    if sys.argv[2] == "stream":
        interval = float(sys.argv[3])
        parent = os.getppid()
        first = True
        try:
            while os.getppid() == parent and parent != 1:
                started = time.monotonic()
                row = collect(sys.argv[1], capability=first)
                first = False
                if len(sys.argv) > 4:
                    row["observed_app"] = sys.argv[4]
                    row["app_processes"] = optional(lambda: app_processes(sys.argv[4]))
                print(json.dumps(row, allow_nan=False), flush=True)
                time.sleep(max(.1, interval - (time.monotonic() - started)))
        except BrokenPipeError:
            os._exit(0)
    else:
        print(json.dumps(collect(sys.argv[1], sys.argv[2] == "caps"), allow_nan=False))
