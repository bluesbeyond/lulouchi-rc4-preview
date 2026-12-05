"""Discover Thunderbolt bridge neighbors and inspect Macs using existing SSH trust."""
import ipaddress
import json
import re
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .ssh import ssh_args


def read(argv):
    return subprocess.check_output(argv, text=True, timeout=10)


def bridge_neighbors(interface, hosts_file=Path("/etc/hosts")):
    if not re.fullmatch(r"bridge[0-9]+", interface):
        raise ValueError("Choose a Thunderbolt bridge interface such as bridge0")
    info = read(["/sbin/ifconfig", interface])
    local_mac = re.search(r"^\s*ether (\S+)", info, re.M)
    if not local_mac:
        raise ValueError(f"Missing link address on {interface}")
    local_v4 = re.search(r"^\s*inet ([\d.]+) ", info, re.M)
    local_v6 = re.search(r"^\s*inet6 (fe80::\S+)", info, re.M)
    local_addresses = {entry[1] for entry in (local_v4, local_v6) if entry}
    table = {}

    def add(mac, addr):
        if not re.fullmatch(r"(?:[a-fA-F0-9]{1,2}:){5}[a-fA-F0-9]{1,2}", mac):
            return
        mac = ":".join(f"{int(octet,16):02x}" for octet in mac.split(":"))
        if addr in local_addresses or mac == local_mac[1].lower() or int(mac[:2], 16) & 1:
            return
        ip = ipaddress.ip_address(addr.split("%")[0])
        if ip.is_multicast or ip.is_unspecified or ip.is_loopback:
            return
        source = local_v4 if ip.version == 4 else local_v6
        if not source:
            return
        pair = (addr, source[1])
        if pair not in table.setdefault(mac, []):
            table[mac].append(pair)

    arp = read(["/usr/sbin/arp", "-an", "-i", interface])
    for addr, mac in re.findall(r"\(([\d.]+)\) at (\S+)", arp):
        add(mac, addr)
    for line in read(["/usr/sbin/ndp", "-an"]).splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[2] == interface and fields[0].endswith("%" + interface):
            add(fields[1], fields[0])
    neighbors = list(table.values())
    # Some macOS Python installations see a redacted ARP table. Include named
    # hosts on the directly attached IPv4 subnet, checking the actual route.
    mask = re.search(r"\binet [\d.]+ netmask (0x[0-9a-fA-F]+)", info)
    if local_v4 and mask:
        netmask = str(ipaddress.IPv4Address(int(mask[1], 16)))
        network = ipaddress.IPv4Network((local_v4[1], netmask), strict=False)
        known = {addr for group in neighbors for addr, _ in group} | local_addresses
        for line in hosts_file.read_text().splitlines():
            fields = line.partition("#")[0].split()
            if len(fields) < 2 or fields[0] in known:
                continue
            try:
                address = ipaddress.IPv4Address(fields[0])
            except ipaddress.AddressValueError:
                continue
            if address not in network or address in (network.network_address, network.broadcast_address):
                continue
            route = subprocess.run(["/sbin/route", "-n", "get", fields[0]], text=True, capture_output=True, timeout=3)
            if route.returncode == 0 and re.search(r"^\s*interface:\s*" + interface + r"\s*$", route.stdout, re.M):
                neighbors.append([(fields[0], local_v4[1])])
                known.add(fields[0])
    return neighbors


def inspect_peer(addresses):
    errors = []
    for address, source in addresses:
        node = {"host": address, "bind_address": source}
        probe = ["/usr/bin/python3", "-c",
                 "import json,platform,socket,subprocess; "
                 "print(json.dumps([socket.gethostname(),platform.system(),platform.machine(),"
                 "int(subprocess.check_output(['/usr/sbin/sysctl','-n','hw.memsize'])),"
                 "subprocess.check_output(['/usr/sbin/sysctl','-n','kern.bootsessionuuid']).decode().strip()]))"]
        try:
            out = subprocess.run([*ssh_args(node), shlex.join(probe)], capture_output=True, text=True, timeout=9)
            if out.returncode:
                errors.append(out.stderr.strip().splitlines()[-1] if out.stderr.strip() else "SSH unavailable")
                continue
            name, system, arch, memory, boot_id = json.loads(out.stdout)
            if system != "Darwin" or arch != "arm64" or int(memory) <= 0:
                raise ValueError("Requires an Apple Silicon Mac")
            return {**node, "name": name, "memory_bytes": memory, "ready": True, "_boot_id": boot_id}
        except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
            errors.append(str(exc))
    return {"host": addresses[0][0], "ready": False, "error": " / ".join(errors)}


def discover(interface):
    peers = bridge_neighbors(interface)
    with ThreadPoolExecutor(max_workers=8) as pool:
        candidates = sorted(pool.map(inspect_peer, peers), key=lambda node: node["host"])
    seen = set()
    nodes = []
    for node in candidates:
        boot_id = node.pop("_boot_id", None)
        if boot_id and boot_id in seen:
            continue
        seen.add(boot_id)
        nodes.append(node)
    print(json.dumps({"interface": interface, "neighbors": nodes}, ensure_ascii=False, indent=2))
