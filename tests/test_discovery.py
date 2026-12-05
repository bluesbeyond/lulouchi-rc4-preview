import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from lulouchi.discovery import bridge_neighbors, discover


class DiscoveryTest(unittest.TestCase):
    def test_registered_hosts_with_redacted_arp(self):
        info = "bridge0:\n ether 02:00:00:00:00:00\n inet 10.1.1.2 netmask 0xffffff00\n inet6 fe80::2%bridge0 prefixlen 64"
        with tempfile.TemporaryDirectory() as d:
            hosts = Path(d) / "hosts"
            hosts.write_text("10.1.1.2 local\n10.1.1.3 studio\n10.1.1.4 vpn\n192.168.1.4 other\n")
            routes = [CompletedProcess([], 0, "  interface: bridge0\n"), CompletedProcess([], 0, "  interface: utun0\n")]
            with patch("lulouchi.discovery.read", side_effect=[info, "", "fe80::2%bridge0 00:11:22:33:44:55 bridge0"]), \
                    patch("lulouchi.discovery.subprocess.run", side_effect=routes):
                self.assertEqual(bridge_neighbors("bridge0", hosts), [[("10.1.1.3", "10.1.1.2")]])

    def test_bridge_neighbors_group_dual_stack_and_skip_local_and_multicast(self):
        interface = "bridge0: flags=0\n  ether 02:01:00:00:00:01\n  inet 10.1.1.2 netmask 0xffff0000\n  inet6 fe80::2%bridge0 prefixlen 64\n"
        arp = """? (10.1.1.2) at 2:1:0:0:0:1 on bridge0
? (224.0.0.251) at 1:0:5e:0:0:fb on bridge0
? (10.1.1.3) at 2:1:0:0:0:3 on bridge0"""
        ndp = """fe80::3%bridge0 02:01:00:00:00:03 bridge0
fe80::4%en0 02:01:00:00:00:04 en0"""
        with patch("lulouchi.discovery.read", side_effect=[interface, arp, ndp]):
            self.assertEqual(bridge_neighbors("bridge0", Path("/dev/null")), [[("10.1.1.3", "10.1.1.2"),
                                                             ("fe80::3%bridge0", "fe80::2%bridge0")]])

    def test_discover_reports_a_dual_stack_mac_once(self):
        rows = [dict(ready=True, host=host, _boot_id="one") for host in ("one-v4", "one-v6")]
        with patch("lulouchi.discovery.bridge_neighbors", return_value=[0, 1]), \
                patch("lulouchi.discovery.inspect_peer", side_effect=lambda i: rows[i]), \
                redirect_stdout(StringIO()) as output:
            discover("bridge0")
        self.assertEqual(json.loads(output.getvalue())["neighbors"], [dict(ready=True, host="one-v4")])
