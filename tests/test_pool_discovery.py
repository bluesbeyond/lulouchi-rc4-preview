from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lulouchi.pool_config import allocation, read_config, set_enabled, topology


class PoolDiscoveryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root / "pool.toml"
        self.file.write_text('[cluster]\nworkers=[]\n[cluster.discovery]\npython="~/train/bin/python"\n')
        self.group = []
        self.peers = {}
        self.patch("bridge_neighbors", side_effect=lambda _: self.group)
        self.patch("machine_id", return_value="local-uuid")
        self.patch("inspect_group", side_effect=self.inspect)
        self.patch("subprocess.run")

    def patch(self, name, **kwargs):
        patcher = patch("lulouchi.monitoring.discovery." + name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def inspect(self, nodes, cache):
        for node in nodes:
            if node["host"] in self.peers:
                ident, name, ready = self.peers[node["host"]]
                return dict(id=ident, name=name, online=True, ready=ready,
                            worker=dict(node, python="/train/bin/python"), last_seen=100)

    def scan(self):
        return allocation(self.file, force=True)

    def names(self):
        return [w["name"] for w in read_config(self.file)["cluster"]["workers"]]

    def test_arrival_duplicate_address_disconnect_rejoin_and_remember_opt_out(self):
        self.assertEqual(self.scan()["workers"], [])
        self.group = [[("10.1.1.4", "10.1.1.2")], [("fe80::4%bridge0", "fe80::2%bridge0")]]
        self.peers = {g[0][0]: ("one", "MacBook", True) for g in self.group}
        row, = self.scan()["workers"]
        self.assertEqual((row["source"], row["selected"], self.names()), ("discovered", True, ["MacBook"]))
        set_enabled(self.file, "MacBook", False)
        self.group = []
        self.peers = {}
        row, = self.scan()["workers"]
        self.assertEqual((row["online"], row["enabled"], self.names()), (False, False, []))
        self.group = [[("10.1.1.8", "10.1.1.2")]]
        self.peers = {"10.1.1.8": ("one", "renamed-mac", True)}
        row, = self.scan()["workers"]
        self.assertEqual((row["name"], row["online"], row["enabled"]), ("MacBook", True, False))
        set_enabled(self.file, "MacBook", True)
        self.assertEqual(read_config(self.file)["cluster"]["workers"][0]["host"], "10.1.1.8")
        self.group = []
        self.assertFalse(self.scan()["workers"][0]["selected"])

    def test_missing_runtime_local_alias_and_new_ready_worker(self):
        self.group = [[(host, "me")] for host in ("a", "b", "self")]
        self.peers = {"a": ("one", "same", False), "b": ("two", "same", True),
                      "self": ("local-uuid", "coordinator", True)}
        rows = self.scan()["workers"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(self.names(), ["same-two"])
        observed = read_config(self.file, all_workers=True)["cluster"]["workers"]
        self.assertEqual(observed[0]["python"], "/usr/bin/python3")
        self.peers["a"] = ("one", "same", True)
        self.assertTrue(all(n["selected"] for n in self.scan()["workers"]))
        self.assertEqual(self.names(), ["same", "same-two"])

    def test_frozen_job_uses_its_original_members(self):
        from lulouchi.__main__ import main
        self.group = [[("10.1.1.4", "me")]]
        self.peers = {"10.1.1.4": ("one", "MacBook", True)}
        self.scan()
        with patch("os.execve") as run:
            main(["train", "run", str(self.file), "my_train.py"])
        frozen = Path(run.call_args.args[2]["LULOUCHI_TRAIN_CONFIG"])
        self.assertNotEqual(frozen, self.file)
        set_enabled(self.file, "MacBook", False)
        self.assertEqual(self.names(), [])
        self.assertEqual(read_config(frozen)["cluster"]["workers"][0]["name"], "MacBook")

    def test_shared_inventory_and_fixed_members(self):
        self.group = [[("b", "me")]]
        self.peers = {"a": ("one", "studio", True), "b": ("two", "MacBook", True)}
        self.file.write_text(self.file.read_text().replace("workers=[]", 'workers=[{name="Studio",host="a"}]'))
        project = self.root / "job.toml"
        project.write_text('[cluster]\ninventory="pool.toml"\nmembers=["Studio"]\nshard_weights=[3,2]\n')
        self.scan()
        self.assertEqual(allocation(project)["workers"][1]["selected"], False)
        config = read_config(project)["cluster"]
        self.assertEqual([w["name"] for w in config["workers"]], ["Studio"])
        self.assertEqual(config["shard_weights"], [3,2])
        self.assertEqual(topology(self.file)[2].path, topology(project)[2].path)
