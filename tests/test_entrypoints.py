import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lulouchi.__main__ import main
from lulouchi.pool_config import read_config, read_document


class EntryPointTest(unittest.TestCase):
    def test_init_creates_editable_project_and_preserves_existing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "example"
            with patch("builtins.print"):
                main(["train", "init", str(project), "--lightning"])
            self.assertEqual({p.name for p in project.iterdir()},
                             {"pool.toml", "model.py", "train.py", "lit_train.py"})
            config = read_document(project / "pool.toml")
            self.assertEqual(config["cluster"]["workers"], [])
            model = project / config["model"]["file"]
            model.write_text("# user model")
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                main(["train", "init", str(project)])
            self.assertEqual(model.read_text(), "# user model")

    def test_external_inventory_and_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nodes.toml").write_text('[cluster]\nworkers=[{host="worker",python="/bin/python3"}]')
            path = root / "job.toml"
            path.write_text('[model]\nfile="model.py"\n[cluster]\ninventory="nodes.toml"\ntimeout_seconds=47')
            options = read_config(path)
            self.assertEqual(options["cluster"]["workers"][0]["host"], "worker")
            self.assertEqual(options["cluster"]["timeout_seconds"], 47)
            self.assertEqual(options["model"]["file"], "model.py")
            path.write_text('[cluster]\ninventory="nodes.toml"\nworkers=[]')
            with self.assertRaises(ValueError):
                read_config(path)

    def test_training_launcher_passes_config_and_user_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "job.toml"
            path.touch()
            with patch("os.execve") as execute:
                main(["train", "run", str(path), "-m", "examples.train", "--experiment", "two macs"])
            binary, argv, env = execute.call_args.args
            self.assertEqual(argv, [binary, "-m", "examples.train", "--experiment", "two macs"])
            self.assertEqual(env["LULOUCHI_TRAIN_CONFIG"], str(path.resolve()))

    def test_training_cli_imports_without_torch(self):
        check = "import sys; from lulouchi.__main__ import main; assert 'torch' not in sys.modules"
        subprocess.run([sys.executable, "-c", check], check=True)

    def test_doctor_and_training_fail_cleanly_without_torch(self):
        missing = ModuleNotFoundError("No module named torch", name="torch")
        for argv in (["train", "doctor"], ["train", "status", "pool.toml"],
                     ["train", "adaptive", "job.json", "--run-dir", "run"]):
            with self.subTest(argv=argv), patch("lulouchi.training_environment.import_module", side_effect=missing):
                with patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(SystemExit) as result:
                    main(argv)
                self.assertEqual(result.exception.code, 1)
                self.assertIn("pip install '.[training]'", err.getvalue())
                self.assertNotIn("Traceback", err.getvalue())

    def test_status_alias_uses_training_health_check(self):
        for prefix in (["status"], ["train", "status"]):
            with self.subTest(prefix=prefix), patch("lulouchi.cli_train.status") as check:
                main([*prefix, "pool.toml"])
                check.assert_called_once()
                self.assertEqual(check.call_args.args[0].config, "pool.toml")
