"""Gate a fixed training job on the idle memory and process state of its actual nodes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

from .ssh import ssh_args


def install_worker_probe(node):
    source = Path(__file__).with_name("train_clean_node.py").read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    directory = ".cache/lulouchi/training-preflight/" + digest
    cmd = (f"umask 077 && mkdir -p {directory} && cat > {directory}/probe.tmp.$$ "
           f"&& mv {directory}/probe.tmp.$$ {directory}/probe.py")
    subprocess.run([*ssh_args(node), cmd], input=source, timeout=20, check=True)
    return digest


def wait_for_clean_nodes(cfg, case, folder):
    from .job_files import save
    source = Path(__file__).with_name("train_clean_node.py")
    content = source.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    def inspect(key):
        try:
            if key == case[0]:
                cmd, data = [sys.executable, str(source), "--fixed-parent"], None
            else:
                node = cfg["nodes"][key]
                if case[0] == "B" and key == "M":
                    cmd, data = [*ssh_args(node), "lulouchi-memory-preflight " + digest], None
                else:
                    cmd, data = [*ssh_args(node), shlex.join([node["python"], "-", "--fixed"])], content
            out = subprocess.run(cmd, input=data, capture_output=True, check=True, timeout=85)
            return json.loads(out.stdout)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return dict(ready=False, reasons=[str(exc)])

    start = time.time()
    with ThreadPoolExecutor(max_workers=len(case)) as pool:
        while True:
            nodes = dict(zip(case, pool.map(inspect, case)))
            now = time.time()
            ready = all(n["ready"] for n in nodes.values())
            report = dict(at=now, started_at=start, seconds=now-start, ready=ready, nodes=nodes)
            save(folder / "preflight.json", report)
            with (folder / "preflight-history.jsonl").open("a") as f:
                f.write(json.dumps(report) + "\n")
            if ready:
                return report
            time.sleep(20)
