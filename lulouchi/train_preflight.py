"""Cross-node memory preflight before starting a Lulouchi training session."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
from pathlib import Path
import shlex
import subprocess
import sys
import time

from .pool_config import read_config
from .ssh import ssh_args


def check(config, required_gib=None, output=None, samples=3, interval=4, observer_commands=None,
          *, verify_idle=False, observe_app=None, require_quiet=True):
    nodes=[None,*read_config(config)['cluster']['workers']]
    required_gib=[0.]*len(nodes) if required_gib is None else required_gib
    if len(required_gib)!=len(nodes) or any(not math.isfinite(n) or n<0 for n in required_gib):
        raise ValueError("Provide one finite, nonnegative headroom in GiB per node")
    if samples<2 or not math.isfinite(interval) or interval<=0:
        raise ValueError("Take at least two samples separated by a positive interval")
    if observe_app is not None and (not verify_idle or not observe_app.strip() or "/" in observe_app):
        raise ValueError("Use --verify-idle and a macOS application name with --observe-app")
    if type(require_quiet) is not bool:
        raise ValueError("require_quiet must be a boolean")
    probe=Path(__file__).with_name('train_clean_node.py')
    source = probe.read_bytes()
    if verify_idle:
        # Use the same readers even when a worker still has the previous release installed.
        helpers = probe.with_name("resource_probe.py").read_bytes()
        source = (b"import sys, types\n"
                  b"reader = types.ModuleType('lulouchi.resource_probe')\n"
                  b"sys.modules[reader.__name__] = reader\n"
                  + b"exec(" + repr(helpers).encode() + b", reader.__dict__)\n" + source)
    observers = observer_commands if observer_commands is not None else {}
    def valid_observer(entry):
        return (isinstance(entry, dict) and all(isinstance(entry.get(k), str) for k in ("command", "script", "sha256"))
                and bool(entry["command"].strip()) and re.fullmatch("[a-f0-9]{64}", entry["sha256"]))
    if not isinstance(observers, dict) or not all(
        isinstance(items, list) and all(valid_observer(v) for v in items)
        for items in observers.values()
    ):
        raise ValueError("observer_commands must map node names to command, script and SHA-256 records")
    def one(item):
        node,need=item
        name = node.get("name", node["host"]) if node else "local"
        parts=[str(need),str(0 if node else os.getpid()),str(samples),str(interval),
               json.dumps(observers.get(name, []))]
        if verify_idle:
            parts.append("idle")
            if observe_app:
                parts.append(observe_app)
        if not require_quiet:
            parts.append("--record-processes")
        cmd=([*ssh_args(node),shlex.join([node['python'],'-',*parts])] if node else
             [sys.executable,str(probe),*parts])
        try:
            output=subprocess.check_output(cmd,input=source if node else None,
                                           timeout=65+samples*interval)
            return json.loads(output)
        except (subprocess.SubprocessError,OSError,ValueError) as exc:
            return dict(host=node['host'] if node else 'localhost',ready=False,reasons=[type(exc).__name__])
    with ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        results=list(pool.map(one,zip(nodes,required_gib)))
    report=dict(at=time.time(),ready=all(r['ready'] for r in results),nodes=results)
    if output:
        path=Path(output)
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(report,indent=2)+'\n')
        tmp.replace(path)
    if not report['ready']:
        raise RuntimeError('Preflight blocked: '+' | '.join(r['host']+' '+', '.join(r['reasons']) for r in results if r['reasons']))
    return report
