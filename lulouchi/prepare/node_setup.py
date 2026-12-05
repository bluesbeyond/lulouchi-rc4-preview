"""Stdlib-only actions executed with the selected base Python on each Mac."""

import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import venv


def fingerprint(directory, excluded=()):
    digest = hashlib.sha256()
    files = size = 0
    for base, dirs, names in os.walk(directory, onerror=raise_error):
        dirs[:] = sorted(name for name in dirs if name not in excluded)
        names = [name for name in names if name not in excluded]
        for name in sorted(dirs + names):
            path = Path(base, name)
            relative = path.relative_to(directory).as_posix()
            if path.is_symlink():
                link = os.readlink(path)
                if os.path.isabs(link) or not path.resolve(strict=True).is_relative_to(
                    Path(directory).resolve()
                ):
                    raise ValueError(f"Prepared symlink must point inside its input tree: {path}")
                digest.update(json.dumps([relative, "link", link], ensure_ascii=True).encode() + b"\n")
                continue
            kind = "d" if path.is_dir() else "x" if path.stat().st_mode & 0o111 else "f"
            digest.update(json.dumps([relative, kind], ensure_ascii=True).encode() + b"\n")
            if kind != "d":
                if not path.is_file():
                    raise ValueError(f"Unsupported dataset entry: {path}")
                with path.open("rb") as source:
                    content = hashlib.sha256()
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        content.update(block)
                    digest.update(content.digest())
                files += 1
                size += path.stat().st_size
    return dict(sha256=digest.hexdigest(), files=files, bytes=size)


def raise_error(exc):
    raise exc


def assets(action, args):
    parent = Path(args["workspace"]) / args["kind"]
    target = parent / args["sha256"]
    parent.mkdir(parents=True, exist_ok=True)
    if action == "stage":
        if target.exists():
            if fingerprint(target)["sha256"] != target.name:
                raise ValueError(f"Prepared files have changed: {target}")
            return dict(path=str(target), ready=True)
        return dict(path=tempfile.mkdtemp(prefix=".stage-", dir=parent), ready=False)
    temp = Path(args["stage"])
    if temp.parent != parent or not temp.name.startswith(".stage-"):
        raise ValueError("Invalid staging directory")
    if action == "discard":
        shutil.rmtree(temp, ignore_errors=True)
        return {}
    actual = fingerprint(temp)
    if actual["sha256"] != target.name:
        raise ValueError("Transferred tree differs from the source; publication cancelled")
    with (parent / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            if fingerprint(target) != actual:
                raise ValueError("Conflicting prepared dataset")
            shutil.rmtree(temp)
        else:
            temp.rename(target)
    return dict(path=str(target), **actual)


def environment(args):
    root = Path(args["workspace"]) / "envs" / args["key"]
    if platform.python_version() != args["version"]:
        raise ValueError(
            f"Need Python {args['version']}, found {platform.python_version()} at {sys.executable}"
        )
    root.mkdir(parents=True, exist_ok=True)
    python = root / "bin/python"
    with (root / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready = root / ".ready"
        runtime_check = [str(python), "-I", "-c", "import lulouchi"]
        if not ready.exists() or not python.is_file() or subprocess.run(
            runtime_check, stderr=subprocess.DEVNULL
        ).returncode:
            # Relocatable macOS distributions load libpython relative to the base executable.
            venv.EnvBuilder(with_pip=True, symlinks=True).create(root)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                req = Path(tmp) / "requirements.txt"
                req.write_text(args["requirements"])
                wheel = Path(tmp) / Path(args["wheel_name"]).name
                wheel.write_bytes(base64.b64decode(args["wheel"]))
                command = [str(python), "-I", "-m", "pip", "install", "--disable-pip-version-check"]
                if args.get("wheelhouse"):
                    command.extend(["--no-index", "--find-links", args["wheelhouse"]])
                subprocess.run([*command, "-r", str(req), str(wheel)], stdout=sys.stderr, check=True)
                subprocess.run([str(python), "-I", "-m", "pip", "check"], stdout=sys.stderr, check=True)
                subprocess.run(runtime_check, check=True)
            ready.touch()
        else:
            verify = (
                "import importlib.metadata as m,json,sys; "
                "locked=json.load(sys.stdin); "
                "sys.exit(any(m.version(k)!=v for k,v in locked.items()))"
            )
            pins = dict(
                line.strip().split("==", 1)
                for line in args["requirements"].splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            )
            # Extras select dependencies; package metadata is addressed by distribution name.
            pins = {name.split("[")[0]: v for name, v in pins.items()}
            check = subprocess.run([str(python), "-I", "-c", verify], input=json.dumps(pins), text=True)
            if check.returncode:
                raise ValueError(f"Installed dependency versions have changed in {root}")
    result = dict(python=str(python), version=platform.python_version(), key=args["key"])
    modules = {"mps_mask_count":"mask_count", "mps_linear_rows":"mps_linear_rows"}
    for name in args.get("misc_checks", ()):
        output = subprocess.check_output([str(python), "-I", "-m", "lulouchi.misc." + modules[name],
                                          str(root / ".misc")], text=True)
        result.setdefault("misc", {})[name] = json.loads(output)
    return result


if __name__ == "__main__":
    request = json.load(sys.stdin)
    action = request.pop("action")
    answer = environment(request) if action == "env" else assets(action, request)
    print(json.dumps(answer))
