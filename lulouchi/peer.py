import io
import importlib.util
import queue
import shlex
import subprocess
import sys
import sysconfig
import threading
import types
import zipfile
from pathlib import Path

from .ssh import ssh_args, worker_deadline
from .wire import receive, send, write_frame


# Reserve stdout for frames before importing any user code or native libraries.
BOOT = """
import io, os, struct, sys, tempfile, zipfile
writer = os.fdopen(os.dup(1), 'wb')
os.dup2(2, 1)
reader = sys.stdin.buffer
size, = struct.unpack('!Q', reader.read(8))
with tempfile.TemporaryDirectory(prefix='lulouchi-') as directory:
    with zipfile.ZipFile(io.BytesIO(reader.read(size))) as bundle:
        bundle.extractall(directory)
    sys.path.insert(0, directory)
    sys.path.insert(1, os.path.join(directory, "model_src"))
    from worker import main
    main(reader, writer)
"""


def model_sources(module):
    # Include importable user classes and their package initializers. Third-party
    # dependencies and other project modules can be installed or staged beforehand.
    library_dirs = [Path(sysconfig.get_path(k)).resolve() for k in ("stdlib", "purelib", "platlib")]
    sources = {}
    for child in module.modules():
        for base in type(child).__mro__:
            name = base.__module__
            while name and name != "__main__":
                mod = sys.modules.get(name)
                file = getattr(mod, "__file__", None)
                if not file:
                    break
                path = Path(file).resolve()
                if path.suffix != ".py" or any(path.is_relative_to(d) for d in library_dirs):
                    break
                suffix = "/__init__.py" if hasattr(mod, "__path__") else ".py"
                sources[name.replace(".", "/") + suffix] = path
                name = name.rpartition(".")[0]
    return sources


def write_instance(archive, module):
    import cloudpickle
    import torch

    # Python bytecode is needed for local classes and closures. Models that pickle
    # entirely by import name can travel between Python minor versions as source.
    has_bytecode = False

    class ReplicaPickler(cloudpickle.Pickler):
        def reducer_override(self, obj):
            nonlocal has_bytecode
            if isinstance(obj, types.CodeType):
                has_bytecode = True
            return super().reducer_override(obj)

    serializer = types.SimpleNamespace(__name__="cloudpickle", Pickler=ReplicaPickler)
    with archive.open("replica.pt", "w", force_zip64=True) as replica:
        torch.save(module, replica, pickle_module=serializer)
    if has_bytecode:
        archive.writestr("bytecode.tag", importlib.util.MAGIC_NUMBER)
    for source in Path(cloudpickle.__file__).parent.glob("*.py"):
        archive.write(source, "cloudpickle/" + source.name)
    for name, path in model_sources(module).items():
        archive.write(path, "model_src/" + name)


def bundle(model_file=None, *, module=None):
    root = Path(__file__).parent
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for filename in ("wire.py", "worker.py", "batch_tree.py", "train_memory.py", "resource_probe.py", "awake.py"):
            archive.write(root / filename, filename)
        if module is None:
            archive.write(model_file, "_lulouchi_model.py")
        else:
            write_instance(archive, module)
    return stream.getvalue()


class Peer:
    def __init__(self, node, code, setup, timeout):
        if not node.get("python", "").startswith("/"):
            raise ValueError(f"{node['host']}: set worker.python to the absolute path of its PyTorch interpreter")
        self.host = node["host"]
        self.timeout = timeout
        command = shlex.join([node["python"], "-u", "-c", BOOT])
        if node.get("code_dir"):
            command = "cd " + shlex.quote(node["code_dir"]) + " && exec " + command
        self.process = subprocess.Popen([*ssh_args(node), command],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.lock = threading.Lock()
        self.garbage = queue.SimpleQueue()
        self.versions = None
        try:
            self.info = self.call(setup, code=code)
        except BaseException:
            self.close()
            raise

    def call(self, message, *, code=None):
        with self.lock:
            discard = []
            while not self.garbage.empty():
                discard.append(self.garbage.get())
            with worker_deadline(self.process, self.host, self.timeout):
                try:
                    if code is not None:
                        write_frame(self.process.stdin, code)
                    send(self.process.stdin, dict(message, discard=discard))
                    reply = receive(self.process.stdout)
                except (EOFError, OSError, ValueError) as error:
                    raise RuntimeError(f"{self.host}: worker connection failed") from error
            if "error" in reply:
                raise RuntimeError(f"{self.host}: {reply['error']}")
            return reply

    def close(self):
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()
