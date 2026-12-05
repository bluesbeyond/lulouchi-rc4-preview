"""Report optional training dependencies without importing them for other commands."""
from importlib import import_module
import json
import platform
import sys


class TrainingEnvironmentError(RuntimeError):
    pass


def require_torch():
    try:
        return import_module("torch")
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise TrainingEnvironmentError(
                f"PyTorch import is incomplete ({exc.name} is missing) in {sys.executable}. "
                "Run python -m pip check and reinstall the pinned training environment."
            ) from exc
        raise TrainingEnvironmentError(
            f"PyTorch is missing from {sys.executable}. "
            "From the Git checkout, run python -m pip install '.[training]' in this environment."
        ) from exc
    except (ImportError, OSError) as exc:
        raise TrainingEnvironmentError(
            f"PyTorch cannot load in {sys.executable}: {exc}. "
            "Check the Python architecture and installed PyTorch wheel."
        ) from exc


def doctor(_args):
    torch = require_torch()
    if not torch.backends.mps.is_available():
        raise TrainingEnvironmentError(
            f"PyTorch {torch.__version__} cannot use MPS in {sys.executable} "
            f"on {platform.system()} {platform.machine()}. "
            "Use a native arm64 interpreter on an Apple Silicon Mac with MPS support."
        )
    try:
        sample = torch.ones(4, device="mps").sum().item()
        torch.mps.synchronize()
    except (RuntimeError, OSError) as exc:
        raise TrainingEnvironmentError(f"MPS allocation failed in {sys.executable}: {exc}") from exc
    if sample != 4:
        raise TrainingEnvironmentError(f"MPS canary returned an unexpected result: {sample!r}")
    print(json.dumps(dict(python=sys.executable, python_version=platform.python_version(),
                          torch=str(torch.__version__), machine=platform.machine(),
                          mps_canary=sample), indent=2))
