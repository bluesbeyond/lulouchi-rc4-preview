"""Wrap native PyTorch modules for training on the selected Macs."""
try:
    from .core.layers import parallelize_layers
    from .core.torch import open_pool, parallelize
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise ModuleNotFoundError("Install the training extra with python -m pip install 'lulouchi[training]'") from exc

__all__ = ["open_pool", "parallelize", "parallelize_layers"]
