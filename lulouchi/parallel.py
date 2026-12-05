"""Compatibility path for the native Torch frontend."""
from .core.torch import open_pool, parallelize, split_batch, training_config

__all__ = ["open_pool", "parallelize", "split_batch", "training_config"]
