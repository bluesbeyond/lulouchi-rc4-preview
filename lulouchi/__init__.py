"""Public PyTorch training APIs, loaded on demand."""
__version__ = "0.7.0rc4"

__all__ = ["open_pool", "parallelize", "parallelize_layers"]


def __getattr__(name):
    if name in __all__:
        from . import training
        return getattr(training, name)
    raise AttributeError(name)
