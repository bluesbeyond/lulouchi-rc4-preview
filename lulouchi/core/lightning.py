"""Optional integration for a LightningModule with one batch-first PyTorch network."""

from contextlib import contextmanager

from lightning.pytorch import Callback, LightningModule
from lightning.pytorch.utilities.data import extract_batch_size

from .torch import parallelize


class PooledLightningModule(LightningModule):
    """Keep network.* checkpoint keys and the Trainer's optimizer lifecycle."""

    def __init__(self, network):
        super().__init__()
        self.network = network
        self._mps_pool = None

    @contextmanager
    def mps_pool(self, config=None):
        """Route self(x) through the selected Macs for the enclosed Trainer calls."""
        if self._mps_pool is not None:
            raise RuntimeError("This LightningModule already has an active MPS pool")
        with parallelize(self.network, config) as pool:
            # The registered network owns all parameters. Registering the session as
            # a second child would duplicate its weights in Lightning checkpoints.
            object.__setattr__(self, "_mps_pool", pool)
            try:
                yield pool
            finally:
                object.__setattr__(self, "_mps_pool", None)

    def forward(self, *args, **kwargs):
        if self._mps_pool is None:
            return self.network(*args, **kwargs)
        return self._mps_pool(*args, **kwargs)


class PoolMetrics(Callback):
    """Persist step loss for standard batch-first Lightning batches during train run."""

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        import time

        self.started = time.monotonic()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        import time
        from ..monitoring.training import record_step

        import os

        if not os.environ.get("LULOUCHI_RUN_DIR"):
            return
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        if loss is not None:
            record_step(
                images=extract_batch_size(batch),
                loss=loss.detach().item(),
                step=trainer.global_step,
                seconds=time.monotonic() - self.started,
            )
