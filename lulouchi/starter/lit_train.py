import torch
from lightning.pytorch import Trainer
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from lulouchi.core.lightning import PooledLightningModule, PoolMetrics
from model import build_model


class LitModel(PooledLightningModule):
    def __init__(self):
        super().__init__(build_model())

    def training_step(self, batch, batch_idx):
        x, target = batch
        return F.mse_loss(self(x), target)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.05, momentum=0.9)


def main():
    torch.manual_seed(197)
    model = LitModel()
    data = TensorDataset(torch.randn(34, 8), torch.randn(34, 3))
    trainer = Trainer(accelerator="mps", devices=1, precision="32-true",
                      max_epochs=1, callbacks=[PoolMetrics()], logger=False, enable_progress_bar=False)
    with model.mps_pool() as pool:
        print("MPS nodes:", [node["host"] for node in pool.nodes])
        trainer.fit(model, train_dataloaders=DataLoader(data, batch_size=17))


if __name__ == "__main__":
    main()
