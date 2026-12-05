"""Check an installed wheel using a generated training project and its selected pool."""
import argparse
import copy
import sys
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

from lulouchi.training import parallelize


def verify_native(config, build_model, expected_nodes):
    torch.manual_seed(197)
    original = build_model()
    reference = copy.deepcopy(original).to("mps")
    with parallelize(original, config) as pool:
        assert len(pool.nodes) == expected_nodes
        assert all(node["probe"] == 1 for node in pool.nodes)
        optimizers = [torch.optim.SGD(model.parameters(), lr=0.05) for model in (reference, pool)]
        error = 0.0
        for batch_size in (17, 1, 5):
            x = torch.randn(batch_size, 8, device="mps", requires_grad=True)
            y = x.detach().clone().requires_grad_()
            target = torch.randn(batch_size, 3, device="mps")
            expected, actual = reference(x), pool(y)
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            F.mse_loss(expected, target).backward()
            F.mse_loss(actual, target).backward()
            torch.testing.assert_close(y.grad, x.grad, rtol=2e-4, atol=2e-5)
            for optimizer in optimizers:
                optimizer.step()
            for a, b in zip(original.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-5)
                error = max(error, (a - b).abs().max().item())
        print("Native PyTorch", [node["host"] for node in pool.nodes], "max weight error", error)


def verify_lightning(config, checkpoint_dir, expected_nodes):
    from lightning.pytorch import Trainer
    from torch.utils.data import DataLoader, TensorDataset
    from lit_train import LitModel

    class WithValidation(LitModel):
        def validation_step(self, batch, batch_idx):
            x, target = batch
            self.log("val_loss", F.mse_loss(self(x), target))

    def trainer(epochs):
        return Trainer(accelerator="mps", devices=1, precision="32-true", logger=False,
                       enable_progress_bar=False, enable_model_summary=False, enable_checkpointing=False,
                       max_epochs=epochs, default_root_dir=checkpoint_dir)

    torch.manual_seed(197)
    loader = DataLoader(TensorDataset(torch.randn(34, 8), torch.randn(34, 3)), batch_size=17)
    reference = WithValidation()
    model = copy.deepcopy(reference)
    trainer(2).fit(reference, train_dataloaders=loader)
    first = trainer(1)
    checkpoint = checkpoint_dir / "epoch1.ckpt"
    with model.mps_pool(config) as pool:
        assert len(pool.nodes) == expected_nodes
        first.fit(model, train_dataloaders=loader)
        first.save_checkpoint(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["global_step"] == 2 and state["optimizer_states"][0]["state"]
    assert set(state["state_dict"]) == set(reference.state_dict())
    assert all(key.startswith("network.") for key in state["state_dict"])
    resumed = WithValidation.load_from_checkpoint(checkpoint, map_location="cpu")
    second = trainer(2)
    with resumed.mps_pool(config):
        second.fit(resumed, train_dataloaders=loader, ckpt_path=checkpoint)
        assert second.global_step == 4
        metrics = second.validate(resumed, dataloaders=loader, verbose=False)
    assert torch.isfinite(torch.tensor(metrics[0]["val_loss"]))
    for a, b in zip(resumed.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-5)
    print("Lightning checkpoint, optimizer resume, validation", second.global_step, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="pool.toml in a lulouchi train init --lightning project")
    parser.add_argument("--nodes", required=True, type=int)
    parser.add_argument("--lightning", action="store_true")
    args = parser.parse_args()
    config = args.config.resolve()
    sys.path.insert(0, str(config.parent))
    from model import build_model

    verify_native(config, build_model, args.nodes)
    if args.lightning:
        with tempfile.TemporaryDirectory() as directory:
            verify_lightning(config, Path(directory), args.nodes)
