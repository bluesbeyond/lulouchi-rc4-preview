"""Adapter for user-defined Torch models and ordinary map-style datasets."""

import importlib
from numbers import Integral
import random
import time

import torch
from torch.utils.data import Dataset
from torch.utils._pytree import tree_map_only


def require_independent_forward(module):
    """Reject known batch/RNG-dependent modules before a shard is evaluated."""
    for name, layer in module.named_modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            if layer.training or layer.running_mean is None or layer.running_var is None:
                raise ValueError(f"Splitting {name or '<root>'} changes batch statistics; use parallelize_layers")
        if isinstance(layer, torch.nn.modules.dropout._DropoutNd) and layer.training and 0 < layer.p < 1:
            raise ValueError(f"Splitting {name or '<root>'} changes dropout RNG; use parallelize_layers")


class LossDenominatorError(ValueError):
    """A checked update cannot be committed."""


def checked_integer(value):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
        raise LossDenominatorError(f"Expected an exact nonnegative integer loss denominator, got {value!r}")
    return int(value)


def verify_units(expected, actual):
    if checked_integer(expected) != checked_integer(actual):
        raise LossDenominatorError(f"Loss denominator mismatch: expected {expected}, received {actual}")


class Samples(Dataset):
    def __init__(self, dataset, seed, *, order="shuffled", deterministic_items=False, units=None):
        self.dataset = dataset
        self.seed = seed
        self.units = units
        if order not in ("shuffled", "sequential"):
            raise ValueError("sample_order must be shuffled or sequential")
        if type(deterministic_items) is not bool:
            raise ValueError("deterministic_items must be a boolean")
        self.deterministic_items = deterministic_items
        self.order = (range(len(dataset)) if order == "sequential" else
                      torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed)))

    def __len__(self):
        return len(self.order)

    def __getitem__(self, position):
        tick = time.perf_counter()
        cpu = time.thread_time()
        index = int(self.order[position])
        seed = self.seed + index
        if self.deterministic_items:
            item = self.dataset[index]
        elif torch.utils.data.get_worker_info() is None:
            # Preserve the model RNG when loading data inside the training process.
            state = random.getstate()
            try:
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(seed)
                    random.seed(seed)
                    item = self.dataset[index]
            finally:
                random.setstate(state)
        else:
            torch.default_generator.manual_seed(seed)
            random.seed(seed)
            item = self.dataset[index]
        labels = ()
        if self.units is not None:
            reference = getattr(self.dataset, "expected_loss_units", None)
            value = reference(index, item) if reference else self.units(item)
            labels = (checked_integer(value),)
        return (item, *labels, (time.perf_counter() - tick, 0.0, time.thread_time() - cpu))


class Workload:
    def __init__(self, settings):
        self.settings = settings
        self.checked = "loss_sum" in settings
        if self.checked != ("loss_units" in settings) or (self.checked and
                any(k in settings for k in ("loss_sum_and_count", "loss", "training_step"))):
            raise ValueError("Use loss_sum with loss_units as the sole loss contract")
        self.module = importlib.import_module(settings["module"])

    def check_split(self, model):
        contract = self.settings.get("shard_contract")
        weighted = self.checked or "loss_sum_and_count" in self.settings
        allowed = (("independent_weighted_mean", "rank_local_weighted_mean") if weighted else
                   ("independent_sample_mean", "rank_local_sample_mean"))
        if contract not in allowed:
            raise ValueError(f"Declare workload.shard_contract as one of {allowed} after checking "
                             "the native forward and loss. A per-sample mean requires equal sample weights; "
                             "supply loss_sum_and_count for a different denominator.")
        if contract == allowed[0]:
            require_independent_forward(model)

    def model(self):
        model = getattr(self.module, self.settings["factory"])(**self.settings.get("kwargs", {}))
        if not isinstance(model, torch.nn.Module):
            raise TypeError("The configured model constructor must return a torch.nn.Module")
        return model

    def dataset(self, path, seed):
        dataset = getattr(self.module, self.settings["dataset"])(path)
        return Samples(dataset, seed, order=self.settings.get("sample_order", "shuffled"),
                       deterministic_items=self.settings.get("deterministic_items", False),
                       units=getattr(self.module, self.settings["loss_units"]) if self.checked else None)

    def loss_parts(self, model, batch, count, device, *, expected=None):
        """Return the additive loss numerator and its true reduction denominator."""
        if self.checked:
            units = checked_integer(getattr(self.module, self.settings["loss_units"])(batch))
            verify_units(expected, units)
            batch = tree_map_only(torch.Tensor, lambda t: t.to(device), batch)
            loss = getattr(self.module, self.settings["loss_sum"])(model, batch)
            if not isinstance(loss, torch.Tensor) or loss.ndim:
                raise ValueError("loss_sum must return a scalar additive loss")
            return loss, units
        if callback := self.settings.get("loss_sum_and_count"):
            batch = tree_map_only(torch.Tensor, lambda t: t.to(device), batch)
            loss_sum, units = getattr(self.module, callback)(model, batch)
            if isinstance(units, torch.Tensor):
                units = units.item()
            if (not isinstance(loss_sum, torch.Tensor) or loss_sum.ndim
                    or not isinstance(units, Integral) or isinstance(units, bool) or units < 0):
                raise ValueError("loss_sum_and_count must return a scalar sum and a nonnegative integer count")
            return loss_sum, int(units)
        return self.batch_loss(model, batch, count, device), count

    def batch_loss(self, model, batch, count, device):
        batch = tree_map_only(torch.Tensor, lambda t: t.to(device), batch)
        if "training_step" in self.settings:
            loss = getattr(self.module, self.settings["training_step"])(model, batch)
        else:
            x, y = batch
            loss = getattr(self.module, self.settings["loss"])(model(x), y)
        if not isinstance(loss, torch.Tensor) or loss.ndim:
            raise ValueError("The workload must return a scalar mean loss per sample")
        return loss * count

    def optimizer(self, params):
        return getattr(self.module, self.settings["optimizer"])(params)
