"""Batch-first Torch arguments and results shared by both ends of the SSH session."""

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten


class TensorTree:
    def __init__(self, value):
        leaves, self.spec = tree_flatten(value)
        self.tensors = []
        self.constants = {}
        for index, leaf in enumerate(leaves):
            if isinstance(leaf, torch.Tensor):
                self.tensors.append(leaf)
            elif type(leaf) in (type(None), bool, int, float, str):
                self.constants[index] = leaf
            else:
                raise TypeError("Use tensors or scalar options inside tuples, lists or dictionaries")
        if not self.tensors:
            raise ValueError("A pooled call or result must contain a batch-first tensor")

    def batch_size(self, expected=None):
        for tensor in self.tensors:
            if tensor.ndim == 0 or tensor.size(0) == 0:
                raise ValueError("Pooled tensors need a nonempty batch dimension")
            if expected is None:
                expected = tensor.size(0)
            if tensor.size(0) != expected:
                raise ValueError("All pooled tensors must have the same leading batch size")
        return expected

    def rebuild(self, tensors):
        tensors = iter(tensors)
        leaves = [self.constants[i] if i in self.constants else next(tensors)
                  for i in range(self.spec.num_leaves)]
        return tree_unflatten(leaves, self.spec)


def vector_jacobian(outputs, sources, gradients):
    """Skip unused heads and leaves, retaining None for absent gradients."""
    active = [(y, g) for y, g in zip(outputs, gradients, strict=True)
              if y.requires_grad and g is not None]
    indices = [i for i, t in enumerate(sources) if t.requires_grad]
    result = [None] * len(sources)
    if active and indices:
        values, seeds = zip(*active)
        grads = torch.autograd.grad(values, [sources[i] for i in indices], seeds, allow_unused=True)
        for i, grad in zip(indices, grads, strict=True):
            result[i] = grad
    return result
