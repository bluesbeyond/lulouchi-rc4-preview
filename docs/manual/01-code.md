# 1. How the multi-Mac code wraps a training job

This is the implementation companion to [installation and commands](01-commands.md). The Model, Data, Loss and Optimizer are the four pieces to identify in an existing PyTorch project. Keep a working single-machine reference and select one of the three entry paths below. The [examples index](../../examples/README.md) identifies an executable adapter and a pinned upstream model for each case.

## Path A. Wrap a normal model in a user-owned Python loop

Use this path when you already have a standard loop and independent samples. Keep the original model factory, criterion, data order, gradients, and optimizer.

~~~python
from lulouchi.core.torch import parallelize
from lulouchi.monitoring.training import record_step

with parallelize(build_model(), "pool.toml") as model:
    optimizer = make_optimizer(model.parameters())
    for step, (inputs, targets) in enumerate(train_loader, 1):
        optimizer.zero_grad(set_to_none=True)
        output = model(inputs)
        loss = criterion(output, targets.to(model.device))
        loss.backward()
        optimizer.step()
        record_step(step=step, images=len(inputs), loss=float(loss.detach()))
~~~

The coordinator receives the input batch from your loader. `parallelize` splits the leading batch dimension according to the pool weights, starts forward on its own MPS and the selected workers, then assembles the output in original sample order. PyTorch's backward sends each worker the upstream gradient for its output shard. The wrapper gathers the results and adds parameter gradients at the coordinator. The coordinator's optimizer sees the resulting global gradient once. When the parameters change, this path can send the updated weights to workers. It is the simplest integration path and can be communication-heavy for a large model or small workload. [Wrapped model and autograd bridge](../../lulouchi/core/torch.py) · [Remote worker](../../lulouchi/worker.py)

Keep the user script responsible for its own scheduler and checkpoint if it owns the entire loop. For a model containing training-time operations that depend on the complete batch, use a supported layer-level placement or a workload adapter with an explicit, verified contract. Native BatchNorm statistics, a global contrastive loss and stochastic operations require particular attention. [Layer-level API](../../lulouchi/core/layers.py)

## Path B. Prepare a workload where the data are read on each node

Run `prepare sync` and `prepare env` first. The launcher gives each participant a checked copy of the same ordered input and code. Place the factory and data/optimizer functions in importable Python modules. In the iNaturalist example the factory calls the original TorchVision ResNet, the dataset preserves the official class IDs and uses the declared transforms, and the optimizer stays on the coordinator.

~~~toml
[model]
file = "model.py"
factory = "network"

[workload]
dataset = "dataset"
loss = "loss"
optimizer = "optimizer"
shard_contract = "rank_local_sample_mean"
~~~

The `rank_local_sample_mean` declaration describes the iNaturalist example's native training BatchNorm running on each rank's physical microbatch. If the forward is sample-independent, declare the independent contract. A comparison with a different native BatchNorm partition can legitimately have different statistics. State that explicitly in a quality comparison.

When a mask or token can be ignored, equal numbers of images or sentences do not imply equal loss weight. An adapter can supply `loss_sum` and `loss_units`, with a registered independent expected denominator. For two ranks, the combined mean is `(numerator1 + numerator2) / (units1 + units2)`. The framework checks counts before updating. The COCO example returns a sum and exact CPU valid-pixel counts. A mismatch stops the update. [Workload contracts](../../lulouchi/core/workload.py) · [Local data, gradient assembly and counters](../../lulouchi/fixed_training.py) · [Segmentation adapter](../../examples/native_training/replica_workloads.py)

The short probe resets the initial model before comparing candidate plans. It samples actual read time, forward and backward time, physical memory and coordination time. On a prepared job, `train fit` uses the validated plan and commits one optimizer update for the whole effective batch. The prepared path sends current parameters to workers and aggregates their gradient results. Inspect that traffic when interpreting gains. [Probe and update loop](../../lulouchi/core/job.py)

## Path C. Keep complete replicas resident and exchange gradients

For the DETR and YOLOS examples, each participating Mac loads the same frozen source revision and initialization, picks its assigned part of the registered sample order, reads its images locally, runs the original model, and produces the local gradient. Before the exchange, the pair agrees on the global batch metadata, such as the number of targets and the padded image canvas. The examples multiply each native loss component by its own local-to-global denominator ratio. This preserves the global objective and the original loss coefficients.

The two ranks exchange flat FP32 gradients once per update. They sum the gradients, run the same clipping and AdamW step, and copy the updated parameters into their local MPS replicas. Normal updates do not transfer images, activations or backbone weights. Checkpoint slots are local to each machine; the example publishes a shared recovery position only after the model digests agree. Existing short-window and full-epoch logs record both directions' byte counts. This resident transport example targets a pair. The three-Mac prepared example in Chapter 7 uses Path B. [Resident gradient transport](../../lulouchi/core/resident.py) · [DETR adapter and exchange loop](../../examples/native_training/detr_resident.py) · [YOLOS adapter](../../examples/native_training/yolos_resident.py)

## System configuration and the acceptance loop

1. Keep the explicit interpreter path, address, and SSH host verification in the pool. Put each dataset on its participating node if the selected case reads locally. Read the actual rank list before measuring.
2. Fix the initial checkpoint, seed, sample order, effective batch and update count. Probe safe physical microbatches and the shard split against the original single-machine reference.
3. Check the math before treating speed as useful. Independently verify valid counts or full-model gradients at the physical shape you will actually train. Record actual microbatch arrays from the trace.
4. Use the selected plan for training and keep the loss, data coverage, wait, transport and resource records. Use the same run directory and original configuration for supervised resume. Evaluate drift with a small matched setup before assigning long GPU time.
5. When using `train adaptive`, put deterministic sample construction in `mean_loss(pool, epoch, first, count)` and export `optimizer(parameters)`. The framework can change physical batching while retaining a numeric fixed effective batch. A verified checkpoint contains the model, optimizer, cursor, and RNG state. Use `--mps-recovery` at initialization for pressure-aware cache release and process restart. For join and removal of a verified extra worker, use the separate `train elastic` path.
