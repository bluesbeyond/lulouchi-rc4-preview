# 3. Use the PyTorch Quickstart model with FashionMNIST

This chapter starts with published PyTorch training code. It keeps the tutorial MLP, cross entropy and SGD. The Lulouchi runner lets the dataset location and batch layout vary without changing the model. [PyTorch Quickstart](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html) · [FashionMNIST files](https://github.com/zalandoresearch/fashion-mnist)

## Step 1. Fetch the official data locally

~~~sh
cd "$SOURCE"
export FASHION="$LAB/fashion-data"
python - <<'PY'
import os
from torchvision.datasets import FashionMNIST
for train in (True, False):
    data = FashionMNIST(os.environ["FASHION"], train=train, download=True)
    print("train" if train else "test", len(data))
PY
~~~

Expect 60,000 training and 10,000 test examples. For a node-local pair, stage the same data at the same absolute path on both Macs and compare the file digests. Upstream tutorial code can be run separately in the same environment for orientation.

## Step 2. Compare the same effective batch

When raising the physical microbatch for a higher-load probe, check the GPU temperature trend and compare only runs with similar thermal pressure. [Heat and ventilation guidance](01-commands.md#heat-and-ventilation-under-sustained-mps-load)

~~~sh
mkdir -p "$LAB/fashion"
printf '%s\n' '[{"batch":64,"micro":64,"shares":[64],"align_micro":false}]' > "$LAB/fashion/solo.json"
printf '%s\n' '[{"batch":64,"micro":48,"shares":[48,16],"align_micro":false},{"batch":64,"micro":32,"shares":[32,32],"align_micro":false}]' > "$LAB/fashion/pair.json"
export FM_MANIFEST="$(shasum -a 256 "$FASHION/FashionMNIST/raw/train-images-idx3-ubyte" | cut -d' ' -f1)"
python -m examples.native_training.read_comparison fashion probe --data "$FASHION" \
  --plans "$LAB/fashion/solo.json" --manifest "$FM_MANIFEST" --out "$LAB/fashion/solo-probe"
~~~

For the pair, save the pool with the worker interpreter and direct SSH route from Chapter 1 as `$LAB/pool-pair.toml`. The node-local reader uses `--source node`; the coordinator-reader comparison uses `--source coordinator` in a separate run with the same split.

~~~sh
python -m examples.native_training.read_comparison fashion probe --source node --data "$FASHION" \
  --plans "$LAB/fashion/pair.json" --pool "$LAB/pool-pair.toml" --manifest "$FM_MANIFEST" \
  --out "$LAB/fashion/pair-probe"
~~~

## Step 3. Run and inspect a full epoch

The `epoch` action accepts a JSON array with one chosen plan. To confirm the single machine, run the following. For a matched pair comparison, pass the selected plan and pool file and use a new output directory.

~~~sh
python -m examples.native_training.read_comparison fashion epoch --data "$FASHION" \
  --plans "$LAB/fashion/solo.json" --manifest "$FM_MANIFEST" --out "$LAB/fashion/solo-epoch"
python -m json.tool "$LAB/fashion/solo-epoch/result.json"
~~~

At effective batch 64, the M2 Ultra completed the full epoch and test pass in 2.91 s. The fastest pair, with M2 Ultra coordinating M3 Ultra, took 28.89 s. For this small MLP workload, communication and synchronization took more time than distributing the computation saved. All four configurations reached 50.92% test accuracy. The example checks setup, loss parity and replay. [Measurement conditions and detection results](appendix.md#measurement-conditions)

![Archived FashionMNIST monitor illustrating the committed sample ledger and physical-batch changes](../assets/adaptive-batch-monitor.png)
