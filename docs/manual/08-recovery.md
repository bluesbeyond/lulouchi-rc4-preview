# 8. Opt in to memory recovery

The option creates an adaptive training workload with framework-owned checkpoints. This drill uses a deterministic starter so you can verify sample order and loss without downloading data. A supervised child owns the live MPS session.

~~~sh
cd "$LAB"
lulouchi train init recovery --mps-recovery
cd recovery
lulouchi train adaptive adaptive.json --run-dir runs/first
lulouchi train adaptive adaptive.json --run-dir runs/first --status
lulouchi train monitor --run-dir runs/first --mode replay
~~~

The example finishes three updates and 17 samples. To repeat with the pair, insert the verified worker in `pool.toml` and use a new run directory. The same configuration and run directory are required for manual resume. If you extend the exercise, set a larger reproducible sample count in the workload as well as in `adaptive.json`.

- When a participant crosses the optional soft pressure threshold, the framework releases unused MPS cache and resamples the pool at the update boundary.
- If pressure persists, the supervisor restarts from a verified checkpoint at the same physical microbatch. Repeated pressure at the same checkpoint can lower the microbatch by one candidate. An MPS allocation failure enters the existing OOM path immediately. A hard resource failure stops safely.
- Each retry is logged with the checkpoint cursor and selected physical batch. At a fixed effective batch, the workload's update membership and number of committed updates are preserved.

The Group A acceptance injected a soft warning on a real MPS worker by replacing the reported pressure in the test harness. It left the devices at normal load. The pair reopened at sample 8 and kept the physical batch limit of 8. The two full forwards processed 8 samples each; the tail processed one. The maximum matched loss difference against the single-machine run was 0.00000003.

![Recovery replay from the Group A two-Mac test](images/08-recovery.png)
