# 8. Balance load and recover a prepared run

## Dynamic balancing and checkpoint recovery

Prepared multi-Mac fits enable dynamic balancing by default. Keep the effective batch and model fixed. The resource monitor shows the short probe that qualified the initial plan. The training view records each warning and each trial, acceptance or rollback.

- The soft line is the configured physical memory target plus five percentage points. With no explicit target, the soft line is 65%. A single quickly cleared warning is recorded. By default, three warning updates in a window of five, or 15 seconds of sustained readings above the line, can trigger a trial. The recovery line is two percentage points below the soft line.
- The coordinator tries a small shift from the pressured or late rank to a rank with observed headroom. It can reduce the pressured rank's microbatch if a shift cannot help. It compares coordinator wait, gradient arrival, transport time, update throughput and memory on the next window. With a rollback, later updates use the prior layout and already committed updates stay in the ledger.
- Critical macOS pressure, additional swapouts, MPS allocation failures and severe thermal states remain hard stops. Read `coordinator.log` and `worker-N.log` for the failed node and reason.

After a thermal stop, record the affected node's sensor readings and thermal pressure, then let it cool and verify normal thermal pressure before resuming. For a lower-load layout, run a fresh probe and start a new run. [Heat and ventilation guidance](01-commands.md#heat-and-ventilation-under-sustained-mps-load)

For a prepared run, the checkpoint manifest records two verified generations. The default interval is 25 updates. Use `training.checkpoint_steps` to change it. A temporary link failure retries once by default, controlled by `training.link_retries`. To resume after an operator stop or a resolved resource failure, reuse the same configuration and run directory.

~~~sh
lulouchi train fit job-pair.json --run-dir runs/pair-fit --resume
lulouchi train monitor --run-dir runs/pair-fit --mode replay
~~~

Compare the displayed completed and durable cursors. Recovery restores the durable cursor, moves the volatile tail to the discarded streams and recomputes those exact sample ranges. Verify the final checkpoint digest and one continuous sequence of committed ranges. Preserve the run directory, including the `fit-checkpoints` subdirectory.

To exercise the automatic link retry, use a small prepared pair and set `training.checkpoint_steps` to 4. Wait for the dashboard to show a nonzero verified checkpoint. Interrupt the dedicated worker SSH process for that job and keep the management session open. Confirm the worker can still be reached, then check the `link_retry` and `resume` events and final ledger. For a manual drill, stop the fit from its terminal and run the documented resume command.

## RC5 physical run evidence

- With 192-2 coordinating, the 500,000-image run tried shifting the split from 768+512 to 800+480 at cursor 6,400. It retained that split at cursor 12,800 after coordinator wait fell from 0.586 to 0.273 s in the comparison windows. Two later trials, 830+450 and 750+530, rolled back to 800+480 at cursors 37,120 and 359,680. The latter trial reduced the arrival gap but raised update time and triggered soft memory pressure. The coordinator's recorded peak returned to 60.9%.
- With 192-1 coordinating, the trial shifted 768+512 to 720+560 at cursor 284,160. Coordinator wait rose to 0.636 s and the update took longer. The fit returned to 768+512 at cursor 290,560. In both epochs the next committed update began at the published cursor and the ledger reached 500,000.
- In the separate 128-image hardware drill, only the worker's training SSH connection was interrupted. The management connection remained available. The interrupted fit had reached cursor 40 and the latest verified checkpoint was at cursor 32. Automatic retry reopened at 32, discarded the volatile tail and recomputed it. The restored fit committed 128 samples in 16 updates with one contiguous sample ledger and a verified final checkpoint.

## Adaptive starter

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
