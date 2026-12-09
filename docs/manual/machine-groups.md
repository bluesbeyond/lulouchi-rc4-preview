# Hardware and software profiles

These profiles describe the machines underlying the recorded examples. Group labels describe the topology and test purpose. Device and account identifiers are omitted.

## Group A · Two-Mac benchmark group

| Node | Machine and chip | CPU / GPU cores | Unified memory | Recorded macOS | Benchmark role |
| --- | --- | ---: | ---: | --- | --- |
| A1 | Mac Studio, M3 Ultra | 32 / 80 | 512 GiB | 27.3 | Single-machine baseline, coordinator or worker |
| A2 | Mac Studio, M2 Ultra | 24 / 76 | 192 GiB | 26.5.1 | Single-machine baseline, coordinator or worker |

The two Macs use a direct Thunderbolt bridge for training traffic. The recorded iNaturalist pair used A1 as coordinator. The main reported DETR result used A1 as coordinator. The main reported YOLOS-Ti result used A2. Their physical hardware and macOS versions are from the iNaturalist resource archive. The accepted RC4 setup used native arm64 Python 3.11.9, PyTorch 2.7.1, TorchVision 0.22.1 and MPS, with OpenSSH for peer launch and data preparation. [Benchmarks and measurement boundaries](appendix.md) · [Resource replay of the measured pair](02-inaturalist.md#group-a-setup-acceptance-on-two-physical-macs)

A1 was measured with routine system and background activity. Read its timings in the context of the workload and selected physical microbatch. [Measurement conditions](appendix.md#measurement-conditions)

## Group B · Three-Mac elasticity group

Studio1 and Studio2 below are role labels for the walkthrough. Studio2 is the coordinator for the documented new run.

| Node | Machine and chip | CPU / GPU cores | Unified memory | Archived macOS | Role in the walkthrough |
| --- | --- | ---: | ---: | --- | --- |
| Studio2 | Mac Studio, M2 Ultra | 24 / 60 | 192 GiB | 27.3 | Coordinator, directly linked to both workers |
| Studio1 | Mac Studio, M2 Ultra | 24 / 60 | 192 GiB | 27.3 | Initial worker, direct Thunderbolt 4 link |
| MacBook | MacBook, M2 Max | 12 / 38 | 96 GiB | 27.3 | Optional worker, direct USB4 link |

The archived resource recordings identify all three chips, capacities, core counts and OS versions. The RC5 full-epoch acceptance used the two Group B studios in both coordinator directions, with 192-1 for Studio1 and 192-2 for Studio2 in the receipts. The fixed three-Mac setup verified both bridge routes from Studio2 and used Python 3.11.9, PyTorch 2.7.1 and TorchVision 0.22.1 on all three nodes. The historical admission run used Studio1 as coordinator. The MacBook connection is recorded as USB4. [Group B walkthrough and historical evidence](../three-mac-acceptance/README.md) · [RC5 full epochs](appendix.md#rc5-inaturalist-full-epochs)

## Record the next run

Record the chip, CPU and GPU core counts, unified memory in GiB, macOS version, Python, PyTorch, TorchVision, the release commit, MPS readiness and each link type. Keep machine names, addresses, serial numbers and local paths in your own records. The [independent acceptance checklist](acceptance.md) specifies which evidence to keep.
