# Hardware and software profiles

These profiles describe the machines underlying the recorded examples. Group labels describe the topology and test purpose. Device and account identifiers are omitted.

## Group A · Two-Mac benchmark group

| Node | Machine and chip | CPU / GPU cores | Unified memory | Recorded macOS | Benchmark role |
| --- | --- | ---: | ---: | --- | --- |
| A1 | Mac Studio, M3 Ultra | 32 / 80 | 512 GiB | 27.3 | Single-machine baseline, coordinator or worker |
| A2 | Mac Studio, M2 Ultra | 24 / 76 | 192 GiB | 26.5.1 | Single-machine baseline, coordinator or worker |

The two Macs use a direct Thunderbolt bridge for training traffic. The recorded iNaturalist pair used A1 as coordinator. The main reported DETR result used A1 as coordinator. The main reported YOLOS-Ti result used A2. Their physical hardware and macOS versions are from the iNaturalist resource archive. The accepted RC4 setup used native arm64 Python 3.11.9, PyTorch 2.7.1, TorchVision 0.22.1 and MPS, with OpenSSH for peer launch and data preparation. [Benchmarks and measurement boundaries](appendix.md) · [Resource replay of the measured pair](02-inaturalist.md#group-a-setup-acceptance-on-two-physical-macs)

## Group B · Three-Mac elasticity group

Studio1 and Studio2 below are role labels for the walkthrough. Studio2 is the coordinator for the documented new run.

| Node | Machine and chip | CPU / GPU cores | Unified memory | Archived macOS | Role in the walkthrough |
| --- | --- | ---: | ---: | --- | --- |
| Studio2 | Mac Studio, M2 Ultra | 24 / 60 | 192 GiB | 27.3 | Coordinator, directly linked to both workers |
| Studio1 | Mac Studio, M2 Ultra | 24 / 60 | 192 GiB | 27.3 | Initial worker, direct Thunderbolt 4 link |
| MacBook | MacBook, M2 Max | 12 / 38 | 96 GiB | 27.3 | Optional worker, direct USB4 link |

The archived resource recordings identify all three chips, capacities, core counts and OS versions. The earlier admission run used Studio1 as coordinator and recorded PyTorch 2.7.1. The archived wheelhouse contains TorchVision 0.22.1 for arm64 Python 3.11. A MacBook log records Python 3.11.9. The same exact Python patch and TorchVision installation have yet to be rechecked on all three nodes for this tag. Confirm both routes and measure their actual behavior. The MacBook connection is described as USB4 without assuming Thunderbolt certification. [Group B walkthrough and historical evidence](../three-mac-acceptance/README.md)

## Record the next run

Record the chip, CPU and GPU core counts, unified memory in GiB, macOS version, Python, PyTorch, TorchVision, the release commit, MPS readiness and each link type. Keep machine names, addresses, serial numbers and local paths in your own records. The [independent acceptance checklist](acceptance.md) specifies which evidence to keep.
