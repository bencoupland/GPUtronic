# Idle-only riser link test, 2026-12-30

This is the idle link test asked for by `docs/directives/fiftieth-pass-idle-link-test-2026-12-30.md` (`86a1c2b`). Pass 50 stays paused. The compiled-default code stays at `865f0a5` on `test-results/2026-12-30_batched-defaults`. No GPUtronic GPU run was started. `main` stays at `fa58944`.

The gen 3 idle test failed. The card stayed on the bus for the full 30 minutes, with no `Xid`, no `CmpltTO`, no uncorrectable AER, and no GSP heartbeat loss. The replay and `AER:` counts were not nearly flat. They rose by thousands, which the order treats as a fail.

## Reboot check

Ben rebooted the machine. This boot started at 17:01. The previous boot's last GPU fault was at 11:19:25: a fatal PCIe completion timeout, then `Xid 79`, GPU fallen off the bus. That followed the 11:15 idle drop already reported at `73bc26f`.

At 17:06, after the reboot:

- `nvidia-smi` and `/proc/driver/nvidia/version` both reported 595.112.13.
- `scripts/gpu_guard.sh driver-check` printed `[GUARD] driver kernel=595.112.13 userspace=595.112.13`.
- Die temperature was 37 °C.
- The link trained at gen 3 x16. `nvidia-smi -q` showed host max gen 3 and current gen 3, width 16x.
- `sudo lspci` needed a password, so LnkCap and LnkSta were not read.
- MPS was not running. No `gputronic` process was running. The only GPU processes were Xorg and cinnamon.
- This boot had no GPU `Xid`, no `CmpltTO`, and no uncorrectable AER.
- Correctable errors were already arriving. At 17:06 the boot had 1,017 `AER:` lines and 664 replays since reset.

The display was left as it was. Logs are `/media/dad/1TB HDD/GPUtronic-logs/2026-12-30_idle-link-test/`.

## Gen 3 idle test

Only the desktop was on the card. The test ran from 17:06:46 to 17:36:58. Samples were taken every 5 minutes. A 10-second fault poll ran between samples and never fired.

| Time | Link | Replays since reset | Replay rollovers | `AER:` lines | Temp | GPU `Xid` | `CmpltTO` | Uncorrectable |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17:06:46 | gen 3 x16 | 748 | 0 | 1,173 | 39 °C | 0 | 0 | 0 |
| 17:11:51 | gen 3 x16 | 1,182 | 1 | 2,373 | 41 °C | 0 | 0 | 0 |
| 17:16:49 | gen 3 x16 | 1,660 | 2 | 3,593 | 43 °C | 0 | 0 | 0 |
| 17:21:50 | gen 2 x16 | 2,349 | 2 | 4,991 | 44 °C | 0 | 0 | 0 |
| 17:26:59 | gen 2 x16 | 3,859 | 2 | 6,336 | 44 °C | 0 | 0 | 0 |
| 17:31:53 | gen 2 x16 | 4,731 | 3 | 7,207 | 44 °C | 0 | 0 | 0 |
| 17:36:58 | gen 1 x16 | 5,321 | 3 | 7,844 | 40 °C | 0 | 0 | 0 |

From the first sample to the last, replays since reset rose by 4,573 and `AER:` lines rose by 6,671. Replay rollovers rose from 0 to 3. The order's guide is a few dozen over 30 minutes. Thousands is a fail. This is thousands.

The sampled link speed also moved during the idle window: gen 3, then gen 2 at the 17:21 sample, then gen 1 at the 17:36 sample. At 17:37 the card was in P8 at 40 °C, 14.55 W, gen 1 x16. A gen 1 reading in P8 can be idle link power management. The count climb is the fail, and it was already in the thousands while the samples still read gen 3.

`nvidia-smi` never showed `ERR!`. Temperature stayed readable and well under 83 °C.

## Verdict

The gen 3 idle link test failed. The card did not drop during these 30 minutes. The link was not stable: correctable errors and replays kept climbing at thousands with only the desktop on the GPU.

The order's next step is a gen 2 retest. That needs a BIOS change on root port `0000:00:03.0`, or on that slot's PCIe link speed, which Ben makes himself. After that reboot, the same 30-minute idle test can be repeated. No GPUtronic GPU run should start before that retest, or before a later decision if gen 2 is also unstable.

Pass 50 measurements were not resumed. The light checks, the flat-body diagnostic, the six no-MPS holds, and the load steps remain unrun on the committed build.
