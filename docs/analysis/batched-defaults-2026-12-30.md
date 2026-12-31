# Fiftieth pass: batched defaults, stopped at idle, 2026-12-30

This is the Pass 50 report. The live order is `docs/directives/fiftieth-pass-completion-2026-12-30.md` (`fc2a371`) on `controller-fixes`. That note wins where the earlier Pass 50 notes differ. Base is `main` at `fa58944`. The results branch is `test-results/2026-12-30_batched-defaults`.

The compiled defaults were rebuilt and pushed. No GPU run was started. During the short idle baseline the riser link timed out, the GPU stopped answering, and the stop rule fired. Pass 50 stays stopped. `main` stays at `fa58944`.

Numbers below that come from this morning are from this machine. The only hardware readings after the code push are the driver, temperature, MPS, and PCIe samples taken before the fault, plus the kernel log of the fault itself. Last night's lost-build numbers are not repeated here as Pass 50 results.

## What was rebuilt

Worktree `/media/dad/1TB HDD/gputronic-work/batched-defaults`, not `/tmp`. The lab checkout `/media/dad/1TB HDD/GPUtronic` was already fast-forwarded to `fa58944`.

Commit `865f0a5` compiles Gold's pulse batch and 1 ms control cache on by default:

- Unset `GPUTRONIC_PULSE_LOCAL` keeps the batch. `GPUTRONIC_PULSE_LOCAL=0` turns it off for one run.
- Unset `GPUTRONIC_CTRL_CACHE` keeps the cache. `GPUTRONIC_CTRL_CACHE=0` turns it off for one run.
- `GPUTRONIC_CTRL_CACHE_US` keeps its 1 ms default and 50 µs floor.
- Startup prints `[PULSE] pulse_local=` and `[CTRL] ctrl_cache=`, including the off state.

`README.md` and `docs/GPUtronic-GOLD-1.0-FUNCTION-FRAME.md` name both as compiled on, with the `=0` off switches. Those two switch tables match.

Transfer and Episode do not take the Gold pulse batch or the Gold control cache. Their kernels still publish with one mapped `atomicAdd` per pulse, and they still read the mapped control words on their own path. Idle-exit also does not apply to those two plants, because they do not launch the Gold self-test kernel. Their idle-exit check is not evidence for promoting idle-exit.

`make host-check` printed `host-check PASS`. Gold, lib, demo, Transfer, and Episode built. The code commit was pushed to `origin/test-results/2026-12-30_batched-defaults` before any GPU run. Tip at that push was `865f0a5`.

Kp, Ki, Kd, the deadband, the slew, the unwind, the 8 ms window, and the 20% integral clamp were not changed. Idle-exit and plant return stayed test switches.

## Card before the fault

At 11:12, before the idle baseline:

- `nvidia-smi` and `/proc/driver/nvidia/version` both reported 595.112.13.
- `scripts/gpu_guard.sh driver-check` printed `[GUARD] driver kernel=595.112.13 userspace=595.112.13`.
- Die temperature was 45 °C.
- Link was gen 3 x16.
- MPS was not running.
- This boot had no GPU `Xid`, no `CmpltTO`, and no uncorrectable AER.
- Replay count was 18,581. `AER:` lines were 12,221. Correctable errors were still climbing with only the desktop on the card.

The completion order treats that climb as scoring, not a gate. The first GPU run was still supposed to be one short Gold check after a short idle baseline.

## Idle baseline, then the stop

The short idle baseline started at 11:14:28 with only the desktop on the card. No `gputronic` process was running. MPS was not running.

| Time | Link | Replays since reset | Replay rollovers | `AER:` lines | Temp | GPU `Xid` | `CmpltTO` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11:14:28 | gen 3 x16 | 19,928 | 69 | 12,985 | 46 °C | 0 | 0 |
| 11:15:35 | `[N/A]` | reset | reset | 13,404 | 47 °C | 2 | 3 |

The second sample was taken after the fault had already started. From 11:14:28 to 11:15:24 the machine was idle except for the desktop and the link-count commands.

The first uncorrectable lines are at 11:15:24:

```
Dec 30 11:15:24 dad-desktop kernel: pcieport 0000:00:03.0: AER: Uncorrectable (Non-Fatal) error message received from 0000:00:03.0
Dec 30 11:15:24 dad-desktop kernel: pcieport 0000:00:03.0: PCIe Bus Error: severity=Uncorrectable (Non-Fatal), type=Transaction Layer, (Requester ID)
Dec 30 11:15:24 dad-desktop kernel: pcieport 0000:00:03.0:   device [8086:6f08] error status/mask=00004000/00000000
Dec 30 11:15:24 dad-desktop kernel: pcieport 0000:00:03.0:    [14] CmpltTO                (First)
Dec 30 11:15:24 dad-desktop kernel: nvidia 0000:05:00.0: AER: can't recover (no error_detected callback)
Dec 30 11:15:24 dad-desktop kernel: snd_hda_intel 0000:05:00.1: AER: can't recover (no error_detected callback)
Dec 30 11:15:24 dad-desktop kernel: pcieport 0000:00:03.0: AER: device recovery failed
```

That `CmpltTO` block repeated. Then:

```
Dec 30 11:15:30 dad-desktop kernel: NVRM: GPU0 _kgspIsHeartbeatTimedOut: Heartbeat timed out, currentTimeMs 3358200789 heartbeat 3742574 heartbeatWithOffsetMs 3358194195 diff 6594 timeout 5200
Dec 30 11:15:34 dad-desktop kernel: NVRM: Xid (PCI:0000:05:00): 175, pid=1609, name=nvidia-modeset/, Timeout after 10s of waiting for RPC response from GPU0 GSP! Expected function 76 (GSP_RM_CONTROL) sequence 19653 (0x20802801 0x4).
Dec 30 11:15:36 dad-desktop kernel: NVRM: Xid (PCI:0000:05:00): 154, GPU recovery action changed from 0x0 (None) to 0x1 (GPU Reset Required)
```

After 11:15:43 the driver kept printing `NVRM: krcWatchdog_IMPL: RC watchdog: GPU is probably locked!`. At 11:16 `nvidia-smi` still answered, with die 47 °C, but PCIe generation, power, and utilization all read `[N/A]`, and the table showed `ERR!`. The display session was still logged in on `:0`. No GPU reset was attempted. The driver was not changed.

At 11:17 the card was still in that state. Die temperature was 47 °C. PCIe generation, width, power, and utilization still read `[N/A]`. The kernel was still printing the locked-GPU watchdog line, and correctable AER was still arriving. No `gputronic` process was running.

The campaign logs are `/media/dad/1TB HDD/GPUtronic-logs/2026-12-30_batched-defaults-resume/`. `link-counts.log` has the two idle samples. `STOPPED.txt` has the stop lines.

## Stop

The completion order says to stop the campaign, push what you have, and report to Ben on any `Xid` or `NVRM` fault, any uncorrectable AER or PCIe completion timeout, or a hang. It also says not to keep running on a card that has faulted, and that a riser reseat comes back on the table at that point.

This fault meets three of those rules: uncorrectable AER, completion timeout, and `Xid` 175 then `Xid` 154. It happened with no GPUtronic job running. The short Gold check was not started. The light checks, the flat-body diagnostic, the six no-MPS holds, and the load steps were not started. MPS holds stay skipped.

Last night's lock also began with a PCIe completion timeout, then lost the GPU. This morning the same first fault arrived at idle, after Ben's decision to finish Pass 50 on the current riser. Correctable errors had been treated as a scoring cost. This event was not correctable. The card needs a reset before any further GPU work, and the reseat is back on the table.

## Verdicts

These are the Pass 50 verdicts the order asks for. None of the measurement steps ran on the committed build, so none of the performance questions can be answered from this resume.

- Do the batched defaults pass all three gates? Not measured on the committed build. The code is on the results branch. The gates were not run.
- Does the light Gold check admit with idle-exit? Not measured on the committed build.
- Does idle-exit beat default idle on matched 300 s holds? Not measured. No hold was started.
- Should Pass 51 promote idle-exit? Not from this resume. There is no new matched-hold evidence.
- Did any run look link-affected? No Pass 50 run was started. The idle baseline itself ended in an uncorrectable link timeout and a GPU reset-required fault.

The compiled-default source is pushed. The measurement is not done. `main` stays at `fa58944`. Nothing was merged.
