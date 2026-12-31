# Fiftieth pass resume at gen 3, 2026-12-30

This is the Pass 50 resume after Ben's decision in `docs/directives/fiftieth-pass-resume-gen3-2026-12-30.md` (`cbac168`). The completion order `fiftieth-pass-completion-2026-12-30.md` (`fc2a371`) stays in force from its step 2 onward, with that addendum's changes. Correctable replay and `AER:` counts are logged. They do not stop a run. A stop is a GPU `Xid`, a GSP heartbeat loss, `ERR!` in `nvidia-smi`, a fatal or uncorrectable AER, a `CmpltTO`, a hang, an unreadable temperature, or 83 °C.

The compiled-default code is `865f0a5`. The results branch is `test-results/2026-12-30_batched-defaults`. `main` stays at `fa58944`. MPS holds stay skipped. Last night's lost-build numbers are not used.

Logs are `/media/dad/1TB HDD/GPUtronic-logs/2026-12-30_batched-defaults-gen3/`.

## Card at the resume

The machine was still on the 17:01 boot. At 19:44:

- `nvidia-smi` and `/proc/driver/nvidia/version` both reported 595.112.13.
- `scripts/gpu_guard.sh driver-check` printed `[GUARD] driver kernel=595.112.13 userspace=595.112.13`.
- Die temperature was 42 °C.
- The link read gen 3 x16.
- MPS was not running. No `gputronic` process was running.
- This boot had no GPU `Xid`, no `CmpltTO`, no uncorrectable AER, and no heartbeat loss.
- Correctable counts were already high: 5,886 replays since reset and 8,703 `AER:` lines. Those counts are logged only.

`make host-check` printed `host-check PASS`. Gold, lib, demo, Transfer, and Episode were already built from the pushed tree.

## Step 4: short Gold check

The first GPU run was one short Gold check on the pushed build, with the pulse and cache switches unset. Startup printed `[PULSE] pulse_local=1` and `[CTRL] ctrl_cache=1 cache_us=1000`. Gain, slew, and unwind env vars were unset. The run printed `Kp=1.000 Ki=1.5000` and `[I] i_unwind=3.0000`.

The check ran from 19:44:45 to 19:45:26 and stopped cleanly. No stop rule fired. Die temperature went from 42 °C to 47 °C. The link stayed gen 3 x16.

| Check | CHECK mean | Continuous mean | In-band share | Dyno R² | Admission | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Gold, compiled defaults | 1.504 | 1.498 | 88.2% | 1.0000 | 1 | PASS |

The gate number is the CHECK mean, 1.504, against the 1.5 request. Continuous mean Z was 1.498 over 18.003 s. Free-run was 282,188,201.6 pulses/s. Closed rate was 190,725,457.5 pulses/s. The closed-loop `rate_ref` was 284,843,776 pulses/s. Longest pulse gap was 1,967 µs. `plant=0`. `silence=0`.

Link counts for this run, logged only: before, 5,933 replays and 8,760 `AER:` lines; after, 8,988 replays and 9,070 `AER:` lines.

## Step 5: light checks

These checks ran from 19:46:05 to 19:53:50. Every run stopped cleanly. No stop rule fired. Gain, slew, and unwind env vars were unset. Each check kept its own CSV. In-band share is the share of closed-loop CSV ticks inside 0.08 of 1.5, from t >= 4 s on Gold and from t >= 3 s on Transfer and Episode.

| Check | CHECK mean | Continuous mean | In-band share | Dyno R² | Admission | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Gold, compiled defaults | 1.444 | 1.494 | 78.7% | 1.0000 | 1 | PASS |
| Transfer, compiled defaults | 1.498 | 1.482 | 78.2% | 0.9957 | 1 | PASS |
| Episode, compiled defaults | 1.474 | 1.492 | 72.3% | 0.8550 | 1 | PASS |
| Gold, both switches `=0` | 1.483 | 1.484 | 84.6% | 0.9955 | 1 | PASS |
| Transfer, both switches `=0` | 1.458 | 1.464 | 79.2% | 0.9921 | 1 | PASS |
| Episode, both switches `=0` | 1.481 | 1.478 | 74.5% | 0.8522 | 1 | PASS |
| Gold, `GPUTRONIC_IDLE_EXIT=1` | 1.440 | 1.477 | 84.9% | 0.9995 | 1 | PASS |

The compiled-default Gold check printed `pulse_local=1` and `ctrl_cache=1`. The off check printed `pulse_local=0` and `ctrl_cache=0`. Transfer and Episode do not take the Gold pulse batch or the Gold control cache. Their kernels still publish with one mapped `atomicAdd` per pulse. Setting the Gold off switches did not change that path. Idle-exit also does not apply to Transfer or Episode, because they do not launch the Gold self-test kernel.

The idle-exit Gold check printed `[IDLE] exit on` and admitted. Pass 49's light idle-exit Gold check failed because that light table stayed flat. On this build the idle-exit dyno R² was 0.9995, and the closed loop admitted and passed. The CHECK mean sat at 1.440, and the continuous mean sat at 1.477.

Against the 1.5 request, the compiled-default continuous means were Gold 1.494, Transfer 1.482, and Episode 1.492.

One row of link counts for the light-check step, logged only: at 19:46:00, before the first light check, 9,169 replays and 9,267 `AER:` lines; at 19:53:50, after the idle-exit Gold check, 26,361 replays and 12,262 `AER:` lines. One pre-run sample, before the idle-exit Gold check, read gen 2 x16. The run itself finished at gen 3 x16. No drop rule fired.

## Step 6: flat-body diagnostic

The light Gold dyno ran with `GPUTRONIC_IDLE_EXIT=1` from 19:54:42 to 19:55:00. It printed `pulse_local=1`, `ctrl_cache=1`, and `[IDLE] exit on`. Admission was 1. Dyno R² was 0.9994. The run printed `RESULT: PASS` and stopped cleanly. No stop rule fired.

| Live SMs | Rate, pulses/s |
| ---: | ---: |
| 82 | 279,841,832.1 |
| 61 | 212,614,224.8 |
| 54 | 189,324,061.0 |
| 41 | 146,175,192.5 |
| 27 | 98,259,966.5 |
| 20 | 73,185,413.3 |
| 8 | 29,779,389.3 |
| 4 | 14,986,641.6 |

The live count now moves the rate on the light body. From 82 SMs to 4 SMs the rate fell from 279.8 million to 15.0 million. The last `[SMID] live_count` was 4. Link counts, logged only: before, 26,561 replays and 12,524 `AER:` lines; after, 27,413 replays and 12,675 `AER:` lines.

The six holds and the load steps have not been run yet on this resume.
