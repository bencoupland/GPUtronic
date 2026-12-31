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

## Step 7: first hold pair

Two no-MPS 300 s full-pipe holds at Z = 1.5 ran from 19:56:49 to 20:08:19. Default idle first, then `GPUTRONIC_IDLE_EXIT=1`. Both printed `pulse_local=1` and `ctrl_cache=1`. The idle-exit hold printed `[IDLE] exit on`. Gain, slew, and unwind env vars were unset. Both admitted, reached t = 300 s, and printed `Stopped cleanly`. No silence release to 82. No stop rule fired. MPS was not running. The scored window is 8 s to 300 s.

| Hold | `rate_ref` | Continuous mean | In 0.08 band | Count | Rate | Spawns | Spawn median / max | Longest tick | `live_count` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| default a | 46,260,772 | 1.4665 | 68.4% | 55.35 (50–63) | 31,605,229 | 0 | — | 122,215 µs | — |
| idle-exit a | 42,914,232 | 1.4681 | 75.9% | 50.47 (46–57) | 29,277,637 | 2,063 | 28 / 176 µs | 54,682 µs | 50 |

Default a moved the SM count 4,925 times in the scored window, with 16 silence hold-and-resume pairs. Idle-exit a moved it 4,012 times, with 7 silence pairs. `integral_on_rail` was 0. `plant=0`. Empty windows were 0. No `[SPAWN] stuck` line printed. Counted throughput was 33.14 TFLOP/s on default a and 30.70 TFLOP/s on idle-exit a. Those rates are not compared across the two plants. `n_ff` was 61.0 on default a and 55.7 on idle-exit a.

Neither hold is clean by the Pass 49 rule. That rule asks for no silence release, no pulse gap over 20 ms, and no control-tick stall over 20 ms. Default a had CSV gaps of 122.2 ms at t = 124.509 s and 47.9 ms at t = 249.439 s. Idle-exit a had gaps of 54.7 ms at t = 62.264 s, 46.6 ms at t = 124.690 s, and 30.0 ms at t = 249.771 s. On each gap the count stayed at the held SM count. Z dipped, then the loop continued. Last night's matching holds stayed under 9 ms.

The stop path was clean. Default a ended at t = 300 s with n = 55. The Gold process ran 300.806 s. Idle-exit a ended at t = 300 s with n = 50. The Gold process ran 301.742 s. Neither hold released to 82 before `Stopped cleanly`.

During this pair, `fault-check.sh` scanned the whole boot kernel journal on every 1 s watch. After the pair that scan took about 1.8 s, because the journal now holds tens of thousands of correctable `AER:` lines. The remaining holds keep the same stop rules, and the in-run watch reads only the last 20 s of the kernel journal. The before-and-after fault check still scans the whole boot.

Link counts, logged only: default a, before 27,776 replays and 13,229 `AER:` lines, after 51,126 replays and 15,269 `AER:` lines; idle-exit a, before 51,441 replays and 15,709 `AER:` lines, after 64,079 replays and 17,701 `AER:` lines. Both runs stayed at gen 3 x16. Replay counters rolled during the pair.

## Step 7: second hold pair

The second pair ran from 20:11:11 to 20:21:53, default idle then idle-exit. The in-run fault watch now reads only the last 20 s of the kernel journal. Both holds printed `pulse_local=1` and `ctrl_cache=1`. The idle-exit hold printed `[IDLE] exit on`. Both admitted, reached t = 300 s, and printed `Stopped cleanly`. No silence release to 82. No stop rule fired.

| Hold | `rate_ref` | Continuous mean | In 0.08 band | Count | Rate | Spawns | Spawn median / max | Longest tick | `live_count` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| default b | 42,818,580 | 1.4667 | 71.4% | 51.10 (47–57) | 29,248,951 | 0 | — | 88,273 µs | — |
| idle-exit b | 45,537,268 | 1.4656 | 68.8% | 53.68 (49–60) | 31,133,821 | 3,347 | 28 / 274 µs | 71,879 µs | 53 |

Default b moved the SM count 5,100 times in the scored window, with 5 silence hold-and-resume pairs. Idle-exit b moved it 6,589 times, with 5 silence pairs. `integral_on_rail` was 0. `plant=0`. Empty windows were 0. No `[SPAWN] stuck` line printed. Counted throughput was 30.67 TFLOP/s on default b and 32.65 TFLOP/s on idle-exit b. `n_ff` was 55.2 and 58.1.

Neither hold is clean by the Pass 49 rule. Default b had five CSV gaps over 20 ms, the longest 88.3 ms at t = 224.287 s. Idle-exit b had four, the longest 71.9 ms at t = 159.633 s. One later tick on idle-exit b, at t = 159.736 s, read Z = 0.748 while the count stayed at 52. The count did not release to 82. The cheaper journal watch did not remove these stalls.

Default b ended at t = 300 s with n = 52. The Gold process ran 300.799 s. Idle-exit b ended at t = 300 s with n = 53. The Gold process ran 300.850 s.

Link counts, logged only: default b, before 64,627 replays and 18,591 `AER:` lines, after 17,286 replays with rollover 15 and 20,627 `AER:` lines; idle-exit b, before 17,390 replays and 20,774 `AER:` lines, after 31,782 replays and 22,761 `AER:` lines. Both runs stayed at gen 3 x16.

Across the first two pairs, continuous mean Z sat at 1.4656 to 1.4681 on every hold. Idle-exit did not beat default idle on mean Z. In-band share was higher on idle-exit a and lower on idle-exit b.

## Step 7: third hold pair

The third pair ran from 20:23:56 to 20:34:41, default idle then idle-exit. Both holds printed `pulse_local=1` and `ctrl_cache=1`. The idle-exit hold printed `[IDLE] exit on`. Both admitted, reached t = 300 s, and printed `Stopped cleanly`. No silence release to 82. No stop rule fired. MPS was not running.

| Hold | `rate_ref` | Continuous mean | In 0.08 band | Count | Rate | Spawns | Spawn median / max | Longest tick | `live_count` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| default c | 45,719,364 | 1.4636 | 62.8% | 54.69 (50–61) | 31,321,307 | 0 | — | 118,086 µs | — |
| idle-exit c | 45,400,716 | 1.4732 | 75.9% | 54.30 (49–62) | 30,881,329 | 2,339 | 28 / 239 µs | 146,924 µs | 54 |

Default c moved the SM count 7,274 times in the scored window, with 8 silence hold-and-resume pairs. Idle-exit c moved it 4,558 times, with 41 silence pairs. `integral_on_rail` was 0. `plant=0`. Empty windows were 0. No `[SPAWN] stuck` line printed. Counted throughput was 32.84 TFLOP/s on default c and 32.38 TFLOP/s on idle-exit c. `n_ff` was 59.2 and 58.7.

Neither hold is clean by the Pass 49 rule. Default c had four CSV gaps over 20 ms: 55.2 ms at t = 96.815 s, 118.1 ms at t = 164.389 s, 60.8 ms at t = 195.726 s, and 95.3 ms at t = 289.278 s. Idle-exit c had six: 46.7 ms at t = 32.367 s, 92.8 ms at t = 94.707 s, 146.9 ms at t = 94.876 s, 22.4 ms at t = 219.813 s, 69.3 ms at t = 251.108 s, and 65.6 ms at t = 282.237 s. On each gap the count stayed at the held SM count. Z dipped, then the loop continued. The count did not release to 82.

Default c ended at t = 300 s with n = 54. The Gold process ran 300.854 s. Idle-exit c ended at t = 300 s with n = 54. The Gold process ran 300.793 s. Neither hold released to 82 before `Stopped cleanly`.

Link counts, logged only: default c, before 32,178 replays with rollover 16 and 23,352 `AER:` lines, after 50,602 replays with rollover 19 and 25,411 `AER:` lines; idle-exit c, before 50,913 replays with rollover 19 and 25,575 `AER:` lines, after 1,397 replays with rollover 20 and 27,548 `AER:` lines. The pre-run sample before default c read gen 2 x16. Both runs finished at gen 3 x16.

Across the six holds, continuous mean Z was 1.4665, 1.4667, and 1.4636 on default idle, and 1.4681, 1.4656, and 1.4732 on idle-exit. In-band share was 68.4%, 71.4%, and 62.8% on default idle, and 75.9%, 68.8%, and 75.9% on idle-exit. Idle-exit was closer to 1.5 on two of the three pairs, and higher in band on two of the three pairs. Every hold had at least one control-tick stall over 20 ms.

## Step 8: load steps

Four `loadstep 90 1.2 30 60` runs at Z = 1.5 ran from 20:37:16 to 20:45:58. Two used default idle. Two used `GPUTRONIC_IDLE_EXIT=1`. All four printed `pulse_local=1` and `ctrl_cache=1`. The idle-exit runs printed `[IDLE] exit on`. Gain, slew, and unwind env vars were unset. All four admitted, and all four printed `Stopped cleanly`. No silence release to 82. No stop rule fired. MPS was not running. Schedule time is the 10 ms CSV. The first plateau is 8–30 s. The 1.2 plateau is 32–60 s. The return plateau is 62–90 s. "Stay" is the time after the step when the trailing mean entered the 0.08 band and was still inside at the end of that step window.

| Run | Plant | `rate_ref` | n_ff | sms_per_u | Trailing 1 s stay, up / down | Trailing 100 ms stay, up / down | Peak Z | Trough Z |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- |
| default a | 42.3 M | 42,309,544 | 54.3 | 29.8 | 0.830 s / 1.520 s | 29.070 s / 23.990 s | 1.8162 at 58.440 s | 1.3064 at 60.030 s |
| default b | 42.9 M | 42,917,288 | 55.1 | 42.2 | 0.190 s / 0.990 s | 8.790 s / 26.400 s | 1.7270 at 31.160 s | 0.6458 at 60.190 s |
| idle-exit a | 46.7 M | 46,673,772 | 55.6 | 29.8 | 3.750 s / 1.110 s | 29.790 s / 1.230 s | 1.8950 at 30.100 s | 1.3038 at 60.070 s |
| idle-exit b | 46.8 M | 46,844,944 | 59.8 | 29.4 | 0.180 s / 1.340 s | 4.500 s / 25.380 s | 1.8042 at 30.060 s | 1.2692 at 60.060 s |

| Run | Plateau | Continuous mean | In 0.08 band | Count | SM moves | Max step | Rate | Counted TFLOP/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| default a | 1.0, 8–30 s | 1.4652 | 70.8% | 50.20 (44–52) | 367 | 2 | 28,949,852 pulses/s | 30.36 |
| default a | 1.2, 32–60 s | 1.5010 | 79.6% | 59.93 (58–65) | 483 | 1 | 28,246,483 pulses/s | 35.52 |
| default a | 1.0, 62–90 s | 1.4641 | 65.4% | 50.61 (50–53) | 605 | 2 | 28,948,487 pulses/s | 30.35 |
| default b | 1.0, 8–30 s | 1.4714 | 68.5% | 51.31 (50–57) | 448 | 2 | 29,215,171 pulses/s | 30.63 |
| default b | 1.2, 32–60 s | 1.4847 | 83.2% | 60.93 (59–63) | 441 | 2 | 28,953,860 pulses/s | 36.41 |
| default b | 1.0, 62–90 s | 1.4682 | 68.2% | 51.34 (50–56) | 454 | 2 | 29,281,953 pulses/s | 30.70 |
| idle-exit a | 1.0, 8–30 s | 1.4799 | 78.8% | 54.38 (51–59) | 446 | 2 | 31,605,367 pulses/s | 33.14 |
| idle-exit a | 1.2, 32–60 s | 1.4968 | 82.4% | 65.40 (60–67) | 417 | 2 | 31,248,803 pulses/s | 39.29 |
| idle-exit a | 1.0, 62–90 s | 1.4781 | 80.2% | 54.43 (53–58) | 581 | 2 | 31,624,085 pulses/s | 33.16 |
| idle-exit b | 1.0, 8–30 s | 1.4701 | 73.3% | 55.62 (54–62) | 350 | 2 | 31,916,235 pulses/s | 33.47 |
| idle-exit b | 1.2, 32–60 s | 1.4943 | 85.4% | 65.58 (63–67) | 348 | 1 | 31,399,340 pulses/s | 39.48 |
| idle-exit b | 1.0, 62–90 s | 1.4636 | 70.7% | 55.48 (54–58) | 534 | 1 | 32,054,432 pulses/s | 33.61 |

The 10 ms samples sometimes moved by 2 SMs, because two 4 ms slew steps fit in 10 ms. On the tick CSV after 8 s, every scored step was 1 SM. Counted TFLOP/s uses 1,048,576 FLOPs per pulse at scale 1.0 and 1,257,472 at scale 1.2.

Step-down detail after t = 60:

| Run | drop-5 | drop-10 | 60.5–65.0 mean Z | Integral at t = 60 | Count at t = 60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| default a | 60 ms | 2,830 ms | 1.4483 | −0.09900 | 60 |
| default b | 40 ms | 190 ms | 1.4630 | −0.02970 | 61 |
| idle-exit a | 70 ms | 900 ms | 1.4626 | −0.15129 | 65 |
| idle-exit b | 50 ms | 220 ms | 1.4504 | −0.08768 | 67 |

Each run had at least one control-tick stall over 20 ms, so none is clean by the Pass 49 rule. Default a stalled 85.3 ms at tick t = 32.300 s, just before the load rose, and Z fell to 0.515. Default b stalled 72.6 ms at tick t = 63.112 s, just after the load fell, and Z fell to 0.646. That 0.6458 trough is the stall recovery. Outside that stall, the lowest Z on the return was 1.2829 at 60.040 s. Idle-exit a stalled 77.6 ms at tick t = 31.420 s and 53.7 ms at tick t = 62.636 s. Idle-exit b stalled 87.7 ms at tick t = 33.068 s, and Z fell to 0.691. On each stall the count stayed at the held SM count. No run released to 82. `plant=0`. `integral_on_rail=0`. Empty windows were 0. No `[SPAWN] stuck` line printed.

Default a printed no silence pair. Default b printed 4. Idle-exit a printed 3, with 889 spawns, median 29 µs, max 179 µs, and `live_count` 56. Idle-exit b printed 2, with 765 spawns, median 30 µs, max 312 µs, and `live_count` 54. The Gold process ran 93.374 s, 93.841 s, 93.973 s, and 94.025 s.

The two default runs landed on the 42–43 million plant. The two idle-exit runs landed on the 46.7–46.8 million plant. Z comparisons hold. Absolute pulse rates and counted TFLOP/s are not compared across those two plant groups.

Pass 47's compiled load-a on this driver, on the 42.5 million plant, had 1 s stay 1.000 s up and 1.000 s down, and plateau means 1.4739, 1.4921, and 1.4685. Tonight's default a stayed near those plateau means. Its 1 s down stay was 1.520 s, and drop-10 took 2.830 s. Pass 47's compiled load-b, on the 46.8 million plant, had 1 s stay 3.103 s up and 1.217 s down, and plateau means 1.4788, 1.5050, and 1.4783. Tonight's idle-exit b, on the same plant group, recovered the up stay in 0.180 s and the down stay in 1.340 s. Idle-exit a took 3.750 s to recover the up stay. The 100 ms stays left the band again on three of the four runs.

Link counts, logged only: default a, before 4,647 replays with rollover 20 and 28,367 `AER:` lines, after 11,439 replays and 29,032 `AER:` lines; default b, before 11,883 replays and 29,232 `AER:` lines, after 17,797 replays with rollover 21 and 29,924 `AER:` lines; idle-exit a, before 17,918 replays and 30,099 `AER:` lines, after 23,174 replays and 30,804 `AER:` lines; idle-exit b, before 23,301 replays and 30,985 `AER:` lines, after 28,307 replays and 31,692 `AER:` lines. The pre-run samples before default b and idle-exit b read gen 2 x16. Every load step finished at gen 3 x16.

## Step 10: verdicts

These verdicts are from the RTX 5080 runs on this resume. The gate number is the CHECK mean.

The batched defaults pass all three gates. Compiled-default Gold CHECK was 1.444, Transfer 1.498, and Episode 1.474. Continuous means against the 1.5 request were Gold 1.494, Transfer 1.482, and Episode 1.492. The same three checks with both switches `=0` also passed.

The light Gold check admits with idle-exit. CHECK was 1.440, continuous mean 1.477, admission 1, and dyno R² 0.9995. The flat-body diagnostic then moved the rate from 279.8 million pulses/s at 82 SMs to 15.0 million at 4 SMs.

Idle-exit does not beat default idle on every matched 300 s hold. Mean Z was closer to 1.5 on idle-exit a and idle-exit c, and slightly farther on idle-exit b. In-band share was higher on idle-exit a and idle-exit c, and lower on idle-exit b. Across the three pairs, mean Z averaged 1.4656 on default idle and 1.4690 on idle-exit. In-band share averaged 67.5% and 73.5%. Every hold in both modes had a control-tick stall over 20 ms. Last night's matching holds stayed under 9 ms.

Pass 51 should not promote idle-exit from this measurement. The light-check admission failure from Pass 49 did not repeat. The matched holds are not a clear win, and the stalls are on both idle modes.

Under the gen 3 resume order, correctable replay and `AER:` counts are logged only. They do not mark a run link-affected. No run on this resume dropped. No GPU `Xid`, GSP heartbeat loss, `ERR!`, fatal or uncorrectable AER, or `CmpltTO` appeared. Several idle samples before a run read gen 2 x16, and those runs finished at gen 3 x16.

At 20:48 the driver still matched at 595.112.13. The card was at 42 °C, gen 3 x16, display Enabled. No `gputronic` process was running. MPS was not running. `main` stays at `fa58944`. Idle-exit and the plant return switch stay test switches. This branch is not merged.
