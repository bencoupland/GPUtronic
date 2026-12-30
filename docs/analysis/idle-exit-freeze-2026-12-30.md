# Idle-exit freeze and a neighbour leaving, 2026-12-30

Branch `test-results/2026-12-30_idle-exit-freeze` at `cdfd4cf`, started from `main` at `15e10b7`. Worktree `/tmp/gputronic-idle-exit-freeze`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-30_idle-exit-freeze/`. The card is an RTX 5080, built with CUDA 12.8, `sm_120`. The campaign ran on driver 595.112.13. At the freeze start, the first campaign start, the resumed campaign start, the campaign end, and the extra return-hold start and end, `nvidia-smi` and `/proc/driver/nvidia/version` both reported 595.112.13. The card stayed on the riser. No run was stopped for temperature. The freeze logger ran from 43 °C to 58 °C, with a peak of 201 W. The first campaign logger covered the light checks only, from 42 °C to 53 °C, with a peak of 71 W. The resumed campaign logger ran from 45 °C to 65 °C, with a peak of 218.00 W. Busy samples above 150 W averaged 167.4 W. Busy SM clock median was 2,880 MHz. This pass did not update or reinstall the driver. This branch is not merged to `main`.

The forty-ninth pass asked to make `IDLE_EXIT` impossible to freeze, prove it on long holds, and make the controller come back after a neighbour leaves. Compiled defaults stayed Kp 1.0, Ki 1.5, Kd 0, hard deadband 0.08, integral fraction 0.20, 16.40 SMs of 82, 8 ms window, slew ±1 SM / 4 ms, opposing-sign unwind k = 3, launch 82, floor 2. New behaviour stayed behind test switches. Gain, slew, and unwind env vars stayed unset. Unset printed `[I] i_unwind=3.0000`.

`make host-check` printed `host-check PASS`. That line is the CPU law test. Every other number below is from the RTX 5080 unless a line says it is modelled.

The full-pipe plant switches were `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, and `GPUTRONIC_WORK_LOAD=1`. Closed-loop holds used `run <sec> 1.5` at `GPUTRONIC_TARGET_Z=1.5`. Continuous Z is `z_hat` on every control tick. The 0.08 band is `|z_hat - 1.5| <= 0.08`. "Stay" is the time after the step when the trailing mean entered the band and was still inside at the end of that step window. A run is clean when it has no silence release and no pulse gap longer than 20 ms. A long hold also counts as clean only if the control loop never stalls over 20 ms. Every GPU run, including the neighbour, went through `scripts/gpu_guard.sh`. MPS started with `nvidia-cuda-mps-control -d`, pipe `/tmp/gputronic-idle-exit-mps`, and stopped with `echo quit | nvidia-cuda-mps-control`.

The freeze reproduction ran from 01:26 to 01:28 local time. The first campaign started at 01:44:57 and stopped at the light `IDLE_EXIT` Gold check, because that script treated a failed check as fatal. The required holds had not started. The campaign resumed at 02:00:19, recorded a failed check, and finished at 03:00:23. The extra no-neighbour hold with the plant switch on ran from 03:23:10 to 03:24:41. MPS started and stopped cleanly as this user. No MPS process remained after either stop. No `[GUARD]` stop printed.

## What changed

The freeze was measured before any code change. On unmodified `main` at `15e10b7`, a full-pipe `IDLE_EXIT` hold under MPS froze the control thread on the 57th spawn. The stack is in the next section.

The fix keeps compiled defaults unchanged. With `GPUTRONIC_IDLE_EXIT=1`:

- 128 non-blocking spawn streams are created once at start, before the persistent kernel. A stream is reused only after `cudaStreamQuery` says the previous refill has returned. The run does not call `cudaStreamCreate`.
- A spawner thread owns the refill launches. The control thread posts the wanted count and reads `live_count`. The PI tick does not wait on a launch.
- If a spawn has not returned in 50 ms, the control thread prints `[SPAWN] stuck` with the base, the count, the wait, and the live count, then continues.

`GPUTRONIC_PLANT_RETURN=1` is the return check the directive leaned toward. After a plant recalibration, if Z stays off the request in the same direction for 1.0 s while the integral is on the rail, the controller recalibrates again even when the miss is inside the 0.40 band. The return band is 0.08. The check stays off until a prior recalibration. Unset leaves the collapse rule and the 0.40 Z rule unchanged. The other candidate, never recalibrating on a neighbour, was not built. Arrival recalibration is what held Z while the neighbour ran. The miss is failing to recalibrate when the neighbour leaves and Z sits inside the 0.40 band.

Host-law cases cover the return switch off, the need for a prior change, the need for the rail, a hold near the request, a short miss, the stranded 1.17 case, silence, and a direction reset. `README.md` and the function frame name both switches. Those two switch tables match.

Transfer and Episode set `launch_selftest_kernel = 0`. The idle-exit path is applied only when Gold launches its own self-test kernel, so `GPUTRONIC_IDLE_EXIT=1` did not change those two plants.

## Freeze cause

The freeze was reproduced on unmodified `main` under MPS, full-pipe `IDLE_EXIT`, `run 90 1.5`, no neighbour. The first run printed `rate_ref` 41,486,160. The last healthy spawn was count 56. Then `[SPAWN] base=54 n=1 us=82783545 count=57 ok`. The replacement landed on SM 0. `live_count` was 55.

The control-thread stack was captured on a second run of the same binary, built with `-g`. At 01:37:34 the last spawn was count 56, and TEL had frozen at t = 7 s, Z_hat 1.487, n = 55. gdb stopped the control thread inside libcuda:

```
#17 cuStreamCreate () from /lib/x86_64-linux-gnu/libcuda.so.1
#19 cudaStreamCreateWithFlags ()
#20 gold_spawn_holes (want=54) at src/gputronic_gold.cu:1255
#21 gold_service_width at src/gputronic_gold.cu:1316
#22 control_thread at src/gputronic_gold.cu:1837
```

The command was 54. The 57th spawn had not printed yet. After the run was allowed to finish, that spawn returned: `[SPAWN] base=53 n=1 us=88373168 count=57 ok`. The replacement landed on SM 0. `live_count` was 54. TEL from t = 8 s through t = 90 s kept showing Z_hat 1.585, rate 25,890,382, n = 54, while the pulse count kept rising. The 1 Hz TEL line is printed from the main thread.

The control thread created a new CUDA stream on every idle-exit spawn and did not return until `cudaStreamCreateWithFlags` returned. On this driver, the 57th such create blocked inside `cuStreamCreate` while the persistent Gold grids were still running. The PI tick called `gold_service_width`, so the whole control loop stopped.

This is not the directive's hardware-queue guess. The stuck call is stream creation, before the replacement kernel is launched. Spawn 57 is the 57th refill launch, not SM 57. The same count appeared on Pass 48. The 64-wave cap is not the stop. The last healthy spawn was count 56, and unmodified `main` increments `n_waves` only after `cudaStreamCreateWithFlags` returns, so 56 streams had already been created. The cap checks `n_waves >= 64` before the create. A 300 s hold can need more than 64 historical spawns, so the fix pre-creates a reusable pool and never creates a stream during the run.

## Smoke after the fix

One 25 s full-pipe `IDLE_EXIT` hold under MPS finished. Spawn 57 returned in 44 µs. The run printed 244 spawns. TEL kept moving. Longest tick was 6,079 µs. Longest pulse gap was 6,812 µs. `admit=1`. `rate_ref` was 41,862,616. `live_count` was 55. No `[SPAWN] stuck` line printed.

## Long IDLE_EXIT holds

Nine 300 s holds at Z = 1.5, no neighbour. Two without MPS, five under MPS, and two under MPS with `CUDA_DEVICE_MAX_CONNECTIONS=32`. Every hold admitted, finished with rc = 0, printed no `[SPAWN] stuck` line, and kept the longest control tick under 9 ms. Spawn 57 returned in 23 µs to 41 µs. The scored window is 8 s to 300 s. Hold CSV `time_s` matches TEL t and starts at kernel launch.

| Hold | `rate_ref` | Continuous mean | In 0.08 band | Count | Rate | Spawns | Spawn median / max | Longest tick | `live_count` |
|---|---|---|---|---|---|---|---|---|---|
| no MPS a | 42,493,588 | 1.4688 | 63.7% | 50.71 (49–62) | 28,986,873 | 3,694 | 26 / 528 µs | 7,166 µs | 51 |
| no MPS b | 46,644,080 | 1.4859 | 74.3% | 54.98 (52–62) | 31,456,665 | 3,946 | 26 / 907 µs | 8,292 µs | 54 |
| MPS a | 46,695,852 | 1.4829 | 74.7% | 54.54 (52–60) | 31,554,139 | 3,811 | 25 / 344 µs | 6,647 µs | 54 |
| MPS b | 46,824,780 | 1.4862 | 82.1% | 55.22 (53–61) | 31,556,464 | 2,747 | 23 / 251 µs | 7,859 µs | 54 |
| MPS c | 46,989,192 | 1.4794 | 83.4% | 54.81 (53–58) | 31,808,961 | 2,572 | 26 / 208 µs | 7,038 µs | 54 |
| MPS d | 46,945,740 | 1.4848 | 83.8% | 55.22 (53–60) | 31,665,755 | 2,459 | 27 / 190 µs | 7,507 µs | 54 |
| MPS e | 46,794,860 | 1.4804 | 83.1% | 54.62 (53–57) | 31,657,832 | 2,651 | 26 / 217 µs | 7,757 µs | 55 |
| MPS, 32 connections a | 46,614,784 | 1.4838 | 84.4% | 54.95 (53–60) | 31,461,748 | 2,363 | 34 / 843 µs | 6,411 µs | 54 |
| MPS, 32 connections b | 47,039,328 | 1.4797 | 85.1% | 54.72 (53–57) | 31,834,214 | 2,254 | 29 / 372 µs | 8,347 µs | 56 |

Counted throughput on the 46–47 million holds was about 33.0–33.4 TFLOP/s. No-MPS a landed on the 42.5 million plant and ran at 30.39 TFLOP/s. `n_ff` sat at 55.3–56.1. `integral_on_rail` was 0. `plant=0`. Empty windows were 0. No hold released to 82. Silence hold-and-resume pairs were 11, 54, 8, 23, 10, 15, 8, 14, and 2. Longest pulse gaps were 7,423, 8,480, 6,919, 8,653, 7,274, 7,740, 7,962, 6,704, and 8,347 µs.

The spawn counts are thousands because closed-loop chatter refills holes. Healthy spawn times stayed tens to hundreds of microseconds. The longest spawn on these holds was 907 µs.

The no-MPS holds were noisier than the later MPS holds. The connections arm sat at 84.4% and 85.1% in band. That arm is a measurement. It is not the freeze fix. The freeze was already gone on the holds that left `CUDA_DEVICE_MAX_CONNECTIONS` unset.

Pass 48's 20 s `IDLE_EXIT` holds sat at 97.6–98.9% in band. These 300 s holds sat at 63.7–85.1%. The window is longer, and the 20 s figure is not this hold.

Every one of these holds is clean by the written rule: no silence release, no pulse gap over 20 ms, and no control-tick stall over 20 ms.

## Load steps

Two `loadstep 90 1.2 30 60` runs at Z = 1.5, full-pipe `IDLE_EXIT`, under MPS. Both admitted. `plant=0`. `integral_on_rail=0`. No `[SPAWN] stuck` line. Schedule time is the 10 ms CSV. The tick CSV after 8 s had max step 1 on both runs. The 10 ms samples sometimes moved by 2, because two 4 ms slew steps fit in 10 ms.

| Run | Plant | `rate_ref` | n_ff | sms_per_u | Trailing 1 s stay, up / down | Trailing 100 ms stay, up / down | Peak Z | Trough Z |
|---|---|---|---|---|---|---|---|---|
| load-a | 46.9 M | 46,939,780 | 56.3 | 31.8 | 9.490 s / 1.200 s | 10.380 s / 17.980 s | 1.8030 at 30.090 s | 1.2613 at 60.050 s |
| load-b | 46.9 M | 46,907,320 | 55.9 | 33.1 | 1.750 s / 1.070 s | 6.690 s / 0.930 s | 1.7964 at 30.060 s | 1.2693 at 60.070 s |

The first plateau is 8–30 s. The 1.2 plateau is 32–60 s. The return plateau is 62–90 s.

| Run | Plateau | Continuous mean | In 0.08 band | Count | SM moves | Max step | Rate | Counted TFLOP/s |
|---|---|---|---|---|---|---|---|---|
| load-a | 1.0, 8–30 s | 1.4801 | 83.7% | 54.81 (53–58) | 369 | 2 | 31,759,170 pulses/s | 33.30 |
| load-a | 1.2, 32–60 s | 1.5402 | 74.6% | 69.25 (61–72) | 563 | 1 | 30,528,143 pulses/s | 38.39 |
| load-a | 1.0, 62–90 s | 1.4817 | 83.6% | 57.42 (53–62) | 421 | 2 | 31,719,057 pulses/s | 33.26 |
| load-b | 1.0, 8–30 s | 1.4805 | 82.5% | 54.68 (53–57) | 416 | 2 | 31,736,450 pulses/s | 33.28 |
| load-b | 1.2, 32–60 s | 1.5047 | 83.8% | 65.59 (61–68) | 378 | 1 | 31,227,500 pulses/s | 39.27 |
| load-b | 1.0, 62–90 s | 1.4794 | 82.8% | 54.70 (53–57) | 524 | 2 | 31,757,546 pulses/s | 33.30 |

Step-down detail after t = 60:

| Run | drop-5 | drop-10 | 60.5–65.0 mean Z | Integral at t = 60 | Count at t = 60 |
|---|---|---|---|---|---|
| load-a | 80 ms | 640 ms | 1.4546 | −0.25407 | 71 |
| load-b | 70 ms | 490 ms | 1.4653 | −0.15585 | 66 |

Load-a's 1 s up stay of 9.490 s and 100 ms down stay of 17.980 s are the weak load-step numbers. Load-b recovered faster. Both runs stayed clean by the written rule. Longest pulse gaps were 6,684 µs and 6,539 µs. Each run printed 3 silence hold-and-resume pairs and no release. Spawns were 800 and 808. `live_count` was 55 on both.

Pass 47's compiled load-b on this driver had 1 s stay 3.103 s up and 1.217 s down. Tonight's `IDLE_EXIT` load-b stayed inside that down-stay range and recovered the up stay sooner. Load-a did not.

## Neighbour disturbance

Four 90 s holds under MPS. The 84-block neighbour ran from 30 s to 60 s. The first plateau is 8–30 s. The neighbour plateau is 32–60 s. The return plateau is 62–90 s. Neighbour plateau rate is the neighbour CSV from 2,000 ms to 28,000 ms. None of these runs froze. None printed `[SPAWN] stuck`. None printed `reason=return`.

The Pass 48 reading of the stuck default run still matches that earlier log. After the neighbour left, Z sat near 1.17, `|1.17 - 1.5| = 0.33` stayed inside the 0.40 band, the integral was on the rail, and the count sat near 32. Tonight's default plant-off run did not recreate that stranded state.

### IDLE_EXIT, plant switch off

`rate_ref` started at 46,804,304. The neighbour came in at 30 s. `[PLANT] reason=collapse` fired, with `rate_ema` 7,295,152 and Z 6.417. Gold recalibrated to 7,345,350. Then `reason=z` fired at Z 3.075 and Gold recalibrated to 3,607,083.8. After the neighbour left, `reason=z` fired at Z 0.916 and Gold recalibrated to 46,791,016. `plant=3`. Spawns 953. `live_count` 56. Longest tick 6,347 µs. Longest pulse gap 6,503 µs. `integral_on_rail=0`.

| Plateau | Continuous mean | In 0.08 band | Count | Rate | Neighbour |
|---|---|---|---|---|---|
| 8–30 s | 1.4813 | 82.0% | 54.60 (53–57) | 31,646,410 | — |
| 32–60 s | 1.6979 | 51.1% | 48.36 (2–82) | 2,566,820 | 183,828.6 on 55 SMs |
| 62–90 s | 1.4431 | 75.1% | 54.51 (2–82) | 31,592,368 | — |

Trailing 1 s stay after the neighbour came in did not re-enter and stay inside through that window. Trailing 100 ms stay in was 29.771 s. After the neighbour left, the 1 s stay was 5.063 s and the 100 ms stay was 4.270 s. Neighbour total was 186,583.5 on 55 SMs, longest gap 1,965 µs. TEL at t = 90 s was Z 1.422, n = 56. The return plateau recovered. The neighbour window itself did not hold Z near 1.5.

### IDLE_EXIT, plant switch on

The run printed `[PLANT] return on`. `rate_ref` started at 46,830,712. The neighbour came in. `[PLANT] reason=collapse` fired, with `rate_ema` 2,982,755.8 and Z 10.000. Gold recalibrated to 3,116,127.5. After the neighbour left, `reason=z` fired at Z 0.300 and Gold recalibrated to 47,014,992. `plant=2`. Spawns 557. `live_count` 54. Longest tick 7,979 µs. Longest pulse gap 8,184 µs. `integral_on_rail=0`. The return switch did not fire. The existing 0.40 Z rule caught the leave because Z fell to 0.300.

| Plateau | Continuous mean | In 0.08 band | Count | Rate | Neighbour |
|---|---|---|---|---|---|
| 8–30 s | 1.4805 | 82.1% | 54.56 (53–57) | 31,680,930 | — |
| 32–60 s | 1.4617 | 80.4% | 41.07 (2–82) | 2,092,604 | 173,917.5 on 55 SMs |
| 62–90 s | 1.4441 | 76.7% | 54.76 (2–82) | 31,809,141 | — |

Trailing 1 s stay was 28.984 s in and 5.042 s out. Trailing 100 ms stay was 28.307 s in and 4.259 s out. Neighbour total was 173,937.4 on 55 SMs, longest gap 1,259 µs. TEL at t = 90 s was Z 1.415, n = 54.

### Default idle, plant switch off

This is the requested reproduction of the Z 1.17 stuck case. It did not reproduce. `rate_ref` started at 46,890,492. `[PLANT] reason=collapse` fired, with `rate_ema` 4,418,475 and Z 10.001. Gold recalibrated to 4,266,865.5. After the neighbour left, `reason=z` fired at Z 0.344 and Gold recalibrated to 46,832,680. `plant=2`. `integral_on_rail=0`. Longest tick 6,042 µs. Longest pulse gap 6,228 µs.

Pass 48 had arrived with `reason=z` to 21,480,474 and stayed near 1.17 after the leave. Tonight the collapse went to 4.27 million, so after the leave Z fell to 0.344 and the existing 0.40 rule fired.

| Plateau | Continuous mean | In 0.08 band | Count | Rate | Neighbour |
|---|---|---|---|---|---|
| 8–30 s | 1.4771 | 80.2% | 55.42 (53–58) | 31,796,577 | — |
| 32–60 s | 1.4388 | 64.1% | 45.61 (2–82) | 2,880,292 | 165,433.2 on 82 SMs |
| 62–90 s | 1.4406 | 73.9% | 55.06 (2–82) | 31,716,455 | — |

Trailing 1 s stay was 6.752 s in and 5.050 s out. Trailing 100 ms stay was 26.786 s in and 4.255 s out. Neighbour total was 165,563.1 on 82 SMs, longest gap 250,711 µs. That 250 ms neighbour gap is on the neighbour, not on Gold. TEL at t = 90 s was Z 1.426, n = 56. The return plateau recovered. The compiled default still did not hold a clean 90 s through the neighbour, and the neighbour stayed on 82 SMs.

### Default idle, plant switch on

The run printed `[PLANT] return on`. `rate_ref` started at 46,610,384. `[PLANT] reason=z` fired, with `rate_ema` 18,257,150 and Z 2.553. Gold recalibrated to 20,087,934, close to Pass 48's 21.5 million. After the neighbour left, `reason=z` fired at Z 0.925 and Gold recalibrated to 46,586,240. `|0.925 - 1.5| = 0.575`, which is outside the 0.40 band, so the existing Z rule fired. The return switch was not needed. `plant=2`. `integral_on_rail=0`. Longest tick 5,815 µs. Longest pulse gap 6,194 µs.

| Plateau | Continuous mean | In 0.08 band | Count | Rate | Neighbour |
|---|---|---|---|---|---|
| 8–30 s | 1.4781 | 74.5% | 55.24 (53–59) | 31,593,515 | — |
| 32–60 s | 1.4500 | 45.2% | 54.86 (2–82) | 13,550,651 | 180,727.4 on 82 SMs |
| 62–90 s | 1.4437 | 70.3% | 55.09 (2–82) | 31,543,058 | — |

Trailing 1 s stay was 5.066 s in and 5.083 s out. Trailing 100 ms stay was 25.283 s in and 4.302 s out. Neighbour total was 180,815.8 on 82 SMs, longest gap 1,724 µs. TEL at t = 90 s was Z 1.478, n = 57.

| Run | Plateau | Continuous mean | In 0.08 band | Count | Rate | Neighbour |
|---|---|---|---|---|---|---|
| EXIT, plant off | 8–30 s | 1.4813 | 82.0% | 54.60 (53–57) | 31,646,410 | — |
| EXIT, plant off | 32–60 s | 1.6979 | 51.1% | 48.36 (2–82) | 2,566,820 | 183,828.6 on 55 SMs |
| EXIT, plant off | 62–90 s | 1.4431 | 75.1% | 54.51 (2–82) | 31,592,368 | — |
| EXIT, plant on | 8–30 s | 1.4805 | 82.1% | 54.56 (53–57) | 31,680,930 | — |
| EXIT, plant on | 32–60 s | 1.4617 | 80.4% | 41.07 (2–82) | 2,092,604 | 173,917.5 on 55 SMs |
| EXIT, plant on | 62–90 s | 1.4441 | 76.7% | 54.76 (2–82) | 31,809,141 | — |
| default, plant off | 8–30 s | 1.4771 | 80.2% | 55.42 (53–58) | 31,796,577 | — |
| default, plant off | 32–60 s | 1.4388 | 64.1% | 45.61 (2–82) | 2,880,292 | 165,433.2 on 82 SMs |
| default, plant off | 62–90 s | 1.4406 | 73.9% | 55.06 (2–82) | 31,716,455 | — |
| default, plant on | 8–30 s | 1.4781 | 74.5% | 55.24 (53–59) | 31,593,515 | — |
| default, plant on | 32–60 s | 1.4500 | 45.2% | 54.86 (2–82) | 13,550,651 | 180,727.4 on 82 SMs |
| default, plant on | 62–90 s | 1.4437 | 70.3% | 55.09 (2–82) | 31,543,058 | — |

All four return plateaus came back near Z 1.44. None of them needed `reason=return`.

## Plant switch on a no-neighbour hold

The plant switch never fired on the neighbour runs, so one extra 90 s hold asked whether the switch hurts a healthy hold. Full-pipe `IDLE_EXIT`, `GPUTRONIC_PLANT_RETURN=1`, under MPS, no neighbour. The run printed `[PLANT] return on`. `rate_ref` was 48,957,208. `n_ff` was 55.2. `sms_per_u` was 32.2. `admit=1`. The scored window is 8 s to 90 s.

Continuous mean Z was 1.4592, 98.1% in band, count 54.92 (54–59), rate 33,561,160 pulses/s, 35.19 TFLOP/s. Spawns were 97. Spawn median was 39 µs, max 205 µs. Spawn 57 returned in 31 µs. Longest tick was 7,530 µs. Longest pulse gap was 7,530 µs. `live_count` was 56. `plant=0`. `integral_on_rail=0`. No `[SPAWN] stuck` line. No `reason=return` line. STATS `sm_moves` was 191.

This hold landed on the 49 million plant and sat tighter than the 300 s holds on the 46–47 million plant. The switch did not recalibrate a healthy hold. That is one 90 s run, not a 300 s repeat.

## Checks

The checks used no neighbour and no MPS. Gain, slew, and unwind env vars were unset. The gate number is the CHECK mean. `z_cont` is the continuous mean. The check CSVs were overwritten by the later checks, so in-band share is not reported here.

Compiled defaults, final binary:

| Check | Result | CHECK mean | Continuous mean | Closed rate |
|---|---|---|---|---|
| Gold | PASS | 1.451 | 1.469 | 385,026.3 pulses/s |
| Transfer | PASS | 1.477 | 1.493 | 165,209.1 pulses/s, 5.4136 GFLOP/s |
| Episode | PASS | 1.539 | 1.475 | 428,987.3 pulses/s, 14.0571 GFLOP/s |

Gold free-run was 559,971.0 pulses/s. Transfer free-run was 254,662.2 pulses/s, 8.3448 GFLOP/s. Episode free-run was 629,545.9 pulses/s, 20.6290 GFLOP/s. Gold dyno R² was 0.9947. Transfer R² was 0.9966. Episode R² was 0.8932. Episode dyno admission refused the first table, and the Episode gate still passed. The closed loop admitted. Gold longest pulse gap was 6,269 µs. Against the 1.5 request, the continuous means were Gold 1.469, Transfer 1.493, and Episode 1.475.

The same three checks with `GPUTRONIC_IDLE_EXIT=1`:

| Check | Result | CHECK mean | Continuous mean | Closed rate |
|---|---|---|---|---|
| Gold | FAIL | 1.016 | 1.042 | 575,177.1 pulses/s |
| Transfer | PASS | 1.428 | 1.457 | 174,107.2 pulses/s, 5.7051 GFLOP/s |
| Episode | PASS | 1.514 | 1.488 | 432,730.0 pulses/s, 14.1797 GFLOP/s |

The Gold `IDLE_EXIT` check used the default light kernel, 64 threads. The dyno table was flat: n = 82 rate 604,741.7 through n = 4 rate 570,616.3. R² was 0.3550. `plant_ok=NO`. Calibration rates were n = 61 607,080.6, n = 41 608,848.0, n = 20 608,092.9, n = 2 598,584.2. Admission refused. The closed loop held the launch at n = 82. Free-run was 600,520.9 pulses/s. Closed rate was 575,177.1 pulses/s. The gate printed `dyno=FAIL closedloop=FAIL`. The same failure happened on unmodified `main`. It is not caused by the spawn-thread change.

A diagnostic light `IDLE_EXIT` run printed live count matching the command from 82 down to 4, while the rate stayed near 510,000 pulses/s. Dyno R² was 0.0181. Admission refused. Unmodified `main` light `IDLE_EXIT` also refused, R² 0.0900. The compiled default light check, with `IDLE_EXIT` off, scales because idle blocks stay and stop pulsing. With `IDLE_EXIT`, the live slot count follows the lowered command, so blocks do exit, but the light-kernel pulse rate stays near the full-launch rate.

The slope returned only when both `GPUTRONIC_PULSE_LOCAL=1` and `GPUTRONIC_CTRL_CACHE=1` were set on that light body. That diagnostic admitted, `rate_ref` 268,975,136.0, n = 2 rate 7,417,804.6, R² 0.9988. A second diagnostic with the live-count print still on also admitted, `rate_ref` 271,566,400.0, R² 0.9987. The full-pipe `IDLE_EXIT` dyno admitted, R² 0.9995. The required long holds already set those two switches, so they admitted. The required light check unsets them, so the Gold `IDLE_EXIT` light check failed.

Transfer and Episode with `GPUTRONIC_IDLE_EXIT=1` passed. Those binaries do not launch the Gold self-test kernel, and neither log printed `[IDLE] exit on`. Transfer free-run was 246,665.9 pulses/s, 8.0827 GFLOP/s. Episode free-run was 644,893.1 pulses/s, 21.1319 GFLOP/s. Transfer R² was 0.9897. Episode R² was 0.8757.

The Gold, Transfer, and Episode result files in `results/` were rewritten by these checks and are not part of this branch.

## Display

At the campaign start and at the campaign end, `nvidia-smi` showed Disp.A On. Xorg and cinnamon were attached. After the extra return hold, `nvidia-smi` showed Disp.A Off. Xorg and cinnamon stayed attached. This pass did not blank the display. Pass 48 treated Disp.A going Off afterwards as normal OS screen sleep.

## What this says

The freeze is gone on these runs. Nine 300 s holds, two load steps, four neighbour runs, and the extra return hold all finished. None froze. None printed `[SPAWN] stuck`. Every longest control tick stayed under 9 ms. Spawn 57 returned in tens of microseconds.

The cause was the control thread blocking in `cuStreamCreate` on the 57th idle-exit spawn. The directive's shared hardware-queue guess was not what the stack showed. More connections did not have to be the fix, and the connections arm is only a measured hold.

`IDLE_EXIT` should not become the compiled default next pass. The light Gold check fails with `IDLE_EXIT` on, on this binary and on unmodified `main`. Admission refuses the flat light table, and the closed loop stays at the launch. The 300 s full-pipe holds also sat at 63.7–85.1% in band. The freeze fix can stay behind the test switch. Promoting `IDLE_EXIT` would make `./build/gputronic_gold check` fail.

The plant switch has not earned promotion. Host tests show the return check fires on the stranded 1.17 case and stays idle until a prior recalibration. On hardware, `reason=return` never printed. The Pass 48 Z 1.17 stuck case did not reproduce. Tonight's default plant-off run collapsed further, then the existing 0.40 rule fired when Z fell to 0.344. The extra no-neighbour hold with the switch on did not recalibrate and held 98.1% in band on the 49 million plant. That shows the switch did not hurt that one hold. It does not show that the switch fixes a stuck reference, because the stuck reference did not appear.

The neighbour runs did finish this time. Under MPS, `IDLE_EXIT` left the neighbour on 55 SMs. Default idle left the neighbour on 82 SMs. All four return plateaus recovered after a recalibration. The `IDLE_EXIT` plant-off neighbour window sat at mean Z 1.6979, 51.1% in band, after two recalibrations during the neighbour. That run came back. It did not hold Z while the neighbour ran.

## Looking ahead

Pass 50 should not promote `IDLE_EXIT` on this result. The light Gold check has to admit, and a long hold has to be judged on its own window. The plant switch can stay a test switch until a run actually strands Z inside the 0.40 band and the return check brings it back.

Without MPS, Pass 48 already found that a separate process time-slices the card, so freeing SMs does not give another process the SM. A same-process second stream would be a different measurement. If the later question is leftover SMs on a normal desktop, that same-process case is the one that can still change occupancy. It was not asked here, and it was not run.

## Pushback

The freeze guess was the shared hardware queue. The stack showed `cuStreamCreate`. The fix follows that stack: streams created at start, launches off the control thread, and a 50 ms watchdog. The plant switch is the return check, because the miss is the leave, not the arrival. The light `IDLE_EXIT` Gold check failed, and that failure is part of the result.

This branch is ready for review. `main` stays at `15e10b7`. This branch is not merged.
