# Compiled Kp 1.0, Ki 1.5, and 1 SM / 4 ms slew, 2026-12-26

Branch `test-results/2026-12-26_promote-slew-defaults` at `2b866b0`, started from `main` at `4fe0421`. Worktree `/tmp/gputronic-promote-slew`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-26_promote-slew-defaults/`. The card is an RTX 5080, driver 595.112.07, built with CUDA 12.8, `sm_120`. The card stayed on the riser. Busy samples stayed on PCIe gen 3 x16. The link dropped to gen 2 only after the campaign, the first idle sample at 22:40:44 with utilization 28%. No run was stopped for temperature. The campaign logger ran from 39 °C to 63 °C, with a peak of 216.43 W. No logger sample raised a power or thermal slowdown. The display was Enabled before the campaign and after it. This pass did not blank the display. This branch is not merged to `main`.

The forty-second pass asked to make Kp 1.0, Ki 1.5, Kd 0, and the unfrozen ±1 SM / 4 ms slew the compiled defaults, then verify them on the RTX 5080 with `GPUTRONIC_KP`, `GPUTRONIC_KI`, `GPUTRONIC_KD`, `GPUTRONIC_SLEW_SMS`, and `GPUTRONIC_SLEW_MS` unset. The hard deadband stayed 0.08. The integral fraction stayed 0.20, 16.40 SMs of 82. The rate window stayed 8 ms. The launch stayed 82 blocks, floor 2. The smooth deadband stayed off. `GPUTRONIC_SLEW_SMS=0` or `GPUTRONIC_SLEW_MS=0` turns the limiter off.

`make host-check` printed `host-check PASS`.

## Compiled defaults with the env vars unset

The campaign ran from 22:32:40 to 22:40:35 local time. Every scored run printed:

```
[LAW] ... Kp=1.000 Ki=1.5000 Kd=0.0000 deadband=0.080
[SHAPE] smooth_db=0 slew_sms=1 slew_ms=4.000 integral=raw-e
[RATE] window 8000 us
```

No scored run printed a `[GAIN]` line. The integral clamp printed 16.40 SMs of 82.

A short smoke with `GPUTRONIC_SLEW_SMS=0` printed `slew_sms=0 slew_ms=0.000`, and the count moved from 39 to 82. A later smoke with `GPUTRONIC_SLEW_MS=0` and `GPUTRONIC_SLEW_SMS` unset printed the same off line. On that run the largest SM step was 54, and the count ranged from 2 to 82.

After the campaign, one Gold check with those env vars unset and one Gold check with `GPUTRONIC_KP=1.0`, `GPUTRONIC_KI=1.5`, `GPUTRONIC_KD=0`, `GPUTRONIC_SLEW_SMS=1`, and `GPUTRONIC_SLEW_MS=4` both passed. Continuous in-band share was 80.0% unset and 80.5% with the overrides. Both kept every scored step at ±1 SM. The compiled path and the override path matched on that pair.

## Load steps

The plant switches were `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, and `GPUTRONIC_WORK_LOAD=1`. The scored command is `loadstep 90 1.2 30 60` at `GPUTRONIC_TARGET_Z=1.5`. Schedule time is the 10 ms CSV. The tick CSV starts about 3.00 s before schedule t = 0. Continuous Z is `z_hat` on every control tick. The 0.08 band is `|z_hat - 1.5| <= 0.08`. "Stay" is the time after the step when the trailing mean entered the band and was still inside at the end of that step window.

Both runs admitted. `integral_on_rail` was 0. `plant=0`. Empty windows were 0. The longest pulse gap was 7081 µs on load-a and 7905 µs on load-b. Load-a printed 8 silence hold-and-resume pairs. Load-b printed 3. None released to 82.

| Run | `rate_ref` | n_ff | sms_per_u | Trailing 1 s stay, up / down | Trailing 100 ms stay, up / down | Peak Z | Trough Z |
|---|---|---|---|---|---|---|---|
| load-a | 46,470,408 | 56.9 | 35.7 | 1.000 s / 2.391 s | 4.928 s / 27.906 s | 1.8926 at 47 ms | 1.2587 at 50 ms |
| load-b | 46,636,408 | 56.7 | 31.4 | 2.805 s / 2.644 s | 2.770 s / 7.183 s | 1.8870 at 1.816 s | 1.2464 at 68 ms |

On load-a the step up left the band at 28.5 ms and a tick re-entered at 101 ms. The last second of the 1.2 plateau was mean Z 1.4865, 70.1% in band, 66.41 SMs. The last second of the return plateau was 1.4704, 64.6% in band. On load-b the step up left at 32.3 ms and a tick re-entered at 128 ms. The last second of the 1.2 plateau was 1.4834, 69.0% in band, 66.60 SMs. The last second of the return plateau was 1.4747, 69.0% in band.

The first plateau is 8–30 s. The 1.2 plateau is 32–60 s. The return plateau is 62–90 s.

| Run | Plateau | Continuous mean | In 0.08 band | Count | SM moves | Max step | Rate | Counted TFLOP/s |
|---|---|---|---|---|---|---|---|---|
| load-a | 1.0, 8–30 s | 1.4769 | 65.2% | 55.21 (54–58) | 668 | 1 | 31,548,494 pulses/s | 33.08 |
| load-a | 1.2, 32–60 s | 1.4940 | 73.3% | 65.82 (63–69) | 772 | 1 | 31,187,051 pulses/s | 39.22 |
| load-a | 1.0, 62–90 s | 1.4731 | 60.4% | 55.38 (54–59) | 895 | 1 | 31,631,937 pulses/s | 33.17 |
| load-b | 1.0, 8–30 s | 1.4767 | 64.7% | 55.45 (54–58) | 601 | 1 | 31,664,851 pulses/s | 33.20 |
| load-b | 1.2, 32–60 s | 1.4993 | 75.4% | 66.10 (62–69) | 681 | 1 | 31,187,880 pulses/s | 39.22 |
| load-b | 1.0, 62–90 s | 1.4723 | 62.0% | 55.74 (54–60) | 829 | 1 | 31,759,496 pulses/s | 33.30 |

Every scored plateau step was ±1 SM. The 1.2 plateau means sat at 1.4940 and 1.4993. This morning's env-switched pair on `f0f1c36` held that plateau at 83.7% and 83.9% in band, with trailing 1 s stays of 1.00–2.21 s up and 2.26–2.88 s down. Tonight's trailing 1 s stays stayed in that same 1.0–2.8 s range. The in-band share did not. The load-a step down also left the trailing 100 ms mean outside the band until 27.9 s.

## Flat hold

One 90 s full-pipe hold at Z = 1.5. The scored window is 8 s to 90 s. `rate_ref` was 46,104,616. n_ff was 55.3. sms_per_u was 29.7. admit=1. `integral_on_rail=0`. `plant=0`. Empty windows 0. Longest pulse gap 7622 µs. Three silence hold-and-resume pairs, no release.

| Hold | Continuous mean | Std | In 0.08 band | Count | SM moves | Max step | Rate | Counted TFLOP/s |
|---|---|---|---|---|---|---|---|---|
| compiled defaults | 1.4778 | 0.0785 | 67.4% | 54.80 (53–58) | 2,291 | 1 | 31,281,585 pulses/s | 32.80 |

Z ran from 1.38291 to 1.77498. The printed STATS mean Z was 1.4781, count 53..58. This morning's env-switched 8 ms hold sat at 81.3% in band, std 0.0592, with 1,410 moves. Tonight's hold kept every step at ±1 SM and did not keep that quieter share. The hold was run once.

## Checks

The checks command Z = 1.5. Gain and slew env vars were unset. The gate number is the CHECK mean. `z_cont` is the continuous mean. In-band share is the share of the last `n_cont` ticks inside the 0.08 band.

| Check | Result | CHECK mean | Continuous mean | In 0.08 band | Closed rate |
|---|---|---|---|---|---|
| Gold | PASS | 1.519 | 1.473 | 71.4% | 367,682 pulses/s |
| Transfer | PASS | 1.438 | 1.474 | 70.9% | 176,703 pulses/s, 5.790 GFLOP/s |
| Episode | PASS | 1.438 | 1.478 | 69.2% | 448,078 pulses/s, 14.683 GFLOP/s |

Gold free-run was 529,919 pulses/s. Transfer free-run was 253,192 pulses/s, 8.297 GFLOP/s. Episode free-run was 647,497 pulses/s, 21.217 GFLOP/s. Gold dyno R² was 0.9948. Transfer R² was 0.9946. Episode R² was 0.8758. All three finished with `plant=0`, empty windows 0, `integral_on_rail=0`, and no `[SILENCE]` line. Gold side count matched the mapped pulses, `gap=0`. Longest pulse gap was 5977 µs on Gold, 7812 µs on Transfer, and 6332 µs on Episode.

This morning's env-switched checks sat at 93.4%, 92.0%, and 86.3% in band. Tonight's campaign checks passed and sat near 70%.

The Gold report files in `results/` are a later compiled-default Gold check, run at 22:45:48 after the override comparison had overwritten those files. That later check also passed: CHECK 1.508, `z_cont` 1.497, continuous mean 1.4968, 89.9% in band, 387 moves, max step 1, free-run 550,266 pulses/s, closed 371,688 pulses/s, dyno R² 0.9928. Transfer and Episode report files are the campaign checks.

## Power, clocks, silence, and plant change

| Run | Power | Die | SM clock |
|---|---|---|---|
| load-a | 189.2 W (142.7–216.2) | 54–62 °C | 2,835–2,887 MHz |
| load-b | 189.5 W (110.8–216.2) | 55–63 °C | 2,835–2,887 MHz |
| flat hold | 184.7 W (91.3–216.4) | 57–63 °C | 2,835–2,887 MHz |
| Gold check, closed loop | 68.3 W (62.7–70.7) | 45–50 °C | 2,895 MHz |
| Transfer check | 66.6 W (63.2–67.5) | 41–45 °C | 2,895–2,910 MHz |
| Episode check | 66.0 W (62.4–66.9) | 39–41 °C | 2,902–2,910 MHz |

The Gold dyno reached 185.8 W and 61 °C. After the campaign the card was idle at 38 °C.

## What this says

The compiled defaults are active with the gain and slew env vars unset. The three checks passed. Both load steps and the flat hold kept every scored step at ±1 SM. The trailing 1 s recovery stayed near 1.0–2.8 s, close to this morning's env-switched pair. The 1.2 plateau means stayed near 1.50.

The quieter in-band share from this morning did not repeat on the campaign. The load-step plateaus sat at 60–75% in band, the hold at 67.4%, and the campaign checks at 69–71%. A later Gold check on the same binary, still with the env vars unset, sat at 89.9% in band. The unset Gold check and the override Gold check matched each other at about 80%. The campaign numbers are the verification run. They are the numbers to review before any landing.

`main` stays at `4fe0421`. This branch is ready for that review. It is not merged.
