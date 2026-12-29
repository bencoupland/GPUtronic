# Compiled opposing-sign integral unwind k = 3, 2026-12-29

Branch `test-results/2026-12-29_promote-unwind` at `3c3fb45`, started from `test-results/2026-12-28_confirm-unwind` at `8e40667`. The compiled-law measurement is `763cb1b`. Worktree `/tmp/gputronic-promote-unwind`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-29_promote-unwind/`. The card is an RTX 5080, built with CUDA 12.8, `sm_120`. The morning campaign ran on driver 595.112.07. After a reboot, the matched-driver recheck ran on driver 595.112.13. The card stayed on the riser. Every logger sample stayed on PCIe gen 3 x16. No run was stopped for temperature. The morning campaign logger ran from 38 °C to 64 °C, with a peak of 217.81 W. The recheck logger ran from 48 °C to 57 °C, with a peak of 75.23 W. No logger sample raised a power or thermal slowdown. The display was On at the start of the campaign and Enabled at the start of the recheck. This pass did not blank the display. Xorg and cinnamon were still attached after the campaign. This branch is not merged to `main`.

The forty-sixth pass asked to make ungated opposing-sign unwind at `k = 3` the compiled default, keep `GPUTRONIC_I_UNWIND=<k>` as a one-run override, make `0` or `1` turn the unwind off, remove the error gate, keep the Pass 45 GAP line, and confirm the compiled defaults on the RTX 5080. Compiled Kp, Ki, and Kd stayed 1.0, 1.5, and 0. The hard deadband stayed 0.08. The integral fraction stayed 0.20, 16.40 SMs of 82. The rate window stayed 8 ms. The slew stayed ±1 SM / 4 ms. The launch stayed 82 blocks, floor 2.

`make host-check` printed `host-check PASS`. That line is the CPU law test. Every other number below is from the RTX 5080 unless a line says it is modelled.

The plant switches were `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, and `GPUTRONIC_WORK_LOAD=1`. The scored command is `loadstep 90 1.2 30 60` at `GPUTRONIC_TARGET_Z=1.5`. Schedule time is the 10 ms CSV. The tick CSV starts about 3.00 s before schedule t = 0. Continuous Z is `z_hat` on every control tick. The 0.08 band is `|z_hat - 1.5| <= 0.08`. "Stay" is the time after the step when the trailing mean entered the band and was still inside at the end of that step window. A run is clean when it has no silence release and no pulse gap longer than 20 ms.

## What the compiled law does

Unset now sets `i_unwind` to `GPUTRONIC_LAW_I_UNWIND`, which is 3. When error and integral have opposite signs, the integral increment is scaled by 3. A same-sign step stays at 1. A scaled step that would cross zero is clamped to zero when the unscaled step would have stayed on the same side. `GPUTRONIC_I_UNWIND=<k>` still overrides that scale for one run when `1 < k < 20`. `GPUTRONIC_I_UNWIND=0` or `1` turns the unwind off and restores the unscaled `cb64501` integral step. The Pass 45 gate `GPUTRONIC_I_UNWIND_ERR` is gone.

The GAP line still prints `silence=` as the highest silence state reached in the run, and `silence_now=` as the state at stop.

Unset printed `[I] i_unwind=3.0000`. `GPUTRONIC_I_UNWIND=0` printed `[I] i_unwind=0.0000`. The host tests cover the compiled k = 3 opposing-sign step, a same-sign unscaled step, explicit 0 and 1 unscaled steps, and the zero-crossing clamp.

The Gold, Transfer, and Episode result files in `results/` are the matched-driver recheck with the unwind env var unset. The morning campaign checks stay in the tables below and in the campaign logs. The later recheck `GPUTRONIC_I_UNWIND=0` Gold check is in the recheck logs.

## Compiled defaults with the env vars unset

The campaign ran from 02:51:35 to 03:01:57 local time. Every scored compiled-default run printed:

```
[LAW] ... Kp=1.000 Ki=1.5000 Kd=0.0000 deadband=0.080
[SHAPE] smooth_db=0 slew_sms=1 slew_ms=4.000 integral=raw-e
[I] i_unwind=3.0000
[RATE] window 8000 us
```

No scored run printed a `[GAIN]` line. The integral clamp printed 16.40 SMs of 82. The unwind-off load step and the unwind-off Gold check printed `[I] i_unwind=0.0000`.

## Load steps

All three scored load steps admitted and stayed clean. `integral_on_rail` was 0. `plant=0`. Empty windows were 0. The longest pulse gap was 8225 µs on load-a, 7562 µs on load-b, and 8454 µs on load-off. Load-a printed 4 silence hold-and-resume pairs. Load-b printed 4. Load-off printed 1. None released to 82. Every scored plateau step was ±1 SM.

The three runs stayed on one plant. `rate_ref` was 46,557,588 on load-a, 46,441,200 on load-b, and 46,707,396 on load-off.

| Run | `rate_ref` | n_ff | sms_per_u | Trailing 1 s stay, up / down | Trailing 100 ms stay, up / down | Peak Z | Trough Z | `sm_moves` |
|---|---|---|---|---|---|---|---|---|
| load-a, compiled k = 3 | 46,557,588 | 55.8 | 33.4 | 1.736 s / 1.054 s | 4.002 s / 19.538 s | 1.9054 at 49 ms | 1.2848 at 64 ms | 2,328 |
| load-b, compiled k = 3 | 46,441,200 | 55.6 | 34.3 | 1.972 s / 1.000 s | 15.964 s / 1.275 s | 1.8755 at 42 ms | 1.2525 at 51 ms | 2,274 |
| load-off, `I_UNWIND=0` | 46,707,396 | 56.6 | 32.0 | 1.462 s / 2.670 s | 2.437 s / 7.308 s | 1.7845 at 477 ms | 1.2732 at 53 ms | 2,389 |

Load-a's 100 ms down stay of 19.538 s is a later excursion. The trailing 100 ms mean last left the band 19.538 s after t = 60. The 1 s stay on that same run was 1.054 s.

The first plateau is 8–30 s. The 1.2 plateau is 32–60 s. The return plateau is 62–90 s.

| Run | Plateau | Continuous mean | In 0.08 band | Count | SM moves | Max step | Rate | Counted TFLOP/s |
|---|---|---|---|---|---|---|---|---|
| load-a | 1.0, 8–30 s | 1.4825 | 70.4% | 55.04 (53–58) | 624 | 1 | 31,480,681 pulses/s | 33.01 |
| load-a | 1.2, 32–60 s | 1.5014 | 78.9% | 65.73 (61–68) | 542 | 1 | 31,076,359 pulses/s | 39.08 |
| load-a | 1.0, 62–90 s | 1.4833 | 70.9% | 55.22 (53–59) | 787 | 1 | 31,463,566 pulses/s | 32.99 |
| load-b | 1.0, 8–30 s | 1.4830 | 72.3% | 54.97 (53–57) | 607 | 1 | 31,386,573 pulses/s | 32.91 |
| load-b | 1.2, 32–60 s | 1.4999 | 80.0% | 65.47 (62–68) | 559 | 1 | 31,026,670 pulses/s | 39.02 |
| load-b | 1.0, 62–90 s | 1.4825 | 73.0% | 55.04 (53–58) | 735 | 1 | 31,397,057 pulses/s | 32.92 |
| load-off | 1.0, 8–30 s | 1.4769 | 70.4% | 55.61 (54–58) | 579 | 1 | 31,692,479 pulses/s | 33.23 |
| load-off | 1.2, 32–60 s | 1.4957 | 76.9% | 66.07 (62–70) | 671 | 1 | 31,294,476 pulses/s | 39.35 |
| load-off | 1.0, 62–90 s | 1.4696 | 64.4% | 55.84 (54–59) | 777 | 1 | 31,851,163 pulses/s | 33.40 |

Step-down detail after t = 60:

| Run | drop-5 | drop-10 | `|i|` cross 0.10 / 0.05 / 0.02 / 0 | 60.5–65.0 mean Z | Return mean Z / in band | Integral at t = 60 |
|---|---|---|---|---|---|---|
| load-a | 49 ms | 179 ms | 0.607 s / 1.542 s / 4.319 s / 7.754 s | 1.4722 | 1.4833 / 70.9% | −0.1510 |
| load-b | 40 ms | 136 ms | 0.333 s / 1.386 s / 4.162 s / 7.620 s | 1.4760 | 1.4825 / 73.0% | −0.1382 |
| load-off | 65 ms | 6.053 s | 2.335 s / 5.390 s / 12.716 s / never | 1.4253 | 1.4696 / 64.4% | −0.1781 |

On the compiled defaults the pulse rate rose on the first load-driven SM drop. Load-a went from 29.77 M to 35.28 M pulses/s around that drop. Load-b went from 32.35 M to 36.32 M. Block-shedding lag is not the delay.

At the load-a trough, Ki 1.5 times the integral is −0.2070. P was +0.2150. The sum is +0.0080. At the load-b trough the sum is +0.0592. At the unwind-off trough, Ki 1.5 times the integral is −0.2613. P was +0.2161. The sum is −0.0451. With the unwind off, leftover negative integral from the 1.2 plateau was still larger than the downward proportional term.

The compiled defaults kept the Pass 45 step-down repair. Both clean repeats brought the 1 s down stay to 1.054 s and 1.000 s. Drop-10 took 179 ms and 136 ms. From 60.5 s to 65.0 s, mean Z was 1.4722 and 1.4760. The return plateaus sat at 1.4833 and 1.4825. The same-session unwind-off run brought the crawl back: 1 s down stay 2.670 s, drop-10 6.053 s, 60.5–65.0 s mean Z 1.4253, and 60.2% of those 10 ms samples below 1.42.

Pass 45's same-plant `cb64501` baseline had a 1 s down stay of 3.251 s and drop-10 of 3.058 s. Tonight's unwind-off run is the same-session compiled-law baseline with the new off switch. It is slower on drop-10 than that Pass 45 baseline, and it still shows the leftover-integral crawl that the compiled k = 3 runs do not.

## Flat hold

One 90 s full-pipe hold at Z = 1.5, compiled defaults. The scored window is 8 s to 90 s. `rate_ref` was 46,645,900. n_ff was 55.5. sms_per_u was 32.7. admit=1. `integral_on_rail=0`. `plant=0`. Empty windows 0. Longest pulse gap 6588 µs. Three silence hold-and-resume pairs, no release. The GAP line finished `silence=1 silence_now=0`.

| Hold | Continuous mean | Std | In 0.08 band | Count | SM moves | Max step | Rate | Counted TFLOP/s |
|---|---|---|---|---|---|---|---|---|
| compiled defaults | 1.4831 | 0.0730 | 71.9% | 55.30 (53–58) | 2,332 | 1 | 31,525,305 pulses/s | 33.06 |

Z ran from 1.38673 to 1.75496. The printed STATS mean Z was 1.4828, count 53..58, `sm_moves` 2,476. Pass 45's env-switched k = 3 hold sat at 1.4705, 73.6% in band, with 1,347 tick moves. Tonight's compiled hold kept every step at ±1 SM and sat near the same mean. The quieter Pass 45 move count did not repeat. The hold was run once.

## Checks

The checks command Z = 1.5. Gain, slew, and unwind env vars were unset, except the back-to-back Gold check, which set `GPUTRONIC_I_UNWIND=0`. The gate number is the CHECK mean. `z_cont` is the continuous mean. In-band share is the share of the last `n_cont` ticks inside the 0.08 band.

| Check | Result | CHECK mean | Continuous mean | In 0.08 band | Closed rate |
|---|---|---|---|---|---|
| Gold, compiled k = 3 | PASS | 1.455 | 1.463 | 76.4% | 409,994.6 pulses/s |
| Gold, `I_UNWIND=0` | PASS | 1.518 | 1.472 | 75.8% | 413,538.1 pulses/s |
| Transfer, compiled k = 3 | PASS | 1.468 | 1.462 | 77.1% | 186,292.7 pulses/s, 6.1044 GFLOP/s |
| Episode, compiled k = 3 | PASS | 1.521 | 1.459 | 66.4% | 449,531.1 pulses/s, 14.7302 GFLOP/s |

Compiled Gold free-run was 605,618.3 pulses/s. The unwind-off Gold free-run was 597,011.3 pulses/s. Transfer free-run was 271,359.0 pulses/s, 8.8919 GFLOP/s. Episode free-run was 664,293.1 pulses/s, 21.7676 GFLOP/s. Compiled Gold dyno R² was 0.9945. Unwind-off Gold dyno R² was 0.9951. Transfer R² was 0.9946. Episode R² was 0.8516. All four checks finished with `plant=0`, empty windows 0, `integral_on_rail=0`, and no silence line. Gold side count matched the mapped pulses, `gap=0`. Longest pulse gap was 7013 µs on compiled Gold, 2372 µs on unwind-off Gold, 1739 µs on Transfer, and 1439 µs on Episode. Every scored check step was ±1 SM.

Against the 1.5 request, the continuous means were Gold 1.463, Transfer 1.462, and Episode 1.459.

## Gold CHECK mean

The back-to-back Gold CHECK mean moved from 1.518 with the unwind off to 1.455 on the compiled default. The continuous means on those same two checks were 1.472 and 1.463, with 75.8% and 76.4% in band. The compiled check was not a looser hold.

The Gold CHECK mean is the average of 16 samples of `z_hat`, one at each 1 Hz print from t = 5 s through t = 20 s. Those compiled samples were 1.614, 1.512, 1.499, 1.466, 1.456, 1.518, 1.406, 1.433, 1.425, 1.431, 1.409, 1.421, 1.408, 1.420, 1.431, and 1.424. From t = 11 s through t = 20 s they sat between 1.406 and 1.433. Over that same stretch the continuous 1 s means stayed between 1.4539 and 1.4676. The unwind-off samples were 1.431, 1.457, 1.455, 1.448, 1.562, 1.607, 1.583, 1.594, 1.632, 1.560, 1.559, 1.534, 1.512, 1.453, 1.436, and 1.472. From t = 9 s through t = 17 s they sat between 1.512 and 1.632. Over that stretch the continuous 1 s means stayed between 1.4675 and 1.4804.

The continuous window printed as `z_cont` starts at 5.596 s on the compiled check and 5.543 s on the unwind-off check, and both run through about 23.6 s. The compiled continuous mean on that window is 1.463. The unwind-off continuous mean is 1.472. The 0.063 CHECK gap is the 1 Hz prints landing on opposite sides of those holds. I do not read the CHECK shift as a real change in the Gold hold. Pass 45's back-to-back pair had the same shape: CHECK 1.514 unset and 1.450 at k = 3, continuous 1.477 and 1.473.

This session's light-check in-band shares sat near 66–77%, close to the 2026-12-26 compiled-default campaign and below Pass 45's 97–99%. The compiled Gold check and the unwind-off Gold check matched each other at 76.4% and 75.8%, so that share is a session difference, not an unwind difference.

## Matched-driver recheck

After the reboot, `nvidia-smi` reported driver 595.112.13 for both the loaded module and the userspace library. The same binary was rebuilt in the restored worktree. `make host-check` printed `host-check PASS`. The three checks, plus the back-to-back Gold check with `GPUTRONIC_I_UNWIND=0`, were rerun from 15:16:25 to 15:19:48 local time. Gain, slew, and unwind env vars were unset, except that unwind-off Gold check. The 83 °C stop could read the temperature on every run. The load steps and the 90 s hold were not rerun. Those full-pipe numbers stay the morning campaign on driver 595.112.07.

Every recheck run printed the same compiled banner as the morning campaign. Unset printed `[I] i_unwind=3.0000`. The unwind-off Gold check printed `[I] i_unwind=0.0000`. No recheck run printed a `[GAIN]` line. The integral clamp printed 16.40 SMs of 82.

| Check | Result | CHECK mean | Continuous mean | In 0.08 band | Closed rate |
|---|---|---|---|---|---|
| Gold, compiled k = 3 | PASS | 1.476 | 1.481 | 80.8% | 328,339.9 pulses/s |
| Gold, `I_UNWIND=0` | PASS | 1.490 | 1.496 | 79.1% | 362,125.1 pulses/s |
| Transfer, compiled k = 3 | PASS | 1.491 | 1.481 | 78.4% | 154,461.8 pulses/s, 5.0614 GFLOP/s |
| Episode, compiled k = 3 | PASS | 1.448 | 1.485 | 69.7% | 404,332.0 pulses/s, 13.2492 GFLOP/s |

Compiled Gold free-run was 482,277.0 pulses/s. The unwind-off Gold free-run was 547,543.4 pulses/s. Transfer free-run was 229,166.1 pulses/s, 7.5093 GFLOP/s. Episode free-run was 598,121.9 pulses/s, 19.5993 GFLOP/s. Compiled Gold dyno R² was 0.9947. Unwind-off Gold dyno R² was 0.9950. Transfer R² was 0.9942. Episode R² was 0.8788. All four checks finished with `plant=0`, empty windows 0, and `integral_on_rail=0`. Gold side count matched the mapped pulses, `gap=0`. Longest pulse gap was 6230 µs on compiled Gold, 5945 µs on unwind-off Gold, 6443 µs on Transfer, and 8047 µs on Episode. Every scored check step was ±1 SM. Compiled Gold printed one silence hold-and-resume pair at a 2 ms gap and kept the count at 51. The GAP line finished `silence=1 silence_now=0`. The other three checks printed no silence line.

Against the 1.5 request, the continuous means were Gold 1.481, Transfer 1.481, and Episode 1.485.

The morning free-run rates were higher: compiled Gold 605,618.3 pulses/s, Transfer 271,359.0 pulses/s, and Episode 664,293.1 pulses/s. The closed-loop Z comparison still holds, because Z is formed from each run's own `rate_ref`. The absolute pulse rates are not the same plant as the morning checks.

On this recheck the back-to-back Gold CHECK means were 1.476 compiled and 1.490 with the unwind off. The continuous means were 1.481 and 1.496, with 80.8% and 79.1% in band. The morning 0.063 CHECK gap did not repeat. The compiled samples from t = 5 s through t = 20 s were 1.521, 1.513, 1.508, 1.501, 1.546, 1.497, 1.470, 1.407, 1.453, 1.421, 1.478, 1.462, 1.446, 1.488, 1.473, and 1.445. Over that stretch the continuous 1 s means stayed between 1.4647 and 1.4911. The unwind-off samples were 1.441, 1.478, 1.574, 1.580, 1.546, 1.439, 1.477, 1.536, 1.445, 1.487, 1.521, 1.459, 1.477, 1.463, 1.449, and 1.467. Over that stretch the continuous 1 s means stayed between 1.4869 and 1.5146. The continuous window printed as `z_cont` starts at 5.624 s on the compiled check and 5.526 s on the unwind-off check, and both run through 23.608 s.

| Recheck | Power | Die | SM clock |
|---|---|---|---|
| Gold check, compiled | 72.7 W (53.1–73.5) | 48–52 °C | 2,880–2,895 MHz |
| Gold check, `I_UNWIND=0` | 73.6 W (70.3–74.1) | 51–53 °C | 2,887–2,895 MHz |
| Transfer check | 74.3 W (69.9–74.7) | 53–56 °C | 2,887 MHz |
| Episode check | 74.7 W (65.7–75.2) | 55–57 °C | 2,887 MHz |

When the recheck logger stopped, the card was idle at 50 °C. The display stayed Enabled.

## Power, clocks, silence, and plant change

| Run | Power | Die | SM clock |
|---|---|---|---|
| load-a | 189.3 W (122.8–215.6) | 49–62 °C | 2,835–2,895 MHz |
| load-b | 189.8 W (94.3–217.3) | 50–64 °C | 2,835–2,895 MHz |
| load-off | 190.8 W (116.2–217.8) | 51–64 °C | 2,835–2,887 MHz |
| hold, compiled | 185.9 W (119.8–217.8) | 51–64 °C | 2,835–2,887 MHz |
| Gold check, compiled | 69.7 W (68.5–84.4) | 46–51 °C | 2,895 MHz |
| Gold check, `I_UNWIND=0` | 67.8 W (63.3–68.6) | 43–46 °C | 2,895 MHz |
| Transfer check | 66.9 W (58.6–67.8) | 41–43 °C | 2,895–2,910 MHz |
| Episode check | 66.5 W (58.6–67.3) | 39–41 °C | 2,902–2,910 MHz |

When the logger stopped, the card was idle at 39 °C.

After the compiled Gold check, new `nvidia-smi` processes began failing with `Driver/library version mismatch`, NVML library 595.112. The loaded kernel module was still 595.112.07. Ubuntu had unpacked the 595.112.13 userspace packages and had not finished configuring them. The campaign logger had started before that mismatch, so it kept sampling through the unwind-off Gold check, Transfer, and Episode. Those three runs finished with gate PASS. The 83 °C stop in the campaign script could not read a temperature on those three light checks. The surviving logger recorded 39–46 °C on them. CUDA still initialized after the campaign. This pass did not reboot the machine and did not finish the driver package install.

Silence hold-and-resume pairs: load-a 4, load-b 4, load-off 1, hold 3. No scored run released to 82. No scored run printed `[PLANT]`. Every scored run printed `plant=0` and `integral_on_rail=0`. Empty windows were 0.

## What this says

The compiled defaults are active with the unwind env var unset. Unset prints `i_unwind=3.0000`. `GPUTRONIC_I_UNWIND=0` restores the unscaled integral step.

On two clean compiled load steps, the 1 s down stay was 1.054 s and 1.000 s. Drop-10 stayed under 0.2 s. The return plateaus sat at 1.4833 and 1.4825. The same-session unwind-off load step put the crawl back: 1 s down stay 2.670 s, drop-10 6.053 s, and 60.5–65.0 s mean Z 1.4253. Every scored step stayed ±1 SM. Those load steps and the 90 s hold were measured on driver 595.112.07 and were not rerun after the driver update.

The compiled hold sat at mean Z 1.4831, 71.9% in band, ±1 SM. The three compiled checks passed on the morning campaign. Continuous means against 1.5 were Gold 1.463, Transfer 1.462, and Episode 1.459. The morning Transfer and Episode checks, and the morning unwind-off Gold check, ran after `nvidia-smi` had lost the temperature reading. They passed, and the surviving logger recorded 39–46 °C.

The matched-driver recheck on 595.112.13 passed the same four checks. Continuous means against 1.5 were Gold 1.481, Transfer 1.481, and Episode 1.485. The free-run rates were lower than the morning checks. The gates still passed, and the continuous holds sat closer to 1.5.

On the morning campaign the Gold CHECK mean moved from 1.518 with the unwind off to 1.455 on the compiled default. The continuous means stayed 1.472 and 1.463, and the 1 Hz samples show why the sparse means split. That CHECK gap is sampling. On the recheck the CHECK means were 1.490 and 1.476, and the continuous means were 1.496 and 1.481. The large morning CHECK gap did not repeat. Neither pair is a reason to keep k = 3 off the compiled law.

This branch is ready for review to land on `main`. `main` stays at `cb64501`. This branch is not merged.
