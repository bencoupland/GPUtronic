# Step-down settling asymmetry, 2026-12-26

Branch `test-results/2026-12-26_step-down-settling` at `95cec92`, started from `main` at `cb64501`. Worktree `/tmp/gputronic-step-down`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-26_step-down-settling/`. The card is an RTX 5080, driver 595.112.07, built with CUDA 12.8, `sm_120`. The card stayed on the riser. Busy samples stayed on PCIe gen 3 x16. The link dropped to gen 2 only after the campaign, the first idle sample at 07:45:00 with utilization 30%. No run was stopped for temperature. The campaign logger ran from 37 °C to 64 °C, with a peak of 218.29 W. No logger sample raised a power or thermal slowdown. The display was Enabled before the campaign and after it. This pass did not blank the display. This branch is not merged to `main`.

The forty-third pass asked to diagnose why the 1.2 → 1.0 step settles more slowly than the 1.0 → 1.2 step, then test switched fixes without changing the compiled defaults on `main`. Compiled Kp, Ki, and Kd stayed 1.0, 1.5, and 0. The hard deadband stayed 0.08. The integral fraction stayed 0.20, 16.40 SMs of 82. The rate window stayed 8 ms. The slew stayed ±1 SM / 4 ms. The launch stayed 82 blocks, floor 2. The new levers are test switches. Unset keeps the landed law.

`make host-check` printed `host-check PASS`. That line is the CPU law test. Every other number below is from the RTX 5080 unless a line says it is modelled.

The plant switches were `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, and `GPUTRONIC_WORK_LOAD=1`. The scored command is `loadstep 90 1.2 30 60` at `GPUTRONIC_TARGET_Z=1.5`. Schedule time is the 10 ms CSV. The tick CSV starts about 3.00 s before schedule t = 0. Continuous Z is `z_hat` on every control tick. The 0.08 band is `|z_hat - 1.5| <= 0.08`. "Stay" is the time after the step when the trailing mean entered the band and was still inside at the end of that step window.

## Step 1. Why the step down lags

The same-session unmodified `cb64501` run is `diag-base`. `rate_ref` was 43,480,632 pulses/s. n_ff was 57.4. sms_per_u was 31.4. admit=1. `integral_on_rail=0`. `plant=0`. Empty windows 0. Longest pulse gap 7023 µs. Five silence hold-and-resume pairs, no release. The binary printed no `[DOWN]` line.

At t = 60.000 s the count was 61, continuous Z 1.4072, integral −0.1264, rate 30.90 M pulses/s. The last second of the 1.2 plateau had mean Z 1.4899 on 61.93 SMs, integral still −0.126.

Tick timeline after the load fell:

| Time after t = 60 | Count | Continuous Z | Rate | Integral | What moved |
|---|---|---|---|---|---|
| 1.4 ms | 60 | 1.4072 | 30.90 M | −0.1263 | Count already walking; rate unchanged |
| 13.5 ms | 59 | 1.3557 | 32.08 M | −0.1260 | First drop that followed the lighter load; rate rose at once |
| 83.7 ms | 58 | 1.3031 | 33.37 M | −0.1242 | |
| 97.7 ms | 57 | 1.2720 | 34.18 M | −0.1233 | |
| 111.9 ms | 56 | 1.2707 | 34.22 M | −0.1224 | Trough. Five SMs down from 61 |
| 1.00 s | 57 | 1.3367 | 32.53 M | −0.0811 | Still below 1.42 |
| 2.00 s | 55 | 1.3346 | 32.58 M | −0.0424 | |
| 3.00 s | 55 | 1.3882 | 31.65 M | −0.0163 | |
| 4.00 s | 54 | 1.4570 | 29.84 M | +0.0054 | Integral crossed zero |
| 7.46 s | 51 | | | | Ten SMs down from 61 |

The pulse rate rose on the first load-driven SM drop, from 30.90 M to 32.08 M in one 8 ms window. Block-shedding lag is not the delay. The 8 ms window and the 0.70/0.30 mix also moved inside 20 ms. The slew limit of 1 SM / 4 ms would have allowed a 10 SM drop in 40 ms if the command had asked for it.

At the trough, the 10 ms CSV printed P +0.2293 and the integral −0.1222. Ki 1.5 times that integral is −0.1834. The sum is +0.0460, about 1.4 SMs of drop at sms_per_u 31.4. The leftover negative integral from the 1.2 plateau cancelled most of the downward proportional term. The count then crawled: drop-5 took 112 ms, drop-10 took 7.46 s.

From 60.5 s to 65.0 s, continuous mean Z was 1.4158. 21.7% of ticks sat in the 0.08 band. 67.9% sat below 1.42. That stretch is a slow crawl under the band. `|integral|` fell below 0.10 at 0.482 s, below 0.05 at 1.785 s, and below 0.02 at 2.791 s.

The matching step up on the same run left the count at 53. The first rise was 38 ms. Five SMs were added in 116 ms. Peak Z was 1.8975 at 107 ms. From 30.5 s to 35.0 s, mean Z was 1.5405 with 72.1% in band. The trailing 1 s stay was 1.000 s up and 3.210 s down. The trailing 100 ms stay was 27.747 s up and 26.219 s down.

The hyperbolic map is real and smaller than the integral lag. A 1.2× load rise takes Z from 1.5 to 1.8, error −0.30. The inverse fall takes Z from 1.5 to 1.25, error +0.25. The measured peak and trough on `diag-base` were 1.8975 and 1.2707. That 20% smaller error does not explain a 7 s crawl after a 112 ms five-SM drop.

A later unset baseline on the new binary, switches at zero, sat on a faster plant: `rate_ref` 46,111,316, n_ff 55.8, sms_per_u 34.0. Drop-5 took 76 ms. Drop-10 took 5.262 s. Trough Z was 1.2554 at 73 ms. At that trough the 10 ms CSV printed P +0.2445 and Ki × integral −0.2908, sum −0.0463: the leftover integral still asked for more SMs while Z sat at 1.26. From 60.5 s to 65.0 s, mean Z was 1.4223, 24.7% in band, 66.5% below 1.42. `|integral|` fell below 0.10 at 3.134 s and below 0.05 at 6.587 s. Trailing 1 s stay was 1.000 s up and 3.331 s down. Trailing 100 ms stay was 19.055 s up and 21.915 s down.

The 1 s stay of 2.4–3.3 s is the crawl while leftover integral holds the count high. The 100 ms stay of 6–28 s is the same crawl plus tick noise: after the 1 s mean is back, the 100 ms mean still dips under 1.42.

## Step 2. Switched arms

Unset on the new binary printed `[DOWN] kp_down=0.0000 ki_down=0.0000 i_down=0.0000 log_z_err=0`. Compiled Kp, Ki, slew, and the 8 ms window stayed in place. Each arm ran one load step.

Arm A set `GPUTRONIC_KP_DOWN=1.25`. Arm A2 set that plus `GPUTRONIC_KI_DOWN=2.25`. Arm B set `GPUTRONIC_LOG_Z_ERR=1`. Step 1 pointed at leftover integral, so Arm C set `GPUTRONIC_I_DOWN=1.5`. That switch scales the integral increment when Z is below the request. It does not change Kp or Ki. A larger Ki_down was the wrong lever for this trace: while leftover integral is still negative, a larger Ki commands more extra SMs.

The same-session `cb64501` baseline is `diag-base`. The later unset run on the new binary is `base`. Both admitted. Every scored plateau step was ±1 SM.

| Run | `rate_ref` | Trailing 1 s stay, up / down | Trailing 100 ms stay, up / down | Peak Z | Trough Z | `sm_moves` |
|---|---|---|---|---|---|---|
| diag-base, `cb64501` | 43,480,632 | 1.000 s / 3.210 s | 27.747 s / 26.219 s | 1.8975 at 107 ms | 1.2707 at 111 ms | 3,034 |
| base, switches unset | 46,111,316 | 1.000 s / 3.331 s | 19.055 s / 21.915 s | 1.9252 at 52 ms | 1.2554 at 73 ms | 2,528 |
| Arm A, Kp_down 1.25 | 46,240,492 | 1.209 s / 3.057 s | 16.942 s / 29.927 s | 1.9383 at 1.412 s | 1.2573 at 87 ms | 2,731 |
| Arm A2, Kp_down 1.25, Ki_down 2.25 | 45,719,280 | 2.547 s / 2.796 s | 28.932 s / 27.791 s | 1.8728 at 366 ms | 1.2126 at 74 ms | 2,870 |
| Arm B, log-Z | 46,323,536 | 2.535 s / 3.338 s | 28.994 s / 14.094 s | 1.9015 at 87 ms | 1.2065 at 61 ms | 3,134 |
| Arm C, I_down 1.5 | 46,285,052 | 1.940 s / 1.925 s | 29.771 s / 29.798 s | 1.8915 at 131 ms | 1.2625 at 37 ms | 2,845 |

The first plateau is 8–30 s. The 1.2 plateau is 32–60 s. The return plateau is 62–90 s.

| Run | Plateau | Continuous mean | In 0.08 band | Count | SM moves | Max step | Rate | Counted TFLOP/s |
|---|---|---|---|---|---|---|---|---|
| diag-base | 1.0, 8–30 s | 1.4975 | 58.8% | 53.58 (50–59) | 729 | 1 | 29,137,112 pulses/s | 30.55 |
| diag-base | 1.2, 32–60 s | 1.5101 | 64.9% | 61.37 (58–65) | 935 | 1 | 28,922,650 pulses/s | 36.37 |
| diag-base | 1.0, 62–90 s | 1.4794 | 46.2% | 52.29 (50–58) | 964 | 1 | 29,521,521 pulses/s | 30.96 |
| base | 1.0, 8–30 s | 1.4826 | 64.4% | 54.80 (54–57) | 564 | 1 | 31,200,145 pulses/s | 32.72 |
| base | 1.2, 32–60 s | 1.5009 | 71.8% | 65.52 (62–68) | 726 | 1 | 30,825,166 pulses/s | 38.76 |
| base | 1.0, 62–90 s | 1.4752 | 54.7% | 55.28 (54–59) | 871 | 1 | 31,362,857 pulses/s | 32.89 |
| Arm A | 1.0, 8–30 s | 1.4844 | 60.8% | 55.06 (54–58) | 685 | 1 | 31,262,081 pulses/s | 32.78 |
| Arm A | 1.2, 32–60 s | 1.5047 | 71.4% | 65.75 (62–68) | 717 | 1 | 30,837,413 pulses/s | 38.78 |
| Arm A | 1.0, 62–90 s | 1.4769 | 52.5% | 55.52 (54–60) | 915 | 1 | 31,422,779 pulses/s | 32.95 |
| Arm A2 | 1.0, 8–30 s | 1.4789 | 59.4% | 54.45 (53–58) | 699 | 1 | 31,019,858 pulses/s | 32.53 |
| Arm A2 | 1.2, 32–60 s | 1.4983 | 68.1% | 65.21 (61–69) | 806 | 1 | 30,623,386 pulses/s | 38.51 |
| Arm A2 | 1.0, 62–90 s | 1.4785 | 53.8% | 54.89 (53–59) | 935 | 1 | 31,036,458 pulses/s | 32.54 |
| Arm B | 1.0, 8–30 s | 1.4862 | 61.4% | 55.15 (54–58) | 808 | 1 | 31,284,502 pulses/s | 32.80 |
| Arm B | 1.2, 32–60 s | 1.5065 | 69.0% | 65.91 (62–69) | 874 | 1 | 30,864,105 pulses/s | 38.81 |
| Arm B | 1.0, 62–90 s | 1.4781 | 54.0% | 55.56 (54–60) | 1,036 | 1 | 31,456,688 pulses/s | 32.98 |
| Arm C | 1.0, 8–30 s | 1.4924 | 63.4% | 54.97 (53–58) | 709 | 1 | 31,130,365 pulses/s | 32.64 |
| Arm C | 1.2, 32–60 s | 1.5058 | 70.0% | 65.80 (62–70) | 818 | 1 | 30,848,570 pulses/s | 38.79 |
| Arm C | 1.0, 62–90 s | 1.4873 | 61.4% | 55.22 (54–59) | 903 | 1 | 31,235,382 pulses/s | 32.75 |

Arm A did not shorten the down stay. Arm A2 dropped Z to 1.2126 and left both 100 ms stays near 28 s. Arm B dropped ten SMs in 0.878 s and still left the 1 s down stay at 3.338 s. Arm C was the only comparison run whose 1 s down stay, 1.925 s, sat next to its 1 s up stay, 1.940 s. From 60.5 s to 65.0 s that run had mean Z 1.4497, against 1.4214 on `base`. The 100 ms stays stayed near 30 s.

## Step 3. Winner regression

Arm C was the first-look winner, so the regression used `GPUTRONIC_I_DOWN=1.5`. The two load steps, the 90 s hold, and the three checks all printed that switch. The same-session unmodified baseline remains `diag-base`.

| Run | `rate_ref` | n_ff | sms_per_u | Trailing 1 s stay, up / down | Trailing 100 ms stay, up / down | Peak Z | Trough Z |
|---|---|---|---|---|---|---|---|
| diag-base, `cb64501` | 43,480,632 | 57.4 | 31.4 | 1.000 s / 3.210 s | 27.747 s / 26.219 s | 1.8975 at 107 ms | 1.2707 at 111 ms |
| load-a, I_down 1.5 | 46,630,920 | 57.6 | 22.4 | 5.998 s / 3.184 s | 9.054 s / 6.898 s | 1.8671 at 37 ms | 1.2596 at 48 ms |
| load-b, I_down 1.5 | 46,774,376 | 56.2 | 31.2 | 2.914 s / 2.112 s | 3.619 s / 8.067 s | 1.8183 at 80 ms | 1.2567 at 73 ms |

| Run | Plateau | Continuous mean | In 0.08 band | Count | SM moves | Max step | Rate | Counted TFLOP/s |
|---|---|---|---|---|---|---|---|---|
| load-a | 1.0, 8–30 s | 1.4776 | 78.4% | 55.01 (53–58) | 530 | 1 | 31,617,268 pulses/s | 33.15 |
| load-a | 1.2, 32–60 s | 1.5100 | 80.4% | 65.00 (60–68) | 454 | 1 | 30,946,600 pulses/s | 38.91 |
| load-a | 1.0, 62–90 s | 1.4690 | 71.5% | 55.22 (53–58) | 697 | 1 | 31,803,016 pulses/s | 33.35 |
| load-b | 1.0, 8–30 s | 1.4757 | 77.6% | 55.19 (53–58) | 549 | 1 | 31,754,093 pulses/s | 33.30 |
| load-b | 1.2, 32–60 s | 1.4985 | 81.5% | 65.60 (61–68) | 483 | 1 | 31,274,154 pulses/s | 39.33 |
| load-b | 1.0, 62–90 s | 1.4737 | 73.0% | 55.30 (53–59) | 728 | 1 | 31,800,979 pulses/s | 33.35 |

Both winner load steps admitted. `integral_on_rail` was 0. `plant=0`. Empty windows were 0. The longest pulse gap was 6965 µs on load-a and 7619 µs on load-b. Load-a printed no silence pair. Load-b printed 3, no release. Every scored step was ±1 SM.

The plateaus were quieter than the comparison runs, 71–82% in band. The down stay did not hold the comparison result. Load-a trailing 1 s down stay was 3.184 s, close to `base` at 3.331 s, and the up stay stretched to 5.998 s. Load-b down stay was 2.112 s. From 60.5 s to 65.0 s, load-a mean Z was 1.4196 with 61.6% of ticks below 1.42. Load-b mean Z on that stretch was 1.4433. Drop-10 took 2.576 s on load-a and 1.793 s on load-b. The leftover-integral crawl was shorter than `base` and was not gone.

## Flat hold

One 90 s full-pipe hold at Z = 1.5 with `GPUTRONIC_I_DOWN=1.5`. The scored window is 8 s to 90 s. `rate_ref` was 46,989,152. n_ff was 56.1. sms_per_u was 31.0. admit=1. `integral_on_rail=0`. `plant=0`. Empty windows 0. Longest pulse gap 7535 µs. Four silence hold-and-resume pairs, no release.

| Hold | Continuous mean | Std | In 0.08 band | Count | SM moves | Max step | Rate | Counted TFLOP/s |
|---|---|---|---|---|---|---|---|---|
| I_down 1.5 | 1.4765 | 0.0654 | 76.7% | 55.61 (53–58) | 2,059 | 1 | 31,884,222 pulses/s | 33.43 |

Z ran from 1.39491 to 1.74098. The printed STATS mean Z was 1.4765, count 53..58. The forty-second-pass compiled-default hold sat at 67.4% in band, std 0.0785, with 2,291 moves. This hold was quieter and kept every step at ±1 SM. It was run once.

## Checks

The checks commanded Z = 1.5 with `GPUTRONIC_I_DOWN=1.5`. Gain and slew env vars were unset. The gate number is the CHECK mean. `z_cont` is the continuous mean. In-band share is the share of the last `n_cont` ticks inside the 0.08 band.

| Check | Result | CHECK mean | Continuous mean | In 0.08 band | Closed rate |
|---|---|---|---|---|---|
| Gold | PASS | 1.490 | 1.472 | 84.0% | 376,400 pulses/s |
| Transfer | PASS | 1.459 | 1.472 | 86.1% | 175,586 pulses/s, 5.754 GFLOP/s |
| Episode | PASS | 1.451 | 1.475 | 80.7% | 478,646 pulses/s, 15.684 GFLOP/s |

Gold free-run was 549,267 pulses/s. Transfer free-run was 259,864 pulses/s, 8.515 GFLOP/s. Episode free-run was 700,293 pulses/s, 22.947 GFLOP/s. Gold dyno R² was 0.9949. Transfer R² was 0.9950. Episode R² was 0.8526. All three finished with `plant=0`, empty windows 0, and `integral_on_rail=0`. Gold side count matched the mapped pulses, `gap=0`. Longest pulse gap was 5949 µs on Gold closed loop, 6250 µs on Transfer, and 5906 µs on Episode. Episode printed one silence hold-and-resume pair. Gold and Transfer printed none. Every scored check step was ±1 SM.

## Power, clocks, silence, and plant change

| Run | Power | Die | SM clock |
|---|---|---|---|
| diag-base | 181.8 W (119.3–204.2) | 45–58 °C | 2,850–2,895 MHz |
| base | 188.6 W (140.8–216.0) | 53–62 °C | 2,835–2,887 MHz |
| Arm A | 188.7 W (128.1–215.2) | 53–63 °C | 2,835–2,887 MHz |
| Arm A2 | 188.0 W (108.3–214.7) | 56–63 °C | 2,835–2,887 MHz |
| Arm B | 188.5 W (79.6–216.5) | 57–63 °C | 2,835–2,887 MHz |
| Arm C | 188.8 W (118.4–215.6) | 56–63 °C | 2,835–2,887 MHz |
| load-a | 188.8 W (104.8–212.1) | 50–62 °C | 2,835–2,887 MHz |
| load-b | 190.1 W (98.8–218.1) | 56–63 °C | 2,835–2,887 MHz |
| flat hold | 186.1 W (75.0–218.3) | 58–64 °C | 2,835–2,887 MHz |
| Gold check | 68.7 W (62.7–70.9) | 45–50 °C | 2,895 MHz |
| Transfer check | 66.8 W (63.3–68.0) | 42–45 °C | 2,895–2,910 MHz |
| Episode check | 66.2 W (59.8–67.2) | 40–42 °C | 2,910 MHz |

After the campaign the card was idle at 40 °C, display Enabled.

Silence hold-and-resume pairs: diag-base 5, base 17, Arm A 13, Arm A2 7, Arm B 3, Arm C 8, load-a 0, load-b 3, hold 4. None released to 82. No scored run printed `[PLANT]`. Every scored run printed `plant=0`, empty windows 0, and `integral_on_rail=0`.

## What this says

The step-down lag is leftover integral from the 1.2 plateau. The pulse rate answers an SM drop inside one 8 ms window. The hyperbolic Z map makes the down error about 20% smaller than the up error. That smaller error is not what holds the count high for seconds. At the trough, leftover negative integral cancels the downward P term, and on the later unset baseline it still asked for more SMs while Z sat at 1.26. The count then crawls until that integral unwinds. Inside the 0.08 deadband the integral stops updating, so a leftover value can sit while Z is already back in the band.

Arm A and Arm B did not make the down stay match the up stay. Arm A2 made the trough deeper. Arm C, `GPUTRONIC_I_DOWN=1.5`, was the only comparison run that brought the 1 s down stay next to the up stay, and the hold and the three checks passed with that switch. The two winner load steps did not keep that 1.9 s down stay. Load-a up stay got worse, to 5.998 s. The plateaus were quieter. The checks kept ±1 SM steps, the 8 ms window, and the light gates.

Do not land Arm A, Arm B, or Arm C. Leave the compiled defaults on `main` at `cb64501`. A follow-up that matches the trace is to keep the integral updating inside the deadband after a load fall, or to drop a few SMs once when the load falls, then measure that against the same 1 s and 100 ms stays. Those two ideas were not run on this pass.

`main` stays at `cb64501`. This branch is ready for review. It is not merged.
