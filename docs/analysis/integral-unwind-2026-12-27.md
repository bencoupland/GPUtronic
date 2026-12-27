# Opposing-sign integral unwind, 2026-12-27

Branch `test-results/2026-12-27_integral-unwind` at `cbc8a62`, started from `main` at `cb64501`. Worktree `/tmp/gputronic-integral-unwind`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-27_integral-unwind/`. The card is an RTX 5080, driver 595.112.07, built with CUDA 12.8, `sm_120`. The card stayed on the riser. Busy samples stayed on PCIe gen 3 x16. The link dropped to gen 2 only on an idle sample at 11:38:03, utilization 31%, between the unmodified baseline and the switched arms. No run was stopped for temperature. The campaign logger ran from 37 °C to 66 °C, with a peak of 217.77 W. No logger sample raised a power or thermal slowdown. The display was On at the start of the campaign. This pass did not blank the display. A later idle query, after the campaign, showed the display Off while Xorg and cinnamon were still attached. This branch is not merged to `main`.

The forty-fourth pass asked to make stale plateau integral unwind on a load reversal, and to finish centering inside the deadband, without changing the compiled defaults on `main`. Compiled Kp, Ki, and Kd stayed 1.0, 1.5, and 0. The hard deadband stayed 0.08. The integral fraction stayed 0.20, 16.40 SMs of 82. The rate window stayed 8 ms. The slew stayed ±1 SM / 4 ms. The launch stayed 82 blocks, floor 2. The new levers are test switches. Unset keeps the landed law.

`make host-check` printed `host-check PASS`. That line is the CPU law test. Every other number below is from the RTX 5080 unless a line says it is modelled.

The plant switches were `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, and `GPUTRONIC_WORK_LOAD=1`. The scored command is `loadstep 90 1.2 30 60` at `GPUTRONIC_TARGET_Z=1.5`. Schedule time is the 10 ms CSV. The tick CSV starts about 3.00 s before schedule t = 0. Continuous Z is `z_hat` on every control tick. The 0.08 band is `|z_hat - 1.5| <= 0.08`. "Stay" is the time after the step when the trailing mean entered the band and was still inside at the end of that step window.

## What the switches do

`GPUTRONIC_I_UNWIND=<k>` scales the integral increment by `k` only while `error * integral < 0`. A same-sign step stays at 1. The accepted range is `1 < k < 20`. A scaled step that would cross zero is clamped to zero when the unscaled step would have stayed on the same side. Unset keeps the compiled increment.

`GPUTRONIC_I_IN_DB=1` keeps P at 0 inside the 0.08 deadband, still integrates the raw error, and slews `n_cmd` from `n_ff - (Ki * integral) * sms_per_u`. Unset still holds the count and freezes the integral inside the band.

Unset on the new binary printed `[I] i_unwind=0.0000 i_in_db=0`. The unmodified `cb64501` binary printed no `[I]` line.

The host tests cover both switches. Opposing signs with `k = 3` triple the increment. Same signs leave the increment alone. Unset leaves the increment alone. Inside the band with `I_IN_DB`, P is 0, the integral takes the raw error, and the count can move. Unset inside the band holds the count and the integral.

## Same-session unmodified baseline

The unmodified `cb64501` checks passed before any source edit. Gold CHECK mean 1.487, continuous 1.491, free-run 490,461.2 pulses/s. Transfer CHECK mean 1.466, continuous 1.492. Episode CHECK mean 1.495, continuous 1.492. Gold dyno R² was 0.9940. Transfer R² was 0.9958. Episode R² was 0.8784.

The same-session unmodified load step is `diag-base`. `rate_ref` was 41,014,904 pulses/s. n_ff was 55.0. sms_per_u was 30.8. admit=1. `integral_on_rail=0`. `plant=0`. Empty windows 0. Longest pulse gap 7265 µs. Two silence hold-and-resume pairs, no release.

At t = 60.000 s the count was 66, continuous Z 1.4811, integral −0.1828, rate 27.69 M pulses/s. The last second of the 1.2 plateau had mean Z 1.5012 on 64.71 SMs, integral −0.1815.

Tick timeline after the load fell, from the 10 ms CSV:

| Time after t = 60 | Count | Continuous Z | Rate | Integral | P | What moved |
|---|---|---|---|---|---|---|
| 0 ms | 66 | 1.4811 | 27.69 M | −0.1828 | −0.0916 | Load fell |
| 10 ms | 65 | 1.3974 | 29.35 M | | | First drop; rate rose |
| 40 ms | 63 | 1.2147 | 33.76 M | −0.1817 | +0.2853 | Trough |
| 80 ms | 61 | | | | | Five SMs down from 66 |
| 420 ms | 56 | | | | | Ten SMs down from 66 |
| 1.00 s | 57 | 1.2562 | 32.65 M | −0.1515 | +0.2438 | Still below 1.42 |
| 2.00 s | 57 | 1.5070 | 27.22 M | −0.1323 | +0.1051 | |
| 4.00 s | 56 | 1.3847 | 29.62 M | −0.1022 | +0.1153 | |
| 5.00 s | 55 | 1.3554 | 30.27 M | −0.0894 | +0.1441 | |

The pulse rate rose on the first load-driven SM drop, from 27.70 M to 29.73 M around that drop. Block-shedding lag is not the delay. Drop-5 took 80 ms. Drop-10 took 420 ms. The count then sat near 55–58 while Z stayed under 1.42.

At the trough, Ki 1.5 times the integral is −0.2725. P was +0.2853. The sum is +0.0128. The leftover negative integral from the 1.2 plateau cancelled almost all of the downward proportional term. That is the same diagnosis as the forty-third pass.

From 60.5 s to 65.0 s, continuous mean Z was 1.4210. 48.4% of 10 ms samples sat in the 0.08 band. 51.6% sat below 1.42. `|integral|` fell below 0.10 at 4.195 s and below 0.05 at 12.635 s. It never crossed 0.02 or 0 in the return window. Trailing 1 s stay was 2.780 s up and 3.707 s down. Trailing 100 ms stay was 3.114 s up and 13.921 s down. Peak Z was 1.8216 at 35 ms. Trough Z was 1.2147 at 40 ms. Return plateau 62–90 s mean Z was 1.4746, 69.6% in band. Every scored step was ±1 SM. STATS `sm_moves` 2,715.

A later unset run on the new binary, switches at zero, sat on a similar slow plant: `rate_ref` 40,435,640, n_ff 55.5, sms_per_u 31.5. admit=1. Empty windows 0. Longest pulse gap 6484 µs. Seven silence hold-and-resume pairs, no release. Drop-5 took 72 ms. Drop-10 took 3.602 s. Trough Z was 1.2285 at 227 ms. At the 10 ms trough, P +0.2559 and Ki × integral −0.2403, sum +0.0156. From 60.5 s to 65.0 s, mean Z was 1.4249. `|integral|` fell below 0.10 at 3.736 s and never crossed 0. Trailing 1 s stay was 2.821 s up and 3.310 s down. Trailing 100 ms stay was 20.287 s up and 11.405 s down. Return plateau mean Z 1.4783, 64.5% in band. STATS `sm_moves` 2,857. Every scored step was ±1 SM.

## Switched arms

Each arm kept compiled Kp, Ki, Kd, the 8 ms window, and ±1 SM / 4 ms slew. Arm A set `GPUTRONIC_I_UNWIND=3.0`. A second Arm A run set `k = 5.0`. Arm B set `GPUTRONIC_I_IN_DB=1`. Arm C set `k = 3.0` and `I_IN_DB=1`.

The plant rate moved during the session. `diag-base`, `base`, Arm A at both k values, Arm C, and winner load-a sat near 40.4–41.0 M pulses/s. Arm B and winner load-b sat near 46.3–46.8 M. Arm B is not a same-plant comparison with `base`.

| Run | `rate_ref` | Trailing 1 s stay, up / down | Trailing 100 ms stay, up / down | Peak Z | Trough Z | `sm_moves` |
|---|---|---|---|---|---|---|
| diag-base, `cb64501` | 41,014,904 | 2.780 s / 3.707 s | 3.114 s / 13.921 s | 1.8216 at 35 ms | 1.2147 at 40 ms | 2,715 |
| base, switches unset | 40,435,640 | 2.821 s / 3.310 s | 20.287 s / 11.405 s | 1.8085 at 243 ms | 1.2285 at 227 ms | 2,857 |
| Arm A, k = 3 | 40,468,672 | 2.391 s / 1.000 s | 28.252 s / 2.630 s | 1.8287 at 41 ms | 1.2360 at 36 ms | 2,668 |
| Arm A, k = 5 | 40,483,600 | 4.078 s / 1.933 s | 24.883 s / 29.896 s | 1.8154 at 86 ms | 1.2379 at 55 ms | 3,357 |
| Arm B, I_IN_DB | 46,266,760 | 3.972 s / 3.412 s | 29.998 s / 22.217 s | 1.8829 at 27 ms | 1.2539 at 39 ms | 3,728 |
| Arm C, k = 3 and I_IN_DB | 40,790,708 | 3.594 s / 2.129 s | 29.660 s / 22.347 s | 1.9194 at 993 ms | 1.2420 at 359 ms | 4,519 |

The first plateau is 8–30 s. The 1.2 plateau is 32–60 s. The return plateau is 62–90 s.

| Run | Plateau | Continuous mean | In 0.08 band | Count | SM moves | Max step | Rate | Counted TFLOP/s |
|---|---|---|---|---|---|---|---|---|
| diag-base | 1.0, 8–30 s | 1.4940 | 71.2% | 54.07 (51–56) | 677 | 1 | 27,515,278 pulses/s | 28.85 |
| diag-base | 1.2, 32–60 s | 1.5134 | 70.4% | 64.29 (61–67) | 821 | 1 | 27,162,346 pulses/s | 34.16 |
| diag-base | 1.0, 62–90 s | 1.4746 | 69.6% | 54.52 (52–59) | 773 | 1 | 27,878,319 pulses/s | 29.23 |
| base | 1.0, 8–30 s | 1.4959 | 68.4% | 54.09 (51–57) | 685 | 1 | 27,106,113 pulses/s | 28.42 |
| base | 1.2, 32–60 s | 1.5175 | 67.0% | 64.42 (60–67) | 869 | 1 | 26,717,696 pulses/s | 33.60 |
| base | 1.0, 62–90 s | 1.4783 | 64.5% | 54.68 (51–59) | 858 | 1 | 27,431,933 pulses/s | 28.76 |
| Arm A, k = 3 | 1.0, 8–30 s | 1.4956 | 68.6% | 53.70 (51–57) | 661 | 1 | 27,127,761 pulses/s | 28.45 |
| Arm A, k = 3 | 1.2, 32–60 s | 1.5251 | 67.2% | 63.56 (61–67) | 799 | 1 | 26,598,992 pulses/s | 33.45 |
| Arm A, k = 3 | 1.0, 62–90 s | 1.4942 | 68.5% | 53.61 (51–57) | 815 | 1 | 27,152,117 pulses/s | 28.47 |
| Arm A, k = 5 | 1.0, 8–30 s | 1.4856 | 60.7% | 53.55 (49–58) | 747 | 1 | 27,338,226 pulses/s | 28.67 |
| Arm A, k = 5 | 1.2, 32–60 s | 1.5168 | 64.1% | 60.09 (54–65) | 916 | 1 | 26,776,734 pulses/s | 33.67 |
| Arm A, k = 5 | 1.0, 62–90 s | 1.4479 | 28.8% | 49.17 (48–52) | 1,239 | 1 | 28,040,465 pulses/s | 29.40 |
| Arm B | 1.0, 8–30 s | 1.5016 | 81.0% | 54.43 (53–57) | 692 | 1 | 30,888,611 pulses/s | 32.39 |
| Arm B | 1.2, 32–60 s | 1.5184 | 76.1% | 65.34 (59–71) | 1,233 | 1 | 30,560,941 pulses/s | 38.43 |
| Arm B | 1.0, 62–90 s | 1.4882 | 68.7% | 55.07 (53–61) | 1,201 | 1 | 31,179,862 pulses/s | 32.69 |
| Arm C | 1.0, 8–30 s | 1.4679 | 69.0% | 55.23 (52–58) | 1,057 | 1 | 27,848,135 pulses/s | 29.20 |
| Arm C | 1.2, 32–60 s | 1.5384 | 66.7% | 63.57 (59–67) | 1,541 | 1 | 26,574,592 pulses/s | 33.42 |
| Arm C | 1.0, 62–90 s | 1.4671 | 69.5% | 55.32 (52–58) | 1,295 | 1 | 27,861,351 pulses/s | 29.21 |

Every comparison run admitted. `integral_on_rail` was 0. `plant=0`. Empty windows were 0. Every scored plateau step was ±1 SM.

Step-down detail after t = 60:

| Run | drop-5 | drop-10 | `|i|` cross 0.10 / 0.05 / 0.02 / 0 | 60.5–65.0 mean Z | Return mean Z / in band |
|---|---|---|---|---|---|
| diag-base | 80 ms | 420 ms | 4.195 s / 12.635 s / never / never | 1.4210 | 1.4746 / 69.6% |
| base | 72 ms | 3.602 s | 3.736 s / 10.439 s / 22.826 s / never | 1.4249 | 1.4783 / 64.5% |
| Arm A, k = 3 | 78 ms | 1.011 s | 0.037 s / 1.618 s / 3.526 s / 5.549 s | 1.4750 | 1.4942 / 68.5% |
| Arm A, k = 5 | 57 ms | 1.089 s | already under 0.02 at the step / 0 at 0.019 s | 1.4310 | 1.4479 / 28.8% |
| Arm B | 48 ms | 2.022 s | 2.294 s / 4.393 s / 6.414 s / 8.700 s | 1.4223 | 1.4882 / 68.7% |
| Arm C | 115 ms | 2.112 s | 0.783 s / 1.565 s / 2.155 s / 2.690 s | 1.4463 | 1.4671 / 69.5% |

Arm A at k = 3 is the comparison winner. The 1 s down stay was 1.000 s, matching a settled up stay. The 100 ms down stay was 2.630 s, against 11.405 s on `base`. From 60.5 s to 65.0 s, mean Z was 1.4750 with 67.6% in band, against 1.4249 on `base`. The integral crossed zero at 5.549 s. The return plateau sat at 1.4942. Moves stayed at 2,668, close to `base`. At t = 60 the leftover integral was −0.1027, already smaller than `base` at −0.1613, because opposing-sign unwind also acts during ordinary hunting on the 1.2 plateau. After the step it still unwound faster than `base`.

Arm A at k = 5 unwound through zero. At t = 60 the integral was already −0.0010 and the count was 59, against about 64 on the other slow-plant runs. The 1.2 plateau mean count was 60.09. The integral crossed zero 19 ms after the down step. The return plateau parked low: mean Z 1.4479, 28.8% in band, count 49.17. The 100 ms down stay was 29.896 s. Do not pick k = 5.

Arm B made the first plateau quieter, 81.0% in band, on the faster plant. It did not fix the crawl. The 1 s down stay was 3.412 s. The 100 ms down stay was 22.217 s. From 60.5 s to 65.0 s, mean Z was 1.4223, with 66.9% of 10 ms samples below 1.42. STATS `sm_moves` rose to 3,728. The 1.2 plateau moves rose to 1,233. Keeping the count live inside the deadband added movement and left the leftover-integral lag in place. The integral did cross zero at 8.700 s, later than Arm A at k = 3.

Arm C crossed zero at 2.690 s, faster than Arm A at k = 3, and still lost. The 1 s down stay was 2.129 s. The 100 ms down stay was 22.347 s. The first plateau mean was 1.4679. The return plateau mean was 1.4671. STATS `sm_moves` was 4,519. The run printed 102 silence hold-and-resume pairs, no release. Combining the two switches was worse than k = 3 alone.

## Winner regression

The comparison winner was `GPUTRONIC_I_UNWIND=3.0` with `I_IN_DB` off. The two load steps, the 90 s hold, and the three checks all printed `[I] i_unwind=3.0000 i_in_db=0`.

| Run | `rate_ref` | n_ff | sms_per_u | Trailing 1 s stay, up / down | Trailing 100 ms stay, up / down | Peak Z | Trough Z |
|---|---|---|---|---|---|---|---|
| diag-base, `cb64501` | 41,014,904 | 55.0 | 30.8 | 2.780 s / 3.707 s | 3.114 s / 13.921 s | 1.8216 at 35 ms | 1.2147 at 40 ms |
| load-a, k = 3 | 40,765,468 | 54.0 | 33.5 | 26.959 s / 1.000 s | 26.874 s / 29.809 s | 1.7335 at 92 ms | 1.3278 at 106 ms |
| load-b, k = 3 | 46,577,392 | 55.7 | 30.2 | 2.484 s / 1.000 s | 14.563 s / 2.458 s | 1.8346 at 407 ms | 1.2735 at 43 ms |

| Run | Plateau | Continuous mean | In 0.08 band | Count | SM moves | Max step | Rate | Counted TFLOP/s |
|---|---|---|---|---|---|---|---|---|
| load-a | 1.0, 8–30 s | 1.4639 | 54.8% | 48.71 (47–52) | 722 | 1 | 27,906,733 pulses/s | 29.26 |
| load-a | 1.2, 32–60 s | 1.4901 | 78.1% | 57.80 (55–82) | 611 | 24 | 27,414,296 pulses/s | 34.47 |
| load-a | 1.0, 62–90 s | 1.4626 | 55.8% | 49.36 (48–53) | 789 | 1 | 27,930,383 pulses/s | 29.29 |
| load-b | 1.0, 8–30 s | 1.4844 | 70.6% | 55.26 (53–60) | 703 | 1 | 31,458,287 pulses/s | 32.99 |
| load-b | 1.2, 32–60 s | 1.5055 | 78.0% | 65.74 (61–69) | 588 | 1 | 31,010,044 pulses/s | 38.99 |
| load-b | 1.0, 62–90 s | 1.4825 | 70.4% | 55.29 (53–59) | 876 | 1 | 31,495,961 pulses/s | 33.03 |

Both winner load steps admitted. `integral_on_rail` was 0. `plant=0`.

Load-a is not a clean repeat. The first plateau parked low: mean Z 1.4639, 54.8% in band, count 48.71. At t = 56.530 s, still on the 1.2 plateau, a 50.216 ms pulse gap released the count from 58 to 82 and cleared the integral. The 10 ms CSV shows 58 at 56.520 s and 82 at 56.530 s, integral 0. The count then slewed back toward 58 by about 56.89 s. Empty windows 5. Longest pulse gap 50,216 µs. The printed GAP line still said `silence=0` even though the run printed a silence release. The 1.2 plateau max step was 24 SMs. At t = 60 the integral was already −0.0126, so the down step did not start with a wound leftover integral. The 1 s down stay of 1.000 s on that run does not measure the unwind lever. The 1 s up stay was 26.959 s. The return plateau parked low at 1.4626, 55.8% in band. Drop-10 took 4.392 s.

Load-b is the clean winner load step. It sat on the faster plant: `rate_ref` 46,577,392, n_ff 55.7, sms_per_u 30.2. Empty windows 0. Longest pulse gap 6956 µs. Three silence hold-and-resume pairs, no release. Every scored step was ±1 SM. STATS `sm_moves` 2,571. At t = 60 the count was 66, integral −0.1765. Drop-5 took 43 ms. Drop-10 took 1.068 s. Trough Z was 1.2735 at 43 ms. `|integral|` fell below 0.10 at 1.060 s, below 0.05 at 1.866 s, below 0.02 at 4.243 s, and crossed 0 at 7.058 s. From 60.5 s to 65.0 s, mean Z was 1.4679, 59.1% in band. Trailing 1 s stay was 2.484 s up and 1.000 s down. Trailing 100 ms stay was 14.563 s up and 2.458 s down. Return plateau mean Z 1.4825, 70.4% in band. That matches the comparison Arm A k = 3 down stay of 1.000 s. A second clean winner load step was not run after load-a was found contaminated.

## Flat hold

Two 90 s full-pipe holds at Z = 1.5. The scored window is 8 s to 90 s. The first hold set `GPUTRONIC_I_UNWIND=3.0`. The second left both new switches unset.

| Hold | `rate_ref` | Continuous mean | Std | In 0.08 band | Count | SM moves | Max step | Rate | Counted TFLOP/s |
|---|---|---|---|---|---|---|---|---|---|
| k = 3 | 46,720,280 | 1.4833 | 0.0747 | 71.8% | 55.47 (53–60) | 2,497 | 1 | 31,573,945 pulses/s | 33.11 |
| switches unset | 46,653,208 | 1.4793 | 0.0721 | 71.9% | 55.47 (53–59) | 2,307 | 1 | 31,609,968 pulses/s | 33.15 |

The k = 3 hold printed n_ff 55.6, sms_per_u 31.7, admit=1, `integral_on_rail=0`, `plant=0`, empty windows 0, longest pulse gap 6397 µs, seven silence hold-and-resume pairs, no release. Z ran from 1.36526 to 1.79152. STATS mean Z 1.4833, count 53..60, `sm_moves` 2,648.

The unset hold printed n_ff 55.5, sms_per_u 32.5, admit=1, `integral_on_rail=0`, `plant=0`, empty windows 0, longest pulse gap 8392 µs, two silence hold-and-resume pairs, no release. Z ran from 1.3693 to 1.84639. STATS mean Z 1.4793, count 53..59, `sm_moves` 2,454.

Quietness held. In-band share was 71.8% against 71.9%. Tick moves were 2,497 against 2,307. Every scored step was ±1 SM. Mean Z on both holds sat a bit under 1.5.

## Checks

The winner checks commanded Z = 1.5 with `GPUTRONIC_I_UNWIND=3.0`. Gain and slew env vars were unset. The gate number is the CHECK mean. `z_cont` is the continuous mean. In-band share is the share of the last `n_cont` ticks inside the 0.08 band.

| Check | Result | CHECK mean | Continuous mean | In 0.08 band | Closed rate |
|---|---|---|---|---|---|
| Gold, unmodified `cb64501` | PASS | 1.487 | 1.491 | 81.1% | 330,176.7 pulses/s |
| Transfer, unmodified | PASS | 1.466 | 1.492 | 81.5% | 153,903.7 pulses/s, 5.0431 GFLOP/s |
| Episode, unmodified | PASS | 1.495 | 1.492 | 72.3% | 405,954.2 pulses/s, 13.3023 GFLOP/s |
| Gold, k = 3 | PASS | 1.444 | 1.461 | 73.6% | 375,306.5 pulses/s |
| Transfer, k = 3 | PASS | 1.502 | 1.468 | 75.1% | 176,704.4 pulses/s, 5.7902 GFLOP/s |
| Episode, k = 3 | PASS | 1.470 | 1.478 | 75.0% | 456,182.8 pulses/s, 14.9482 GFLOP/s |

Winner Gold free-run was 546,572.2 pulses/s. Transfer free-run was 248,275.7 pulses/s, 8.1355 GFLOP/s. Episode free-run was 669,815.9 pulses/s, 21.9485 GFLOP/s. Gold dyno R² was 0.9943. Transfer R² was 0.9948. Episode R² was 0.8761. All three finished with `plant=0`, empty windows 0, and `integral_on_rail=0`. Gold side count matched the mapped pulses, `gap=0`. Longest pulse gap was 6397 µs on Gold closed loop, 6183 µs on Transfer, and 6075 µs on Episode. Gold, Transfer, and Episode printed no silence pair. Every scored check step was ±1 SM.

Gold CHECK mean 1.444 is lower than the same-session unmodified 1.487. The gate still passed: tach OK, Z sane, rate sane, track OK, useful drop YES, err 0.056. The plant free-run also moved, from 490,461.2 to 546,572.2 pulses/s. `make host-check` printed `host-check PASS` after the winner campaign.

## Power, clocks, silence, and plant change

| Run | Power | Die | SM clock |
|---|---|---|---|
| diag-base | 178.0 W (71.4–198.8) | 53–66 °C | 2,835–2,887 MHz |
| base | 176.5 W (101.0–199.2) | 59–62 °C | 2,835–2,887 MHz |
| Arm A, k = 3 | 176.1 W (64.5–199.0) | 50–62 °C | 2,835–2,895 MHz |
| Arm A, k = 5 | 178.8 W (86.1–199.7) | 50–62 °C | 2,835–2,895 MHz |
| Arm B | 187.9 W (78.1–216.2) | 50–63 °C | 2,835–2,895 MHz |
| Arm C | 177.4 W (109.9–198.7) | 48–61 °C | 2,835–2,895 MHz |
| load-a | 180.5 W (42.1–200.7) | 44–62 °C | 1,552–2,887 MHz |
| load-b | 189.1 W (114.8–217.5) | 50–64 °C | 2,835–2,895 MHz |
| hold, k = 3 | 185.3 W (111.4–217.8) | 51–64 °C | 2,835–2,887 MHz |
| hold, unset | 185.4 W (101.8–217.5) | 51–63 °C | 2,835–2,880 MHz |
| Gold check, k = 3 | 72.0 W (64.9–153.0) | 45–51 °C | 2,857–2,895 MHz |
| Transfer check, k = 3 | 68.3 W (66.5–69.2) | 42–45 °C | 2,895 MHz |
| Episode check, k = 3 | 67.7 W (63.3–68.6) | 40–42 °C | 2,910 MHz |

After the campaign the card was idle at 38 °C.

Silence hold-and-resume pairs: diag-base 2, base 7, Arm A k = 3 14, Arm A k = 5 8, Arm B 11, Arm C 102, load-a 1 hold and 1 release, load-b 3, hold k = 3 7, hold unset 2. Only load-a released to 82. No scored run printed `[PLANT]`. Every scored run printed `plant=0` and `integral_on_rail=0`. Empty windows were 0 except load-a, which had 5.

## What this says

The leftover-integral diagnosis still holds on this session's unmodified baseline. At the trough, leftover negative integral cancelled almost all of P. Drop-10 on that unmodified run was already 420 ms, faster than the forty-third-pass baseline, and Z still stayed under 1.42 for seconds while the integral unwound slowly and never crossed zero in the return window.

Opposing-sign unwind at k = 3 is the lever that matched the trace. On the comparison run it brought the 1 s down stay to 1.000 s and the 100 ms down stay to 2.630 s, kept ±1 SM steps, and left the return plateau at 1.4942. The clean winner load-b repeated the 1 s down stay of 1.000 s and a 100 ms down stay of 2.458 s. The same-session holds stayed quiet.

k = 5 is too fast. Opposing signs also happen during ordinary hunting, so the 1.2 plateau never kept a leftover integral, and the return parked low at 1.4479.

Deadband-free integral did not fix the crawl. It raised moves. Combining it with k = 3 was worse than k = 3 alone. A leaky or gated unwind was not run on this pass. The measured I_IN_DB load step already showed extra movement without a shorter down stay, so the winner hold left that switch off.

Do not land k = 3, k = 5, I_IN_DB, or the combination. Load-a was contaminated by a silence release to 82 SMs and a low first plateau. Only one winner load step is clean. The plant `rate_ref` moved between about 40.4 M and 46.8 M during the session. Gold CHECK mean on the winner was 1.444, against 1.487 on the unmodified binary, even though the gate passed. Those gaps are enough to keep the compiled defaults on `main` at `cb64501`.

A follow-up that matches the clean runs would repeat two uncontaminated load steps at k = 3 on one plant rate, and would leave I_IN_DB off. A gated unwind that acts only after a load-scale change was not measured.

`main` stays at `cb64501`. This branch is ready for review. It is not merged.
