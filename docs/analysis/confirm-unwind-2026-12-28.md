# Confirm opposing-sign integral unwind, 2026-12-28

Branch `test-results/2026-12-28_confirm-unwind` at `7f67549`, started from `main` at `cb64501`. Worktree `/tmp/gputronic-confirm-unwind`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-28_confirm-unwind/`. The card is an RTX 5080, driver 595.112.07, built with CUDA 12.8, `sm_120`. The card stayed on the riser. Every logger sample stayed on PCIe gen 3. No run was stopped for temperature. The campaign logger ran from 37 °C to 65 °C, with a peak of 217.01 W. No logger sample raised a power or thermal slowdown. The display was On at the start of the campaign. This pass did not blank the display. A later idle query, after the campaign, showed the display Off while Xorg and cinnamon were still attached, and the idle link at gen 1 x16. This branch is not merged to `main`.

The forty-fifth pass asked to confirm ungated opposing-sign unwind at `k = 3` on two clean load-step repeats, to test a `|error| >= 0.16` gate on that unwind, and to fix the GAP line that printed `silence=0` after a silence release. Compiled Kp, Ki, and Kd stayed 1.0, 1.5, and 0. The hard deadband stayed 0.08. The integral fraction stayed 0.20, 16.40 SMs of 82. The rate window stayed 8 ms. The slew stayed ±1 SM / 4 ms. The launch stayed 82 blocks, floor 2. The new levers are test switches. Unset keeps the landed law. `I_IN_DB` and `k = 5` were left out.

`make host-check` printed `host-check PASS`. That line is the CPU law test. Every other number below is from the RTX 5080 unless a line says it is modelled.

The plant switches were `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, and `GPUTRONIC_WORK_LOAD=1`. The scored command is `loadstep 90 1.2 30 60` at `GPUTRONIC_TARGET_Z=1.5`. Schedule time is the 10 ms CSV. The tick CSV starts about 3.00 s before schedule t = 0. Continuous Z is `z_hat` on every control tick. The 0.08 band is `|z_hat - 1.5| <= 0.08`. "Stay" is the time after the step when the trailing mean entered the band and was still inside at the end of that step window. A run is clean when it has no silence release and no pulse gap longer than 20 ms.

## What the switches do

`GPUTRONIC_I_UNWIND=<k>` scales the integral increment by `k` only while `error * integral < 0`. A same-sign step stays at 1. The accepted range is `1 < k < 20`. A scaled step that would cross zero is clamped to zero when the unscaled step would have stayed on the same side. Unset keeps the compiled increment.

`GPUTRONIC_I_UNWIND_ERR=<e>` applies that scale only while `|error| >= e`. Unset or 0 leaves the opposing-sign scale ungated. The ordered test value is 0.16, twice the 0.08 deadband.

The GAP line now prints `silence=` as the highest silence state reached in the run, and `silence_now=` as the state at stop. A hold-and-resume that used to finish `silence=0` now finishes `silence=1 silence_now=0`. No scored run on this pass released to 82, so the release case `silence=2` was not printed on hardware. The sticky update is the same path that records a hold.

Unset on the new binary printed `[I] i_unwind=0.0000 i_unwind_err=0.0000`. The unmodified `cb64501` binary printed no `[I]` line.

The host tests cover opposing signs, same signs, unset, the zero-crossing clamp, a gate of 0.16 that leaves `|error| = 0.10` on the compiled increment, and the same gate that still triples `|error| = 0.20`.

## Same-session unmodified baseline

The unmodified `cb64501` checks passed before any source edit. Gold CHECK mean 1.478, continuous 1.495, free-run 538,079.0 pulses/s. Transfer CHECK mean 1.451, continuous 1.475. Episode CHECK mean 1.475, continuous 1.480. Gold dyno R² was 0.9949. Transfer R² was 0.9957. Episode R² was 0.8748.

The same-session unmodified load step is `diag-base`. `rate_ref` was 46,327,668 pulses/s. n_ff was 54.9. sms_per_u was 31.6. admit=1. `integral_on_rail=0`. `plant=0`. Empty windows 0. Longest pulse gap 8344 µs. Two silence hold-and-resume pairs, no release.

At t = 60.000 s the count was 66, continuous Z 1.4477, integral −0.2468, rate 32.00 M pulses/s. The last second of the 1.2 plateau had mean Z 1.4912 on 66.48 SMs.

The pulse rate rose on the first load-driven SM drop, from 32.10 M to 36.69 M around that drop. Block-shedding lag is not the delay. Drop-5 took 60 ms. Drop-10 took 3.058 s. Trough Z was 1.2493 at 59 ms.

At the trough, Ki 1.5 times the integral is −0.3649. P was +0.2507. The sum is −0.1142. The leftover negative integral from the 1.2 plateau was larger than the downward proportional term.

From 60.5 s to 65.0 s, continuous mean Z was 1.4201. 26.4% of 10 ms samples sat in the 0.08 band. 65.8% sat below 1.42. `|integral|` fell below 0.10 at 4.238 s and below 0.05 at 9.742 s. It never crossed 0.02 or 0 in the return window. Trailing 1 s stay was 1.412 s up and 3.251 s down. Trailing 100 ms stay was 18.845 s up and 22.668 s down. Peak Z was 1.8099 at 417 ms. Return plateau 62–90 s mean Z was 1.4718, 57.5% in band. Every scored step was ±1 SM. STATS `sm_moves` 3,006.

## Confirmation arms

Each arm kept compiled Kp, Ki, Kd, the 8 ms window, and ±1 SM / 4 ms slew. Arm 1 set `GPUTRONIC_I_UNWIND=3.0`. Arm 2 set `GPUTRONIC_I_UNWIND=3.0` and `GPUTRONIC_I_UNWIND_ERR=0.16`.

The four scored arm runs stayed on one plant. `rate_ref` ran from 46,432,212 to 46,594,792 pulses/s. `diag-base` sat at 46,327,668. All four arms admitted, stayed clean, and kept every scored step at ±1 SM. `integral_on_rail` was 0. `plant=0`. Empty windows were 0.

| Run | `rate_ref` | Trailing 1 s stay, up / down | Trailing 100 ms stay, up / down | Peak Z | Trough Z | `sm_moves` |
|---|---|---|---|---|---|---|
| diag-base, `cb64501` | 46,327,668 | 1.412 s / 3.251 s | 18.845 s / 22.668 s | 1.8099 at 417 ms | 1.2493 at 59 ms | 3,006 |
| Arm 1-a, k = 3 | 46,522,996 | 2.007 s / 1.079 s | 20.911 s / 21.228 s | 1.8916 at 60 ms | 1.2575 at 73 ms | 2,491 |
| Arm 1-b, k = 3 | 46,432,212 | 3.352 s / 1.086 s | 17.777 s / 1.501 s | 1.8546 at 523 ms | 1.2780 at 82 ms | 2,684 |
| Arm 2-a, k = 3, gate 0.16 | 46,594,792 | 1.253 s / 2.413 s | 29.871 s / 8.147 s | 1.8303 at 122 ms | 1.2698 at 84 ms | 2,615 |
| Arm 2-b, k = 3, gate 0.16 | 46,504,740 | 2.462 s / 2.316 s | 11.393 s / 7.501 s | 1.8420 at 117 ms | 1.2637 at 32 ms | 2,840 |

The first plateau is 8–30 s. The 1.2 plateau is 32–60 s. The return plateau is 62–90 s.

| Run | Plateau | Continuous mean | In 0.08 band | Count | SM moves | Max step | Rate | Counted TFLOP/s |
|---|---|---|---|---|---|---|---|---|
| diag-base | 1.0, 8–30 s | 1.4825 | 62.8% | 55.06 (53–58) | 746 | 1 | 31,348,769 pulses/s | 32.87 |
| diag-base | 1.2, 32–60 s | 1.4986 | 70.6% | 65.92 (63–69) | 828 | 1 | 31,012,010 pulses/s | 39.00 |
| diag-base | 1.0, 62–90 s | 1.4718 | 57.5% | 55.36 (54–60) | 996 | 1 | 31,573,000 pulses/s | 33.11 |
| Arm 1-a | 1.0, 8–30 s | 1.4840 | 67.1% | 55.18 (54–59) | 665 | 1 | 31,438,145 pulses/s | 32.97 |
| Arm 1-a | 1.2, 32–60 s | 1.5017 | 76.1% | 65.73 (62–68) | 628 | 1 | 31,060,343 pulses/s | 39.06 |
| Arm 1-a | 1.0, 62–90 s | 1.4849 | 68.2% | 55.17 (53–58) | 804 | 1 | 31,418,465 pulses/s | 32.94 |
| Arm 1-b | 1.0, 8–30 s | 1.4902 | 67.0% | 55.09 (53–59) | 700 | 1 | 31,257,312 pulses/s | 32.78 |
| Arm 1-b | 1.2, 32–60 s | 1.5066 | 75.4% | 65.68 (61–69) | 638 | 1 | 30,904,463 pulses/s | 38.86 |
| Arm 1-b | 1.0, 62–90 s | 1.4892 | 66.1% | 55.04 (53–59) | 908 | 1 | 31,276,299 pulses/s | 32.80 |
| Arm 2-a | 1.0, 8–30 s | 1.4806 | 64.8% | 55.52 (54–59) | 648 | 1 | 31,556,039 pulses/s | 33.09 |
| Arm 2-a | 1.2, 32–60 s | 1.4975 | 72.9% | 66.05 (62–70) | 754 | 1 | 31,197,716 pulses/s | 39.23 |
| Arm 2-a | 1.0, 62–90 s | 1.4744 | 61.3% | 55.68 (54–59) | 817 | 1 | 31,686,030 pulses/s | 33.23 |
| Arm 2-b | 1.0, 8–30 s | 1.4815 | 62.9% | 55.48 (54–59) | 714 | 1 | 31,483,557 pulses/s | 33.01 |
| Arm 2-b | 1.2, 32–60 s | 1.5007 | 72.3% | 66.07 (62–69) | 775 | 1 | 31,077,327 pulses/s | 39.08 |
| Arm 2-b | 1.0, 62–90 s | 1.4757 | 57.3% | 55.70 (54–59) | 927 | 1 | 31,607,126 pulses/s | 33.14 |

Step-down detail after t = 60:

| Run | drop-5 | drop-10 | `|i|` cross 0.10 / 0.05 / 0.02 / 0 | 60.5–65.0 mean Z | Return mean Z / in band | Integral at t = 60 |
|---|---|---|---|---|---|---|
| diag-base | 60 ms | 3.058 s | 4.238 s / 9.742 s / never / never | 1.4201 | 1.4718 / 57.5% | −0.2468 |
| Arm 1-a | 80 ms | 630 ms | 0.455 s / 1.264 s / 2.363 s / 5.684 s | 1.4724 | 1.4849 / 68.2% | −0.1403 |
| Arm 1-b | 80 ms | 700 ms | 0.775 s / 1.564 s / 3.161 s / 5.815 s | 1.4736 | 1.4892 / 66.1% | −0.1731 |
| Arm 2-a | 80 ms | 1.045 s | 1.054 s / 3.215 s / 6.104 s / 14.504 s | 1.4343 | 1.4744 / 61.3% | −0.1746 |
| Arm 2-b | 50 ms | 2.552 s | 2.632 s / 5.469 s / never / never | 1.4324 | 1.4757 / 57.3% | −0.2319 |

Arm 1 is the comparison winner. Both clean repeats brought the 1 s down stay to 1.079 s and 1.086 s, against 3.251 s on `diag-base`. Drop-10 took 630 ms and 700 ms, against 3.058 s. From 60.5 s to 65.0 s, mean Z was 1.4724 and 1.4736. The return plateaus sat at 1.4849 and 1.4892. The leftover integral at t = 60 was −0.1403 and −0.1731, smaller than `diag-base` at −0.2468, because opposing-sign unwind also acts during ordinary hunting on the 1.2 plateau. After the step it still unwound faster than the baseline, and the return plateau did not park low.

Arm 1-a’s 100 ms down stay of 21.228 s is a later excursion. The trailing 100 ms mean last left the band 21.227 s after t = 60. The 1 s stay on that same run was 1.079 s. Arm 1-b’s 100 ms down stay was 1.501 s.

Arm 2 kept more of the 1.2-plateau integral on Arm 2-b, −0.2319, close to the baseline −0.2468. It did not keep the step-down stay. The 1 s down stays were 2.413 s and 2.316 s. From 60.5 s to 65.0 s, mean Z was 1.4343 and 1.4324, with 60.4% and 64.0% of 10 ms samples below 1.42. The trough error is about 0.23, so the 0.16 gate is open only while Z is still well off 1.5. Once Z returns inside about 1.34–1.66, the leftover integral unwinds at the compiled rate. That is why `|integral|` crossed 0.10 at 1.054 s and 2.632 s, against 0.455 s and 0.775 s on Arm 1.

## Gate 0.12 follow-up

The directive invited a cleaner gate if 0.16 looked wrong. After Arm 2 missed the stay, two further `loadstep 90 1.2 30 60` runs used `GPUTRONIC_I_UNWIND=3.0` and `GPUTRONIC_I_UNWIND_ERR=0.12`.

`gate012-a` calibrated at 42,833,052 pulses/s. `gate012-c`, run as a replacement, calibrated at 41,241,112. Both are the slow plant, so they are not same-plant repeats of the 46 M confirmation. `gate012-b` stayed on the fast plant at 46,624,060. That run was clean: empty windows 0, longest pulse gap 8625 µs, no silence hold, every scored step ±1 SM.

On `gate012-b`, the 1 s down stay was 1.269 s. The 100 ms down stay was 25.123 s. Drop-10 took 330 ms. Integral at t = 60 was −0.2046. `|integral|` fell below 0.10 at 1.495 s and below 0.05 at 7.362 s, and never crossed 0.02 or 0 in the return window. From 60.5 s to 65.0 s, mean Z was 1.4500. Return plateau mean Z was 1.4734, 67.6% in band. The 0.12 gate kept more leftover integral than ungated k = 3 and still left a longer down stay than Arm 1.

## Winner hold and checks

The comparison winner is ungated `GPUTRONIC_I_UNWIND=3.0`. The 90 s hold and the winner checks printed `[I] i_unwind=3.0000 i_unwind_err=0.0000`.

The 90 s full-pipe hold at Z = 1.5 used `rate_ref` 46,228,084, n_ff 60.9, sms_per_u 25.1. admit=1. `integral_on_rail=0`. `plant=0`. Empty windows 0. Longest pulse gap 6672 µs. Three silence hold-and-resume pairs, no release. The scored window is 8 s to 90 s. Continuous mean Z was 1.4705, standard deviation 0.0598, 73.6% in band. Count 55.68 (54–62). Tick moves 1,347. Max step 1. Rate 31,487,464 pulses/s, 33.02 counted TFLOP/s. Z ran from 1.33728 to 1.76769. STATS mean Z 1.4690, `sm_moves` 1,509.

Back-to-back Gold checks followed that hold. The unset check left both new switches off. The winner check set `GPUTRONIC_I_UNWIND=3.0`. Transfer and Episode checks then ran on the winner. Gain and slew env vars were unset. The gate number is the CHECK mean. `z_cont` is the continuous mean. In-band share is the share of the last `n_cont` ticks inside the 0.08 band.

| Check | Result | CHECK mean | Continuous mean | In 0.08 band | Closed rate |
|---|---|---|---|---|---|
| Gold, unmodified `cb64501` | PASS | 1.478 | 1.495 | 70.1% | 354,305.7 pulses/s |
| Transfer, unmodified | PASS | 1.451 | 1.475 | 67.6% | 171,219.3 pulses/s, 5.6105 GFLOP/s |
| Episode, unmodified | PASS | 1.475 | 1.480 | 65.6% | 450,771.1 pulses/s, 14.7709 GFLOP/s |
| Gold, switches unset, new binary | PASS | 1.514 | 1.477 | 97.9% | 403,889.2 pulses/s |
| Gold, k = 3 | PASS | 1.450 | 1.473 | 98.7% | 404,317.8 pulses/s |
| Transfer, k = 3 | PASS | 1.516 | 1.483 | 97.0% | 177,234.5 pulses/s, 5.8076 GFLOP/s |
| Episode, k = 3 | PASS | 1.484 | 1.473 | 97.3% | 454,131.8 pulses/s, 14.8810 GFLOP/s |

Winner Gold free-run was 598,960.7 pulses/s. The back-to-back unset Gold free-run was 593,441.2 pulses/s. Transfer free-run was 254,914.2 pulses/s, 8.3530 GFLOP/s. Episode free-run was 672,173.5 pulses/s, 22.0258 GFLOP/s. Winner Gold dyno R² was 0.9941. Transfer R² was 0.9952. Episode R² was 0.8747. All three winner checks finished with `plant=0`, empty windows 0, and `integral_on_rail=0`. Gold, Transfer, and Episode winner checks printed no silence release. Transfer printed one silence hold-and-resume pair. Every scored check step was ±1 SM.

The back-to-back Gold continuous means stayed close: 1.477 unset and 1.473 at k = 3. The sparse CHECK mean moved from 1.514 to 1.450. The winner gate still passed: tach OK, Z sane, rate sane, track OK, useful drop YES, err 0.050. Free-run on those two checks stayed in the same group, 593 k and 599 k pulses/s. `make host-check` printed `host-check PASS` after the winner campaign.

## Power, clocks, silence, and plant change

| Run | Power | Die | SM clock |
|---|---|---|---|
| diag-base | 187.6 W (69.8–214.9) | 48–62 °C | 2,835–2,895 MHz |
| Arm 1-a | 190.3 W (165.2–215.5) | 56–64 °C | 2,835–2,887 MHz |
| Arm 1-b | 189.8 W (167.3–217.0) | 58–65 °C | 2,835–2,880 MHz |
| Arm 2-a | 189.7 W (68.7–216.8) | 58–64 °C | 2,835–2,895 MHz |
| Arm 2-b | 190.4 W (158.9–214.4) | 57–64 °C | 2,835–2,887 MHz |
| hold, k = 3 | 183.6 W (81.8–210.9) | 53–62 °C | 2,722–2,887 MHz |
| Gold check, unset | 70.4 W (65.1–72.0) | 46–51 °C | 2,895 MHz |
| Gold check, k = 3 | 68.6 W (68.1–69.2) | 44–46 °C | 2,895 MHz |
| Transfer check, k = 3 | 68.0 W (65.2–68.9) | 41–44 °C | 2,895–2,910 MHz |
| Episode check, k = 3 | 67.2 W (59.9–68.3) | 40–41 °C | 2,910 MHz |

When the logger stopped, the card was idle at 44 °C. A later idle query read 42 °C.

Silence hold-and-resume pairs: diag-base 2, Arm 1-a 4, Arm 1-b 2, Arm 2-a 2, Arm 2-b 2, hold 3, Transfer winner 1. No scored run released to 82. No scored run printed `[PLANT]`. Every scored run printed `plant=0` and `integral_on_rail=0`. Empty windows were 0.

## What this says

The leftover-integral diagnosis still holds on this session’s unmodified baseline. At the trough, leftover negative integral was larger than P. Drop-10 took 3.058 s, and the 1 s down stay was 3.251 s.

Ungated opposing-sign unwind at k = 3 repeated on two clean load steps at one plant rate. The 1 s down stay was 1.079 s and 1.086 s. Drop-10 stayed under 1 s. The return plateaus sat at 1.4849 and 1.4892. Every scored step stayed ±1 SM. The 1.2 plateau still lost some leftover integral to ordinary hunting, and the return plateau did not park low.

The 0.16 gate kept more of that plateau integral and gave the step-down crawl back. Both clean repeats stayed above 2.3 s on the 1 s down stay. A 0.12 follow-up on the one clean 46 M run stayed at 1.269 s, still slower than ungated k = 3. The later 0.12 runs landed on the 41–43 M plant and are not confirmation repeats.

The winner hold stayed quiet: 73.6% in band, 1,347 tick moves, ±1 SM. Mean Z was 1.4705.

Do not land k = 3. The two clean load steps confirm the step-down repair. The back-to-back Gold CHECK mean still moved, from 1.514 unset to 1.450 at k = 3, while the continuous means stayed 1.477 and 1.473. The gate at 0.16 did not keep the stay. Those gaps are enough to keep the compiled defaults on `main` at `cb64501`.
