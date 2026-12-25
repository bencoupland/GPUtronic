# Integral clamp and Ki on the full-pipe load step, 2026-12-25

Branch `test-results/2026-12-25_integral-ki`, started from `f1d135d`. The code before this pass is the same as `main` at `53cc503`, plus the thirty-seventh load-step report. Worktree `/tmp/gputronic-integral-ki`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-25_integral-ki/`. The card is an RTX 5080, driver 595.112.07, built with CUDA 12.8, `sm_120`. The display stayed Enabled. The card stayed on the riser. PCIe stayed gen 3 x16. No run was stopped for temperature. The die logger ran from 40 °C to 62 °C. Kp stayed 0.55. Kd stayed 0. The deadband stayed 0.08. The P-term is the original `53cc503` term, with no smooth deadband. The 82-block launch and floor 2 were not changed. Admission, the side count, `total_work_pulses`, the Kalman observer, the silence rule, and both plant-change rules were not changed. The check gates were not changed. This branch is not merged to `main`.

The thirty-eighth pass asked for two law changes, then the same full-pipe load step as `f1d135d`. `GPUTRONIC_LAW_INTEGRAL_SMS_FRAC` and `GPUTRONIC_GOLD_INTEGRAL_SMS_FRAC` moved from `0.04f` to `0.20f`. Ki moved from 0.08 to 0.35. Both knobs moved together. The host test that asserts the scaled clamp was updated. `make host-check` printed `host-check PASS`. That line is the CPU law test. Every other number below is from the RTX 5080 unless a line says it is modelled.

The plant switches were the same as `f1d135d`: `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, and `GPUTRONIC_WORK_LOAD=1`. The two scored load steps are `loadstep 90 1.2 30 60` at `GPUTRONIC_TARGET_Z=1.5`. Scale 1.2 changes the independent-FMA rounds from 512 to 614, and every batch still pulses. One pulse is then 1,257,472 counted FLOPs, against 1,048,576 at scale 1.0. The campaign also ran one 90 s flat full-pipe hold at Z = 1.5, and the Gold, Transfer, and Episode checks at Z = 1.5.

A short smoke, `loadstep 18 1.2 8 14`, confirmed the plant moved and that the new defaults printed. The run printed Ki 0.3500 and `max integral correction 16.40 SMs of 82`. From 4.0 s to 7.5 s the mean pulse rate was 28,966,799 pulses/s. From 10.0 s to 13.5 s it was 26,291,642 pulses/s. The ratio is 1.102. The smoke `rate_ref` was 43,210,560 pulses/s.

The campaign ran from 14:58:31 to 15:06:15 local time. Schedule time is the 10 ms CSV. The tick CSV starts at kernel launch, about 3.00 s before schedule t = 0. `z_cont` below is the mean of `z_hat` on every control tick in the named window. The 0.08 band is `|z_hat - 1.5| <= 0.08`. The trailing 1 s mean is that same continuous Z averaged over the previous second.

## The plant rate sat in a lower group

Yesterday's long load steps calibrated `rate_ref` at 46,284,936 and 46,207,768 pulses/s. Today's long runs calibrated 42,722,260 and 42,481,488. The flat hold calibrated 42,371,956. The SM clock on the busy plateaus stayed between 2,835 and 2,887 MHz, the same neighbourhood as yesterday, so this is a plant-rate group change and not a clock drop. Z is formed from each run's own `rate_ref`. The Z comparison with `f1d135d` and `d682de2` still holds. Absolute pulse rates and counted TFLOP/s do not.

## Admission

Both long runs and the flat hold admitted. Each printed Ki 0.3500 and 16.40 SMs of integral authority. `integral_on_rail` was 0 on all three heavy runs. The side count matched the mapped pulses, `gap=0`. Empty 8 ms windows were 0.

| Run | `rate_ref` | Table n=61 / 41 / 20 / 2 | admit | n_ff | sms_per_u | integral clamp |
|---|---|---|---|---|---|---|
| load a | 42,722,260 | 31.70M / 21.86M / 10.43M / 1.05M | 1 | 56.0 | 33.0 | 1.420 |
| load b | 42,481,488 | 32.07M / 21.78M / 10.48M / 1.04M | 1 | 55.4 | 31.9 | 1.468 |
| flat hold | 42,371,956 | 32.14M / 21.71M / 10.59M / 1.05M | 1 | 55.3 | 31.6 | 1.483 |

The longest control-tick gap was 8,336 µs on load a, 7,288 µs on load b, and 7,090 µs on the flat hold.

## The step up walked back into the band

On both runs the scale changed at 30.000 s. Continuous Z left the 0.08 band 3 ms later on run a and 19 ms later on run b. A tick re-entered the band 11 ms later on run a and 244 ms later on run b. Those first returns were chatter. Tick Z did not then stay inside the band for 1 s. The ordinary hold does not do that either.

The trailing 1 s mean first re-entered the band 12.987 s after the step on run a and 16.246 s on run b. It left again within about 80 ms, then stayed inside from 13.220 s on run a and 16.305 s on run b, through the end of the 1.2 plateau. Yesterday the trailing 1 s mean never re-entered. The last second of that plateau was mean Z 1.6047 and 1.6044. Today it was 1.5382 and 1.5496.

| Run | Left the band | First tick back in the band | Stayed in the band for 1 s | Trailing 1 s mean stayed in the band | Last second of the 1.2 plateau |
|---|---|---|---|---|---|
| a | 3 ms | 11 ms, one chatter tick | no | 13.220 s | mean Z 1.5382, 77.2% in band, 63.53 SMs |
| b | 19 ms | 244 ms | no | 16.305 s | mean Z 1.5496, 67.6% in band, 63.51 SMs |

The first half-second after the step sat at mean Z 1.657 on run a and 1.653 on run b. The next half-seconds stayed near 1.65. The one-second means then walked down. On run a the 42–43 s mean was 1.5797. On run b the 46–47 s mean was 1.5741. A 30 s plateau was long enough for that walk to finish inside the band.

Peak continuous Z on the 1.2 plateau was 1.915 at 30.34 s on run a, and 1.787 at 33.28 s on run b. In the first 200 ms the peak was 1.748 on run a and 1.727 on run b. Yesterday those first-200 ms peaks were 1.797 and 1.870, and the plateau peaks were 1.914 and 1.906. Peak `active_sms` on the 1.2 plateau was 65 on both runs, at 57.22 s on run a and 51.68 s on run b. The pre-step hold had been using about 54 to 55 SMs.

The integral did not reach the new rail. Run a ended the 1.2 plateau at −0.513, against a clamp of 1.420. Run b ended at −0.576, against 1.468. The last 15 s mean error was 0.052 on run a and 0.059 on run b, inside the 0.08 deadband, so the integral froze before it used the 16.4 SM budget. The wider clamp was not the binding limit on these two runs. The count still rose from about 55 SMs to about 63, and the mean came back toward 1.5.

## The step down undershot, then walked back

The scale returned to 1.0 at 60.000 s. Continuous Z left the band 20 ms later on run a and 10 ms later on run b. A tick re-entered 29 ms later on run a and 17 ms later on run b. Tick Z did not stay inside the band for 1 s.

The trailing 1 s mean first re-entered 10.316 s after the step on run a and 11.040 s on run b. It stayed inside from 11.092 s on run a. On run b it chattered at the band edge and stayed inside only from 14.227 s. Yesterday the trailing 1 s mean was inside the band at the end of the first second, because the 1.2 plateau was still parked high and the step down dropped Z toward 1.5. Today the 1.2 plateau had already walked back into the band, so the same step down dropped Z through the request.

The lowest continuous Z after the step down was 1.275 at 61.73 s on run a, and 1.266 at 60.46 s on run b. Yesterday the lows were about 1.370 and 1.363. In the first 200 ms the lowest Z was 1.304 on run a and 1.336 on run b. The lowest count in that 200 ms was 58 on run a and 59 on run b. Over the whole return, the count used 55 to 64 on run a and 55 to 63 on run b.

The return hold did not restore the first plateau at once. From 62 s to 90 s the continuous mean was 1.431 on run a and 1.429 on run b. Yesterday those means were 1.437 and 1.438. The first plateau, 8 s to 30 s, had been 1.490 and 1.491. In-band share on the return was 59.0% and 56.7%, against 37.1% and 36.7% yesterday, and against 84.7% and 85.2% on today's first plateau. Most of the missing ticks sat below 1.42: 41.0% on run a and 43.3% on run b.

The last 15 s of the return were closer. Run a: mean Z 1.4489, 72.4% in band, count 56.21. Run b: mean Z 1.4466, 70.9% in band, count 56.16. The last second was 1.4647 and 1.4652. On run a the integral was −0.513 at 60 s and −0.154 at 90 s. On run b it was −0.576 at 60 s and −0.200 at 90 s. The unwind is faster than yesterday's −1.082 to −0.563 over the same 30 s, and it is still not finished at 90 s.

## Each plateau

The first plateau is 8–30 s, after the opening settle and before the step. The 1.2 plateau is 32–60 s, two seconds after the step up. The return plateau is 62–90 s, two seconds after the step down. `sm_moves` counts a change of `active_sms` from one control tick to the next.

| Run | Plateau | Continuous mean | Ticks | In 0.08 band | Count | Rate | Counted TFLOP/s | SM moves |
|---|---|---|---|---|---|---|---|---|
| a | 1.0, 8–30 s | 1.4899 | 353,822 | 84.7% | 54.75 (53–58) | 28,712,666 pulses/s | 30.11 | 376 |
| a | 1.2, 32–60 s | 1.5764 | 447,460 | 54.0% | 62.02 (58–65) | 27,137,402 pulses/s | 34.12 | 1,422 |
| a | 1.0, 62–90 s | 1.4312 | 446,663 | 59.0% | 56.94 (55–60) | 29,889,816 pulses/s | 31.34 | 921 |
| b | 1.0, 8–30 s | 1.4912 | 356,494 | 85.2% | 54.00 (52–62) | 28,526,591 pulses/s | 29.91 | 393 |
| b | 1.2, 32–60 s | 1.5837 | 471,279 | 47.9% | 61.70 (57–65) | 26,859,849 pulses/s | 33.78 | 1,555 |
| b | 1.0, 62–90 s | 1.4285 | 623,437 | 56.7% | 56.91 (55–60) | 29,775,692 pulses/s | 31.22 | 920 |

Yesterday's 1.2 plateau means were 1.6250 and 1.6302, with 23.5% and 21.1% in band, and counts near 60.1 and 60.4. Today's 1.2 plateau is closer to 1.5, with a higher in-band share, and the count sits about two SMs higher.

The last 15 s of the 1.2 plateau: run a mean Z 1.5523, 70.3% in band, count 62.96 (59–65), 466 moves. Run b: mean Z 1.5592, 64.4% in band, count 62.82 (59–65), 490 moves. Yesterday those last-15 s means were 1.6132 and 1.6159.

Pulse rate fell on the 1.2 plateau, and counted FLOP/s rose. The pulse does more work at 614 rounds, and the controller turned on about eight more SMs. Z is formed from the pulse rate and the pre-step `rate_ref`.

STATS mean Z, which includes the settle and all three plateaus, was 1.4999 on run a and 1.4941 on run b. STATS `sm_moves` was 3,196 and 3,334. STATS `active_sms` printed 47..66 and 47..65. After schedule t = 1 s, run a used 53 through 65 and run b used 52 through 65. The wider STATS range is the opening of the closed loop.

Load b had a brief Z spike to 1.908 at 14.12 s, on the first plateau. `|z_hat - 1.5|` stayed above 0.40 for 6.9 ms, so the Z plant rule did not fire.

## Flat hold beside `d682de2`

One 90 s full-pipe hold commanded Z = 1.5. From 8 s to 90 s the continuous mean was 1.4919 over 1,990,432 ticks, with 85.4% of ticks inside the 0.08 band. The count sat between 51 and 59, mean 53.94. The hold made 1,409 SM moves. The pulse rate was 28,439,352 pulses/s, 29.82 counted TFLOP/s. STATS mean Z was 1.4918. Continuous Z ranged from 1.3434 to 1.7843. The integral stayed between 0.008 and 0.112, and ended at 0.112. `integral_on_rail` was 0.

Yesterday's two landed-law holds, from 8 s to 90 s, sat at continuous means 1.4656 and 1.4745, with 67.0% and 76.7% in band, counts 55.80 and 55.43, and 2,258 and 2,691 moves. Today's mean is closer to 1.5, the in-band share is higher, and the move count is lower. The step sizes are larger. Today's hold steps were mostly 3 SMs, with many 1 SM and 4 SM steps: −4 appeared 121 times, −3 384 times, −1 206 times, +1 173 times, +3 362 times, and +4 143 times. The `d682de2` hold on run a was mostly 1 and 2 SMs. Run b mixed 1 SM steps with 3 and 4 SM steps. The faster Ki moves the count in bigger steps when Z leaves the band.

Every one-second mean from 8 s through 89 s sat inside the 0.08 band. The last second, 89–90 s, sat at mean Z 1.4333. The hold did not slowly oscillate around 1.5.

## Checks

The checks command Z = 1.5. The gate number is still the CHECK mean. `z_cont` is the continuous mean over the same span. In-band share is the share of those continuous ticks inside the 0.08 band. The window was taken as the last match to the printed `z_cont` and `n_cont`, and that match ended at the CSV end.

| Check | Result | CHECK mean | Continuous mean | Continuous ticks | In 0.08 band | Closed rate | Empty windows |
|---|---|---|---|---|---|---|---|
| Gold | PASS | 1.490 | 1.467 | 390,179 | 90.5% | 385,044 pulses/s | dyno 0 of 1656; closed 0 of 2566 |
| Transfer | PASS | 1.455 | 1.464 | 451,587 | 89.5% | 177,725 pulses/s, 5.824 GFLOP/s | dyno 0 of 3488; closed 0 of 3263 |
| Episode | PASS | 1.480 | 1.466 | 311,617 | 90.0% | 456,244 pulses/s, 14.950 GFLOP/s | dyno 0 of 3486; closed 0 of 3262 |

Gold free-run was 562,482 pulses/s. Transfer free-run was 257,798 pulses/s, 8.448 GFLOP/s. Episode free-run was 669,846 pulses/s, 21.950 GFLOP/s. All three admitted the table. All three finished with `plant=0`. Gold dyno R² was 0.9933. Transfer R² was 0.9946. Episode R² was 0.8740. The side count matched the mapped pulses on Gold, `gap=0`. Gold `integral_on_rail` was 0. The Gold count on the check sat between 50 and 55.

The same window match on the `d682de2` check CSVs gives in-band shares of 36.5% on Gold, 68.3% on Transfer, and 81.1% on Episode. Those landed-law checks sat at continuous means 1.403, 1.454, and 1.459. Today's means sit nearer 1.47, and a larger share of ticks sit inside the band. The Gold CHECK mean against the 1.5 target is 1.490.

## Power, clocks, silence, and plant change

On the busy plateaus the board drew about 178–179 W at scale 1.0 and about 185 W at scale 1.2. The die sat at 58–61 °C. The SM clock sat between 2,835 and 2,887 MHz. No sample raised a power or thermal slowdown reason. Utilization stayed at 100% while the kernel ran. The logger peak was 206.05 W and 62 °C, during the campaign as a whole. After the campaign the card was idle at 42 °C, about 41 W, display Enabled.

| Run | Window | Power | Die | SM clock |
|---|---|---|---|---|
| a | 8–30 s | 177.77 W (177.33–178.16) | 58–59 °C | 2,850–2,880 MHz |
| a | 32–60 s | 185.28 W (182.26–187.15) | 59–61 °C | 2,850–2,872 MHz |
| a | 62–90 s | 180.82 W (179.33–183.06) | 59–60 °C | 2,850–2,880 MHz |
| b | 8–30 s | 178.81 W (178.15–179.20) | 59–60 °C | 2,880 MHz |
| b | 32–60 s | 185.12 W (182.57–187.06) | 60–61 °C | 2,835–2,872 MHz |
| b | 62–90 s | 180.80 W (179.24–182.76) | 59–61 °C | 2,835–2,865 MHz |
| flat | 8–90 s | 178.46 W (148.57–179.42) | 57–61 °C | 2,842–2,887 MHz |

The light checks drew about 66–69 W. Gold sat at 45–49 °C, Transfer at 42–45 °C, and Episode at 40–42 °C.

`[PLANT]` did not print. Both load steps and the flat hold finished with `plant=0`. The step rode through on the PI. It did not re-admit.

The Z rule waits until continuous Z has stayed more than 0.40 away from 1.5 for 1.0 s. On the step up, `|z_hat - 1.5|` exceeded 0.40 for 7.3 ms on run a. Run b's step-up peak stayed inside 0.40. The load-b first-plateau spike lasted 6.9 ms. Those spikes were far shorter than 1.0 s, so the rule did not fire. The collapse rule did not fire. The closed rate stayed near 27 million pulses/s on the heavy plateau, far above one quarter of `rate_ref`. `rate_ref` stayed at the pre-step calibration for the whole run.

Load a printed one `[SILENCE]` hold and resume, at n=59, integral 0.0254, with a 2 ms gap, around schedule t = 30–31 s, just after the step up. Load b printed three pairs: n=53 around 14–15 s, n=52 around 29–30 s, and n=62 around 51–52 s. The flat hold printed one pair, at n=53, around 86–87 s. None of them released to 82. The longest pulse gap stayed under 9 ms, short of the 40 ms release. The step itself did not produce a silence release.

## What the walk rate would be if the deadband stayed open

This paragraph is modelled from the printed gains and the measured slope. It is not a second hardware run.

At Ki 0.35 and `sms_per_u` 33, a Z error of 0.12 walks the integral correction at about 1.4 SMs per second. At Ki 0.08 the same error walks about 0.32 SMs per second. The directive's 0.15 to 0.25 error band, at the same slope, is about 1.7 to 2.9 SMs per second. The measured step-up walk was slower than that open-deadband figure. Continuous Z kept re-entering the 0.08 band, and each re-entry froze the integral. The count still reached about 63 SMs, and the trailing mean stayed inside the band after 13 to 16 s.

## What this says

The wider clamp and the faster Ki admit the full-pipe plant, hold a flat Z = 1.5 request near 1.49, and bring the 1.2 plateau back into the 0.08 band inside a 30 s step. The trailing 1 s mean stayed inside from about 13 s on run a and 16 s on run b. Yesterday that mean never re-entered, and the plateau sat near 1.63.

The same pair makes the return worse in the first seconds. The step down undershot to about 1.27, and the trailing mean took about 11 s on run a and 14 s on run b to stay back inside the band. Yesterday the return mean re-entered within the first second, then sat near 1.44. Today's return plateau means, 1.431 and 1.429, are close to yesterday's. The in-band share is higher. The new miss is the deeper undershoot and the slower return of the one-second mean.

The integral never reached the 16.4 SM rail. On these runs the extra clamp width was spare authority. The measured change is the faster integral, working with the unchanged deadband.

Kd stayed 0, as ordered. Yesterday there was no overshoot around 1.5, only a parked high hold. Today the step up still peaks near 1.79 to 1.92, and the step down now bottoms near 1.27. That is a miss on both sides of the request. A derivative term is a candidate for a later pass. This measurement does not turn it on, and it does not show that Kd would shorten either walk.

Ki 0.20 and Ki 0.25 were not run. The flat hold did not slowly oscillate around 1.5, and the step-up peak was not worse than yesterday. The open comparison is the return undershoot, which a lower Ki might shrink and a slower walk might lengthen.

Kp stayed 0.55. The clamp fraction and Ki on this branch are 0.20 and 0.35. `main` stays at fraction 0.04 and Ki 0.08.

## What this does not show

This pass changes only the integral fraction and Ki, plus the host test and the live default lines in the README and the function frame. It does not separate those two knobs. It does not run Ki 0.20 or 0.25. It does not turn Kd on. It does not test a clock drop or a competing GPU load. It does not blank the display. The 46 million `rate_ref` group from yesterday did not appear, so the absolute rates are not a repeat of `f1d135d` or `d682de2`. The results branch stays off `main`.
