# Fast recovery on the full-pipe load step, 2026-12-25

Branch `test-results/2026-12-25_fast-recovery`, started from `main` at `723aa25`. Worktree `/tmp/gputronic-fast-recovery`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-25_fast-recovery/`. The card is an RTX 5080, driver 595.112.07, built with CUDA 12.8, `sm_120`. The card stayed on the riser. Busy samples stayed on PCIe gen 3 x16. The link dropped to gen 2 and gen 1 only in the idle gap after 15:57:23. No run was stopped for temperature. The die logger ran from 36 °C to 63 °C. The deadband stayed 0.08. The integral fraction stayed 0.20, 16.40 SMs of 82. The 82-block launch and floor 2 were not changed. Admission, the side count, `total_work_pulses`, the Kalman observer, the silence rule, and both plant-change rules were not changed. The check gates were not changed. Compiled Kp, Ki, and Kd stayed 0.55, 0.35, and 0. This branch is not merged to `main`.

The thirty-ninth pass asked for an aggressive gain ladder on the same full-pipe load step, aiming to cut recovery from 11–16 s toward sub-second or about 100 ms. The plant switches were `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, and `GPUTRONIC_WORK_LOAD=1`. The scored load steps are `loadstep 90 1.2 30 60` at `GPUTRONIC_TARGET_Z=1.5`. Scale 1.2 changes the independent-FMA rounds from 512 to 614, and every batch still pulses.

Gains for one run were set with test-only `GPUTRONIC_KP`, `GPUTRONIC_KI`, and `GPUTRONIC_KD`. Unset keeps the compiled gains. A `run` CLI Kp or Ki still wins. `make host-check` printed `host-check PASS`. That line is the CPU law test. Every other number below is from the RTX 5080 unless a line says it is modelled.

The campaign ran from 15:29:06 to 16:02:09 local time. Schedule time is the 10 ms CSV. The tick CSV starts at kernel launch, about 3.00 s before schedule t = 0. `z_cont` below is the mean of `z_hat` on every control tick in the named window. The 0.08 band is `|z_hat - 1.5| <= 0.08`. The trailing 100 ms mean and the trailing 1 s mean are that same continuous Z averaged over the previous window. "Stay" means the trailing mean entered the band and was still inside at the end of that step window.

## The metal did not give a 100 ms recovery

Step 1, Kp 1.0, Ki 1.5, Kd 0, was not clean. The first plateau still jumped 6 to 10 SMs, and tick Z never stayed inside the 0.08 band for 1 s. Step 2, Kp 1.5 and Ki 3.5, was not run. The directive allowed that step only if step 1 was clean and damped.

Kd 0.05 and Kd 0.40 were tried on the step-1 pair. Neither one damped the ring into a quiet hold. Kd 0.40 made more SM moves and reached 82 SMs.

A 2 ms rate window was not run. No pair recovered cleanly, and the remaining delay was seconds of walk and chatter. The 8 ms window and the 27 ms EMA were not the limit that kept recovery above 100 ms.

The fastest trailing 1 s stay on the step up was 1.46 s, on the first step-1 run. The repeat stayed inside from 2.35 s. That is faster than this afternoon's compiled-law load step, which stayed inside from 5.66 s, and faster than this morning's 13–16 s. It is not 100 ms, and it is not a quiet hold.

## The plant rate moved during the afternoon

This morning's thirty-eighth load steps calibrated `rate_ref` at 42,722,260 and 42,481,488 pulses/s. This afternoon's runs sat in more than one group. The first step-1 run calibrated 43,694,852. The later step-1 repeat calibrated 42,127,072. The same-session compiled-law load step calibrated 49,677,304, with scatter 555,756. The compiled-law flat hold calibrated 41,199,368. Z is formed from each run's own `rate_ref`. The Z comparison still holds. Absolute pulse rates and counted TFLOP/s do not.

The same-session compiled-law load step is the recovery baseline for this afternoon. This morning's 13–16 s walk is the baseline named in the directive. Both are reported. They are not the same plant state.

## Smoke

A short smoke, `loadstep 18 1.2 8 14`, ran at Kp 1.0, Ki 1.5, Kd 0. It printed those gains, admit=1, and `max integral correction 16.40 SMs of 82`. `rate_ref` was 40,525,316 pulses/s. From 4.0 s to 7.5 s the mean pulse rate was 27,520,942 pulses/s. From 10.0 s to 13.5 s it was 26,695,864 pulses/s. The ratio is 0.970. The pulse rate fell. At 8.000 s the scale went to 1.2, Z rose to 1.736, and the count went from 55 to 59. By 9.0 s Z was 1.518. The old smoke gate, written for the slower law, asked the 1.2 rate to stay below 0.95 of the 1.0 rate. That gate failed because the faster loop had already pulled the rate back. The long step was run after that check.

## Admission on the scored runs

Every scored heavy run admitted. `integral_on_rail` was 0. The side count matched the mapped pulses, `gap=0`. Empty 8 ms windows were 0. `[PLANT]` did not print.

| Run | Gains | `rate_ref` | admit | n_ff | sms_per_u | integral clamp |
|---|---|---|---|---|---|---|
| step 1 a | 1.0 / 1.5 / 0 | 43,694,852 | 1 | 52.5 | 35.4 | 0.309 |
| step 1 b | 1.0 / 1.5 / 0 | 42,127,072 | 1 | 55.2 | 32.5 | 0.337 |
| compiled law | 0.55 / 0.35 / 0 | 49,677,304 | 1 | 56.1 | 31.3 | 1.498 |
| Ki 1.5 a | 0.55 / 1.5 / 0 | 46,946,324 | 1 | 55.8 | 30.0 | 0.365 |
| Ki 1.5 b | 0.55 / 1.5 / 0 | 41,718,616 | 1 | 56.1 | 32.7 | 0.334 |
| flat, compiled | 0.55 / 0.35 / 0 | 41,199,368 | 1 | 55.1 | 32.2 | 1.457 |
| flat, step 1 | 1.0 / 1.5 / 0 | 41,747,668 | 1 | 55.3 | 34.6 | 0.316 |

## Step 1 recovered in about 1.5 to 2.3 s, and the count rang

On both step-1 runs the scale changed at 30.000 s. Continuous Z left the 0.08 band 19 ms later on run a and 17 ms later on run b. A tick re-entered 83 ms later on run a and 89 ms later on run b. Those first returns were chatter. Tick Z did not then stay inside the band for 1 s.

| Run | Left | First tick back | Trailing 100 ms stay | Trailing 1 s stay | Last second of the 1.2 plateau |
|---|---|---|---|---|---|
| step 1 a | 19 ms | 83 ms | 2.382 s | 1.456 s | mean Z 1.4946, 81.3% in band, 61.97 SMs |
| step 1 b | 17 ms | 89 ms | 6.063 s | 2.348 s | mean Z 1.5121, 86.2% in band, 58.08 SMs |
| compiled law, this afternoon | 20 ms | 3.804 s | 29.590 s | 5.660 s | mean Z 1.5503, 95.1% in band, 64.05 SMs |

This morning's compiled-law trailing 1 s mean stayed inside from 13.220 s on run a and 16.305 s on run b.

The first half-second after the step sat at mean Z 1.5989 on step 1 a, 1.6122 on step 1 b, and 1.6613 on this afternoon's compiled law. By 34.5–35.0 s those means were 1.5307, 1.5711, and 1.5856.

Peak continuous Z after the step up was 1.790 at 30.182 s on run a, and 1.759 at 30.190 s on run b. This afternoon's compiled law peaked at 1.861 at 30.481 s. Peak `active_sms` on the 1.2 plateau was 70 on run a and 66 on run b. The compiled-law peak was 67.

The integral did not reach the rail. Run a ended the 1.2 plateau at −0.192, against a clamp of 0.309. Run b ended at −0.082, against 0.337.

The first plateau on step 1 was the noisy one. Run a: mean Z 1.4789, 80.5% in band, count 51.59 (48–61), 968 moves. The steps included −8 27 times, −7 38 times, −6 96 times, +6 62 times, +7 74 times, and +8 20 times. Run b: mean Z 1.4781, 73.4% in band, count 52.27 (47–61), 867 moves, with the same 6 to 10 SM steps. This afternoon's compiled law, on its first plateau, sat at mean Z 1.4894, 97.1% in band, count 55.29 (55–60), 79 moves, mostly 1, 3, and 4 SM steps.

## The step down

The scale returned to 1.0 at 60.000 s. Continuous Z left the band 2 ms later on step 1 a and on the first tick of step 1 b. A tick re-entered 98 ms later on run a and 7 ms later on run b. Tick Z did not stay inside the band for 1 s on run a. On run b a tick stay of 1 s first appeared at 13.574 s.

| Run | Trailing 100 ms stay | Trailing 1 s stay | Lowest Z | Return plateau 62–90 s |
|---|---|---|---|---|
| step 1 a | 6.083 s | 3.293 s | 1.299 at 60.173 s | mean Z 1.4653, 74.1% in band, 51.98 SMs |
| step 1 b | 16.295 s | 2.261 s | 1.318 at 60.085 s | mean Z 1.4516, 84.8% in band, 49.36 SMs |
| compiled law, this afternoon | 6.347 s | 3.254 s | 1.367 at 60.593 s | mean Z 1.4445, 87.0% in band, 57.36 SMs |

This morning the compiled-law trailing 1 s mean stayed inside from 11.092 s on run a and 14.227 s on run b, and the lows were about 1.275 and 1.266.

On step 1 b the last 15 s of the return were quiet: mean Z 1.4534, 95.5% in band, 58 moves. The return can settle. The first plateau on that same run did not.

## Each plateau on the two step-1 runs and the afternoon compiled law

The first plateau is 8–30 s. The 1.2 plateau is 32–60 s. The return plateau is 62–90 s. `sm_moves` counts a change of `active_sms` from one control tick to the next.

| Run | Plateau | Continuous mean | In 0.08 band | Count | Rate | Counted TFLOP/s | SM moves |
|---|---|---|---|---|---|---|---|
| step 1 a | 1.0, 8–30 s | 1.4789 | 80.5% | 51.59 (48–61) | 29,594,447 pulses/s | 31.03 | 968 |
| step 1 a | 1.2, 32–60 s | 1.5094 | 80.2% | 60.66 (53–70) | 29,006,026 pulses/s | 36.47 | 1,252 |
| step 1 a | 1.0, 62–90 s | 1.4653 | 74.1% | 51.98 (48–61) | 29,869,266 pulses/s | 31.32 | 1,126 |
| step 1 b | 1.0, 8–30 s | 1.4781 | 73.4% | 52.27 (47–61) | 28,551,948 pulses/s | 29.94 | 867 |
| step 1 b | 1.2, 32–60 s | 1.5105 | 82.9% | 58.52 (53–66) | 27,937,129 pulses/s | 35.13 | 939 |
| step 1 b | 1.0, 62–90 s | 1.4516 | 84.8% | 49.36 (47–59) | 29,041,827 pulses/s | 30.45 | 377 |
| compiled | 1.0, 8–30 s | 1.4894 | 97.1% | 55.29 (55–60) | 33,366,010 pulses/s | 34.99 | 79 |
| compiled | 1.2, 32–60 s | 1.5672 | 81.1% | 63.27 (60–67) | 31,711,659 pulses/s | 39.88 | 238 |
| compiled | 1.0, 62–90 s | 1.4445 | 87.0% | 57.36 (57–62) | 34,402,700 pulses/s | 36.07 | 151 |

This morning's compiled-law 1.2 plateau means were 1.5764 and 1.5837, with 54.0% and 47.9% in band. This afternoon's compiled-law 1.2 plateau sat at 1.5672. Step 1 brought that plateau closer to 1.5, at 1.5094 and 1.5105.

STATS mean Z was 1.4845 on step 1 a, 1.4826 on step 1 b, and 1.5018 on the afternoon compiled law. STATS `sm_moves` was 3,974, 2,715, and 613. STATS `active_sms` printed 35..78, 39..82, and 47..67. The wider step-1 range includes the opening of the closed loop. On step 1 b the closed count after the start still used 47 through 66 on the scored plateaus.

## Kd did not clean the ring

`dzdt` on the step-1 first plateau had median absolute value 0.043 and 90th percentile 0.166. Kd 0.05 makes a D term of about 0.008 at that 90th percentile, small beside a P term of 0.10 at the deadband edge. Kd 0.40 makes a D term of about 0.066, comparable to that P term. Both runs used Kp 1.0 and Ki 1.5.

| Run | Kd | Trailing 1 s stay, up / down | STATS moves | First plateau moves | First plateau steps |
|---|---|---|---|---|---|
| step 1 a | 0 | 1.456 s / 3.293 s | 3,974 | 968 | many 6 to 10 SM |
| Kd 0.05 | 0.05 | 2.021 s / 3.209 s | 3,059 | 785 | still 6 to 9 SM |
| Kd 0.40 | 0.40 | 2.011 s / 3.078 s | 4,301 | 975 | 7 to 14 SM, count reached 82 |

Kd 0.05 cut the move count and did not remove the large steps. The trailing 1 s stay on the step up was slower than Kd 0. The tick still never stayed in band for 1 s. Kd 0.40 raised the move count, widened the first-plateau count to 51–68, and hit 82 SMs at 39.656 s. The D term acts only while `|Z - 1.5|` is outside 0.08. Inside the deadband the count is held and the derivative is not applied.

## The bracket, and Ki with the compiled Kp

Kp 0.75 and Ki 0.80 sat between the compiled law and step 1. The trailing 1 s mean stayed inside from 8.224 s on the step up and 8.558 s on the step down. The first plateau made 723 moves, with many 4 and 5 SM steps, and 76.6% of ticks in band. That pair was slower than step 1 and noisier than this afternoon's compiled law.

Kp 0.55 and Ki 1.5 kept the compiled P term. The first run recovered the trailing 1 s mean in 3.504 s up and 4.443 s down. The first plateau made 486 moves, mostly 1 and 3 SM steps, count 54–60. The repeat, at `rate_ref` 41,718,616, recovered in 3.067 s and 3.727 s, and the first plateau made 843 moves with many 4 SM steps, 75.0% in band. The quiet first run did not repeat.

Kp 0.75 and Ki 1.5 recovered in 2.630 s and 3.978 s. The first plateau used 5 and 6 SM steps, and STATS `active_sms` printed 41..82.

Kp 0.55 and Ki 2.5 recovered in 2.172 s and 2.696 s. The first plateau sat at 75.2% in band, with 791 moves and many 3 and 4 SM steps. Ki 3.5 was not run. Ki 2.5 had already started to spend the first-plateau hold, and step 1 had already shown that the faster pair rings.

| Run | Kp | Ki | Kd | Trailing 1 s stay, up / down | First plateau in band | First plateau moves |
|---|---|---|---|---|---|---|
| compiled, this afternoon | 0.55 | 0.35 | 0 | 5.660 s / 3.254 s | 97.1% | 79 |
| Ki 1.5 a | 0.55 | 1.5 | 0 | 3.504 s / 4.443 s | 79.9% | 486 |
| Ki 1.5 b | 0.55 | 1.5 | 0 | 3.067 s / 3.727 s | 75.0% | 843 |
| bracket | 0.75 | 0.80 | 0 | 8.224 s / 8.558 s | 76.6% | 723 |
| Kp 0.75 | 0.75 | 1.5 | 0 | 2.630 s / 3.978 s | 78.6% | 613 |
| Ki 2.5 | 0.55 | 2.5 | 0 | 2.172 s / 2.696 s | 75.2% | 791 |
| step 1 a | 1.0 | 1.5 | 0 | 1.456 s / 3.293 s | 80.5% | 968 |
| step 1 b | 1.0 | 1.5 | 0 | 2.348 s / 2.261 s | 73.4% | 867 |

## Flat holds

One 90 s full-pipe hold at Z = 1.5 was run at the compiled gains, at Kp 0.55 Ki 1.5, and at Kp 1.0 Ki 1.5. The window is 8 s to 90 s.

| Hold | Continuous mean | In 0.08 band | Count | SM moves | `rate_ref` |
|---|---|---|---|---|---|
| compiled, this afternoon | 1.4661 | 67.7% | 48.89 (47–55) | 2,642 | 41,199,368 |
| Kp 0.55 Ki 1.5 | 1.4775 | 64.7% | 49.82 (47–57) | 3,920 | 40,758,884 |
| Kp 1.0 Ki 1.5 | 1.4783 | 77.9% | 50.03 (46–63) | 3,369 | 41,747,668 |
| compiled, this morning | 1.4919 | 85.4% | 53.94 (51–59) | 1,409 | 42,371,956 |

This afternoon's compiled hold started low. The 8–9 s mean was 1.4096, and the mean stayed under 1.45 through about 20 s. The integral ended at 0.546. This morning's compiled hold ended the integral at 0.112 and sat nearer 1.49. The afternoon plant on the flat hold was not this morning's hold.

On that same afternoon plant, step 1 held a higher in-band share than the compiled law, 77.9% against 67.7%, and a mean closer to 1.5. The step sizes were larger. The step-1 hold steps included −7 211 times, −6 292 times, +6 321 times, and +7 184 times, with a few 9 and 10 SM steps. The compiled hold's largest common steps were 3 and 4 SMs. STATS `active_sms` on the step-1 hold printed 38..82. The scored 8–90 s window used 46 through 63.

Kp 0.55 Ki 1.5 did not beat the compiled hold on in-band share or move count.

## Checks

The checks command Z = 1.5. The gate number is still the CHECK mean. `z_cont` is the continuous mean over the same span. In-band share is the share of those continuous ticks inside the 0.08 band, scored on the last `n_cont` ticks.

| Check | Gains | Result | CHECK mean | Continuous mean | In 0.08 band | Closed rate |
|---|---|---|---|---|---|---|
| Gold | 1.0 / 1.5 / 0 | PASS | 1.465 | 1.477 | 98.2% | 413,072 pulses/s |
| Transfer | 1.0 / 1.5 / 0 | PASS | 1.485 | 1.489 | 96.6% | 186,472 pulses/s, 6.110 GFLOP/s |
| Episode | 1.0 / 1.5 / 0 | PASS | 1.486 | 1.493 | 97.8% | 466,156 pulses/s, 15.275 GFLOP/s |
| Gold | compiled | PASS | 1.426 | 1.464 | 73.5% | 375,310 pulses/s |
| Gold | 0.55 / 1.5 / 0 | PASS | 1.437 | 1.472 | 71.6% | 347,235 pulses/s |
| Transfer | 0.55 / 1.5 / 0 | PASS | 1.547 | 1.471 | 77.1% | 169,338 pulses/s, 5.549 GFLOP/s |
| Episode | 0.55 / 1.5 / 0 | PASS | 1.513 | 1.474 | 77.8% | 443,913 pulses/s, 14.546 GFLOP/s |

This morning's compiled checks sat at continuous means 1.467, 1.464, and 1.466, with 90.5%, 89.5%, and 90.0% in band. This afternoon's compiled Gold check sat at 1.464 and 73.5% in band. The light plant also moved.

Step 1 passed all three gates. Gold free-run was 605,944 pulses/s. Transfer free-run was 267,302 pulses/s, 8.759 GFLOP/s. Episode free-run was 697,670 pulses/s, 22.861 GFLOP/s. Gold dyno R² was 0.9951. Transfer R² was 0.9946. Episode R² was 0.8746. The compiled Gold check dyno R² was 0.9941. All three step-1 checks finished with `plant=0` and no `[SILENCE]` line.

The light checks at step 1 were quiet. The full-pipe first plateau at the same gains was not.

## Power, clocks, silence, and plant change

On the busy plateaus the board drew about 178–187 W at scale 1.0 and about 188–196 W at scale 1.2. The die sat at 56–62 °C. The SM clock sat between 2,835 and 2,887 MHz. No logger sample raised a power or thermal slowdown reason. Utilization stayed at 100% while the heavy kernel ran. The logger peak was 217.76 W and 63 °C. After the campaign the card was idle at 36 °C and about 14 W.

| Run | Window | Power | Die | SM clock |
|---|---|---|---|---|
| step 1 a | 8–30 s | 180.23 W (178.89–181.20) | 56–58 °C | 2,850–2,887 MHz |
| step 1 a | 32–60 s | 190.96 W (187.45–192.71) | 58–61 °C | 2,835–2,857 MHz |
| step 1 a | 62–90 s | 183.35 W (182.46–185.58) | 59–60 °C | 2,850–2,880 MHz |
| compiled load | 8–30 s | 187.18 W (186.65–187.72) | 57–59 °C | 2,850–2,857 MHz |
| compiled load | 32–60 s | 196.20 W (193.11–198.18) | 60–62 °C | 2,835–2,850 MHz |
| compiled load | 62–90 s | 190.15 W (189.62–192.48) | 62 °C | 2,835 MHz |
| flat, compiled | whole busy run | 176.76 W (137.48–200.84) | 46–58 °C | 2,850–2,895 MHz |
| flat, step 1 | whole busy run | 179.67 W (137.92–210.28) | 55–61 °C | 2,835–2,887 MHz |

The step-1 light checks drew about 63–67 W. Gold sat at 45–62 °C across the dyno and the closed loop, Transfer at 41–45 °C, and Episode at 39–41 °C.

The campaign started with the display attached and active, and with Xorg, cinnamon, and firefox on the card. Later the session went idle. The screensaver left DPMS on, and the monitor was off. Xorg and cinnamon stayed running. This pass did not blank the display.

`[PLANT]` did not print. The Z rule waits until continuous Z has stayed more than 0.40 away from 1.5 for 1.0 s. On the Ki 1.5 repeat, `|z_hat - 1.5|` exceeded 0.40 for 6.7 ms after the step up. That spike was far shorter than 1.0 s, so the rule did not fire. The collapse rule did not fire.

Step 1 a printed one `[SILENCE]` hold and resume, at n=66, with a 2 ms gap. Step 1 b printed five pairs. None of them released to 82. The longest pulse gap on those runs stayed under 7 ms, short of the 40 ms release.

## What the P step is, modelled

This paragraph is modelled from the printed gains and the measured slope. It is not a second hardware run.

The command is `n = n_ff - (Kp * e + Ki * I - Kd * dzdt) * sms_per_u`, and only while `|e|` is at least 0.08. At Kp 1.0, error 0.15, and `sms_per_u` 35, the P term alone asks for about 5 SMs. At Kp 0.55 the same error asks for about 3 SMs. The measured step-1 holds match that scale: many 6 to 10 SM steps once the error and the integral are both outside the deadband. At Ki 1.5 and `sms_per_u` 33, a Z error of 0.12 walks the integral correction at about 5.9 SMs per second if the deadband stays open. The measured walks were slower than that open-deadband figure, because continuous Z kept re-entering the 0.08 band and each re-entry froze the integral.

## What this says

Kp 1.0 and Ki 1.5 bring the full-pipe 1.2 plateau back toward 1.5 faster than the compiled law did this afternoon. The trailing 1 s mean stayed inside from 1.46 s on the first run and 2.35 s on the repeat. This afternoon's compiled law stayed inside from 5.66 s. This morning's compiled law stayed inside from 13–16 s. The 1.2 plateau means, 1.509 and 1.511, sit closer to 1.5 than this afternoon's compiled 1.567.

The same pair does not recover in 100 ms, and it does not hold the first plateau quietly. The first plateau still jumps 6 to 10 SMs. Tick Z never stays inside the band for 1 s after the step. Kd 0.05 and Kd 0.40 did not remove that ring. Step 2 was not run.

The light checks at Kp 1.0 and Ki 1.5 passed, with continuous means near 1.48 to 1.49 and more than 96% of ticks in band. The full-pipe flat hold at those gains sat at 1.478 and 77.9% in band, with the same large SM steps. This afternoon's compiled hold sat at 1.466 and 67.7% in band, with smaller steps. Neither afternoon hold repeated this morning's 1.492 and 85.4%.

I would not land Kp 1.0 and Ki 1.5. The recovery is faster, and the full-pipe count is not a steady hold. The compiled gains stay 0.55, 0.35, and 0.

## What this does not show

This pass does not change the compiled gains. It adds test-only gain overrides, and it measures the ladder. It does not run Kp 1.5 or Ki 3.5. It does not run a 2 ms rate window. It does not change the deadband. It does not test a clock drop or a competing GPU load. It does not blank the display. The 49.7 million `rate_ref` on the afternoon compiled load step did not appear on the afternoon flat holds, so the absolute rates are not one plant group. The results branch stays off `main`. `main` stays at `723aa25`.
