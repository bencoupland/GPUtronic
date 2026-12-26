# Unfrozen slew integral and a faster rate window, 2026-12-26

Branch `test-results/2026-12-26_slew-fast-win`, started from `test-results/2026-12-25_smooth-fast` at `1ba46ab`. Worktree `/tmp/gputronic-slew-fast-win`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-26_slew-fast-win/`. The card is an RTX 5080, driver 595.112.07, built with CUDA 12.8, `sm_120`. The card stayed on the riser. Busy samples stayed on PCIe gen 3 x16. The link dropped to gen 2 only in idle gaps, the first at 11:49:27 with utilization 5–26%. No run was stopped for temperature. The die logger ran from 36 °C to 64 °C. The deadband stayed 0.08. The integral fraction stayed 0.20, 16.40 SMs of 82. The 82-block launch and floor 2 were not changed. Admission, the side count, `total_work_pulses`, the Kalman observer, the silence rule, and both plant-change rules were not changed. The check gates were not changed. Compiled Kp, Ki, and Kd stayed 0.55, 0.35, and 0. The slew limit and the gain overrides stay test switches. Unset still leaves the command unlimited and the compiled gains in place. This branch is not merged to `main`.

The forty-first pass asked to keep the fortieth ±1 SM steps, get load-step recovery back under 1–2 s, and push toward sub-second. Two changes were measured. The slew limiter no longer freezes the integral while `active_sms` is walking toward the requested count. The integral still freezes only when the trial count sits past the floor or the 82-block launch in the error's direction. Then the same law was run with a 2 ms rate window, and, after that window proved too noisy, with a 4 ms window. The plant switches were `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, and `GPUTRONIC_WORK_LOAD=1`. The scored load steps are `loadstep 90 1.2 30 60` at `GPUTRONIC_TARGET_Z=1.5`. Scale 1.2 changes the independent-FMA rounds from 512 to 614, and every batch still pulses.

`make host-check` printed `host-check PASS`. That line is the CPU law test. The slew test now checks that an unmet 1 SM request still winds the integral, and that a request past the floor still leaves the integral at 0. Every other number below is from the RTX 5080 unless a line says it is modelled.

The campaign ran from 11:41:31 to 12:15:49 local time. Schedule time is the 10 ms CSV. The tick CSV starts at kernel launch, about 3.00 s before schedule t = 0. `z_cont` below is the mean of `z_hat` on every control tick in the named window. The 0.08 band is `|z_hat - 1.5| <= 0.08`. The trailing 100 ms mean and the trailing 1 s mean are that same continuous Z averaged over the previous window. "Stay" means the trailing mean entered the band and was still inside at the end of that step window.

## The integral now winds while the count is slewing

The fortieth slew limiter capped the applied count at ±1 SM per 4 ms, and it also set `s->integral = i_before` on a tick where that cap had not yet reached the requested count. The hard 0.08 deadband makes the requested count jump as soon as `|e|` leaves the band, so the freeze could last for the whole recovery walk, not only for one 4 ms step. On the fortieth Arm B load step, `integral_updates` was 35,441 and `p_only_moves` was 926. On this morning's first unfrozen load step, `integral_updates` was 99,438 and `p_only_moves` was 72 of 1,740 moves.

The limiter itself is unchanged. Credit still refills on every PI tick and is capped at one step. Silence release and a plant-change recalibration still set the count directly. `n_cmd` stays inside the floor and the launch. A 4 ms freeze, taken alone, is a short integral gap. The measured change is larger than that gap because the old rule kept the integral still for as long as the requested count stayed ahead of the applied count.

The slew cadence used here is ±1 SM per 4 ms. On the first unfrozen 8 ms load step the count went from 52 to 55 in the first 50 ms after the step, and to 60 by 200 ms. That is about one SM every 12–25 ms, slower than the 4 ms cap. The cap was not what kept the later trailing-mean stay above 1 s. A 1 SM / 2 ms slew was not run for that reason.

## The plant rate moved during the morning

Every scored heavy run admitted. `integral_on_rail` was 0. On the Gold runs the side count matched the mapped pulses, `gap=0`. `[PLANT]` did not print.

| Run | Window | `rate_ref` | admit | n_ff | sms_per_u | integral clamp |
|---|---|---|---|---|---|---|
| slew a | 8 ms | 44,179,540 | 1 | 57.7 | 32.3 | 0.339 |
| slew b | 8 ms | 46,856,812 | 1 | 55.6 | 31.4 | 0.348 |
| compiled law, this session | 8 ms | 46,743,952 | 1 | 56.7 | 35.2 | 1.331 |
| flat hold | 8 ms | 41,716,592 | 1 | 54.5 | 32.9 | 0.332 |
| Ki 2.5 | 8 ms | 46,771,256 | 1 | 55.9 | 30.7 | 0.214 |
| load, 2 ms | 2 ms | 45,545,092 | 1 | 54.7 | 32.1 | 0.340 |
| flat hold, 2 ms | 2 ms | 47,090,016 | 1 | 55.7 | 30.3 | 0.361 |
| load, 4 ms | 4 ms | 43,190,716 | 1 | 55.7 | 30.5 | 0.358 |
| flat hold, 4 ms | 4 ms | 47,099,064 | 1 | 56.3 | 31.5 | 0.347 |

`rate_ref` sat between 41.7 million and 47.1 million pulses/s. Z is formed from each run's own `rate_ref`. The Z comparison still holds. Absolute pulse rates and counted TFLOP/s do not. The same-session compiled load step is the recovery baseline for this morning. Last night's compiled load step recovered the trailing 1 s mean in 17.54 s up and 11.83 s down. Those are not this morning's plant.

## Unfreezing the integral brought the 1 s recovery back, and kept the 1 SM steps

At Kp 1.0, Ki 1.5, Kd 0, slew 1 SM / 4 ms, and the usual 8 ms window, both load steps kept every scored plateau step at ±1 SM. The trailing 1 s mean stayed inside from 1.00 s and 2.26 s on the first run, and from 2.21 s and 2.88 s on the repeat. Last night's frozen Arm B pair stayed inside from 6.33 s / 4.20 s and 3.14 s / 1.96 s. The thirty-ninth unlimited pair, which jumped 6 to 10 SMs, stayed inside from 1.46 s / 3.29 s and 2.35 s / 2.26 s. This morning's compiled law stayed inside from 10.51 s up and 7.56 s down, with steps up to 5 SMs.

The first run met the 1–2 s trailing 1 s stay on the step up, and sat just past 2 s on the step down. The repeat sat just past 2 s on both steps. The trailing 100 ms mean stayed inside only after 3.8–6.2 s. Tick Z did not stay inside the band for 1 s after either step. Sub-second recovery did not happen.

The first plateaus sat at 75.6% and 80.5% in band. The 8 ms flat hold sat at 81.3% in band, with every step ±1 SM. Last night's Arm B hold sat at 69.9%. The light checks passed, with 93.4%, 92.0%, and 86.3% of continuous ticks in band. Last night's Arm B checks sat at 76.7%, 75.2%, and 71.3%. The thirty-ninth unlimited checks sat at 98.2%, 96.6%, and 97.8%. The checks moved back toward that tighter hold. They did not reach about 95% on all three.

Ki 2.5 was then run on the same 8 ms load step, because the first pair had stayed at ±1 SM. The plateaus stayed at ±1 SM and the trailing 1 s stay was 1.47 s up and 2.16 s down. The step was not quiet. Peak Z was 1.901, against 1.756 and 1.816 on the Ki 1.5 pair. The trailing 100 ms mean stayed inside only after 17.41 s up and 29.81 s down. Ki 2.5 was not used on the checks or on the shorter windows.

| Run | Trailing 1 s stay, up / down | Trailing 100 ms stay, up / down | Peak Z | Trough Z | First plateau in band | First plateau max step |
|---|---|---|---|---|---|---|
| compiled, this morning | 10.509 s / 7.557 s | 14.809 s / 25.368 s | 1.819 | 1.322 | 80.3% | 5 |
| slew a, 8 ms | 1.000 s / 2.264 s | 5.772 s / 5.842 s | 1.756 | 1.248 | 75.6% | 1 |
| slew b, 8 ms | 2.214 s / 2.878 s | 3.832 s / 6.198 s | 1.816 | 1.231 | 80.5% | 1 |
| Ki 2.5, 8 ms | 1.470 s / 2.157 s | 17.414 s / 29.812 s | 1.901 | 1.319 | 81.9% | 1 |
| slew, 2 ms | 1.000 s / 3.848 s | 1.914 s / 8.765 s | 2.068 | 1.192 | 69.7% | 1 |
| slew, 4 ms | 1.000 s / 3.397 s | 2.600 s / 9.790 s | 1.944 | 1.243 | 70.7% | 1 |
| frozen slew a, last night | 6.329 s / 4.201 s | 10.853 s / 26.272 s | 1.796 | 1.191 | 83.2% | 1 |
| frozen slew b, last night | 3.144 s / 1.955 s | 24.952 s / 4.751 s | 1.816 | 1.262 | 61.6% | 1 |
| Kp 1.0 Ki 1.5, unlimited, `7487a92` | 1.456 s / 3.293 s and 2.348 s / 2.261 s | 2.382 s / 6.083 s and 6.063 s / 16.295 s | — | — | 80.5% / 73.4% | 6 to 10 |

## The step up and the step down

On slew a, continuous Z left the 0.08 band 25 ms after the scale change. A tick re-entered 129 ms later. Peak continuous Z was 1.756 at 30.102 s. The last second of the 1.2 plateau was mean Z 1.4844, 78.2% in band, 62.40 SMs. The last second of the return plateau was 1.4741.

On slew b, Z was already outside the band at the step instant, and a tick re-entered 246 ms later. Peak Z was 1.816 at 30.144 s. The last second of the 1.2 plateau was 1.4816, 86.2% in band, 66.84 SMs. The last second of the return plateau was 1.4756.

On the compiled law, peak Z was 1.819 at 30.077 s. The last second of the 1.2 plateau was 1.5278, 78.5% in band. The trailing 1 s mean did not stay inside until 10.51 s.

The step down returned the scale to 1.0 at 60.000 s. Lowest Z in the next 2 s was 1.248 on slew a, 1.231 on slew b, 1.322 on the compiled law, 1.192 on the 2 ms run, and 1.243 on the 4 ms run. The 2 ms step also reached Z 2.068 on the way up. That peak is the first place the shorter window broke the step.

## Each plateau

The first plateau is 8–30 s. The 1.2 plateau is 32–60 s. The return plateau is 62–90 s. `sm_moves` counts a change of `active_sms` from one control tick to the next.

| Run | Plateau | Continuous mean | In 0.08 band | Count | Rate | Counted TFLOP/s | SM moves |
|---|---|---|---|---|---|---|---|
| slew a | 1.0, 8–30 s | 1.4702 | 75.6% | 52.40 (51–56) | 30,100,560 pulses/s | 31.56 | 438 |
| slew a | 1.2, 32–60 s | 1.4951 | 83.7% | 61.76 (58–64) | 29,597,263 pulses/s | 37.22 | 434 |
| slew a | 1.0, 62–90 s | 1.4689 | 74.0% | 52.39 (51–55) | 30,125,970 pulses/s | 31.59 | 562 |
| slew b | 1.0, 8–30 s | 1.4753 | 80.5% | 55.27 (53–58) | 31,813,335 pulses/s | 33.36 | 464 |
| slew b | 1.2, 32–60 s | 1.4996 | 83.9% | 65.81 (61–68) | 31,298,458 pulses/s | 39.36 | 420 |
| slew b | 1.0, 62–90 s | 1.4674 | 75.8% | 55.65 (54–59) | 31,983,093 pulses/s | 33.54 | 558 |
| compiled | 1.0, 8–30 s | 1.4659 | 80.3% | 55.74 (54–60) | 31,933,687 pulses/s | 33.48 | 563 |
| compiled | 1.2, 32–60 s | 1.5655 | 64.4% | 62.83 (59–66) | 29,903,507 pulses/s | 37.60 | 940 |
| compiled | 1.0, 62–90 s | 1.4401 | 53.6% | 56.68 (55–61) | 32,509,317 pulses/s | 34.09 | 634 |
| Ki 2.5 | 1.0, 8–30 s | 1.4770 | 81.9% | 55.44 (54–61) | 31,717,845 pulses/s | 33.26 | 414 |
| Ki 2.5 | 1.2, 32–60 s | 1.4863 | 84.3% | 66.49 (63–69) | 31,516,193 pulses/s | 39.63 | 471 |
| Ki 2.5 | 1.0, 62–90 s | 1.4716 | 79.3% | 55.59 (54–58) | 31,832,392 pulses/s | 33.38 | 534 |
| 2 ms | 1.0, 8–30 s | 1.4843 | 69.7% | 53.37 (52–59) | 30,808,599 pulses/s | 32.31 | 717 |
| 2 ms | 1.2, 32–60 s | 1.5002 | 78.7% | 63.75 (61–69) | 30,476,562 pulses/s | 38.32 | 864 |
| 2 ms | 1.0, 62–90 s | 1.4729 | 59.2% | 54.03 (52–59) | 31,052,251 pulses/s | 32.56 | 1,018 |
| 4 ms | 1.0, 8–30 s | 1.4730 | 70.7% | 50.79 (50–54) | 29,392,038 pulses/s | 30.82 | 595 |
| 4 ms | 1.2, 32–60 s | 1.4898 | 79.1% | 60.33 (57–64) | 29,060,688 pulses/s | 36.54 | 725 |
| 4 ms | 1.0, 62–90 s | 1.4668 | 64.6% | 51.13 (50–54) | 29,514,832 pulses/s | 30.95 | 792 |

Every scored slew plateau step was ±1 SM. The compiled first plateau mixed 1, 3, 4, and 5 SM steps. The compiled 1.2 plateau mean was 1.5655, inside the 1.42–1.58 band, with 64.4% of ticks in band. The unfrozen 8 ms pair held that plateau at 1.4951 and 1.4996.

## The 2 ms window was too noisy

The 2 ms run printed `[RATE] window 2000 us`. Empty windows were 2 on the load step and 2 on the flat hold, each a single empty window. The longest pulse gap was 6.7 ms on the load step and 6.4 ms on the hold. The silence release at a 2 ms window is 10 ms. No run released to 82. The three light checks printed no `[SILENCE]` line and no empty window.

The noise showed up in Z, not in a silence release. Load-step `std_Z` was 0.1025, against 0.0649 and 0.0663 on the 8 ms pair. The flat hold `std_Z` was 0.1012, against 0.0592 on the 8 ms hold. Hold Z ran from 1.276 to 2.193. The hold sat at 68.6% in band. The checks sat at 73.0%, 75.1%, and 75.8% in band. The step up still brought the trailing 1 s mean inside at 1.00 s. The step down took 3.85 s, and the trailing 100 ms mean took 8.77 s. The shorter window saved some phase on the way up and spent it on a higher peak, a deeper trough, and a noisier hold.

The 4 ms window was the fallback. Empty windows went back to 0. Load-step `std_Z` was 0.0781. The hold sat at 73.0% in band, with Z from 1.376 to 2.077. The checks sat at 80.4%, 80.0%, and 80.8% in band. The trailing 1 s stay was 1.00 s up and 3.40 s down. Peak Z was 1.944. The 4 ms window was quieter than 2 ms and still worse than 8 ms on the hold, the checks, the peak, and the step down. What broke first was the Z noise. The silence release did not break first. The light checks at 2 ms did not trip a silence hold.

## Flat holds

One 90 s full-pipe hold at Z = 1.5 was run at the unfrozen slew switches on each window. The window scored is 8 s to 90 s.

| Hold | Continuous mean | In 0.08 band | Count | SM moves | Max step | `rate_ref` |
|---|---|---|---|---|---|---|
| slew, 8 ms | 1.4741 | 81.3% | 49.19 (48–52) | 1,410 | 1 | 41,716,592 |
| slew, 2 ms | 1.4839 | 68.6% | 55.53 (54–60) | 2,799 | 1 | 47,090,016 |
| slew, 4 ms | 1.4722 | 73.0% | 55.68 (54–58) | 1,989 | 1 | 47,099,064 |
| frozen slew, last night | 1.4855 | 69.9% | 55.16 (53–59) | 2,556 | 1 | 46,522,048 |

The 8 ms hold made 705 steps down and 705 steps up. Its `rate_ref` sat in the lower plant group, so the count sat near 49 SMs. The Z hold is the comparison. The 2 ms and 4 ms holds kept every step at 1 SM and still spent more of the hold outside the band.

## Checks

The checks command Z = 1.5. They were run with Kp 1.0, Ki 1.5, Kd 0, and the slew limit. The gate number is still the CHECK mean. `z_cont` is the continuous mean over the same span. In-band share is the share of those continuous ticks inside the 0.08 band, scored on the last `n_cont` ticks.

| Check | Window | Result | CHECK mean | Continuous mean | In 0.08 band | Closed rate |
|---|---|---|---|---|---|---|
| Gold | 8 ms | PASS | 1.478 | 1.468 | 93.4% | 402,609 pulses/s |
| Transfer | 8 ms | PASS | 1.450 | 1.475 | 92.0% | 174,605 pulses/s, 5.721 GFLOP/s |
| Episode | 8 ms | PASS | 1.450 | 1.475 | 86.3% | 482,181 pulses/s, 15.800 GFLOP/s |
| Gold | 2 ms | PASS | 1.443 | 1.467 | 73.0% | 371,312 pulses/s |
| Transfer | 2 ms | PASS | 1.443 | 1.472 | 75.1% | 175,443 pulses/s, 5.749 GFLOP/s |
| Episode | 2 ms | PASS | 1.442 | 1.475 | 75.8% | 462,957 pulses/s, 15.170 GFLOP/s |
| Gold | 4 ms | PASS | 1.488 | 1.466 | 80.4% | 394,269 pulses/s |
| Transfer | 4 ms | PASS | 1.478 | 1.470 | 80.0% | 175,337 pulses/s, 5.746 GFLOP/s |
| Episode | 4 ms | PASS | 1.495 | 1.474 | 80.8% | 446,744 pulses/s, 14.639 GFLOP/s |

On the 8 ms checks, Gold free-run was 590,564 pulses/s, Transfer free-run was 255,271 pulses/s, 8.365 GFLOP/s, and Episode free-run was 697,340 pulses/s, 22.850 GFLOP/s. Gold dyno R² was 0.9947. Transfer R² was 0.9954. Episode R² was 0.8614. On the 2 ms checks those R² values were 0.9945, 0.9951, and 0.8755. On the 4 ms checks they were 0.9963, 0.9970, and 0.8750. All nine checks finished with `plant=0`. The 8 ms and 2 ms checks printed no `[SILENCE]` line. The 4 ms Transfer check printed one ordinary hold-and-resume pair and did not release.

## Power, clocks, silence, and plant change

On the busy 8 ms load steps the board drew about 186–191 W mean, with peaks near 210–218 W. The die sat at 52–63 °C. The SM clock sat between 2,835 and 2,887 MHz. The 8 ms flat hold drew 177.7 W mean at 49–59 °C. The compiled load step drew 189.4 W mean at 57–64 °C. No logger sample raised a power or thermal slowdown reason. The logger peak was 218.48 W and 64 °C. After the campaign the card was idle at 38 °C.

| Run | Power | Die | SM clock |
|---|---|---|---|
| slew a, 8 ms | 186.0 W (127.1–210.1) | 52–61 °C | 2,835–2,887 MHz |
| slew b, 8 ms | 190.6 W (121.5–217.5) | 55–63 °C | 2,835–2,887 MHz |
| compiled load | 189.4 W (102.0–218.5) | 57–64 °C | 2,835–2,887 MHz |
| flat, 8 ms | 177.7 W (139.6–201.2) | 49–59 °C | 2,850–2,895 MHz |
| Ki 2.5 | 190.6 W (123.9–216.8) | 55–63 °C | 2,835–2,887 MHz |
| load, 2 ms | 188.7 W (129.8–212.3) | 54–62 °C | 2,835–2,887 MHz |
| flat, 2 ms | 186.7 W (117.2–218.5) | 54–64 °C | 2,835–2,887 MHz |
| load, 4 ms | 184.5 W (126.4–205.7) | 51–61 °C | 2,850–2,887 MHz |
| flat, 4 ms | 186.3 W (113.8–217.5) | 55–63 °C | 2,835–2,887 MHz |

The light checks drew about 67–72 W on the closed-loop samples. Gold also includes the dyno, which starts at the full launch and peaks near 187 W. Transfer sat at 42–45 °C. Episode sat at 40–42 °C.

The display stayed Enabled. This pass did not blank the display.

The silence holds were the ordinary 2 ms hold-and-resume pairs. None released to 82. Slew a printed none. Slew b printed 4 pairs. The compiled load step printed 2. The 8 ms hold printed 1. The Ki 2.5 load step printed 1. The 2 ms load step printed 2, and the 2 ms hold printed 3. The 4 ms load step printed 3, and the 4 ms hold printed 4. The longest gap on these runs stayed under 8 ms.

## What this says

Unfreezing the integral during the slew walk is the change that mattered. The ±1 SM steps stayed. The trailing 1 s recovery came back to 1.0–2.9 s, close to the thirty-ninth unlimited pair, without the 6–10 SM jumps. The 8 ms hold and the 8 ms checks were quieter than last night's frozen slew. That is the useful result.

It is not ready for `main`. The compiled gains stay 0.55, 0.35, and 0. The landed law stays the hard deadband with an unlimited SM command. The repeat did not keep both trailing 1 s stays inside 2 s. The trailing 100 ms mean still took several seconds. The checks reached 86–93% in band, short of about 95%. Ki 2.5 made the overshoot and the 100 ms stay worse. A 2 ms window made Z noisier, raised the step peak to 2.07, and slowed the step down. A 4 ms window sat between those two and did not beat 8 ms.

I would keep the unfrozen slew rule on this results branch, keep the 8 ms window, and leave Kp 1.0 and Ki 1.5 as the test pair. I would not land the slew switch, the aggressive gains, or a shorter rate window. `main` stays at `723aa25`.

If a later pass still wants sub-second recovery, the next measurement should start from this 8 ms unfrozen pair. The remaining delay is not the 4 ms step, and it is not the 8 ms window. The count has already moved, and the trailing mean is still outside the band. The step down is the slower of the two steps.

## What this does not show

This pass does not change the compiled gains or the landed deadband. The shapes are test switches. It does not run Kp 1.5. It does not run a 1 SM / 2 ms slew, because the 4 ms cap was not the limit on the climb after the step. It does not put the integral on a shifted error. It does not test a clock drop or a competing GPU load. It does not blank the display. The `rate_ref` values from 41.7 million to 47.1 million are not one plant state, so the absolute rates are not compared across those runs. The results branch stays off `main`.
