# Smooth deadband and SM slew limit on the full-pipe load step, 2026-12-25

Branch `test-results/2026-12-25_smooth-fast`, started from `test-results/2026-12-25_fast-recovery` at `7487a92`. Worktree `/tmp/gputronic-smooth-fast`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-25_smooth-fast/`. The card is an RTX 5080, driver 595.112.07, built with CUDA 12.8, `sm_120`. The card stayed on the riser. Busy samples stayed on PCIe gen 3 x16. The link dropped to gen 2 only in the idle gap at 22:55:28–22:55:33, between the compiled load step and the Arm B repeat. No run was stopped for temperature. The die logger ran from 38 °C to 63 °C. The deadband stayed 0.08. The integral fraction stayed 0.20, 16.40 SMs of 82. The 82-block launch and floor 2 were not changed. Admission, the side count, `total_work_pulses`, the Kalman observer, the silence rule, and both plant-change rules were not changed. The check gates were not changed. Compiled Kp, Ki, and Kd stayed 0.55, 0.35, and 0. The new shapes are test switches. Unset keeps the landed hard deadband and an unlimited SM command. This branch is not merged to `main`.

The fortieth pass asked to keep the thirty-ninth recovery, 1.46–2.35 s on the trailing 1 s mean, while removing the ±6 to ±10 SM jumps on the full-pipe hold. Two levers were measured at Kp 1.0, Ki 1.5, Kd 0. Arm A shifts the proportional error by the deadband. Arm B caps `active_sms` at ±1 SM per 4 ms. The two levers were also run together. The plant switches were `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, and `GPUTRONIC_WORK_LOAD=1`. The scored load steps are `loadstep 90 1.2 30 60` at `GPUTRONIC_TARGET_Z=1.5`. Scale 1.2 changes the independent-FMA rounds from 512 to 614, and every batch still pulses.

`make host-check` printed `host-check PASS`. That line is the CPU law test. The new tests check that P is 0 at the deadband edge, that the integral still uses the raw error, that the slew limiter moves at most 1 SM, and that an unmet slew request does not wind the integral. Every other number below is from the RTX 5080 unless a line says it is modelled.

The campaign ran from 22:46:16 to 23:03:44 local time. Schedule time is the 10 ms CSV. The tick CSV starts at kernel launch, about 3.00 s before schedule t = 0. `z_cont` below is the mean of `z_hat` on every control tick in the named window. The 0.08 band is `|z_hat - 1.5| <= 0.08`. The trailing 100 ms mean and the trailing 1 s mean are that same continuous Z averaged over the previous window. "Stay" means the trailing mean entered the band and was still inside at the end of that step window.

## The integral stayed on the raw error

Outside the deadband, Arm A uses

```
e_eff = e - copysign(deadband, e)
u_p = Kp * e_eff - Kd * dZ/dt
```

The integral still steps by the raw `e * dt`. A 10 µs tick cannot turn that integral step into a multi-SM jump. Putting the integral on `e_eff` would also weaken Ki near the band, which is where the recovery finishes. Inside the deadband the count and the integral still hold.

Arm B leaves the hard deadband in place and limits the applied count. Credit refills on every PI tick, including a deadband hold, and is capped at one step, so idle time cannot bank a multi-SM jump. While the applied count has not reached the requested count, the integral is left unchanged. Silence release and a plant-change recalibration still set the count directly. `n_cmd` stays inside the floor and the launch.

The slew cadence used here is ±1 SM per 4 ms, not ±2 SMs per 8 ms. The two rates are the same average. The 1 SM step is the smaller lump for the 8 ms window to see. On the first Arm B load step the count rose by 5 SMs in 73 ms after the step up, so the 4 ms cap was not what kept recovery above 1–2 s.

Kp 1.5 and Ki 2.5 were not run. The directive allowed that step only if the ±6–10 SM jumps disappeared and the hold was quiet. The jumps disappeared on Arm B. The hold did not stay quiet on the repeat.

## Smoke

A short smoke, `loadstep 18 1.2 8 14`, ran before each long Arm A, Arm B, and combined step. Each smoke printed the requested gains and shape, admit=1, and `max integral correction 16.40 SMs of 82`. On the Arm A smoke, mean Z from 6.0 s to 7.9 s was 1.486 at 54.57 SMs. After the scale change, Z peaked at 1.817 and the count reached 64. The old smoke gate, which asked the 1.2 rate to stay below 0.95 of the 1.0 rate, was not used. A fast loop can already have pulled the rate back.

## Admission

Every scored heavy run admitted. `integral_on_rail` was 0. The side count matched the mapped pulses, `gap=0`. Empty 8 ms windows were 0 on the Arm B load step. `[PLANT]` did not print.

| Run | Shape | `rate_ref` | admit | n_ff | sms_per_u | integral clamp |
|---|---|---|---|---|---|---|
| Arm A | smooth deadband | 41,439,276 | 1 | 55.8 | 31.4 | 0.349 |
| Arm B a | slew 1 SM / 4 ms | 42,390,120 | 1 | 55.6 | 33.3 | 0.328 |
| Arm B b | slew 1 SM / 4 ms | 41,503,296 | 1 | 55.1 | 32.3 | 0.338 |
| combined | both | 41,673,912 | 1 | 55.5 | 33.2 | 0.330 |
| compiled law, this session | landed | 41,651,708 | 1 | 55.6 | 30.6 | 1.529 |
| flat, Arm B | slew 1 SM / 4 ms | 46,522,048 | 1 | 56.0 | 34.1 | 0.320 |
| flat, compiled | landed | 46,829,048 | 1 | 55.7 | 29.4 | 1.592 |

The load steps sat near 41.4–42.4 million pulses/s. The two flat holds sat near 46.5–46.8 million. Z is formed from each run's own `rate_ref`. The Z comparison still holds. Absolute pulse rates and counted TFLOP/s do not. The same-session compiled load step is the recovery baseline for this evening. This morning's compiled walk was 13–16 s. The thirty-ninth afternoon compiled load step recovered in 5.66 s. Those are not this evening's plant.

## Neither lever gave a quiet hold and a 1–2 s recovery

Arm A removed the 6–10 SM jumps. The largest first-plateau step was 5 SMs, and steps of 4 or 5 SMs still happened. The first plateau sat at 73.6% in band, with 880 moves. The trailing 1 s mean stayed inside from 4.28 s on the step up and 5.06 s on the step down. That is faster than this evening's compiled law, and slower than the thirty-ninth aggressive pair.

Arm B removed every multi-SM step on the scored plateaus. The first run's first plateau was the quietest of the evening: mean Z 1.4958, 83.2% in band, count 52–57, 394 moves, every step ±1 SM. The trailing 1 s mean stayed inside from 6.33 s up and 4.20 s down. The repeat did not keep that hold. Its first plateau sat at 61.6% in band, count 47–57, 740 moves. The trailing 1 s mean on the repeat stayed inside from 3.14 s up and 1.96 s down. One Arm B run recovered near 2 s. The other did not. Neither run held the first plateau the way a quiet compiled hold does.

The combined law also kept every scored step at 1 SM, and it recovered more slowly: 10.17 s up and 11.12 s down. The 1.2 plateau mean was 1.5578, with 58.1% in band. Putting both levers on at once spent the recovery.

This evening's compiled law recovered the trailing 1 s mean in 17.54 s up and 11.83 s down. The 1.2 plateau sat at 1.5915, with 44.8% in band. The first plateau made 740 moves, with many 3 and 4 SM steps.

| Run | Trailing 1 s stay, up / down | Trailing 100 ms stay, up / down | First plateau in band | First plateau max step |
|---|---|---|---|---|
| compiled, this evening | 17.538 s / 11.832 s | 29.598 s / 28.890 s | 75.0% | 5 |
| Arm A | 4.277 s / 5.062 s | 9.651 s / 11.025 s | 73.6% | 5 |
| Arm B a | 6.329 s / 4.201 s | 10.853 s / 26.272 s | 83.2% | 1 |
| Arm B b | 3.144 s / 1.955 s | 24.952 s / 4.751 s | 61.6% | 1 |
| combined | 10.168 s / 11.117 s | 24.498 s / 19.748 s | 76.1% | 1 |
| compiled, `29627e8`, this morning | 13.220 s / 16.305 s | — | 84.7% / 85.2% | — |
| Kp 1.0 Ki 1.5, `7487a92` | 1.456 s / 3.293 s and 2.348 s / 2.261 s | 2.382 s / 6.083 s and 6.063 s / 16.295 s | 80.5% / 73.4% | 6 to 10 |

The thirty-ninth aggressive pair is still the fastest recovery on this load step. It is also the pair that jumped 6 to 10 SMs. None of tonight's candidates recovered as fast as that pair, and none held a quiet full-pipe plateau on both Arm B runs.

## The step up and the step down

On Arm A the scale changed at 30.000 s. Continuous Z left the 0.08 band 16 ms later. A tick re-entered 361 ms later. Peak continuous Z was 1.885 at 30.974 s. The last second of the 1.2 plateau was mean Z 1.5029, 76.4% in band, 66.47 SMs.

On Arm B a, continuous Z was already outside the band at the step instant, and a tick was back inside 3 ms later. Those first returns were chatter. Peak Z was 1.796 at 30.094 s. The last second of the 1.2 plateau was 1.5164, 81.5% in band, 65.23 SMs. The count rose by 5 SMs in 73 ms.

On Arm B b, Z left the band 12 ms after the step and a tick re-entered 76 ms later. Peak Z was 1.816 at 30.706 s. The last second of the 1.2 plateau was 1.4891, 74.0% in band, 59.07 SMs.

On the compiled law, peak Z was 1.818 at 31.176 s. The last second of the 1.2 plateau was 1.5468, 66.2% in band.

The step down returned the scale to 1.0 at 60.000 s. Lowest Z in the next 2 s was 1.195 on Arm A, 1.191 on Arm B a, 1.262 on Arm B b, and 1.258 on the compiled law. Arm B b is the only run whose trailing 1 s mean stayed inside from under 2 s on the step down.

Tick Z did not stay inside the band for 1 s after either step on the runs checked for that stay. The trailing means are the recovery numbers.

## Each plateau

The first plateau is 8–30 s. The 1.2 plateau is 32–60 s. The return plateau is 62–90 s. `sm_moves` counts a change of `active_sms` from one control tick to the next.

| Run | Plateau | Continuous mean | In 0.08 band | Count | Rate | Counted TFLOP/s | SM moves |
|---|---|---|---|---|---|---|---|
| Arm A | 1.0, 8–30 s | 1.4941 | 73.6% | 55.51 (52–60) | 27,795,060 pulses/s | 29.15 | 880 |
| Arm A | 1.2, 32–60 s | 1.5213 | 71.3% | 65.02 (59–69) | 27,306,032 pulses/s | 34.34 | 1,532 |
| Arm A | 1.0, 62–90 s | 1.4686 | 67.7% | 56.35 (53–64) | 28,286,533 pulses/s | 29.66 | 1,363 |
| Arm B a | 1.0, 8–30 s | 1.4958 | 83.2% | 54.46 (52–57) | 28,382,590 pulses/s | 29.76 | 394 |
| Arm B a | 1.2, 32–60 s | 1.5418 | 70.5% | 63.82 (59–67) | 27,539,482 pulses/s | 34.63 | 695 |
| Arm B a | 1.0, 62–90 s | 1.4677 | 76.0% | 55.70 (53–59) | 28,930,363 pulses/s | 30.34 | 535 |
| Arm B b | 1.0, 8–30 s | 1.4972 | 61.6% | 50.23 (47–57) | 27,815,987 pulses/s | 29.17 | 740 |
| Arm B b | 1.2, 32–60 s | 1.5129 | 77.3% | 57.75 (54–61) | 27,503,713 pulses/s | 34.59 | 582 |
| Arm B b | 1.0, 62–90 s | 1.4796 | 65.4% | 49.12 (47–52) | 28,126,456 pulses/s | 29.49 | 858 |
| combined | 1.0, 8–30 s | 1.4941 | 76.1% | 54.60 (52–57) | 27,946,760 pulses/s | 29.30 | 453 |
| combined | 1.2, 32–60 s | 1.5578 | 58.1% | 63.04 (57–68) | 26,821,198 pulses/s | 33.73 | 954 |
| combined | 1.0, 62–90 s | 1.4407 | 58.0% | 56.77 (53–62) | 29,004,798 pulses/s | 30.41 | 913 |
| compiled | 1.0, 8–30 s | 1.4884 | 75.0% | 54.42 (52–58) | 28,041,238 pulses/s | 29.40 | 740 |
| compiled | 1.2, 32–60 s | 1.5915 | 44.8% | 61.60 (57–65) | 26,226,577 pulses/s | 32.98 | 2,102 |
| compiled | 1.0, 62–90 s | 1.4312 | 54.7% | 57.08 (54–60) | 29,163,545 pulses/s | 30.58 | 1,171 |

Arm A first-plateau steps were mostly ±1 SM, with 7 steps of +4, 4 of −4, and 1 of −5. Arm B steps on every scored plateau were only ±1 SM. The compiled first plateau mixed 1, 3, and 4 SM steps, and reached 5.

## Flat holds

One 90 s full-pipe hold at Z = 1.5 was run at the compiled gains and at Arm B. The window is 8 s to 90 s.

| Hold | Continuous mean | In 0.08 band | Count | SM moves | Max step | `rate_ref` |
|---|---|---|---|---|---|---|
| compiled, this evening | 1.4700 | 74.7% | 55.83 (54–60) | 3,020 | 5 | 46,829,048 |
| Arm B, this evening | 1.4855 | 69.9% | 55.16 (53–59) | 2,556 | 1 | 46,522,048 |
| compiled, `29627e8`, this morning | 1.4919 | 85.4% | 53.94 (51–59) | 1,409 | mostly 3 and 4 | 42,371,956 |
| Kp 1.0 Ki 1.5, `7487a92` | 1.4783 | 77.9% | 50.03 (46–63) | 3,369 | 6 to 10 | 41,747,668 |
| compiled, `7487a92` afternoon | 1.4661 | 67.7% | 48.89 (47–55) | 2,642 | 3 and 4 | 41,199,368 |

Arm B made every hold step 1 SM, 1,277 steps down and 1,279 up, and it made fewer moves than this evening's compiled hold. This evening's compiled hold mixed steps from 1 to 5 SMs, including 47 steps of −4, 70 of +4, 2 of −5, and 4 of +5. The in-band share was lower, 69.9% against 74.7%, and the mean sat a little further from 1.5. Neither evening hold repeated this morning's 1.4919 and 85.4%. The thirty-ninth aggressive hold had a higher in-band share than tonight's Arm B hold, and it still jumped 6 to 10 SMs.

## Checks

The checks command Z = 1.5. They were run with the Arm B switches, Kp 1.0, Ki 1.5, Kd 0, and the slew limit. The gate number is still the CHECK mean. `z_cont` is the continuous mean over the same span. In-band share is the share of those continuous ticks inside the 0.08 band, scored on the last `n_cont` ticks.

| Check | Result | CHECK mean | Continuous mean | In 0.08 band | Closed rate |
|---|---|---|---|---|---|
| Gold | PASS | 1.435 | 1.478 | 76.7% | 395,062 pulses/s |
| Transfer | PASS | 1.445 | 1.477 | 75.2% | 169,208 pulses/s, 5.545 GFLOP/s |
| Episode | PASS | 1.528 | 1.478 | 71.3% | 447,714 pulses/s, 14.671 GFLOP/s |

Gold free-run was 584,850 pulses/s. Transfer free-run was 248,227 pulses/s, 8.134 GFLOP/s. Episode free-run was 666,197 pulses/s, 21.830 GFLOP/s. Gold dyno R² was 0.9947. Transfer R² was 0.9952. Episode R² was 0.8748. All three finished with `plant=0` and no `[SILENCE]` line.

The thirty-ninth checks at Kp 1.0 and Ki 1.5, without a slew limit, passed with continuous means 1.477, 1.489, and 1.493, and 98.2%, 96.6%, and 97.8% in band. Tonight's Arm B checks still passed, and a smaller share of ticks sat inside the band. The slew limit that quieted the full-pipe step size did not keep the light checks as tight.

## Power, clocks, silence, and plant change

On the busy load steps the board drew about 177–182 W mean, with peaks near 200–204 W. The die sat at 50–62 °C. The SM clock sat between 2,835 and 2,895 MHz. The Arm B flat hold drew 185.3 W mean, 152–216 W, at 58–63 °C. The compiled flat hold drew 184.2 W mean at 46–60 °C. No logger sample raised a power or thermal slowdown reason. Utilization stayed at 100% while the heavy kernel ran. The logger peak was 216.43 W and 63 °C. After the campaign the card was idle at 41 °C and about 39 W.

| Run | Power | Die | SM clock |
|---|---|---|---|
| Arm A load | 177.4 W (144.2–199.7) | 50–59 °C | 2,850–2,895 MHz |
| Arm B a load | 180.4 W (147.7–203.7) | 53–61 °C | 2,835–2,887 MHz |
| Arm B b load | 181.5 W (145.9–203.9) | 53–61 °C | 2,835–2,887 MHz |
| compiled load | 179.2 W (147.1–203.4) | 56–62 °C | 2,835–2,887 MHz |
| flat, Arm B | 185.3 W (152.3–216.4) | 58–63 °C | 2,835–2,887 MHz |
| flat, compiled | 184.2 W (148.9–211.1) | 46–60 °C | 2,850–2,895 MHz |

The light checks drew about 67–69 W. Gold sat at 46–50 °C, Transfer at 42–45 °C, and Episode at 40–42 °C.

The display stayed Enabled and the monitor stayed on. This pass did not blank the display. Xorg, cinnamon, and firefox stayed on the card.

`[PLANT]` did not print. The silence holds were the ordinary 2 ms hold-and-resume pairs. None released to 82. Arm A printed 18 pairs. Arm B a printed 62. Arm B b printed 5. The combined run printed 4. The compiled load step printed 3. The Arm B flat hold printed 3, and the compiled flat hold printed 2. The long pulse gap on the Arm B a load step stayed at 6.2 ms, short of the 40 ms release. The higher pair count on that one run did not become a silence release.

## What this says

The hard deadband cliff is real, and both levers can take the 6–10 SM jump out of the full-pipe hold. Arm A left steps of 4 and 5 SMs. Arm B left only 1 SM steps. That is the useful result.

The same levers did not keep the thirty-ninth recovery and a quiet hold at the same time. Arm A recovered the trailing 1 s mean in 4.28 s, slower than `7487a92`. Arm B recovered in 6.33 s and then 3.14 s. The first Arm B hold looked quiet. The repeat did not. The combined law was slower than either lever alone. The light checks at the Arm B switches passed, with 71–77% of ticks in band, against more than 96% on the thirty-ninth aggressive checks.

I would not land the smooth deadband, the slew limit, or Kp 1.0 and Ki 1.5. The compiled gains stay 0.55, 0.35, and 0. The landed law stays the hard deadband. `main` stays at `723aa25`.

If a later pass keeps one of these levers, the slew limit is the one that actually removed the multi-SM jump. It still needs a hold that repeats, and a recovery that stays inside 1–2 s on more than one run. Raising Kp to 1.5 before that hold is quiet would be the same mistake as landing the thirty-ninth gains.

## What this does not show

This pass does not change the compiled gains or the landed deadband. The shapes are test switches. It does not run Kp 1.5 or Ki 2.5. It does not run a 2 ms rate window. It does not put the integral on `e_eff`. It does not test a clock drop or a competing GPU load. It does not blank the display. The load-step `rate_ref` group near 42 million and the flat-hold group near 46.5 million are not one plant state, so the absolute rates are not compared across those runs. The results branch stays off `main`.
