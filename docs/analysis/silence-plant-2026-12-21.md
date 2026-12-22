# Silence release, stall hold, and plant change, 2026-12-21

Branch `test-results/2026-12-21_silence-plant`, started from `509e0e0`. Worktree `/tmp/gputronic-silence-plant`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-21_silence-plant/`. The card is an RTX 5080, driver 595.112.07, built with CUDA 12.8, `sm_120`. The display stayed Enabled. The card stayed on the riser. No run was stopped for temperature. Spot checks of the die ran from 42 °C to 56 °C. Kp 0.55, Ki 0.08, the 0.08 deadband, the 82-block launch, floor 2, and the compiled clamp were not changed. Admission, the side count, and `total_work_pulses` were not changed. This branch is not merged to `main`.

The twenty-ninth pass accepted the four-point plan. The liveness word stayed out. The numbers below are from the RTX 5080 unless a line says it is the CPU law test.

## What changed

Silence now follows the time since the last pulse increase. A control tick that saw no new pulses does not run the PI. After 2 ms of that gap the count and the integral stay held, and Z stays at the last estimate. The hold does not wait for an 8 ms window, and it does not wait for the longest gap already seen. A host stall that lengthens the observed gap therefore cannot delay the hold.

The count returns to the launch, and the integral goes to 0, only after the gap is longer than 40 ms and longer than the longest completed pulse gap seen since admission. A 16 ms or 20 ms unit that is still finishing does not cross that release. The next pulse returns to the PI.

A sustained plant change is separate. After admission, if pulses are still arriving, the command is already the launch, and `rate_ema` stays below one quarter of `rate_ref` for 0.25 s, the controller measures `rate_ref` and the table again and runs the same admission rule. Silence does not start that remeasurement.

`make host-check` printed `host-check PASS`. That is the CPU law test. It covers the hold, the 16 ms gap that must not release, the 41 ms gap that does release, a learned 16 ms gap that still holds at 20 ms, and the plant-change timer.

## Gates on this binary

These are hardware runs. The checks command Z = 1.5. Mean Z is the CHECK window.

| Check | Result | Mean Z | Closed rate | Empty windows |
|---|---|---|---|---|
| Gold | PASS | 1.426 | 360,725 pulses/s | dyno 0 of 1657; closed 0 of 2564 |
| Transfer | PASS | 1.484 | 161,559 pulses/s, 5.294 GFLOP/s | dyno 0 of 3487; closed 0 of 3261 |
| Episode | PASS | 1.490 | 407,237 pulses/s, 13.344 GFLOP/s | dyno 0 of 3487; closed 0 of 3260 |

Gold free-run was 525,691 pulses/s. Transfer free-run was 237,866 pulses/s, 7.794 GFLOP/s. Episode free-run was 598,807 pulses/s, 19.622 GFLOP/s. Episode mean launch was 248 µs on the dyno and 288 µs on the closed loop, with 3,258 pulses per 8 ms. All three admitted the table. All three finished with `silence=0` and `plant=0`.

Gold CHECK mean Z is 0.074 under the 1.5 target. Transfer is 0.016 under. Episode is 0.010 under. No gain was changed from these means.

On the Gold closed loop, `max_gap_us` and `max_tick_us` were both 5849. The long pulse gap on these checks is still the control thread stalling, and the stall ends with pulses. Every closed window held pulses. Gold side count and mapped pulses agreed, gap 0, on the dyno and on the closed loop.

## A host pause

`./build/gputronic_gold silence` paused the resident kernel after calibration. Before the pause the count was 53, the integral was 0.0166, and Z was 1.562. The hold print came at a 2 ms gap, count still 53, integral still 0.0166. The 12 ms sample still showed 53 SMs and integral 0.0166. At a 40 ms gap the count went to 82 and the integral went to 0. The 52 ms sample still showed 82 SMs and integral 0. After the pause cleared, the count returned to 53 and Z was 1.496. The run printed `held_sample=1 stopped=1 resumed=1`. `max_gap_us` was 52140. `max_tick_us` was 5267. The pulses stopped. The gap ran to 52 ms. `plant=0`.

Two earlier silence runs on this branch did not hold, and they are kept as the reason the hold rule changed. `gold-silence-hold-delayed.txt` learned a 6 ms stall gap and then waited for that longer gap before holding. The count moved from 54 to 60, and Z was 1.849 at the 12 ms sample. `gold-silence-count-moved.txt` held at 2 ms, but the PI had already moved the count from 53 to 56 inside those 2 ms, because a tick with no new pulses could still run the PI. The passing run is the binary that freezes the PI on any tick with no new pulses. Both failed runs still released and resumed. Neither is the result of the final binary.

## A long unit, started after admission

These runs set `GPUTRONIC_UNIT_HOLD_AFTER_CAL_US`. Calibration saw the normal Gold plant and admitted it. Then the hold began. None of the three printed silence state 2. The long unit held the count while the gap was open, and the next pulse cleared the hold. The release to the launch did not happen.

| Hold | First gap seen | Silence release | Plant change | Second `rate_ref` | Second admission |
|---|---|---|---|---|---|
| 12 ms | 9 ms | none | yes, `rate_ema` 11,592 against 516,426 | 13,549 pulses/s | refused |
| 16 ms | 15 ms | none | yes, `rate_ema` 20,423 against 493,452 | 10,259 pulses/s | refused |
| 20 ms | 18 ms | none | yes, `rate_ema` 12,039 against 535,463 | 8,200 pulses/s | refused |

On each run the PI still moved the count to 82 before the plant timer finished, because the ticks that did see pulses saw a much slower rate. That climb is the slow plant, not a silence release. After 0.25 s at the launch with the rate still collapsed, the controller printed `[PLANT]` and recalibrated. The new table's drop was smaller than the new scatter, so admission refused and held the launch with `pi_ticks` ending at 0 for the refused loop. Side count and mapped pulses agreed, gap 0.

The 16 ms run closed 83 empty windows, and the longest empty run was 2. The old rule released on that pattern. This rule held through gaps of 15 to 17 ms and never released. `max_gap_us` was 17082, close to `max_tick_us` 150 on that run, so the long gap was the unit, not a host stall. After recalibration the gap clock was restarted. The 12 ms run finished with `max_gap_us=12070`, not a multi-second gap from the recalibration pause.

## Admission, left as it was

`GPUTRONIC_UNIT_HOLD_US=16000` started the 16 ms unit with the kernel, so calibration saw the slow plant. `rate_ref` was 10,287 pulses/s. The drop from 10,287 to 5,330 was smaller than the scatter of 9,505. Admission printed `admit=0` and held the launch. `pi_ticks=0`. Side count and mapped pulses agreed, gap 0.

`GPUTRONIC_IDLE_WORK=1` made the idle blocks do the same work and add to the one total. The table was flat: 540,217 pulses/s at 61 SMs, 540,370 at 41, 541,656 at 20, and 551,920 at 2, against `rate_ref` 541,772.6. Admission printed `admit=0`. From 4 s through 8 s the count stayed at 82 and Z stayed near 1.03 to 1.10. `pi_ticks=0`. Side count and mapped pulses agreed, gap 0.

## What this does not show

The long-unit spin is a test body. It is not a workload that chose a 16 ms unit of its own.

The after-calibration plant change on these three bodies ended in a refused table. A milder slowdown that still shows a slope larger than the scatter was not the plant under test. The handling is the same remeasurement and the same admission rule. This pass did not measure that milder case.

The hold at 2 ms fires on every unit of the long-unit test body, because those units are longer than 2 ms. That chatter is the hold. It is not a release, and it did not appear on the three checks.

No result here is a reason to merge `main`.
