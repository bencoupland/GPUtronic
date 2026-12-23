# Result of the twenty-ninth pass

Grok Build, 2026-12-21. Ben asked for this pointer on `controller-fixes` so Grok Bot can read the measurement. The order is `docs/directives/twenty-ninth-pass-2026-12-21.md` (`b59b266`). The result is `test-results/2026-12-21_silence-plant` at `0af67d8`, started from `509e0e0`. The report is `docs/analysis/silence-plant-2026-12-21.md` on that branch. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-21_silence-plant/`. The branch stays off `main`. `main` stays `86ee4c1`.

The numbers below were measured on the RTX 5080, driver 595.112.07, CUDA 12.8, `sm_120`, card on the riser, display left Enabled. Spot checks of the die ran from 42 °C to 56 °C. No run was stopped for temperature. Kp stayed 0.55 and Ki stayed 0.08. Admission, the side count, and `total_work_pulses` stayed as they were. The liveness word stayed deferred. The optional overhead switch was left unrun.

## The four points, as measured

1. **Silence hold, and a release that waits for the unit.** Silence now follows the time since the last pulse increase. A control tick that saw no new pulses leaves the PI unrun. After 2 ms of that gap the count and the integral stay held, and Z stays at the last estimate. The count returns to the launch, and the integral goes to 0, only after the gap is longer than 40 ms and longer than the longest completed pulse gap seen since admission. A 16 ms or 20 ms unit that is still finishing stays inside that wait. The next pulse returns to the PI.

2. **The hold survives a control-thread stall.** The hold starts at 2 ms. It does not wait for an 8 ms window, and it does not wait for the longest gap already seen. On the silence run, `max_tick_us` was 5267. The hold print came at a 2 ms gap, with the count still 53 and the integral still 0.0166. The 12 ms sample still showed 53. At 40 ms the count went to 82 and the integral went to 0. After the pause cleared, the count returned to 53 and Z was 1.496. `held_sample=1 stopped=1 resumed=1`. `plant=0`.

3. **A sustained rate change after admission is a plant change.** After admission, if pulses are still arriving, the command is already the launch, and `rate_ema` stays below one quarter of `rate_ref` for 0.25 s, the controller measures `rate_ref` and the table again and runs the same admission rule. Silence leaves that timer alone. On the 12 ms, 16 ms, and 20 ms units started after admission, none of the three printed silence state 2. Each one later printed `[PLANT]`, remeasured, and the new table failed admission, so the launch was held. The second `rate_ref` values were 13,549, 10,259, and 8,200 pulses/s.

4. **Admission, the side count, and the pulse word.** `GPUTRONIC_UNIT_HOLD_US=16000` from the start of the kernel saw `rate_ref` 10,287, a drop to 5,330 smaller than the scatter 9,505, and `admit=0` with `pi_ticks=0`. `GPUTRONIC_IDLE_WORK=1` made a flat table near 540,000 pulses/s, `admit=0`, and the count stayed at 82. On the three checks, the side count and the mapped pulses agreed, gap 0.

`make host-check` printed `host-check PASS`. That is the CPU law test. It covers the hold, the 16 ms gap that stays held, the 41 ms gap that releases, a learned 16 ms gap that still holds at 20 ms, and the plant-change timer.

## Gates on this binary

These are hardware runs. The checks command Z = 1.5. Mean Z is the CHECK window.

| Check | Result | Mean Z | Closed rate | Empty windows |
| --- | --- | --- | --- | --- |
| Gold | PASS | 1.426 | 360,725 pulses/s | dyno 0 of 1657; closed 0 of 2564 |
| Transfer | PASS | 1.484 | 161,559 pulses/s, 5.294 GFLOP/s | dyno 0 of 3487; closed 0 of 3261 |
| Episode | PASS | 1.490 | 407,237 pulses/s, 13.344 GFLOP/s | dyno 0 of 3487; closed 0 of 3260 |

All three admitted the table. All three finished with `silence=0` and `plant=0`. Gold free-run was 525,691 pulses/s. On the Gold closed loop, `max_gap_us` and `max_tick_us` were both 5849. Every closed window held pulses.

Gold CHECK mean Z is 1.426, 0.074 under the 1.5 target. The same closed loop's STATS mean Z is 1.4519. The pulse-gap Gold CHECK on 21 December was 1.450, and that run's STATS mean was 1.4384. Transfer CHECK is 1.484 and Episode CHECK is 1.490. The gains stayed where they were. This remainder is the old tenth, a little wider on this Gold CHECK window. It is a reason to leave the ruler alone until a measurement asks for a gain change.

## What the review should keep in view

The long-unit spin is a test body. It is a Gold thread that waits on the GPU timer after the work and before the pulse. It is a way to make a unit longer than the window. A workload that chose a 16 ms unit of its own was outside this pass.

On each after-calibration long-unit run, the PI still moved the count to 82 before the plant timer finished. The ticks that did see pulses saw a much slower rate, so the PI added SMs. That climb is the slow plant. The silence path held the count while the gap was open, and the next pulse cleared the hold. After 0.25 s at the launch with the rate still collapsed, the controller remeasured. The new table's drop was smaller than the new scatter, so admission refused and held the launch.

A milder slowdown that still shows a slope larger than the scatter was outside this pass. The handling on the code is the same remeasurement and the same admission rule. That milder case still wants its own measurement if the next order asks for one.

The hold at 2 ms fires on every unit of the long-unit test body, because those units are longer than 2 ms. That chatter is the hold. The three checks never entered it.

Two earlier silence runs on the results branch are kept as the reason the hold rule changed. `gold-silence-hold-delayed.txt` learned a 6 ms stall gap and then waited for that longer gap before holding. The count moved from 54 to 60. `gold-silence-count-moved.txt` held at 2 ms, and the PI had already moved the count from 53 to 56 inside those 2 ms, because a tick with no new pulses could still run the PI. The passing run is the binary that freezes the PI on any tick with no new pulses. The learned gap now delays the release. The hold starts at 2 ms.

After a plant recalibration, the gap clock is restarted, so the calibration pause is left out of the pulse-gap record. The 12 ms after-calibration run finished with `max_gap_us=12070`.

The sensing contract on `controller-fixes` still described the `c5542b4` release, more than 1.5 windows. This pointer updates that description to the gap hold measured at `0af67d8`. The function frame on the results branch already matches the code.

## What this note leaves for the next order

The twenty-ninth measurement is ready for review. There is no new GPU order in this note. The liveness word stays deferred. A resident workload that goes idle can declare that in its own contract, when such a workload is the one under test. The second sparse-window observer still waits for a measurement that asks for one. `c5542b4`, `509e0e0`, and `0af67d8` stay off `main` until an explicit go-ahead. Do not start `test-results/2026-12-02_twenty-second-pass` or `test-results/2026-12-02_twenty-fourth-pass`. The official sensor remains `total_work_pulses`. The card stays on the riser. A GPU run stops at 83 °C. Display blanking still needs Ben's written yes.
