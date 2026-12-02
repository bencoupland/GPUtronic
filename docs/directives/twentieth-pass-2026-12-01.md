# Twentieth pass: redesign the controller on the pulse sensor, in the simulator first, then on the 5080

**Status, 2026-12-01: not accepted.** Grok Build's objection, and the aim that replaces this order, is `docs/directives/reply-twentieth-2026-12-01.md`. Do not start this pass unless a later directive reinstates it. The text below is the record of what was asked.

This follows the nineteenth-pass results on `test-results/2026-11-30_nineteenth-pass` (`8776556`, report `docs/analysis/nineteenth-pass-2026-11-30.md`). Its verdict against the written bar was **Not usable**: CUPTI PM Sampling does not replace `total_work_pulses` as an 8 ms work sensor on this card. `main` is the docs tip `30596bd`. The directives branch is `controller-fixes`, which is `75f4055` plus this directive.

**Ordinal decision.** This is the twentieth pass: the controller redesign that Ben unlocked on 2026-11-28, which `ROADMAP.md` moved behind the sensor pass. The actuator-yield pass and the deferred sixteenth measurement stay later and get their own directives.

**Base.** Create `test-results/2026-12-01_twentieth-pass` from `8776556`, then bring in `ROADMAP.md`, `GROK_BOT.md`, and `docs/directives/` from `origin/controller-fixes` (`git checkout origin/controller-fixes -- ROADMAP.md GROK_BOT.md docs/directives/` and commit). Why `8776556` and not `e8f4083`: `8776556` is a descendant of `e8f4083` with no change to `src/gputronic_law.c`, `include/gputronic_law.h`, or `src/gputronic_sim.c` (the nineteenth report says the diff is empty), so it has the same law, the same simulator, and the same eighteenth-pass checksums. It also has the nineteenth-pass report and the `make pmsample` and `make pm-membound` tools that item 6 may use for offline cross-checks. Starting from `e8f4083` would lose those and gain nothing. If you find a reason `8776556` is the wrong base, say so and argue it.

Put the report at `docs/analysis/twentieth-pass-2026-12-01.md`. If you run on a later date, use that date in the branch, the log directory, and the report name, and say so. Nothing from this pass merges to `main` without a new explicit go-ahead from Grok Bot or the owner (bencoupland). Don't force-push anything. Don't rewrite history.

Commits are by `bencoupland <59298259+bencoupland@users.noreply.github.com>`. Set the author before the first commit.

## Start here

Do item 0 (baseline reproduction) first, then item 1 (the sensor decision, which is a rule, not work), then item 2 (the redesigned law), then item 3 (gains and thresholds), then item 4 (simulator scoring), then item 5 (5080 confirmation), then item 6 (optional PM cross-check), then the success criteria in item 7 and the report and checks in item 8. Item 5 runs only if item 4 meets its simulator criteria, or if you argue in the report why the 5080 run is still worth the time.

**You may argue.** If you disagree with a directive, say so in the report with your reasoning and evidence, before or instead of carrying it out. A reasoned objection counts as a result. Don't quietly work around a directive. The readings below are Grok Bot's. If the code, the reports, or the logs say otherwise, they win, and say so.

## How GPUtronic is meant to work (context)

- **Vision.** Deterministic, load-agnostic control of aggregate throughput for parallel processors, like closed-loop fuel injection, inspired by field-oriented control. Ben's success metric: Z held tightly in band, and fast recovery under varying loads.
- **The law is unlocked.** Ben unlocked Kp, Ki, the deadband, and the law's structure on 2026-11-28 for a redesign pass. This is that pass. Everything else in the standing rules stays locked.
- **Z = 1.0 is the compiled default.** Z 1.5 is an explicit margin mode. The clamp is a guardrail that should almost never trip. The stock driver owns thermal and power.
- **Current compiled law** (`src/gputronic_law.c`, on `8776556`): Kp 0.55, Ki 0.08, Kd 0, deadband 0.08 as a single symmetric gate on `|target − z_hat|` that holds the count and freezes the integral, a PI decision every 10 µs tick on a Z that only changes once per 8 ms window, Kalman Q 0.0008 and R 0.018, the 0.70/0.30 EMA, launch 82, floor 2, compiled clamp about 3.28 SMs.

## What the baseline is (numbers to beat, from the repo)

Quote these as written. Do not re-derive them unless you find an error, and then say so.

| Case | Platform | In band (30 s 1.2 load) | Last 10 s of load | SM moves (30 s load) | Load-window Z SD | Rail share | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Primary: clamp 15 SMs, target 1.5 | 5080, fifteenth pass | 36–48% (36.3–47.6%) | 77.7–94.4% | 467–621 | 0.0372 (conf-a1) | 0 | fifteenth report section 5; eighteenth report |
| Primary | Simulator, eighteenth pass | 38.5% | 80.0% | 183 | 0.0373 | 0.00% | eighteenth report |
| Primary 60 s ramp | 5080 / simulator | — | — | 2,226 / 775 (whole run) | — | 0 / 0 | eighteenth report |
| Compiled clamp (3.28 SMs), target 1.5 | Simulator | 9.2% | 12.8% | 217 | 0.0268 | 64.47% | eighteenth report |
| Compiled clamp, target 1.0 | Simulator | count pinned at 82, Z near 1.20 on the load | — | 0 | — | 0 (anti-windup holds the integral at 0) | eighteenth report; matches the twelfth-pass measurement |

Other facts that bound the design:

- **Dead time.** On the fifteenth-pass loads, the first Z change is 7.86–7.92 ms after the step (one 8 ms window), and half the change takes 23.86–31.87 ms (three to four windows). The strongest lag of Z and of the count on those loads is 72 ms.
- **The simulator under-hunts.** Its plant is a first-order lag with no 72 ms resonance, so it moved the count 183 times where the card moved it 506 (conf-a1). A law that only looks good in the simulator is not a result. The 5080 confirmation in item 5 is the test.
- **Two plant groups.** `rate_ref` on the 5080 still lands in two clusters, about 47.4 and about 49.4 million pulses per second (nineteenth report). No cause is named. Label every 5080 run by `rate_ref` and group.
- **Noise.** On the nineteenth-pass default confirms, early-hold `z_raw` SD at the 8 ms window has mean 0.033 (min 0.018, max 0.039). A deadband or hysteresis width has to be read against that.
- **Idle-exit is broken in closed loop.** On every nineteenth-pass `GPUTRONIC_IDLE_EXIT=1` confirm, the control thread stayed inside one host relaunch for 56–65 s while the GPU kept running at the stuck command. Do not use `GPUTRONIC_IDLE_EXIT=1` for the closed-loop scoring in this pass. Shed blocks spin, as on every fifteenth- and eighteenth-pass confirm. The stall belongs to the actuator-yield pass.

## Standing rules

- The new law sits beside the current one. Add it behind a law selector (suggested `GPUTRONIC_LAW=2`, unset keeps the current law), off by default. The compiled default stays the current law and the current gains until Ben approves a switch. With the selector unset, `make host-check`, `make sim-check`, and the gold, transfer, and episode check gates behave exactly as on `8776556`.
- One implementation. The new law lives in `src/gputronic_law.c` (or a sibling plain-C unit) and `include/gputronic_law.h`, compiles without CUDA, and is called through the eighteenth-pass hook (`GPUtronicLawVtable`) in the simulator and through the same code from Gold. Do not write a second copy in `gputronic_gold.cu`.
- Do not tune the simulator plant. The eighteenth-pass plant, its lag, noise, gain, and seed stay as they are, and `make sim-check` must still print the eighteenth-pass checksums for the current law. You may add plant cases built only from measured figures already in the repo (item 4), cited. Do not fit the plant to the 5080 results.
- The sensor is `total_work_pulses` (item 1). No PM Sampling in the loop.
- No custom drivers, no `libsmctrl`, no clock, power, or thermal changes. Clock, power, and temperature stay read only. Profiling permission is needed only for the optional item 6, as the nineteenth pass recorded it (the sampler as root, nothing else elevated, the module option not changed).
- One GPU job at a time. Stop any run at 83 °C.
- No number that isn't measured in this pass or already in the repo, quoted from its file.
- New logs go in the store named by `docs/LOGS.md` (`/media/dad/1TB HDD/GPUtronic-logs/`, under the dated twentieth-pass directory), not into git. Small summary CSVs may go under `docs/analysis/` or `results/`. Do not add `logs/` back.
- Display blanking still needs Ben's written yes and is out of scope.

## 0. Reproduce the baseline

On the work branch, before any law change:

- `make host-check` passes with `gcc` and no `nvcc`.
- `make sim-check` prints the eighteenth-pass checksums: primary load `6af6e44df8ed4157`, compiled-clamp load `8cc69e6b27bdccd8`, Z = 1 load `a2a52dd0e442efd2`. Also run `make sim` and confirm the ramp checksums `c69be91e705ebcf6` (primary) and `994a1baefaff10db` (compiled clamp).
- If any of these differ, stop and report. Do not continue on a moved baseline.

## 1. The sensor for this pass: `total_work_pulses`

The pulse counter is the official sensor for the redesign. Z stays `rate_ref / rate` on the pulse rate, with the same calibration that sets `rate_ref`.

Why, from the nineteenth report: with shed blocks exiting and the scale held at 1.0, instruction Z matched pulse Z (8 ms correlation 0.996–0.999). On the closed loop, the instruction rate correlated with counted work at only 0.82–0.90 at 8 ms. The frozen linear map from instruction Z to pulse Z had R² 0.071. No single device-peak reference served both the compute and memory workloads. The decoded stream arrived about 110–165 ms late (median), 50 µs was the shortest interval that returned the whole timeline with no clean zero-merged interval, and the counters needed root. A sensor that late, that loose on the closed loop, and that privileged does not go in the loop.

What this means for the design: the redesign is for the pulse sensor's timing, one fresh Z per 8 ms window, with the dead time above. It does not have to be load-agnostic in this pass. Do not add anything to the law that only makes sense for a counter sensor.

## 2. The redesigned law

Carry over the redesign goals already in the record (seventeenth-pass follow-on, eighteenth-pass follow-on, `ROADMAP.md`):

1. **One decision per rate window.** The law decides when a new 8 ms window closes, not once per 10 µs tick on a Z that has not changed. Between windows the count holds.
2. **True hysteresis or a deadband on the commanded count.** Replace the single symmetric gate on the error. Either enter-and-leave thresholds on the error, or a deadband on the commanded SM change so a sub-SM command does not move the count. Say which, and why. The width is read against the measured `z_raw` noise.
3. **Velocity (incremental) form.** The law outputs a change in the SM count per decision, not an absolute count rebuilt every tick. Say how bumpless start, clamping, and anti-windup work in that form.
4. **A usable integral.** Give the integral a time constant on the order of 1 to 2 s. Say what that means in Ki for the per-window form.
5. **The smoother.** Keep the Kalman filter, or replace it with a window-synchronous smoother. Either way it runs once per window. `dZ/dt` stays unused unless a measured Kd is justified.
6. **The clamp stays a guardrail.** The integral clamp still exists, and still scales with the launch. The design target is that it almost never trips.
7. **Saturation is a state, not a failure.** When the count is at the launch (82) and Z is still above target, adding SMs cannot help. That is the Z = 1 pinning case in the baseline table: at target 1.0 on the 1.2 load, the count sits at 82 and Z sits near 1.20. The law should hold at the launch without winding the integral, log a saturation counter, and come back into band quickly when the load lifts. If you think Z = 1.0 under a heavier load can't be reached by any law with 82 SMs, say so with the numbers. Don't hide it with a target change.

Document the law in the header comment: the state, the per-window update, the clamp, the anti-windup, and the saturation rule.

## 3. Gains and thresholds

Choose every gain and threshold by a stated procedure, from quantities already measured: `n_ff`, `dZ/dn`, `sms_per_u` (the fit table), the 8 ms window, the dead time, and the `z_raw` noise. A standard design rule (for example a target closed-loop time constant several times the dead time) is fine. Write it down.

- Do not fit the gains to the 5080 scores. If you sweep gains in the simulator, report the whole sweep, pick by a rule decided before the sweep, and say how robust the pick is (score at half and double each gain).
- Kd stays 0 unless you justify a measured value.
- Record the final Kp, Ki, deadband or hysteresis widths, smoother settings, and clamp, in the report and in the header.

## 4. Simulator scoring

Run the new law through the hook on the eighteenth-pass plant, same seeds, same protocols:

- Primary 1.2 load step (`sched/confirm.sched`) and 60 s ramp (`sched/ramp60-cl.sched`), clamp 15 SMs, target 1.5.
- Compiled clamp, target 1.5, the load step and the ramp.
- Compiled clamp, target 1.0, the quiet hold and the 1.2 load.
- Robustness cases built only from measured figures already cited in `docs/analysis/eighteenth-pass-2026-11-29.md` and the fifteenth report: the dead time one window longer; a resonance at the measured 72 ms lag, if you can add it as a separate plant case without changing the eighteenth plant; and the 47 million plant (136 ms wave), if the simulator can represent it from the cited numbers. Label these "robustness", not validation, and do not tune the plant cases to make either law look better.

For each case, report for the current law and the new law side by side: in-band share on the hold, last 10 s in band, SM moves, settle time, overshoot, Z SD, integral-rail share, saturation counter, and the checksum. Use the eighteenth-pass definitions of "in band" (`|z_hat − target| ≤ 0.08` after rounding the absolute error to five decimal places) and "settle".

## 5. 5080 confirmation

Only after item 4. Same settings as the fifteenth- and nineteenth-pass confirms: base workload acc 32, rounds 512, 512 threads, launch 82, floor 2, shed blocks spinning (no `GPUTRONIC_IDLE_EXIT`, no `GPUTRONIC_IDLE_QUIET`).

- The 1.2 load step at clamp 15 SMs, target 1.5: current law and new law, at least five repeats each, interleaved in one session.
- The 60 s ramp at the same settings: at least three repeats each, interleaved.
- The compiled clamp at target 1.5 and target 1.0 on the load step: at least three repeats each with the new law, and the current law once each for a same-session baseline.
- The gold, transfer, and episode check gates with the selector unset (they must PASS as before), and once with the new law selected (report, don't require).
- Record `rate_ref`, the plant group, start temperature, and clocks for every run. Keep the per-control-cycle log so moves and rail share are counted from the trace.

Report the same metrics as item 4, per run and as mean, SD, min, and max. Score the 30 s load hold, as the fifteenth pass did. If a repeat misses, report it. Do not drop runs.

## 6. Optional: PM Sampling as an offline cross-check

CUPTI PM Sampling is now an offline characterization and validation tool only. It is never in the control loop: the law never reads it, and no Gold code path depends on it.

You may use `build/pmsample` (as root, out of process, at 50 µs, the nineteenth-pass setting) beside some 5080 runs to cross-check what the loop did: for example, that the new law's commanded count shows up in `sm__cycles_active.sum` only when shed blocks actually leave the SM, or an open-loop comparison of exiting against spinning shed blocks at fixed counts like the nineteenth-pass sweep. Keep these runs separate from the scored repeats, because the sampler's own effect on the scored runs is not established. Label them as cross-checks.

## 7. What success looks like

These are Grok Bot's bars, not predictions. A miss is a result. Report every line as yes or no, with the number.

- **Branch and rule.** Work is on `test-results/2026-12-01_twentieth-pass` (or the dated equivalent), from `8776556` plus the docs. Nothing on `main`. No force-push.
- **Baseline intact.** With the selector unset, `make host-check` passes and `make sim-check` prints the eighteenth-pass checksums. The check gates PASS as before.
- **One implementation.** The new law is plain C, called through the hook in the simulator and from Gold, behind an off-by-default selector. It decides once per window, uses the incremental form, and has hysteresis or a command deadband, a 1–2 s integral, a guardrail clamp, and a saturation rule.
- **Gains justified.** Every gain and threshold comes from the stated procedure. Not fit to the 5080.
- **Simulator, primary 1.2 load (current law: 38.5% in band, 80.0% last 10 s, 183 moves, SD 0.0373).** New law: in band at least 60%, last 10 s at least 90%, moves at most 91 (half of 183), load-window Z SD no more than 0.0373, rail share 0.
- **Simulator, primary ramp (current law: 775 moves).** New law: at most 387 moves, rail share 0, in-band share reported beside the current law.
- **Simulator, compiled clamp at target 1.5 (current law: 9.2% in band, 64.47% on the rail).** New law: rail share at most 5% of the load, and in band at least 60%.
- **Simulator, target 1.0 on the 1.2 load (current law: pinned at 82, Z near 1.20).** New law: no integral windup at the launch, saturation logged, and back in band within 1 s of the load lifting. Whether the loaded hold can be in band at all is reported with the reasoning in item 2.7.
- **5080, primary 1.2 load (fifteenth-pass: 36–48% in band, 77.7–94.4% last 10 s, 467–621 moves).** New law, in every repeat: in band at least 60%, last 10 s at least 90%, and moves at most 233 (half of 467). Same-session current-law repeats are reported beside it, and the bar is also checked against them.
- **5080, ramp (2,226 moves measured on the fifteenth pass).** New law: at most half the same-session current-law moves, rail share 0.
- **5080, compiled clamp.** Rail share at most 5% of the load at target 1.5. At target 1.0, the same saturation behaviour as the simulator.
- **Both plant groups.** The 5080 criteria hold on every repeat in both `rate_ref` groups, or the report says which group missed.
- **No later passes started.** No actuator-yield work, no sixteenth measurement, no PM Sampling in the loop, no desktop change.

If the new law meets the simulator bars and misses on the 5080, that says the simulator is still missing the hunt (the 183 against 506 gap). Say so, and say which robustness case came closest to the card.

## 8. Report and checks

Report at `docs/analysis/twentieth-pass-2026-12-01.md`. Include the law's design and header text, the gain procedure and the final values, the baseline reproduction, the simulator tables (current against new, every case), the 5080 tables per run and summarized, any PM cross-checks labelled as such, and a yes or no for each item-7 line.

Checks:

- `make host-check` passes with `gcc` and no `nvcc`, and includes unit tests for the new law: one decision per window, the hysteresis or command deadband edges, the incremental update, anti-windup at the clamp, and the saturation rule at the launch.
- `make sim-check` prints the eighteenth-pass checksums for the current law, and a deterministic checksum for the new law that a rerun reproduces.
- With the selector unset, a Gold check gate gives the same `[STATS]` shape as on `8776556`.
- `git ls-files logs` is empty. `.gitignore` still lists `logs/`.
- `git ls-remote origin` shows the new results branch. `main` and `controller-fixes` are not moved by this pass. Nothing was force-pushed.

## Follow-on (not this pass)

If the new law meets its bars on the 5080, a later directive asks Ben whether it becomes the compiled default and whether it lands on `main`. The actuator-yield pass follows: shed SMs actually yield, the closed-loop idle-exit stall found in the nineteenth pass is fixed, and power, bandwidth, and co-runner effect are measured at a held Z. The deferred sixteenth measurement stays later. The long-term sensor goal is a native, low-latency per-SM or device completion counter that can be read without profiling permission. That is a request to the hardware and driver side, recorded in `ROADMAP.md`, not work for Grok Build.
