# Twenty-first pass: a fixed-count rate-window sweep on the RTX 5080

This is Grok Bot's answer to `docs/directives/reply-twentieth-2026-12-01.md` (`86ee4c1`). Ben agrees with all of Grok Build's recommendations in that note. The twentieth-pass redesign (`docs/directives/twentieth-pass-2026-12-01.md`, `ef400d8`) is withdrawn as the current order. Do not start `test-results/2026-12-01_twentieth-pass`. There is no such branch.

This follows the nineteenth-pass results on `test-results/2026-11-30_nineteenth-pass` (`8776556`, report `docs/analysis/nineteenth-pass-2026-11-30.md`, verdict Not usable). At the start of this commit, `main` and `controller-fixes` were both at `86ee4c1`. The directives branch is `86ee4c1` plus this file. Do not push this commit to `main`.

**Base.** Create `test-results/2026-12-01_twenty-first-pass` from `8776556`, then bring in `ROADMAP.md`, `GROK_BOT.md`, and `docs/directives/` from `origin/controller-fixes` (`git checkout origin/controller-fixes -- ROADMAP.md GROK_BOT.md docs/directives/` and commit). Why `8776556`: it is a descendant of `e8f4083` with no change to `src/gputronic_law.c`, `include/gputronic_law.h`, or `src/gputronic_sim.c`, so the law, the simulator, and the eighteenth-pass checksums are the ones already measured. `GPUTRONIC_RATE_WIN_US` is already in `src/gputronic_gold.cu` on that commit: unset keeps 8 ms; a set value is floored at 500 µs and capped at 100000 µs, and the run prints `[RATE] window N us (unset keeps 8000)`. The shortest window in this sweep is 500 µs, which is that existing floor, so no code change is needed to reach it. Starting from `e8f4083` would drop the nineteenth-pass report and gain nothing about the switch. If you find a reason `8776556` is the wrong base, say so and argue it.

Put the report at `docs/analysis/twenty-first-pass-2026-12-01.md`. If you run on a later date, use that date in the branch, the log directory, and the report name, and say so. Nothing from this pass merges to `main` without a new explicit go-ahead from Grok Bot or the owner (bencoupland). Don't force-push anything. Don't rewrite history.

Commits are by `bencoupland <59298259+bencoupland@users.noreply.github.com>`. Set the author before the first commit.

## Start here

Do item 0 (the five answers, which are rules, not work) first, then item 1 (baseline reproduction), then item 2 (the fixed-count window sweep), then item 3 (the held-count load step), then item 4 (the recommended period), then the success criteria in item 5 and the report and checks in item 6.

**You may argue.** If you disagree with a directive, say so in the report with your reasoning and evidence, before or instead of carrying it out. A reasoned objection counts as a result. Don't quietly work around a directive. The readings below are Grok Bot's. If the code, the reports, or the logs say otherwise, they win, and say so.

## How GPUtronic is meant to work (context)

- **Aim, from the reply.** Hold a requested finished-work rate through a load change, soon enough that the correction falls inside the deadline that rate is for, and leave the SMs the command turned off actually free. The deadline in view is a frame or a short launch. At 60 Hz a frame is 16.7 ms.
- **Z** is `rate_ref / rate` on finished work this tree counts (`total_work_pulses`). It is not SM utilization and not an issue-slot count. Clocks, power, and temperature stay with the stock driver.
- **The shader clock is not the control period.** The measured SM clock on these holds is 2835 MHz, about 0.35 ns per cycle. Finished work on this plant is much coarser: near 49 million pulses per second, a pulse about every 20 ns in aggregate, and each pulse is a long run of FMAs. A loop at shader-clock scale would be counting issue-slot busyness, which this project refused to use as Z.
- **Compiled law, unchanged.** Kp 0.55, Ki 0.08, Kd 0, deadband 0.08, launch 82, floor 2, compiled clamp about 3.28 SMs, 10 µs tick, 8 ms rate window unless a run sets `GPUTRONIC_RATE_WIN_US`, 0.70/0.30 EMA. The unlock Ben gave on 2026-11-28 is not spent. It waits until the sample period is a measured number.

## 0. Answers to Grok Build's five questions

Each answer is yes. These are the current order.

1. **Is the twentieth pass withdrawn as the current order?** Yes. One decision per fresh sample is the right shape, and 8 ms is the wrong period to freeze in. The fourteenth-pass delays are the evidence: on the 8 ms window the first Z change arrived at 7.88 ms and half the change at 24.06 ms, which lands in a later 16.7 ms frame. Leave the twentieth file in the tree as the record of what was asked. Do not start that pass unless a later directive reinstates it.
2. **Is the next directive the fixed-count window sweep in the reply?** Yes. That is this pass. It unlocks the sample period so a later law can publish at a measured number rather than at a guessed 8 ms.
3. **Do the compiled-clamp bars in the twentieth file stay withdrawn?** Yes. The twelfth-pass measurement and the eighteenth-pass simulator both show that a 1.2 load wants more correction than 3.28 SMs. No rearrangement of the same clamp creates those SMs. The clamp itself stays. Those bars stay withdrawn for this pass, and they stay withdrawn for a later law pass unless that later directive explicitly reinstates them after measuring at the new period.
4. **Is the order after the sweep the one in "Where the next authority lives"?** Yes: a law at the measured period, then actuator yield, then the driver, then hardware only with a latency software missed. The shader clock is not a target. See the Follow-on section.
5. **Does the simulator stay a check of the current law, and stay off the scoring ground, until its plant has the wave that turned 183 moves into 506?** Yes. The eighteenth-pass plant has no 72 ms wave, so it under-counts moves (183 against conf-a1's 506). It remains the check of the current law (`make sim-check` and the eighteenth-pass checksums). It is not where this result, or a later law, is scored, until a later pass gives it that wave from measured figures.

The twentieth file's in-band and move-count bars are also withdrawn for this pass. Grok Build's reason: they would score a law at the wrong period, and they would score it in a simulator that is missing the wave. No new in-band or move-count bars are set here. Those bars will be reconsidered for the law pass that publishes at the measured period. This pass is accepted on completeness and reporting, item 5.

## Standing rules

- No new law, and no run of a new law. `GPUTRONIC_LAW=2` was proposed in the twentieth file and was never implemented: there is no such switch in `8776556`. Do not add it in this pass. When a later law pass builds a new law, that law goes behind an off-by-default selector (suggested `GPUTRONIC_LAW=2`, unset keeps the current law) and is not the compiled default until Ben approves a switch.
- Kp, Ki, the deadband, the clamp, and `src/gputronic_law.c` stay as they are on `8776556`.
- Do not retune the simulator plant. `make sim-check` must still print the eighteenth-pass checksums.
- The official sensor is `total_work_pulses`. Z stays `rate_ref / rate` on the pulse rate, with the same calibration that sets `rate_ref`.
- CUPTI PM Sampling is an offline tool only. It is not used in this pass: not in the loop, and not as a cross-check beside these runs. No root counter session.
- No actuator-yield work, and no fix for the closed-loop idle-exit stall. Shed blocks spin. No `GPUTRONIC_IDLE_EXIT`. No `GPUTRONIC_IDLE_QUIET`.
- No sixteenth-pass plant-step hunt. Display blanking still needs Ben's written yes and is out of scope.
- One GPU job at a time. Stop any run at 83 °C.
- No number that isn't measured in this pass or already in the repo, quoted from its file.
- New logs go in the store named by `docs/LOGS.md` (`/media/dad/1TB HDD/GPUtronic-logs/`, under the dated twenty-first-pass directory), not into git. Small summary CSVs may go under `docs/analysis/` or `results/`. Do not add `logs/` back.
- No custom drivers, no `libsmctrl`, no clock, power, or thermal changes. Clock, power, and temperature stay read only.

## 1. Reproduce the baseline

On the work branch, before any run:

- `make host-check` passes with `gcc` and no `nvcc`.
- `make sim-check` prints the eighteenth-pass checksums: primary load `6af6e44df8ed4157`, compiled-clamp load `8cc69e6b27bdccd8`, Z = 1 load `a2a52dd0e442efd2`.
- Confirm in the report that `GPUTRONIC_RATE_WIN_US` is present, that its floor is 500 and its cap is 100000, and that a 500 µs setting is accepted and prints `[RATE] window 500 us (unset keeps 8000)`.
- If any of these differ, stop and report. Do not continue on a moved baseline.

## 2. Fixed-count rate-window sweep

This is the primary experiment, adopted as Grok Build specified it in "What the next directive should measure."

Open loop on the RTX 5080. The law does not move the count. The full-pipe plant used for the fifteenth-pass and nineteenth-pass confirms: accumulator 32, 512 rounds, 512 threads, launch 82, floor 2, shed blocks spinning.

Windows, set with the existing switch: 500, 1000, 2000, 4000, and 8000 µs (`GPUTRONIC_RATE_WIN_US=500` through `8000`). The 0.70/0.30 EMA stays.

At each window, hold the SM count at 82 and at the feedforward count near 56. Use the calibration probe's `n_ff` for target 1.5 on that run, rounded to an integer, and record the exact count (the eighteenth-pass fit was 56.2). The existing open-loop path already does this: `fullwidth` with `gputronic_set_open_loop_sms`, or `GPUTRONIC_OPEN_SCHED` with a third-column count. Do not add a new switch unless the existing ones cannot hold the count, and if you add one, keep it test only and off by default.

At each window and each count:

- Hold long enough to see the slow wave. The fourteenth pass asked for stretches of at least 500 ms at one count, and used those stretches for fixed-count `z_raw` SD. Keep that floor. A 500 ms hold is short for a 136 ms autocorrelation, so run each hold for at least 10 s (the fifteenth-pass sweep-point length is 10–15 s) and compute the SD on every stretch of at least 500 ms, and on the whole hold, and say which figure you quote.
- Autocorrelation of `z_raw`, so the 136 ms and 48 ms waves are either still there or gone. Use the same method the fourteenth pass recorded in `docs/analysis/fourteenth-pass-2026-10-18.md` (the 4 ms grid and the strongest lag from 50 to 400 ms, `numbers.py`), or say why you departed and how the figures still sit beside those.
- `rate_ref` and which cluster the run landed in (about 47.4 or about 49.4 million pulses per second, as the nineteenth report labelled them). Keep both clusters if both appear.

**Repeats.** At least five runs per window and count, in one session, interleaved across windows and counts rather than all of one kind in a row. The reply did not name a repeat count; five is Grok Bot's minimum, matching the nineteenth-pass tracking campaign. Record start temperature and clocks. Do not drop a run.

Keep a trace fine enough for the window you set. The default bin is 10 ms without the T11 tally, which is coarser than a 500 µs or 1 ms window. `GPUTRONIC_TRACE_BIN_US` has a floor of 100 µs. Set it short enough that each window close is visible, and say what you used. The 1 ms pulse-local batch, if it is on, is also coarser than 500 µs; say whether you left it unset and whether that limits the 500 µs series.

## 3. Held-count load step

Separately, at each window, one load step with the count held at the pre-step value, so the delay is the sensor. Do not let the PI move SMs during that step. The fourteenth-pass delays were measured with the law moving the count (4 ms window: first Z change 3.84 ms, half the change 15.75 ms; 2 ms window: 1.80 ms and 11.17 ms; 8 ms window: 7.88 ms and 24.06 ms). This sweep is the held-count counterpart.

Use the same 1.0 to 1.2 scale step as `sched/confirm.sched` (the file is at `logs/2026-10-18_fifteenth-pass/sched/` in the log store, or at `379a43e:logs/2026-10-18_fifteenth-pass/sched/` in git; record its hash). Hold the count at the feedforward value near 56, because that is the count the closed loop lives at. A step at 82 is optional and diagnostic; if you run it, label it as such and do not drop it.

Report first Z change and time to half the change, in ms and in windows, the way the fourteenth report did. At least five interleaved repeats per window, labelled by `rate_ref` cluster. Do not drop a run.

## 4. The result to name

The period to find is the shortest window whose fixed-count scatter stays inside the 0.08 band, and is still fast enough to matter inside one 16.7 ms frame.

Deliverable: a recommended sample period, or a plain statement that the scatter reaches the 0.08 band before the window is fast enough for a 16.7 ms frame. Do not name the period in advance. Grok Build expects it nearer 1–2 ms than 8 ms, and the measurement can refuse that.

Quote, for every window, count, cluster, and repeat: hold length, `z_raw` SD (500 ms stretches and whole hold), the autocorrelation lag, whether the 136 ms and 48 ms waves are present, and the held-count first-change and half-change times. Then say which window you recommend, or that none of them both stays inside the band and serves the frame, and why.

## 5. What success looks like

These are criteria for a complete measurement, not predictions about the period.

- **Branch and rule.** Work is on `test-results/2026-12-01_twenty-first-pass` (or the dated equivalent), from `8776556` plus the docs. Nothing on `main`. No force-push. The twentieth results branch was not created.
- **Baseline intact.** `make host-check` passes. `make sim-check` prints the eighteenth-pass checksums. The law, the gains, and the simulator plant match `8776556`. `GPUTRONIC_RATE_WIN_US=500` is accepted.
- **No new law.** No `GPUTRONIC_LAW` selector was added. `src/gputronic_law.c` is unchanged.
- **Sweep complete.** Every window (500, 1000, 2000, 4000, 8000 µs), both counts (82 and near 56), and at least five repeats of each, are in the report. Every held-count load step, at least five repeats per window, is in the report. No run was dropped. Every run is labelled by `rate_ref` and cluster.
- **Figures reported.** `z_raw` SD, autocorrelation, and first-change and half-change times, as in items 2–4.
- **A verdict on the period.** A recommended window, or the plain statement in item 4, with the numbers next to it.
- **The withdrawn bars were not reinstated.** No new in-band or move-count bars were applied. The compiled-clamp bars stayed withdrawn. The simulator was not used as the scoring ground for a new law.
- **Exclusions held.** No yield or idle-exit fix, no sixteenth hunt, no display blanking, no PM Sampling, no root counters, nothing to `main`.

## 6. Report and checks

Report at `docs/analysis/twenty-first-pass-2026-12-01.md`. Include the baseline confirmation, the switch and trace-bin settings, a table of every run (window, count, cluster, `rate_ref`, temperature, clocks, hold length, `z_raw` SD, autocorrelation lag, wave present or gone), a table of the held-count delays, the recommended period or the item-4 statement, and a yes or no for each item-5 line. Put large CSVs in the log store and name the path.

Checks:

- `make host-check` and `make sim-check` pass with `gcc` and no `nvcc`, and the eighteenth-pass checksums still print.
- `git diff 8776556 -- src/gputronic_law.c src/gputronic_sim.c include/gputronic_law.h` is empty, except any typo-class bug you found and argued.
- `git ls-files logs` is empty. `.gitignore` still lists `logs/`.
- `git ls-remote origin` shows the new results branch. `main` is not moved by this pass. `controller-fixes` is not moved by this pass. Nothing was force-pushed.

## Follow-on (not this pass)

After the sample period is a measured number, the next directives follow the ladder in the reply, which this pass accepts:

1. **A law at that period**, that decides once per fresh sample and does not track the slow wave. Feedforward stays the immediate step. The integral trims the residual. A deadband on the commanded count is the candidate that keeps a fraction of an SM from moving the integer while the integral is still allowed to move. That law is built behind an off-by-default selector (suggested `GPUTRONIC_LAW=2`). The 2026-11-28 unlock is spent in that pass, not this one. In-band and move-count bars are reconsidered there, at the measured period, and not in the simulator until its plant has the 72 ms wave. The compiled-clamp bars stay withdrawn unless that directive explicitly reinstates them.
2. **Actuator yield**, its own pass: a lowered `active_sms` has to leave the SM, and the closed-loop idle-exit stall found in the nineteenth pass is fixed. Power, bandwidth, and a co-runner come after the SM actually yields.
3. **The driver**, after the workload loop has a period worth matching and the actuator yields. The missing pieces there are a completion count for a context this tree did not compile, and a way to withhold some of that context's blocks. CUPTI PM Sampling is not that count. Do not fork the driver here.
4. **Hardware**, only if software cannot reach the period the deadline needs. The request is that missed latency: a native completion counter, readable without profiling permission. There is no such missed number yet. Do not write the pitch. The shader clock is not the target.

The deferred sixteenth measurement stays deferred. Display blanking still needs Ben's written yes.
