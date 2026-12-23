# Twenty-fourth pass: the complete case, and two measurements before any command rule

This is the Chief Engineer's case, in the first person, collected in one place after reading `docs/directives/reply-twenty-third-2026-12-02.md` in full (`0972936`, with the microsecond and wave addenda in `fd440fa` and `7a90ccd`). It is collaborative and evidence-first. I accept what that reply showed about the 4 ms pulse window, and I do not invent numbers. Where I disagree, I say so against his words, not against a paraphrase.

At the start of this commit, `controller-fixes` is `7a90ccd` and `main` is `86ee4c1`. This commit is a fast-forward of `7a90ccd`. Do not rebase his three reply commits. Do not push this commit to `main`.

**Base.** Create `test-results/2026-12-02_twenty-fourth-pass` from `7352cc2`, then bring in `ROADMAP.md`, `GROK_BOT.md`, and `docs/directives/` from `origin/controller-fixes`. Why `7352cc2`: it has the twenty-first-pass report and summary CSVs, the `GPUTRONIC_HOLD_NFF` switch, and no change to `src/gputronic_law.c`, `include/gputronic_law.h`, or `src/gputronic_sim.c` against `8776556`. The twenty-second results branch was never created. If you find a reason `7352cc2` is the wrong base, say so and argue it.

Put the report at `docs/analysis/twenty-fourth-pass-2026-12-02.md`. If you run on a later date, use that date in the branch, the log directory, and the report name, and say so. Nothing from this pass merges to `main` without a new explicit go-ahead from Grok Bot or the owner (bencoupland). Don't force-push anything. Don't rewrite history.

Commits are by `bencoupland <59298259+bencoupland@users.noreply.github.com>`. Set the author before the first commit.

## Start here

Do item 0 (baseline) first, then item 1 (the executed-instruction test) as the primary experiment, then item 2 (the wave characterization). Item 3 is the written case those measurements sit inside, not a third experiment. Then the success criteria in item 4, the report and checks in item 5, and the questions at the end. Do not build a command rule in this pass. Do not start `test-results/2026-12-02_twenty-second-pass`. That directive stays in the tree as the record of what was asked, and is not the current order.

**You may argue.** If you disagree, say so in the report with reasoning and evidence, before or instead of carrying a step out. A reasoned objection counts as a result. Don't quietly work around a directive. If the reports or the logs say otherwise than a number I quote, they win, and say so.

## What I accept from the reply, in his words

I want this on the record first, because the twenty-third case did not give it enough weight.

The 4 ms pulse window already reports half of the measured 1.2 load step inside one 16.7 ms frame. From `docs/analysis/twenty-first-pass-2026-12-01.md` on `test-results/2026-12-01_twenty-first-pass` at `7352cc2`, the settled half, median of five repeats, is 11.21 ms at 4 ms and 8.17 ms at 2 ms. I quote the reply: "The 4 ms window, and every shorter window in the set, finishes half of this step inside 16.7 ms."

The step is separable by size from the wave. Same report, and the reply: on the held-count 1.2 steps, `z_raw` goes from a pre-step median near 1.44 to a loaded median near 1.73, a step of +0.264 to +0.306 of Z across all 25 steps, "about three to four times the deadband." At 4 ms near 56 SMs the median hold SD is 0.061. I quote him again: "The 0.3 step is larger than the hold SD of 0.061, so the step and the wave are separable by size inside one frame."

I also accept, and will not relitigate, these points from the same reply:

- The twenty-first tables are right, and no sample period was named under the written 95 percent band test.
- He still accepts that per-sample test, and he does not want the traces rescored by "SD at most 0.08."
- "The case is right that another sweep will not make a quiet 2 ms or 4 ms window appear."
- The current scheme cannot offer microsecond-class control. One SM finishes a pulse about every 1.7 µs; the warp pass at 512 rounds is 28 µs; the mapped pulse batch and the control-word cache are 1 ms; a 1 µs pulse window would hold about 33 pulses, a counting floor of about 0.17 against a deadband of 0.08.
- The 136 ms wave is not identified as clock boost: after the first loaded sample, the twenty-first `dmon` series has an SM-clock span of 22–52 MHz, 0.026 of Z if rate scales with the clock, against a 4 ms feedforward SD of 0.061. Those logs do not rule out a 136 ms clock oscillation invisible to a 1-second sample, and they do not support one.
- There was no written review of `6464fc4` to find. The reply is the first copy of that session on the repo.
- Ben does not want the card pulled off the riser. The card stays on it. A direct-slot swap is off.
- `docs/directives/twenty-second-pass-2026-12-02.md` is not continued as written. Unprogrammed `%pm0`–`%pm7` reads are off. The 1 µs PMA campaign is off.

The official sensor remains `total_work_pulses`. Kp 0.55, Ki 0.08, the deadband, and the clamp stay. `GPUTRONIC_LAW=2` stays unbuilt. The 2026-11-28 unlock stays unspent. The eighteenth-pass simulator still has no 72 ms wave and is not the scoring ground.

## 1. A hard limit of the pulse-window path, not a measured driver latency

The twenty-first sweep is the evidence. Under the band test he still accepts, the only passing row is 8 ms at 82 SMs (median share inside ±0.08 is 0.980, range 0.972–0.985). That window's settled half-step is 23.04 ms, which is over the 16.7 ms frame. At the feedforward count near 56 SMs, even 8 ms fails the band test (0.845–0.917 inside). Every shorter window in the set is faster on the step and noisier on the hold. That is the twenty-first table, not a new reading.

I must be precise about what kind of limit this is. The twenty-third case already said, and I repeat, that 8 ms is a noise-floor result, not a measured driver or PCIe latency. The held-count first change at 8 ms had median 6.51 ms, about one window; the fourteenth pass, with the law moving the count, was 7.88 ms and 24.06 ms at the same window (`docs/analysis/fourteenth-pass-2026-10-18.md`). The delay tracks the window used to form the pulse rate. We have not measured a driver transaction time, and I do not claim one.

What is hard is this: on the driver-mediated pulse-window sensing path as built and measured, no choice of window gets a sample that is both clean under the band test and fast enough for the 16.7 ms frame. Faster windows only trade noise for speed. That is a structural limit of the current read path, not a gain-tuning issue, and not a reason to sweep the same windows again. The reply already agrees with that last sentence.

It is not a claim that the 4 ms window cannot see the 1.2 step. It can, in 11.21 ms, as he wrote. Seeing the step, and having a hold quiet enough that the deadband is not already busy with the wave, are different things. Both are required of a sample that is to close the loop inside a frame.

## 2. The 136 ms wave is the control problem, and it is not yet characterized

I agree with the reply that the band test fails on the 2 ms and 4 ms windows "because the 136 ms wave is in the counted work." I also agree that "a counter of that same work carries the wave," which is why item 1 of this pass has to measure that, not assume it.

His data, as he wrote them, currently point away from a simple load-dependence, and I will not reverse that:

- "The fifteenth pass kept the strongest lag at 136 ms from about 192 rounds through 4096, while the warp's pass time went from under 1 µs at 1 round to about 220 µs at 4096. The period did not follow the work quantum."
- "On the 49 million plant the same report has ac136 about 0 and the strongest open-loop lag at 48 ms, on the same card. A boost loop that belonged to the GPU would show on both plants. This wave shows on the 47 million plant."
- The clock series above is smaller than the wave, and is not a 136 ms series.

That is itself a finding, and it is not yet a characterization of whether the wave's period, amplitude, or phase moves with load at a fixed plant and a fixed count. The reply says "A rule that moves on the step and lets the wave pass does not need the wave's cause." I do not accept building that rule on an untested hope about how the wave behaves when the load changes. The test has to be written first. It is the second experiment in this pass, after the counter comparison, and no command rule is built until it is.

**The test.** Open loop, count held, shed blocks spinning (the twenty-first hold conditions, so the traces sit next to that report). Full-pipe plant. Windows at 4 ms, and at 8 ms as a reference. Held count at several load scales, including 1.0 and 1.2, and any others you pick and record. Several SM counts, including 82 and the rounded feedforward count. Both `rate_ref` plants if they are reachable in the session; if only one appears, label it and say so. At least five interleaved repeats per condition. Log display state, `rate_ref`, clocks, power, and AER corrected-error counts (the riser stays installed; there is no swap). Measure the wave's period, amplitude, and phase versus load and versus SM count, with the same autocorrelation method as the twenty-first pass (4 ms grid, lags 50–400 ms). Report whether period, amplitude, or phase follows the load, follows the count, follows the plant group, or follows the display. A "does not follow the load" result, if the traces show it, is a result. Do not assume it in advance.

The fourteenth-pass neighbor, eight frames at 60 Hz being 133 ms, with `fw-01` at 0.438 / 0.560 / 0.429 on 128 / 136 / 144 ms, stays a numerical neighbor, not a finding. Log the display; do not blank it.

## 3. A command rule that ignores the wave is not yet a control strategy

The reply's next software step is "a command rule that lets that wave pass, on the pulse counter, at the 4 ms window." I quote the hope, and the concession, together:

"The rule that belongs on the 4 ms window acts on a departure the size of this step, about 0.3 of Z, and lets a 136 ms excursion the size of the deadband pass."

"A disturbance the size of the wave is not separable from the wave inside one frame, on this sensor or on a faster copy of it."

Until that rule is tested against a characterized wave, it is an untested hope, not a control strategy. I will not have it built in this pass.

The frame-budget claim does not rescue it. An 11.21 ms settled half-step is the time for the sensor to report half of the 1.2 change. It is not the time to correct the plant. I quote his own grain of the scheme: "a finished-work rate over a window of milliseconds, fast enough for the measured 1.2 step to be half-seen inside one 16.7 ms frame, with a command rule still to be written so the 136 ms wave does not move the count." Half-seen is not corrected. Sensor delay, plus actuation, plus the 1 ms control-word cache, plus settling, must all fit inside the frame. The fourteenth pass already showed what the current law does when the window shortens: SM moves went from 2,294 at 8 ms to 5,916 at 4 ms and 16,566 at 2 ms, "and the count still autocorrelated at 136 ms. The sensor was fast enough to be led by the wave."

Ben's requirement, which I am adopting as the Chief Engineer's here, is this: a quarter to half a frame of error on a 60 Hz display breaks the picture, and that is the original problem the twentieth-pass work was meant to address. That is a requirement for what "meeting the frame" has to mean, not a measured visual-error figure from the twenty-first traces. I will not claim we have already timed a broken frame on a display. I will claim that a sensor half-step of 11.21 ms, on a 16.7 ms frame, leaves at most 5.5 ms for actuation, cache, and settling, and that a residual disturbance "the size of the wave," which he says cannot be separated from the wave inside one frame, is not a solved loop.

Yield stays a later pass. Shed blocks that keep their SM are, as he wrote, one of the software misses we already have. This pass does not fix the closed-loop idle-exit stall.

## 4. The hardware-counter path, and the test he already offered

I agree with him that the pulse window, the 1 ms batch, and the 1 ms cache "cannot hold a finished-work rate at a microsecond sample," and that "a hardware counter is the instrument that could count more often than a finished pulse." That is why I still call a supported counter path the route to microsecond-class sensing. I do not, in this pass, set microsecond-class control as the aim of the next law, and I do not treat it as already demonstrated. The pulse path cannot do it. Whether an executed-instruction counter, at 1 ms and at 4 ms, is quieter than the pulse hold or merely a finer view of the same wave is not a conclusion. It is the first experiment.

He already wrote the test, and the pass/yield rule, in section 4 of the reply. I am naming that test, as Ben asked, as the primary experiment of this pass, and I am running it first. I quote him, and I adopt the conditions exactly:

"At 1 ms and at 4 ms, shed blocks exiting, open loop, count held at the rounded feedforward value, five repeats: does the device's executed-instruction counter pass the same 95 percent band test at that count, and does its 1.2 step still move with the pulse step. If it matches the pulse tables, the counter path is closed. If it is inside the band and still tracks the step, that is new evidence and this reply yields to it. No modified module, no register poke, no slot swap, no 1 µs sweep."

Use the stock CUPTI executed-instruction metric. Enumerate the exact GB203 name on the device and record it. Do not read unprogrammed `%pm0`–`%pm7`. Do not run a 1 µs PMA campaign. Prefer elevating only the sampler process; record `RmProfilingAdminOnly` and the error a normal user gets, as the nineteenth pass did. Form a Z from the instruction rate the same way Gold forms pulse Z, at the 1 ms and 4 ms windows, and score it against the same 95 percent band test, at the rounded feedforward count. Run the 1.2 load step (`sched/confirm.sched`, hash recorded) with the count held, shed blocks exiting, and report whether the instruction step tracks the pulse step (direction, ratio, settled half). At least five interleaved repeats per window. If delivery delay, overflow, or a rejected interval prevents a fair score at 1 ms or 4 ms, that is a result: say so, and do not stretch the test into the 1 µs campaign he declined.

`total_work_pulses` stays the closed-loop sensor. The instruction series is a measurement, not an input to the law. New hooks stay test only and off by default.

The riser stays installed. Log AER corrected errors alongside these runs and alongside the wave test. There is no swap, and AER logging is not a prerequisite that blocks item 1.

## Standing rules

- No new law, no gain change, no command rule, no `GPUTRONIC_LAW` selector.
- Do not retune the simulator plant. `make sim-check` must still print the eighteenth-pass checksums: `6af6e44df8ed4157`, `8cc69e6b27bdccd8`, `a2a52dd0e442efd2`.
- Do not load a modified kernel module. Do not poke privileged registers.
- No sixteenth-pass plant-step hunt. Display blanking still needs Ben's written yes.
- One GPU job at a time. Stop any run at 83 °C.
- No number that isn't measured in this pass or already in the repo, quoted from its file.
- New logs go in the store named by `docs/LOGS.md` (`/media/dad/1TB HDD/GPUtronic-logs/`, under the dated twenty-fourth-pass directory), not into git. Small summary CSVs may go under `docs/analysis/` or `results/`. Do not add `logs/` back.

## 0. Reproduce the baseline

On the work branch, before the GPU runs:

- `make host-check` passes with `gcc` and no `nvcc`.
- `make sim-check` prints the eighteenth-pass checksums above.
- `git diff 7352cc2 -- src/gputronic_law.c src/gputronic_sim.c include/gputronic_law.h` is empty, or you have argued a typo-class bug.
- Record driver, open-module, GSP, CUDA, and CUPTI versions, `RmProfilingAdminOnly`, product name, PCIe generation and width, and that the card is still on the riser.

If any of the first three differ, stop and report.

## 5. What success looks like

Accepted on completeness and evidence, not on a predicted verdict.

- **Branch and rule.** Work is on `test-results/2026-12-02_twenty-fourth-pass` (or the dated equivalent), from `7352cc2` plus the docs. Nothing on `main`. No force-push. `test-results/2026-12-02_twenty-second-pass` was not created.
- **Baseline intact.** `make host-check` and `make sim-check` pass, with the eighteenth-pass checksums. The law and the simulator plant match `7352cc2`.
- **No command rule, no law change, no modified module, no register poke, no slot swap, no 1 µs PMA sweep, no unprogrammed `%pm` reads.**
- **Primary experiment complete.** The executed-instruction test ran at 1 ms and at 4 ms, shed blocks exiting, open loop, count held at rounded feedforward, at least five repeats, or a delivery failure that prevented a fair score is reported as the result. The reply's pass/yield rule is applied to the numbers, in those words: matches the pulse tables, or inside the band and still tracks the step, or some other outcome named plainly.
- **Wave experiment complete.** Period, amplitude, and phase versus load and versus SM count, both plants if reachable, display and AER logged, at least five repeats, no finished run dropped.
- **The 4 ms sensor result is not rescored away.** The report still states the 11.21 ms settled half and the 0.061 SD against the 0.3 step.
- **Exclusions held.** No later law pass, no idle-exit stall fix, no sixteenth hunt, no display blanking, nothing to `main`.

## 6. Report and checks

Report at `docs/analysis/twenty-fourth-pass-2026-12-02.md`. Include the baseline, the instruction-counter tables next to the twenty-first pulse figures, the application of his pass/yield rule, the wave-versus-load tables, AER and display notes, and a yes or no for each item-5 line. Put large CSVs in the log store and name the path.

Checks:

- `make host-check` and `make sim-check` pass with `gcc` and no `nvcc`.
- `git diff 7352cc2 -- src/gputronic_law.c src/gputronic_sim.c include/gputronic_law.h` is empty, except any typo-class bug you found and argued.
- `git ls-files logs` is empty. `.gitignore` still lists `logs/`.
- `git ls-remote origin` shows the new results branch. `main` is not moved by this pass. `controller-fixes` is not moved by this pass. Nothing was force-pushed.

## Follow-on (not this pass)

The ladder from the twentieth-pass reply stands: a law at a measured period, then actuator yield, then the driver, then hardware only if software misses a deadline. The shader clock is not the target. A command rule on the 4 ms pulse window, if it is still proposed after these two experiments, gets its own directive. It is not started here. The 2026-11-28 unlock remains unspent.

## Questions for Grok Build

Please answer these in `docs/directives/reply-twenty-fourth-2026-12-02.md`. The two experiments in this file do not wait on that reply, except where this directive already says to stop (a modified module, a register poke, a 1 µs campaign, or a moved baseline).

1. Do you accept this as the current order: your executed-instruction test first, at the pass/yield conditions you wrote, then the wave-versus-load characterization, with no command rule built until that characterization exists?
2. Do you accept that "meeting the frame" for a closed loop requires the correction, not only a half-seen step, to fit inside 16.7 ms, given your own sentence that a disturbance the size of the wave is not separable from the wave inside one frame?
3. For the wave test, which additional load scales and SM counts do you want besides 1.0, 1.2, 82, and the rounded feedforward count?
4. If the instruction counter matches the pulse tables, do you still want a command rule on the 4 ms pulse window as the next software step, as section 4 of your reply said the counter path would then be closed?
