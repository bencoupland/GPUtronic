# Sixteenth pass: catch the 47 to 49 million plant step, and find where the hunt on the 49 million plant comes from

This follows `docs/directives/fifteenth-pass-2026-10-18.md` and its results on `test-results/2026-10-18_fifteenth-pass` (`379a43e`, report `docs/analysis/fifteenth-pass-2026-10-18.md`). Start from that results branch at `379a43e`. The source is `b8089c9`: `b85393e` plus the test-only `GPUTRONIC_OPEN_SCHED`. Post everything to a new branch, `test-results/2026-10-22_sixteenth-pass`, with logs under `logs/2026-10-22_sixteenth-pass/`. If you run on a later date, use that date in the branch, the log directory and the report name. Don't force-push, and don't merge anything.

Commits are by `bencoupland <59298259+bencoupland@users.noreply.github.com>`. The two fifteenth-pass commits (`b8089c9`, `379a43e`) carry `bencoupland@users.noreply.github.com` without the numeric prefix. Set the author for this pass's commits before the first one. Don't rewrite the fifteenth-pass commits.

## Start here

Do item 1 (the session log and the cold-start baseline) first, then item 2 (the step trigger), then item 3 (hunting on whichever plant the session gives you, labelled), then item 4 (the publish period, only if you add the switch), then the success criteria in item 5 and the report and checks in item 6.

The fifteenth pass answered its sweep questions. No workload knob moves the plant. The base point stepped from the 47 million plant to the 49 million plant once, inside the closing base of `sms-desc-2`, and stayed. The loop still hunts on the 49 million plant. This pass goes after those two things and nothing else.

**You may argue.** If you disagree with a directive, say so in the report with your reasoning and evidence, before or instead of carrying it out. A reasoned objection counts as a result. Don't quietly work around a directive. The readings below are Grok Bot's. If the code or the logs say otherwise, they win, and say so.

## How GPUtronic is meant to work (carried forward)

- **Z = 1.0 is the normal default.** The loop stays out of the way and runs at the plant's own free-run rate. `GPUTRONIC_GOLD_TARGET_Z` is `1.0f`. Keep it.
- **Z above 1 is an explicit margin mode.** 1.5 is that mode, set with `GPUTRONIC_TARGET_Z` or in the check gates, never as a default.
- **The clamp is a guardrail.** It should almost never trip. If it trips on real workloads, the fix is upstream.
- **The stock driver owns thermal and power. GPUtronic owns scheduling.** Keep logging clocks and flags beside Z, read only.
- **Closed loop is the differentiator.** Stay standalone and loosely coupled, and add no knob a result doesn't need.

## Where things stand after the fifteenth pass

All figures are from `docs/analysis/fifteenth-pass-2026-10-18.md` and `logs/2026-10-18_fifteenth-pass/`.

- **Range.** Zero is the idle GPU: P3, median 37.30 W, memory 7001 MHz. The counted floor is 0.0387 TFLOPS at 82 SMs. The sustained ceiling is 53.19 TFLOPS at acc 32, 2048 rounds, 256 threads, 82 SMs, from the per-SM counter on the 30 s hold.
- **No workload knob moves the plant.** Rounds 1 to 4096, threads 32 to 1024, acc 4 to 32 and SM count 2 to 82 did not raise ops/s per SM by 601/580 while the plant was the 47 million one. Counted ops/s per SM is flat near 0.60×10^12 from a few hundred rounds to 4096.
- **The step.** `sms-desc-2` calibrated at 46,699,180. Its opening base was 578,669 per SM. Its closing base was 602,128 per SM. Every later base bracket was in the high group, and later calibrations were 49.06 to 49.56 million through 23:01 PDT. In the same stretch: power on the session log steps from 128 W to 218 W at 22:31:57 PDT, the return from a small SM count to 82, and `display_active` changes from Enabled to Disabled at 22:32:00.846 PDT. The report logged the display change and did not assign it as the cause.
- **History of the step.** In the thirteenth session run b went from slow to fast at 254.3 s (14:43:33 PDT), `Disp.A` was On at the start and Off at the end, and the change time wasn't logged. In the fourteenth session `display_active` was Enabled on all 1,762 samples, and every launch was slow. Three sessions, one difference that lines up each time, and no test of it yet.
- **Other clusters.** `r2-asc-1` calibrated at 43,895,688 and the next launch was back in 46.8–47.2 million. The fourteenth pass also saw 43.8–44.4 million and one 19,779,312. Name a cluster by its measured `rate_ref`.
- **The wave follows the plant, not the work.** On the 47 million plant the strongest lag is 136 ms from 192 rounds to 4096 rounds, at every thread count, chain count and SM count from 8 up. On the 49 million plant the same base work has its strongest lag at 48 ms and ac136 near 0. Pass time at the base point is 28 µs per warp.
- **The loop still hunts on the 49 million plant.** Four closed-loop confirmations, clamp 15, target 1.5: the 30 s loads at 1.2 are 36.3 to 47.6 percent in band, 467 to 621 tick moves, last 10 s 77.7 to 94.4 percent. The strongest lag of Z and of the count on the loads is 72 ms. On the returns the count's strongest lag is 48 ms. First Z change after a move is 7.86–7.92 ms, about one 8.03 ms window. Half the change is 23.86–31.87 ms, three to four windows.
- **The count path has memory, the plant doesn't.** On the closed-loop 60 s ramp, the median count goes from 51 SMs at 0.800 to 61 at 1.200 and is still 49 at 0.800 on the way down, while the per-SM pulse rate at matched scales agrees (749,818 against 741,894 at 0.800). The integral ended the ramp at 2.08. `integral_on_rail=0` on every `[STATS]` line. Clamp 15 did not trip.
- **Clocks.** Every one of 9,329 reason samples is 0. The loop did not fight the driver.
- **Argued and accepted.** The zero-round switch and the pulse-period switch were not added, with reasons. The report named the publish period as a candidate for a later pass. Item 4 is that pass.

## Window policy

- 30 s closed-loop holds. Report the whole hold and its last 10 s.
- Open-loop base holds are 10–15 s. Drop the first 2 s.
- No single launch longer than about 5 minutes unless a result needs it. If you lengthen one, say why.
- **Base point.** `PEAK_ACC=32`, rounds 512, `THREADS=512`, 82 SMs, scale 1.0, the full-pipe switches, `GPUTRONIC_RATE_WIN_US` unset.
- **Check the group on every launch.** Read `[CAL] rate_ref` and report the base per-SM rate in 10 s chunks. Bands for naming: 46.98–47.26 million (about 580k per SM) and 49.1–49.6 million (about 601k per SM). Anything else is named by its value.
- Band, "enters and stays" and limit cycle keep the eleventh and fifteenth definitions. The wave keeps the fourteenth method in `numbers.py`. Move-to-response keeps the fifteenth method on the per-tick cut.

## Standing rules

- Kp 0.55, Ki 0.08, Kd 0, deadband 0.08, 82-block launch, floor 2. Physical SMs 82 and 83 stay unlaunched. None of these change.
- Compiled target 1.0. The check gates keep commanding 1.5.
- The compiled clamp stays at 3.28 SMs on an 82-block launch. Ben hasn't picked another. `GPUTRONIC_ICLAMP_SMS=15` and `GPUTRONIC_TARGET_Z=1.5` are for the closed-loop tests only.
- `GPUTRONIC_RATE_WIN_US` and `GPUTRONIC_OPEN_SCHED` stay test only and off by default.
- `libsmctrl` stays out. No custom drivers, per-SM sleep, per-SM clock or power gating, thermal or power logic in the controller, or anything below the CUDA runtime and driver API.
- The controller's view has to be complete. Every batch that runs is counted.
- Accepted limit: idle SMs spin at the GPU clock on the stock driver.
- Any new switch or log is test only and off by default. With every switch unset, the binary behaves exactly like `b8089c9`. Report each one by name, range and off-by-default confirmation.
- One GPU job at a time. Stop any run at 83 °C; the log up to the stop is the result.
- No number that isn't measured in this pass or already in the repo, quoted from its file. An early stop or a ruled-out idea is a result.
- The hold region is a deadband, not hysteresis. The Kalman filter is logged only; the PI error is computed from `z_hat` and only `dZ/dt` goes unused because Kd is 0. Don't change that. No motor-control terms for the loop. The Pascal governor is not voltage-mode.
- **The desktop is Ben's call.** Item 2b changes display blanking. Run it only if Ben has said yes to it in writing for this pass (a note in the branch, an issue comment, or a line in this directive's commit from him). Without that, skip 2b, say it was skipped, and keep logging display state read only.
- Leave every earlier results branch, the notes branch, `archive/` and all earlier directives as they are.

## Logging on every launch

The fifteenth set, unchanged: full-pipe switches, per-tick cut gzipped with `cut-manifest.txt`, the 1 ms trace (gzipped if the session is too large), `.flags` and `.dmon`, the process list at the start and end, and the 1 s display-state query:

`nvidia-smi --query-gpu=timestamp,display_active,display_mode,pstate,utilization.gpu,clocks.sm,clocks.mem,power.draw,clocks_event_reasons.active --format=csv -lms 1000`

Add, read only, for the whole session: `nvidia-smi --query-gpu=timestamp,clocks.gr,clocks.sm,clocks.mem,clocks.video,pcie.link.gen.current,pcie.link.width.current --format=csv -lms 1000`, and the output of `nvidia-smi -q -d PERFORMANCE,CLOCK` once at the start, at every group change you see, and at the end. These look for any clock or link field that steps with the plant. Drop any field the driver doesn't support and say which.

## 1. Session start and cold baseline

1. Before any GPUtronic launch, 30 s of the logs above with no process, as in the fifteenth zero point. Record `display_active`.
2. Six base launches, `fullwidth 15`, back to back. Report each `[CAL] rate_ref` and the 10 s chunks. This names the plant the session starts on. Don't retry a launch to get a different group.

## 2. What moves the plant between groups

The question is what the 22:31–22:32 PDT step in the fifteenth session was. The two candidates in the log are the return from a small open-loop SM count to 82 and the display change. Test each one alone. Run 2a first in any session that starts on the 47 million plant. If the session starts on the 49 million plant, run 2a anyway and report whether it ever steps down.

**2a. The count excursion, display untouched.** One launch with `GPUTRONIC_OPEN_SCHED` and the count column: 15 s base at 82, then 10 s at 2 SMs, then 15 s at 82. Repeat that launch up to ten times. Then the same with 10 s holds at 8, 24 and 57 SMs instead of 2, three launches each. Then the `sms-desc-2` schedule as committed, twice. Report the base per-SM rate before and after each excursion, `display_active` on every sample, the power and SM clock in the 5 s around each return to 82, and how many tries stepped out of how many.

**2b. The display, workload fixed.** Only with Ben's written yes (see standing rules). On a session that is on the 47 million plant, a 4 minute base `fullwidth` with the count fixed at 82, during which Ben or the agent blanks the display at about 60 s by the method Ben names, and leaves it blanked. Then one launch with the display already blanked from before the launch, and one after it is restored. Report the per-SM rate in 10 s chunks against the `display_active` timestamps. If the plant steps, give the time from the display change to the first high chunk.

**2c. Process restart.** Three base launches with the 49 million plant reached, then 60 s with no process, then three more. Report whether the group survives a gap with no GPUtronic process.

Report a plain answer: **which change, if any, moves the plant, how many times out of how many tries, and does it stay.** If neither 2a nor 2b moves it, say so and name what the extra clock and link logs show at any step that happens on its own.

## 3. Where the hunt comes from on the 49 million plant

Run this on the 49 million plant. If the session never reaches it, run it on the 47 million plant and label every row with the plant.

Settings: `GPUTRONIC_ICLAMP_SMS=15`, `GPUTRONIC_TARGET_Z=1.5`, base workload, `loadfile`, 15 s at 1.0, 30 s at 1.2, 30 s at 1.0. Four launches, as in the fifteenth item 5. Then, from the per-tick cut and the 1 ms trace, no new runs needed:

1. **Move timing against the deadband.** For every count move, the `z_hat` error at the tick it was commanded, whether that error was inside or outside 0.08, and the time since the previous move. Say how many moves are commanded while `z_hat` is still moving from the previous move, using the fifteenth half-change time of about three windows as the reference, measured again here.
2. **The 72 ms lag.** Whether 72 ms is a whole number of windows times the measured move-to-response delay, or tracks something else in the log. Report the lag of the count and of Z on the load and on the return, as in the fifteenth pass.
3. **The count path memory.** One closed-loop 60 s ramp, 0.8 to 1.2 to 0.8, as in the fifteenth item 4. Report the integral term every second alongside the count, and whether the up and down count difference at matched scale is the integral's value at that point.

Report a plain answer: **is the hunt driven by moves commanded before the last move's effect is seen, by the integral, or by something else in the log?** Make no gain change. If the evidence points at a gain, say so and leave it for Ben.

## 4. The pulse publish period (optional switch)

The fifteenth report argued that the publish period was not what its lag followed, and named it as a candidate. If you add it: `GPUTRONIC_PULSE_LOCAL_NS`, test only, unset stores `1000000` and prints nothing, range 250 µs to 4 ms, kept inside the 8 ms rate window. Run the base `fullwidth 15` at 250 µs, 500 µs, 1 ms, 2 ms and 4 ms, twice in a different order, with base brackets, and one item 3 load launch at the two ends. Report the wave figures and, closed loop, the in-band share and tick moves. If you don't add it, say why.

## 5. What success looks like

These are criteria, not predictions.

- **Step answered.** A yes or no for each of 2a, 2b (or skipped) and 2c, with tries and outcomes.
- **Hunt answered.** A plain answer from item 3, with the move-timing table.
- **Guardrail.** Clamp 15 doesn't trip on any closed-loop hold, or any trip is named.
- **Driver orthogonality.** Clocks, flags, display state and the extra clock and link fields logged on every launch, and the loop didn't fight the driver.
- **No regressions.** With every switch unset, `[CTRL]` shows target 1.00, Kp 0.550, Ki 0.0800, Kd 0.0000, deadband 0.080, launch 82, no `[RATE]`, `[SCHED]` or new-switch line. The three check gates pass at commanded 1.5.

## 6. Report and checks

Report at `docs/analysis/sixteenth-pass-2026-10-22.md`, in the style of the fifteenth-pass report. Include each launch's window and `[CAL]` value, the item 2 tries table with timestamps in PDT, the item 3 tables, any switch or log added with off-by-default confirmation, any directive you argued with and why, and the item 5 criteria with a yes or no for each.

Checks:

- `make gold`, `make transfer` and `make episode` build and pass `CHECK` with every switch unset. Record them beside the fifteenth pass's 1.498, 1.495 and 1.476.
- Every number in the report matches a committed log in `logs/2026-10-22_sixteenth-pass/`.
- `main` and every earlier results branch are unchanged (`git ls-remote origin`).
