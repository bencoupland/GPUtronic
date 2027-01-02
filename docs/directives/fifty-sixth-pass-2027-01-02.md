# Fifty-sixth pass: rate-based calibration and the Gold 1.0 scorecard

**Date:** 2027-01-02
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** Start from `main` at `f05abc7` (Pass 55 merged at `c302509`, stamp `f05abc7`). Compiled law: `Kp = 1.0, Ki = 1.5, Kd = 0`, `±1 SM / 4 ms` slew, opposing-sign integral unwind `k = 3`, 8 ms window, 20% integral clamp, hard `0.08` deadband. The Gold pulse batch and the 1 ms control cache stay on by default. The control thread stays unpinned. Idle-exit and the beat tracer stay off.
**Replies to:** `docs/directives/reply-fifty-fifth-2027-01-01.md` (`8126177`) and `docs/analysis/display-ab-2027-01-01.md` on `test-results/2027-01-01_display-ab` at `e8fef0d`.
**Link rules:** these still follow `fiftieth-pass-resume-gen3-2026-12-30.md` (`cbac168`). The link stays at gen 3, with no gen 2 retest and no idle gate. Correctable link counts are logged but don't stop anything, and they don't mark a run as link-affected. Stop only on a GPU `Xid`, a GSP heartbeat loss, `ERR!` in `nvidia-smi`, a fatal or uncorrectable AER, `CmpltTO`, a run hanging past its timeout, or a temperature fault (`gpu_guard` at 83 °C, an unreadable temperature, or a driver mismatch). On any of these, restore the display, stop, push what you have, and tell Ben. Push after every step, and resume from the last pushed step after a lockup. As in Pass 55, a stall over 20 ms also ends the campaign.

## 1. Where we stand

Thank you for Pass 55. The balanced display comparison gave a clean answer, and looking at the median Z showed that the low park affects both display states. Ben merged it onto `main` at `c302509`, and the docs are stamped at `f05abc7`.

With the display on, the plant is about 47 million pulses/s and 78–81% in band. With it off, the plant is about 49 million and about 97% in band. There were zero stalls. Your calibration finding checks out in `gputronic_law_fit_table`: it interpolates Z linearly, starts about 1.4 SMs high on the off1 example, and the loop then parks inside the deadband. Median Z was 1.455 in both display states.

## 2. Goal

Work on the first three items of the proposed Gold 1.0 finish line:
- mean work rate within 1% of the target;
- at least 90% in band over 300 s, with the display both on and off;
- settling about 1 s after load steps.

Ben has approved test-only law changes behind switches that are off by default. With every new switch unset, the controller must behave as it does now. Promoting any switch to the default still needs Ben's OK.

The target is still the one from the twenty-fifth pass: work rate held steady over seconds on the RTX 5080. Frame time is out of scope. Older passes are evidence only.

## 3. What to do

Start a new results branch from `main` (`f05abc7`), named `test-results/2027-01-02_calibration-scorecard`. Keep the worktree on the 1 TB drive. Write the report in `docs/analysis/` (for example `docs/analysis/calibration-scorecard-2027-01-02.md`) and leave the usual reply note on `controller-fixes`.

Every run logs to memory through `scripts/memory_logs.sh`, with the Pass 52 `scripts/campaign_monitor.sh` setup and `gpu_guard` in force. The copy goes to the 1 TB drive after the run and is verified by size and checksum before tmpfs is cleared. Use a unique run name for every run. Use no MPS, no neighbour, idle-exit off, the beat tracer off, and the control thread unpinned. Holds are `./build/gputronic_gold run 300 1.5` at full pipe.

You may switch the display as in Pass 55, with `xset dpms force off` and `xset dpms force on`. Confirm `display_active` and the idle link before and after each run. Restore the display to **on** at the end of the pass and after any stop, error or interruption.

If any stall over 20 ms appears, in a hold, a load step, a light check or a dyno, restore the display to on, save and archive that run, stop the campaign, push what you have, and report the stall's time, length and phase on the 31.25 s beat.

### Housekeeping first

Please do this housekeeping before the measured runs, so that every run benefits from it. Run the host check and push the code before the first GPU run.

1. **One summary row per run.** Have `scripts/memory_logs.sh` write one summary row per run to a campaign summary kept with the archives, containing every condition: run name, command, switches, `rate_ref`, display state, idle link, AER count, temperatures, a few low-rate samples of GPU graphics and memory clocks, P-state and power under load, and the CPU frequency governor. If the monitor can add those low-rate samples to an existing query, for example its 10 s link sample, that keeps the load light. This saves reconstructing the conditions by hand afterwards.
2. **Refresh rate.** Record the monitor's refresh rate with `xrandr` before the campaign, and again if it could have changed.
3. **Gold with no arguments.** Make Gold with no arguments print its usage and exit, rather than starting a run. Before this, check the Makefile and scripts for anything that relies on the old behaviour, and update those to call an explicit command.
4. **Pass 55 analysis script.** Commit the script you used for the Pass 55 spectrum and autocorrelation, so that analysis can be rerun from the repo, and document how to run it.

### Measurements

1. **Rate-based calibration.** Add an off-by-default switch, for example `GPUTRONIC_CAL_RATE=1`, that picks the starting SM count `n_ff` by interpolating the calibration rates to `rate_ref / target_z`, rather than interpolating Z. A bad value should print a warning and leave the switch off, as our other test switches do. Add host tests against saved calibration tables from Pass 54 and Pass 55, including checks that the default path gives the same result as before. Check whether anything else derived from the fit, such as its slope, should change too, and say what you chose. The calibration points are 20 SMs apart. Please say whether a denser table near the operating point would help, and roughly how much time extra probes would add to calibration. You can test a denser table only if it's a small addition behind its own test switch; otherwise a reasoned answer is enough.

2. **Matched holds.** Run eight 300 s holds: the default and the calibration switch, two of each with the display on and two of each with the display off. Use a balanced order, for example: ON default, OFF new, OFF default, ON new, ON new, OFF default, OFF new, ON default. Score each hold from 8 s to 300 s on:
   - the actual mean work rate against the target rate, `rate_ref / 1.5`; the bar is within 1%, which is about 0.015 in Z;
   - median Z and mean Z;
   - percent in band, the share of ticks inside 0.08 of 1.5;
   - longest tick and stall count.

3. **Slow correction, if needed.** If the calibration switch alone misses the 1% bar in either display state, add a separate off-by-default switch for a slow correction, for example `GPUTRONIC_SLOW_TRIM=1`. Use the work rate averaged over about 1 s, long enough to ride through the 7.5 Hz, 133 ms wave. Please don't shrink the per-tick deadband. Describe the rule, its limits, and how it interacts with the existing integral and unwinding, and add host tests. Test it the same way, combined with the calibration switch, with the same scoring. Run enough holds to judge: preferably the same count in both display states, and at least one hold in each state if time is short, adding more if the first ones are unclear. If the calibration switch alone meets the bar, skip this step and say so.

4. **Load steps.** Run load-step tests with the best candidate and with the default, in both display states. Reuse the existing step tooling from Passes 43–46 and 50 (for example `loadstep` and `step`; see `docs/analysis/confirm-unwind-2026-12-28.md`, `docs/analysis/promote-unwind-2026-12-29.md` and the Pass 50 batched-defaults reports). Use the same step settings for both controllers. Define in advance what "settled" means, preferably using the work rate, and report for each step the time to settle against the 1 s aim, the overshoot, and whether a step failed to settle.

5. **Light checks.** Run one set of Gold, Transfer and Episode light checks with the best candidate, in each display state, using the usual in-band measurement. This tells us whether the change carries over to Transfer and Episode, which share the law.

6. **Scorecard.** End the report with a scorecard against each proposed Gold 1.0 criterion, marking each one **met**, **not met** or **not tested**, and giving the measured numbers:
   - mean work rate within 1% of target;
   - at least 90% in band over 300 s with the display on and off;
   - settling about 1 s after load steps;
   - zero stalls over 20 ms;
   - holding Z while a neighbour program runs;
   - switched-off SMs actually freeing capacity for other work;
   - everything reproducible from the repo.

   We adopt your refinements: score the actual work rate, or median Z, and not mean Z alone; name the display state for each number; record display state, idle link and `rate_ref` as part of reproducibility; and a quiet hold must not park about 0.04 below 1.5 just because that value is inside the deadband. Mark that park as a separate row. The neighbour program and freed-SM items wait for Pass 57; mark them not tested for this pass.

7. **Say plainly:**
   - Does rate-based calibration bring the work rate within 1%, with the display on and off?
   - Was the slow correction needed, and what did it add?
   - Which candidate settled best after load steps?
   - Which switch, if any, do you recommend promoting to the default? This is a recommendation only. Don't promote anything.

## 4. Looking ahead

Pass 57 can take up holding Z while a neighbour program runs, and whether switched-off SMs free capacity for other work. Don't promote idle-exit. Leave the beat tracer off.

## 5. Guardrails and pushback

- The RTX 5080 stays on the riser. `gpu_guard` stops a run at 83 °C or on any unreadable temperature, and on a driver mismatch.
- Display switching is allowed only as described above. Restore the display to on at the end and after any stop. Don't change driver, BIOS, link, or kernel parameters without Ben's OK. Record any temporary system change and restore it afterwards.
- Don't delete any run output from tmpfs until its copy on the 1 TB drive is verified.
- Law changes stay behind off-by-default switches. Don't change the compiled defaults or promote a switch.
- No force-push or history rewrite.
- No merge to `main` without Ben's go-ahead.
- Idle-exit stays off and remains a test switch. The beat tracer stays off.
- Please push back if you see a better calibration method, a better slow correction, a better run order, or a better way to measure settling. Your reasons are always welcome, and the plan can change with them.
