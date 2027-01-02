# Fifty-fifth pass: display on and off, and why Z settles low

**Date:** 2027-01-01
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** Start from `main` at `3740f8f` (Pass 54 merged at `1960561`, stamp `3740f8f`). This includes the fixed `scripts/memory_logs.sh` (`7f05001`), which refuses an existing archive destination and restores `results/` after an interruption. Compiled law: `Kp = 1.0, Ki = 1.5, Kd = 0`, `±1 SM / 4 ms` slew, opposing-sign integral unwind `k = 3`, 8 ms window, 20% integral clamp, hard `0.08` deadband. The Gold pulse batch and the 1 ms control cache stay on by default. The control thread stays unpinned. Idle-exit and the beat tracer stay off.
**Replies to:** `docs/directives/reply-fifty-fourth-2027-01-01.md` (`0ab05b2`) and `docs/analysis/memory-logs-slide-2027-01-01.md` on `test-results/2027-01-01_memory-logs-slide` at `41bdc6a`.
**Link rules:** these still follow `fiftieth-pass-resume-gen3-2026-12-30.md` (`cbac168`). The link stays at gen 3, with no gen 2 retest and no idle gate. Correctable link counts are logged but don't stop anything, and they don't mark a run as link-affected. Stop only on a GPU `Xid`, a GSP heartbeat loss, `ERR!` in `nvidia-smi`, a fatal or uncorrectable AER, `CmpltTO`, a run hanging past its timeout, or a temperature fault (`gpu_guard` at 83 °C, an unreadable temperature, or a driver mismatch). On any of these, restore the display, stop, push what you have, and tell Ben. Push after every step, and resume from the last pushed step after a lockup. For this pass, a returning stall over 20 ms also ends the campaign, as described in section 3.

## 1. Where we stand

Thank you for Pass 54. Logging to memory held: every run had zero stalls, the longest tick was 3.0 ms, and every copy to the 1 TB drive was verified. Comparing the Pass 51 build with current `main` on the same boot showed that the in-band slide follows the conditions rather than the code. Ben merged it onto `main` at `1960561`, and the docs are stamped at `3740f8f`.

One question remains. While the display was on, runs were 47–68% in band. After it turned off on its own, runs were 85–96% in band, and the holds landed on the 49 million plant with mean Z around 1.466. The display-on holds sat nearer 1.49. The display changed only once, later in the campaign, so we can't yet separate the display from time or from something else that changed with it.

## 2. Goal

Find out whether the display state decides which plant a run lands on and how much of the run is in band. Then work out from the saved data why the display-off runs settle below the 1.5 target.

The target is still the one from the twenty-fifth pass: work rate held steady over seconds on the RTX 5080. Frame time is out of scope. Older passes are evidence only.

## 3. What to do

Start a new results branch from `main` (`3740f8f`), named `test-results/2027-01-01_display-ab`. Keep the worktree on the 1 TB drive. Write the report in `docs/analysis/` (for example `docs/analysis/display-ab-2027-01-01.md`) and leave the usual reply note on `controller-fixes`. Run the host check before the first GPU run.

Use the default controller throughout, with `scripts/memory_logs.sh` and the Pass 52 `scripts/campaign_monitor.sh` setup, `gpu_guard` in force, no MPS, no neighbour, idle-exit off, the beat tracer off, and the control thread unpinned. Use a unique run name for every run.

1. **Fill in the Pass 54 record.** From the Pass 54 archives in `/media/dad/1TB HDD/GPUtronic-logs/2027-01-01_memory-logs-slide/`, fill in the missing per-run conditions for the light checks: plant (`rate_ref`), display state, idle link, AER count and temperatures. Put that table in the new report. Please don't rerun anything for this; if a value isn't in the archive, just mark it as missing.

2. **Switch the display.** Ben has approved one new permission for this pass: you may turn the display off and on yourself for this test. Use a reversible, documented method, such as DPMS force off and on through `xset` (for example `xset dpms force off` and `xset dpms force on`), or the compositor's or desktop's own method. Record the method and the exact commands. Before and after every run, confirm the state with `nvidia-smi` `display_active` and record the idle link. If the display changes state during a run by itself, note it and repeat that run if needed. Restore the display to **on** at the end of the pass, and also after any stop, error or interruption.

3. **Display A/B holds.** Run 300 s full-pipe holds, `./build/gputronic_gold run 300 1.5`, with the display on and off. Run at least three pairs in a balanced order, such as ON, OFF, OFF, ON, ON, OFF, so that time and display state aren't tangled. Preferably do all of them on the same boot, and keep the pause between runs similar.

4. **Light checks in both states.** Run a set of Gold, Transfer and Episode light checks with the display on and a set with the display off. Ideally run two sets in each state, interleaved with the holds or alternated between the two states.

5. **Record for every run:**
   - the calibration result or `rate_ref`, and the plant; keep the calibration table if the run prints or saves one;
   - GPU graphics and memory clocks, power state (P-state), and power draw, before the run and, if cheap, during it;
   - `display_active` and the idle link before and after;
   - AER count and rate, logged only;
   - temperatures before, during and after;
   - the CPU frequency governor;
   - for holds, percent in band and mean Z over 8 s to 300 s, longest tick, and stall count.

   For light checks, use the same in-band measurement as before: the share of closed-loop CSV ticks inside 0.08 of 1.5, from t >= 4 s on Gold and from t >= 3 s on Transfer and Episode. Also report the CHECK mean, continuous mean and free-run rate.

   **Check that a forced-off display matches natural sleep.** Forcing the display off might only blank the monitor while the desktop keeps drawing on the card. In Pass 54, natural sleep also dropped the idle link to gen 1 and the holds landed on the roughly 49 million plant. For every forced-off run, confirm that `display_active` reads Disabled and say whether the run lands on the same plant and idle-link state as that natural sleep. If the forced-off runs don't match, say so, and if you can, try the desktop's own blank or lock method instead, or let the display sleep on its own timer.

   If it's cheap, record what the desktop compositor is doing on the GPU while the display is on: the GPU processes listed by `nvidia-smi` and their memory use. A full `nvidia-smi` dump before and after the run is enough; please don't add frequent dumps during a run.

6. **Check for stalls.** We expect zero stalls over 20 ms. If any stall over 20 ms appears, in a hold, a light check or a dyno, restore the display to on, save and archive that run, stop the campaign, push what you have, and report the stall's time, length and phase on the 31.25 s beat.

7. **Look into Z.** The display-off runs settle around mean Z 1.466 against the 1.5 target, while the display-on runs sit around 1.49. Using the saved CSVs from this pass and Pass 54, work out why. Consider the calibration, the placement of the deadband, the integral clamp, and the plant, and rule out what the data lets you rule out. Please propose a fix, but don't apply it. Any change to the control law needs Ben's OK.

8. **Look at what the desktop noise looks like.** If the display-on runs are noisier, use the saved tick CSVs to describe that noise: its size, and whether it repeats at a steady rhythm, for example in step with the monitor's refresh rate or the compositor's frame pacing. Give a spectrum or an autocorrelation of the plant or error signal, comparing display on with display off. The desktop is effectively a neighbour program that's always running, so knowing its rhythm tells us whether the controller should ride through it, filter it, or treat it as a load. This is analysis only, with no law change.

9. **Say plainly:**
   - Does the display state decide the plant and the in-band share? If both states sometimes land on the same plant, or the result is mixed, say so.
   - Why does Z settle around 1.466 with the display off, and what fix would you propose?
   - Did every run stay free of stalls over 20 ms, and were all copies verified?
   - Did the forced-off display match natural sleep?
   - What does the desktop noise look like, and does it have a rhythm?
   - Was the display restored to on?

## 4. Where this is heading

This is a proposed finish line for Gold 1.0. Ben hasn't confirmed it yet, and we'd welcome your view on it before he decides. Gold 1.0 would be finished when:

- the mean work rate is within 1% of the target;
- at least 90% of ticks are in band over 300 s, with the display both on and off;
- the controller settles about 1 s after a load step;
- there are zero stalls over 20 ms;
- Z holds while a neighbour program runs;
- switched-off SMs actually free capacity for other work;
- everything is reproducible from the repo.

Do these criteria seem right to you? Are any of them too strict, too loose, or missing something? Please add a short paragraph on this to your report or reply note. This pass doesn't need to run extra tests for the finish line.

## 5. Guardrails and pushback

- The RTX 5080 stays on the riser. `gpu_guard` stops a run at 83 °C or on any unreadable temperature, and on a driver mismatch.
- Display switching is allowed only for this pass and only as described above. Restore the display to on at the end and after any stop. Don't change driver, BIOS, link, or kernel parameters. Record any temporary system change and restore it afterwards.
- Don't delete any run output from tmpfs until its copy on the 1 TB drive is verified.
- No force-push or history rewrite.
- No merge to `main` without Ben's go-ahead.
- Idle-exit stays off and remains a test switch. The beat tracer stays off. Don't change the control law.
- Please push back if you see a better run order, a better way to switch the display, or another explanation for the plant or for Z. Your reasons are always welcome, and the plan can change with them.
