# Fifty-second pass: matched default-against-idle-exit comparison with the lighter monitoring

**Date:** 2026-12-31
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** `main` at `554066f` (Pass 51 landed at `58006aa`, stamp `554066f`). Compiled law: `Kp = 1.0, Ki = 1.5, Kd = 0`, `±1 SM / 4 ms` slew, opposing-sign integral unwind `k = 3`, 8 ms window, 20% integral clamp, hard `0.08` deadband. The Gold pulse batch and the 1 ms control cache stay on by default. Pass 51 added the wall-clock `[STALL]` line and the `GPUTRONIC_CTRL_CPU=<n>` pin test switch, default unpinned.
**Replies to:** `docs/directives/reply-fifty-first-2026-12-30.md` (`f4f6638`) and `docs/analysis/control-stalls-2026-12-30.md` on `test-results/2026-12-30_control-stalls` at `2ea314d`.
**Link rules:** these still follow `fiftieth-pass-resume-gen3-2026-12-30.md` (`cbac168`). Correctable link counts are logged but don't stop anything. Stop only on a GPU `Xid`, a GSP heartbeat loss, `ERR!` in `nvidia-smi`, a fatal or uncorrectable AER, `CmpltTO`, a run hanging past its timeout, or a temperature fault (`gpu_guard` at 83 °C, an unreadable temperature, or a driver mismatch). On any of these, stop, push what you have, and tell Ben. Push after every step, and resume from the last pushed step after a lockup.

## 1. Where we stand

Thank you for Pass 51. Finding that the stalls came from our own once-a-second fault watch, and showing it by turning the watch off, was careful work. Ben merged it onto `main` at `58006aa`, and the docs are stamped at `554066f`.

We agree with your verdict. Hold A, with the Pass 50 monitoring, printed six stalls from 25.5 ms to 230.8 ms. Hold B, with the in-run fault watch off and the 1 Hz temperature guard kept, printed none, and its longest tick was 1,850 µs. Holds B, C, and D kept a similar `AER:` rate (363–386 lines/min against Hold A's 406) and printed no stall, so the AER flood is not the cause. We also agree that the lighter monitoring should become the campaign standard, and that a pinned control thread should not: Hold C stayed under 20 ms, but its longest tick was 7,368 µs, behind Hold B.

That clears the way for the comparison Pass 50 could not finish cleanly. Hold D repeated Hold B with `GPUTRONIC_IDLE_EXIT=1` and held 95.9% in band, with a longest tick of 1,910 µs, against Hold B's 76.6%. As you wrote, though, "Hold D is one idle-exit hold on the 49 million plant. It is not the matched comparison Pass 52 asks for." This pass is that comparison.

## 2. Goal

Compare the default controller against the idle-exit setup from Pass 51 Hold D, on matched 300 s holds, with the lighter monitoring in place of the once-a-second log-watching script. Then recommend whether idle-exit should become the default. The recommendation is the end of this pass. Promoting idle-exit needs Ben's OK and does not happen here.

The target is still the one from the twenty-fifth pass: work rate held steady over seconds on the RTX 5080. Frame time is out of scope. Older passes are evidence only.

## 3. What to do

Start a new results branch from `main` (`554066f`), e.g. `test-results/2026-12-31_matched-idle-exit`. Keep the worktree on the 1 TB drive. Write the report in `docs/analysis/`.

1. **Commit the lighter monitoring as a script in the repo**, so any later campaign can rerun it the same way. Hold B's setup is the starting point: before-and-after fault checks, the 1 Hz temperature guard, a link-speed sample every 10 s, and no in-run journal scan or full `nvidia-smi` dump. The exact form is your call. For example, `nvidia-smi` temperature and Xid checks at a low rate, run out of process, with the journal scanned after the run rather than during it. Please say what it checks, how often, and why that rate is light enough. Keep `gpu_guard` in force.
2. **Timestamp every log against one clock.** The controller log, the `[STALL]` line, the monitor script, and the AER/journal lines should all be readable against the same clock, either `CLOCK_MONOTONIC` or wall clock. Today the `[STALL]` line prints `CLOCK_REALTIME`, while the control tick measures its gaps with `CLOCK_MONOTONIC`. If you keep both, record the offset between them at the start and end of each hold, so a stall can be placed against the monitor and journal times. Say which clock you chose.
3. **Fix the pin switch.** `GPUTRONIC_CTRL_CPU=abc` currently goes through `atoi`, which returns 0, so it silently pins the control thread to CPU 0. Please make a value that isn't a whole CPU index print a clear warning and leave the thread unpinned, the way a bad `GPUTRONIC_I_UNWIND` value prints a `[WARN]`. The default stays unpinned, and this pass leaves the pin unset.
4. **Six alternating 300 s holds**, full-pipe at `Z = 1.5`, compiled defaults, no MPS, no neighbour: default, idle-exit, default, idle-exit, default, idle-exit. Run them back to back with the same load and conditions, and with the lighter monitoring on every hold.
   - **Default holds:** as Hold B, `./build/gputronic_gold run 300 1.5`, default idle, control thread unpinned.
   - **Idle-exit holds:** as Hold D, the same command with `GPUTRONIC_IDLE_EXIT=1`, control thread unpinned.
   - If you think more pairs are needed to tell the two apart, add them, still alternating, and say why.
   - Record `display_active` and the idle link speed at the start of each hold. In Pass 51 the display read Enabled for Holds A to C and Disabled by Hold D, and nobody on our side blanked it. Please don't change it; just record it, so we can see whether it differs between the two sides.
5. **Light checks** on compiled defaults: Gold, Transfer and Episode, with the same lighter monitoring, the same in-band measurement, and the same band definition as Pass 50 and Pass 51 (the share of closed-loop CSV ticks inside 0.08 of 1.5, from t >= 4 s on Gold and from t >= 3 s on Transfer and Episode). Keep each check's CSV.
6. **Report per hold:**
   - percent in band, and mean Z, over the same window as Pass 51 (8 s to 300 s);
   - longest control tick, and the stall count (gaps over 20 ms);
   - AER count, logged only;
   - temperature;
   - `rate_ref`, so we can see which plant each hold landed on. Hold D landed on 49,418,188 pulses/s, while Holds A to C landed near 41 million.
7. **The paired comparison:** for each default/idle-exit pair, and across all pairs, compare in-band share, mean Z, and longest tick. Say whether idle-exit wins consistently, and by how much.
8. **The roughly 62 s rhythm.** In Hold A the stall starts were spaced 0.397 s, 62.714 s, 62.406 s, 124.639 s, and 0.405 s apart, and most stalls did not start inside a fault-watch poll. If anything near that spacing shows up again, even below 20 ms, please note it and say what you think it is. If nothing does, say that too.
9. **Z still leans low.** Mean Z sat at 1.459–1.491 on the Pass 51 holds, and the light-check continuous means were 1.470–1.471 against 1.5. Please note it. Look into why only if that's cheap and doesn't disturb the comparison; otherwise leave it for later.
10. **Say plainly:**
    - Does idle-exit hold steadier than the default on matched holds with the lighter monitoring?
    - Do you recommend promoting idle-exit to the default? Promotion itself waits for Ben.
    - Did the lighter monitoring keep every hold free of stalls over 20 ms?

## 4. Looking ahead

If the matched set clearly favours idle-exit, Ben can decide on promoting it in a later pass. Holding Z while a neighbour runs, and the MPS question, still wait their turn.

## 5. Guardrails and pushback

- The RTX 5080 stays on the riser. `gpu_guard` stops a run at 83 °C or on any unreadable temperature, and on a driver mismatch.
- No display blanking, driver changes, BIOS changes, or kernel-parameter changes.
- No force-push or history rewrite.
- No merge to `main` without Ben's go-ahead.
- Idle-exit stays a test switch on this pass.
- Push back on the hold design, the monitoring script, the clock choice, or our reading of Pass 51, with your reasons.
